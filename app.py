import os
import time
import json
import copy 
import traceback 
import uuid 

from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, current_app
# InterviewState ve InterviewSession modellerinin models.py'den geldiği varsayılır
from models import db, User, InterviewState, InterviewSession 
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import timedelta 
import interview_bot 
from models import UserQuestion
import llm_service # LLM çağrıları için gerekli

# --- Uygulama Yapılandırması ---
app = Flask(__name__)
# GİZLİ ANAHTAR: production'da SECRET_KEY ortam değişkeninden verilmeli.
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or str(uuid.uuid4())
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///interview_db.sqlite'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Oturum Ayarları:
app.config['SESSION_PERMANENT'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=1)
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = os.environ.get('SESSION_COOKIE_SECURE') == '1'

# KRİTİK AYAR: Sunucu yeniden başlatıldığında yeni bir belirteç oluştur.
app.config['SERVER_START_TOKEN'] = str(uuid.uuid4())

db.init_app(app)

# Veritabanını oluşturma ve AI'ı YÜKLEME
with app.app_context():
    db.create_all()
    
    interview_bot.load_intents() 
    interview_bot.train_nlp_model() 
    print("INFO: AI and Database initialized.")

# --- Yardımcı Fonksiyonlar ---

def get_bot_state(state_id):
    """DB'den bot durumunu yükler."""
    if state_id:
        with app.app_context():
            state_obj = InterviewState.query.get(state_id)
            if state_obj:
                # state_data alanı JSON string'i içerir
                return json.loads(state_obj.state_data)
    
    # Yeni veya geçersizse başlangıç durumunu döndür
    initial_state = interview_bot.INITIAL_BOT_STATE.copy()
    initial_state['user_id'] = session.get('user_id')
    return initial_state

def save_bot_state(state):
    """DB'ye bot durumunu kaydeder."""
    state_id = session.get('bot_state_id')
    
    with app.app_context():
        if state_id:
            state_obj = InterviewState.query.get(state_id)
            if state_obj:
                state_obj.state_data = json.dumps(state)
            else:
                # Nesne kaybolmuşsa yeni bir tane oluştur
                state_obj = InterviewState(user_id=state['user_id'], state_data=json.dumps(state))
                db.session.add(state_obj)
        else:
            # Yeni bir oturum durumu oluştur
            state_obj = InterviewState(user_id=state['user_id'], state_data=json.dumps(state))
            db.session.add(state_obj)
        
        db.session.commit()
        
        # Oturum ID'sini Flask oturumunda sakla (çok küçük)
        session['bot_state_id'] = state_obj.id


# --- Kimlik Doğrulama Yönlendirmeleri ---

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        with app.app_context(): 
            if User.query.filter_by(username=username).first():
                flash('Username already taken.')
                return redirect(url_for('register'))

            new_user = User(username=username)
            new_user.set_password(password)
            db.session.add(new_user)
            db.session.commit()

        return redirect(url_for('login'))
    return render_template('auth.html', form_type='register')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        with app.app_context(): 
            user = User.query.filter_by(username=username).first()

        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            
            # Sunucu belirtecini oturuma kaydet.
            session['server_token'] = current_app.config['SERVER_START_TOKEN']
            
            # Bot state'i sıfırlıyoruz ve DB'ye kaydedip ID'yi alıyoruz
            initial_state = interview_bot.INITIAL_BOT_STATE.copy()
            initial_state['user_id'] = user.id
            
            # Yeni bir DB durumu oluştur
            new_state_obj = InterviewState(user_id=user.id, state_data=json.dumps(initial_state))
            db.session.add(new_state_obj)
            db.session.commit()
            
            session['bot_state_id'] = new_state_obj.id

            return redirect(url_for('interview'))
        else:
            flash('Invalid username or password.') # Hata mesajı kalmalı
    return render_template('auth.html', form_type='login')

@app.route('/logout')
def logout():
    # Oturum durumunu DB'den sil
    state_id = session.get('bot_state_id')
    if state_id:
        with app.app_context():
            state_obj = InterviewState.query.get(state_id)
            if state_obj:
                db.session.delete(state_obj)
                db.session.commit()
                
    session.pop('user_id', None)
    session.pop('username', None)
    session.pop('bot_state_id', None) 
    session.pop('server_token', None) 
    return redirect(url_for('login'))

# --- Ana Mülakat ve API Yönlendirmeleri ---

# Oturumun geçerliliğini kontrol eden yardımcı fonksiyon
def check_session_validity():
    session_token = session.get('server_token')
    current_token = current_app.config['SERVER_START_TOKEN']
    
    if not session_token or session_token != current_token:
        # Oturumu tamamen temizle (zorla logout)
        session.pop('user_id', None)
        session.pop('username', None)
        session.pop('bot_state_id', None)
        session.pop('server_token', None)
        return False # Geçersiz oturum
    return True # Geçerli oturum

@app.route('/')
def index():
    if 'user_id' not in session or not check_session_validity():
        return redirect(url_for('login'))
    
    return redirect(url_for('interview'))

@app.route('/interview')
def interview():
    # Güvenlik Kontrolü 1: Kullanıcı Girişi ve Sunucu Yeniden Başlatma Kontrolü
    if 'user_id' not in session or not check_session_validity():
        return redirect(url_for('login'))
    
    # Bot state'i sıfırlıyoruz.
    initial_state = interview_bot.INITIAL_BOT_STATE.copy()
    initial_state['user_id'] = session['user_id']
    
    # Yeni bir DB durumu oluştur veya eskisini sıfırla
    state_id = session.get('bot_state_id')
    with app.app_context():
        if state_id:
            state_obj = InterviewState.query.get(state_id)
            if state_obj:
                state_obj.state_data = json.dumps(initial_state)
            else:
                state_obj = InterviewState(user_id=session['user_id'], state_data=json.dumps(initial_state))
                db.session.add(state_obj)
        else:
            state_obj = InterviewState(user_id=session['user_id'], state_data=json.dumps(initial_state))
            db.session.add(state_obj)
            
        db.session.commit()
        session['bot_state_id'] = state_obj.id
    
    return render_template('index.html', username=session['username'])

@app.route('/api/start_interview')
def get_initial_greeting():
    """Botun ilk karşılama mesajlarını döndürür."""
    if 'user_id' not in session or not check_session_validity():
        return jsonify({"response": "ERROR: Authentication required."}), 401
    
    current_state = get_bot_state(session.get('bot_state_id'))
    
    with current_app.app_context(): 
        greeting_message = interview_bot.get_dialogue_response("greeting", current_state)
    
    save_bot_state(current_state)
    
    return jsonify({"response": [
        "🤖 **AI Interview Coach: Welcome! I am your interview simulator.**",
        f"🤖 AI Interview Coach: {greeting_message}"                      
    ]})


@app.route('/get_response')
def get_bot_response():
    """Kullanıcı girdisini alır, Dialogue Manager'a gönderir ve cevabı döndürür."""
    if 'user_id' not in session or not check_session_validity():
        return jsonify({"response": "ERROR: Authentication required."}), 401
        
    user_message = request.args.get('msg')
    
    # 1. Mevcut Durumu DB'den Yükle
    current_state = get_bot_state(session.get('bot_state_id'))
    
    try:
        with current_app.app_context(): 
            bot_response, updated_state = interview_bot.dialogue_manager(user_message, current_state)
            
    except Exception as e:
        print(f"CRITICAL AI ERROR in dialogue_manager: {e}")
        traceback.print_exc()
        return jsonify({"response": "ERROR: Internal AI system failure. Please try again or restart."}), 500
    
    # 2. Puanlama Sinyali Kontrolü (KRİTİK)
    if bot_response == "SCORE_READY_SIGNAL" and updated_state.get("status") == "WAITING_FOR_SCORING":
        
        user_answer = updated_state.get('current_answer')
        q_content = updated_state.get('current_question_content')
        
        final_score = 0.0
        feedback = "LLM Scoring Failed (Fallback: Technical Error)."
        raw_llm_data = {}
        
        if user_answer and q_content:
            try:
                # LLM Tabanlı Puanlama Çekirdeği Çağrısı
                import llm_service 
                scoring_result = llm_service.call_gemini_for_scoring(
                    user_answer=user_answer,
                    ref_answer=q_content['ref_answer'],
                    keywords=q_content['keywords'],
                    criteria=q_content['criteria']
                )

                if 'final_score' in scoring_result:
                    final_score = scoring_result['final_score']
                    feedback = scoring_result['detailed_feedback']
                    raw_llm_data = scoring_result
                    
                    # Faz 4.5 & 5.1: Skoru kaydet
                    updated_state["scores"].append({
                        "id": updated_state["last_question_id"], 
                        "score": final_score, 
                        "feedback": feedback,
                        "llm_data": raw_llm_data 
                    })
                    updated_state["question_count"] += 1
                    
                else:
                    # JSON hatası veya skor eksikliği
                    feedback = "LLM Scoring Failed (JSON Malformed/Missing Key)."
                    print(f"ERROR: LLM Scoring JSON malformed: {scoring_result}")
            
            except Exception as e:
                print(f"CRITICAL LLM SCORING ERROR: {e}")
                # LLM başarısız olursa V1 yedekleme mantığı burada uygulanabilir.
        
        # Puanlama sonrası yeni durumu ayarla (waiting_for_next_question)
        updated_state["current_stage"] = "waiting_for_next_question"
        
        # Durumu DB'ye kaydet
        save_bot_state(updated_state)

        # 3. İki Ayrı Mesajı Oluştur ve Döndür (KRİTİK DÜZELTME)
        score_msg = f"🤖 **Score: {round(final_score, 1)}/10** 🤖 **Detailed Feedback:** *{feedback}*"
        ready_msg = "🤖 Type 'ready' to receive your next question."
        
        # Puanlama ve "ready" komutunu ayrı ayrı JSON listesi öğeleri olarak gönder
        return jsonify({"response": [score_msg, ready_msg]}), 200
    
    # 3. Durumu Kaydet ve Normal Tek Mesajı Döndür
    save_bot_state(updated_state)
    
    # Gelen yanıt zaten bir listeyse (örn: ilk karşılama), doğrudan döndür
    if isinstance(bot_response, list):
        return jsonify({"response": bot_response}), 200
    
    # Tek bir dize ise, liste içinde döndür
    return jsonify({"response": [bot_response]}), 200

@app.route('/api/add_user_question', methods=['POST'])
def add_user_question():
    """
    Kullanıcının eklediği soruyu alır, LLM'den referans cevabını üretir ve DB'ye kaydeder.
    """
    # 1. Güvenlik Kontrolü
    if 'user_id' not in session or not check_session_validity():
        return jsonify({"success": False, "message": "Authentication required."}), 401

    data = request.get_json(silent=True) or {}
    user_q_text = data.get('question_text')
    sector = data.get('sector')
    role = data.get('role')
    q_type = data.get('q_type', 'user_custom') # Varsayılan tip
    user_id = session['user_id']
    
    if not user_q_text or not sector or not role:
        return jsonify({"success": False, "message": "Missing required fields (question_text, sector, role)."}), 400

    # 2. LLM'den Referans İçerik Üretimi
    try:
        import llm_service 
        llm_content = llm_service.call_gemini_for_ref_generation(
            user_question=user_q_text,
            sector=sector,
            role=role
        )
    except Exception as e:
        print(f"LLM REF GENERATION CRITICAL ERROR: {e}")
        return jsonify({"success": False, "message": "LLM failed to generate reference content."}), 500

    if "error" in llm_content:
        return jsonify({"success": False, "message": f"LLM Error: {llm_content['error']}"}), 500
        
    # 3. Veritabanına Kayıt
    with current_app.app_context():
        try:
            new_q = UserQuestion(
                user_id=user_id,
                sector=sector,
                title=role,
                question_type=q_type,
                question_text=user_q_text, 
                llm_ref_answer=llm_content.get('ref_answer'),
                llm_content_json=json.dumps(llm_content)
            )
            db.session.add(new_q)
            db.session.commit()
            
            return jsonify({
                "success": True, 
                "message": "Question and reference answer successfully generated and saved.",
                "question_id": new_q.id
            }), 200
            
        except Exception as e:
            db.session.rollback()
            print(f"DB SAVE CRITICAL ERROR: {e}")
            return jsonify({"success": False, "message": "Database error during saving."}), 500
        
if __name__ == '__main__':
    # Flask uygulamasını çalıştırmadan önce DB'nin ve AI modelinin hazır olduğundan emin ol.
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        with app.app_context():
            db.create_all()
            interview_bot.load_intents()
            interview_bot.train_nlp_model()
            print("INFO: AI and Database initialized for standalone run.")

    app.run(debug=os.environ.get('FLASK_DEBUG') == '1')

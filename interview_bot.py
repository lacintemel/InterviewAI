import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
import nltk

import llm_service
import time
from models import db, UserQuestion, InterviewSession
DEFAULT_USER_ID = 1
# 1.2: Durum Yönetimi (State Management)
# Botun mevcut durumunu, kullanıcı bilgilerini ve skorları tutar
INITIAL_BOT_STATE = {
    # --- Faz 1: Temel Akış Verileri ---
    "current_stage": "greeting",
    "user_name": None,
    "selected_sector": None,
    "selected_title": None,

    # --- Faz 2 & 5: Skorlama ve Oturum Takibi ---
    "question_count": 0,
    "scores": [],          # Tüm skorları ve geri bildirimleri tutar
    
    # --- Faz 3 & 4: Veritabanı ve LLM Verileri ---
    "user_id": None,       # Faz 3: Hangi kullanıcının mülakat yaptığı
    "interview_data": None, # Faz 1: intents.json verisi buraya yüklenir (load_intents sırasında)
    
    # --- Faz 4: LLM ve Analiz Çekirdeği ---
    "last_question_id": None, # Sorulan son sorunun ID'si (DB_X veya LLM_Y)
    "last_llm_content": None, # Son LLM'den gelen tüm JSON çıktısı (Ref Cevap, Kriterler, vb.)
    
    # --- Yeni Puanlama Durumları (app.py için geçici veri taşıma) ---
    "current_answer": None, # Puanlanacak son kullanıcı cevabı
    "current_question_content": None, # Puanlanacak sorunun tüm içeriği (ref, keywords, criteria)

    # --- Faz 5: Kısıtlama ve Tekrar Etmeme ---
    "asked_question_ids": [], # O oturumda sorulan tüm soru ID'lerini tutar (Tekrar etmemek için)
    "interview_session_id": None ,# Faz 3: Skorlar DB'ye kaydedilirken kullanılacak Session ID'si
    "current_scenario": None ,    # Aktif senaryo metnini ve alt sorularını tutar
    "scenario_question_index": 0,
    "status": None, # Puanlama tetikleyicisi için kullanılır: WAITING_FOR_SCORING
}

def load_intents():
    try:
        with open('intents.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
            INITIAL_BOT_STATE["interview_data"] = data
            print("INFO: Intents data loaded successfully.")
    except FileNotFoundError:
        print("ERROR: intents.json file not found. Please ensure it is in the same directory.")
        exit()
    except json.JSONDecodeError:
        print("ERROR: Invalid JSON format in intents.json.")
        exit()

def get_dialogue_response(tag,current_state):
    """Dialogue management kısmından etikete (tag) karşılık gelen cevabı döndürür."""
    if current_state["interview_data"]:
        for item in current_state["interview_data"]["dialogue_management"]:
            if item["tag"] == tag:
                # Birden fazla cevap varsa rastgele birini seçebiliriz (şimdilik ilkini seçelim)
                return item["responses"][0]
    return "I am sorry, I seem to be having a technical issue." # Hata mesajı

def get_sectors(current_state):
    """JSON'dan mevcut sektör listesini döndürür."""
    if current_state["interview_data"]:
        return [s["name"] for s in current_state["interview_data"]["sectors"]]
    return []

def get_titles(sector_name,current_state):
    """Verilen sektöre ait rollerin (title) listesini döndürür."""
    if current_state["interview_data"]:
        for sector in current_state["interview_data"]["sectors"]:
            if sector["name"].lower() == sector_name.lower():
                return [r["title"] for r in sector["roles"]]
    return []
 
# 1.3: Temel Diyalog Akışı (Dialogue Manager)
def dialogue_manager(user_input, current_state):
    """Kullanıcı girdisine göre botun akışını yönetir, durumu günceller ve cevabı döndürür."""
    
    # 1. Başlangıç Kontrolleri
    stage = current_state["current_stage"]
    response_text = "I'm not sure how to respond to that. Please follow the instructions."
    
    # Durum sinyalini temizle
    current_state["status"] = None

    # --- Adım 1: Karşılama ve İsim Alma ---
    if stage == "greeting":
        current_state["user_name"] = user_input.split()[0].capitalize()
        current_state["current_stage"] = "sector_selection"
        
        # get_dialogue_response fonksiyonuna current_state iletilmelidir
        resp = get_dialogue_response("sector_prompt", current_state) 
        return resp.replace("{user_name}", current_state["user_name"]), current_state

    # --- Adım 2: Sektör Seçimi ---
    elif stage == "sector_selection":
        # get_sectors fonksiyonuna current_state iletilmelidir
        sectors = get_sectors(current_state) 
        if user_input.lower() in [s.lower() for s in sectors]:
            selected_sector = user_input.capitalize()
            
            current_state["selected_sector"] = selected_sector
            current_state["current_stage"] = "title_selection"
            
            titles = get_titles(selected_sector, current_state) # current_state iletilmelidir
            title_list = ", ".join(titles)
            
            return f"Excellent choice! Which role would you like to interview for in the {selected_sector} field? (Available: {title_list})", current_state
        else:
            # Hata durumunda bile current_state döndürülmeli
            return f"Please select a valid sector from the list: {', '.join(sectors)}.", current_state

    # --- Adım 3: Rol Seçimi (İlk Soruyu Hemen Sor) ---
    elif stage == "title_selection":
        selected_sector = current_state["selected_sector"]
        titles = get_titles(selected_sector, current_state) # current_state iletilmelidir
        
        if user_input.lower() in [t.lower() for t in titles]:
            current_state["selected_title"] = user_input.title()
            
            # --- ROL SEÇİMİ BAŞARILI: İLK SORUYU HEMEN SOR ---
            
            # 60/30/10 kuralına göre rastgele tip seçimi
            q_type_choices = ["sektor_rol_60"] * 6 + ["title_30"] * 3 + ["klasik_10"] * 1
            selected_q_type = random.choice(q_type_choices)    
            
            q_data, error = select_question_v3(current_state, selected_q_type)
            
            if error:
                return f"Error selecting question: {error}", current_state
                
            q_id = q_data["id"]
            question = q_data["question"]
            
            # Yeni Soru İçeriğini Kaydet
            current_state["last_question_id"] = q_id
            current_state["last_llm_content"] = q_data["llm_content"] 
            current_state["asked_question_ids"].append(q_id) 

            current_state["question_count"] += 1 # İlk soru sayılır

            current_state["current_stage"] = "interview_started" # Durum değiştir
            
            response_text = f"Great! The interview for the **{current_state['selected_title']}** position has begun. First Question: {question}"

            return response_text, current_state
        else:
            # Hata düzeltme: Eğer input çok uzunsa (5 kelimeden fazla), bu bir cevaptır. State bozulmuş demektir.
            if len(user_input.split()) > 5:
                # Durumu manuel olarak düzeltip kullanıcıya bildiriyoruz.
                current_state["current_stage"] = "interview_started"
                
                # Kullanıcının cevabını yoksayarak (çünkü soru içeriği kayıp olabilir), yeni soruyu sor.
                return "The system seems to have lost track of the stage. We've reset the flow. Please enter your answer to the last question now, or type 'next' to get a new question.", current_state

            # Normal hata durumu
            return f"Please select a valid role for {selected_sector} from the list: {', '.join(titles)}.", current_state
            
    # --- Adım 4: Mülakat Devam Ediyor (Cevap Bekleniyor) ---
    elif stage == "interview_started":
        
        last_q_id = current_state.get("last_question_id") 
        
        # FAZ 4.4.1: NLP Filtresi - Basit Konuşma Kontrolü
        tag, match_score = classify_simple_dialogue(user_input, current_state)

        if tag:
            # Basit niyet yakalandıysa, puanlamayı atla
            response_text = get_dialogue_response(tag, current_state) 
            
            if tag == "goodbye":
                current_state["current_stage"] = "interview_ended"
                # Faz 5.1 Kayıt Fonksiyonu burada çağrılmalıdır
                return response_text, current_state
            
            if tag == "no_answer":
                # Cevap vermedi, bir sonraki soruya geçmek için akış aşağı inmeli
                current_state["last_question_id"] = None # Puanlanacak soru kalmadı
                return response_text, current_state
            
            # 'thanks' gibi basit yanıtlar için
            return response_text, current_state

        else: 
            # Ciddi Cevap: Puanlama Sinyali Gönder
            
            if not last_q_id:
                # Normalde olmaması gereken bir durum (ilk soru sorulmamış)
                return "I haven't asked a question yet. Please wait for the question.", current_state
            
            # Puanlama için gerekli veriyi duruma kaydet
            current_state["current_answer"] = user_input
            current_state["current_question_content"] = current_state["last_llm_content"]
            
            # Puanlama işlemini app.py'ye devretmek için durumu ayarla
            # Puanlama app.py'de yapılacak. Başarılı puanlama sonrası durum WAITING_FOR_NEXT_QUESTION'a geçecek.
            current_state["status"] = 'WAITING_FOR_SCORING'
            
            # Puanlanacak soruyu temizle
            current_state["last_question_id"] = None
            
            # app.py'ye sinyal gönder
            return "SCORE_READY_SIGNAL", current_state
            
    # --- Adım 5: Puanlama Sonrası Bekleme ---
    elif stage == "waiting_for_next_question":
        
        if user_input.lower() == 'ready':
            
            # Faz 5.5: Oturumu Sonlandırma Kontrolü (KRİTİK KONTROL)
            if current_state["question_count"] >= 5: 
                # Faz 5.1 Kayıt Fonksiyonu burada çağrılmalıdır (DB'ye kaydetmek için)
                
                # Final skoru hesapla
                final_score = sum(item['score'] for item in current_state["scores"]) / len(current_state["scores"])
                current_state["current_stage"] = "interview_ended" 
                
                return f"Interview ended. Your final score is {round(final_score, 2)}/10. Thank you!", current_state
            
            # Eğer mülakat bitmediyse, yeni soru seçimine geç
            current_state["current_stage"] = "interview_started" # Yeni soru için durumu sıfırla
            
            # 60/30/10 kuralına göre rastgele tip seçimi
            q_type_choices = ["sektor_rol_60"] * 6 + ["title_30"] * 3 + ["klasik_10"] * 1
            selected_q_type = random.choice(q_type_choices)    
            
            q_data, error = select_question_v3(current_state, selected_q_type)
            
            if error:
                return f"Error selecting question: {error}", current_state
                
            q_id = q_data["id"]
            question = q_data["question"]
            
            # Yeni Soru İçeriğini Kaydet (KRİTİK: last_q_id'yi ayarlar!)
            current_state["last_question_id"] = q_id
            current_state["last_llm_content"] = q_data["llm_content"] 
            current_state["asked_question_ids"].append(q_id) 
                
            # Yeni soruyu döndür
            return f"Next Question: {question}", current_state
            
        else:
            return "Please type 'ready' to proceed to the next question.", current_state
            
    # --- Adım 6: Mülakat Sona Erdi ---
    elif stage == "interview_ended":
        # Kullanıcı 'bitir' mesajı gönderene kadar raporu görüntüleme aşamasında kalır
        return "The interview is complete. You can now log out, or type 'new' to start a new session.", current_state

    # --- Tanınmayan Durum ---
    return response_text, current_state 
vectorizer = None
tfidf_matrix = None
all_ref_texts = []
question_id_map = {}
def train_nlp_model():
    """Tüm referans cevapları toplar ve TF-IDF modelini eğitir."""
    global vectorizer, tfidf_matrix, all_ref_texts, question_id_map

    if not INITIAL_BOT_STATE["interview_data"]:
        print("ERROR: Intents data not loaded. Cannot train model.")
        return

    # Tüm referans metinleri topla
    for sector in INITIAL_BOT_STATE["interview_data"]["sectors"]:
        for role in sector["roles"]:
            for q_type, questions in role["soru_havuzu"].items():
                for q_data in questions:
                    # Sadece referans cevabı olanları ekle
                    if "ref_cevap" in q_data:
                        # Referans metni ve ilgili soru ID'sini kaydet
                        all_ref_texts.append(q_data["ref_cevap"])
                        question_id_map[q_data["id"]] = q_data["ref_cevap"]

    # İngilizce stop kelimeleri
    english_stopwords = stopwords.words('english')
    
    # TF-IDF Vectorizer'ı başlat ve metinler üzerinde eğit
    # lowercase ve İngilizce stopwords kullanımı
    vectorizer = TfidfVectorizer(stop_words=english_stopwords, lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(all_ref_texts)
    
    print(f"INFO: NLP model trained with {len(all_ref_texts)} reference answers.")
def classify_simple_dialogue(user_input, current_state):
    """
    Kullanıcı girdisini basit diyalog niyetleri (greeting, thanks, goodbye) 
    için Kosinüs Benzerliği (TF-IDF) kullanarak sınıflandırır.
    """
    # 1. Diyalog Yönetimi Kalıplarını Toplama (Patterns)
    simple_patterns = []
    tag_map = {}
    if current_state.get("interview_data"):
        for item in current_state["interview_data"]["dialogue_management"]:
            if item["tag"] in ["thanks", "no_answer", "goodbye"]:
                for pattern in item["patterns"]:
                    simple_patterns.append(pattern)
                    tag_map[pattern] = item["tag"]
                    
    if not simple_patterns:
        return None, 0.0 # Basit niyet yoksa atla
    
    # 2. Basit Kalıplar Üzerinde Yeni Bir Vektörizasyon Yapılandırması
    
    # Tüm basit kalıpları ve kullanıcı girdisini birleştir
    all_texts = simple_patterns + [user_input]
    
    # Geçici bir TF-IDF modeli eğit 
    temp_vectorizer = TfidfVectorizer(stop_words=stopwords.words('english'), lowercase=True)
    temp_tfidf_matrix = temp_vectorizer.fit_transform(all_texts)
    
    # Kullanıcı girdisinin vektörü (en son eleman)
    user_vec = temp_tfidf_matrix[-1]
    
    # Basit kalıpların vektörleri (ilk N eleman)
    pattern_matrix = temp_tfidf_matrix[:-1]

    # Kosinüs Benzerliği hesapla
    cosine_scores = cosine_similarity(user_vec, pattern_matrix)[0]
    
    # En yüksek skoru bul
    best_score = 0.0
    best_tag = None
    
    for score, pattern in zip(cosine_scores, simple_patterns):
        if score > best_score:
            best_score = score
            best_tag = tag_map[pattern]
            
    # Eşik Değeri (Threshold)
    THRESHOLD = 0.5 
    
    if best_score > THRESHOLD:
        return best_tag, best_score
        
    return None, 0.0 

def evaluate_answer_v1(user_answer, question_id):

    """ Kullanıcının cevabını (V1 - Yedek Sistem) Kosinüs Benzerliği ile puanlar. """
    if question_id not in question_id_map:
        return 0.0, "No reference answer found for this question."

    # 1. Kullanıcı cevabını vektörleştirme
    user_vec = vectorizer.transform([user_answer])
    
    # 2. Referans cevabın indeksini bulma
    ref_answer = question_id_map[question_id]
    try:
        ref_index = all_ref_texts.index(ref_answer)
    except ValueError:
        return 0.0, "Evaluation error: Reference index not found."

    # 3. Kosinüs Benzerliği hesaplama 
    cosine_scores = cosine_similarity(user_vec, tfidf_matrix)
    
    # 4. Kendi referans cevabındaki skoru al
    score = cosine_scores[0, ref_index] * 100 

    # FAZ 4.8: Alakasızlık Filtresi (Threshold < 10)
    if score < 10:
        return 0.0, "irrelevant" 

    # 5. Geri Bildirim Üretimi (Faz 2.4)
    feedback = "Your answer shows some basic understanding of the concept."
    if score >= 70:
        feedback = "Excellent! Your answer is highly relevant and detailed."
    elif score >= 40:
        feedback = "Good answer, but you might want to elaborate on the key terms."

    return round(score / 10, 1), feedback 

def evaluate_answer_v2_llm(user_answer: str, llm_content: dict) -> tuple[float, str, dict]:
    """
    Kullanıcının cevabını, LLM'den gelen referans cevap ve kriterlere göre 
    tekrar LLM'i kullanarak puanlar ve detaylı geri bildirim üretir.
    """
    import llm_service 

    ref_answer = llm_content.get("ref_answer", "N/A")
    keywords = llm_content.get("keywords", [])
    criteria = llm_content.get("criteria", {})
    
    if not ref_answer or not keywords:
        return 0.0, "LLM scoring failed: Missing reference content.", {}

    llm_score_data = llm_service.call_gemini_for_scoring(
            user_answer=user_answer,
            ref_answer=ref_answer,
            keywords=keywords,
            criteria=criteria
        )

    if "error" in llm_score_data:
        return 0.0, f"LLM Scoring API Error: {llm_score_data['error']}", {}

    try:
        # Ana Skoru çıkar (Beklenen 0-10 arası)
        main_score = llm_score_data["final_score"]
        # Detaylı geri bildirimi çıkar
        feedback = llm_score_data["detailed_feedback"]
        
        # Faz 4.5 için detaylı skorları döndür
        return main_score, feedback, llm_score_data
        
    except KeyError as e:
        return 0.0, f"LLM Scoring JSON Error: Missing key {e}", {}
        
    except Exception as e:
        return 0.0, f"LLM Scoring Error: {e}", {}
        
def select_question_v3(current_state, q_type: str):
    """
    LLM API'sini kullanarak dinamik soru, referans cevap ve kriter üretir.
    Önce veritabanı önbelleğini kontrol eder, yoksa LLM'den üretir ve kaydeder.
    Aynı oturumda sorulan soruları tekrar etmez.
    """
    sector_name = current_state["selected_sector"]
    title_name = current_state["selected_title"]
    user_id = current_state.get("user_id", DEFAULT_USER_ID) 
    
    if not sector_name or not title_name:
        return None, "Error: Role not selected in bot state."

    # 1. FAZ 5: Aynı Oturumda Tekrar Etme Kontrolü
    asked_ids = current_state.get("asked_question_ids", [])
    
    # Sadece veritabanından gelen (DB_) ID'lerini filtrele
    db_id_list = []
    for id_str in asked_ids:
        if id_str.startswith('DB_'):
            try:
                db_id_list.append(int(id_str.split('_')[1]))
            except ValueError:
                continue

    # Senaryo Kontrolü (Scenario Flow)
    if current_state["scenario_question_index"] > 0:
        scenario_data = current_state["current_scenario"]
        # current_scenario index'i 1'den başlar, bu yüzden 0-tabanlıya çevir
        q_index = current_state["scenario_question_index"] - 1 
        
        if q_index < len(scenario_data["questions"]):
            # Senaryonun bir sonraki sorusunu döndür
            q_obj = scenario_data["questions"][q_index]
            
            # Güncel durumu ilerlet
            current_state["scenario_question_index"] += 1
            
            # Veri yapısını tekil soru formatına çevirerek döndür
            q_id = f"SCN_{scenario_data['scenario_id']}_{q_obj['q_number']}"
            return {
                "id": q_id, 
                "question": f"(Scenario: {scenario_data['scenario_text'][:50]}...)\n**Case Study Q{q_obj['q_number']}:** {q_obj['question_text']}",
                "llm_content": {
                    "question": q_obj["question_text"],
                    "ref_answer": q_obj["ref_answer"],
                    "keywords": q_obj["keywords"],
                    "criteria": q_obj["criteria"]
                }
            }, None
        else:
            # Senaryo bitti, durumu sıfırla ve normal akışa geç
            current_state["current_scenario"] = None
            current_state["scenario_question_index"] = 0
            # Bu noktada normal soru üretimine düşer (kodun geri kalanına devam eder)
            
    # Senaryo Başlatma Kontrolü (Örn: Her 4 soruda bir veya rastgele)
    # Basit bir kontrol: 4, 8, 12, ... sorularda senaryo başlat.
    if current_state["question_count"] % 4 == 0 and current_state["question_count"] > 0:
        
        # LLM'den senaryo üretimi çağrısı
        print(f"INFO: Generating new Scenario for {sector_name}/{title_name}...")
        scenario_content = llm_service.call_gemini_for_scenario(sector_name, title_name)

        if "error" in scenario_content:
            print(f"ERROR: Scenario generation failed: {scenario_content['error']}. Falling back to single question.")
            # Hata durumunda normal akışa devam eder (kodun geri kalanına düşer)
        else:
            # Senaryo başarılı: Durumu güncelle ve ilk soruyu döndür
            current_state["current_scenario"] = scenario_content
            current_state["scenario_question_index"] = 1 
            
            # Şimdi yeniden çağırarak ilk senaryo sorusunu döndür (rekürsif çağrı)
            return select_question_v3(current_state, q_type)
            
    # 2. FAZ 4.1: Önbellekleme Kontrolü (Veritabanından Çek)
    cached_q = UserQuestion.query.filter(
        UserQuestion.sector == sector_name, 
        UserQuestion.title == title_name,
        UserQuestion.question_type == q_type,
        UserQuestion.id.notin_(db_id_list) # <-- Hariç Tutma Koşulu
    ).order_by(db.func.random()).first()
    
    if cached_q:
        # Önbellekte bulundu: Hızlı ve ucuz!
        
        # Faz 4.4: DB'deki tam JSON içeriğini yükle
        try:
            full_llm_content = json.loads(cached_q.llm_content_json)
        except (TypeError, json.JSONDecodeError):
            # JSONDecodeError veya alan None ise, yedek veriyi kullan
            full_llm_content = {
                "question": cached_q.question_text, 
                "ref_answer": cached_q.llm_ref_answer,
                "keywords": ["default", "keywords", "missing"], 
                "criteria": {"eq_focus": 0, "star_focus": 0, "culture_focus": 0} 
            }
            
        return {
            "id": f"DB_{cached_q.id}", 
            "question": cached_q.question_text,
            "llm_content": full_llm_content 
        }, None

    # 3. FAZ 4.3: Önbellekte Yoksa, LLM'den Üret (Yeni Üretim)
    
    # LLM servisini çağır (Tekil JSON çıktısı bekliyoruz)
    content = llm_service.call_gemini_for_content(sector_name, title_name, q_type)
    
    if "error" in content:
        # LLM başarısız olursa
        return None, f"LLM content generation failed: {content['error']}"
    
    # 4. FAZ 4.7: Yeni Üretilen Soruyu Veritabanına Kaydet (Otonom Eğitim)
    try:
        new_q = UserQuestion(
            user_id=user_id, 
            sector=sector_name,
            title=title_name,
            question_type=q_type,
            question_text=content['question'],
            llm_ref_answer=content['ref_answer'] 
            ,llm_content_json=json.dumps(content)
        )
        db.session.add(new_q)
        db.session.commit() 
    except Exception as e:
        print(f"HATA: Yeni soru DB'ye kaydedilemedi: {e}")
        
    # 5. Veriyi döndür
    return {
        "id": f"LLM_{int(time.time())}", 
        "question": content["question"],
        "llm_content": content 
    }, None
    
def save_interview_session(current_state):
    """
    Mülakat oturumunun final skorlarını (Faz 5.1) ve uyumluluk skorlarını (Faz 4.5) 
    hesaplar ve veritabanına kaydeder.
    """
    scores = current_state.get("scores", [])
    if not scores:
        return None, "No scores to save.", 0.0

    # 1. Ortalama Skorları Hesapla (Faz 5.1)
    total_main_score = 0
    total_weighted_eq = 0
    total_weighted_star = 0
    total_weighted_culture = 0
    
    valid_count = len(scores)
    
    if valid_count == 0:
        return None, "No valid scores to save.", 0.0

    # 4.5: Kurumsal Uyumluluk Puanlaması (Ağırlıklı Ortalama)
    for item in scores:
        total_main_score += item.get('score', 0) 
        
        llm_data = item.get('llm_data', {})            
        llm_question_content = current_state["last_llm_content"] 
        
        criteria_focus = llm_question_content.get('criteria', {}) 
        
        eq_weight = criteria_focus.get('eq_focus', 0) / 5
        star_weight = criteria_focus.get('star_focus', 0) / 5
        culture_weight = criteria_focus.get('culture_focus', 0) / 5
        
        crit_scores = llm_data.get('criteria_scores', {})
        candidate_clarity = crit_scores.get('structure_clarity', 0)
        candidate_relevance = crit_scores.get('relevance_coverage', 0) 
        
        avg_candidate_crit_score = (candidate_clarity + candidate_relevance) / 2
        
        total_weighted_eq += avg_candidate_crit_score * eq_weight
        total_weighted_star += avg_candidate_crit_score * star_weight
        total_weighted_culture += avg_candidate_crit_score * culture_weight
        
    # Ortalama Final Skorlar (0-10)
    avg_final_score = round(total_main_score / valid_count, 2)
    
    # Uyumluluk Skorları:
    avg_eq_score = round(total_weighted_eq / valid_count, 2)
    avg_star_score = round(total_weighted_star / valid_count, 2)
    avg_culture_score = round(total_weighted_culture / valid_count, 2)

    # 2. Veritabanına Kaydet (Faz 5.1)
    try:
        new_session = InterviewSession(
            user_id=current_state["user_id"], 
            role=current_state["selected_title"],
            final_score=avg_final_score,
            eq_score=avg_eq_score,
            star_score=avg_star_score,
            culture_score=avg_culture_score
        )
        db.session.add(new_session)
        db.session.commit()
        
        # Session ID'yi durumu kaydetmek için döndür
        current_state["interview_session_id"] = new_session.id
        
        return new_session.id, f"Session saved with ID: {new_session.id}", avg_final_score

    except Exception as e:
        db.session.rollback()
        return None, f"Database save error: {e}", 0.0

# Ana Çalıştırma Döngüsü
if __name__ == "__main__":
    # Bu blok, sadece dosya doğrudan çalıştırıldığında (Flask olmadan) test amaçlı çalışır.
    load_intents()
    train_nlp_model()
    
    current_state = INITIAL_BOT_STATE.copy()
    current_state["user_id"] = DEFAULT_USER_ID # Test için
    
    print("\n🤖 AI Interview Coach: Welcome! I am your interview simulator.")
    
    # Karşılama mesajını ver
    initial_response = get_dialogue_response("greeting",current_state)
    print(f"🤖 AI Interview Coach: {initial_response}")
    
    while True:
        user_input = input("👤 You: ")
        
        if user_input.lower() in ["exit", "quit"]:
            print("🤖 AI Interview Coach: Thank job for your time. Goodbye!")
            break
        
        # Kullanıcı girdisini yöneticiye gönder
        bot_response, updated_state = dialogue_manager(user_input, current_state)
        current_state = updated_state # Durumu güncelle
        
        # Puanlama sinyalini yakala
        if bot_response == "SCORE_READY_SIGNAL":
            print(f"INFO: Scoring signal detected. Calling LLM service...")
            
            # --- Bu kısım normalde app.py'de olur, burada test simülasyonu yapılır ---
            user_answer = current_state.get('current_answer', user_input)
            q_content = current_state.get('current_question_content', {})
            
            if q_content.get('ref_answer'):
                # LLM çağrısı simülasyonu
                print("--- LLM Puanlama Simülasyonu (Gerçek LLM çağrısı bekleniyor) ---")
                
                # Gerçek LLM çağrısı yerine bir placeholder
                score = random.uniform(5.0, 9.5)
                feedback = "Simulated Feedback: Excellent answer structure and coverage of key terms like 'Kafka' and 'Idempotency'."
                
                # 1. Mesaj: Puan ve Geri Bildirim
                response_part1 = f"🤖 **Score: {round(score, 1)}/10**\n🤖 **Feedback:** *{feedback}*"
                
                # 2. Mesaj: Ready Komutu
                response_part2 = "🤖 Type 'ready' to receive your next question."
                
                # İki ayrı mesaj olarak göster
                print(response_part1)
                print(response_part2)
                
                # Skoru kaydet (bu, app.py'de yapılacaktı, burada manuel yapıyoruz)
                current_state["scores"].append({
                    "id": current_state["last_question_id"], 
                    "score": score, 
                    "feedback": feedback,
                    "llm_data": {} 
                })
                current_state["question_count"] += 1

                # Simülasyon sonrası durumu tekrar waiting'e al (app.py'de zaten bu yapılıyor)
                current_state["current_stage"] = "waiting_for_next_question"
            
        else:
            # Normal yanıtları göster
            print(f"🤖 AI Interview Coach: {bot_response}")

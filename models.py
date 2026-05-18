from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

db = SQLAlchemy()

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    
    # İlişkiler
    questions = db.relationship('UserQuestion', backref='author', lazy=True)
    sessions = db.relationship('InterviewSession', backref='interviewer', lazy=True)
    states = db.relationship('InterviewState', backref='user_state', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'

# --- Mevcut Soru Havuzu Modeli ---
class UserQuestion(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    sector = db.Column(db.String(50), nullable=False)
    title = db.Column(db.String(50), nullable=False)
    question_type = db.Column(db.String(50), nullable=False) # 'sektor_rol_60', 'title_30', 'klasik_10', 'user_custom'
    question_text = db.Column(db.Text, nullable=False)
    llm_ref_answer = db.Column(db.Text) # LLM'in ürettiği referans cevap
    llm_content_json = db.Column(db.Text) # LLM'in ürettiği tam JSON içeriği (keywords, criteria, etc.)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# --- LLM Oturum Durum Modeli (Çerez Aşımı Çözümü) ---
class InterviewState(db.Model):
    """
    Kullanıcının mevcut mülakat durumunu (bot_state) veritabanında saklar.
    Bu, Flask çerezinin boyut limitini aşmasını engeller.
    """
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    # state_data: interview_bot.INITIAL_BOT_STATE'in JSON string'i olarak depolandığı alan (app.py'de beklenen isim!)
    state_data = db.Column(db.Text, nullable=False) 
    last_updated = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

# --- Mülakat Oturumu Skor Modeli (Faz 5.1) ---
class InterviewSession(db.Model):
    """
    Tamamlanmış mülakat oturumlarının final skorlarını kaydeder.
    """
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    role = db.Column(db.String(50), nullable=False)
    final_score = db.Column(db.Float) # Ortalama teknik skor
    eq_score = db.Column(db.Float)    # Kurumsal uyum: EQ
    star_score = db.Column(db.Float)  # Kurumsal uyum: STAR
    culture_score = db.Column(db.Float) # Kurumsal uyum: Kültür
    started_at = db.Column(db.DateTime, default=datetime.utcnow)

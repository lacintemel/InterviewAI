# llm_service.py

import os
import time
import json
from google import genai
from google.genai import types
from google.genai.errors import APIError

# API Anahtarını Ortam Değişkeninden Al
try:
    client = genai.Client() # SDK, GEMINI_API_KEY'i otomatik olarak bulur
except Exception as e:
    # Anahtar bulunamazsa hata verir
    print("FATAL ERROR: Gemini API key not found. Please set the GEMINI_API_KEY environment variable.")
    exit()

MODEL_NAME = 'gemini-2.5-flash' # Hız ve maliyet etkinliği için Flash modeli ideal

# FAZ 4.1: Hata Yönetimi ve Tekrar Deneme Mekanizması
def call_gemini_with_retry(prompt: str, max_retries: int = 3, retry_delay: int = 5) -> str:
    """
    LLM API'sini çağırır ve hata durumunda belirli sayıda tekrar dener.
    """
    
    # Hata durumunda yeniden dener
    for attempt in range(max_retries):
        try:
            # LLM'i çağır
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    # Çıktı formatının JSON olmasını isteyeceğiz (Faz 4.2'de zorunlu kılınacak)
                    response_mime_type="text/plain" # Şimdilik text olarak bırakıyoruz
                )
            )
            
            # Cevap başarılıysa döndür
            return response.text.strip()

        except APIError as e:
            # API hatası (kota, anahtar hatası vb.)
            print(f"API Error on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                # Son deneme de başarısızsa hata fırlat
                return f"ERROR: LLM API failed after {max_retries} attempts."
        
        except Exception as e:
            # Diğer hatalar
            print(f"An unexpected error occurred: {e}")
            return "ERROR: An unexpected error occurred during LLM call."
            
    return "ERROR: Final retry failed."

# Test Fonksiyonu (Başarılı Bağlantıyı Kontrol Etmek İçin)
def test_connection():
    """Basit bir test sorgusu gönderir."""
    test_prompt = "Say only 'Connection Successful'."
    response = call_gemini_with_retry(test_prompt, max_retries=1)
    
    if "Connection Successful" in response:
        print("INFO: Gemini API connection test passed successfully!")
        return True
    else:
        print(f"WARNING: Gemini API test failed. Response: {response[:50]}...")
        return False
# FAZ 4.2: Prompt Şablonu Taslağı
SCORING_SYSTEM_INSTRUCTION = """
You are an expert HR Interviewer AI specialized in grading technical and behavioral interview answers.
Your task is to analyze a candidate's answer against the provided reference answer, key criteria, and keywords.
Your output MUST be a valid JSON object. DO NOT include any explanatory text outside the JSON block.

The output JSON MUST contain the following keys:
1. "final_score": [Scale 0-10, float] The final overall score of the candidate's answer.
2. "detailed_feedback": [String] A detailed, constructive paragraph on strengths and weaknesses.
3. "criteria_scores": A dictionary containing detailed scores (Scale 0-10):
    - "technical_accuracy": How accurate and detailed the technical content was.
    - "structure_clarity": How well the answer was structured (especially if STAR method was requested).
    - "relevance_coverage": How relevant the answer was to the question and how many keywords were covered.
4. "keyword_hit_rate": [Integer] Count of provided keywords successfully identified in the candidate's answer.
"""
SCENARIO_SYSTEM_INSTRUCTION = """
You are an expert HR Interviewer AI specializing in creating realistic technical case studies (Scenario Simulations) for specific job roles.
Your task is to generate one scenario and 3 corresponding, detailed questions to assess the candidate's problem-solving skills, prioritization, and technical depth.
Your output MUST be a valid JSON object. DO NOT include any explanatory text outside the JSON block.

The output JSON MUST contain the following keys:
1. "scenario_id": [String] A unique ID for the scenario (e.g., "SCN_ENG_001").
2. "scenario_text": [String] The detailed description of the case study.
3. "questions": [List of Objects] A list containing exactly 3 detailed questions. Each question object MUST contain:
    - "q_number": [Integer] 1, 2, or 3.
    - "question_text": [String] The question related to the scenario.
    - "ref_answer": [String] A detailed, expert reference answer for this specific question.
    - "keywords": [List of Strings] 5-10 technical/behavioral keywords expected in a good answer.
    - "criteria": [Dictionary] Detailed instructions for scoring (same format as single questions, focusing on EQ/STAR/Culture).
"""
SYSTEM_INSTRUCTION = """
You are an expert HR Interviewer AI. Your task is to generate one interview question and the corresponding analysis criteria based on the user's requested role and question type.
Your output MUST be a valid JSON object. DO NOT include any explanatory text outside the JSON block.

The output JSON MUST contain the following keys:
1. "question": The question text to be asked to the candidate.
2. "ref_answer": A detailed, expert reference answer required for accurate scoring.
3. "keywords": A list of 5-10 technical/behavioral keywords expected in a good answer.
4. "criteria": A dictionary containing detailed instructions for scoring:
    - "eq_focus": [Scale 1-5] A rating of how much this question focuses on Emotional Intelligence (e.g., conflict, stress).
    - "star_focus": [Scale 1-5] A rating of how much this question requires the STAR method (Situation, Task, Action, Result).
    - "culture_focus": [Scale 1-5] A rating of how much this question tests corporate culture alignment (e.g., teamwork, innovation).
"""

def generate_interview_content_prompt(sector: str, role: str, q_type: str) -> str:
    """
    LLM'den tek bir JSON çıktısı almayı sağlayan Prompt'u oluşturur.
    """
    
    # Kullanılacak Soru Tipi Oranlarına Göre Talimat
    if q_type == "sektor_rol_60":
        focus = f"Generate a detailed, technical question focused on general {sector} concepts and common {role} methodologies."
    elif q_type == "title_30":
        focus = f"Generate a very specific, hard question focused ONLY on the {role}'s specialized technical skills and complex problems."
    else: # klasik_10
        focus = f"Generate a classic, open-ended behavioral question for a candidate in the {sector} field."

    
    prompt = f"""
    ROLE: {role} in the {sector} sector.
    QUESTION TYPE: {q_type} (Targeting 60/30/10 split).
    INSTRUCTION: {focus}

    Strictly adhere to the JSON output format.
    """
    return prompt
def call_gemini_for_content(sector: str, role: str, q_type: str, max_retries: int = 3) -> dict:
    """
    LLM'den yapılandırılmış JSON içeriği ister.
    """
    prompt = generate_interview_content_prompt(sector, role, q_type)
    
    # Faz 4.2: Tekil, Optimize Çağrı
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[SYSTEM_INSTRUCTION, prompt], # System Instruction'ı ekliyoruz
                config=types.GenerateContentConfig(
                    # ÇIKTI FORMATINI KESİNLİKLE JSON OLARAK ZORLUYORUZ
                    response_mime_type="application/json" 
                )
            )
            
            # Gelen JSON string'ini Python sözlüğüne çevirip döndür
            return json.loads(response.text.strip())

        except APIError as e:
            # Hata yönetimi
            # ... [Hata ve tekrar deneme mantığı burada kalır] ...
            pass
        except json.JSONDecodeError:
            # LLM bazen hatalı JSON üretebilir, bu durumda tekrar denemeliyiz.
            print(f"JSON Decode Error on attempt {attempt + 1}. Retrying...")
            time.sleep(5)
    
    return {"error": "Failed to generate structured content after retries."}

def call_gemini_for_scoring(user_answer: str, ref_answer: str, keywords: list, criteria: dict, max_retries: int = 3) -> dict:
    """
    LLM'den yapılandırılmış JSON puanlama çıktısı ister.
    """
    prompt = f"""
    --- QUESTION CONTEXT ---
    REFERENCE ANSWER: {ref_answer}
    KEY CRITERIA: {json.dumps(criteria)}
    EXPECTED KEYWORDS: {', '.join(keywords)}
    
    --- CANDIDATE'S ANSWER ---
    ANSWER: {user_answer}
    
    INSTRUCTION: Using the SCORING_SYSTEM_INSTRUCTION, provide a comprehensive score and feedback.
    """

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[SCORING_SYSTEM_INSTRUCTION, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            return json.loads(response.text.strip())

        except APIError as e:
            print(f"Scoring API Error on attempt {attempt + 1}: {e}")
            time.sleep(5)
        except json.JSONDecodeError:
            print(f"Scoring JSON Decode Error on attempt {attempt + 1}. Retrying...")
            time.sleep(5)

    return {"error": "Failed to generate structured scoring content after retries."}

def call_gemini_for_scenario(sector: str, role: str, max_retries: int = 3) -> dict:
    """
    LLM'den tam bir Vaka Çalışması Senaryosu (Scenario Simulation) ister.
    """
    prompt = f"""
    ROLE: {role} in the {sector} sector.
    INSTRUCTION: Generate a comprehensive scenario and 3 related questions suitable for a mid-to-senior level candidate.
    
    Strictly adhere to the SCENARIO_SYSTEM_INSTRUCTION JSON output format.
    """
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[SCENARIO_SYSTEM_INSTRUCTION, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json" 
                )
            )
            return json.loads(response.text.strip())

        except APIError as e:
            print(f"Scenario API Error on attempt {attempt + 1}: {e}")
            time.sleep(5)
        except json.JSONDecodeError:
            print(f"Scenario JSON Decode Error on attempt {attempt + 1}. Retrying...")
            time.sleep(5)
    
    return {"error": "Failed to generate structured scenario content after retries."}

def call_gemini_for_ref_generation(user_question: str, sector: str, role: str, max_retries: int = 3) -> dict:
    """
    Kullanıcının girdiği soruya karşılık LLM'den referans cevap ve kriterleri ister.
    Bu, Faz 4.2'deki SYSTEM_INSTRUCTION'ı kullanır.
    """
    
    # Faz 4.2'den türetilen Prompt
    prompt = f"""
    ROLE: {role} in the {sector} sector.
    USER-SUPPLIED QUESTION: "{user_question}"
    INSTRUCTION: Analyze the question above. Generate the required "ref_answer", "keywords", and "criteria" that an expert candidate should provide.
    
    Strictly adhere to the JSON output format defined in the SYSTEM_INSTRUCTION.
    """

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[SYSTEM_INSTRUCTION, prompt], # SYSTEM_INSTRUCTION'ı kullanıyoruz
                config=types.GenerateContentConfig(
                    response_mime_type="application/json" 
                )
            )
            return json.loads(response.text.strip())

        except APIError as e:
            print(f"Ref Gen API Error on attempt {attempt + 1}: {e}")
            time.sleep(5)
        except json.JSONDecodeError:
            print(f"Ref Gen JSON Decode Error on attempt {attempt + 1}. Retrying...")
            time.sleep(5)
    
    return {"error": "Failed to generate structured reference content after retries."}
if __name__ == '__main__':
    #test_connection()
    print("\n--- Testing Structured Content Generation (Faz 4.2) ---")
    content = call_gemini_for_content("Engineering", "Software Developer", "title_30")
    
    if "question" in content:
        print("SUCCESS! Received structured JSON content:")
        print(json.dumps(content, indent=2))
    else:
        print("FAILURE! Could not get structured content.")
import re
import joblib
import numpy as np
import PyPDF2
from docx import Document
import spacy
from io import BytesIO
from typing import List, Dict, Any
import os

# ======================================
# HYBRID NLP — LIGHTWEIGHT LOCAL LLM
# ======================================
USE_LLM = True   # Turn ON/OFF hybrid mode

try:
    from fastembed import TextEmbedding
    import onnxruntime as ort
    llm_enabled = True
except Exception:
    llm_enabled = False
    USE_LLM = False

# Load small ONNX model for fast inference (Qwen2.5 0.5B or LLaMA small)
LLM_MODEL_PATH = "models/qwen2.5-mini.onnx"   # <-- PUT YOUR MODEL HERE

llm_session = None
if USE_LLM and llm_enabled and os.path.exists(LLM_MODEL_PATH):
    try:
        llm_session = ort.InferenceSession(LLM_MODEL_PATH)
    except Exception:
        llm_session = None
        USE_LLM = False
else:
    # If the model file is not present, force-disable LLM mode.
    USE_LLM = False

# ===========================
# LOAD SPACY + ML MODELS
# ===========================
MODEL_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\xgboost_model.pkl"
TFIDF_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\tfidf_vectorizer.pkl"
LABEL_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\label_encoder.pkl"

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
tfidf_vectorizer = joblib.load(TFIDF_PATH) if os.path.exists(TFIDF_PATH) else None
label_encoder = joblib.load(LABEL_PATH) if os.path.exists(LABEL_PATH) else None

try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None

# ===========================
# CATEGORY SKILLS DICTIONARY
# ===========================
category_keywords = {
    "IT Infrastructure": {
        "python", "java", "c++", "sql", "html", "css", "javascript", "react", "angular", "node.js",
        "express.js", "mongoDB", "flask", "django", "fastapi", "kubernetes", "docker", "linux", "devops", "git",
        "agile methodology", "scrum", "ci/cd", "cloud computing", "aws", "google cloud platform (gcp)",
        "microsoft azure", "serverless architecture", "lambda functions", "microservices", "api integration",
        "restful apis", "graphql", "socket.io", "websockets", "web development", "backend development",
        "frontend development", "full-stack development", "software development", "mobile development",
        "ios development", "android development"
    },
    "Software Development": {
        "python", "java", "c++", "c#", "ruby", "go", "javascript", "typescript", "html", "css", "react", "angular",
        "vue.js", "node.js", "flask", "django", "spring boot", "express.js", "php", "laravel", "dotnet", ".net core",
        "api development", "microservices", "docker", "kubernetes", "git", "github", "gitlab", "bitbucket",
        "agile", "scrum", "jira", "test-driven development", "unit testing", "integration testing"
    },
    "Business Operations": {
        "project management", "communication", "strategy", "business development", "sales", "product management",
        "market research", "customer development", "lean startup", "crm", "hubspot", "zendesk", "intercom",
        "microsoft dynamics", "erp systems", "sap", "oracle", "microsoft excel", "content strategy"
    },
    "Communications": {
        "content marketing", "email marketing", "social media marketing", "seo", "sem", "ppc",
        "google analytics", "facebook ads", "linkedin ads", "copywriting", "editing", "proofreading"
    },
    "Digital Marketing": {
        "digital campaigns", "email automation", "content calendar", "google ads", "facebook pixel", "tiktok ads",
        "influencer marketing", "hubspot", "semrush", "ahrefs", "buffer", "hootsuite", "campaign reporting",
        "marketing automation", "klaviyo", "mailchimp"
    },
    "Cybersecurity": {
        "cybersecurity", "network security", "firewalls", "encryption", "malware analysis",
        "penetration testing", "forensics", "incident response", "threat intelligence", "siem",
        "identity and access management", "mfa", "iam", "digital forensics", "zero trust", "vulnerability scanning"
    },
    "Law": {
        "legal research", "contract law", "corporate governance", "compliance", "regulatory frameworks",
        "intellectual property", "litigation", "civil law", "criminal law", "trademark law", "case analysis",
        "legal writing", "lexisnexis", "westlaw"
    },
    "UI/UX & Digital Design": {
        "figma", "sketch", "adobe xd", "invision", "wireframing", "prototyping", "responsive design",
        "user research", "ux/ui design", "accessibility", "interaction design", "material design",
        "illustrator", "photoshop", "adobe creative suite"
    },
    "Engineering": {
        "mechanical", "hardware", "matlab", "simulation", "design", "electrical", "robotics", "circuit design",
        "system architecture", "embedded systems", "autocad", "solidworks", "control systems", "mechatronics"
    },
    "Art & Design": {
        "adobe photoshop", "illustrator", "indesign", "figma", "sketch", "adobe premiere pro", "after effects",
        "video editing", "audio editing", "animation", "motion graphics", "wireframing", "prototyping",
        "typography", "color theory", "layout design"
    },
    "Science": {
        "data analysis", "statistics", "research", "qualitative analysis", "quantitative analysis", "spss", "r",
        "pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", "data visualization", "data mining",
        "predictive analytics", "descriptive analytics", "prescriptive analytics", "nlp", "text mining"
    },
    "Healthcare": {
        "medical data analysis", "epidemiology", "clinical research", "biostatistics", "patient management",
        "electronic health records", "health informatics", "medical imaging", "ocr", "speech recognition"
    },
    "Sales and Marketing": {
        "lead generation", "salesforce", "hubspot", "customer relationship management (crm)",
        "email marketing", "digital marketing", "campaign management", "conversion rate optimization", "a/b testing"
    },
    "Social Media": {
        "social media strategy", "content planning", "hashtag research", "social media ads", "instagram analytics",
        "facebook business manager", "tiktok growth", "community management", "influencer collaboration",
        "brand engagement"
    },
    "Banking and Finance": {
        "finance", "accounting", "data warehousing", "etl", "power bi", "reporting", "analytics",
        "forecasting", "risk analysis", "compliance", "investment analysis", "financial modeling"
    },
    "Hospitality": {
        "customer support", "technical support", "ticketing systems", "servicenow", "hospitality management",
        "event planning", "reservation systems", "point of sale (pos)", "food and beverage service"
    },
    "Education": {
        "teaching", "curriculum development", "instructional design", "e-learning",
        "learning management systems", "moodle", "blackboard", "educational research", "assessment", "content creation"
    },
    "Transportation": {
        "logistics", "supply chain", "fleet management", "route optimization", "dispatching",
        "gps systems", "transportation planning", "warehouse management"
    },
    "Construction": {
        "construction management", "project planning", "autocad", "site supervision", "blueprint reading",
        "contractor coordination", "building codes", "architecture"
    },
    "Agriculture": {
        "crop management", "soil science", "irrigation", "agronomy", "precision agriculture", "farming",
        "livestock management", "sustainable agriculture", "agricultural engineering"
    },
    "Human Resources": {
        "recruitment", "hr analytics", "performance appraisal", "training & development", "payroll", "labour law",
        "compensation", "employee relations", "talent acquisition", "hrms", "interviewing", "job evaluation"
    },
    "Data & Analytics": {
        "data analysis", "sql", "power bi", "python", "r", "excel", "tableau", "dashboards", "data wrangling",
        "data cleaning", "machine learning", "statistics", "matplotlib", "seaborn", "data storytelling"
    }
}

edu_keywords = {
    "bachelor", "master", "phd", "mba", "msc", "bsc", "m.eng", "b.eng",
    "degree", "diploma", "certificate", "associate", "graduate", "undergraduate",
    "postgraduate", "higher education", "vocational", "training", "apprenticeship",
}


# ===========================
# TEXT EXTRACTION HELPERS
# ===========================

def _safe_import_ocr():
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        from PIL import Image
        return pytesseract, convert_from_bytes, Image
    except ImportError as e:
        print(f"OCR Import Error: {e}")
        return None, None, None
    except Exception as e:
        print(f"OCR Setup Error: {e}")
        return None, None, None


def _ocr_image_to_text(pytesseract, image, lang: str = "eng") -> str:
    try:
        # Improve OCR accuracy via preprocessing
        if hasattr(image, "convert"):
            image = image.convert("RGB")

        try:
            from PIL import ImageOps, ImageFilter

            # 1) Grayscale
            gray = ImageOps.grayscale(image)

            # 2) Auto-contrast
            gray = ImageOps.autocontrast(gray)

            # 3) Upscale a bit (helps small fonts)
            scale = 2
            gray = gray.resize((gray.width * scale, gray.height * scale))

            # 4) Light denoise + sharpen
            gray = gray.filter(ImageFilter.MedianFilter(size=3))
            gray = gray.filter(ImageFilter.SHARPEN)

            # 5) Binarize (simple threshold)
            bw = gray.point(lambda x: 255 if x > 160 else 0, mode="1")
        except Exception as e:
            print(f"Image preprocessing warning: {e}")
            bw = image

        # Use a more OCR-friendly config
        # - oem 3: default engine (LSTM + legacy)
        # - psm 4/6: 4 works better for multi-column docs; fallback to 6
        # - preserve_interword_spaces=1: keep spacing in resumes
        base_cfg = "--oem 3 -c preserve_interword_spaces=1"

        for psm in (4, 6):
            config = f"{base_cfg} --psm {psm}"
            try:
                txt = pytesseract.image_to_string(bw, lang=lang, config=config) or ""
                if txt and len(txt.strip()) >= 40:
                    return txt
            except Exception as e:
                print(f"Tesseract execution error (psm={psm}): {e}")

        # Last attempt
        return pytesseract.image_to_string(bw, lang=lang, config=f"{base_cfg} --psm 6") or ""
    except Exception as e:
        print(f"OCR Image-to-Text Critical Error: {e}")
        return ""



def extract_text_with_ocr_from_pdf_bytes(
    file_bytes: bytes,
    lang: str = "eng",
    dpi: int = 350,
    max_pages: int = 6,
) -> str:
    """
    OCR a scanned PDF into text.

    Notes:
    - Requires: pytesseract, pdf2image, pillow
    - Also needs Poppler installed for pdf2image on Windows.

    Tips:
    - Use higher dpi (300-450) for better small text recognition.
    - Use lang="eng+chi_sim" for mixed English/Chinese (if installed).
    """
    print("Starting OCR extraction...")
    pytesseract, convert_from_bytes, _ = _safe_import_ocr()
    if not pytesseract or not convert_from_bytes:
        print("OCR dependencies missing (pytesseract or pdf2image).")
        return ""

    # Some Windows setups require explicit tesseract.exe path.
    # If you already added it to PATH, this is not needed.
    # Example:
    # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    try:
        # Use fmt="png" to reduce compression artifacts (often improves OCR)
        print(f"Converting PDF to images (dpi={dpi})...")
        images = convert_from_bytes(file_bytes, dpi=dpi, fmt="png")
        print(f"Converted {len(images)} pages.")
    except Exception as e:
        print(f"pdf2image conversion error: {e}")
        print("Hint: Is Poppler installed and added to PATH?")
        return ""

    texts = []
    for i, img in enumerate(images):
        if i >= max_pages:
            break
        print(f"OCR processing page {i+1}...")
        t = _ocr_image_to_text(pytesseract, img, lang=lang)
        if t.strip():
            texts.append(t)
        else:
            print(f"Page {i+1} yielded empty text.")

    full_text = "\n".join(texts).strip()
    print(f"OCR finished. Total text length: {len(full_text)}")
    return full_text


def extract_text_from_bytes(file_bytes: bytes, mime_type: str) -> str:
    text = ""
    try:
        # Note: PDF extraction is now handled directly via OCR in process_resume
        if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = Document(BytesIO(file_bytes))
            text = "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        print(f"Text extraction error: {e}")
    return text


# ===========================
# RULE-BASED EXTRACTION
# ===========================
def extract_contact_info(text: str):
    email_re = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    phone_re = re.compile(
        r"(\+?\d{1,3})?[\s\-.]?\(?\d{2,4}\)?[\s\-.]?\d{3,4}[\s\-.]\d{4}"
    )
    # Specific regex for +0xxx as requested by user
    phone_plus0_re = re.compile(r"\+\s*0[\d\s\-.()]{6,}")

    normalized_text = re.sub(r"\s+", " ", text)

    emails = list(set(email_re.findall(normalized_text)))
    phones = [m.group(0) for m in phone_re.finditer(normalized_text)]
    phones_plus0 = [m.group(0) for m in phone_plus0_re.finditer(normalized_text)]

    # Combine phones, prioritizing +0 ones if needed, but here we just collect all
    all_phones = phones + phones_plus0
    unique_phones = []
    for p in all_phones:
        if p not in unique_phones:
            unique_phones.append(p)

    return emails, unique_phones


def extract_name_spacy(text: str) -> str:
    if not nlp:
        return None
    doc = nlp(text[:2000])
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    return None


def extract_education(text: str) -> List[str]:
    found = set()
    for line in text.splitlines():
        lower_line = line.lower()
        if any(k in lower_line for k in edu_keywords):
            found.add(line.strip())
    return list(found) if found else []


def extract_skills(text: str) -> List[str]:
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = t.split()

    all_keywords = set()
    for kw in category_keywords.values():
        all_keywords |= kw

    return sorted([k for k in all_keywords if k in tokens])

# ===========================
# SKILL MATCHING LOGIC
# ===========================
def match_skills(user_skills: List[str], category: str):
    """
    Compare extracted user skills against the known keywords for a predicted category.
    
    Args:
        user_skills: List of skills extracted from the resume.
        category: The predicted job category (e.g., "Data & Analytics").
        
    Returns:
        matched (List[str]): Skills present in both resume and category list.
        suggested (List[str]): Skills present in category list but missing from resume.
    """
    # 1. Get the set of keywords for the specific category
    #    If category not found, return empty lists
    target_skills = category_keywords.get(category, set())
    
    # 2. Normalize user skills to ensure case-insensitive matching
    #    (Though your extractor usually returns lowercase, it's safer to ensure it here)
    user_skills_set = set(s.lower().strip() for s in user_skills)
    
    # 3. Find Matches (Intersection)
    matched = sorted(list(user_skills_set.intersection(target_skills)))
    
    # 4. Find Missing/Suggested (Difference: Target - User)
    suggested = sorted(list(target_skills - user_skills_set))
    
    return matched, suggested

# ================================
# HYBRID NLP — LLM ENHANCEMENT
# ================================
def llm_extract_json(text: str) -> dict:
    """
    Runs the local ONNX LLM to extract structured fields.
    Very fast (<180ms).

    IMPORTANT:
    - This function expects the model to return JSON.
    - If your model returns extra text, we attempt to recover the JSON object.
    """
    if not llm_session:
        return {}

    prompt = f"""
    Extract the following fields from the resume text and return in JSON:
    - full_name
    - email
    - phone
    - education
    - skills
    - work_experience (roles only)

    Resume:
    {text}
    """

    try:
        inputs = {llm_session.get_inputs()[0].name: [prompt]}
        output = llm_session.run(None, inputs)[0][0]

        import json
        try:
            return json.loads(output)
        except Exception:
            # Recover JSON if the model returned extra tokens around it
            start = output.find("{")
            end = output.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(output[start:end + 1])
            return {}
    except Exception as e:
        print("LLM extraction failed:", e)
        return {}


# ===========================
# JOB CATEGORY PREDICTION
# ===========================
def predict_category(text_clean: str):
    if not model or not tfidf_vectorizer or not label_encoder:
        return ["Model Not Loaded"], [0]

    try:
        vector = tfidf_vectorizer.transform([text_clean])
        probs = model.predict_proba(vector)[0]

        idx = np.argsort(probs)[::-1][:3]
        cats = label_encoder.inverse_transform(idx)
        # Format as string to ensure exactly 2 decimal places
        scores = [f"{probs[i] * 100:.2f}" for i in idx]
        return list(cats), scores
    except:
        return ["Error"], [0]


# ======================================
# RESUME COACH (OLLAMA)
# ======================================

def generate_resume_improvement_suggestions(resume_text: str, model: str = "llama3.2") -> str:
    """Generate plain-English resume improvement suggestions via Ollama.

    Notes:
    - Requires: `pip install ollama` and Ollama running locally.
    - Returns "" if Ollama is unavailable or an error occurs.
    """
    if not resume_text or not str(resume_text).strip():
        return ""

    try:
        from ollama import chat

        response = chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a senior resume reviewing and job-application coach. "
                        "Your job is to analyze a resume and give actionable recommendations.\n\n"
                        "Rules:\n"
                        "1) Reply in English.\n"
                        "2) Be specific and practical; avoid generic advice.\n"
                        "3) If information is missing, say what is missing and why it matters.\n"
                        "4) Suggest improvements tailored to the candidate's likely target role (infer from the resume).\n"
                        "5) Do NOT output JSON. Use plain English only.\n\n"
                        "Output format:\n"
                        "- Quick assessment (2-3 sentences)\n"
                        "- What is missing (bullets)\n"
                        "- Top improvements (bullets with examples)\n"
                        "- Suggested rewrite: Summary\n"
                        "- Suggested rewrite: 1 experience bullet\n"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Please review this resume and tell me what this person can improve:\n\n"
                        f"{resume_text}"
                    ),
                },
            ],
            options={
                "temperature": 0.2,
                "top_p": 0.9,
            },
        )

        return (getattr(response, "message", None) and response.message.content) or ""
    except Exception as e:
        print(f"Ollama resume coach error: {e}")
        return ""


def generate_job_fit_suggestions(
    resume_text: str,
    predicted_category: str,
    matched_skills: List[str],
    recommended_to_learn: List[str],
    model: str = "llama3.2",
) -> Dict[str, str]:
    """Use Ollama to explain why a predicted job category fits and what to learn.

    Returns:
        {
          "why_this_job": "...",
          "recommend_to_learn": "..."
        }

    Notes:
    - Plain English output (no JSON displayed to user).
    - Returns empty strings if Ollama is unavailable.
    """
    if not resume_text or not str(resume_text).strip():
        return {"why_this_job": "", "recommend_to_learn": ""}

    try:
        from ollama import chat

        # Keep the resume short to reduce latency/token usage
        resume_excerpt = str(resume_text)
        if len(resume_excerpt) > 6000:
            resume_excerpt = resume_excerpt[:6000]

        response = chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a career coach and recruiter. "
                        "Given a resume and a predicted job category, explain the fit and learning plan.\n\n"
                        "Rules:\n"
                        "1) Reply in English.\n"
                        "2) Do NOT output JSON.\n"
                        "3) Be concise and concrete.\n"
                        "4) Use the provided matched skills and skill gaps; do not invent random skills.\n\n"
                        "Output exactly two sections:\n"
                        "WHY THIS JOB:\n"
                        "(2-4 bullet points)\n\n"
                        "RECOMMENDED TO LEARN:\n"
                        "(3-6 bullet points, prioritised, each with a short reason)\n"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Predicted job category: {predicted_category}\n\n"
                        f"Matched skills from resume: {', '.join(matched_skills) if matched_skills else 'None'}\n"
                        f"Skill gaps / recommended to learn: {', '.join(recommended_to_learn) if recommended_to_learn else 'None'}\n\n"
                        "Resume excerpt:\n"
                        f"{resume_excerpt}"
                    ),
                },
            ],
            options={
                "temperature": 0.2,
                "top_p": 0.9,
            },
        )

        text = (getattr(response, "message", None) and response.message.content) or ""
        if not text.strip():
            return {"why_this_job": "", "recommend_to_learn": ""}

        # Split into two sections for UI
        why = ""
        learn = ""
        upper = text.upper()
        why_idx = upper.find("WHY THIS JOB")
        learn_idx = upper.find("RECOMMENDED TO LEARN")

        if why_idx != -1 and learn_idx != -1 and learn_idx > why_idx:
            why = text[why_idx:learn_idx].strip()
            learn = text[learn_idx:].strip()
        else:
            # Fallback: return everything under why
            why = text.strip()

        return {"why_this_job": why, "recommend_to_learn": learn}

    except Exception as e:
        print(f"Ollama job-fit suggestion error: {e}")
        return {"why_this_job": "", "recommend_to_learn": ""}


# ===========================
# MAIN HYBRID PROCESSOR
# ===========================
def process_resume(uploaded_file) -> Dict[str, Any]:
    file_bytes = uploaded_file.getvalue()
    mime_type = uploaded_file.type

    if mime_type == "application/pdf":
        # Directly use OCR for PDFs as requested, skipping PyPDF2
        raw_text = extract_text_with_ocr_from_pdf_bytes(file_bytes, lang="eng", dpi=350)
    else:
        raw_text = extract_text_from_bytes(file_bytes, mime_type)

    clean_text = re.sub(r"[^a-zA-Z0-9\s]", " ", (raw_text or "").lower())

    # ------------------------------
    # RESUME IMPROVEMENT SUGGESTIONS (OLLAMA)
    # ------------------------------
    resume_suggestions = generate_resume_improvement_suggestions(raw_text)

    # ------------------------------
    # STRUCTURED EXTRACTION
    # ------------------------------
    # Your choice: A (LLM-only).
    # When USE_LLM is True and the model is loaded, we DO NOT use regex/rule-based extractors.
    llm_data = llm_extract_json(raw_text) if USE_LLM else {}

    if USE_LLM and llm_data:
        name = llm_data.get("full_name", "Unknown")
        email = llm_data.get("email", "N/A")
        phone = llm_data.get("phone", "N/A")

        # --- SPECIAL LOGIC: Enforce +0xxx phone number rule ---
        # User requested: "if you seen any number connected with +0xxx... put it as phone number"
        # We scan raw_text for this specific pattern.
        _, rule_phones = extract_contact_info(raw_text)
        plus0_phones = [p for p in rule_phones if p.strip().startswith("+0")]
        
        if plus0_phones:
            # If we found a +0 phone, we prioritize it over LLM's result
            # (or use it if LLM failed)
            phone = plus0_phones[0]
        # ------------------------------------------------------

        education = llm_data.get("education", [])
        skills = llm_data.get("skills", [])
        work_experience = llm_data.get("work_experience", [])

        # Normalize
        if isinstance(education, str):
            education = [education]
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.split(",") if s.strip()]
        skills = sorted(list({str(s).strip().lower() for s in (skills or []) if str(s).strip()}))

        cats, scores = predict_category(clean_text)

        # Generate Llama explanations for each predicted category
        job_fit_suggestions = {}
        for cat in cats:
            matched, suggested = match_skills(skills, cat)
            job_fit_suggestions[cat] = generate_job_fit_suggestions(
                raw_text,
                predicted_category=cat,
                matched_skills=matched,
                recommended_to_learn=suggested,
            )

        result = {
            "name": name,
            "email": email,
            "phone": phone,
            "education": education or ["Not Found"],
            "skills": skills,
            "work_experience": work_experience,
            "top_categories": cats,
            "scores": scores,
            "text": raw_text,
            "resume_suggestions": resume_suggestions,
            "job_fit_suggestions": job_fit_suggestions,
            "parsed": {
                "llm": llm_data,
                "mode": "llm_only"
            }
        }
        import json
        print("=== PARSED RESULT (JSON) ===")
        print(json.dumps(result, indent=2, default=str))
        print("============================")
        return result

    # Fallback (no model / LLM failed): keep existing rule-based behavior
    name_rule = extract_name_spacy(raw_text)
    emails, phones = extract_contact_info(raw_text)
    edu_rule = extract_education(raw_text)
    skills_rule = extract_skills(raw_text)

    name = name_rule or "Unknown"
    education = edu_rule
    skills = sorted(list(set(skills_rule)))

    cats, scores = predict_category(clean_text)

    # Generate Llama explanations for each predicted category
    job_fit_suggestions = {}
    for cat in cats:
        matched, suggested = match_skills(skills, cat)
        job_fit_suggestions[cat] = generate_job_fit_suggestions(
            raw_text,
            predicted_category=cat,
            matched_skills=matched,
            recommended_to_learn=suggested,
        )

    result = {
        "name": name,
        "email": emails[0] if emails else "N/A",
        "phone": phones[0] if phones else "N/A",
        "education": education or ["Not Found"],
        "skills": skills,
        "work_experience": [],
        "top_categories": cats,
        "scores": scores,
        "text": raw_text,
        "resume_suggestions": resume_suggestions,
        "job_fit_suggestions": job_fit_suggestions,
        "parsed": {
            "emails": emails,
            "phones": phones,
            "education_rule": edu_rule,
            "skills_rule": skills_rule,
            "llm": llm_data,
            "mode": "rules_fallback"
        }
    }
    import json
    print("=== PARSED RESULT (JSON) ===")
    print(json.dumps(result, indent=2, default=str))
    print("============================")
    return result

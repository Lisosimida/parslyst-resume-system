import streamlit as st
import pandas as pd
import numpy as np
import joblib
import spacy
import re
from typing import List

# Import Layout & Styling
from utils.sidebar import render_sidebar
from utils.layout import set_background_color, load_logo, set_sidebar_style, set_custom_style

# Import Centralized Parser
from utils.parser import process_resume

# === Page Config ===
st.set_page_config(page_title="HR Ranking System", page_icon="📊", layout="wide")

# === Apply Layout & Colors ===
set_background_color("#0d3f4c")
set_custom_style() # This applies the White text CSS defined in utils/layout.py
set_sidebar_style()
render_sidebar()
load_logo()

# === Load Models ===
# Note: Using raw string (r"path") to avoid escape character errors on Windows
MODEL_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\xgboost_model.pkl"
TFIDF_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\tfidf_vectorizer.pkl"
LABEL_PATH = r"C:\Users\Soh Guan Li\Downloads\Resume-Parser-and-Ranking-System-master\Resume-Parser-and-Ranking-System-master\src\models\label_encoder.pkl"

try:
    model = joblib.load(MODEL_PATH)
    tfidf_vectorizer = joblib.load(TFIDF_PATH)
    label_encoder = joblib.load(LABEL_PATH)
except Exception as e:
    st.error(f"Error loading models. Please check paths. {e}")
    st.stop()

# Load Spacy (Optional check)
try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    st.warning("Spacy model 'en_core_web_sm' not found. Some features may be limited.")

# === Helper Functions (Logic Preserved) ===

def clean_text(text):
    """
    Cleans text for TF-IDF Vectorization. 
    Kept local to ensure ranking logic remains exactly as original.
    """
    return ''.join([c.lower() if c.isalnum() or c.isspace() else ' ' for c in text])

def match_score(resume_text, job_text):
    """
    Calculates Cosine Similarity using the loaded TF-IDF vectorizer.
    """
    try:
        tfidf = tfidf_vectorizer.transform([job_text, resume_text])
        # Dot product of Job(index 0) and Resume(index 1)
        score = np.dot(tfidf[1].toarray(), tfidf[0].toarray().T).flatten()[0]
        return round(score * 100, 2)
    except Exception as e:
        return 0.0

# === Page Content ===
st.title("📊 Resume Ranking System")
st.markdown("Upload resumes and input job requirements to rank candidates based on relevance.")

# === Upload Resumes ===
uploaded_files = st.file_uploader(
    "Upload up to 100 Resumes (PDF or DOCX)", 
    type=["pdf", "docx"], 
    accept_multiple_files=True
)

# === Job Inputs ===
st.subheader("🧾 Job Requirements")

col1, col2 = st.columns(2)
with col1:
    job_title = st.text_input("Job Title")
    qualification = st.selectbox("Required Qualification", ["BCA", "MCA", "B.Tech", "M.Tech", "MBA", "Other"])
with col2:
    job_description = st.text_area("Paste the job description")
    required_skills = st.text_area("Required skills (comma-separated)")

# === Process & Rank ===
if uploaded_files:
    if not job_description or not required_skills:
        st.warning("⚠️ Please fill in Job Description and Required Skills to proceed.")
    else:
        results = []
        
        # Combine job inputs for similarity comparison
        job_input_text = f"{job_title} {job_description} {required_skills} {qualification}"
        job_input_clean = clean_text(job_input_text)

        progress_bar = st.progress(0)
        
        for i, file in enumerate(uploaded_files):
            # 1. Use centralized parser to get text and details
            # process_resume handles extracting text from PDF/DOCX and finding the name
            parsed_data = process_resume(file)
            
            raw_text = parsed_data.get("text", "")
            name = parsed_data.get("name", "Not found")
            
            # 2. Clean text for model input
            resume_clean = clean_text(raw_text)

            # 3. Predict Category (XGBoost)
            try:
                tfidf_input = tfidf_vectorizer.transform([resume_clean])
                pred = model.predict(tfidf_input)[0]
                predicted_category = label_encoder.inverse_transform([pred])[0]
            except Exception:
                predicted_category = "Unknown"

            # 4. Calculate Match Score (TF-IDF Cosine Similarity)
            score = match_score(resume_clean, job_input_clean)

            results.append({
                "Candidate Name": name,
                "File Name": file.name,
                "Job Field Suggested": predicted_category,
                "Match Score (%)": score
            })
            
            # Update progress
            progress_bar.progress((i + 1) / len(uploaded_files))

        # === Score Normalization Logic (Preserved) ===
        # Note: This logic sums all scores and calculates relative percentage share.
        numeric_scores = [r['Match Score (%)'] for r in results if isinstance(r['Match Score (%)'], (int, float)) and r['Match Score (%)'] > 0]
        total_score = sum(numeric_scores)

        if total_score > 0:
            for r in results:
                if isinstance(r['Match Score (%)'], (int, float)) and r['Match Score (%)'] > 0:
                    # Relative ranking: (Individual Score / Sum of All Scores) * 100
                    r['Match Score (%)'] = round((r['Match Score (%)'] / total_score) * 100, 2)
        
        # === Display Results ===
        st.markdown("---")
        st.subheader("🏆 Top 10 Ranked Candidates")
        
        if results:
            df = pd.DataFrame(results)
            
            # Sort by score descending
            df = df.sort_values(by="Match Score (%)", ascending=False).head(10)
            
            # Reset index for clean numbering (1, 2, 3...)
            df.reset_index(drop=True, inplace=True)
            df.index += 1 
            
            st.dataframe(df, use_container_width=True)
            
            # Optional: Download button for results
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Download Ranking CSV",
                csv,
                "ranking_results.csv",
                "text/csv",
                key='download-csv'
            )
        else:
            st.info("No valid results generated.")
            
else:
    st.info("Please upload resume files to start ranking.")
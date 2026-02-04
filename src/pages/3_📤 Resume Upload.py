import streamlit as st
import base64
import os

from utils.sidebar import render_sidebar
from utils.layout import set_background_color, load_logo, set_sidebar_style, set_custom_style
from utils.parser import process_resume, match_skills

st.set_page_config(page_title="Resume Parsing", page_icon="📤", layout="wide")

# UI Styling
try:
    set_background_color("#0d3f4c")
    set_custom_style()
    set_sidebar_style()
    render_sidebar()
    load_logo()
except Exception:
    pass

st.title("📤 Resume Parsing & Job Fit Suggestions")
st.markdown("Upload your resume to extract structured information and receive recommended job categories.")

uploaded_file = st.file_uploader("📎 Upload your resume (PDF or DOCX)", type=["pdf", "docx"])

if uploaded_file:

    # Optional: File size check
    if uploaded_file.size > 10_000_000:
        st.error("❌ File too large. Please upload a resume under 10MB.")
        st.stop()

    # Process resume with loading indicator
    with st.spinner("Processing your resume..."):
        try:
            result = process_resume(uploaded_file)
        except Exception as e:
            st.error(f"❌ Failed to parse resume: {e}")
            st.stop()

    # Extract fields
    name = result["name"]
    email = result["email"]
    phone = result["phone"]
    education = result["education"]
    skills = result["skills"]
    cats = result["top_categories"]
    scores = result["scores"]
    resume_suggestions = result.get("resume_suggestions", "")
    job_fit_suggestions = result.get("job_fit_suggestions", {})

    st.markdown("---")
    st.subheader("📄 Parsed Resume Info")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**👤 Name:** {name}")
        st.write(f"**📧 Email:** {email}")
        st.write(f"**📞 Phone:** {phone}")

    with col2:
        st.write("**🎓 Education:**")
        for edu in education:
            st.markdown(f"- {edu}")

    st.write("**🛠 Skills:**")
    if skills:
        st.info(", ".join(skill.title() for skill in skills))
    else:
        st.warning("No skills detected.")

    st.markdown("---")
    st.subheader("📌 Top 3 Predicted Job Categories")

    for i in range(len(cats)):
        st.markdown(f"### {i+1}. **{cats[i]}** — *{scores[i]}% confidence*")

        matched, suggested = match_skills(skills, cats[i])

        st.markdown("**🔍 Why this job?**")

        llama_why = (job_fit_suggestions.get(cats[i], {}) or {}).get("why_this_job", "")
        if llama_why and str(llama_why).strip():
            st.write(llama_why)
        else:
            st.success(f"✅ Matched Skills: {', '.join(sorted(matched)) if matched else 'None'}")

        st.markdown("**💡 Recommended to Learn**")
        llama_learn = (job_fit_suggestions.get(cats[i], {}) or {}).get("recommend_to_learn", "")
        if llama_learn and str(llama_learn).strip():
            st.write(llama_learn)
        else:
            if suggested:
                st.warning(f"💡 Recommended to Learn: {', '.join(suggested)}")
            else:
                st.info("No learning recommendations.")

        st.markdown("---")

    st.markdown("---")
    st.subheader("🧠 Resume Improvement Suggestions")

    if resume_suggestions and str(resume_suggestions).strip():
        st.write(resume_suggestions)
    else:
        st.info("No suggestions generated. (Make sure Ollama is running and the Python 'ollama' package is installed.)")

    st.markdown("---")
    st.subheader("📄 Resume Preview")

    uploaded_file.seek(0)  # Reset for reading again

    if uploaded_file.type == "application/pdf":
        base64_pdf = base64.b64encode(uploaded_file.read()).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="600"></iframe>',
            unsafe_allow_html=True
        )
    else:
        st.text_area("Extracted Text Content", result["text"], height=300)
        st.download_button(
            label="⬇️ Download Parsed Text (.txt)",
            data=result["text"],
            file_name="parsed_resume.txt",
            mime="text/plain"
        )

    st.markdown("---")
    st.subheader("📋 Full Parsed JSON Data")
    st.json(result)

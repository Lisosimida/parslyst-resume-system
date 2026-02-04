from ollama import chat

# Example resume text (replace this with OCR/PDF extracted text later)
resume_text = """
John Doe
Email: john.doe@email.com | Phone: +60 12-345 6789 | LinkedIn: linkedin.com/in/johndoe

Summary:
Motivated IT graduate seeking a software engineering role.

Skills:
Python, Java, SQL

Experience:
Intern, ABC Company (2024)
- Helped develop internal tools.

Education:
BSc Computer Science, XYZ University
""".strip()

response = chat(
    model="llama3.2",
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

print(response.message.content)
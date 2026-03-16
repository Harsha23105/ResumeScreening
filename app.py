import os
import re
from flask import Flask, render_template, request
import pickle
import PyPDF2
import docx

app = Flask(__name__)

model = pickle.load(open("resume_model.pkl", "rb"))

# Extensive skill list for extraction
SKILLS_DB = [
    'Python', 'Java', 'SQL', 'C++', 'C#', 'JavaScript', 'HTML', 'CSS', 'React', 'Angular', 
    'Node.js', 'Machine Learning', 'Data Analysis', 'Docker', 'Kubernetes', 'AWS', 
    'Azure', 'GCP', 'Project Management', 'Agile', 'Scrum', 'Leadership', 'Excel',
    'TensorFlow', 'PyTorch', 'Git', 'Linux', 'Tableau', 'Power BI', 'Cybersecurity',
    'Blockchain', 'DevOps', 'Data Science', 'Artificial Intelligence', 'Jupyter'
]

def extract_skills(text):
    text_lower = text.lower()
    found_skills = [skill for skill in SKILLS_DB if skill.lower() in text_lower]
    return list(set(found_skills))

def extract_contact_info(text):
    # Regex to find email
    emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    # Regex to find phone number (covers various formats)
    phones = re.findall(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', text)
    
    return {
        "email": emails[0] if emails else "Not Found",
        "phone": phones[0] if phones else "Not Found"
    }

def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        return ""

def extract_text_from_docx(file):
    try:
        doc = docx.Document(file)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text
    except Exception as e:
        return ""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    resume_text = ""
    skills = []
    contact_info = {}
    jd_text = ""
    match_percentage = None
    missing_skills = []
    matched_skills = []
    recommended_skills = []

    ROLE_SKILLS_MAP = {
        'data science': ['Python', 'Machine Learning', 'Data Analysis', 'SQL', 'TensorFlow', 'Tableau', 'Statistics', 'Deep Learning'],
        'web designing': ['HTML', 'CSS', 'JavaScript', 'React', 'UI/UX', 'Figma', 'Responsive Design'],
        'hr': ['Communication', 'Recruiting', 'Employee Relations', 'Onboarding', 'HRIS', 'Sourcing'],
        'java developer': ['Java', 'Spring Boot', 'Hibernate', 'SQL', 'REST API', 'Microservices'],
        'python developer': ['Python', 'Django', 'Flask', 'SQL', 'Docker', 'REST API', 'FastAPI'],
        'software engineer': ['Data Structures', 'Algorithms', 'System Design', 'Java', 'Python', 'SQL', 'Git'],
        'devops engineer': ['Linux', 'Docker', 'Kubernetes', 'AWS', 'CI/CD', 'Jenkins', 'Terraform'],
        'network security engineer': ['Networking', 'Cybersecurity', 'Firewalls', 'Linux', 'Penetration Testing', 'Cryptography'],
        'automation testing': ['Selenium', 'Python', 'Java', 'Test Automation', 'Appium', 'CI/CD'],
        'blockchain developer': ['Solidity', 'Ethereum', 'Smart Contracts', 'Cryptography', 'Web3.js', 'Blockchain'],
        'database administrator': ['SQL', 'Database Design', 'Optimization', 'Backup', 'Recovery', 'Oracle', 'MySQL']
    }

    if request.method == "POST":
        # Text input
        resume_text = request.form.get("resume", "")
        jd_text = request.form.get("job_description", "")

        # File upload
        file = request.files.get("file")
        if file and file.filename != "":
            filename = file.filename.lower()
            if filename.endswith(".pdf"):
                resume_text = extract_text_from_pdf(file)
            elif filename.endswith(".docx"):
                resume_text = extract_text_from_docx(file)
            elif filename.endswith(".txt"):
                resume_text = file.read().decode("utf-8")

        if resume_text:
            prediction = model.predict([resume_text])[0]
            skills = extract_skills(resume_text)
            contact_info = extract_contact_info(resume_text)

            # Recommend skills for the predicted role
            role_key = str(prediction).lower().strip()
            # Try to find a matching role
            target_skills = ['Communication', 'Problem Solving', 'Leadership', 'Project Management', 'Agile', 'Teamwork']
            for key, mapped_skills in ROLE_SKILLS_MAP.items():
                if key in role_key or role_key in key:
                    target_skills = mapped_skills
                    break
            
            extracted_lower = {s.lower() for s in skills}
            recommended_skills = [s for s in target_skills if s.lower() not in extracted_lower]

            if jd_text.strip():
                jd_skills = extract_skills(jd_text)
                if jd_skills:
                    matched_skills = [skill for skill in jd_skills if skill in skills]
                    missing_skills = [skill for skill in jd_skills if skill not in skills]
                    match_percentage = round((len(matched_skills) / len(jd_skills)) * 100)
                else:
                    match_percentage = 0  # No skills extracted from JD

    return render_template(
        "index.html", 
        prediction=prediction, 
        skills=skills, 
        contact_info=contact_info,
        match_percentage=match_percentage,
        missing_skills=missing_skills,
        matched_skills=matched_skills,
        recommended_skills=recommended_skills
    )

if __name__ == "__main__":
    app.run(debug=True)

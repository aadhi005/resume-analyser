import io
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
    "python", "java", "c", "c++", "c#", "javascript", "typescript", "sql", "r", "go",
    "html", "css", "react", "node.js", "express", "django", "flask", "fastapi", "spring boot",
    "mongodb", "mysql", "postgresql", "firebase", "redis",
    "machine learning", "deep learning", "nlp", "computer vision", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "numpy", "opencv", "matplotlib",
    "git", "github", "docker", "kubernetes", "linux", "aws", "azure", "gcp",
    "rest api", "iot", "arduino", "raspberry pi", "flutter", "android", "figma",
    "data structures", "algorithms", "oop", "dbms", "operating systems", "networking",
]

SECTION_HEADINGS = {
    "summary": ["summary", "objective", "profile", "career objective"],
    "education": ["education", "academic background", "academics"],
    "experience": ["experience", "work experience", "internship", "internships", "employment"],
    "projects": ["projects", "academic projects", "personal projects"],
    "skills": ["skills", "technical skills", "core competencies", "tech stack"],
    "certifications": ["certifications", "certificates", "courses"],
    "achievements": ["achievements", "awards", "honors", "accomplishments"],
}

ACTION_VERBS = [
    "built", "developed", "designed", "implemented", "created", "led", "optimized",
    "improved", "deployed", "automated", "integrated", "engineered", "launched",
    "reduced", "increased", "analyzed", "trained", "managed", "architected", "tested",
]


def extract_text(file_bytes: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        import pdfplumber

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages)
    if name.endswith(".docx"):
        try:
            from docx import Document
        except Exception as e:
            raise RuntimeError(
                "Word (.docx) support is unavailable on this PC "
                f"({type(e).__name__}: {e}). Upload a PDF or TXT instead."
            )
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)
    return file_bytes.decode("utf-8", errors="ignore")


def extract_email(text: str):
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    return m.group(0) if m else None


def extract_phone(text: str):
    m = re.search(r"(\+?\d{1,3}[\s-]?)?\d{10}\b|\+\d{1,3}[\s-]?\d{5}[\s-]?\d{5}", text)
    return m.group(0) if m else None


def extract_skills(text: str):
    found = []
    for skill in SKILLS:
        pattern = r"(?<![A-Za-z0-9+#])" + re.escape(skill) + r"(?![A-Za-z0-9+#])"
        if re.search(pattern, text, re.IGNORECASE):
            found.append(skill)
    return found


def detect_sections(text: str):
    found = set()
    for line in text.splitlines():
        clean = re.sub(r"[^a-zA-Z ]", "", line).strip().lower()
        if not clean or len(clean) > 30:
            continue
        for section, names in SECTION_HEADINGS.items():
            if clean in names:
                found.add(section)
    return found


def count_action_verbs(text: str) -> int:
    lower = text.lower()
    return sum(1 for v in ACTION_VERBS if re.search(r"\b" + v + r"\b", lower))


def count_quantified(text: str) -> int:
    return len(re.findall(r"\d+\s?%|\d+\+|\$\s?\d+|₹\s?\d+|\b\d{2,}\s?(?:users|ms|x|k)\b", text, re.I))


def jd_match(resume_text: str, jd_text: str) -> float:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform([resume_text, jd_text])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def suggestions(r: dict) -> list:
    tips = []
    if r["sections_missing"]:
        tips.append("Add missing sections: " + ", ".join(r["sections_missing"]) + ".")
    if not r["email"] or not r["phone"]:
        tips.append("Include both a professional email and a phone number.")
    if len(r["skills"]) < 8:
        tips.append("List more relevant technical skills (aim for 8-15).")
    if r["quantified_achievements"] < 3:
        tips.append("Quantify impact with numbers, e.g. 'reduced latency by 30%'.")
    if r["action_verbs"] < 4:
        tips.append("Start bullet points with strong action verbs (built, deployed, optimized).")
    if r["words"] < 250:
        tips.append("Resume looks short; add project details and outcomes.")
    elif r["words"] > 900:
        tips.append("Resume is long; trim to one page for early-career roles.")
    if r.get("missing_skills"):
        tips.append("Job description skills missing from your resume: " + ", ".join(r["missing_skills"]) + ".")
    return tips or ["Looks solid. Tailor it per job description for best results."]


def analyze(resume_text: str, jd_text: str = "") -> dict:
    words = len(resume_text.split())
    sections = detect_sections(resume_text)
    skills = extract_skills(resume_text)
    email, phone = extract_email(resume_text), extract_phone(resume_text)
    verbs = count_action_verbs(resume_text)
    quantified = count_quantified(resume_text)

    core = {"education", "skills", "projects", "experience"}
    section_score = 25 * len(core & sections) / len(core)
    contact_score = (5 if email else 0) + (5 if phone else 0)
    skill_score = 20 * min(len(skills), 15) / 15
    length_score = 10 if 250 <= words <= 900 else 5 if 150 <= words <= 1200 else 0
    impact_score = 8 * min(quantified, 4) / 4 + 7 * min(verbs, 6) / 6

    base = section_score + contact_score + skill_score + length_score + impact_score  # max 80

    result = {
        "words": words,
        "email": email,
        "phone": phone,
        "sections_found": sorted(sections),
        "sections_missing": sorted(core - sections),
        "skills": skills,
        "action_verbs": verbs,
        "quantified_achievements": quantified,
        "breakdown": {
            "Sections": round(section_score, 1),
            "Contact": contact_score,
            "Skills": round(skill_score, 1),
            "Length": length_score,
            "Impact": round(impact_score, 1),
        },
    }

    if jd_text.strip():
        sim = jd_match(resume_text, jd_text)
        jd_skills = extract_skills(jd_text)
        result["jd_similarity"] = round(sim * 100, 1)
        result["jd_skills"] = jd_skills
        result["matched_skills"] = [s for s in jd_skills if s in skills]
        result["missing_skills"] = [s for s in jd_skills if s not in skills]
        result["score"] = round(base + 20 * min(sim / 0.5, 1), 1)
    else:
        result["score"] = round(base / 80 * 100, 1)

    result["suggestions"] = suggestions(result)
    return result

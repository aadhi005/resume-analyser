import streamlit as st

from analyzer import analyze, extract_text
from embeddings import semantic_similarity
from llm import get_feedback

st.set_page_config(page_title="AI Resume Analyser", page_icon="📄", layout="wide")
st.title("📄 AI Resume Analyser")

MAX_POINTS = {"Sections": 25, "Contact": 10, "Skills": 20, "Length": 10, "Impact": 15}

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Anthropic API key", type="password", help="Or set ANTHROPIC_API_KEY")
    use_ai = st.checkbox("AI feedback (LLM)", value=True)
    use_semantic = st.checkbox("Semantic JD match (embeddings)", value=True)

left, right = st.columns(2)
with left:
    uploaded = st.file_uploader("Upload resume (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])
with right:
    jd = st.text_area("Paste job description (optional)", height=200)

if st.button("Analyse", type="primary") and uploaded:
    text = extract_text(uploaded.read(), uploaded.name)
    if not text.strip():
        st.error("Could not extract text. If the PDF is a scanned image, OCR is needed.")
        st.stop()

    r = analyze(text, jd)

    semantic = None
    if jd.strip() and use_semantic:
        with st.spinner("Computing semantic match..."):
            semantic = semantic_similarity(text, jd)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Overall score", f"{r['score']}/100")
    c2.metric("Skills found", len(r["skills"]))
    c3.metric("Word count", r["words"])
    c4.metric("Keyword JD match", f"{r['jd_similarity']}%" if "jd_similarity" in r else "n/a")
    c5.metric("Semantic JD match", f"{round(semantic * 100, 1)}%" if semantic is not None else "n/a")
    st.progress(min(int(r["score"]), 100))

    a, b = st.columns(2)
    with a:
        st.subheader("Score breakdown")
        for name, value in r["breakdown"].items():
            maximum = MAX_POINTS[name]
            st.write(f"**{name}**: {value} / {maximum}")
            st.progress(min(value / maximum, 1.0))
        st.subheader("Sections")
        st.write("Found:", ", ".join(r["sections_found"]) or "none")
        st.write("Missing:", ", ".join(r["sections_missing"]) or "none")
    with b:
        st.subheader("Detected skills")
        st.write(", ".join(r["skills"]) or "none")
        if "matched_skills" in r:
            st.subheader("JD skill gap")
            st.success("Matched: " + (", ".join(r["matched_skills"]) or "none"))
            st.warning("Missing: " + (", ".join(r["missing_skills"]) or "none"))

    st.subheader("Rule-based suggestions")
    for tip in r["suggestions"]:
        st.markdown(f"- {tip}")

    if use_ai:
        st.divider()
        st.subheader("🤖 AI feedback")
        with st.spinner("Asking the model..."):
            fb = get_feedback(text, jd, api_key)
        if "error" in fb:
            st.error(fb["error"])
        else:
            st.info(fb.get("summary", ""))
            s_col, w_col = st.columns(2)
            with s_col:
                st.markdown("**Strengths**")
                for item in fb.get("strengths", []):
                    st.markdown(f"- {item}")
            with w_col:
                st.markdown("**Weaknesses**")
                for item in fb.get("weaknesses", []):
                    st.markdown(f"- {item}")

            st.markdown("**Rewritten bullets**")
            for pair in fb.get("rewritten_bullets", []):
                st.markdown(f"~~{pair.get('original', '')}~~")
                st.markdown(f"✅ {pair.get('improved', '')}")
                st.write("")

            if jd.strip():
                st.markdown("**Job description fit**")
                st.write(fb.get("jd_fit", ""))
                if fb.get("missing_keywords"):
                    st.warning("Missing keywords: " + ", ".join(fb["missing_keywords"]))
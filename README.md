# AI Resume Analyser

A Streamlit app that analyses a resume (PDF/DOCX/TXT) and scores it on structure,
skills, and impact, with optional job description matching.
- Optional AI feedback (needs ANTHROPIC_API_KEY) and semantic matching (sentence-transformers)

## Features
- Text extraction from PDF and DOCX
- Contact, section, and skill detection
- Rule-based scoring out of 100 with a breakdown
- Job description matching (TF-IDF cosine similarity)
- Missing-skill gap analysis and suggestions

## Run locally
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Roadmap
- Semantic matching with sentence-transformers
- LLM-based feedback and bullet rewriting
- OCR for scanned PDFs

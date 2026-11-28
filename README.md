# AI Resume Analyser

A Streamlit app that analyses a resume (PDF/DOCX/TXT) and scores it on structure,
skills, and impact, with optional job description matching.

## Features
- Text extraction from PDF and DOCX
- Contact, section, and skill detection
- Rule-based scoring out of 100 with a breakdown
- Job description matching (TF-IDF cosine similarity)
- Missing-skill gap analysis and suggestions
- Optional semantic matching (sentence-transformers)
- Optional AI feedback (needs ANTHROPIC_API_KEY)

## Run locally
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Roadmap
- Free LLM option for AI feedback
- OCR for scanned PDFs
- Analysis history
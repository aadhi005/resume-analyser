# AI Resume Analyser


A Streamlit app that analyses a resume and scores it on based on structure,
skills, and impact.

![Upload page](images/login_page.png)
![Analysis result](images/analyse_resume.png)

## What it does
- Extracts text from PDF and DOCX resumes
- Checks common resume sections such as education, experience, skills, and projects
- Highlights relevant technical and soft skills
- Scores the resume based on clarity, structure, keywords, and measurable achievements
- Gives simple suggestions to improve weak areas


## What I learned
- How TF-IDF and cosine similarity can be used to compare resume content with job-related keywords
- How to extract and clean text from PDF and DOCX files in Python
- How to build an interactive interface using Streamlit
- How small wording changes, such as adding numbers to achievements, can make a resume stronger

## Run it
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Next
- Add job-description matching
- Support more file formats
- Export the analysis as a downloadable report
- Improve suggestions based on the candidate’s target role
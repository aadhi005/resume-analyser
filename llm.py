import json
import os
import re

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You are an expert technical recruiter and resume coach for early-career software roles.
Analyse the resume (and the job description if provided). Be specific, honest and concise.
Respond with ONLY a JSON object, no markdown, no extra text, with exactly these keys:
{
  "summary": "2-3 sentence overall assessment",
  "strengths": ["..."],
  "weaknesses": ["..."],
  "rewritten_bullets": [{"original": "...", "improved": "..."}],
  "jd_fit": "short paragraph on fit for the job description, or 'No job description provided.'",
  "missing_keywords": ["..."]
}
Rules: give 3-5 strengths, 3-5 weaknesses, and 3-5 rewritten bullets taken from the resume.
Improved bullets must start with a strong action verb and must not invent facts or numbers;
use placeholders like [X%] where a metric should be added."""


def get_feedback(resume_text: str, jd_text: str = "", api_key: str = "") -> dict:
    key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        return {"error": "No API key. Set ANTHROPIC_API_KEY or paste it in the sidebar."}

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=key)
        user_msg = f"RESUME:\n{resume_text[:12000]}\n\nJOB DESCRIPTION:\n{jd_text[:6000] or 'None provided'}"
        response = client.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"error": "The model returned invalid JSON. Try again."}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
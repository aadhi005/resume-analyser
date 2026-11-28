from functools import lru_cache


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def _chunks(text: str, size: int = 120):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


def semantic_similarity(resume_text: str, jd_text: str):
    """Average best-match similarity of each JD chunk against resume chunks (0 to 1).
    Returns None if sentence-transformers is not installed or fails."""
    try:
        model = _model()
        r = model.encode(_chunks(resume_text), normalize_embeddings=True)
        j = model.encode(_chunks(jd_text), normalize_embeddings=True)
        sims = j @ r.T
        return float(sims.max(axis=1).mean())
    except Exception:
        return None
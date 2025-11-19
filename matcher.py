# matcher.py – Core ranking + short AI explanations

from typing import Dict, List
import os

from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

from io_utils import clean_text, safe_clip

# Load API key
load_dotenv()
_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-small"
EXPLAIN_MODEL = "gpt-4o-mini"

DEFAULT_HINTS = [
    "python", "pandas", "sql", "tableau", "power bi", "excel", "etl", "reporting",
    "dashboard", "stakeholder", "communication", "tkinter", "gradio", "service now",
    "sla", "csat", "incident", "api", "data quality", "analytics", "machine learning"
]


def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """Convert a list of text strings into embeddings."""
    embs: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        resp = _client.embeddings.create(model=EMBED_MODEL, input=chunk)
        embs.extend([d.embedding for d in resp.data])
    return embs


def overlap_hints(resume_text: str, vocab: List[str] = DEFAULT_HINTS, max_items: int = 8) -> List[str]:
    """Find skills from the vocab that appear in the resume."""
    txt = resume_text.lower()
    hits = [w for w in vocab if w in txt]
    return hits[:max_items]


def extract_job_skills(job_text: str, vocab: List[str] = DEFAULT_HINTS, max_items: int = 12) -> List[str]:
    """Find skills from the vocab that appear in the job description."""
    txt = job_text.lower()
    found = [w for w in vocab if w in txt]
    return found[:max_items]


def generate_explanation(name: str, score: float, hits: List[str], missing: List[str]) -> str:
    """
    Use OpenAI to generate a SHORT, modern explanation.
    One sentence, max ~20 words, so it looks clean in the table.
    """
    prompt = f"""
    You are helping explain an AI resume match score to a non-technical person.

    Resume name: {name}
    Match score (0–1): {score}
    Matched skills: {', '.join(hits) if hits else 'None'}
    Missing skills: {', '.join(missing) if missing else 'None'}

    Write ONE sentence (no more than 20 words) that briefly explains why this resume scored this way.
    Do not use bullet points. Do not use headings. Just a simple sentence.
    """

    resp = _client.responses.create(
        model=EXPLAIN_MODEL,
        input=prompt,
    )

    text = resp.output_text.strip().replace("\n", " ")
    # Hard cut just in case model gets too chatty
    if len(text) > 180:
        text = text[:177] + "..."
    return text


def rank_resumes(job_text: str, resumes: Dict[str, str]) -> List[Dict[str, object]]:
    """
    Rank resumes against a job description and return structured rows.

    Each row looks like:
    {
        "resume": "ivette.txt",
        "score": 0.812,
        "overlap": "python, sql, tableau",
        "missing_skills": "power bi, communication",
        "explanation": "Short, one-sentence summary."
    }
    """
    # Clean job text
    job_cln, _ = safe_clip(clean_text(job_text), max_chars=20000)
    job_skills = extract_job_skills(job_cln)
    job_emb = embed_texts([job_cln])[0]

    names = list(resumes.keys())
    texts = [safe_clip(clean_text(resumes[n]), max_chars=20000)[0] for n in names]
    res_embs = embed_texts(texts)

    rows: List[Dict[str, object]] = []

    for name, text, emb in zip(names, texts, res_embs):
        score = float(cosine_similarity([job_emb], [emb])[0][0])

        hits = overlap_hints(text)
        missing = [s for s in job_skills if s not in hits][:5]

        overlap_str = ", ".join(hits) if hits else "—"
        missing_str = ", ".join(missing) if missing else "—"

        explanation = generate_explanation(name, round(score, 3), hits, missing)

        rows.append({
            "resume": name,
            "score": round(score, 3),
            "overlap": overlap_str,
            "missing_skills": missing_str,
            "explanation": explanation,
        })

    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


if __name__ == "__main__":
    from io_utils import load_text_from_path, load_texts_from_dir

    job = load_text_from_path("data/job.txt")
    res = load_texts_from_dir("data/resumes")
    results = rank_resumes(job, res)
    for row in results:
        print(row["resume"], row["score"])
        print(row["explanation"])
        print("-----")

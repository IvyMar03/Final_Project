# io_utils.py
# Small utilities for reading and cleaning text inputs (TXT/PDF) for the Resume-to-Job Match app.

import os
from typing import Dict, List, Tuple

# NOTE: PyMuPDF is imported only when needed so TXT-only runs won’t crash if it's missing.
def _read_pdf_text(path: str) -> str:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise RuntimeError(
            "PyMuPDF (fitz) is required to read PDFs. Install with: pip install pymupdf"
        )
    text_parts: List[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts)


def read_text_file(path: str, encoding: str = "utf-8") -> str:
    with open(path, "r", encoding=encoding, errors="ignore") as f:
        return f.read()


def load_text_from_path(path: str) -> str:
    """
    Returns the textual contents of a TXT or PDF file.
    Falls back to plain read for unknown types.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _read_pdf_text(path)
    # treat as plaintext by default (.txt, .md, etc.)
    return read_text_file(path)


def clean_text(txt: str, to_lower: bool = True, squeeze_spaces: bool = True) -> str:
    """
    Light normalization so comparisons are fair.
    (We keep punctuation because resumes often include tech names.)
    """
    if txt is None:
        return ""
    s = txt.strip()
    if to_lower:
        s = s.lower()
    if squeeze_spaces:
        # collapse multiple whitespace to single spaces
        s = " ".join(s.split())
    return s


def safe_clip(text: str, max_chars: int = 20000) -> Tuple[str, bool]:
    """
    Prevents extremely long inputs from blowing up memory/cost.
    Returns (possibly clipped text, was_clipped flag).
    """
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def load_texts_from_dir(dir_path: str, allowed_exts: Tuple[str, ...] = (".txt", ".pdf")) -> Dict[str, str]:
    """
    Loads all allowed files from a directory into a dict: {filename: text}
    Skips empty files. Cleans content lightly.
    """
    results: Dict[str, str] = {}
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    for name in sorted(os.listdir(dir_path)):
        full = os.path.join(dir_path, name)
        if not os.path.isfile(full):
            continue
        ext = os.path.splitext(name)[1].lower()
        if allowed_exts and ext not in allowed_exts:
            continue

        try:
            raw = load_text_from_path(full)
            raw = raw if raw is not None else ""
            clipped, _ = safe_clip(raw, max_chars=20000)
            cleaned = clean_text(clipped)
            if cleaned:
                results[name] = cleaned
        except Exception as e:
            # Don’t crash the whole run on one bad file; just skip and continue.
            print(f"[warn] Skipping {name}: {e}")

    return results

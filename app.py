# app.py – CareerAlign: Resume & Job Match Assistant (Gradio 4.x compatible)

import os
import tempfile
from typing import Dict

import pandas as pd
import gradio as gr
from dotenv import load_dotenv

from matcher import rank_resumes
from io_utils import load_text_from_path

# --- make sure the API key is loaded from .env ---
load_dotenv()


def _get_path(file_obj):
    """
    Normalize Gradio file objects to a filesystem path.
    Works for tempfile-like objects, dicts, and plain strings.
    """
    if hasattr(file_obj, "name"):          # e.g., <tempfile> with .name
        return file_obj.name
    if isinstance(file_obj, dict):         # sometimes {'name':..., 'path':...}
        return file_obj.get("path") or file_obj.get("name")
    if isinstance(file_obj, str):          # already a path
        return file_obj
    raise ValueError(f"Unrecognized file object type: {type(file_obj)}")


# ---- Gradio callback ----
def run_match(mode: str, job_file, resume_files):
    """
    mode:
      - 'Manager: Compare multiple resumes to one job'
      - 'Job Seeker: Compare my resume to a job'

    job_file: single job description (TXT or PDF)
    resume_files: list of resumes (TXT or PDF)
    """

    # 1) Validate job file
    if job_file is None:
        msg_df = pd.DataFrame([{"Message": "Please upload a job description file."}])
        return msg_df, None

    job_path = _get_path(job_file)
    job_text = load_text_from_path(job_path)

    # 2) Validate resumes
    if not resume_files:
        who = "resumes" if mode.startswith("Manager") else "your resume"
        msg_df = pd.DataFrame([{"Message": f"Please upload {who} file(s)."}])
        return msg_df, None

    resumes: Dict[str, str] = {}

    # Job Seeker mode: use only the first resume and label it clearly
    if mode.startswith("Job Seeker"):
        first = resume_files[0]
        p = _get_path(first)
        resumes["my_resume.txt"] = load_text_from_path(p)

    # Manager mode: use all uploaded resumes
    else:
        for f in (resume_files or []):
            p = _get_path(f)
            resumes[os.path.basename(p)] = load_text_from_path(p)

    # 3) Rank & tabulate
    rows = rank_resumes(job_text, resumes)
    df = pd.DataFrame(rows)

    # 4) Create a real file path for Gradio 4.x to download (CSV)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    df.to_csv(tmp.name, index=False)
    tmp.flush()
    tmp.close()

    return df, tmp.name


# ---- Build the UI ----
with gr.Blocks(title="CareerAlign – Resume & Job Match") as demo:
    gr.Markdown(
        "# 💼 CareerAlign – Resume & Job Match\n"
        "Use AI to compare resumes to a job posting.\n\n"
        "**Manager mode:** upload one job description and multiple resumes to see who is the best match.\n\n"
        "**Job seeker mode:** upload a job description and your resume to see how well you fit and which skills you might be missing."
    )

    mode = gr.Radio(
        choices=[
            "Manager: Compare multiple resumes to one job",
            "Job Seeker: Compare my resume to a job",
        ],
        value="Manager: Compare multiple resumes to one job",
        label="Select mode",
    )

    with gr.Row():
        job = gr.File(
            label="Job Description (.txt or .pdf)",
            file_types=["text", ".pdf"]
        )
        resumes = gr.Files(
            label="Resumes (.txt or .pdf)",
            file_types=["text", ".pdf"],
            file_count="multiple"  # Gradio 4.x parameter
        )

    run_btn = gr.Button("Run Match", variant="primary")
    reset_btn = gr.Button("Reset", variant="secondary")

    out_table = gr.Dataframe(label="Ranked Results", interactive=False)
    out_csv = gr.File(label="Download Results (CSV)")

    # Wire buttons
    run_btn.click(
        fn=run_match,
        inputs=[mode, job, resumes],
        outputs=[out_table, out_csv],
    )

    # Reset: clear table + file output
    reset_btn.click(
        fn=lambda: (None, None),
        inputs=None,
        outputs=[out_table, out_csv],
    )


if __name__ == "__main__":
    demo.launch()

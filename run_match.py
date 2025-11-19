from io_utils import load_text_from_path, load_texts_from_dir
from matcher import rank_resumes
import pandas as pd

job = load_text_from_path("data/job.txt")
resumes = load_texts_from_dir("data/resumes")
rows = rank_resumes(job, resumes)

df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv("out_rankings.csv", index=False)
print("\nSaved out_rankings.csv")

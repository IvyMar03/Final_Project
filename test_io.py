from io_utils import load_text_from_path, load_texts_from_dir, clean_text

print("Single file (job.txt):")
job = load_text_from_path("data/job.txt")
print(job[:200], "...\n")

print("Folder (resumes/):")
resumes = load_texts_from_dir("data/resumes")
for k, v in resumes.items():
    print("-", k, "=>", v[:120], "...")

import pandas as pd
import re
import json

INPUT_FILE = "data/raw/job_skill_set/data/train-00000-of-00001.parquet"
OUTPUT_FILE = "data/processed/jobs_cleaned.jsonl"


def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


df = pd.read_parquet(INPUT_FILE)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        job = {
            "job_id": str(row["job_id"]),
            "category": clean_text(row["category"]),
            "job_title": clean_text(row["job_title"]),
            "job_description": clean_text(row["job_description"]),
            "job_skill_set": row["job_skill_set"]
        }

        f.write(json.dumps(job, ensure_ascii=False) + "\n")

print("Processed jobs:", len(df))
print("Output:", OUTPUT_FILE)

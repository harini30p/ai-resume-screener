import pandas as pd

FILE = "data/raw/job_skill_set/data/train-00000-of-00001.parquet"

df = pd.read_parquet(FILE)

print("Rows:", len(df))
print("Duplicate rows:", df.duplicated().sum())
print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate job IDs:", df["job_id"].duplicated().sum())
print("Unique categories:", df["category"].nunique())
print("Unique job titles:", df["job_title"].nunique())

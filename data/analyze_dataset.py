import json
from collections import Counter

file_path = "data/raw/resumes/master_resumes.jsonl"

unknown_counts = Counter()

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        resume = json.loads(line)
        text = json.dumps(resume)

        if "Unknown" in text:
            unknown_counts["resumes_with_unknown"] += 1

        unknown_counts["total_unknown_values"] += text.count("Unknown")

print("Total resumes:", 4817)
print("Resumes containing 'Unknown':", unknown_counts["resumes_with_unknown"])
print("Total 'Unknown' occurrences:", unknown_counts["total_unknown_values"])
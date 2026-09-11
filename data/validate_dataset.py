import json

file_path = "data/raw/resumes/master_resumes.jsonl"

total = 0
invalid = []

with open(file_path, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        total += 1
        try:
            json.loads(line)
        except json.JSONDecodeError:
            invalid.append(line_number)

print("Total records:", total)
print("Invalid records:", len(invalid))

if invalid:
    print("Invalid line numbers:", invalid[:20])
else:
    print("All records are valid JSON.")
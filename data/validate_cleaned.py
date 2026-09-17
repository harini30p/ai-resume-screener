import json

FILE = "data/processed/resumes_cleaned.jsonl"

records = 0
unknown_count = 0
name_count = 0
email_count = 0
phone_count = 0

with open(FILE, "r", encoding="utf-8") as f:
    for line in f:
        records += 1
        resume = json.loads(line)

        personal_info = resume.get("personal_info", {})

        if "name" in personal_info:
            name_count += 1

        if "email" in personal_info:
            email_count += 1

        if "phone" in personal_info:
            phone_count += 1

        unknown_count += line.count('"Unknown"')

print("Records:", records)
print("Name fields:", name_count)
print("Email fields:", email_count)
print("Phone fields:", phone_count)
print("Unknown occurrences:", unknown_count)

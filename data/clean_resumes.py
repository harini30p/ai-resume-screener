import json
import re

INPUT_FILE = "data/raw/resumes/master_resumes.jsonl"
OUTPUT_FILE = "data/processed/resumes_cleaned.jsonl"


def clean_value(value):
    """Convert Unknown values to None and normalize text."""
    if isinstance(value, str):
        value = value.strip()

        if value.lower() in {"unknown", "n/a", "na", "null", ""}:
            return None

        # Replace embedded "Unknown" values inside JSON-like strings
        value = re.sub(r'"Unknown"', 'null', value, flags=re.IGNORECASE)

        # Normalize repeated whitespace
        value = re.sub(r"\s+", " ", value)

        return value

    if isinstance(value, list):
        return [clean_value(item) for item in value]

    if isinstance(value, dict):
        return {
            key: clean_value(val)
            for key, val in value.items()
        }

    return value


def clean_resume(resume):
    """Clean one resume and remove direct contact information."""

    cleaned = clean_value(resume)

    # Remove direct contact information from processed data
    personal_info = cleaned.get("personal_info", {})

    if isinstance(personal_info, dict):
        personal_info.pop("name", None)
        personal_info.pop("email", None)
        personal_info.pop("phone", None)

    cleaned["personal_info"] = personal_info

    return cleaned


def main():
    seen = set()
    total = 0
    duplicates = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            total += 1

            resume = json.loads(line)
            cleaned = clean_resume(resume)

            fingerprint = json.dumps(
                cleaned,
                sort_keys=True,
                ensure_ascii=False
            )

            if fingerprint in seen:
                duplicates += 1
                continue

            seen.add(fingerprint)

            outfile.write(
                json.dumps(
                    cleaned,
                    ensure_ascii=False
                ) + "\n"
            )

    print("Original records:", total)
    print("Duplicates removed:", duplicates)
    print("Cleaned records:", total - duplicates)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
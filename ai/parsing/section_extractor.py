import json

INPUT_FILE = "data/processed/resumes_with_skills.jsonl"
OUTPUT_FILE = "data/processed/resumes_structured.jsonl"


def remove_none(value):
    """Remove None values and empty containers recursively."""

    if isinstance(value, dict):
        cleaned = {}

        for key, item in value.items():
            cleaned_item = remove_none(item)

            if cleaned_item not in (None, "", [], {}):
                cleaned[key] = cleaned_item

        return cleaned

    if isinstance(value, list):
        cleaned = []

        for item in value:
            cleaned_item = remove_none(item)

            if cleaned_item not in (None, "", [], {}):
                cleaned.append(cleaned_item)

        return cleaned

    return value


def extract_sections(resume):
    """Extract and normalize education, experience, and projects."""

    structured = {
        "education": remove_none(resume.get("education", [])),
        "experience": remove_none(resume.get("experience", [])),
        "projects": remove_none(resume.get("projects", []))
    }

    return structured


def main():
    total = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            resume = json.loads(line)

            structured = extract_sections(resume)

            resume["education"] = structured["education"]
            resume["experience"] = structured["experience"]
            resume["projects"] = structured["projects"]

            outfile.write(
                json.dumps(
                    resume,
                    ensure_ascii=False
                ) + "\n"
            )

            total += 1

    print("Processed resumes:", total)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
import json


INPUT_FILE = "data/processed/resumes_cleaned.jsonl"
OUTPUT_FILE = "data/processed/resumes_parsed.jsonl"


def parse_resume(resume):
    """Convert a cleaned resume into a consistent parser output."""

    personal_info = resume.get("personal_info", {})
    skills = resume.get("skills", {})
    
    parsed = {
        "location": personal_info.get("location"),
        "summary": personal_info.get("summary"),
        "experience": resume.get("experience", []),
        "education": resume.get("education", []),
        "skills": skills,
        "projects": resume.get("projects", []),
        "certifications": resume.get("certifications")
    }

    return parsed


def main():
    total = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            resume = json.loads(line)
            parsed = parse_resume(resume)

            outfile.write(
                json.dumps(
                    parsed,
                    ensure_ascii=False
                ) + "\n"
            )

            total += 1

    print("Parsed resumes:", total)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
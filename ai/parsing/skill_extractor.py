import json
import re

INPUT_FILE = "data/processed/resumes_parsed.jsonl"
OUTPUT_FILE = "data/processed/resumes_with_skills.jsonl"


# Common technical and professional skills to detect.
SKILL_LIST = [
    "python",
    "java",
    "c++",
    "c#",
    "javascript",
    "typescript",
    "sql",
    "html",
    "css",
    "react",
    "angular",
    "node.js",
    "django",
    "flask",
    "fastapi",
    "spring",
    "git",
    "github",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "machine learning",
    "deep learning",
    "natural language processing",
    "nlp",
    "artificial intelligence",
    "data science",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "spark",
    "tableau",
    "power bi",
    "excel",
    "mongodb",
    "mysql",
    "postgresql",
    "oracle",
    "rest api",
    "api",
    "agile",
    "scrum",
    "communication",
    "leadership",
    "project management",
]


def extract_skills(text):
    """Extract known skills from resume text."""

    if not text:
        return []

    text = text.lower()
    found_skills = []

    for skill in SKILL_LIST:
        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"

        if re.search(pattern, text):
            found_skills.append(skill)

    return found_skills


def resume_to_text(resume):
    """Convert important resume fields into searchable text."""

    parts = []

    if resume.get("summary"):
        parts.append(str(resume["summary"]))

    for section in ["experience", "education", "projects", "certifications"]:
        value = resume.get(section)

        if value:
            parts.append(json.dumps(value, ensure_ascii=False))

    skills = resume.get("skills")

    if skills:
        parts.append(json.dumps(skills, ensure_ascii=False))

    return " ".join(parts)


def main():
    total = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            resume = json.loads(line)

            text = resume_to_text(resume)
            extracted_skills = extract_skills(text)

            resume["extracted_skills"] = extracted_skills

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
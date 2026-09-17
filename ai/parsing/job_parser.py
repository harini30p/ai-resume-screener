import json

INPUT_FILE = "data/processed/jobs_cleaned.jsonl"
OUTPUT_FILE = "data/processed/jobs_parsed.jsonl"


def parse_job(job):
    """Convert a cleaned job description into a consistent parser output."""

    parsed = {
        "job_id": job.get("job_id"),
        "category": job.get("category"),
        "job_title": job.get("job_title"),
        "job_description": job.get("job_description"),
        "required_skills": job.get("job_skill_set", [])
    }

    return parsed


def main():
    total = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            job = json.loads(line)
            parsed = parse_job(job)

            outfile.write(
                json.dumps(
                    parsed,
                    ensure_ascii=False
                ) + "\n"
            )

            total += 1

    print("Parsed jobs:", total)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
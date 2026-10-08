"""
Sample database seed utility for AI Resume Screener.

Loads a controlled, small number of sample jobs and structured resumes from:
- data/processed/jobs_parsed.jsonl
- data/processed/resumes_structured.jsonl

Does NOT run automatically. Does NOT alter original JSONL files.
"""

import argparse
import ast
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from database.connection import SessionLocal, init_db
from database.models import Job, Resume, User

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Base project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOBS_FILE = PROJECT_ROOT / "data" / "processed" / "jobs_parsed.jsonl"
RESUMES_FILE = PROJECT_ROOT / "data" / "processed" / "resumes_structured.jsonl"


def _parse_job_skills(skill_set: Any) -> List[str]:
    """Safely parse required skills string or list into a list of strings."""
    if isinstance(skill_set, list):
        return [str(s).strip() for s in skill_set if str(s).strip()]
    if isinstance(skill_set, str):
        trimmed = skill_set.strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            try:
                parsed = ast.literal_eval(trimmed)
                if isinstance(parsed, (list, tuple, set)):
                    return [str(s).strip() for s in parsed if str(s).strip()]
            except (ValueError, SyntaxError):
                pass
        if "," in trimmed:
            return [s.strip() for s in trimmed.split(",") if s.strip()]
        if trimmed:
            return [trimmed]
    return []


def create_demo_users(db: Session) -> Dict[str, User]:
    """Create default demo applicant and recruiter accounts if not present."""
    users = {}

    # Demo Recruiter
    recruiter = db.query(User).filter(User.email == "recruiter@demo.com").first()
    if not recruiter:
        recruiter = User(
            email="recruiter@demo.com",
            hashed_password="demo_hashed_password_recruiter",
            full_name="Sarah Jenkins (Recruiter)",
            role="recruiter",
        )
        db.add(recruiter)
        db.flush()
        logger.info("Created demo recruiter: %s (id=%d)", recruiter.email, recruiter.id)
    users["recruiter"] = recruiter

    # Demo Applicant
    applicant = db.query(User).filter(User.email == "applicant@demo.com").first()
    if not applicant:
        applicant = User(
            email="applicant@demo.com",
            hashed_password="demo_hashed_password_applicant",
            full_name="Alex Chen (Applicant)",
            role="applicant",
        )
        db.add(applicant)
        db.flush()
        logger.info("Created demo applicant: %s (id=%d)", applicant.email, applicant.id)
    users["applicant"] = applicant

    return users


def seed_jobs(db: Session, max_records: int = 5, recruiter_id: Optional[int] = None) -> int:
    """Read up to `max_records` from jobs_parsed.jsonl and insert into database."""
    if not JOBS_FILE.exists():
        logger.warning("Jobs file not found at %s. Skipping job seed.", JOBS_FILE)
        return 0

    inserted = 0
    with open(JOBS_FILE, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if inserted >= max_records:
                break
            line = line.strip()
            if not line:
                continue

            try:
                job_data = json.loads(line)
                job_id = str(job_data.get("job_id", f"sample_job_{idx + 1}"))

                # Check if job already exists
                existing = db.query(Job).filter(Job.id == job_id).first()
                if existing:
                    continue

                req_skills = _parse_job_skills(
                    job_data.get("required_skills") or job_data.get("job_skill_set", [])
                )

                job = Job(
                    id=job_id,
                    recruiter_id=recruiter_id,
                    job_title=job_data.get("job_title", "Untitled Position"),
                    category=job_data.get("category"),
                    job_description=job_data.get("job_description", ""),
                    required_skills=req_skills,
                    is_active=True,
                )
                db.add(job)
                inserted += 1
            except Exception as e:
                logger.warning("Failed to parse/insert job line %d: %s", idx + 1, e)

    db.commit()
    logger.info("Seeded %d sample jobs.", inserted)
    return inserted


def seed_resumes(db: Session, max_records: int = 5, user_id: Optional[int] = None) -> int:
    """Read up to `max_records` from resumes_structured.jsonl and insert into database."""
    if not RESUMES_FILE.exists():
        logger.warning("Resumes file not found at %s. Skipping resume seed.", RESUMES_FILE)
        return 0

    inserted = 0
    with open(RESUMES_FILE, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if inserted >= max_records:
                break
            line = line.strip()
            if not line:
                continue

            try:
                resume_data = json.loads(line)
                filename = f"sample_candidate_{idx + 1}.json"

                # Check if resume with this filename already exists for user
                existing = db.query(Resume).filter(Resume.filename == filename).first()
                if existing:
                    continue

                raw_summary = resume_data.get("summary", "")

                resume = Resume(
                    user_id=user_id,
                    filename=filename,
                    file_path=None,
                    raw_text=raw_summary,
                    parsed_data=resume_data,
                )
                db.add(resume)
                inserted += 1
            except Exception as e:
                logger.warning("Failed to parse/insert resume line %d: %s", idx + 1, e)

    db.commit()
    logger.info("Seeded %d sample structured resumes.", inserted)
    return inserted


def seed_database(
    db: Session,
    num_jobs: int = 5,
    num_resumes: int = 5,
    create_users: bool = True,
) -> Dict[str, int]:
    """
    Main programmatic entrypoint to seed a controlled sample of records.
    """
    results = {"users": 0, "jobs": 0, "resumes": 0}

    recruiter_id = None
    applicant_id = None

    if create_users:
        demo_users = create_demo_users(db)
        results["users"] = len(demo_users)
        recruiter_id = demo_users["recruiter"].id
        applicant_id = demo_users["applicant"].id

    if num_jobs > 0:
        results["jobs"] = seed_jobs(db, max_records=num_jobs, recruiter_id=recruiter_id)

    if num_resumes > 0:
        results["resumes"] = seed_resumes(db, max_records=num_resumes, user_id=applicant_id)

    return results


def main():
    parser = argparse.ArgumentParser(description="Seed database with sample records for local testing.")
    parser.add_argument("--jobs", type=int, default=5, help="Number of sample jobs to seed (default: 5)")
    parser.add_argument("--resumes", type=int, default=5, help="Number of sample resumes to seed (default: 5)")
    parser.add_argument("--no-users", action="store_true", help="Skip creating demo users")
    args = parser.parse_args()

    init_db()
    with SessionLocal() as db:
        res = seed_database(
            db=db,
            num_jobs=args.jobs,
            num_resumes=args.resumes,
            create_users=not args.no_users,
        )
        logger.info("Seed complete: %s", res)


if __name__ == "__main__":
    main()

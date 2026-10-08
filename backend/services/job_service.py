"""
Job Service for managing job descriptions, posting creation, and database retrieval.
"""

from typing import List, Optional
import uuid
from sqlalchemy.orm import Session

from database.models import Job
from database.schemas import JobCreate, JobUpdate


def create_job(db: Session, job_in: JobCreate) -> Job:
    """Create a new job posting or update if explicit ID already exists."""
    job_id = job_in.id or f"job_{uuid.uuid4().hex[:12]}"
    existing = get_job_by_id(db, job_id)
    if existing:
        existing.job_title = job_in.job_title
        existing.category = job_in.category
        existing.job_description = job_in.job_description
        existing.required_skills = job_in.required_skills or []
        existing.is_active = job_in.is_active
        existing.recruiter_id = job_in.recruiter_id
        db.commit()
        db.refresh(existing)
        return existing

    job = Job(
        id=job_id,
        recruiter_id=job_in.recruiter_id,
        job_title=job_in.job_title,
        category=job_in.category,
        job_description=job_in.job_description,
        required_skills=job_in.required_skills or [],
        is_active=job_in.is_active,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job_by_id(db: Session, job_id: str) -> Optional[Job]:
    """Retrieve a single job posting by ID."""
    return db.query(Job).filter(Job.id == job_id).first()


def list_jobs(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    category: Optional[str] = None,
    active_only: bool = True,
) -> List[Job]:
    """List jobs with optional category filter and pagination."""
    query = db.query(Job)
    if active_only:
        query = query.filter(Job.is_active.is_(True))
    if category:
        query = query.filter(Job.category == category)
    return query.order_by(Job.created_at.desc()).offset(skip).limit(limit).all()


def update_job(db: Session, job_id: str, job_update: JobUpdate) -> Optional[Job]:
    """Update an existing job posting."""
    job = get_job_by_id(db, job_id)
    if not job:
        return None

    update_data = job_update.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(job, field, value)

    db.commit()
    db.refresh(job)
    return job

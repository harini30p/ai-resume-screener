"""
Job endpoints for job description creation, listing, and inspection.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.dependencies import get_database, get_dev_user_id
from backend.services.job_service import create_job, get_job_by_id, list_jobs
from database.schemas import JobCreate, JobRead

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.post(
    "",
    response_model=JobRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new job posting",
)
def create_new_job(
    job_in: JobCreate,
    recruiter_id: Optional[int] = Query(
        default=None,
        description="Optional recruiter user ID (dev-mode)",
    ),
    dev_header_user_id: Optional[int] = Depends(get_dev_user_id),
    db: Session = Depends(get_database),
) -> JobRead:
    """Create a job description and persist it into the database."""
    effective_recruiter_id = job_in.recruiter_id or recruiter_id or dev_header_user_id
    job_in.recruiter_id = effective_recruiter_id
    return create_job(db=db, job_in=job_in)


@router.get(
    "",
    response_model=List[JobRead],
    summary="List job postings",
)
def get_jobs(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    category: Optional[str] = Query(default=None, description="Filter by job category"),
    active_only: bool = Query(default=True, description="Only return active postings"),
    db: Session = Depends(get_database),
) -> List[JobRead]:
    """Retrieve job vacancies with optional category filtering."""
    return list_jobs(db, skip=skip, limit=limit, category=category, active_only=active_only)


@router.get(
    "/{job_id}",
    response_model=JobRead,
    summary="Get job posting details by ID",
)
def get_job(
    job_id: str,
    db: Session = Depends(get_database),
) -> JobRead:
    """Retrieve complete description and required skill list for a job posting."""
    job = get_job_by_id(db, job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{job_id}' not found.",
        )
    return job

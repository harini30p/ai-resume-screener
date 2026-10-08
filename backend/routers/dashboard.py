"""
Dashboard analytics endpoints for applicant and recruiter metric summaries.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.dependencies import get_database, get_dev_user_id
from database.models import Job, Resume, ScreeningResult, User

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get(
    "/applicant-stats",
    summary="Get aggregated statistics for applicant dashboard",
)
def get_applicant_stats(
    user_id: Optional[int] = Query(default=None, description="Optional applicant user ID"),
    dev_user_id: Optional[int] = Depends(get_dev_user_id),
    db: Session = Depends(get_database),
) -> Dict[str, Any]:
    """
    Return candidate profile metrics, screening history summary,
    average match scores, and application statuses.
    """
    effective_user_id = user_id or dev_user_id

    # Base resume query
    resume_query = db.query(Resume)
    if effective_user_id is not None:
        resume_query = resume_query.filter(Resume.user_id == effective_user_id)
    total_resumes = resume_query.count()

    # Screening results for candidate resumes
    screening_query = db.query(ScreeningResult)
    if effective_user_id is not None:
        resume_ids = [r.id for r in resume_query.all()]
        screening_query = screening_query.filter(ScreeningResult.resume_id.in_(resume_ids))

    total_screenings = screening_query.count()

    # Average scores
    avg_similarity = (
        screening_query.with_entities(func.avg(ScreeningResult.similarity_score)).scalar()
        or 0.0
    )
    avg_skill_match = (
        screening_query.with_entities(func.avg(ScreeningResult.skill_match_score)).scalar()
        or 0.0
    )

    # Status distribution
    status_counts: Dict[str, int] = {}
    for status_val, count in (
        screening_query.with_entities(ScreeningResult.status, func.count(ScreeningResult.id))
        .group_by(ScreeningResult.status)
        .all()
    ):
        status_counts[status_val or "screened"] = count

    return {
        "total_resumes_uploaded": total_resumes,
        "total_jobs_matched": total_screenings,
        "average_similarity_score": round(float(avg_similarity), 4),
        "average_skill_match_score": round(float(avg_skill_match), 4),
        "status_breakdown": status_counts,
    }


@router.get(
    "/recruiter-stats",
    summary="Get aggregated pipeline metrics for recruiter dashboard",
)
def get_recruiter_stats(
    recruiter_id: Optional[int] = Query(default=None, description="Optional recruiter user ID"),
    dev_user_id: Optional[int] = Depends(get_dev_user_id),
    db: Session = Depends(get_database),
) -> Dict[str, Any]:
    """
    Return hiring pipeline analytics: total job postings, candidate evaluations,
    average fit scores, review status breakdowns, and recruiter ratings.
    """
    effective_recruiter_id = recruiter_id or dev_user_id

    # Job metrics
    job_query = db.query(Job)
    if effective_recruiter_id is not None:
        job_query = job_query.filter(Job.recruiter_id == effective_recruiter_id)

    total_jobs = job_query.count()
    active_jobs = job_query.filter(Job.is_active.is_(True)).count()

    # Screening metrics across recruiter's jobs
    screening_query = db.query(ScreeningResult)
    if effective_recruiter_id is not None:
        job_ids = [j.id for j in job_query.all()]
        screening_query = screening_query.filter(ScreeningResult.job_id.in_(job_ids))

    total_evaluated = screening_query.count()

    avg_similarity = (
        screening_query.with_entities(func.avg(ScreeningResult.similarity_score)).scalar()
        or 0.0
    )
    avg_rating = (
        screening_query.filter(ScreeningResult.recruiter_rating.isnot(None))
        .with_entities(func.avg(ScreeningResult.recruiter_rating))
        .scalar()
        or 0.0
    )

    # Status breakdown
    status_counts: Dict[str, int] = {}
    for status_val, count in (
        screening_query.with_entities(ScreeningResult.status, func.count(ScreeningResult.id))
        .group_by(ScreeningResult.status)
        .all()
    ):
        status_counts[status_val or "screened"] = count

    return {
        "total_jobs_posted": total_jobs,
        "active_jobs": active_jobs,
        "total_candidates_screened": total_evaluated,
        "average_candidate_similarity": round(float(avg_similarity), 4),
        "average_recruiter_rating": round(float(avg_rating), 2),
        "pipeline_status_breakdown": status_counts,
    }

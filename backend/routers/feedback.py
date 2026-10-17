"""
Feedback endpoints for recruiter candidate ratings and qualitative review notes.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.dependencies import get_database
from database.models import Job, Resume, ScreeningResult
from database.schemas import ScreeningResultRead

router = APIRouter(prefix="/feedback", tags=["Feedback"])


class SubmitFeedbackRequest(BaseModel):
    resume_id: int = Field(..., description="Candidate resume ID")
    job_id: str = Field(..., description="Job posting ID")
    recruiter_rating: int = Field(..., ge=1, le=5, description="Recruiter score from 1 to 5")
    recruiter_notes: Optional[str] = Field(default=None, description="Qualitative feedback comments")
    status: Optional[str] = Field(
        default="reviewed",
        description="Candidate review status ('screened', 'reviewed', 'shortlisted', 'rejected')",
    )


@router.post(
    "/submit",
    response_model=ScreeningResultRead,
    summary="Submit recruiter feedback and rating for a candidate match",
)
def submit_feedback(
    req: SubmitFeedbackRequest,
    db: Session = Depends(get_database),
) -> ScreeningResultRead:
    """
    Save or update recruiter feedback rating and review notes for a candidate-job match.
    """
    # Verify resume exists
    resume = db.query(Resume).filter(Resume.id == req.resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {req.resume_id} not found.",
        )

    # Verify job exists
    job = db.query(Job).filter(Job.id == req.job_id).first()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{req.job_id}' not found.",
        )

    screening = (
        db.query(ScreeningResult)
        .filter(
            ScreeningResult.resume_id == req.resume_id,
            ScreeningResult.job_id == req.job_id,
        )
        .first()
    )

    if not screening:
        screening = ScreeningResult(
            resume_id=req.resume_id,
            job_id=req.job_id,
            recruiter_rating=req.recruiter_rating,
            recruiter_notes=req.recruiter_notes,
            status=req.status or "reviewed",
        )
        db.add(screening)
    else:
        screening.recruiter_rating = req.recruiter_rating
        screening.recruiter_notes = req.recruiter_notes
        if req.status:
            screening.status = req.status

    db.commit()
    db.refresh(screening)
    return screening


@router.get(
    "/job/{job_id}",
    response_model=List[ScreeningResultRead],
    summary="Get all candidate feedback and screening results for a job",
)
def get_job_feedback(
    job_id: str,
    db: Session = Depends(get_database),
) -> List[ScreeningResultRead]:
    """Retrieve all candidate evaluations and feedback submitted for a specific job."""
    return (
        db.query(ScreeningResult)
        .filter(ScreeningResult.job_id == job_id)
        .order_by(ScreeningResult.created_at.desc())
        .all()
    )

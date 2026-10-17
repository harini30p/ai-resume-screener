"""
Matching and screening endpoints utilizing M2 semantic embeddings,
explicit skill comparison, ranking, and feature engineering.
"""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.dependencies import get_database
from backend.services.matching_service import (
    _prepare_job_dict,
    _prepare_resume_dict,
    rank_jobs_for_candidate_resume,
    screen_and_persist,
    screen_resume_against_job,
)
from database.models import Job, Resume
from database.schemas import ScreeningResultRead

router = APIRouter(prefix="/matching", tags=["Matching & Screening"])


class ScreenCandidateRequest(BaseModel):
    resume_id: int = Field(..., description="ID of the resume to screen")
    job_id: str = Field(..., description="ID of the job description to match against")
    persist: bool = Field(default=True, description="Whether to persist the screening result to database")


class ScreenCandidateResponse(BaseModel):
    resume_id: int
    job_id: str
    job_title: str
    similarity_score: float
    skill_match_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    feature_vector: Optional[Dict[str, Any]] = None


class RankJobsRequest(BaseModel):
    resume_id: int = Field(..., description="ID of the candidate resume")
    top_k: Optional[int] = Field(default=10, ge=1, le=100, description="Max jobs to return")
    category: Optional[str] = Field(default=None, description="Optional job category filter")


class JobRankItem(BaseModel):
    rank: int
    job_id: str
    job_title: str
    similarity_score: float


@router.post(
    "/screen-candidate",
    response_model=ScreenCandidateResponse,
    summary="Screen a candidate resume against a job vacancy",
)
def screen_candidate(
    req: ScreenCandidateRequest,
    db: Session = Depends(get_database),
) -> ScreenCandidateResponse:
    """
    Perform a comprehensive screening evaluation of a candidate resume against a job description.
    Calls M2 SBERT semantic matcher, explicit skill matcher, and feature engineering module.
    """
    resume = db.query(Resume).filter(Resume.id == req.resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {req.resume_id} not found.",
        )

    job = db.query(Job).filter(Job.id == req.job_id).first()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job with ID '{req.job_id}' not found.",
        )

    if req.persist:
        saved_record = screen_and_persist(db=db, resume_id=req.resume_id, job_id=req.job_id)
        return ScreenCandidateResponse(
            resume_id=saved_record.resume_id,
            job_id=saved_record.job_id,
            job_title=job.job_title,
            similarity_score=saved_record.similarity_score or 0.0,
            skill_match_score=saved_record.skill_match_score or 0.0,
            matched_skills=saved_record.matched_skills or [],
            missing_skills=saved_record.missing_skills or [],
            feature_vector=saved_record.feature_vector,
        )

    resume_dict = _prepare_resume_dict(resume)
    job_dict = _prepare_job_dict(job)
    screen_output = screen_resume_against_job(resume_dict, job_dict)
    return ScreenCandidateResponse(**screen_output)


@router.post(
    "/rank-jobs-for-resume",
    response_model=List[JobRankItem],
    summary="Rank available job postings for a candidate resume",
)
def rank_jobs(
    req: RankJobsRequest,
    db: Session = Depends(get_database),
) -> List[JobRankItem]:
    """
    Compare a candidate resume against all active job postings in the database
    and return the top matching jobs sorted by semantic similarity score.
    """
    resume = db.query(Resume).filter(Resume.id == req.resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {req.resume_id} not found.",
        )

    query = db.query(Job).filter(Job.is_active.is_(True))
    if req.category:
        query = query.filter(Job.category == req.category)
    jobs = query.all()

    if not jobs:
        return []

    resume_dict = _prepare_resume_dict(resume)
    jobs_data = [_prepare_job_dict(j) for j in jobs]

    ranked_results = rank_jobs_for_candidate_resume(
        resume_data=resume_dict,
        jobs_data=jobs_data,
        top_k=req.top_k,
    )

    return [
        JobRankItem(
            rank=item.get("rank", idx + 1),
            job_id=str(item.get("job_id")),
            job_title=item.get("job_title", ""),
            similarity_score=item.get("similarity_score", 0.0),
        )
        for idx, item in enumerate(ranked_results)
    ]

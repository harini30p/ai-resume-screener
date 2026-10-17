"""
FastAPI Router for Gemini-powered Generative AI features.

Provides endpoints for:
- POST /api/v1/genai/resume-improvements: Actionable ATS and bullet-point improvement advice
- POST /api/v1/genai/recommended-roles: Career trajectory and matching job role recommendations
- POST /api/v1/genai/interview-questions: Tailored technical, behavioral, and situational interview prep
- GET /api/v1/genai/insights/{resume_id}: Retrieve persisted AI insights from database
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from backend.dependencies import get_database
from backend.services.gemini_service import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiResponseError,
    format_job_context,
    format_resume_context,
    generate_interview_questions,
    generate_recommended_roles,
    generate_resume_improvements,
    get_insights_by_resume,
    save_interview_questions,
    save_recommended_roles,
    save_resume_improvements,
)
from database.models import Job, Resume
from database.schemas import AIInsightRead

router = APIRouter(prefix="/genai", tags=["Generative AI"])


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------

class ResumeImprovementsRequest(BaseModel):
    resume_id: int = Field(..., description="ID of the candidate resume to analyze")


class ResumeImprovementsResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    insight_id: int
    resume_id: int
    improvement_suggestions: Dict[str, Any]
    created_at: datetime


class RecommendedRolesRequest(BaseModel):
    resume_id: int = Field(..., description="ID of the candidate resume")


class RecommendedRolesResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    insight_id: int
    resume_id: int
    recommended_roles: Dict[str, Any]
    created_at: datetime


class InterviewQuestionsRequest(BaseModel):
    resume_id: int = Field(..., description="ID of the candidate resume")
    job_id: str = Field(..., description="ID of the target job vacancy")


class InterviewQuestionsResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    insight_id: int
    resume_id: int
    job_id: str
    interview_questions: Dict[str, Any]
    created_at: datetime


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/resume-improvements",
    response_model=ResumeImprovementsResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate resume improvement and ATS suggestions",
)
def get_resume_improvements(
    req: ResumeImprovementsRequest,
    db: Session = Depends(get_database),
) -> ResumeImprovementsResponse:
    """
    Generate tailored, constructive resume improvement suggestions based strictly on the
    candidate's actual resume data and extracted skills. Persists results to the database.
    """
    resume = db.query(Resume).filter(Resume.id == req.resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {req.resume_id} not found.",
        )

    resume_context = format_resume_context(resume)

    try:
        suggestions = generate_resume_improvements(resume_context)
    except GeminiConfigError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        )
    except (GeminiAPIError, GeminiResponseError) as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(err),
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate resume improvements: {str(err)}",
        )

    saved_insight = save_resume_improvements(
        db=db,
        resume_id=req.resume_id,
        suggestions=suggestions,
    )

    return ResumeImprovementsResponse(
        insight_id=saved_insight.id,
        resume_id=saved_insight.resume_id,
        improvement_suggestions=saved_insight.improvement_suggestions,
        created_at=saved_insight.created_at,
    )


@router.post(
    "/recommended-roles",
    response_model=RecommendedRolesResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate matching job role recommendations",
)
def get_recommended_roles(
    req: RecommendedRolesRequest,
    db: Session = Depends(get_database),
) -> RecommendedRolesResponse:
    """
    Analyze candidate's skills and experience to recommend matching career roles with rationale.
    Prioritizes active vacancies existing in the database where applicable.
    """
    resume = db.query(Resume).filter(Resume.id == req.resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {req.resume_id} not found.",
        )

    resume_context = format_resume_context(resume)

    # Contextualize with active job titles from the database if present
    active_jobs = (
        db.query(Job.job_title)
        .filter(Job.is_active.is_(True))
        .limit(25)
        .all()
    )
    available_titles = [j[0] for j in active_jobs if j[0]]

    try:
        roles_data = generate_recommended_roles(
            resume_context=resume_context,
            available_job_titles=available_titles,
        )
    except GeminiConfigError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        )
    except (GeminiAPIError, GeminiResponseError) as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(err),
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate recommended roles: {str(err)}",
        )

    saved_insight = save_recommended_roles(
        db=db,
        resume_id=req.resume_id,
        roles_data=roles_data,
    )

    return RecommendedRolesResponse(
        insight_id=saved_insight.id,
        resume_id=saved_insight.resume_id,
        recommended_roles=saved_insight.recommended_roles,
        created_at=saved_insight.created_at,
    )


@router.post(
    "/interview-questions",
    response_model=InterviewQuestionsResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate tailored interview preparation questions",
)
def get_interview_questions(
    req: InterviewQuestionsRequest,
    db: Session = Depends(get_database),
) -> InterviewQuestionsResponse:
    """
    Generate tailored technical, behavioral, and situational interview practice questions
    based on the candidate's actual background and target job vacancy requirements.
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

    resume_context = format_resume_context(resume)
    job_context = format_job_context(job)

    try:
        questions_data = generate_interview_questions(
            resume_context=resume_context,
            job_context=job_context,
        )
    except GeminiConfigError as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(err),
        )
    except (GeminiAPIError, GeminiResponseError) as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(err),
        )
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate interview questions: {str(err)}",
        )

    saved_insight = save_interview_questions(
        db=db,
        resume_id=req.resume_id,
        job_id=req.job_id,
        questions_data=questions_data,
    )

    return InterviewQuestionsResponse(
        insight_id=saved_insight.id,
        resume_id=saved_insight.resume_id,
        job_id=saved_insight.job_id,
        interview_questions=saved_insight.interview_questions,
        created_at=saved_insight.created_at,
    )


@router.get(
    "/insights/{resume_id}",
    response_model=List[AIInsightRead],
    summary="Retrieve stored AI insights for a candidate resume",
)
def get_stored_insights(
    resume_id: int,
    job_id: Optional[str] = Query(default=None, description="Optional job ID filter"),
    db: Session = Depends(get_database),
) -> List[AIInsightRead]:
    """
    Retrieve previously generated and persisted AI insights from the database.
    Allows frontend dashboards to reload insights without re-querying the Gemini API.
    """
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {resume_id} not found.",
        )

    return get_insights_by_resume(db=db, resume_id=resume_id, job_id=job_id)

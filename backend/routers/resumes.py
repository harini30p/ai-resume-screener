"""
Resume endpoints for file upload, retrieval, and candidate document management.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.dependencies import get_database, get_dev_user_id
from backend.services.resume_service import (
    get_resume_by_id,
    list_resumes,
    process_and_save_resume,
)
from database.schemas import ResumeRead

router = APIRouter(prefix="/resumes", tags=["Resumes"])


@router.post(
    "/upload",
    response_model=ResumeRead,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and parse resume (PDF or DOCX)",
)
async def upload_resume(
    file: UploadFile = File(..., description="Resume document in .pdf or .docx format"),
    user_id: Optional[int] = Query(
        default=None,
        description="Optional user ID to associate with this resume (dev-mode)",
    ),
    dev_header_user_id: Optional[int] = Depends(get_dev_user_id),
    db: Session = Depends(get_database),
) -> ResumeRead:
    """
    Upload a candidate resume, extract raw text using PyMuPDF / python-docx,
    structure the data through the M1 parsing pipeline, and store it in the database.
    """
    effective_user_id = user_id or dev_header_user_id
    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    resume = process_and_save_resume(
        db=db,
        upload_file=file,
        file_bytes=contents,
        user_id=effective_user_id,
    )
    return resume


@router.get(
    "",
    response_model=List[ResumeRead],
    summary="List uploaded resumes",
)
def get_resumes(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    user_id: Optional[int] = Query(default=None, description="Filter by user ID"),
    db: Session = Depends(get_database),
) -> List[ResumeRead]:
    """Retrieve a list of uploaded candidate resumes with pagination."""
    return list_resumes(db, skip=skip, limit=limit, user_id=user_id)


@router.get(
    "/{resume_id}",
    response_model=ResumeRead,
    summary="Get resume details by ID",
)
def get_resume(
    resume_id: int,
    db: Session = Depends(get_database),
) -> ResumeRead:
    """Retrieve full details and M1 parsed structured JSON for a specific resume."""
    resume = get_resume_by_id(db, resume_id)
    if not resume:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with ID {resume_id} not found.",
        )
    return resume

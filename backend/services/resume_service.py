"""
Resume Service for document upload, text extraction (PDF/DOCX),
and M1 parsing adapter.
"""

import io
import os
from typing import Any, Dict, List, Optional
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

# Text extraction dependencies
try:
    import pymupdf as fitz
except ImportError:
    import fitz  # Fallback
import docx  # python-docx

# M1 parsing utilities (direct integration without duplication)
from ai.parsing.resume_parser import parse_resume
from ai.parsing.section_extractor import extract_sections
from ai.parsing.skill_extractor import extract_skills

from database.models import Resume


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract full raw text from PDF document bytes using PyMuPDF."""
    text_chunks: List[str] = []
    try:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                text = page.get_text()
                if text:
                    text_chunks.append(text)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read PDF file: {str(e)}",
        )
    return "\n".join(text_chunks).strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract full raw text from Word DOCX document bytes using python-docx."""
    text_chunks: List[str] = []
    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        for para in doc.paragraphs:
            if para.text.strip():
                text_chunks.append(para.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_chunks.append(row_text)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read DOCX file: {str(e)}",
        )
    return "\n".join(text_chunks).strip()


def parse_raw_resume_text(raw_text: str) -> Dict[str, Any]:
    """
    Adapter bridging extracted document text to M1's structured resume format.
    Calls M1's `parse_resume`, `extract_skills`, and `extract_sections` directly.
    """
    # 1. Use M1 skill extraction function on raw text
    extracted_skills = extract_skills(raw_text)

    # 2. Extract candidate summary / top snippet
    first_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    summary_candidate = " ".join(first_lines[:4])[:500] if first_lines else ""

    raw_dict = {
        "personal_info": {
            "location": {"city": None, "country": None, "remote_preference": None},
            "summary": summary_candidate,
        },
        "experience": [],
        "education": [],
        "skills": {},
        "projects": [],
        "certifications": None,
    }

    # 3. Process via M1 parse_resume
    parsed_dict = parse_resume(raw_dict)
    parsed_dict["extracted_skills"] = extracted_skills

    # 4. Clean and normalize using M1 section extractor
    normalized_sections = extract_sections(parsed_dict)
    parsed_dict["education"] = normalized_sections.get("education", [])
    parsed_dict["experience"] = normalized_sections.get("experience", [])
    parsed_dict["projects"] = normalized_sections.get("projects", [])

    return parsed_dict


def process_and_save_resume(
    db: Session,
    upload_file: UploadFile,
    file_bytes: bytes,
    user_id: Optional[int] = None,
) -> Resume:
    """
    Validate, extract text from PDF/DOCX, parse via M1 pipeline, and persist to database.
    """
    filename = upload_file.filename or "uploaded_resume"
    extension = os.path.splitext(filename)[1].lower()

    if extension == ".pdf":
        raw_text = extract_text_from_pdf(file_bytes)
    elif extension in [".docx", ".doc"]:
        raw_text = extract_text_from_docx(file_bytes)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{extension}'. Please upload a .pdf or .docx file.",
        )

    if not raw_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file contained no readable text.",
        )

    # Parse via M1 adapter
    parsed_data = parse_raw_resume_text(raw_text)

    # Persist to database
    resume = Resume(
        user_id=user_id,
        filename=filename,
        file_path=None,
        raw_text=raw_text,
        parsed_data=parsed_data,
    )
    db.add(resume)
    db.commit()
    db.refresh(resume)
    return resume


def get_resume_by_id(db: Session, resume_id: int) -> Optional[Resume]:
    """Retrieve a single resume record by ID."""
    return db.query(Resume).filter(Resume.id == resume_id).first()


def list_resumes(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    user_id: Optional[int] = None,
) -> List[Resume]:
    """List resumes with optional user filter and pagination."""
    query = db.query(Resume)
    if user_id is not None:
        query = query.filter(Resume.user_id == user_id)
    return query.order_by(Resume.uploaded_at.desc()).offset(skip).limit(limit).all()

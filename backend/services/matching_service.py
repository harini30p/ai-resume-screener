"""
Matching Service adapter for AI Resume Screener.

Integrates the completed M2 modules:
- SBERT Embeddings & Cosine Similarity (ai.matching.matcher)
- Explicit Skill Matching (ai.matching.skill_matcher)
- Tabular Feature Engineering: 20 features (ai.matching.feature_engineering)
- Basic Similarity-Based Ranking (ai.matching.ranker)

Provides a clean interface for FastAPI routers and database persistence.
"""

from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

# Direct M2 imports without duplicating logic
from ai.matching.feature_engineering import build_feature_vector
from ai.matching.matcher import match_resume_to_job
from ai.matching.ranker import rank_jobs_for_resume as m2_rank_jobs_for_resume
from ai.matching.skill_matcher import match_skills

from database.models import Job, Resume, ScreeningResult


def _prepare_resume_dict(resume: Resume) -> Dict[str, Any]:
    """Extract and adapt structured resume dictionary from a Resume model instance."""
    data = resume.parsed_data if isinstance(resume.parsed_data, dict) else {}
    res_dict = dict(data)
    res_dict["id"] = resume.id
    res_dict["resume_id"] = resume.id
    if "summary" not in res_dict or not res_dict["summary"]:
        res_dict["summary"] = resume.raw_text or ""
    return res_dict


def _prepare_job_dict(job: Job) -> Dict[str, Any]:
    """Extract and adapt structured job dictionary from a Job model instance."""
    return {
        "id": job.id,
        "job_id": job.id,
        "job_title": job.job_title,
        "category": job.category,
        "job_description": job.job_description,
        "required_skills": job.required_skills or [],
    }


def screen_resume_against_job(
    resume_data: Dict[str, Any],
    job_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Perform a complete screening evaluation of a candidate resume against a job posting.
    Integrates semantic cosine similarity, explicit skill matching, and 20 tabular features.
    """
    # 1. Semantic Cosine Similarity (M2 Matcher)
    semantic_match = match_resume_to_job(resume_data, job_data)
    similarity_score = semantic_match.get("similarity_score", 0.0)

    # 2. Explicit Skill Matching (M2 Skill Matcher)
    skill_result = match_skills(resume_data, job_data)

    # 3. Tabular Feature Engineering: 20 deterministic features (M2 Feature Engineering)
    try:
        feature_vector = build_feature_vector(resume_data, job_data)
    except Exception:
        feature_vector = None

    return {
        "resume_id": resume_data.get("id") or resume_data.get("resume_id"),
        "job_id": str(job_data.get("id") or job_data.get("job_id")),
        "job_title": job_data.get("job_title", ""),
        "similarity_score": round(float(similarity_score), 4),
        "skill_match_score": round(float(skill_result.get("skill_match_score", 0.0)), 4),
        "matched_skills": skill_result.get("matched_skills", []),
        "missing_skills": skill_result.get("missing_skills", []),
        "feature_vector": feature_vector,
    }


def rank_jobs_for_candidate_resume(
    resume_data: Dict[str, Any],
    jobs_data: List[Dict[str, Any]],
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Rank a list of job postings for a candidate resume using M2 SBERT ranking pipeline.
    """
    if not jobs_data:
        return []
    return m2_rank_jobs_for_resume(resume_data, jobs_data, top_k=top_k)


def screen_and_persist(
    db: Session,
    resume_id: int,
    job_id: str,
) -> Optional[ScreeningResult]:
    """
    Load resume and job from database, run matching evaluation, and persist/update ScreeningResult.
    """
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    job = db.query(Job).filter(Job.id == job_id).first()

    if not resume or not job:
        return None

    resume_dict = _prepare_resume_dict(resume)
    job_dict = _prepare_job_dict(job)

    screen_output = screen_resume_against_job(resume_dict, job_dict)

    # Check for existing screening record
    screening_record = (
        db.query(ScreeningResult)
        .filter(
            ScreeningResult.resume_id == resume_id,
            ScreeningResult.job_id == job_id,
        )
        .first()
    )

    if not screening_record:
        screening_record = ScreeningResult(
            resume_id=resume_id,
            job_id=job_id,
            similarity_score=screen_output["similarity_score"],
            skill_match_score=screen_output["skill_match_score"],
            matched_skills=screen_output["matched_skills"],
            missing_skills=screen_output["missing_skills"],
            feature_vector=screen_output["feature_vector"],
            status="screened",
        )
        db.add(screening_record)
    else:
        screening_record.similarity_score = screen_output["similarity_score"]
        screening_record.skill_match_score = screen_output["skill_match_score"]
        screening_record.matched_skills = screen_output["matched_skills"]
        screening_record.missing_skills = screen_output["missing_skills"]
        screening_record.feature_vector = screen_output["feature_vector"]

    db.commit()
    db.refresh(screening_record)
    return screening_record

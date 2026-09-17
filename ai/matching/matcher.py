"""
Resume-to-Job Matching Module.

This module provides reusable utilities to:
- Convert structured resume records into matching text representations.
- Convert parsed job records into matching text representations.
- Generate embeddings for resumes and job postings.
- Compute cosine similarity matching scores between resumes and jobs.

Dependencies:
- ai.matching.embeddings
- ai.matching.similarity
"""

import ast
from typing import Any, Dict, List, Optional, Union
import numpy as np

from ai.matching.embeddings import generate_embedding, load_embedding_model
from ai.matching.similarity import compute_cosine_similarity


def _format_skills(skills: Any) -> str:
    """Format a skills field (list or string, including stringified lists) into a comma-separated string."""
    if isinstance(skills, str):
        trimmed = skills.strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            try:
                parsed = ast.literal_eval(trimmed)
                if isinstance(parsed, (list, tuple, set)):
                    skills = list(parsed)
            except (ValueError, SyntaxError):
                pass

    if isinstance(skills, list):
        filtered = [str(s).strip().strip("'\"") for s in skills if str(s).strip().strip("'\"")]
        return ", ".join(filtered)
    if isinstance(skills, str):
        return skills.strip()
    return ""


def _format_experience_item(item: Any) -> str:
    """Format a single experience item (dict or string) into a readable line."""
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""

    parts = []
    title = item.get("title")
    company = item.get("company")
    if title and company:
        parts.append(f"{title} at {company}")
    elif title:
        parts.append(str(title))
    elif company:
        parts.append(str(company))

    responsibilities = item.get("responsibilities", [])
    if isinstance(responsibilities, list) and responsibilities:
        resp_text = "; ".join(str(r).strip() for r in responsibilities if str(r).strip())
        if resp_text:
            parts.append(resp_text)
    elif isinstance(responsibilities, str) and responsibilities.strip():
        parts.append(responsibilities.strip())

    tech_env = item.get("technical_environment", {})
    if isinstance(tech_env, dict):
        techs = tech_env.get("technologies", [])
        if isinstance(techs, list) and techs:
            valid_techs = [str(t).strip() for t in techs if str(t).strip()]
            if valid_techs:
                parts.append("Technologies: " + ", ".join(valid_techs))

    return " - ".join(parts)


def _format_education_item(item: Any) -> str:
    """Format a single education item (dict or string) into a readable line."""
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""

    parts = []
    degree_info = item.get("degree", {})
    if isinstance(degree_info, dict):
        level = str(degree_info.get("level", "")).strip()
        field = str(degree_info.get("field", "")).strip()
        if level and field:
            parts.append(f"{level} in {field}")
        elif level or field:
            parts.append(level or field)
    elif isinstance(degree_info, str) and degree_info.strip():
        parts.append(degree_info.strip())

    inst_info = item.get("institution", {})
    if isinstance(inst_info, dict):
        inst_name = str(inst_info.get("name", "")).strip()
        if inst_name:
            parts.append(inst_name)
    elif isinstance(inst_info, str) and inst_info.strip():
        parts.append(inst_info.strip())

    return ", ".join(parts)


def _format_project_item(item: Any) -> str:
    """Format a single project item (dict or string) into a readable line."""
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""

    parts = []
    title = item.get("title")
    if title:
        parts.append(str(title).strip())

    desc = item.get("description")
    if desc:
        parts.append(str(desc).strip())

    techs = item.get("technologies", [])
    if isinstance(techs, list) and techs:
        valid_techs = [str(t).strip() for t in techs if str(t).strip()]
        if valid_techs:
            parts.append("Technologies: " + ", ".join(valid_techs))

    return " - ".join(parts)


def build_resume_text(resume: Dict[str, Any]) -> str:
    """
    Convert a structured resume dictionary into a unified text string for embedding.

    Extracts and concatenates available sections:
    - Summary
    - Extracted Skills (or fallback to skills)
    - Experience
    - Education
    - Projects

    Args:
        resume: Dictionary containing structured resume data.

    Returns:
        str: Deterministic, formatted text representation of the resume.
    """
    sections: List[str] = []

    # 1. Summary
    summary = resume.get("summary")
    if summary and isinstance(summary, str) and summary.strip():
        sections.append(f"Summary: {summary.strip()}")

    # 2. Extracted Skills (fallback to raw skills if missing)
    skills = resume.get("extracted_skills") or resume.get("skills")
    skills_text = _format_skills(skills)
    if skills_text:
        sections.append(f"Skills: {skills_text}")

    # 3. Experience
    experience = resume.get("experience", [])
    if isinstance(experience, list) and experience:
        exp_lines = [_format_experience_item(exp) for exp in experience]
        exp_lines = [line for line in exp_lines if line]
        if exp_lines:
            sections.append("Experience:\n" + "\n".join(exp_lines))
    elif isinstance(experience, str) and experience.strip():
        sections.append(f"Experience:\n{experience.strip()}")

    # 4. Education
    education = resume.get("education", [])
    if isinstance(education, list) and education:
        edu_lines = [_format_education_item(edu) for edu in education]
        edu_lines = [line for line in edu_lines if line]
        if edu_lines:
            sections.append("Education:\n" + "\n".join(edu_lines))
    elif isinstance(education, str) and education.strip():
        sections.append(f"Education:\n{education.strip()}")

    # 5. Projects
    projects = resume.get("projects", [])
    if isinstance(projects, list) and projects:
        proj_lines = [_format_project_item(proj) for proj in projects]
        proj_lines = [line for line in proj_lines if line]
        if proj_lines:
            sections.append("Projects:\n" + "\n".join(proj_lines))
    elif isinstance(projects, str) and projects.strip():
        sections.append(f"Projects:\n{projects.strip()}")

    return "\n\n".join(sections).strip()


def build_job_text(job: Dict[str, Any]) -> str:
    """
    Convert a parsed job dictionary into a unified text string for embedding.

    Extracts and concatenates available fields:
    - Job Title
    - Required Skills
    - Job Description

    Args:
        job: Dictionary containing parsed job description data.

    Returns:
        str: Deterministic, formatted text representation of the job.
    """
    sections: List[str] = []

    # 1. Job Title
    title = job.get("job_title")
    if title and isinstance(title, str) and title.strip():
        sections.append(f"Job Title: {title.strip()}")

    # 2. Required Skills
    req_skills = job.get("required_skills") or job.get("job_skill_set")
    skills_text = _format_skills(req_skills)
    if skills_text:
        sections.append(f"Required Skills: {skills_text}")

    # 3. Job Description
    description = job.get("job_description")
    if description and isinstance(description, str) and description.strip():
        sections.append(f"Job Description:\n{description.strip()}")

    return "\n\n".join(sections).strip()


def embed_resume(
    resume: Dict[str, Any],
    model: Optional[Any] = None,
) -> np.ndarray:
    """
    Generate an SBERT embedding for a structured resume dictionary.

    Args:
        resume: Structured resume record.
        model: Optional pre-loaded SentenceTransformer model or model name.

    Returns:
        np.ndarray: 1D normalized embedding vector of shape (384,).
    """
    text = build_resume_text(resume)
    return generate_embedding(text, model=model, normalize=True)


def embed_job(
    job: Dict[str, Any],
    model: Optional[Any] = None,
) -> np.ndarray:
    """
    Generate an SBERT embedding for a parsed job dictionary.

    Args:
        job: Parsed job record.
        model: Optional pre-loaded SentenceTransformer model or model name.

    Returns:
        np.ndarray: 1D normalized embedding vector of shape (384,).
    """
    text = build_job_text(job)
    return generate_embedding(text, model=model, normalize=True)


def match_resume_to_job(
    resume: Dict[str, Any],
    job: Dict[str, Any],
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Match a single structured resume to a parsed job posting using cosine similarity.

    Args:
        resume: Dictionary containing structured resume record.
        job: Dictionary containing parsed job record.
        model: Optional pre-loaded SentenceTransformer model or model name.

    Returns:
        dict: Result dictionary containing similarity score and identifiers.
    """
    resume_emb = embed_resume(resume, model=model)
    job_emb = embed_job(job, model=model)

    similarity_score = compute_cosine_similarity(resume_emb, job_emb)

    return {
        "similarity_score": round(float(similarity_score), 4),
        "resume_id": resume.get("resume_id") or resume.get("id"),
        "job_id": job.get("job_id"),
        "job_title": job.get("job_title"),
    }

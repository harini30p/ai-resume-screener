"""
Gemini Service for AI Resume Screener.

Integrates the official google-genai SDK to provide Generative AI features:
- Resume improvement suggestions (ATS optimization, impactful phrasing, skill gap recommendations)
- Recommended job roles (career trajectories and best-matching positions with rationale)
- Tailored interview questions (technical, behavioral, and situational preparation questions)

All methods strictly avoid fabricating qualifications, work experiences, or achievements.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from sqlalchemy.orm import Session

from database.models import AIInsight, Job, Resume

load_dotenv()
logger = logging.getLogger(__name__)

# Configurable default model; supports gemini-3.5-flash, gemini-3.5-flash-lite, etc.
DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash"


class GeminiConfigError(Exception):
    """Raised when the Gemini API key or required configuration is missing."""
    pass


class GeminiAPIError(Exception):
    """Raised when an upstream Gemini API call fails."""
    pass


class GeminiResponseError(Exception):
    """Raised when the Gemini response cannot be parsed into the expected JSON structure."""
    pass


def get_gemini_config() -> Dict[str, str]:
    """Retrieve Gemini configuration from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    return {"api_key": api_key, "model": model}


def get_gemini_client() -> genai.Client:
    """
    Initialize and return a google-genai Client instance.
    Raises GeminiConfigError if GEMINI_API_KEY is missing or empty.
    """
    config = get_gemini_config()
    if not config["api_key"]:
        raise GeminiConfigError(
            "Gemini API is not configured. Please set the GEMINI_API_KEY environment variable in your .env file."
        )
    return genai.Client(api_key=config["api_key"])


def format_resume_context(resume: Resume) -> Dict[str, Any]:
    """Format stored resume entity into a clean context dictionary for AI prompts."""
    parsed = resume.parsed_data if isinstance(resume.parsed_data, dict) else {}
    return {
        "summary": parsed.get("summary") or resume.raw_text or "",
        "extracted_skills": parsed.get("extracted_skills") or [],
        "experience": parsed.get("experience") or [],
        "education": parsed.get("education") or [],
        "projects": parsed.get("projects") or [],
        "certifications": parsed.get("certifications"),
    }


def format_job_context(job: Job) -> Dict[str, Any]:
    """Format stored job entity into a clean context dictionary for AI prompts."""
    return {
        "job_title": job.job_title,
        "category": job.category or "General",
        "job_description": job.job_description,
        "required_skills": job.required_skills or [],
    }


def _clean_and_parse_json(raw_text: str) -> Dict[str, Any]:
    """Safely sanitize markdown code blocks and parse raw JSON text into a dict."""
    if not raw_text or not raw_text.strip():
        raise GeminiResponseError("Gemini returned an empty response.")

    cleaned = raw_text.strip()
    # Strip markdown code fences if model enclosed JSON in ```json ... ```
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error("Failed to decode JSON from Gemini output: %s", exc)
        raise GeminiResponseError(f"Model response could not be parsed as JSON: {str(exc)}") from exc

    if not isinstance(parsed, dict):
        raise GeminiResponseError(
            f"Expected JSON object from model, received {type(parsed).__name__}."
        )

    return parsed


def _call_gemini_json(
    prompt: str,
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Invoke Gemini generate_content with JSON response enforcement and error handling."""
    gen_client = client or get_gemini_client()
    config = get_gemini_config()
    primary_model = model or config["model"]

    # Model candidates: primary configured model followed by fallback if temporary 503 occurs
    models_to_try = [primary_model]
    if primary_model == "gemini-3.5-flash":
        models_to_try.append("gemini-3.5-flash-lite")
    elif primary_model == "gemini-3.5-flash-lite":
        models_to_try.append("gemini-3.5-flash")

    last_error = None
    response = None

    for candidate_model in models_to_try:
        try:
            response = gen_client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            if response and getattr(response, "text", None):
                break
        except errors.ServerError as srv_err:
            last_error = srv_err
            logger.warning(
                "Gemini model '%s' returned 503/server error. Attempting next fallback if available: %s",
                candidate_model,
                srv_err,
            )
            continue
        except (errors.APIError, errors.ClientError) as err:
            logger.error("Upstream Gemini API error: %s", err)
            error_msg = getattr(err, "message", str(err))
            raise GeminiAPIError(f"Gemini API request failed: {error_msg}") from err
        except GeminiConfigError:
            raise
        except Exception as err:
            logger.error("Unexpected error calling Gemini API: %s", err)
            raise GeminiAPIError(f"Failed to communicate with Gemini API: {str(err)}") from err

    if not response or not getattr(response, "text", None):
        if last_error:
            error_msg = getattr(last_error, "message", str(last_error))
            raise GeminiAPIError(f"Gemini API request failed: {error_msg}") from last_error
        raise GeminiResponseError("Gemini returned an empty or invalid response.")

    return _clean_and_parse_json(response.text)


# ---------------------------------------------------------------------------
# Domain Feature 1: Resume Improvement Suggestions
# ---------------------------------------------------------------------------

def generate_resume_improvements(
    resume_context: Dict[str, Any],
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate tailored, constructive resume improvement suggestions based strictly
    on the candidate's existing resume content.
    """
    prompt = f"""You are an elite executive career advisor and ATS (Applicant Tracking System) screening specialist.
Analyze the following candidate resume information and generate specific, constructive suggestions.

CRITICAL CONSTRAINTS:
1. Base all advice STRICTLY on the actual resume data provided below.
2. Do NOT invent or fabricate qualifications, past roles, companies, degrees, projects, or metrics.
3. Suggest clear, impactful ways to quantify existing accomplishments without making up fake numbers.
4. Highlight technical skill gaps and actionable bullet-point revisions.

Candidate Resume Data:
{json.dumps(resume_context, ensure_ascii=False, indent=2)}

You MUST respond ONLY with a valid JSON object matching this schema:
{{
  "overall_assessment": "Summary of current resume effectiveness and top areas for improvement",
  "ats_compatibility_score": 75,
  "key_strengths": ["Demonstrated strength 1", "Demonstrated strength 2"],
  "critical_improvements": [
    {{
      "category": "Impact & Metrics",
      "suggestion": "Actionable suggestion on improving description of existing responsibilities",
      "example_revision": "Before vs After rephrasing of an existing experience entry"
    }}
  ],
  "skill_gap_advice": ["Recommended technical/domain skills to learn or highlight based on their profile"],
  "formatting_and_structure": ["Specific guidance on readability, section ordering, and ATS layout"]
}}"""

    raw_output = _call_gemini_json(prompt=prompt, client=client, model=model)

    # Normalize output to guarantee consistent keys
    return {
        "overall_assessment": str(raw_output.get("overall_assessment") or "Resume review completed."),
        "ats_compatibility_score": int(raw_output.get("ats_compatibility_score") or 70),
        "key_strengths": list(raw_output.get("key_strengths") or []),
        "critical_improvements": list(raw_output.get("critical_improvements") or []),
        "skill_gap_advice": list(raw_output.get("skill_gap_advice") or []),
        "formatting_and_structure": list(raw_output.get("formatting_and_structure") or []),
    }


# ---------------------------------------------------------------------------
# Domain Feature 2: Recommended Job Roles
# ---------------------------------------------------------------------------

def generate_recommended_roles(
    resume_context: Dict[str, Any],
    available_job_titles: Optional[List[str]] = None,
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate relevant job role recommendations based on candidate's background and skills.
    Does not present predictions of hiring probability.
    """
    context_jobs = ""
    if available_job_titles:
        titles_snippet = ", ".join(available_job_titles[:20])
        context_jobs = (
            f"\nActive Job Vacancies Currently in the System:\n{titles_snippet}\n"
            "Prioritize or align recommendations with these available vacancies where relevant."
        )

    prompt = f"""You are a senior tech talent scout and career transition coach.
Analyze the following candidate profile and recommend 3 to 5 job roles that best match their current technical background.

CRITICAL CONSTRAINTS:
1. Base role suggestions on the candidate's actual demonstrated skills and experience level.
2. Do NOT present recommendations as a prediction or guarantee of hiring probability or employment.
3. Provide an objective, evidence-based match rationale for each recommended position.
4. Highlight key matching skills and constructive growth areas for each role.{context_jobs}

Candidate Profile Data:
{json.dumps(resume_context, ensure_ascii=False, indent=2)}

You MUST respond ONLY with a valid JSON object matching this schema:
{{
  "recommended_roles": [
    {{
      "role_title": "Target Role Title",
      "match_rationale": "Clear explanation of how candidate's background fits this role",
      "key_matching_skills": ["Skill 1", "Skill 2"],
      "growth_areas": ["Skills or tools to acquire to maximize effectiveness in this role"]
    }}
  ],
  "career_trajectory_summary": "Brief summary of candidate's career progression and strategic pathways"
}}"""

    raw_output = _call_gemini_json(prompt=prompt, client=client, model=model)

    roles = []
    raw_roles = raw_output.get("recommended_roles")
    if isinstance(raw_roles, list):
        for r in raw_roles:
            if isinstance(r, dict):
                roles.append({
                    "role_title": str(r.get("role_title") or "Recommended Role"),
                    "match_rationale": str(r.get("match_rationale") or ""),
                    "key_matching_skills": list(r.get("key_matching_skills") or []),
                    "growth_areas": list(r.get("growth_areas") or []),
                })

    return {
        "recommended_roles": roles,
        "career_trajectory_summary": str(raw_output.get("career_trajectory_summary") or ""),
    }


# ---------------------------------------------------------------------------
# Domain Feature 3: Tailored Interview Questions
# ---------------------------------------------------------------------------

def generate_interview_questions(
    resume_context: Dict[str, Any],
    job_context: Dict[str, Any],
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate tailored interview practice questions based on candidate's background
    and target job description. Includes a clear disclaimer.
    """
    prompt = f"""You are a principal engineering hiring manager conducting technical and behavioral interviews.
Generate tailored interview preparation questions for evaluating the candidate against the specific job posting.

CRITICAL CONSTRAINTS:
1. Base questions directly on the candidate's actual projects, tools, and the stated job requirements.
2. Include a balanced mix of technical, behavioral (STAR method), and situational scenario questions.
3. Do NOT claim or imply that these questions are guaranteed to appear in an actual interview.
4. Include an explicit disclaimer stating these questions are preparation recommendations.

Job Posting:
Title: {job_context.get('job_title', 'Untitled')}
Category: {job_context.get('category', 'General')}
Required Skills: {', '.join(job_context.get('required_skills') or [])}
Description:
{str(job_context.get('job_description', ''))[:1500]}

Candidate Resume:
{json.dumps(resume_context, ensure_ascii=False, indent=2)}

You MUST respond ONLY with a valid JSON object matching this schema:
{{
  "disclaimer": "These practice interview questions are tailored recommendations based on the candidate's resume and job posting requirements, not a guarantee of questions asked during an actual interview.",
  "technical_questions": [
    {{
      "question": "Specific technical question exploring candidate's experience and required stack",
      "context_or_skill": "Technology or architecture concept evaluated",
      "evaluation_criteria": "What an ideal response demonstrates"
    }}
  ],
  "behavioral_questions": [
    {{
      "question": "Behavioral question targeting collaboration, leadership, or problem resolution",
      "context_or_competency": "Core competency assessed",
      "evaluation_criteria": "Key behaviors and structure of an effective answer"
    }}
  ],
  "situational_questions": [
    {{
      "question": "Scenario question presenting a realistic dilemma or technical trade-off",
      "scenario": "Workplace context or trade-off challenge"
    }}
  ]
}}"""

    raw_output = _call_gemini_json(prompt=prompt, client=client, model=model)

    return {
        "disclaimer": str(
            raw_output.get("disclaimer")
            or "These practice interview questions are tailored recommendations based on the candidate's resume and job posting requirements, not a guarantee of questions asked during an actual interview."
        ),
        "technical_questions": list(raw_output.get("technical_questions") or []),
        "behavioral_questions": list(raw_output.get("behavioral_questions") or []),
        "situational_questions": list(raw_output.get("situational_questions") or []),
    }


# ---------------------------------------------------------------------------
# Database Persistence Helpers (ai_insights table)
# ---------------------------------------------------------------------------

def save_resume_improvements(
    db: Session,
    resume_id: int,
    suggestions: Dict[str, Any],
) -> AIInsight:
    """Persist or update resume improvement suggestions in the ai_insights table."""
    insight = (
        db.query(AIInsight)
        .filter(AIInsight.resume_id == resume_id, AIInsight.job_id.is_(None))
        .first()
    )

    if not insight:
        insight = AIInsight(
            resume_id=resume_id,
            job_id=None,
            improvement_suggestions=suggestions,
            created_at=datetime.utcnow(),
        )
        db.add(insight)
    else:
        insight.improvement_suggestions = suggestions
        insight.created_at = datetime.utcnow()

    db.commit()
    db.refresh(insight)
    return insight


def save_recommended_roles(
    db: Session,
    resume_id: int,
    roles_data: Dict[str, Any],
) -> AIInsight:
    """Persist or update recommended job roles in the ai_insights table."""
    insight = (
        db.query(AIInsight)
        .filter(AIInsight.resume_id == resume_id, AIInsight.job_id.is_(None))
        .first()
    )

    if not insight:
        insight = AIInsight(
            resume_id=resume_id,
            job_id=None,
            recommended_roles=roles_data,
            created_at=datetime.utcnow(),
        )
        db.add(insight)
    else:
        insight.recommended_roles = roles_data
        insight.created_at = datetime.utcnow()

    db.commit()
    db.refresh(insight)
    return insight


def save_interview_questions(
    db: Session,
    resume_id: int,
    job_id: str,
    questions_data: Dict[str, Any],
) -> AIInsight:
    """Persist or update interview questions in the ai_insights table."""
    insight = (
        db.query(AIInsight)
        .filter(AIInsight.resume_id == resume_id, AIInsight.job_id == job_id)
        .first()
    )

    if not insight:
        insight = AIInsight(
            resume_id=resume_id,
            job_id=job_id,
            interview_questions=questions_data,
            created_at=datetime.utcnow(),
        )
        db.add(insight)
    else:
        insight.interview_questions = questions_data
        insight.created_at = datetime.utcnow()

    db.commit()
    db.refresh(insight)
    return insight


def get_insights_by_resume(
    db: Session,
    resume_id: int,
    job_id: Optional[str] = None,
) -> List[AIInsight]:
    """Retrieve stored AI insights for a resume, optionally filtered by job_id."""
    query = db.query(AIInsight).filter(AIInsight.resume_id == resume_id)
    if job_id is not None:
        query = query.filter(AIInsight.job_id == job_id)
    return query.order_by(AIInsight.created_at.desc()).all()

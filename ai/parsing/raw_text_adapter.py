"""
Raw-Text Adapter Module for M2 Feature Engineering (High-Precision Version).

This module converts unstructured raw resume and job description (JD) text
into the structured dictionaries expected by `ai.matching.feature_engineering.py`.

Design Principles:
- TitleCase & UpperCase Section Boundary Detection: Correctly identifies section headers even when concatenated without newlines (e.g., `Work History01/2018` or `SummaryExperienced`).
- Strict Section Scope: Education, Experience, Summary, and Projects are strictly scoped to their respective sections, avoiding full-document false positives.
- Clean JD Title Extraction: Captures actual role titles while strictly rejecting disclaimer paragraphs, long sentences, and contract terms.
"""

import re
from typing import Any, Dict, List, Optional, Union

from ai.matching.feature_engineering import build_feature_vector
from ai.parsing.skill_extractor import extract_skills

# Regex patterns for header boundary detection (supports TitleCase headers without blank lines)
SECTION_PATTERNS = {
    "summary": r"(?i)(?:^|\n|\b)(?:Professional Summary|Executive Summary|Career Objective|Summary|Objective|Profile)(?=[A-Z0-9\:\s\n\•\-])",
    "experience": r"(?i)(?:^|\n|\b)(?:Professional Experience|Work Experience|Employment History|Work History|Professional History|Experience)(?=[A-Z0-9\:\s\n\•\-])",
    "education": r"(?i)(?:^|\n|\b)(?:Education and Training|Academic Background|Academic Qualifications|Education|Qualifications)(?=[A-Z0-9\:\s\n\•\-])",
    "projects": r"(?i)(?:^|\n|\b)(?:Academic Projects|Key Projects|Projects)(?=[A-Z0-9\:\s\n\•\-])",
    "certifications": r"(?i)(?:^|\n|\b)(?:Certifications and Licenses|Certifications|Licenses|Professional Development)(?=[A-Z0-9\:\s\n\•\-])",
    "skills": r"(?i)(?:^|\n|\b)(?:Technical Skills|Core Competencies|Skills & Abilities|Skills)(?=[A-Z0-9\:\s\n\•\-])",
}

# Recognized degree level patterns
DEGREE_LEVEL_PATTERNS = [
    ("Doctorate", r"\b(?:ph\.?d|doctorate|doctor of)\b"),
    (
        "Master of Science",
        r"\b(?:master|m\.?s|m\.?tech|m\.?e|mba|mca|postgraduate|post-graduate)\b",
    ),
    (
        "Bachelor of Science",
        r"\b(?:bachelor|b\.?e|b\.?tech|b\.?s|bba|bca|undergraduate)\b",
    ),
    ("Associate Degree", r"\b(?:diploma|associate)\b"),
]

# Recognized STEM keywords
STEM_KEYWORDS = [
    "computer",
    "computing",
    "engineering",
    "science",
    "mathematics",
    "math",
    "statistic",
    "technology",
    "information technology",
    "data science",
    "physics",
    "electronics",
    "software",
    "artificial intelligence",
    "machine learning",
]

# Multi-word role title pattern
ROLE_TITLE_PATTERN = (
    r"(?i)\b(?:senior|sr|junior|jr|lead|principal|staff|head|chief|assistant|associate|coordinator|intern)?\s*"
    r"(?:software|python|data|full stack|backend|frontend|systems|mechanical|electrical|quality|business|property|financial|accounting)?\s*"
    r"(?:engineer|developer|analyst|accountant|specialist|consultant|architect|administrator|coordinator|manager|director|officer|intern)\b"
)

# Disclaimer keywords to reject in JD title extraction
DISCLAIMER_KEYWORDS = [
    "must be",
    "contracted by",
    "independent",
    "w2",
    "hiring for",
    "our client",
    "calling all",
    "looking for",
    "seeking a",
    "company",
    "location",
    "duration",
    "pay rate",
    "benefits",
    "responsibilities",
    "requirements",
]


def _slice_sections(raw_text: str) -> Dict[str, str]:
    """
    Split raw resume text into isolated section strings based on header boundaries.
    """
    if not raw_text:
        return {}

    matches = []
    for sec_key, pattern in SECTION_PATTERNS.items():
        for m in re.finditer(pattern, raw_text):
            matches.append((m.start(), m.end(), sec_key))

    # Sort section matches by position
    matches.sort(key=lambda x: x[0])

    sections: Dict[str, str] = {}
    for idx, (start, end, sec_key) in enumerate(matches):
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(raw_text)
        sec_content = raw_text[end:next_start].strip()
        if sec_content and sec_key not in sections:
            sections[sec_key] = sec_content

    return sections


def _extract_summary(raw_text: str, sections: Dict[str, str]) -> Optional[str]:
    """Extract professional summary string if present."""
    if "summary" in sections:
        summary_text = sections["summary"].strip()
        if summary_text:
            first_para = summary_text.split("\n\n")[0].strip()
            return first_para[:400]

    # Fallback check for top summary block before any explicit section headers
    if not sections:
        first_lines = raw_text.strip().split("\n")[:3]
        candidate = " ".join(first_lines).strip()
        if candidate and 30 < len(candidate) < 300 and not re.search(r"(?i)\b(?:education|experience|skills)\b", candidate):
            return candidate[:300]

    return None


def _extract_education_entries(sections: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Extract structured education list ONLY from an explicit Education section.
    """
    if "education" not in sections:
        return []

    edu_text = sections["education"].strip()
    if not edu_text:
        return []

    entries: List[Dict[str, Any]] = []
    lines = [line.strip() for line in edu_text.split("\n") if line.strip()]

    for line in lines:
        cleaned_line = line.lower()
        matched_level = None
        for std_level, pat in DEGREE_LEVEL_PATTERNS:
            if re.search(pat, cleaned_line):
                matched_level = std_level
                break

        if matched_level:
            field = ""
            for stem in STEM_KEYWORDS:
                if stem in cleaned_line:
                    field = stem.title()
                    break

            entries.append(
                {
                    "degree": {
                        "level": matched_level,
                        "field": field or "General Studies",
                    }
                }
            )

    return entries


def _extract_experience_entries(sections: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Extract structured experience list ONLY from an explicit Experience or Work History section.
    """
    exp_text = sections.get("experience")
    if not exp_text:
        return []

    date_pattern = r"(?:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{1,2})[\/\s-]*)?(?:19|20)\d{2}\s*(?:to|-|–|\buntil\b)\s*(?:present|current|(?:19|20)\d{2})"
    date_matches = list(re.finditer(date_pattern, exp_text, flags=re.IGNORECASE))

    entries: List[Dict[str, Any]] = []

    if date_matches:
        for idx, match in enumerate(date_matches):
            start_pos = match.start()
            end_pos = date_matches[idx + 1].start() if idx + 1 < len(date_matches) else len(exp_text)
            block = exp_text[start_pos:end_pos].strip()

            lines = [l.strip() for l in block.split("\n") if l.strip()]
            role_title = ""

            for l in lines[:3]:
                title_match = re.search(ROLE_TITLE_PATTERN, l)
                if title_match and len(title_match.group(0).split()) <= 4:
                    role_title = title_match.group(0).strip().title()
                    break

            if role_title:
                role_techs = extract_skills(block)
                entries.append(
                    {
                        "title": role_title,
                        "technical_environment": {
                            "technologies": role_techs,
                        },
                    }
                )

    else:
        # Fallback within explicit experience section only: look for distinct role title lines
        lines = [l.strip() for l in exp_text.split("\n") if l.strip()]
        for line in lines:
            if len(line.split()) <= 5:
                title_match = re.search(ROLE_TITLE_PATTERN, line)
                if title_match and len(title_match.group(0).split()) >= 1:
                    matched_title = title_match.group(0).strip().title()
                    if matched_title.lower() not in ["data", "analyst", "engineer", "accountant", "specialist"]:
                        entries.append(
                            {
                                "title": matched_title,
                                "technical_environment": {
                                    "technologies": extract_skills(line),
                                },
                            }
                        )

    return entries


def _extract_certifications(raw_text: str, sections: Dict[str, str]) -> Optional[str]:
    """
    Extract certifications string ONLY if explicitly identifiable under Certifications section.
    """
    if "certifications" in sections:
        cert_text = sections["certifications"].strip()
        if cert_text and len(cert_text) > 3:
            return cert_text[:300]

    cert_match = re.search(
        r"(?i)\b(?:aws certified|azure certified|pmp|cissp|scrum master|cpa)\b[^\n]*",
        raw_text,
    )
    if cert_match:
        return cert_match.group(0).strip()

    return None


def _extract_projects(sections: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Extract projects list ONLY if an explicit Projects section header exists.
    """
    if "projects" not in sections:
        return []

    proj_text = sections["projects"].strip()
    if not proj_text:
        return []

    lines = [l.strip() for l in proj_text.split("\n") if l.strip()]
    projects: List[Dict[str, Any]] = []

    for line in lines:
        if len(line) > 10 and not line.endswith("."):
            techs = extract_skills(line)
            projects.append(
                {
                    "title": line[:60],
                    "technologies": techs,
                }
            )

    return projects[:5]


def parse_raw_resume(raw_resume_text: str) -> Dict[str, Any]:
    """
    Convert raw resume text into a structured dictionary for feature engineering.

    Args:
        raw_resume_text: Unstructured raw resume string.

    Returns:
        Dict[str, Any]: Structured resume object with normalized section keys.
    """
    if not raw_resume_text or not isinstance(raw_resume_text, str):
        return {
            "summary": None,
            "extracted_skills": [],
            "experience": [],
            "education": [],
            "projects": [],
            "certifications": None,
        }

    # 1. Reuse existing skill_extractor for candidate skills
    candidate_skills = extract_skills(raw_resume_text)

    # 2. Slice text into section boundaries
    sections = _slice_sections(raw_resume_text)

    # 3. Extract sections using strict deterministic rules
    summary = _extract_summary(raw_resume_text, sections)
    experience = _extract_experience_entries(sections)
    education = _extract_education_entries(sections)
    projects = _extract_projects(sections)
    certifications = _extract_certifications(raw_resume_text, sections)

    return {
        "summary": summary,
        "extracted_skills": candidate_skills,
        "experience": experience,
        "education": education,
        "projects": projects,
        "certifications": certifications,
    }


def parse_raw_jd(raw_jd_text: str) -> Dict[str, Any]:
    """
    Convert raw job description (JD) text into a structured dictionary for feature engineering.

    Args:
        raw_jd_text: Unstructured raw job description string.

    Returns:
        Dict[str, Any]: Structured job object.
    """
    if not raw_jd_text or not isinstance(raw_jd_text, str):
        return {
            "job_title": "",
            "job_description": "",
            "required_skills": [],
        }

    # 1. Reuse existing skill_extractor for required job skills
    required_skills = extract_skills(raw_jd_text)

    # 2. Extract job title cleanly without capturing paragraph chunks or disclaimers
    job_title = None

    # Priority A: Check for explicit prefix (Role:, Position:, Job Title:, Title:)
    prefix_match = re.search(r"(?i)\b(?:role|position|job title|title)[:\s]*([^\n]+)", raw_jd_text)
    if prefix_match:
        candidate_title = prefix_match.group(1).strip()
        candidate_title = candidate_title.split("Location:")[0].split("Duration:")[0].strip()
        if (
            candidate_title
            and len(candidate_title.split()) <= 6
            and not candidate_title.endswith(".")
            and not any(disc in candidate_title.lower() for disc in DISCLAIMER_KEYWORDS)
        ):
            job_title = candidate_title

    # Priority B: Inspect first 2 lines for concise role title
    if not job_title:
        lines = [l.strip() for l in raw_jd_text.strip().split("\n") if l.strip()]
        for line in lines[:2]:
            cleaned_line = line.lower()
            if (
                len(line.split()) <= 6
                and not line.endswith(".")
                and not any(disc in cleaned_line for disc in DISCLAIMER_KEYWORDS)
            ):
                if re.search(r"(?i)\b(?:engineer|developer|analyst|accountant|manager|specialist|lead|consultant|architect|director)\b", line):
                    job_title = line
                    break

    return {
        "job_title": job_title or "",
        "job_description": raw_jd_text,
        "required_skills": required_skills,
    }


def extract_resume_job_pair_features(
    raw_resume_text: str,
    raw_jd_text: str,
    model: Optional[Any] = None,
) -> Dict[str, Union[int, float]]:
    """
    End-to-end pipeline function:
    Raw Resume Text + Raw JD Text -> Raw Text Adapter -> Structured Dicts -> 20 Feature Vector.

    Args:
        raw_resume_text: Unstructured raw resume string.
        raw_jd_text: Unstructured raw JD string.
        model: Optional pre-loaded SentenceTransformer model.

    Returns:
        Dict[str, Union[int, float]]: Flat feature vector containing exactly 20 numerical features.
    """
    resume_dict = parse_raw_resume(raw_resume_text)
    job_dict = parse_raw_jd(raw_jd_text)

    return build_feature_vector(resume_dict, job_dict, model=model)

"""
Explicit Skill Matching Module.

This module provides utilities to:
- Normalize skill names consistently across resumes and job descriptions.
- Extract skills from structured resumes (supporting extracted_skills and legacy nested skills).
- Extract skills from parsed job records (supporting string-encoded lists and Python lists).
- Perform explicit case-insensitive skill matching and compute skill overlap metrics.

Dependencies:
- Standard Python libraries only (typing, ast, re).
"""

import ast
import re
from typing import Any, Dict, List, Optional, Set, Union


# Common proficiency and filler keywords to exclude when traversing legacy nested skill objects
EXCLUDED_LEVEL_KEYWORDS: Set[str] = {
    "beginner",
    "intermediate",
    "advanced",
    "expert",
    "basic",
    "fluent",
    "native",
    "proficient",
    "not provided",
    "none",
    "null",
    "na",
    "n/a",
}


def normalize_skill(skill: Any) -> str:
    """
    Normalize a skill token.

    Operations:
    - Converts non-strings or None safely.
    - Strips leading and trailing whitespace and quotes.
    - Collapses multiple internal whitespace characters to a single space.
    - Converts to lowercase.

    Args:
        skill: Raw skill input (string or other representation).

    Returns:
        str: Normalized, lowercase skill string, or empty string if invalid.
    """
    if skill is None:
        return ""

    if not isinstance(skill, str):
        skill = str(skill)

    cleaned = skill.strip().strip("'\"").strip()
    if not cleaned:
        return ""

    # Collapse consecutive whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _extract_skills_from_nested(data: Any) -> List[str]:
    """
    Recursively extract skill name strings from nested dict/list structures (legacy resume format).

    Identifies skill names from dicts with a 'name' key (e.g., {"name": "Python", "level": "intermediate"})
    or lists of strings, while ignoring proficiency levels and metadata keys.

    Args:
        data: Arbitrary nested dictionary, list, or string.

    Returns:
        List[str]: List of extracted normalized skill names.
    """
    skills: List[str] = []

    if isinstance(data, dict):
        # Case 1: Dict has an explicit "name" key (standard skill object)
        if "name" in data:
            name_val = data.get("name")
            if name_val is not None and isinstance(name_val, str):
                normalized = normalize_skill(name_val)
                if normalized and normalized not in EXCLUDED_LEVEL_KEYWORDS:
                    skills.append(normalized)
        else:
            # Case 2: Dict has nested categories (e.g. {"technical": {...}, "languages": [...]})
            for key, value in data.items():
                skills.extend(_extract_skills_from_nested(value))

    elif isinstance(data, (list, tuple, set)):
        for item in data:
            skills.extend(_extract_skills_from_nested(item))

    elif isinstance(data, str):
        normalized = normalize_skill(data)
        if normalized and normalized not in EXCLUDED_LEVEL_KEYWORDS:
            skills.append(normalized)

    return skills


def _parse_list_or_string(val: Any) -> List[str]:
    """
    Safely parse a value that might be an actual list, a string-encoded Python list,
    or a raw string into a list of strings.
    """
    if val is None:
        return []

    # If it is a string-encoded list (e.g. "['Python', 'SQL', 'Docker']")
    if isinstance(val, str):
        trimmed = val.strip()
        if trimmed.startswith("[") and trimmed.endswith("]"):
            try:
                parsed = ast.literal_eval(trimmed)
                if isinstance(parsed, (list, tuple, set)):
                    return [str(item) for item in parsed if item is not None]
            except (ValueError, SyntaxError):
                pass
        # If it's a comma-separated string
        if "," in trimmed:
            return [s for s in trimmed.split(",") if s.strip()]
        if trimmed:
            return [trimmed]
        return []

    if isinstance(val, (list, tuple, set)):
        return [str(item) for item in val if item is not None]

    return []


def extract_resume_skills(resume: Dict[str, Any]) -> List[str]:
    """
    Extract and normalize skills from a structured resume dictionary.

    Resolution order:
    1. Read from `extracted_skills` primarily.
    2. Fall back to `skills` only if `extracted_skills` is missing or empty.
    3. Normalize all skill tokens (lowercase, strip whitespace).
    4. Remove duplicates while preserving deterministic order.

    Args:
        resume: Structured resume dictionary.

    Returns:
        List[str]: Unique, normalized list of candidate skills.
    """
    if not isinstance(resume, dict):
        return []

    extracted = resume.get("extracted_skills")
    raw_skills: List[str] = []

    # Primary: check extracted_skills
    if extracted is not None:
        if isinstance(extracted, (list, tuple, set)):
            raw_skills = [str(item) for item in extracted if item is not None]
        elif isinstance(extracted, str):
            raw_skills = _parse_list_or_string(extracted)

    # Fallback: check legacy `skills` if primary was missing or resulted in empty
    if not raw_skills:
        legacy_skills = resume.get("skills")
        if legacy_skills:
            raw_skills = _extract_skills_from_nested(legacy_skills)

    # Normalize and deduplicate preserving order
    seen: Set[str] = set()
    normalized_skills: List[str] = []

    for item in raw_skills:
        norm = normalize_skill(item)
        if norm and norm not in seen and norm not in EXCLUDED_LEVEL_KEYWORDS:
            seen.add(norm)
            normalized_skills.append(norm)

    return normalized_skills


def extract_job_skills(job: Dict[str, Any]) -> List[str]:
    """
    Extract and normalize required skills from a parsed job record dictionary.

    Resolution order:
    1. Read primarily from `required_skills` (or fallback to `job_skill_set`).
    2. Safely parse string-encoded Python lists (e.g. "['Python', 'SQL']") via ast.literal_eval.
    3. Also support actual lists or plain strings.
    4. Normalize all skill tokens (lowercase, strip whitespace).
    5. Remove duplicates while preserving deterministic order.

    Args:
        job: Parsed job record dictionary.

    Returns:
        List[str]: Unique, normalized list of required job skills.
    """
    if not isinstance(job, dict):
        return []

    req_skills = job.get("required_skills")
    if req_skills is None or req_skills == "":
        req_skills = job.get("job_skill_set")

    if req_skills is None:
        return []

    raw_skills: List[str] = []

    if isinstance(req_skills, (list, tuple, set)):
        raw_skills = [str(s) for s in req_skills if s is not None]
    elif isinstance(req_skills, str):
        raw_skills = _parse_list_or_string(req_skills)

    # Normalize and deduplicate preserving order
    seen: Set[str] = set()
    normalized_skills: List[str] = []

    for item in raw_skills:
        norm = normalize_skill(item)
        if norm and norm not in seen:
            seen.add(norm)
            normalized_skills.append(norm)

    return normalized_skills


def match_skills(
    resume: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Perform explicit skill matching between a resume and a job posting.

    Features:
    - Case-insensitive comparison via normalized skill tokens.
    - matched_skills contains required skills found in the resume.
    - missing_skills contains required skills not found in the resume.
    - Skills present in the resume that are not required by the job are excluded from match credit.
    - Computes skill_match_score = matched_required_skills / total_required_skills.
    - If total required skills is 0, score returns 0.0.

    Args:
        resume: Structured resume dictionary.
        job: Parsed job record dictionary.

    Returns:
        Dict[str, Any]: Matching summary dictionary containing:
            - matched_skills: List of matched required skill strings.
            - missing_skills: List of required skill strings missing from resume.
            - resume_skill_count: Total unique skills extracted from resume.
            - required_skill_count: Total unique required skills in job.
            - matched_skill_count: Count of matched required skills.
            - skill_match_score: Float ratio (0.0 to 1.0) rounded to 4 decimals.
    """
    resume_skills = extract_resume_skills(resume)
    job_skills = extract_job_skills(job)

    resume_set = set(resume_skills)

    matched_skills = [s for s in job_skills if s in resume_set]
    missing_skills = [s for s in job_skills if s not in resume_set]

    resume_skill_count = len(resume_skills)
    required_skill_count = len(job_skills)
    matched_skill_count = len(matched_skills)

    if required_skill_count > 0:
        skill_match_score = round(matched_skill_count / required_skill_count, 4)
    else:
        skill_match_score = 0.0

    return {
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "resume_skill_count": resume_skill_count,
        "required_skill_count": required_skill_count,
        "matched_skill_count": matched_skill_count,
        "skill_match_score": skill_match_score,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING EXPLICIT SKILL MATCHER SANITY CHECKS")
    print("=" * 60)

    # 1. Exact and case-insensitive matching
    resume_1 = {"extracted_skills": ["python", "SQL", "Docker", "Git"]}
    job_1 = {"required_skills": "['Python', 'sql', 'Kubernetes']"}
    res_1 = match_skills(resume_1, job_1)
    assert res_1["matched_skills"] == ["python", "sql"], f"Failed 1: {res_1}"
    assert res_1["missing_skills"] == ["kubernetes"], f"Failed 1: {res_1}"
    assert res_1["matched_skill_count"] == 2
    assert res_1["required_skill_count"] == 3
    assert res_1["resume_skill_count"] == 4
    assert res_1["skill_match_score"] == round(2 / 3, 4)
    print("[PASS] Test 1: Exact and case-insensitive matching")

    # 2. Missing skills detection
    resume_2 = {"extracted_skills": ["html", "css"]}
    job_2 = {"required_skills": "['Python', 'Django', 'PostgreSQL']"}
    res_2 = match_skills(resume_2, job_2)
    assert res_2["matched_skills"] == []
    assert res_2["missing_skills"] == ["python", "django", "postgresql"]
    assert res_2["skill_match_score"] == 0.0
    print("[PASS] Test 2: All required skills missing")

    # 3. Empty resume skills
    resume_3 = {"extracted_skills": []}
    job_3 = {"required_skills": "['AWS', 'Terraform']"}
    res_3 = match_skills(resume_3, job_3)
    assert res_3["matched_skills"] == []
    assert res_3["missing_skills"] == ["aws", "terraform"]
    assert res_3["resume_skill_count"] == 0
    assert res_3["skill_match_score"] == 0.0
    print("[PASS] Test 3: Empty resume skills")

    # 4. Empty job skills (division by zero safety)
    resume_4 = {"extracted_skills": ["python", "java"]}
    job_4 = {"required_skills": "[]"}
    res_4 = match_skills(resume_4, job_4)
    assert res_4["matched_skills"] == []
    assert res_4["missing_skills"] == []
    assert res_4["required_skill_count"] == 0
    assert res_4["skill_match_score"] == 0.0
    print("[PASS] Test 4: Empty job skills (score returns 0.0 without ZeroDivisionError)")

    # 5. String-encoded job skill list
    job_5_str = {"required_skills": "['React', 'TypeScript', 'Node.js']"}
    parsed_job_5 = extract_job_skills(job_5_str)
    assert parsed_job_5 == ["react", "typescript", "node.js"], f"Failed 5: {parsed_job_5}"
    print("[PASS] Test 5: String-encoded job skill lists")

    # 6. Actual list job skills
    job_6_list = {"required_skills": ["React", "TypeScript", "Node.js"]}
    parsed_job_6 = extract_job_skills(job_6_list)
    assert parsed_job_6 == ["react", "typescript", "node.js"], f"Failed 6: {parsed_job_6}"
    print("[PASS] Test 6: Actual Python list job skills")

    # 7. Legacy nested resume skills fallback
    resume_7_legacy = {
        "extracted_skills": None,
        "skills": {
            "technical": {
                "programming_languages": [
                    {"name": "Python", "level": "intermediate"},
                    {"name": "C++", "level": "intermediate"},
                ],
                "frameworks": [
                    {"name": "Tensorflow", "level": "intermediate"},
                ],
                "cloud": [{"name": None, "level": None}],
            },
            "languages": [{"name": "English", "level": "fluent"}],
        },
    }
    extracted_legacy = extract_resume_skills(resume_7_legacy)
    assert "python" in extracted_legacy
    assert "c++" in extracted_legacy
    assert "tensorflow" in extracted_legacy
    assert "intermediate" not in extracted_legacy
    assert "fluent" not in extracted_legacy
    assert None not in extracted_legacy
    print("[PASS] Test 7: Legacy nested resume skills fallback (ignores proficiency levels)")

    # 8. Duplicate skills in input
    resume_8 = {"extracted_skills": ["Python", "python", " PYTHON ", "Java"]}
    job_8 = {"required_skills": "['Python', 'python', 'Java', 'JAVA']"}
    res_8 = match_skills(resume_8, job_8)
    assert res_8["resume_skill_count"] == 2
    assert res_8["required_skill_count"] == 2
    assert res_8["matched_skills"] == ["python", "java"]
    assert res_8["missing_skills"] == []
    assert res_8["skill_match_score"] == 1.0
    print("[PASS] Test 8: Duplicate skills handled properly without inflated counts")

    # 9. No extra credit for unrequired skills
    resume_9 = {"extracted_skills": ["python", "django", "flask", "fastapi", "react", "c++", "go"]}
    job_9 = {"required_skills": ["python"]}
    res_9 = match_skills(resume_9, job_9)
    assert res_9["matched_skills"] == ["python"]
    assert res_9["matched_skill_count"] == 1
    assert res_9["required_skill_count"] == 1
    assert res_9["skill_match_score"] == 1.0
    print("[PASS] Test 9: No extra credit for unrequired skills")

    print("=" * 60)
    print("ALL 9 SANITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)

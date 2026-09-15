"""
Deterministic Feature Engineering Module for Resume-to-Job Matching.

This module generates a structured numerical feature dictionary for a single
resume-job pair. It extracts and standardizes 20 features across five categories:
1. Explicit skill features (overlap, counts, Jaccard, coverage)
2. Semantic similarity features (overall SBERT cosine similarity)
3. Experience features (entry counts, seniority level, alignment, title overlap, tech overlap)
4. Education features (hierarchy score, entry counts, STEM classification)
5. Project & certification features (counts, project tech overlap, flags)

Dependencies:
- Standard Python libraries (typing, re, json, ast)
- ai.matching.skill_matcher (match_skills, extract_job_skills, normalize_skill)
- ai.matching.matcher (match_resume_to_job)
"""

import ast
import json
import re
from typing import Any, Dict, List, Optional, Set, Union

from ai.matching.matcher import match_resume_to_job
from ai.matching.skill_matcher import extract_job_skills, match_skills, normalize_skill


# Seniority scoring map
SENIORITY_SCORE_MAP: Dict[str, int] = {
    "internship": 0,
    "intern": 0,
    "entry": 1,
    "junior": 1,
    "jr": 1,
    "mid": 2,
    "intermediate": 2,
    "senior": 3,
    "sr": 3,
    "lead": 4,
    "manager": 4,
    "director": 4,
    "head": 4,
    "chief": 4,
}

# Regex patterns for degree level ranking (0 to 5)
DEGREE_LEVEL_PATTERNS = [
    (5, [r"\bph\.?d\b", r"\bdoctorate\b", r"\bdoctor of\b"]),
    (
        4,
        [
            r"\bmasters?\b",
            r"\bm\.?e\.?\b",
            r"\bm\.?tech\b",
            r"\bm\.?sc\b",
            r"\bm\.?s\.?\b",
            r"\bmba\b",
            r"\bmca\b",
            r"\bpostgraduate\b",
            r"\bpost-graduate\b",
        ],
    ),
    (
        3,
        [
            r"\bbachelor\b",
            r"\bb\.?e\.?\b",
            r"\bb\.?tech\b",
            r"\bb\.?sc\b",
            r"\bb\.?s\.?\b",
            r"\bbba\b",
            r"\bbca\b",
            r"\bundergraduate\b",
            r"\bdegree\b",
        ],
    ),
    (2, [r"\bdiploma\b", r"\bassociate\b"]),
    (
        1,
        [
            r"\bhigh school\b",
            r"\bhsc\b",
            r"\bssc\b",
            r"\bsecondary\b",
            r"\bmatric\b",
            r"\b12th\b",
            r"\b10th\b",
            r"\bschool\b",
        ],
    ),
]

# Obvious STEM keywords for education field/major classification
STEM_KEYWORDS: Set[str] = {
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
    "telecommunication",
    "telecom",
    "software",
    "artificial intelligence",
    "machine learning",
    "cybersecurity",
    "information systems",
}

# Common English stop words for title keyword overlap.
# Includes generic role/seniority words that carry no domain-specific signal
# and would otherwise artificially inflate title_keyword_overlap scores.
STOP_WORDS: Set[str] = {
    # Conjunctions and prepositions
    "and",
    "or",
    "the",
    "a",
    "an",
    "in",
    "of",
    "for",
    "to",
    "with",
    "at",
    "by",
    "on",
    "as",
    "is",
    "are",
    "role",
    "position",
    "job",
    # Seniority level tokens (handled separately via SENIORITY_SCORE_MAP)
    "senior",
    "sr",
    "junior",
    "jr",
    "lead",
    "manager",
    "director",
    "head",
    "chief",
    "principal",
    "staff",
    "intern",
    # Generic role-function tokens that appear in nearly every tech title
    "engineer",
    "developer",
    "officer",
    "specialist",
    "analyst",
    "consultant",
    "associate",
}


def compute_skill_features(
    resume: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, Union[int, float]]:
    """
    Compute explicit skill-matching features for a resume-job pair.

    Returns:
        Dict with:
        - skill_match_score (float): matched required skills / total required skills
        - matched_skill_count (int): count of overlapping required skills
        - missing_skill_count (int): count of required skills missing from resume
        - candidate_skill_count (int): total unique candidate skills
        - required_skill_count (int): total unique job required skills
        - skill_jaccard_similarity (float): Jaccard index between candidate & job skills
        - skill_coverage_ratio (float): matched required skills / total candidate skills
    """
    skill_res = match_skills(resume, job)

    matched_count = int(skill_res["matched_skill_count"])
    required_count = int(skill_res["required_skill_count"])
    candidate_count = int(skill_res["resume_skill_count"])
    missing_count = int(len(skill_res["missing_skills"]))
    skill_match_score = float(skill_res["skill_match_score"])

    # Safe Jaccard calculation: |R ∩ J| / |R ∪ J|
    union_count = candidate_count + required_count - matched_count
    if union_count > 0:
        skill_jaccard_similarity = round(matched_count / union_count, 4)
    else:
        skill_jaccard_similarity = 0.0

    # Safe coverage calculation: |R ∩ J| / |R|
    if candidate_count > 0:
        skill_coverage_ratio = round(matched_count / candidate_count, 4)
    else:
        skill_coverage_ratio = 0.0

    return {
        "skill_match_score": skill_match_score,
        "matched_skill_count": matched_count,
        "missing_skill_count": missing_count,
        "candidate_skill_count": candidate_count,
        "required_skill_count": required_count,
        "skill_jaccard_similarity": skill_jaccard_similarity,
        "skill_coverage_ratio": skill_coverage_ratio,
    }


def compute_semantic_features(
    resume: Dict[str, Any],
    job: Dict[str, Any],
    model: Optional[Any] = None,
) -> Dict[str, float]:
    """
    Compute semantic SBERT embedding similarity between resume and job text.

    Reuses the existing matcher.py module without duplicate implementation.

    Returns:
        Dict with:
        - semantic_similarity_overall (float): Cosine similarity score [-1.0, 1.0]
    """
    try:
        match_result = match_resume_to_job(resume, job, model=model)
        score = float(match_result.get("similarity_score", 0.0))
    except Exception:
        score = 0.0

    return {
        "semantic_similarity_overall": round(score, 4),
    }


def _extract_seniority_score(text: str) -> int:
    """Extract highest seniority score from a text string."""
    if not text:
        return 0
    words = re.findall(r"\b[a-zA-Z.]+\b", text.lower())
    scores = [SENIORITY_SCORE_MAP.get(w.strip("."), 0) for w in words]
    return max(scores, default=0)


def _tokenize_title(title: str) -> Set[str]:
    """Tokenize and filter title strings for keyword matching."""
    if not title:
        return set()
    tokens = re.findall(r"\b[a-zA-Z0-9#+.]+\b", title.lower())
    return {t for t in tokens if t not in STOP_WORDS and len(t) > 1}


def compute_experience_features(
    resume: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, Union[int, float]]:
    """
    Compute experience-based compatibility features.

    Returns:
        Dict with:
        - experience_entry_count (int): Number of prior job experiences
        - seniority_level_score (int): Highest candidate seniority level (0-4)
        - seniority_alignment (int): 1 if candidate meets/exceeds job seniority, else 0
        - title_keyword_overlap (float): Fraction of job title tokens present in past titles
        - experience_tech_overlap_count (int): Count of required job skills in candidate tech environment
    """
    experience = resume.get("experience", [])
    if not isinstance(experience, list):
        experience = []

    # Valid experience entries
    valid_entries = [exp for exp in experience if isinstance(exp, dict) and exp]
    experience_entry_count = len(valid_entries)

    candidate_seniority = 0
    candidate_title_tokens: Set[str] = set()
    candidate_tech_set: Set[str] = set()

    for exp in valid_entries:
        # Seniority from level field
        lvl = exp.get("level")
        if lvl and isinstance(lvl, str):
            score = SENIORITY_SCORE_MAP.get(lvl.strip().lower(), 0)
            if score > candidate_seniority:
                candidate_seniority = score

        # Title tokens and title-based seniority fallback
        title = exp.get("title")
        if title and isinstance(title, str):
            title_score = _extract_seniority_score(title)
            if title_score > candidate_seniority:
                candidate_seniority = title_score
            candidate_title_tokens.update(_tokenize_title(title))

        # Technical environment overlap
        tech_env = exp.get("technical_environment")
        if isinstance(tech_env, dict):
            for key in ["technologies", "tools", "methodologies"]:
                items = tech_env.get(key, [])
                if isinstance(items, list):
                    for item in items:
                        norm = normalize_skill(item)
                        if norm:
                            candidate_tech_set.add(norm)

        direct_techs = exp.get("technologies")
        if isinstance(direct_techs, list):
            for item in direct_techs:
                norm = normalize_skill(item)
                if norm:
                    candidate_tech_set.add(norm)

    # Job seniority requirement
    job_title = str(job.get("job_title", "")).strip()
    job_seniority = _extract_seniority_score(job_title)
    if job_seniority == 0:
        # Default baseline if unspecified in title: entry level (1)
        job_seniority = 1

    # Alignment: 1 if candidate meets or exceeds job level requirement, else 0
    if candidate_seniority >= job_seniority:
        seniority_alignment = 1
    else:
        seniority_alignment = 0

    # Title keyword overlap
    job_title_tokens = _tokenize_title(job_title)
    if job_title_tokens:
        overlap = len(candidate_title_tokens & job_title_tokens)
        title_keyword_overlap = round(overlap / len(job_title_tokens), 4)
    else:
        title_keyword_overlap = 0.0

    # Experience technologies overlap with required job skills
    job_skills = set(extract_job_skills(job))
    experience_tech_overlap_count = len(candidate_tech_set & job_skills)

    return {
        "experience_entry_count": experience_entry_count,
        "seniority_level_score": candidate_seniority,
        "seniority_alignment": seniority_alignment,
        "title_keyword_overlap": title_keyword_overlap,
        "experience_tech_overlap_count": experience_tech_overlap_count,
    }


def _score_degree_string(text: str) -> int:
    """Classify a degree level string into an ordinal score (0-5)."""
    if not text:
        return 0
    cleaned = text.lower()
    for level, patterns in DEGREE_LEVEL_PATTERNS:
        for pat in patterns:
            if re.search(pat, cleaned):
                return level
    return 0


def _is_stem_field(text: str) -> bool:
    """Determine if a degree field/major contains STEM keywords."""
    if not text:
        return False
    cleaned = text.lower()
    return any(stem in cleaned for stem in STEM_KEYWORDS)


def compute_education_features(
    resume: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, Union[int, float]]:
    """
    Compute education-related features for a resume.

    Returns:
        Dict with:
        - education_level_score (int): Highest attained degree level (0 to 5)
        - education_entry_count (int): Number of education credentials listed
        - has_stem_degree (int): 1 if education is in a STEM field, else 0
    """
    education = resume.get("education", [])
    if not isinstance(education, list):
        education = []

    valid_entries = [edu for edu in education if isinstance(edu, dict) and edu]
    education_entry_count = len(valid_entries)

    highest_level = 0
    has_stem = 0

    for edu in valid_entries:
        degree_obj = edu.get("degree", {})
        if isinstance(degree_obj, dict):
            lvl_text = str(degree_obj.get("level", ""))
            field_text = str(degree_obj.get("field", ""))
            major_text = str(degree_obj.get("major", ""))
            full_degree_text = f"{lvl_text} {field_text} {major_text}".strip()

            score = _score_degree_string(lvl_text)
            if score == 0:
                score = _score_degree_string(full_degree_text)
            if score > highest_level:
                highest_level = score

            if _is_stem_field(field_text) or _is_stem_field(major_text) or _is_stem_field(full_degree_text):
                has_stem = 1

        elif isinstance(degree_obj, str):
            score = _score_degree_string(degree_obj)
            if score > highest_level:
                highest_level = score
            if _is_stem_field(degree_obj):
                has_stem = 1

    return {
        "education_level_score": highest_level,
        "education_entry_count": education_entry_count,
        "has_stem_degree": has_stem,
    }


def compute_project_certification_features(
    resume: Dict[str, Any],
    job: Dict[str, Any],
) -> Dict[str, int]:
    """
    Compute project, certification, and profile completeness features.

    Returns:
        Dict with:
        - project_count (int): Number of projects listed
        - project_tech_overlap_count (int): Count of job skills present in projects
        - has_certifications (int): 1 if certifications present, else 0
        - has_summary (int): 1 if professional summary present, else 0
    """
    projects = resume.get("projects", [])
    if not isinstance(projects, list):
        projects = []

    valid_projects = [p for p in projects if isinstance(p, dict) and p]
    project_count = len(valid_projects)

    # Project technologies overlap
    project_tech_set: Set[str] = set()
    for proj in valid_projects:
        techs = proj.get("technologies", [])
        if isinstance(techs, list):
            for t in techs:
                norm = normalize_skill(t)
                if norm:
                    project_tech_set.add(norm)

    job_skills = set(extract_job_skills(job))
    project_tech_overlap_count = len(project_tech_set & job_skills)

    # Certifications check (handles null, empty list, dict, or serialized string)
    has_certs = 0
    certs = resume.get("certifications")
    if certs is not None:
        if isinstance(certs, (list, dict)) and len(certs) > 0:
            has_certs = 1
        elif isinstance(certs, str):
            trimmed = certs.strip()
            if trimmed and trimmed.lower() not in ["none", "null", "[]", "{}", "n/a"]:
                try:
                    parsed = json.loads(trimmed)
                    if parsed:
                        has_certs = 1
                except Exception:
                    try:
                        parsed = ast.literal_eval(trimmed)
                        if parsed:
                            has_certs = 1
                    except Exception:
                        has_certs = 1

    # Professional summary check
    has_summary = 0
    summary = resume.get("summary")
    if summary and isinstance(summary, str):
        trimmed_sum = summary.strip().lower()
        if trimmed_sum and trimmed_sum not in ["none", "null", "not provided"]:
            has_summary = 1

    return {
        "project_count": project_count,
        "project_tech_overlap_count": project_tech_overlap_count,
        "has_certifications": has_certs,
        "has_summary": has_summary,
    }


def build_feature_vector(
    resume: Dict[str, Any],
    job: Dict[str, Any],
    model: Optional[Any] = None,
) -> Dict[str, Union[int, float]]:
    """
    Generate a complete, flat numerical feature vector for a resume-job pair.

    The returned dictionary contains exactly 20 standardized features:
    1. skill_match_score (float)
    2. matched_skill_count (int)
    3. missing_skill_count (int)
    4. candidate_skill_count (int)
    5. required_skill_count (int)
    6. skill_jaccard_similarity (float)
    7. skill_coverage_ratio (float)
    8. semantic_similarity_overall (float)
    9. experience_entry_count (int)
    10. seniority_level_score (int)
    11. seniority_alignment (int)
    12. title_keyword_overlap (float)
    13. experience_tech_overlap_count (int)
    14. education_level_score (int)
    15. education_entry_count (int)
    16. has_stem_degree (int)
    17. project_count (int)
    18. project_tech_overlap_count (int)
    19. has_certifications (int)
    20. has_summary (int)

    Args:
        resume: Structured resume record dictionary.
        job: Parsed job record dictionary.
        model: Optional pre-loaded SentenceTransformer model.

    Returns:
        Dict[str, Union[int, float]]: Exactly 20 engineered numerical features.
    """
    features: Dict[str, Union[int, float]] = {}

    features.update(compute_skill_features(resume, job))
    features.update(compute_semantic_features(resume, job, model=model))
    features.update(compute_experience_features(resume, job))
    features.update(compute_education_features(resume, job))
    features.update(compute_project_certification_features(resume, job))

    return features


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING FEATURE ENGINEERING SANITY CHECKS")
    print("=" * 60)

    # 1. Technical Resume + Technical Job
    tech_resume = {
        "summary": "Experienced Python Developer with expertise in Docker, Git, and API development.",
        "extracted_skills": ["python", "docker", "git", "sql"],
        "experience": [
            {
                "title": "Senior Python Developer",
                "level": "senior",
                "technical_environment": {
                    "technologies": ["Python", "FastAPI"],
                    "tools": ["Docker", "Git"],
                },
            }
        ],
        "education": [
            {
                "degree": {"level": "B.E", "field": "Computer Engineering"},
            }
        ],
        "projects": [
            {
                "name": "Cloud API Gateway",
                "technologies": ["Python", "Docker", "Kubernetes"],
            }
        ],
        "certifications": '{"name": "AWS Solutions Architect"}',
    }

    tech_job = {
        "job_title": "Senior Python Engineer",
        "job_description": "We are seeking a Senior Python Engineer experienced in Docker and Kubernetes.",
        "required_skills": "['Python', 'Docker', 'Kubernetes', 'CI/CD']",
    }

    features_1 = build_feature_vector(tech_resume, tech_job)

    EXPECTED_KEYS = [
        "skill_match_score",
        "matched_skill_count",
        "missing_skill_count",
        "candidate_skill_count",
        "required_skill_count",
        "skill_jaccard_similarity",
        "skill_coverage_ratio",
        "semantic_similarity_overall",
        "experience_entry_count",
        "seniority_level_score",
        "seniority_alignment",
        "title_keyword_overlap",
        "experience_tech_overlap_count",
        "education_level_score",
        "education_entry_count",
        "has_stem_degree",
        "project_count",
        "project_tech_overlap_count",
        "has_certifications",
        "has_summary",
    ]

    assert len(features_1) == 20, f"Expected 20 features, got {len(features_1)}"
    assert list(features_1.keys()) == EXPECTED_KEYS, "Key order or names mismatch"
    assert features_1["matched_skill_count"] == 2  # python, docker
    assert features_1["required_skill_count"] == 4
    assert features_1["missing_skill_count"] == 2
    assert features_1["seniority_level_score"] == 3
    assert features_1["seniority_alignment"] == 1
    assert features_1["education_level_score"] == 3
    assert features_1["has_stem_degree"] == 1
    assert features_1["has_certifications"] == 1
    assert features_1["has_summary"] == 1
    assert features_1["project_tech_overlap_count"] == 3  # python, docker, kubernetes
    assert features_1["experience_tech_overlap_count"] == 2  # python, docker
    print("[PASS] Test 1: Full technical resume + technical job")

    # 2. Resume with no skills
    empty_skills_resume = {"extracted_skills": []}
    features_2 = build_feature_vector(empty_skills_resume, tech_job)
    assert features_2["candidate_skill_count"] == 0
    assert features_2["matched_skill_count"] == 0
    assert features_2["skill_match_score"] == 0.0
    assert features_2["skill_coverage_ratio"] == 0.0
    assert features_2["skill_jaccard_similarity"] == 0.0
    print("[PASS] Test 2: Resume with no skills (safe zero-denominator handling)")

    # 3. Job with no required skills
    empty_job_skills = {"job_title": "General Associate", "required_skills": "[]"}
    features_3 = build_feature_vector(tech_resume, empty_job_skills)
    assert features_3["required_skill_count"] == 0
    assert features_3["matched_skill_count"] == 0
    assert features_3["skill_match_score"] == 0.0
    print("[PASS] Test 3: Job with no required skills (safe zero-denominator handling)")

    # 4. Both skill sets empty
    features_4 = build_feature_vector({}, {})
    assert features_4["skill_jaccard_similarity"] == 0.0
    assert features_4["candidate_skill_count"] == 0
    assert features_4["required_skill_count"] == 0
    print("[PASS] Test 4: Both resume and job empty")

    # 5. Missing all optional fields
    sparse_resume = {}
    sparse_job = {}
    features_5 = build_feature_vector(sparse_resume, sparse_job)
    assert len(features_5) == 20
    for k, v in features_5.items():
        assert isinstance(v, (int, float)), f"Feature {k} has non-numeric type {type(v)}"
    print("[PASS] Test 5: Completely empty/sparse resume and job handled safely")

    # 6. Check data types across all features
    for k in EXPECTED_KEYS:
        val = features_1[k]
        if k in [
            "matched_skill_count",
            "missing_skill_count",
            "candidate_skill_count",
            "required_skill_count",
            "experience_entry_count",
            "seniority_level_score",
            "seniority_alignment",
            "experience_tech_overlap_count",
            "education_level_score",
            "education_entry_count",
            "has_stem_degree",
            "project_count",
            "project_tech_overlap_count",
            "has_certifications",
            "has_summary",
        ]:
            assert isinstance(val, int), f"{k} expected int, got {type(val)}"
        else:
            assert isinstance(val, float), f"{k} expected float, got {type(val)}"
    print("[PASS] Test 6: All 20 features have strictly verified int or float types")

    print("\nSample Engineered Feature Vector (Technical Resume + Job):")
    print(json.dumps(features_1, indent=2))

    print("=" * 60)
    print("ALL FEATURE ENGINEERING SANITY CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)

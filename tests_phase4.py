"""
Phase 4 Validation Test Suite for AI Resume Screener.

Database Isolation
------------------
ALL test data is created in a temporary in-memory SQLite database.
The development database (resume_screener.db / DATABASE_URL) is NEVER
touched.  Strategy:
  1. A fresh SQLAlchemy engine is created bound to "sqlite:///:memory:".
  2. FastAPI dependency `get_database` is overridden via
     `app.dependency_overrides` so all HTTP requests go to the
     isolated engine.
  3. The engine is disposed at the end, dropping all in-memory state.

Tests
-----
 1. Health check & existing endpoints (regression).
 2. JSON parsing & response sanitization.
 3. Missing GEMINI_API_KEY -> 503.
 4. Nonexistent resume/job IDs -> 404.
 5. Upstream Gemini failures & malformed output -> 502.
 6. Automated GenAI endpoints with mocked Gemini responses.
 7. Multiple AIInsight records retrieved correctly.
 8. Live Gemini API call (informational, never fails CI).
"""

import os
from contextlib import contextmanager
from typing import Generator
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.dependencies import get_database
from backend.main import app
from backend.services.gemini_service import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiResponseError,
    _clean_and_parse_json,
    get_gemini_config,
)
from database.connection import Base
from database.models import Job, Resume


# ---------------------------------------------------------------------------
# Isolated in-memory test engine -- nothing written to disk
# ---------------------------------------------------------------------------
# IMPORTANT: StaticPool forces every SQLAlchemy connection to reuse the
# SAME underlying sqlite3 connection object.  Without this, each new
# connection to "sqlite:///:memory:" gets its own blank database, so tables
# created by create_all() are invisible to subsequent HTTP request sessions.

_TEST_DATABASE_URL = "sqlite:///:memory:"
_test_engine = create_engine(
    _TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
_TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_test_engine)

# Create all schema tables in the isolated engine
Base.metadata.create_all(bind=_test_engine)


def _override_get_database() -> Generator[Session, None, None]:
    """Dependency override: yields sessions bound to the in-memory test DB."""
    db = _TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def _test_db_session():
    """Context manager for direct DB seeding in tests."""
    db = _TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


# Apply the override BEFORE creating the TestClient
app.dependency_overrides[get_database] = _override_get_database
client = TestClient(app, raise_server_exceptions=True)


def run_tests():
    try:
        # ------------------------------------------------------------------
        # 1. Health check (regression)
        # ------------------------------------------------------------------
        print("=== 1. Testing GET /health (Regression Check) ===")
        res = client.get("/health")
        assert res.status_code == 200, f"Health check failed: {res.text}"
        assert res.json() == {"status": "ok"}
        print("[PASS] Health check returned 200 OK.")

        # ------------------------------------------------------------------
        # 2. Seed isolated DB
        # ------------------------------------------------------------------
        print("\n=== 2. Seeding Isolated Test Database ===")
        with _test_db_session() as db:
            resume = Resume(
                filename="phase4_candidate.pdf",
                raw_text=(
                    "Senior Software Engineer with 5 years in Python, "
                    "FastAPI, Docker, and PostgreSQL."
                ),
                parsed_data={
                    "summary": (
                        "Senior Software Engineer with 5 years in Python, "
                        "FastAPI, Docker, and PostgreSQL."
                    ),
                    "extracted_skills": ["python", "fastapi", "docker", "postgresql", "git"],
                    "experience": [
                        {
                            "title": "Backend Lead",
                            "company": "Tech Solutions",
                            "responsibilities": ["Designed scalable APIs with FastAPI"],
                        }
                    ],
                    "education": [{"degree": {"level": "B.S.", "field": "Computer Science"}}],
                    "projects": [{"name": "Cloud Engine", "technologies": ["Docker", "Python"]}],
                },
            )
            db.add(resume)
            db.commit()
            db.refresh(resume)
            test_resume_id = resume.id

            job = Job(
                id="job_genai_test_p4",
                job_title="Senior Python Engineer",
                category="Engineering",
                job_description=(
                    "We need a Senior Python Engineer skilled in FastAPI, "
                    "Docker, and PostgreSQL to lead backend development."
                ),
                required_skills=["python", "fastapi", "docker", "postgresql"],
            )
            db.add(job)
            db.commit()
            test_job_id = job.id

        print(
            f"[PASS] Seeded in-memory DB: resume id={test_resume_id}, job id={test_job_id!r}"
        )
        print("       NOTE: Development database is NOT modified.")

        # ------------------------------------------------------------------
        # 3. Existing endpoint regression checks
        # ------------------------------------------------------------------
        print("\n=== 3. Testing Existing Endpoints (Regression Check) ===")
        res = client.get("/api/v1/jobs")
        assert res.status_code == 200
        assert len(res.json()) >= 1

        res = client.get(f"/api/v1/resumes/{test_resume_id}")
        assert res.status_code == 200

        res = client.post(
            "/api/v1/matching/screen-candidate",
            json={"resume_id": test_resume_id, "job_id": test_job_id, "persist": False},
        )
        assert res.status_code == 200
        assert res.json()["skill_match_score"] == 1.0

        res = client.post(
            "/api/v1/feedback/submit",
            json={
                "resume_id": test_resume_id,
                "job_id": test_job_id,
                "recruiter_rating": 5,
                "recruiter_notes": "Great fit",
            },
        )
        assert res.status_code == 200

        res = client.get("/api/v1/dashboard/applicant-stats")
        assert res.status_code == 200
        res = client.get("/api/v1/dashboard/recruiter-stats")
        assert res.status_code == 200
        print("[PASS] All existing endpoints working without regressions.")

        # ------------------------------------------------------------------
        # 4. JSON sanitizer unit tests
        # ------------------------------------------------------------------
        print("\n=== 4. Testing GenAI JSON Sanitizer & Parsing ===")
        # Simulate ```json...``` fenced output
        fenced = "\x60\x60\x60json\n{\"test\": 123}\n\x60\x60\x60"
        assert _clean_and_parse_json('```json\n{"test": 123}\n```') == {"test": 123}
        assert _clean_and_parse_json('{"test": 456}') == {"test": 456}
        try:
            _clean_and_parse_json("invalid json string")
            assert False, "Should have raised GeminiResponseError"
        except GeminiResponseError:
            pass
        print("[PASS] JSON sanitizer and response error handling verified.")

        # ------------------------------------------------------------------
        # 5. Missing GEMINI_API_KEY -> 503
        # ------------------------------------------------------------------
        print("\n=== 5. Testing GenAI Missing Key Handling (503) ===")
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            res = client.post(
                "/api/v1/genai/resume-improvements",
                json={"resume_id": test_resume_id},
            )
            assert res.status_code == 503, (
                f"Expected 503, got {res.status_code}: {res.text}"
            )
            assert "GEMINI_API_KEY" in res.json()["detail"]
        print("[PASS] Missing GEMINI_API_KEY returns clear 503 Service Unavailable.")

        # ------------------------------------------------------------------
        # 6. Nonexistent IDs -> 404
        # ------------------------------------------------------------------
        print("\n=== 6. Testing Nonexistent IDs Handling (404) ===")
        res = client.post("/api/v1/genai/resume-improvements", json={"resume_id": 999999})
        assert res.status_code == 404
        assert "999999" in res.json()["detail"]

        res = client.post("/api/v1/genai/recommended-roles", json={"resume_id": 999999})
        assert res.status_code == 404

        res = client.post(
            "/api/v1/genai/interview-questions",
            json={"resume_id": test_resume_id, "job_id": "nonexistent_job_xyz"},
        )
        assert res.status_code == 404
        assert "nonexistent_job_xyz" in res.json()["detail"]
        print("[PASS] Nonexistent resume/job IDs correctly return 404 Not Found.")

        # ------------------------------------------------------------------
        # 7. Upstream Gemini API error & malformed output -> 502
        # ------------------------------------------------------------------
        print("\n=== 7. Testing Upstream API Error & Malformed Output (502) ===")
        with patch(
            "backend.services.gemini_service._call_gemini_json",
            side_effect=GeminiAPIError("Upstream quota exceeded"),
        ):
            res = client.post(
                "/api/v1/genai/resume-improvements",
                json={"resume_id": test_resume_id},
            )
            assert res.status_code == 502
            assert "Upstream quota exceeded" in res.json()["detail"]

        with patch(
            "backend.services.gemini_service._call_gemini_json",
            side_effect=GeminiResponseError("Invalid JSON structure"),
        ):
            res = client.post(
                "/api/v1/genai/resume-improvements",
                json={"resume_id": test_resume_id},
            )
            assert res.status_code == 502
            assert "Invalid JSON" in res.json()["detail"]
        print("[PASS] Upstream failures correctly return 502 Bad Gateway.")

        # ------------------------------------------------------------------
        # 8. Automated GenAI endpoints with mocked Gemini responses
        # ------------------------------------------------------------------
        print("\n=== 8. Testing Automated GenAI Endpoints (Mocked Gemini) ===")

        # 8a. Resume Improvements
        mock_improvements = {
            "overall_assessment": "Strong technical foundation in Python and backend architecture.",
            "ats_compatibility_score": 82,
            "key_strengths": ["Deep proficiency in FastAPI and Docker"],
            "critical_improvements": [
                {
                    "category": "Impact & Metrics",
                    "suggestion": "Quantify API performance improvements.",
                    "example_revision": (
                        "Architected FastAPI microservices improving throughput by 35%."
                    ),
                }
            ],
            "skill_gap_advice": ["Explore Kubernetes and Kafka."],
            "formatting_and_structure": ["Ensure consistent bullet formatting."],
        }
        with patch(
            "backend.services.gemini_service._call_gemini_json",
            return_value=mock_improvements,
        ):
            res = client.post(
                "/api/v1/genai/resume-improvements",
                json={"resume_id": test_resume_id},
            )
            assert res.status_code == 200, f"Improvements failed: {res.text}"
            data = res.json()
            assert data["resume_id"] == test_resume_id
            assert data["improvement_suggestions"]["ats_compatibility_score"] == 82
            assert len(data["improvement_suggestions"]["critical_improvements"]) == 1
            assert "insight_id" in data
            first_insight_id = data["insight_id"]
        print("[PASS] POST /api/v1/genai/resume-improvements OK.")

        # 8b. Recommended Roles
        mock_roles = {
            "recommended_roles": [
                {
                    "role_title": "Senior Backend Engineer",
                    "match_rationale": "Python/FastAPI/PostgreSQL expertise.",
                    "key_matching_skills": ["python", "fastapi", "postgresql"],
                    "growth_areas": ["System design"],
                },
                {
                    "role_title": "Cloud Infrastructure Developer",
                    "match_rationale": "Docker containerization background.",
                    "key_matching_skills": ["docker", "python"],
                    "growth_areas": ["Terraform"],
                },
            ],
            "career_trajectory_summary": "Ready for Staff or Cloud Systems roles.",
        }
        with patch(
            "backend.services.gemini_service._call_gemini_json",
            return_value=mock_roles,
        ):
            res = client.post(
                "/api/v1/genai/recommended-roles",
                json={"resume_id": test_resume_id},
            )
            assert res.status_code == 200, f"Roles failed: {res.text}"
            data = res.json()
            assert data["resume_id"] == test_resume_id
            assert len(data["recommended_roles"]["recommended_roles"]) == 2
            assert "insight_id" in data
        print("[PASS] POST /api/v1/genai/recommended-roles OK.")

        # 8c. Interview Questions
        mock_questions = {
            "disclaimer": (
                "These practice interview questions are tailored recommendations "
                "based on the candidate resume and job posting requirements, not a "
                "guarantee of questions asked during an actual interview."
            ),
            "technical_questions": [
                {
                    "question": "How do you design async background tasks in FastAPI?",
                    "context_or_skill": "FastAPI & Asyncio",
                    "evaluation_criteria": "Demonstrates async design understanding.",
                }
            ],
            "behavioral_questions": [
                {
                    "question": "Describe a DB migration issue and your resolution.",
                    "context_or_competency": "Problem Resolution",
                    "evaluation_criteria": "Clear STAR response.",
                }
            ],
            "situational_questions": [
                {
                    "question": "API latency spikes 500% under high traffic -- debug process?",
                    "scenario": "Production performance degradation",
                }
            ],
        }
        with patch(
            "backend.services.gemini_service._call_gemini_json",
            return_value=mock_questions,
        ):
            res = client.post(
                "/api/v1/genai/interview-questions",
                json={"resume_id": test_resume_id, "job_id": test_job_id},
            )
            assert res.status_code == 200, f"Questions failed: {res.text}"
            data = res.json()
            assert data["resume_id"] == test_resume_id
            assert data["job_id"] == test_job_id
            assert "disclaimer" in data["interview_questions"]
            assert len(data["interview_questions"]["technical_questions"]) == 1
            assert "insight_id" in data
        print("[PASS] POST /api/v1/genai/interview-questions OK.")

        # ------------------------------------------------------------------
        # 9. Multiple AIInsight record retrieval
        # ------------------------------------------------------------------
        print("\n=== 9. Testing Multiple AIInsight Retrieval ===")
        res = client.get(f"/api/v1/genai/insights/{test_resume_id}")
        assert res.status_code == 200
        insights = res.json()
        assert len(insights) >= 1, f"Expected >=1 insight, got {len(insights)}"
        for record in insights:
            assert record["resume_id"] == test_resume_id, f"resume_id mismatch: {record}"
        assert any(r["id"] == first_insight_id for r in insights), (
            f"insight_id={first_insight_id} missing from retrieval results"
        )
        print(
            f"[PASS] GET /api/v1/genai/insights/{test_resume_id} returned "
            f"{len(insights)} records, all resume_id={test_resume_id}."
        )

        # job_id filter
        res = client.get(
            f"/api/v1/genai/insights/{test_resume_id}",
            params={"job_id": test_job_id},
        )
        assert res.status_code == 200
        job_insights = res.json()
        for record in job_insights:
            assert record["job_id"] == test_job_id
        print(
            f"[PASS] job_id filter: {len(job_insights)} record(s) "
            f"with job_id={test_job_id!r}."
        )

        # ------------------------------------------------------------------
        # 10. Live Gemini API call (informational only -- never fails CI)
        # ------------------------------------------------------------------
        print("\n=== 10. Live Gemini API Call (if GEMINI_API_KEY configured) ===")
        config = get_gemini_config()
        if config["api_key"]:
            print(
                f"GEMINI_API_KEY detected. Attempting live call on "
                f"model: {config['model']} ..."
            )
            try:
                live_res = client.post(
                    "/api/v1/genai/resume-improvements",
                    json={"resume_id": test_resume_id},
                )
                if live_res.status_code == 200:
                    live_data = live_res.json()
                    ats = live_data["improvement_suggestions"].get("ats_compatibility_score")
                    snippet = str(
                        live_data["improvement_suggestions"].get("overall_assessment", "")
                    )[:120]
                    print("[PASS] Live Gemini API call SUCCEEDED!")
                    print(f"       Model:      {config['model']}")
                    print(
                        f"       ATS Score:  {ats}  "
                        "(AI-generated qualitative assessment -- "
                        "NOT a validated ATS measurement or hiring probability)"
                    )
                    print(f"       Assessment: {snippet}...")
                else:
                    print(
                        f"[INFO] Live call HTTP {live_res.status_code}: {live_res.text}"
                    )
                    print("       Model or API unavailable right now.")
            except Exception as e:
                print(f"[INFO] Live test error: {e}")
                print("       Informational only; mocked tests above still passed.")
        else:
            print("[INFO] No GEMINI_API_KEY set. Skipping live test.")

        print("\n========================================")
        print("PHASE 4 VERIFICATION COMPLETE")
        print("ALL PHASE 4 TESTS PASSED")
        print("========================================")
    finally:
        # Cleanup: dispose isolated engine
        _test_engine.dispose()
        app.dependency_overrides.clear()
        print("\n[INFO] In-memory test engine disposed. No disk artifacts created.")


if __name__ == "__main__":
    run_tests()

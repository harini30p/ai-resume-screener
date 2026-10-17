"""
FastAPI Main Application for AI Resume Screener.

Exposes REST APIs under /api/v1 for:
- Resumes (upload, M1 parsing, retrieval)
- Jobs (creation, management, retrieval)
- Matching (M2 semantic matching, skill overlap, feature vector generation, ranking)
- Feedback (recruiter ratings and qualitative reviews)
- Dashboards (applicant and recruiter analytics)
"""

import os
from contextlib import asynccontextmanager
from typing import Dict, List
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import dashboard, feedback, genai, jobs, matching, resumes
from database.connection import init_db

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle management."""
    # Ensure all tables exist on startup
    init_db()
    yield


app = FastAPI(
    title="AI Resume Screener API",
    version="1.0.0",
    description=(
        "Full-stack recruitment and screening platform integrating M1 NLP parsing, "
        "M2 SBERT semantic matching, skill matching, tabular feature engineering, "
        "and PostgreSQL database persistence."
    ),
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS Configuration
# ---------------------------------------------------------------------------
# Configured via FRONTEND_URL env var with safe defaults for Vite & React local dev
frontend_origins_raw = os.getenv(
    "FRONTEND_URL",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
)
allowed_origins: List[str] = [
    origin.strip() for origin in frontend_origins_raw.split(",") if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health Check Endpoint
# ---------------------------------------------------------------------------
@app.get("/health", tags=["Health"], summary="Application health check")
def health_check() -> Dict[str, str]:
    """Returns the operational status of the FastAPI backend."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Router Registration (/api/v1)
# ---------------------------------------------------------------------------
API_V1_PREFIX = "/api/v1"

app.include_router(resumes.router, prefix=API_V1_PREFIX)
app.include_router(jobs.router, prefix=API_V1_PREFIX)
app.include_router(matching.router, prefix=API_V1_PREFIX)
app.include_router(feedback.router, prefix=API_V1_PREFIX)
app.include_router(dashboard.router, prefix=API_V1_PREFIX)
app.include_router(genai.router, prefix=API_V1_PREFIX)

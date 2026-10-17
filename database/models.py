"""
SQLAlchemy ORM Models for AI Resume Screener.

Defines the database schema:
- User: Authentication & role management (applicant / recruiter)
- Resume: Candidate resume documents and M1 parsed structured JSON
- Job: Job postings, categories, descriptions, and required skills
- ScreeningResult: M2 matching/similarity results, skill overlap metrics, engineered feature vectors, and recruiter feedback
- AIInsight: GenAI suggestions, recommended roles, and tailored interview questions
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from database.connection import Base


class User(Base):
    """User account entity for applicants and recruiters."""

    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    role = Column(String(50), nullable=False, default="applicant")  # 'applicant' | 'recruiter' | 'admin'
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    resumes = relationship("Resume", back_populates="user", cascade="all, delete-orphan")
    jobs = relationship("Job", back_populates="recruiter", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r} role={self.role!r}>"


class Resume(Base):
    """Resume document uploaded by a candidate with M1 structured parser output."""

    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=True)
    raw_text = Column(Text, nullable=True)
    parsed_data = Column(JSON, nullable=True)  # Stores M1 structured resume dictionary
    uploaded_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    user = relationship("User", back_populates="resumes")
    screening_results = relationship(
        "ScreeningResult",
        back_populates="resume",
        cascade="all, delete-orphan",
    )
    ai_insights = relationship(
        "AIInsight",
        back_populates="resume",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Resume id={self.id} filename={self.filename!r} user_id={self.user_id}>"


class Job(Base):
    """Job vacancy posting created by a recruiter or imported from dataset."""

    __tablename__ = "jobs"

    id = Column(String(64), primary_key=True, index=True)  # Accommodates dataset string IDs & custom IDs
    recruiter_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    job_title = Column(String(255), nullable=False, index=True)
    category = Column(String(100), nullable=True, index=True)
    job_description = Column(Text, nullable=False)
    required_skills = Column(JSON, nullable=True)  # List of normalized skill strings
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    recruiter = relationship("User", back_populates="jobs")
    screening_results = relationship(
        "ScreeningResult",
        back_populates="job",
        cascade="all, delete-orphan",
    )
    ai_insights = relationship(
        "AIInsight",
        back_populates="job",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Job id={self.id!r} title={self.job_title!r} category={self.category!r}>"


class ScreeningResult(Base):
    """Resume-to-Job screening and ranking evaluation result produced by M2 modules."""

    __tablename__ = "screening_results"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    resume_id = Column(Integer, ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = Column(String(64), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    similarity_score = Column(Float, nullable=True)  # SBERT semantic cosine similarity
    skill_match_score = Column(Float, nullable=True)  # Explicit skill overlap ratio
    matched_skills = Column(JSON, nullable=True)  # List of matching required skills
    missing_skills = Column(JSON, nullable=True)  # List of missing required skills
    feature_vector = Column(JSON, nullable=True)  # 20 tabular engineered features from M2
    status = Column(String(50), default="screened", nullable=False)  # 'applied' | 'screened' | 'shortlisted' | 'rejected'
    recruiter_rating = Column(Integer, nullable=True)  # Optional recruiter rating 1-5
    recruiter_notes = Column(Text, nullable=True)  # Recruiter review comments
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    resume = relationship("Resume", back_populates="screening_results")
    job = relationship("Job", back_populates="screening_results")

    def __repr__(self) -> str:
        return (
            f"<ScreeningResult id={self.id} resume_id={self.resume_id} "
            f"job_id={self.job_id!r} similarity={self.similarity_score}>"
        )


class AIInsight(Base):
    """GenAI suggestions, recommendations, and interview prep generated for a candidate profile."""

    __tablename__ = "ai_insights"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    resume_id = Column(Integer, ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = Column(String(64), ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True, index=True)
    improvement_suggestions = Column(JSON, nullable=True)  # ATS suggestions, formatting, bullet points
    recommended_roles = Column(JSON, nullable=True)  # Career trajectory & top matching role recommendations
    interview_questions = Column(JSON, nullable=True)  # Technical & behavioral prep questions
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    resume = relationship("Resume", back_populates="ai_insights")
    job = relationship("Job", back_populates="ai_insights")

    def __repr__(self) -> str:
        return f"<AIInsight id={self.id} resume_id={self.resume_id} job_id={self.job_id!r}>"

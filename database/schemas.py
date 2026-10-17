"""
Pydantic Schemas for AI Resume Screener.

Defines validation and serialization models for:
- Users (Authentication & Profile)
- Structured Resumes (Aligned with M1 NLP/Parsing output)
- Jobs (Aligned with M1 Parsed Job schema)
- Screening Results (Aligned with M2 similarity & feature engineering)
- AI Insights (GenAI outputs)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ---------------------------------------------------------------------------
# Base Configuration
# ---------------------------------------------------------------------------

class SchemaBase(BaseModel):
    """Base schema enabling ORM mode."""
    model_config = ConfigDict(from_attributes=True, arbitrary_types_allowed=True)


# ---------------------------------------------------------------------------
# User Schemas
# ---------------------------------------------------------------------------

class UserBase(SchemaBase):
    email: str
    full_name: Optional[str] = None
    role: str = "applicant"  # 'applicant' | 'recruiter' | 'admin'


class UserCreate(UserBase):
    password: str


class UserUpdate(SchemaBase):
    email: Optional[str] = None
    full_name: Optional[str] = None
    role: Optional[str] = None
    password: Optional[str] = None


class UserRead(UserBase):
    id: int
    created_at: datetime


# ---------------------------------------------------------------------------
# M1 Aligned Structured Resume Sub-Schemas
# ---------------------------------------------------------------------------

class LocationSchema(SchemaBase):
    city: Optional[str] = None
    country: Optional[str] = None
    remote_preference: Optional[str] = None


class ExperienceItemSchema(SchemaBase):
    company: Optional[str] = None
    title: Optional[str] = None
    level: Optional[str] = None
    employment_type: Optional[str] = None
    dates: Optional[Dict[str, Any]] = None
    responsibilities: Optional[List[str]] = None
    technical_environment: Optional[Dict[str, Any]] = None


class EducationItemSchema(SchemaBase):
    degree: Optional[Union[Dict[str, Any], str]] = None
    institution: Optional[Union[Dict[str, Any], str]] = None
    dates: Optional[Dict[str, Any]] = None


class ProjectItemSchema(SchemaBase):
    name: Optional[str] = None
    title: Optional[str] = None
    description: Optional[str] = None
    technologies: Optional[List[str]] = None


class StructuredResumeData(SchemaBase):
    """Structured resume format matching M1 parser output exactly."""
    location: Optional[Union[LocationSchema, Dict[str, Any]]] = None
    summary: Optional[str] = None
    experience: Optional[List[Union[ExperienceItemSchema, Dict[str, Any]]]] = Field(default_factory=list)
    education: Optional[List[Union[EducationItemSchema, Dict[str, Any]]]] = Field(default_factory=list)
    skills: Optional[Dict[str, Any]] = None
    projects: Optional[List[Union[ProjectItemSchema, Dict[str, Any]]]] = Field(default_factory=list)
    certifications: Optional[Any] = None
    extracted_skills: Optional[List[str]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Resume Schemas
# ---------------------------------------------------------------------------

class ResumeBase(SchemaBase):
    filename: str
    file_path: Optional[str] = None
    raw_text: Optional[str] = None
    parsed_data: Optional[Dict[str, Any]] = None


class ResumeCreate(ResumeBase):
    user_id: Optional[int] = None


class ResumeRead(ResumeBase):
    id: int
    user_id: Optional[int] = None
    uploaded_at: datetime


# ---------------------------------------------------------------------------
# Job Schemas
# ---------------------------------------------------------------------------

class JobBase(SchemaBase):
    job_title: str
    category: Optional[str] = None
    job_description: str
    required_skills: Optional[List[str]] = Field(default_factory=list)
    is_active: bool = True


class JobCreate(JobBase):
    id: Optional[str] = None
    recruiter_id: Optional[int] = None


class JobUpdate(SchemaBase):
    job_title: Optional[str] = None
    category: Optional[str] = None
    job_description: Optional[str] = None
    required_skills: Optional[List[str]] = None
    is_active: Optional[bool] = None


class JobRead(JobBase):
    id: str
    recruiter_id: Optional[int] = None
    created_at: datetime


# ---------------------------------------------------------------------------
# ScreeningResult Schemas (M2 Matching & Evaluation)
# ---------------------------------------------------------------------------

class ScreeningResultBase(SchemaBase):
    resume_id: int
    job_id: str
    similarity_score: Optional[float] = None
    skill_match_score: Optional[float] = None
    matched_skills: Optional[List[str]] = Field(default_factory=list)
    missing_skills: Optional[List[str]] = Field(default_factory=list)
    feature_vector: Optional[Dict[str, Union[int, float]]] = None
    status: str = "screened"
    recruiter_rating: Optional[int] = None
    recruiter_notes: Optional[str] = None


class ScreeningResultCreate(ScreeningResultBase):
    pass


class ScreeningResultUpdate(SchemaBase):
    status: Optional[str] = None
    recruiter_rating: Optional[int] = None
    recruiter_notes: Optional[str] = None


class ScreeningResultRead(ScreeningResultBase):
    id: int
    created_at: datetime


# ---------------------------------------------------------------------------
# AIInsight Schemas (GenAI Features)
# ---------------------------------------------------------------------------

class AIInsightBase(SchemaBase):
    resume_id: int
    job_id: Optional[str] = None
    improvement_suggestions: Optional[Union[Dict[str, Any], List[Any]]] = None
    recommended_roles: Optional[Union[Dict[str, Any], List[Any]]] = None
    interview_questions: Optional[Union[Dict[str, Any], List[Any]]] = None


class AIInsightCreate(AIInsightBase):
    pass


class AIInsightRead(AIInsightBase):
    id: int
    created_at: datetime

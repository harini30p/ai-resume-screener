"""
Database connection and session configuration for AI Resume Screener.

Supports PostgreSQL via DATABASE_URL (production / Docker)
and falls back to local SQLite for zero-setup development and testing.
"""

import os
from typing import Generator
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, Session

# Load environment variables from .env if present
load_dotenv()

# Read DATABASE_URL or fall back to local SQLite
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()

if not DATABASE_URL:
    DATABASE_URL = "sqlite:///./resume_screener.db"

# SQLite requires specific connect_args for multithreading
connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

# Create SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)

# Create session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# Declarative base model class
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency / generator yielding a database session.
    Ensures the session is always closed after request completion.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(target_engine=None) -> None:
    """
    Create all tables defined in models.py if they do not already exist.
    """
    bind_engine = target_engine or engine
    Base.metadata.create_all(bind=bind_engine)

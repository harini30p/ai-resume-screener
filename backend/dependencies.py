"""
FastAPI dependency injection utilities for AI Resume Screener.

Provides reusable dependencies for:
- Database session management (via database.connection.get_db)
- Development-mode user identification (without premature auth implementation)
"""

from typing import Generator, Optional
from fastapi import Depends, Header
from sqlalchemy.orm import Session

from database.connection import get_db


def get_database() -> Generator[Session, None, None]:
    """
    Yields an active database session and ensures proper closure after request.
    """
    yield from get_db()


def get_dev_user_id(
    x_user_id: Optional[int] = Header(
        default=None,
        description="Optional developer user ID header for development/testing",
    ),
) -> Optional[int]:
    """
    Development-only user identifier helper.
    Returns the user ID provided in header or None (falling back to demo user where needed).
    Authentication will replace this in a dedicated future phase.
    """
    return x_user_id

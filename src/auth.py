from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database import get_session
from src.models import User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(pw: str) -> str:
    return pwd_context.hash(pw)


def verify_password(pw: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(pw, hashed)
    except Exception:
        return False


class RegisterForm(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginForm(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


def authenticate(db: Session, email: str, password: str) -> Optional[User]:
    user = db.scalar(select(User).where(User.email == email.lower().strip()))
    if user is None:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def login_user(request: Request, user: User) -> None:
    request.session["user_id"] = user.id
    request.session["user_email"] = user.email


def logout_user(request: Request) -> None:
    request.session.clear()


def _get_current_user(request: Request, db: Session) -> Optional[User]:
    uid = request.session.get("user_id")
    if not uid:
        return None
    return db.get(User, int(uid))


def current_user_optional(
    request: Request, db: Session = Depends(get_session)
) -> Optional[User]:
    return _get_current_user(request, db)


def require_user_html(
    request: Request, db: Session = Depends(get_session)
) -> User:
    """For HTML routes: redirect to /login when not authenticated."""
    user = _get_current_user(request, db)
    if user is None:
        # FastAPI accepts raising HTTPException with a redirect via a custom handler;
        # simpler: raise a sentinel exception and let middleware handle it. We instead
        # use a direct redirect by raising RedirectResponse via HTTPException-compatible
        # mechanism.
        raise _RedirectToLogin()
    return user


def require_user_api(
    request: Request, db: Session = Depends(get_session)
) -> User:
    """For JSON API routes: 401 when not authenticated."""
    user = _get_current_user(request, db)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return user


class _RedirectToLogin(Exception):
    """Raised by HTML dependencies to trigger a 302 redirect to /login."""


def register_auth_exception_handlers(app) -> None:
    @app.exception_handler(_RedirectToLogin)
    async def _handle_redirect(_request: Request, _exc: _RedirectToLogin):
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)


def touch_last_login(db: Session, user: User) -> None:
    user.last_login_at = datetime.utcnow()
    db.add(user)
    db.commit()

from __future__ import annotations

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.auth import (
    LoginForm,
    RegisterForm,
    authenticate,
    current_user_optional,
    hash_password,
    login_user,
    logout_user,
    touch_last_login,
)
from src.database import get_session
from src.models import User

router = APIRouter()
templates = Jinja2Templates(directory="src/templates")


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, user: User | None = Depends(current_user_optional)):
    if user is not None:
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@router.post("/login")
def login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_session),
):
    try:
        form = LoginForm(email=email, password=password)
    except ValidationError:
        return templates.TemplateResponse(
            "login.html", {"request": request, "error": "Invalid email or password."}, status_code=400
        )
    user = authenticate(db, form.email, form.password)
    if user is None:
        return templates.TemplateResponse(
            "login.html", {"request": request, "error": "Invalid email or password."}, status_code=401
        )
    login_user(request, user)
    touch_last_login(db, user)
    return RedirectResponse("/", status_code=302)


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request, user: User | None = Depends(current_user_optional)):
    if user is not None:
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse("register.html", {"request": request, "error": None})


@router.post("/register")
def register(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_session),
):
    try:
        form = RegisterForm(email=email, password=password)
    except ValidationError as exc:
        msg = "; ".join(e["msg"] for e in exc.errors())
        return templates.TemplateResponse(
            "register.html", {"request": request, "error": msg}, status_code=400
        )

    normalized = form.email.lower().strip()
    existing = db.scalar(select(User).where(User.email == normalized))
    if existing is not None:
        return templates.TemplateResponse(
            "register.html",
            {"request": request, "error": "An account with that email already exists."},
            status_code=409,
        )

    user = User(email=normalized, password_hash=hash_password(form.password), is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    login_user(request, user)
    return RedirectResponse("/", status_code=302)


@router.get("/logout")
def logout(request: Request):
    logout_user(request)
    return RedirectResponse("/login", status_code=302)

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.auth import require_user_html
from src.models import User

router = APIRouter()
templates = Jinja2Templates(directory="src/templates")


def _ctx(request: Request, user: User, **extra) -> dict:
    base = {"request": request, "user": user}
    base.update(extra)
    return base


@router.get("/", response_class=HTMLResponse)
def index(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("index.html", _ctx(request, user, active="overview"))


@router.get("/markets", response_class=HTMLResponse)
def markets(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("markets.html", _ctx(request, user, active="markets"))


@router.get("/positions", response_class=HTMLResponse)
def positions(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("positions.html", _ctx(request, user, active="positions"))


@router.get("/predictions", response_class=HTMLResponse)
def predictions(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("predictions.html", _ctx(request, user, active="predictions"))


@router.get("/research", response_class=HTMLResponse)
def research(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("research.html", _ctx(request, user, active="research"))


@router.get("/metrics", response_class=HTMLResponse)
def metrics(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("metrics.html", _ctx(request, user, active="metrics"))


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse("settings.html", _ctx(request, user, active="settings"))

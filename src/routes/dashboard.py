from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.auth import require_user_html
from src.models import User

router = APIRouter()
templates = Jinja2Templates(directory="src/templates")


def _ctx(user: User, **extra) -> dict:
    base = {"user": user}
    base.update(extra)
    return base


@router.get("/", response_class=HTMLResponse)
def index(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "index.html", _ctx(user, active="overview"))


@router.get("/markets", response_class=HTMLResponse)
def markets(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "markets.html", _ctx(user, active="markets"))


@router.get("/positions", response_class=HTMLResponse)
def positions(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "positions.html", _ctx(user, active="positions"))


@router.get("/predictions", response_class=HTMLResponse)
def predictions(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "predictions.html", _ctx(user, active="predictions"))


@router.get("/research", response_class=HTMLResponse)
def research(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "research.html", _ctx(user, active="research"))


@router.get("/watchlist", response_class=HTMLResponse)
def watchlist(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "watchlist.html", _ctx(user, active="watchlist"))


@router.get("/metrics", response_class=HTMLResponse)
def metrics(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "metrics.html", _ctx(user, active="metrics"))


@router.get("/quant", response_class=HTMLResponse)
def quant(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "quant.html", _ctx(user, active="quant"))


@router.get("/crypto", response_class=HTMLResponse)
def crypto(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "crypto.html", _ctx(user, active="crypto"))


@router.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, user: User = Depends(require_user_html)):
    return templates.TemplateResponse(request, "settings.html", _ctx(user, active="settings"))

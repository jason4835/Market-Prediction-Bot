from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from src.auth import register_auth_exception_handlers
from src.config import get_settings
from src.database import init_db
from src.routes.api import router as api_router
from src.routes.auth_routes import router as auth_router
from src.routes.dashboard import router as dashboard_router
from src.scheduler import start_scheduler, stop_scheduler
from src.utils.logging import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    try:
        start_scheduler()
    except Exception as exc:
        log.exception("Scheduler failed to start: %s", exc)
    yield
    try:
        stop_scheduler()
    except Exception:
        pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Prediction Market Paper-Trading Bot", lifespan=lifespan)

    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.SECRET_KEY,
        https_only=bool(settings.SESSION_COOKIE_SECURE),
        same_site="lax",
        session_cookie="pmbot_session",
    )

    app.mount("/static", StaticFiles(directory="src/static"), name="static")

    register_auth_exception_handlers(app)
    app.include_router(auth_router)
    app.include_router(dashboard_router)
    app.include_router(api_router)

    return app


app = create_app()


if __name__ == "__main__":
    s = get_settings()
    uvicorn.run("src.main:app", host=s.HOST, port=s.PORT, reload=False)

"""FastAPI entrypoint for the AIRA Hybrid Voice-Controlled AI Mobile Agent backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db.mongo import mongo_manager
from app.routers import agent, auth, permissions, stream, user


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    await mongo_manager.connect(settings)
    try:
        yield
    finally:
        await mongo_manager.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description="Hybrid Voice-Controlled AI Mobile Agent backend using UI Tree reasoning & Groq.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth.router)
    app.include_router(user.router)
    app.include_router(permissions.router)
    app.include_router(agent.router)
    app.include_router(stream.router)

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "aira-backend",
            "db_mode": "inmemory" if mongo_manager.is_inmemory else "mongodb",
        }

    return app


app = create_app()

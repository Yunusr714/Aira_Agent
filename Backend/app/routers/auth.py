"""Google Sign-In / Sign-Up routes backed by MongoDB."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.db.mongo import mongo_manager
from app.models.schemas import AuthResponse, GoogleAuthRequest, UserProfile
from app.services.groq_agent import resolve_gemini_model
from app.services.security import (
    create_access_token,
    decrypt_secret,
    get_current_user,
    mask_api_key,
    verify_google_credentials,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _decrypt_optional(encrypted: str, settings: Settings) -> str:
    if not encrypted:
        return ""
    try:
        return decrypt_secret(encrypted, settings)
    except ValueError:
        return ""


def build_user_profile(user_doc: dict[str, Any], settings: Settings) -> UserProfile:
    """Map a MongoDB user document into a safe public UserProfile."""
    groq_enc = (
        user_doc.get("groq_api_key_encrypted")
        or user_doc.get("grok_api_key_encrypted")
        or ""
    )
    gemini_enc = user_doc.get("gemini_api_key_encrypted") or ""
    raw_groq = _decrypt_optional(groq_enc, settings)
    raw_gemini = _decrypt_optional(gemini_enc, settings)

    kaggle_url = (user_doc.get("kaggle_base_url") or settings.kaggle_base_url or "").strip()

    now = datetime.now(timezone.utc)
    return UserProfile(
        user_id=user_doc["user_id"],
        email=user_doc["email"],
        name=user_doc.get("name", ""),
        picture=user_doc.get("picture", ""),
        llm_provider=user_doc.get("llm_provider", "groq"),
        has_groq_key=bool(raw_groq),
        groq_key_masked=mask_api_key(raw_groq) if raw_groq else "",
        groq_model=user_doc.get("groq_model", settings.groq_default_model),
        has_gemini_key=bool(raw_gemini),
        gemini_key_masked=mask_api_key(raw_gemini) if raw_gemini else "",
        gemini_model=resolve_gemini_model(user_doc.get("gemini_model"), settings),
        has_kaggle_url=bool(kaggle_url),
        kaggle_base_url=kaggle_url,
        kaggle_model=user_doc.get("kaggle_model", settings.kaggle_default_model),
        local_gemma_model=user_doc.get("local_gemma_model", "gemma-3-1b-it"),
        noise_environment=user_doc.get("noise_environment", "balanced"),
        hybrid_mode=user_doc.get("hybrid_mode", True),
        assistant_enabled=user_doc.get("assistant_enabled", False),
        created_at=user_doc.get("created_at", now),
        updated_at=user_doc.get("updated_at", now),
    )


@router.post("/google", response_model=AuthResponse)
async def google_signin(
    payload: GoogleAuthRequest,
    settings: Settings = Depends(get_settings),
) -> AuthResponse:
    """Sign up or sign in using a Google email / ID token and persist in MongoDB."""
    identity = verify_google_credentials(
        id_token_str=payload.id_token,
        email=payload.email,
        name=payload.name,
        picture=payload.picture,
        settings=settings,
    )
    users_col = mongo_manager.collection("users")
    now = datetime.now(timezone.utc)
    existing = await users_col.find_one({"email": identity["email"]})

    if existing is None:
        user_id = str(uuid.uuid4())
        new_user = {
            "user_id": user_id,
            "email": identity["email"],
            "name": identity["name"],
            "picture": identity["picture"],
            "google_sub": identity["google_sub"],
            "llm_provider": "groq",
            "groq_api_key_encrypted": "",
            "groq_model": settings.groq_default_model,
            "gemini_api_key_encrypted": "",
            "gemini_model": settings.gemini_default_model,
            "kaggle_base_url": settings.kaggle_base_url,
            "kaggle_model": settings.kaggle_default_model,
            "local_gemma_model": "gemma-3-1b-it",
            "noise_environment": "balanced",
            "hybrid_mode": True,
            "assistant_enabled": False,
            "created_at": now,
            "updated_at": now,
        }
        await users_col.insert_one(new_user)
        # Seed default preferences document
        await mongo_manager.collection("preferences").update_one(
            {"user_id": user_id},
            {
                "$setOnInsert": {
                    "user_id": user_id,
                    "hybrid_mode": True,
                    "assistant_enabled": False,
                    "llm_provider": "groq",
                    "groq_model": settings.groq_default_model,
                    "gemini_model": settings.gemini_default_model,
                    "kaggle_base_url": settings.kaggle_base_url,
                    "kaggle_model": settings.kaggle_default_model,
                    "local_gemma_model": "gemma-3-1b-it",
                    "noise_environment": "balanced",
                    "wake_word": "Hey AIRA",
                    "voice_feedback": True,
                    "confirm_sensitive_actions": True,
                    "favorite_youtube_video": "",
                    "preferred_messaging_app": "com.whatsapp",
                    "custom_shortcuts": {},
                    "updated_at": now,
                }
            },
            upsert=True,
        )
        user_doc = new_user
    else:
        await users_col.update_one(
            {"user_id": existing["user_id"]},
            {
                "$set": {
                    "name": identity["name"] or existing.get("name", ""),
                    "picture": identity["picture"] or existing.get("picture", ""),
                    "updated_at": now,
                }
            },
        )
        user_doc = await users_col.find_one({"user_id": existing["user_id"]}) or existing

    token = create_access_token(user_doc["user_id"], user_doc["email"], settings)
    return AuthResponse(
        access_token=token,
        user=build_user_profile(user_doc, settings),
    )


@router.get("/me", response_model=UserProfile)
async def get_me(
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserProfile:
    """Return the authenticated user's profile."""
    return build_user_profile(current_user, settings)

"""User LLM API key management (Groq & Gemini) and personalization preferences routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.db.mongo import mongo_manager
from app.models.schemas import (
    GroqKeyUpdateRequest,
    GroqKeyVerifyResponse,
    LlmKeyUpdateRequest,
    LlmKeyVerifyResponse,
    PreferencesUpdateRequest,
    UserPreferences,
    UserProfile,
)
from app.routers.auth import build_user_profile
from app.services.groq_agent import resolve_gemini_model, verify_groq_api_key, verify_llm_api_key
from app.services.security import decrypt_secret, encrypt_secret, get_current_user

router = APIRouter(prefix="/user", tags=["User & Settings"])


@router.get("/settings", response_model=UserProfile)
async def get_settings_profile(
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserProfile:
    """Return user profile with masked LLM API key statuses."""
    return build_user_profile(current_user, settings)


@router.put("/llm-key", response_model=UserProfile)
async def update_llm_key(
    payload: LlmKeyUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserProfile:
    """Encrypt and store the user's Groq/Gemini key or Kaggle URL and set active provider."""
    provider = payload.provider
    now = datetime.now(timezone.utc)
    user_id = current_user["user_id"]

    if provider == "gemma_local":
        model = (
            payload.model
            or current_user.get("local_gemma_model")
            or "gemma-3-1b-it"
        ).strip()
        user_updates: dict[str, Any] = {
            "llm_provider": "gemma_local",
            "local_gemma_model": model,
            "updated_at": now,
        }
        pref_updates: dict[str, Any] = {
            "llm_provider": "gemma_local",
            "local_gemma_model": model,
            "updated_at": now,
        }
    elif provider == "kaggle":
        base_url = (
            payload.base_url
            or current_user.get("kaggle_base_url")
            or settings.kaggle_base_url
        ).strip().rstrip("/")
        if not base_url:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please enter your Kaggle ngrok/endpoint URL (https://.../v1).",
            )
        model = (
            payload.model
            or current_user.get("kaggle_model")
            or settings.kaggle_default_model
        ).strip()
        if payload.verify_with_provider:
            valid, msg = await verify_llm_api_key("kaggle", "", model, settings, base_url=base_url)
            if not valid:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)
        user_updates: dict[str, Any] = {
            "llm_provider": "kaggle",
            "kaggle_base_url": base_url,
            "kaggle_model": model,
            "updated_at": now,
        }
        pref_updates: dict[str, Any] = {
            "llm_provider": "kaggle",
            "kaggle_base_url": base_url,
            "kaggle_model": model,
            "updated_at": now,
        }
    else:
        cleaned_key = (payload.api_key or "").strip()
        if provider == "gemini":
            model = resolve_gemini_model(
                payload.model or current_user.get("gemini_model"),
                settings,
            )
            key_field = "gemini_api_key_encrypted"
            model_field = "gemini_model"
            existing_enc = current_user.get(key_field) or ""
        else:
            model = (
                payload.model
                or current_user.get("groq_model")
                or settings.groq_default_model
            ).strip()
            key_field = "groq_api_key_encrypted"
            model_field = "groq_model"
            existing_enc = (
                current_user.get(key_field)
                or current_user.get("grok_api_key_encrypted")
                or ""
            )

        raw_key = cleaned_key
        if not raw_key and existing_enc:
            try:
                raw_key = decrypt_secret(existing_enc, settings)
            except ValueError:
                raw_key = ""

        if len(raw_key) < 8:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Please provide a valid {provider.title()} API key.",
            )

        if payload.verify_with_provider:
            valid, msg = await verify_llm_api_key(provider, raw_key, model, settings)
            if not valid:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)

        user_updates = {
            "llm_provider": provider,
            model_field: model,
            "updated_at": now,
        }
        if cleaned_key:
            user_updates[key_field] = encrypt_secret(cleaned_key, settings)
        pref_updates = {
            "llm_provider": provider,
            model_field: model,
            "updated_at": now,
        }

    await mongo_manager.collection("users").update_one(
        {"user_id": user_id},
        {"$set": user_updates},
    )
    await mongo_manager.collection("preferences").update_one(
        {"user_id": user_id},
        {"$set": pref_updates},
        upsert=True,
    )

    updated = await mongo_manager.collection("users").find_one({"user_id": user_id}) or current_user
    return build_user_profile(updated, settings)


@router.post("/llm-key/verify", response_model=LlmKeyVerifyResponse)
async def verify_provider_key(
    payload: LlmKeyUpdateRequest | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> LlmKeyVerifyResponse:
    """Verify either a provided API key/URL or the stored credential for the selected provider."""
    provider = payload.provider if payload else current_user.get("llm_provider", "groq")
    if provider == "gemma_local":
        model = current_user.get("local_gemma_model") or "gemma-3-1b-it"
        return LlmKeyVerifyResponse(
            provider="gemma_local",
            valid=True,
            message=f"On-device {model} runs locally on your phone.",
            model=model,
        )
    if provider == "kaggle":
        model = (
            (payload.model if payload and payload.model else None)
            or current_user.get("kaggle_model")
            or settings.kaggle_default_model
        )
        base_url = (
            (payload.base_url if payload and payload.base_url else None)
            or current_user.get("kaggle_base_url")
            or settings.kaggle_base_url
        ).strip()
        if not base_url:
            return LlmKeyVerifyResponse(
                provider="kaggle",
                valid=False,
                message="No Kaggle endpoint URL configured.",
                model=model,
            )
        valid, message = await verify_llm_api_key("kaggle", "", model, settings, base_url=base_url)
        return LlmKeyVerifyResponse(provider="kaggle", valid=valid, message=message, model=model)

    if provider == "gemini":
        model = resolve_gemini_model(current_user.get("gemini_model"), settings)
        enc_field = "gemini_api_key_encrypted"
    else:
        model = current_user.get("groq_model") or settings.groq_default_model
        enc_field = "groq_api_key_encrypted"

    api_key = ""
    if payload is not None and payload.api_key:
        api_key = payload.api_key.strip()
        if payload.model:
            model = payload.model.strip()
    else:
        encrypted = current_user.get(enc_field) or ""
        if encrypted:
            api_key = decrypt_secret(encrypted, settings)

    if not api_key:
        return LlmKeyVerifyResponse(
            provider=provider,
            valid=False,
            message=f"No {provider.title()} API key found.",
            model=model,
        )

    valid, message = await verify_llm_api_key(provider, api_key, model, settings)
    return LlmKeyVerifyResponse(provider=provider, valid=valid, message=message, model=model)


@router.put("/groq-key", response_model=UserProfile)
async def update_groq_key(
    payload: GroqKeyUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserProfile:
    """Backward-compatible route for saving a Groq API key."""
    return await update_llm_key(
        LlmKeyUpdateRequest(
            provider="groq",
            api_key=payload.api_key,
            model=payload.model,
            verify_with_provider=payload.verify_with_groq,
        ),
        current_user=current_user,
        settings=settings,
    )


@router.post("/groq-key/verify", response_model=GroqKeyVerifyResponse)
async def test_saved_or_provided_groq_key(
    payload: GroqKeyUpdateRequest | None = None,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> GroqKeyVerifyResponse:
    """Verify either the provided Groq API key or the user's stored key."""
    model = current_user.get("groq_model") or settings.groq_default_model
    api_key = ""
    if payload is not None and payload.api_key:
        api_key = payload.api_key.strip()
        if payload.model:
            model = payload.model.strip()
    else:
        encrypted = (
            current_user.get("groq_api_key_encrypted")
            or current_user.get("grok_api_key_encrypted")
            or ""
        )
        if encrypted:
            api_key = decrypt_secret(encrypted, settings)

    if not api_key:
        return GroqKeyVerifyResponse(
            valid=False,
            message="No Groq API key found. Please enter your Groq key (gsk_...).",
            model=model,
        )

    valid, message = await verify_groq_api_key(api_key, model, settings)
    return GroqKeyVerifyResponse(valid=valid, message=message, model=model)


@router.get("/preferences", response_model=UserPreferences)
async def get_preferences(
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserPreferences:
    """Fetch user personalization & assistant preferences from MongoDB."""
    doc = await mongo_manager.collection("preferences").find_one(
        {"user_id": current_user["user_id"]}
    )
    if not doc:
        return UserPreferences(
            groq_model=settings.groq_default_model,
            gemini_model=settings.gemini_default_model,
            kaggle_base_url=settings.kaggle_base_url,
            kaggle_model=settings.kaggle_default_model,
        )
    cleaned = {k: v for k, v in doc.items() if k in UserPreferences.model_fields}
    cleaned["gemini_model"] = resolve_gemini_model(cleaned.get("gemini_model"), settings)
    return UserPreferences(**cleaned)


@router.put("/preferences", response_model=UserPreferences)
async def update_preferences(
    payload: PreferencesUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> UserPreferences:
    """Update personalization and assistant settings in MongoDB."""
    user_id = current_user["user_id"]
    now = datetime.now(timezone.utc)
    updates = {k: v for k, v in payload.model_dump(exclude_none=True).items()}
    updates["updated_at"] = now

    await mongo_manager.collection("preferences").update_one(
        {"user_id": user_id},
        {"$set": updates},
        upsert=True,
    )

    user_mirror: dict[str, Any] = {"updated_at": now}
    for field in (
        "hybrid_mode",
        "assistant_enabled",
        "llm_provider",
        "groq_model",
        "gemini_model",
        "kaggle_base_url",
        "kaggle_model",
        "local_gemma_model",
        "noise_environment",
    ):
        if field in updates:
            user_mirror[field] = updates[field]
    await mongo_manager.collection("users").update_one(
        {"user_id": user_id},
        {"$set": user_mirror},
    )

    doc = await mongo_manager.collection("preferences").find_one({"user_id": user_id}) or {}
    return UserPreferences(
        **{
            k: v
            for k, v in doc.items()
            if k in UserPreferences.model_fields
        }
    )

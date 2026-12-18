"""UI Tree Agent planning, verification, audio transcription, and task log routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.db.mongo import mongo_manager
from app.models.schemas import (
    AgentAction,
    AgentStepRequest,
    AgentVerifyRequest,
    AgentVerifyResponse,
    PermittedAppItem,
    TaskLogEntry,
    TaskMemoryEntry,
    TaskMemoryRecordRequest,
    TranscribeResponse,
)
from app.services.groq_agent import (
    plan_next_agent_step,
    resolve_gemini_model,
    transcribe_audio_with_gemini,
    transcribe_audio_with_groq,
    verify_task_completion,
)
from app.services.memory import clear_task_memory, get_task_memory, record_task_memory
from app.services.security import decrypt_secret, get_current_user

router = APIRouter(prefix="/agent", tags=["UI Tree Agent"])


def _resolve_groq_model(current_user: dict[str, Any], settings: Settings) -> str:
    model = (current_user.get("groq_model") or "").strip()
    if not model or model == "llama-3.3-70b-versatile":
        return settings.groq_default_model
    return model


def _decrypt_user_keys(
    current_user: dict[str, Any],
    settings: Settings,
) -> tuple[str, str, str]:
    provider = current_user.get("llm_provider") or "groq"
    groq_enc = (
        current_user.get("groq_api_key_encrypted")
        or current_user.get("grok_api_key_encrypted")
        or ""
    )
    gemini_enc = current_user.get("gemini_api_key_encrypted") or ""
    groq_key = decrypt_secret(groq_enc, settings) if groq_enc else ""
    gemini_key = decrypt_secret(gemini_enc, settings) if gemini_enc else ""
    if provider == "gemma_local":
        # Cloud escalation falls back to user's configured Groq or Gemini cloud key
        provider = "groq" if groq_key else ("gemini" if gemini_key else "groq")
    return provider, groq_key, gemini_key


@router.post("/step", response_model=AgentAction)
async def agent_step(
    payload: AgentStepRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> AgentAction:
    """Analyze the current Android UI Tree and decide the next action or fast-path answer."""
    user_id = current_user["user_id"]
    provider, groq_key, gemini_key = _decrypt_user_keys(current_user, settings)
    groq_model = _resolve_groq_model(current_user, settings)
    gemini_model = resolve_gemini_model(current_user.get("gemini_model"), settings)
    kaggle_base_url = (current_user.get("kaggle_base_url") or settings.kaggle_base_url) if provider == "kaggle" else ""
    kaggle_model = (current_user.get("kaggle_model") or settings.kaggle_default_model) if provider == "kaggle" else ""

    perm_doc = await mongo_manager.collection("permissions").find_one({"user_id": user_id})
    allowed_apps = (
        [PermittedAppItem(**a) for a in perm_doc.get("apps", [])]
        if perm_doc
        else []
    )
    pref_doc = await mongo_manager.collection("preferences").find_one({"user_id": user_id}) or {}
    task_memory = await get_task_memory(user_id)

    try:
        action = await plan_next_agent_step(
            request=payload,
            groq_api_key=groq_key,
            groq_model=groq_model,
            allowed_apps=allowed_apps,
            preferences=pref_doc,
            settings=settings,
            provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            kaggle_base_url=kaggle_base_url,
            kaggle_model=kaggle_model,
            task_memory=task_memory,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    if action.action in {"done", "fail"} or (
        action.action == "open_app" and action.source == "local_fast_path"
    ):
        if action.action in {"done", "open_app"}:
            await record_task_memory(
                user_id=user_id,
                command=payload.command,
                summary=action.spoken_response or action.action,
                app_package=action.package_name or payload.current_package,
            )
        await mongo_manager.collection("task_logs").insert_one(
            {
                "user_id": user_id,
                "task_id": payload.task_id,
                "command": payload.command,
                "status": "failed" if action.action == "fail" else "completed",
                "steps_count": len(payload.history) + 1,
                "spoken_response": action.spoken_response,
                "source": action.source,
                "created_at": datetime.now(timezone.utc),
            }
        )

    return action


@router.post("/verify", response_model=AgentVerifyResponse)
async def verify_step(
    payload: AgentVerifyRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> AgentVerifyResponse:
    """Verify whether the task succeeded based on the updated UI Tree."""
    provider, groq_key, gemini_key = _decrypt_user_keys(current_user, settings)
    groq_model = _resolve_groq_model(current_user, settings)
    gemini_model = resolve_gemini_model(current_user.get("gemini_model"), settings)
    kaggle_base_url = (current_user.get("kaggle_base_url") or settings.kaggle_base_url) if provider == "kaggle" else ""
    kaggle_model = (current_user.get("kaggle_model") or settings.kaggle_default_model) if provider == "kaggle" else ""

    try:
        return await verify_task_completion(
            request=payload,
            groq_api_key=groq_key,
            groq_model=groq_model,
            settings=settings,
            provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=gemini_model,
            kaggle_base_url=kaggle_base_url,
            kaggle_model=kaggle_model,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_voice(
    file: UploadFile = File(...),
    current_user: dict[str, Any] = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> TranscribeResponse:
    """Transcribe a voice WAV segment using Groq Whisper or Gemini audio."""
    provider, groq_key, gemini_key = _decrypt_user_keys(current_user, settings)
    gemini_model = resolve_gemini_model(current_user.get("gemini_model"), settings)

    if not groq_key and not gemini_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Groq or Gemini API key is required for voice transcription. Add it in Settings.",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        return TranscribeResponse(text="")

    try:
        # Prefer Groq Whisper when a Groq key is configured (ultra-low latency), else Gemini audio
        if (provider == "groq" and groq_key) or (groq_key and not gemini_key):
            text = await transcribe_audio_with_groq(
                audio_bytes=audio_bytes,
                filename=file.filename or "speech.wav",
                api_key=groq_key,
                settings=settings,
            )
        else:
            text = await transcribe_audio_with_gemini(
                audio_bytes=audio_bytes,
                api_key=gemini_key,
                model=gemini_model,
                settings=settings,
            )
        return TranscribeResponse(text=text)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.get("/memory", response_model=list[TaskMemoryEntry])
async def read_memory(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[TaskMemoryEntry]:
    """Return the rolling 5-task episodic memory for the current user."""
    entries = await get_task_memory(current_user["user_id"])
    return [TaskMemoryEntry(**e) for e in entries]


@router.post("/memory", response_model=list[TaskMemoryEntry])
async def append_memory(
    payload: TaskMemoryRecordRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[TaskMemoryEntry]:
    """Record an on-device fast-path task summary into rolling 5-task memory."""
    entries = await record_task_memory(
        user_id=current_user["user_id"],
        command=payload.command,
        summary=payload.summary,
        app_package=payload.app_package,
    )
    return [TaskMemoryEntry(**e) for e in entries]


@router.delete("/memory")
async def wipe_memory(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, str]:
    """Clear the rolling task memory for the current user."""
    await clear_task_memory(current_user["user_id"])
    return {"status": "cleared"}


@router.get("/history", response_model=list[TaskLogEntry])
async def get_task_history(
    limit: int = 20,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[TaskLogEntry]:
    """Return recent voice automation logs for the current user."""
    clamped = max(1, min(limit, 100))
    docs = (
        await mongo_manager.collection("task_logs")
        .find({"user_id": current_user["user_id"]})
        .sort("created_at", -1)
        .limit(clamped)
        .to_list(length=clamped)
    )
    return [
        TaskLogEntry(
            task_id=d["task_id"],
            command=d["command"],
            status=d["status"],
            steps_count=d.get("steps_count", 1),
            spoken_response=d.get("spoken_response", ""),
            source=d.get("source", "groq_cloud"),
            created_at=d["created_at"],
        )
        for d in docs
    ]

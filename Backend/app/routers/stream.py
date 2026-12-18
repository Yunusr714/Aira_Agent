"""WebSocket full-duplex streaming conversation route (Phase 3)."""

from __future__ import annotations

import asyncio
import json
import re
import struct
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from app.config import Settings, get_settings
from app.db.mongo import mongo_manager
from app.models.schemas import AgentStepRequest, PermittedAppItem
from app.routers.agent import _decrypt_user_keys, _resolve_groq_model
from app.services.groq_agent import (
    plan_next_agent_step,
    resolve_gemini_model,
    transcribe_audio_with_gemini,
    transcribe_audio_with_groq,
)
from app.services.memory import get_task_memory, record_task_memory
from app.services.security import decode_access_token

router = APIRouter(prefix="/agent", tags=["Streaming Conversation"])

_SAMPLE_RATE = 16000
_PARTIAL_MIN_BYTES = 16000 * 2  # ~1.0s of 16 kHz mono PCM before partial ASR trigger
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _wrap_pcm_as_wav(pcm_bytes: bytes, sample_rate: int = _SAMPLE_RATE) -> bytes:
    data_len = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_len,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_len,
    )
    return header + pcm_bytes


def split_speech_clauses(text: str) -> list[str]:
    """Split a spoken response into short natural clauses for low-latency streaming TTS."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


async def _authenticate_ws(websocket: WebSocket, settings: Settings) -> Optional[dict[str, Any]]:
    token = websocket.query_params.get("token", "").strip()
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
    if not token:
        return None
    try:
        payload = decode_access_token(token, settings)
        user_id = payload.get("sub")
        if not user_id:
            return None
        return await mongo_manager.collection("users").find_one({"user_id": user_id})
    except Exception:
        return None


@router.websocket("/ws/converse")
async def websocket_converse(websocket: WebSocket) -> None:
    """Bidirectional WebSocket for streaming PCM audio -> partial ASR -> clause TTS + actions."""
    settings = get_settings()
    user = await _authenticate_ws(websocket, settings)
    if user is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    pcm_buffer = bytearray()
    last_partial_len = 0
    partial_task: Optional[asyncio.Task[None]] = None
    cancelled = False

    async def transcribe_buf(raw_pcm: bytes) -> str:
        if len(raw_pcm) < 4000:
            return ""
        provider, groq_key, gemini_key = _decrypt_user_keys(user, settings)
        gemini_model = resolve_gemini_model(user.get("gemini_model"), settings)
        wav = _wrap_pcm_as_wav(raw_pcm)
        if (provider == "groq" and groq_key) or (groq_key and not gemini_key):
            return await transcribe_audio_with_groq(wav, "stream.wav", groq_key, settings)
        if gemini_key:
            return await transcribe_audio_with_gemini(wav, gemini_key, gemini_model, settings)
        return ""

    async def emit_partial(snapshot: bytes) -> None:
        nonlocal cancelled
        try:
            text = await transcribe_buf(snapshot)
            if text and not cancelled:
                await websocket.send_json({"type": "asr_partial", "text": text})
        except Exception:
            pass

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes"):
                pcm_buffer.extend(msg["bytes"])
                if (len(pcm_buffer) - last_partial_len) >= _PARTIAL_MIN_BYTES and (
                    partial_task is None or partial_task.done()
                ):
                    last_partial_len = len(pcm_buffer)
                    partial_task = asyncio.create_task(emit_partial(bytes(pcm_buffer)))
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue
            try:
                evt = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            evt_type = evt.get("type", "")
            if evt_type in {"barge_in", "cancel"}:
                cancelled = True
                if partial_task and not partial_task.done():
                    partial_task.cancel()
                pcm_buffer.clear()
                last_partial_len = 0
                await websocket.send_json({"type": "barge_in_ack"})
            elif evt_type == "audio_start":
                cancelled = False
                if partial_task and not partial_task.done():
                    partial_task.cancel()
                pcm_buffer.clear()
                last_partial_len = 0
            elif evt_type == "audio_end":
                if partial_task and not partial_task.done():
                    partial_task.cancel()
                snapshot = bytes(pcm_buffer)
                pcm_buffer.clear()
                last_partial_len = 0
                if not snapshot or cancelled:
                    continue
                try:
                    final_text = await transcribe_buf(snapshot)
                except RuntimeError as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
                    continue
                await websocket.send_json({"type": "asr_final", "text": final_text})

                if evt.get("plan") and final_text.strip() and not cancelled:
                    step_req = AgentStepRequest(
                        task_id=str(evt.get("task_id") or "ws-turn"),
                        command=final_text,
                        current_package=str(evt.get("current_package") or ""),
                    )
                    await _run_and_stream_plan(websocket, user, step_req, settings)
            elif evt_type == "plan_turn":
                cancelled = False
                step_req = AgentStepRequest(**evt["payload"])
                await _run_and_stream_plan(websocket, user, step_req, settings)
    except WebSocketDisconnect:
        pass
    finally:
        if partial_task and not partial_task.done():
            partial_task.cancel()


async def _run_and_stream_plan(
    websocket: WebSocket,
    current_user: dict[str, Any],
    payload: AgentStepRequest,
    settings: Settings,
) -> None:
    user_id = current_user["user_id"]
    provider, groq_key, gemini_key = _decrypt_user_keys(current_user, settings)
    # Cloud escalation fallback if user had local gemma selected
    if provider == "gemma_local":
        provider = "groq" if groq_key else ("gemini" if gemini_key else "groq")
    groq_model = _resolve_groq_model(current_user, settings)
    gemini_model = resolve_gemini_model(current_user.get("gemini_model"), settings)
    kaggle_base_url = (current_user.get("kaggle_base_url") or settings.kaggle_base_url) if provider == "kaggle" else ""
    kaggle_model = (current_user.get("kaggle_model") or settings.kaggle_default_model) if provider == "kaggle" else ""

    perm_doc = await mongo_manager.collection("permissions").find_one({"user_id": user_id})
    allowed_apps = (
        [PermittedAppItem(**a) for a in perm_doc.get("apps", [])] if perm_doc else []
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
        await websocket.send_json({"type": "error", "detail": str(exc)})
        return

    if action.spoken_response:
        for clause in split_speech_clauses(action.spoken_response):
            await websocket.send_json({"type": "tts_chunk", "text": clause})

    if action.action in {"done", "open_app"}:
        await record_task_memory(
            user_id=user_id,
            command=payload.command,
            summary=action.spoken_response or action.action,
            app_package=action.package_name or payload.current_package,
        )

    await websocket.send_json({"type": "action", "payload": action.model_dump()})

"""Hybrid AI agent: on-device/fast-path classifier + Groq UI Tree planner & verifier."""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import datetime
from typing import Any, Optional

import httpx

from app.config import Settings
from app.models.schemas import (
    AgentAction,
    AgentStepRequest,
    AgentVerifyRequest,
    AgentVerifyResponse,
    PermittedAppItem,
    UiTreeNode,
)
from app.services.memory import format_memory_for_prompt
from app.services.ui_tree import format_ui_tree_for_llm

logger = logging.getLogger(__name__)

_SYSTEM_ALLOWED_PACKAGES = {
    "com.android.systemui",
    "com.google.android.apps.nexuslauncher",
    "com.android.launcher",
    "com.android.launcher3",
    "com.sec.android.app.launcher",
    "com.miui.home",
    "com.aira.agent",
}

_SENSITIVE_ACTION_PATTERNS = re.compile(
    r"\b(pay|payment|upi|transfer|checkout|place order|confirm booking|book ticket|send money|delete|remove account)\b",
    re.IGNORECASE,
)

_SEND_BUTTON_PATTERNS = re.compile(
    r"\b(send|pay|confirm|book|place order|submit payment|transfer)\b",
    re.IGNORECASE,
)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def try_fast_path(
    request: AgentStepRequest,
    allowed_apps: list[PermittedAppItem],
) -> Optional[AgentAction]:
    """Handle simple assistant queries and direct commands without a cloud LLM call."""
    cmd = _normalize_text(request.command)
    cmd = re.sub(r"^(hey|hi|ok)\s+aira[,:\s]*", "", cmd).strip()

    if any(p in cmd for p in ("what's the time", "what is the time", "tell me the time", "current time")):
        now = _parse_device_time(request.device_time_iso)
        formatted = now.strftime("%I:%M %p").lstrip("0")
        return AgentAction(
            action="done",
            spoken_response=f"It is {formatted}.",
            reasoning="Handled locally via time fast-path.",
            verification_status="verified",
            source="local_fast_path",
        )

    if any(p in cmd for p in ("what's the date", "what is the date", "today's date", "what day is it")):
        now = _parse_device_time(request.device_time_iso)
        formatted = now.strftime("%A, %B %d, %Y")
        return AgentAction(
            action="done",
            spoken_response=f"Today is {formatted}.",
            reasoning="Handled locally via date fast-path.",
            verification_status="verified",
            source="local_fast_path",
        )

    if cmd in {"go back", "back", "navigate back"}:
        return AgentAction(
            action="back",
            spoken_response="Going back.",
            reasoning="Direct navigation command.",
            verification_status="in_progress",
            source="local_fast_path",
        )

    if cmd in {"go home", "home", "home screen", "go to home screen"}:
        return AgentAction(
            action="home",
            spoken_response="Going to the home screen.",
            reasoning="Direct home command.",
            verification_status="verified",
            source="local_fast_path",
        )

    if cmd in {"scroll down", "swipe down"}:
        return AgentAction(
            action="scroll",
            direction="down",
            spoken_response="Scrolling down.",
            reasoning="Direct scroll command.",
            source="local_fast_path",
        )

    if cmd in {"scroll up", "swipe up"}:
        return AgentAction(
            action="scroll",
            direction="up",
            spoken_response="Scrolling up.",
            reasoning="Direct scroll command.",
            source="local_fast_path",
        )

    open_match = re.match(r"^(?:open|launch|start)\s+([a-z0-9 ._-]+)$", cmd)
    if (
        open_match
        and " and " not in cmd
        and " then " not in cmd
        and not request.history
    ):
        target_name = open_match.group(1).strip()
        matched_app = _find_app_by_name(target_name, allowed_apps)
        if matched_app is not None:
            if not matched_app.allowed:
                return AgentAction(
                    action="fail",
                    spoken_response=(
                        f"{matched_app.app_name} is not permitted. "
                        "Please enable it in the Permissions screen."
                    ),
                    reasoning="Blocked because user revoked permission for this app.",
                    verification_status="blocked",
                    source="safety_guard",
                )
            if request.current_package != matched_app.package_name:
                return AgentAction(
                    action="open_app",
                    package_name=matched_app.package_name,
                    spoken_response=f"Opening {matched_app.app_name}.",
                    reasoning="Launch permitted app first so next step observes its live UI Tree.",
                    continue_conversation=True,
                    verification_status="in_progress",
                    source="local_fast_path",
                )

    return None


def _parse_device_time(iso_str: Optional[str]) -> datetime:
    if iso_str:
        try:
            return datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.now()


def _find_app_by_name(
    query: str,
    apps: list[PermittedAppItem],
) -> Optional[PermittedAppItem]:
    q = _normalize_text(query)
    for app in apps:
        if _normalize_text(app.app_name) == q:
            return app
    for app in apps:
        if q in _normalize_text(app.app_name):
            return app
    return None


def _select_prompt_apps(
    allowed_apps: list[PermittedAppItem],
    command: str,
    current_package: str,
    limit: int = 28,
) -> list[PermittedAppItem]:
    """Keep the system prompt concise when 50-100+ apps are permitted."""
    permitted = [a for a in allowed_apps if a.allowed]
    if len(permitted) <= limit:
        return permitted

    cmd_words = [w for w in re.findall(r"[a-z0-9]+", command.lower()) if len(w) >= 3]
    core_keywords = {
        "whatsapp",
        "youtube",
        "confirmtkt",
        "maps",
        "chrome",
        "gmail",
        "messages",
        "phone",
        "contacts",
        "settings",
        "browser",
        "calendar",
        "camera",
        "paytm",
        "gpay",
        "phonepe",
        "uber",
        "ola",
        "zomato",
        "swiggy",
    }

    priority: list[PermittedAppItem] = []
    rest: list[PermittedAppItem] = []
    for app in permitted:
        name_l = app.app_name.lower()
        pkg_l = app.package_name.lower()
        matches_cmd = any(w in name_l or w in pkg_l for w in cmd_words)
        is_fg = bool(current_package and app.package_name == current_package)
        is_core = any(k in name_l or k in pkg_l for k in core_keywords)
        if matches_cmd or is_fg or is_core:
            priority.append(app)
        else:
            rest.append(app)
    return (priority + rest)[:limit]


def _build_agent_system_prompt(
    allowed_apps: list[PermittedAppItem],
    preferences: dict[str, Any],
    command: str = "",
    current_package: str = "",
    task_memory: Optional[list[dict[str, Any]]] = None,
) -> str:
    selected_permitted = _select_prompt_apps(allowed_apps, command, current_package, limit=20)
    permitted_csv = (
        ", ".join(f"{a.app_name}:{a.package_name}" for a in selected_permitted)
        if selected_permitted
        else "(none)"
    )
    denied_names = [a.app_name for a in allowed_apps if not a.allowed]
    denied_csv = ", ".join(denied_names[:12]) if denied_names else "(none)"

    fav_video = preferences.get("favorite_youtube_video") or ""
    pref_msg = preferences.get("preferred_messaging_app") or "com.whatsapp"
    memory_block = format_memory_for_prompt(task_memory or [])

    return (
        "You are AIRA, a Siri-like Onscreen-Aware 2-way voice assistant and Android System Orchestrator.\n"
        "RULES:\n"
        "1. ONSCREEN AWARENESS & NATURAL 2-WAY VOICE: Always inspect CURRENT_PKG and UI_TREE before speaking. "
        "Keep 'spoken_response' warm, concise, and helpful (<=22 words). When action='done', reference real items/fields visible on screen "
        "(e.g. routes, contacts, videos, search bars) and suggest a natural next step with continue_conversation=true when follow-up makes sense.\n"
        "2. MEMORY & CONTEXT: Use RECENT MEMORY and CHAT to resolve references ('it', 'there', 'that', 'again', 'send it').\n"
        "3. GENERAL CHAT & Q&A -> action='done', continue_conversation=true.\n"
        "4. ANDROID APP TOOLBOX & UI ACTIONS (PERMITTED apps only):\n"
        "   - Prefer 1-step 'open_uri' (with permitted package_name + URI in text_input) for direct intents when clean: "
        "Maps search 'geo:0,0?q=...' / nav 'google.navigation:q=...', YouTube search 'https://www.youtube.com/results?search_query=...', "
        "WhatsApp draft 'https://api.whatsapp.com/send?text=...', web URL 'https://...', or dial 'tel:...'.\n"
        "   - Never return open_app if CURRENT_PKG already matches the target app. Use exact [id] from UI_TREE and set submit=true on search/form text entry when needed.\n"
        "5. SELF-HEALING: If STEPS shows 'screen_unchanged' or 'failed_or_offscreen', NEVER repeat the same node id; pick another node, scroll to reveal controls, try open_uri, or ask the user naturally (action='done', continue_conversation=true).\n"
        "6. SAFETY: Before sending messages, placing calls ('tel:'), payments, bookings, or deletes -> action='confirm_required', requires_confirmation=true.\n"
        "7. Output ONLY valid JSON:\n"
        '{"action":"tap|type|scroll|open_app|open_uri|back|home|wait|speak|confirm_required|done|fail",'
        '"target_id":int|null,"text_input":str|null,"package_name":str|null,"direction":"up|down|left|right"|null,'
        '"submit":bool,"spoken_response":str,"reasoning":str,"requires_confirmation":bool,'
        '"confirmation_prompt":str,"continue_conversation":bool,"verification_status":"in_progress|verified|needs_retry|blocked|failed"}\n'
        f"PERMITTED: {permitted_csv}\n"
        f"BLOCKED: {denied_csv}\n"
        f"PREFS: msg={pref_msg}; fav_yt={fav_video or 'unset'}\n"
        f"RECENT MEMORY (up to 5 tasks):\n{memory_block}"
    )


def _apply_safety_and_permission_guards(
    action: AgentAction,
    request: AgentStepRequest,
    allowed_apps: list[PermittedAppItem],
    confirm_sensitive: bool,
) -> AgentAction:
    """Enforce app allowlist and sensitive-action confirmation regardless of LLM output."""
    allowed_pkgs = {a.package_name for a in allowed_apps if a.allowed}

    if action.action in {"open_app", "open_uri"} and action.package_name:
        if (
            allowed_apps
            and action.package_name not in allowed_pkgs
            and action.package_name not in _SYSTEM_ALLOWED_PACKAGES
        ):
            return AgentAction(
                action="fail",
                spoken_response=(
                    f"Permission denied for {action.package_name}. "
                    "Please allow this app in AIRA's Permissions screen."
                ),
                reasoning="Blocked by app permission allowlist guard.",
                verification_status="blocked",
                source="safety_guard",
            )

    if action.action == "open_uri":
        uri_val = (action.text_input or "").strip()
        if not re.match(r"^(https?://|geo:|google\.navigation:|tel:|mailto:|aira://)", uri_val, re.IGNORECASE):
            return AgentAction(
                action="fail",
                spoken_response="That link format is not supported for safety.",
                reasoning=f"Blocked unsupported URI scheme: {uri_val[:60]}",
                verification_status="blocked",
                source="safety_guard",
            )
        if confirm_sensitive and not request.confirmed and uri_val.lower().startswith("tel:"):
            prompt = action.confirmation_prompt or f"Should I open the dialer for {uri_val[4:]}?"
            return AgentAction(
                action="confirm_required",
                target_id=action.target_id,
                text_input=action.text_input,
                package_name=action.package_name,
                spoken_response=prompt,
                reasoning="Dialer intent requires explicit user confirmation.",
                requires_confirmation=True,
                confirmation_prompt=prompt,
                verification_status="in_progress",
                source="safety_guard",
            )

    if action.action in {"tap", "type", "scroll"} and allowed_apps:
        fg = request.current_package
        if fg and fg not in allowed_pkgs and fg not in _SYSTEM_ALLOWED_PACKAGES:
            return AgentAction(
                action="fail",
                spoken_response=(
                    "The current app is not in your permitted apps list. "
                    "Please enable it in the Permissions screen."
                ),
                reasoning=f"Foreground package {fg} is not permitted.",
                verification_status="blocked",
                source="safety_guard",
            )

    if confirm_sensitive and not request.confirmed:
        target_node: Optional[UiTreeNode] = None
        if action.target_id is not None:
            for n in request.ui_tree:
                if n.id == action.target_id:
                    target_node = n
                    break

        target_label = (
            f"{target_node.text} {target_node.desc} {target_node.res_id}"
            if target_node
            else ""
        )
        is_sensitive_tap = action.action == "tap" and bool(
            _SEND_BUTTON_PATTERNS.search(target_label)
        )
        is_sensitive_intent = bool(
            _SENSITIVE_ACTION_PATTERNS.search(request.command)
            and action.action in {"tap", "type"}
            and _SEND_BUTTON_PATTERNS.search(target_label)
        )

        if action.requires_confirmation or is_sensitive_tap or is_sensitive_intent:
            prompt = (
                action.confirmation_prompt
                or f"Should I proceed with: {request.command}?"
            )
            return AgentAction(
                action="confirm_required",
                target_id=action.target_id,
                text_input=action.text_input,
                package_name=action.package_name,
                spoken_response=prompt,
                reasoning="Sensitive operation requires explicit user confirmation.",
                requires_confirmation=True,
                confirmation_prompt=prompt,
                verification_status="in_progress",
                source="safety_guard",
            )

    return action


async def plan_next_agent_step(
    request: AgentStepRequest,
    groq_api_key: Optional[str],
    groq_model: str,
    allowed_apps: list[PermittedAppItem],
    preferences: dict[str, Any],
    settings: Settings,
    provider: str = "groq",
    gemini_api_key: Optional[str] = None,
    gemini_model: str = "",
    kaggle_base_url: str = "",
    kaggle_model: str = "",
    task_memory: Optional[list[dict[str, Any]]] = None,
) -> AgentAction:
    """Decide the next UI action using Hybrid AI (local fast-path -> Groq, Gemini, or Kaggle LLM)."""
    merged_apps = allowed_apps or request.installed_apps
    hybrid_enabled = bool(preferences.get("hybrid_mode", True))
    confirm_sensitive = bool(preferences.get("confirm_sensitive_actions", True))

    if hybrid_enabled:
        fast_action = try_fast_path(request, merged_apps)
        if fast_action is not None:
            return fast_action

    active_provider = provider if provider in {"groq", "gemini", "kaggle"} else "groq"
    resolved_kaggle_url = (
        (kaggle_base_url or settings.kaggle_base_url).strip().rstrip("/")
        if active_provider == "kaggle"
        else ""
    )

    if active_provider == "gemini" and not gemini_api_key:
        return AgentAction(
            action="fail",
            spoken_response="Your Gemini API key is not configured. Please add it in Settings.",
            reasoning="Missing user Gemini API key.",
            verification_status="blocked",
            source="safety_guard",
        )
    if active_provider == "groq" and not groq_api_key:
        return AgentAction(
            action="fail",
            spoken_response="Your Groq API key is not configured. Please add it in Settings.",
            reasoning="Missing user Groq API key.",
            verification_status="blocked",
            source="safety_guard",
        )
    if active_provider == "kaggle" and not resolved_kaggle_url:
        return AgentAction(
            action="fail",
            spoken_response="Your Kaggle Qwen URL is not configured. Please set it in Settings.",
            reasoning="Missing Kaggle endpoint URL.",
            verification_status="blocked",
            source="safety_guard",
        )

    system_prompt = _build_agent_system_prompt(
        merged_apps,
        preferences,
        command=request.command,
        current_package=request.current_package,
        task_memory=task_memory,
    )
    ui_tree_text = format_ui_tree_for_llm(request.ui_tree)
    compact_history = [
        {
            "s": h.step,
            "a": h.action,
            **({"id": h.target_id} if h.target_id is not None else {}),
            **({"txt": h.text_input} if h.text_input else {}),
            **({"pkg": h.package_name} if h.package_name else {}),
            "res": h.result,
        }
        for h in request.history[-10:]
    ]
    history_text = json.dumps(compact_history, separators=(",", ":"))

    repeat_warning = ""
    if len(request.history) >= 2:
        a1, a2 = request.history[-1], request.history[-2]
        if a1.action == a2.action and a1.target_id == a2.target_id and a1.text_input == a2.text_input:
            repeat_warning = (
                "\nWARN: Repeated same action twice. Return action='done' if finished, or pick a different node.\n"
            )

    convo_text = (
        json.dumps([c.model_dump() for c in request.conversation_history[-4:]], separators=(",", ":"))
        if request.conversation_history
        else "[]"
    )

    user_prompt = (
        f"CMD: {request.command}\n"
        f"CONFIRMED: {str(request.confirmed).lower()}\n"
        f"CHAT: {convo_text}\n"
        f"CURRENT_PKG: {request.current_package or 'none'}\n"
        f"STEPS: {history_text}"
        f"{repeat_warning}\n"
        f"UI_TREE:\n{ui_tree_text}"
    )

    if active_provider == "gemini":
        raw_content = await _call_gemini_chat(
            api_key=gemini_api_key or "",
            model=gemini_model or settings.gemini_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
        source_tag = "gemini_cloud"
    elif active_provider == "kaggle":
        raw_content = await _call_kaggle_chat(
            base_url=resolved_kaggle_url,
            model=kaggle_model or settings.kaggle_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
        source_tag = "kaggle_cloud"
    else:
        raw_content = await _call_groq_chat(
            api_key=groq_api_key or "",
            model=groq_model or settings.groq_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
        source_tag = "groq_cloud"

    parsed = _parse_agent_json(raw_content)
    parsed.source = source_tag  # type: ignore[assignment]
    return _apply_safety_and_permission_guards(
        action=parsed,
        request=request,
        allowed_apps=merged_apps,
        confirm_sensitive=confirm_sensitive,
    )


async def verify_task_completion(
    request: AgentVerifyRequest,
    groq_api_key: Optional[str],
    groq_model: str,
    settings: Settings,
    provider: str = "groq",
    gemini_api_key: Optional[str] = None,
    gemini_model: str = "",
    kaggle_base_url: str = "",
    kaggle_model: str = "",
) -> AgentVerifyResponse:
    """Observe the latest UI Tree and verify whether the requested task succeeded."""
    active_provider = provider if provider in {"groq", "gemini", "kaggle"} else "groq"
    resolved_kaggle_url = (
        (kaggle_base_url or settings.kaggle_base_url).strip().rstrip("/")
        if active_provider == "kaggle"
        else ""
    )

    if (active_provider == "gemini" and not gemini_api_key) or (
        active_provider == "groq" and not groq_api_key
    ) or (active_provider == "kaggle" and not resolved_kaggle_url):
        return AgentVerifyResponse(
            completed=False,
            confidence=0.0,
            explanation=f"{active_provider.title()} configuration is missing.",
            spoken_summary=f"Unable to verify without {active_provider.title()} configured.",
        )

    ui_tree_text = format_ui_tree_for_llm(request.ui_tree)
    system_prompt = (
        "You verify whether an Android UI automation task succeeded by inspecting the live UI Tree. "
        'Reply ONLY with JSON: {"completed": bool, "confidence": float, '
        '"explanation": string, "spoken_summary": string}.'
    )
    user_prompt = (
        f"ORIGINAL COMMAND: {request.command}\n"
        f"EXPECTED OUTCOME: {request.expected_outcome}\n"
        f"CURRENT PACKAGE: {request.current_package}\n"
        f"UI TREE:\n{ui_tree_text}"
    )

    if active_provider == "gemini":
        raw = await _call_gemini_chat(
            api_key=gemini_api_key or "",
            model=gemini_model or settings.gemini_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
    elif active_provider == "kaggle":
        raw = await _call_kaggle_chat(
            base_url=resolved_kaggle_url,
            model=kaggle_model or settings.kaggle_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
    else:
        raw = await _call_groq_chat(
            api_key=groq_api_key or "",
            model=groq_model or settings.groq_default_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            settings=settings,
        )
    data = _extract_json_dict(raw)
    return AgentVerifyResponse(
        completed=bool(data.get("completed", False)),
        confidence=float(data.get("confidence", 0.5)),
        explanation=str(data.get("explanation", "Verification completed.")),
        spoken_summary=str(data.get("spoken_summary", "Task checked.")),
    )


async def verify_kaggle_endpoint(
    base_url: str,
    model: str,
) -> tuple[bool, str]:
    """Validate that the Kaggle Ollama/OpenAI endpoint is online."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        return False, "Kaggle URL must start with https:// or http://"
    url = f"{cleaned}/models"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers={"ngrok-skip-browser-warning": "true"})
        if resp.status_code == 200:
            return True, f"Kaggle LLM endpoint is online ({model})."
        if resp.status_code == 404 and ("ngrok" in resp.text.lower() or "<html" in resp.text.lower()):
            return (
                False,
                "Kaggle ngrok tunnel is offline. Re-run ngrok in Kaggle and paste the new URL.",
            )
        return False, f"Kaggle endpoint returned status {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return False, f"Failed to reach Kaggle endpoint: {exc}"


async def verify_gemini_api_key(
    api_key: str,
    model: str,
    settings: Settings,
) -> tuple[bool, str]:
    """Validate a Google Gemini API key against Gemini's /models endpoint."""
    url = f"{settings.gemini_base_url.rstrip('/')}/models"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params={"key": api_key})
        if resp.status_code == 200:
            return True, f"Gemini API key verified successfully ({model})."
        return False, f"Gemini returned status {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return False, f"Failed to reach Gemini API: {exc}"


async def verify_llm_api_key(
    provider: str,
    api_key: str,
    model: str,
    settings: Settings,
    base_url: str = "",
) -> tuple[bool, str]:
    """Validate an API key or endpoint URL for the selected LLM provider."""
    if provider == "gemini":
        return await verify_gemini_api_key(api_key, model, settings)
    if provider == "kaggle":
        return await verify_kaggle_endpoint(base_url or settings.kaggle_base_url, model)
    return await verify_groq_api_key(api_key, model, settings)


async def verify_groq_api_key(
    api_key: str,
    model: str,
    settings: Settings,
) -> tuple[bool, str]:
    """Validate a Groq API key against Groq's /models endpoint."""
    url = f"{settings.groq_base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code == 200:
            return True, f"Groq API key verified successfully ({model})."
        return False, f"Groq returned status {resp.status_code}: {resp.text[:200]}"
    except Exception as exc:
        return False, f"Failed to reach Groq API: {exc}"


async def _call_openai_compat_chat(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float,
    provider_label: str,
    extra_headers: Optional[dict[str, str]] = None,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 2048,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code == 400 and "response_format" in resp.text:
            payload.pop("response_format", None)
            resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            logger.error("%s API error %s: %s", provider_label, resp.status_code, resp.text[:300])
            if resp.status_code == 404 and ("ngrok" in resp.text.lower() or "<html" in resp.text.lower()):
                raise RuntimeError(
                    "Kaggle ngrok tunnel is offline. Re-run ngrok in Kaggle and update the URL in Settings."
                )
            raise RuntimeError(
                f"{provider_label} API returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
        body = resp.json()
    message = body["choices"][0]["message"]
    return str(message.get("content") or message.get("reasoning") or "")


async def _call_groq_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    return await _call_openai_compat_chat(
        base_url=settings.groq_base_url,
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout_seconds=settings.groq_timeout_seconds,
        provider_label="Groq",
    )


async def _call_kaggle_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    cleaned = base_url.strip().rstrip("/")
    # Use Ollama native /api/chat when URL ends with /v1 so num_ctx=16384 is honored
    if cleaned.endswith("/v1"):
        root_url = cleaned[:-3]
        ollama_url = f"{root_url}/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "format": "json",
            "keep_alive": -1,
            "options": {"num_ctx": 16384, "temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=settings.kaggle_timeout_seconds) as client:
            resp = await client.post(
                ollama_url,
                headers={
                    "Content-Type": "application/json",
                    "ngrok-skip-browser-warning": "true",
                },
                json=payload,
            )
            if resp.status_code == 200:
                return str(resp.json().get("message", {}).get("content", ""))
            if resp.status_code == 404 and ("ngrok" in resp.text.lower() or "<html" in resp.text.lower()):
                raise RuntimeError(
                    "Kaggle ngrok tunnel is offline. Re-run ngrok in Kaggle and update the URL in Settings."
                )
            if resp.status_code != 404:
                raise RuntimeError(
                    f"Kaggle Ollama returned HTTP {resp.status_code}: {resp.text[:200]}"
                )

    return await _call_openai_compat_chat(
        base_url=cleaned,
        api_key="ollama",
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout_seconds=settings.kaggle_timeout_seconds,
        provider_label="Kaggle Qwen",
        extra_headers={"ngrok-skip-browser-warning": "true"},
    )


async def transcribe_audio_with_groq(
    audio_bytes: bytes,
    filename: str,
    api_key: str,
    settings: Settings,
) -> str:
    """Transcribe a captured PCM WAV clip using Groq's ultra-fast whisper-large-v3-turbo."""
    url = f"{settings.groq_base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": (filename or "speech.wav", audio_bytes, "audio/wav")}
    data = {
        "model": "whisper-large-v3-turbo",
        "language": "en",
        "temperature": "0",
        "prompt": "Hey AIRA, Hi AIRA, AIRA, WhatsApp, YouTube, ConfirmTkt, Google Maps.",
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(url, headers=headers, files=files, data=data)
        if resp.status_code >= 400:
            logger.error("Groq Whisper error %s: %s", resp.status_code, resp.text[:300])
            raise RuntimeError(f"Groq Whisper returned HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
    return str(body.get("text", "")).strip()


DEPRECATED_GEMINI_MODELS = {
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
}


SAFE_GEMINI_DEFAULT_MODEL = "gemini-flash-latest"


def resolve_gemini_model(model: Optional[str], settings: Settings) -> str:
    """Normalize blank or deprecated Gemini model names to a supported default."""
    default_candidate = (settings.gemini_default_model or "").strip().removeprefix("models/")
    safe_default = (
        SAFE_GEMINI_DEFAULT_MODEL
        if not default_candidate or default_candidate in DEPRECATED_GEMINI_MODELS
        else default_candidate
    )
    cleaned = (model or "").strip().removeprefix("models/")
    if not cleaned or cleaned in DEPRECATED_GEMINI_MODELS:
        return safe_default
    return cleaned


def _gemini_payload(
    use_model: str,
    user_parts: list[dict[str, Any]],
    max_tokens: int,
    system_prompt: Optional[str] = None,
    json_mode: bool = False,
    temperature: float = 0.1,
) -> dict[str, Any]:
    gen_config: dict[str, Any] = {"maxOutputTokens": max_tokens}
    if json_mode:
        gen_config["responseMimeType"] = "application/json"
    if not (use_model.startswith(("gemini-3", "gemini-4")) or use_model.endswith("-latest")):
        gen_config["temperature"] = temperature
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": gen_config,
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    return payload


async def _call_gemini_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> str:
    use_model = resolve_gemini_model(model, settings)
    base = settings.gemini_base_url.rstrip("/")
    parts = [{"text": user_prompt}]
    payload = _gemini_payload(use_model, parts, 2048, system_prompt=system_prompt, json_mode=True, temperature=0.1)
    async with httpx.AsyncClient(timeout=settings.gemini_timeout_seconds) as client:
        resp = await client.post(
            f"{base}/models/{use_model}:generateContent",
            params={"key": api_key},
            json=payload,
        )
        fallback_model = resolve_gemini_model(None, settings)
        if resp.status_code == 404 and use_model != fallback_model:
            logger.warning("Gemini model %s returned 404; retrying with %s", use_model, fallback_model)
            fb_payload = _gemini_payload(
                fallback_model, parts, 2048, system_prompt=system_prompt, json_mode=True, temperature=0.1
            )
            resp = await client.post(
                f"{base}/models/{fallback_model}:generateContent",
                params={"key": api_key},
                json=fb_payload,
            )
        if resp.status_code >= 400:
            logger.error("Gemini API error %s: %s", resp.status_code, resp.text[:300])
            raise RuntimeError(f"Gemini API returned HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        return ""
    out_parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(str(p.get("text", "")) for p in out_parts if isinstance(p, dict))


async def transcribe_audio_with_gemini(
    audio_bytes: bytes,
    api_key: str,
    model: str,
    settings: Settings,
) -> str:
    """Transcribe a captured PCM WAV clip using Gemini multimodal audio understanding."""
    use_model = resolve_gemini_model(model, settings)
    base = settings.gemini_base_url.rstrip("/")
    b64_audio = base64.b64encode(audio_bytes).decode("ascii")
    parts = [
        {
            "text": (
                "Transcribe the exact spoken words in this English audio clip. "
                "Recognize the wake word 'AIRA' accurately (e.g. 'Hey AIRA', 'Hi AIRA'). "
                "Return ONLY the plain spoken transcript, or an empty string if silent."
            )
        },
        {"inlineData": {"mimeType": "audio/wav", "data": b64_audio}},
    ]
    payload = _gemini_payload(use_model, parts, 256, temperature=0.0)
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            f"{base}/models/{use_model}:generateContent",
            params={"key": api_key},
            json=payload,
        )
        fallback_model = resolve_gemini_model(None, settings)
        if resp.status_code == 404 and use_model != fallback_model:
            logger.warning("Gemini audio model %s returned 404; retrying with %s", use_model, fallback_model)
            fb_payload = _gemini_payload(fallback_model, parts, 256, temperature=0.0)
            resp = await client.post(
                f"{base}/models/{fallback_model}:generateContent",
                params={"key": api_key},
                json=fb_payload,
            )
        if resp.status_code >= 400:
            logger.error("Gemini audio error %s: %s", resp.status_code, resp.text[:300])
            raise RuntimeError(f"Gemini audio returned HTTP {resp.status_code}: {resp.text[:200]}")
        body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        return ""
    out_parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(str(p.get("text", "")) for p in out_parts if isinstance(p, dict)).strip()


def _extract_json_dict(raw: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
    return {}


_ACTION_ALIASES = {
    "tap": "tap",
    "click": "tap",
    "press": "tap",
    "select": "tap",
    "type": "type",
    "input": "type",
    "enter": "type",
    "enter_text": "type",
    "set_text": "type",
    "write": "type",
    "scroll": "scroll",
    "swipe": "scroll",
    "open_app": "open_app",
    "open": "open_app",
    "launch": "open_app",
    "launch_app": "open_app",
    "start_app": "open_app",
    "open_uri": "open_uri",
    "open_url": "open_uri",
    "intent": "open_uri",
    "deep_link": "open_uri",
    "uri": "open_uri",
    "back": "back",
    "go_back": "back",
    "home": "home",
    "go_home": "home",
    "wait": "wait",
    "speak": "speak",
    "confirm_required": "confirm_required",
    "confirm": "confirm_required",
    "ask_confirmation": "confirm_required",
    "done": "done",
    "reply": "done",
    "respond": "done",
    "answer": "done",
    "chat": "done",
    "complete": "done",
    "completed": "done",
    "finish": "done",
    "fail": "fail",
    "failed": "fail",
    "error": "fail",
}

_STATUS_ALIASES = {
    "in_progress": "in_progress",
    "pending": "in_progress",
    "running": "in_progress",
    "verified": "verified",
    "complete": "verified",
    "completed": "verified",
    "success": "verified",
    "done": "verified",
    "ok": "verified",
    "needs_retry": "needs_retry",
    "retry": "needs_retry",
    "blocked": "blocked",
    "denied": "blocked",
    "failed": "failed",
    "fail": "failed",
    "error": "failed",
}


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _coerce_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        digits = re.search(r"-?\d+", val)
        if digits:
            return int(digits.group(0))
    return None


def _parse_agent_json(raw: str) -> AgentAction:
    data = _extract_json_dict(raw)
    if isinstance(data.get("action"), dict):
        data = data["action"]

    if not data:
        logger.warning("Unparseable Groq response: %s", raw[:300])
        return AgentAction(
            action="fail",
            spoken_response="I could not understand the next step on this screen.",
            reasoning=f"Unparseable Groq response: {raw[:160]}",
            verification_status="failed",
        )

    raw_action = str(data.get("action") or "").strip().lower()
    spoken = "" if data.get("spoken_response") is None else str(data.get("spoken_response"))
    action_name = _ACTION_ALIASES.get(raw_action)
    if action_name is None:
        action_name = "done" if spoken.strip() else "fail"

    raw_dir = str(data.get("direction") or "").strip().lower()
    direction = raw_dir if raw_dir in {"up", "down", "left", "right"} else None

    raw_status = str(data.get("verification_status") or "").strip().lower()
    default_status = (
        "verified"
        if action_name == "done"
        else ("failed" if action_name == "fail" else "in_progress")
    )
    verification_status = _STATUS_ALIASES.get(raw_status, default_status)

    text_input = data.get("text_input")
    if text_input is not None:
        text_input = str(text_input)

    package_name = data.get("package_name")
    if package_name is not None:
        package_name = str(package_name).strip() or None

    normalized = {
        "action": action_name,
        "target_id": _coerce_int(data.get("target_id") if "target_id" in data else data.get("element_id")),
        "text_input": text_input,
        "package_name": package_name,
        "direction": direction,
        "submit": _coerce_bool(data.get("submit"), False),
        "spoken_response": spoken,
        "reasoning": "" if data.get("reasoning") is None else str(data.get("reasoning")),
        "requires_confirmation": _coerce_bool(data.get("requires_confirmation"), False),
        "confirmation_prompt": (
            "" if data.get("confirmation_prompt") is None else str(data.get("confirmation_prompt"))
        ),
        "continue_conversation": _coerce_bool(data.get("continue_conversation"), False),
        "verification_status": verification_status,
    }

    try:
        return AgentAction(**normalized)
    except Exception as exc:
        logger.warning("AgentAction validation failed (%s) on payload: %s", exc, raw[:300])
        return AgentAction(
            action="fail",
            spoken_response="I encountered an invalid action format.",
            reasoning=f"Schema validation error: {exc}",
            verification_status="failed",
        )

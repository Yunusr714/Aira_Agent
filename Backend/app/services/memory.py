"""Rolling 5-task episodic memory per user backed by MongoDB / local store."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.db.mongo import mongo_manager

MAX_TASK_MEMORY = 5


async def get_task_memory(user_id: str) -> list[dict[str, Any]]:
    """Return the current rolling task memory entries for a user (0..5 items)."""
    doc = await mongo_manager.collection("task_memory").find_one({"user_id": user_id})
    if not doc:
        return []
    entries = doc.get("entries") or []
    return entries[-MAX_TASK_MEMORY:]


async def record_task_memory(
    user_id: str,
    command: str,
    summary: str,
    app_package: str = "",
) -> list[dict[str, Any]]:
    """Append a completed task to rolling memory; clears after 5 tasks and restarts fresh."""
    col = mongo_manager.collection("task_memory")
    existing = await get_task_memory(user_id)

    # Clear after 5 stored tasks and start a fresh batch from the 6th task onward
    if len(existing) >= MAX_TASK_MEMORY:
        existing = []

    entry = {
        "command": " ".join(command.split())[:100],
        "summary": " ".join(summary.split())[:140],
        "app": app_package,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    updated = existing + [entry]
    await col.update_one(
        {"user_id": user_id},
        {
            "$set": {
                "user_id": user_id,
                "entries": updated,
                "updated_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
    return updated


async def clear_task_memory(user_id: str) -> None:
    """Explicitly clear the user's rolling task memory."""
    await mongo_manager.collection("task_memory").update_one(
        {"user_id": user_id},
        {"$set": {"user_id": user_id, "entries": [], "updated_at": datetime.now(timezone.utc)}},
        upsert=True,
    )


def format_memory_for_prompt(entries: list[dict[str, Any]]) -> str:
    """Format up to 5 recent tasks in minimal tokens for LLM context."""
    if not entries:
        return "(none)"
    lines = []
    for idx, item in enumerate(entries[-MAX_TASK_MEMORY:], start=1):
        cmd = item.get("command", "")
        summary = item.get("summary", "")
        lines.append(f"{idx}. \"{cmd}\" -> \"{summary}\"")
    return "\n".join(lines)

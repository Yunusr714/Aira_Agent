"""App access permissions routes (Screen 2: per-app agent allowlist)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends

from app.db.mongo import mongo_manager
from app.models.schemas import (
    AppPermissionsResponse,
    AppPermissionsUpdateRequest,
    PermittedAppItem,
)
from app.services.security import get_current_user

router = APIRouter(prefix="/permissions", tags=["App Permissions"])


@router.get("/apps", response_model=AppPermissionsResponse)
async def get_app_permissions(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> AppPermissionsResponse:
    """Fetch the user's app access permissions stored in MongoDB."""
    doc = await mongo_manager.collection("permissions").find_one(
        {"user_id": current_user["user_id"]}
    )
    if not doc:
        return AppPermissionsResponse(apps=[], allowed_packages=[], updated_at=None)

    apps = [PermittedAppItem(**item) for item in doc.get("apps", [])]
    allowed_packages = [a.package_name for a in apps if a.allowed]
    return AppPermissionsResponse(
        apps=apps,
        allowed_packages=allowed_packages,
        updated_at=doc.get("updated_at"),
    )


@router.put("/apps", response_model=AppPermissionsResponse)
async def update_app_permissions(
    payload: AppPermissionsUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> AppPermissionsResponse:
    """Save the user's per-app agent permissions to MongoDB."""
    user_id = current_user["user_id"]
    now = datetime.now(timezone.utc)
    serialized = [item.model_dump() for item in payload.apps]
    allowed_packages = [item.package_name for item in payload.apps if item.allowed]

    await mongo_manager.collection("permissions").update_one(
        {"user_id": user_id},
        {
            "$set": {
                "user_id": user_id,
                "apps": serialized,
                "allowed_packages": allowed_packages,
                "updated_at": now,
            }
        },
        upsert=True,
    )
    return AppPermissionsResponse(
        apps=payload.apps,
        allowed_packages=allowed_packages,
        updated_at=now,
    )

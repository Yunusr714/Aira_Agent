"""MongoDB database connection and async repository layer with local persistent fallback."""

from __future__ import annotations

import copy
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import Settings

logger = logging.getLogger(__name__)

try:
    from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
except ImportError:  # pragma: no cover - optional in offline unit test envs
    AsyncIOMotorClient = None  # type: ignore[assignment]
    AsyncIOMotorDatabase = Any  # type: ignore[assignment]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return {"__datetime__": obj.isoformat()}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_object_hook(obj: dict[str, Any]) -> Any:
    if "__datetime__" in obj and len(obj) == 1:
        return datetime.fromisoformat(obj["__datetime__"])
    return obj


class _InMemoryCursor:
    """Minimal async cursor mimicking Motor's cursor interface."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, key: str, direction: int = 1) -> "_InMemoryCursor":
        reverse = direction < 0
        self._docs.sort(key=lambda d: d.get(key, ""), reverse=reverse)
        return self

    def limit(self, count: int) -> "_InMemoryCursor":
        self._docs = self._docs[:count]
        return self

    async def to_list(self, length: Optional[int] = None) -> list[dict[str, Any]]:
        if length is None:
            return [copy.deepcopy(d) for d in self._docs]
        return [copy.deepcopy(d) for d in self._docs[:length]]


class _InMemoryCollection:
    """Async collection mimicking Motor's subset, optionally backed by a JSON save hook."""

    def __init__(
        self,
        docs: Optional[list[dict[str, Any]]] = None,
        on_mutate: Optional[Callable[[], None]] = None,
    ) -> None:
        self._docs: list[dict[str, Any]] = docs if docs is not None else []
        self._on_mutate = on_mutate

    async def create_index(self, *args: Any, **kwargs: Any) -> str:
        return "inmemory_idx"

    def _matches(self, doc: dict[str, Any], filt: dict[str, Any]) -> bool:
        return all(doc.get(k) == v for k, v in filt.items())

    async def find_one(self, filt: dict[str, Any]) -> Optional[dict[str, Any]]:
        for doc in self._docs:
            if self._matches(doc, filt):
                return copy.deepcopy(doc)
        return None

    async def insert_one(self, doc: dict[str, Any]) -> dict[str, Any]:
        stored = copy.deepcopy(doc)
        self._docs.append(stored)
        if self._on_mutate:
            self._on_mutate()
        return {"inserted_id": stored.get("_id") or stored.get("user_id")}

    async def update_one(
        self,
        filt: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> dict[str, Any]:
        for idx, doc in enumerate(self._docs):
            if self._matches(doc, filt):
                if "$set" in update:
                    for k, v in update["$set"].items():
                        doc[k] = copy.deepcopy(v)
                self._docs[idx] = doc
                if self._on_mutate:
                    self._on_mutate()
                return {"matched_count": 1, "modified_count": 1}

        if upsert:
            new_doc = copy.deepcopy(filt)
            for k, v in update.get("$setOnInsert", {}).items():
                new_doc[k] = copy.deepcopy(v)
            for k, v in update.get("$set", {}).items():
                new_doc[k] = copy.deepcopy(v)
            self._docs.append(new_doc)
            if self._on_mutate:
                self._on_mutate()
            return {"matched_count": 0, "modified_count": 0, "upserted_id": True}
        return {"matched_count": 0, "modified_count": 0}

    def find(self, filt: Optional[dict[str, Any]] = None) -> _InMemoryCursor:
        filt = filt or {}
        matched = [copy.deepcopy(d) for d in self._docs if self._matches(d, filt)]
        return _InMemoryCursor(matched)


class _InMemoryDatabase:
    """In-memory (and optional JSON-persisted) database container."""

    def __init__(self, persist_path: Optional[Path] = None) -> None:
        self._persist_path = persist_path
        self._collections: dict[str, _InMemoryCollection] = {}
        if persist_path is not None and persist_path.exists():
            try:
                raw = json.loads(
                    persist_path.read_text(encoding="utf-8"),
                    object_hook=_json_object_hook,
                )
                for name, docs in raw.items():
                    if isinstance(docs, list):
                        self._collections[name] = _InMemoryCollection(
                            docs=docs,
                            on_mutate=self._flush,
                        )
            except Exception as exc:
                logger.warning("Failed to load local fallback DB '%s': %s", persist_path, exc)

    def _flush(self) -> None:
        if self._persist_path is None:
            return
        payload = {name: col._docs for name, col in self._collections.items()}
        self._persist_path.write_text(
            json.dumps(payload, default=_json_default, indent=2),
            encoding="utf-8",
        )

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = _InMemoryCollection(
                on_mutate=self._flush if self._persist_path else None,
            )
        return self._collections[name]


class MongoManager:
    """Lifecycle manager for MongoDB connection and collections."""

    def __init__(self) -> None:
        self.client: Optional[Any] = None
        self.db: Any = None
        self.is_inmemory: bool = False

    async def connect(self, settings: Settings) -> None:
        """Initialize MongoDB connection (or local persistent/in-memory fallback)."""
        if settings.use_inmemory_db or AsyncIOMotorClient is None:
            if not settings.use_inmemory_db and AsyncIOMotorClient is None:
                logger.warning("motor is not installed; falling back to in-memory database.")
            self.db = _InMemoryDatabase()
            self.is_inmemory = True
            await self._ensure_indexes()
            return

        client = AsyncIOMotorClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=3000,
        )
        try:
            self.client = client
            self.db = client[settings.mongodb_db]
            self.is_inmemory = False
            await self._ensure_indexes()
            logger.info("Connected to MongoDB database '%s'.", settings.mongodb_db)
        except Exception as exc:
            client.close()
            self.client = None
            if not settings.auto_fallback_local_db:
                raise
            fallback_path = Path(settings.local_db_path)
            logger.warning(
                "MongoDB unreachable at '%s' (%s). Using local JSON fallback store '%s'.",
                settings.mongodb_uri,
                exc,
                fallback_path,
            )
            self.db = _InMemoryDatabase(persist_path=fallback_path)
            self.is_inmemory = True
            await self._ensure_indexes()

    async def _ensure_indexes(self) -> None:
        if self.db is None:
            return
        await self.db["users"].create_index("email", unique=True)
        await self.db["users"].create_index("user_id", unique=True)
        await self.db["permissions"].create_index("user_id", unique=True)
        await self.db["preferences"].create_index("user_id", unique=True)
        await self.db["task_logs"].create_index([("user_id", 1), ("created_at", -1)])

    async def close(self) -> None:
        """Close the Motor client if open."""
        if self.client is not None:
            self.client.close()
            self.client = None
        self.db = None

    def collection(self, name: str) -> Any:
        if self.db is None:
            raise RuntimeError("Database is not initialized. Call connect() first.")
        return self.db[name]


mongo_manager = MongoManager()

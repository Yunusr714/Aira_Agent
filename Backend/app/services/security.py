"""Authentication, Google ID token verification, JWT, and API key encryption."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from app.config import Settings, get_settings
from app.db.mongo import mongo_manager

try:
    from cryptography.fernet import Fernet, InvalidToken
except ImportError:  # pragma: no cover - fallback when cryptography is absent
    Fernet = None  # type: ignore[assignment]
    InvalidToken = Exception  # type: ignore[assignment]

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_bearer_scheme = HTTPBearer(auto_error=False)


def _derive_key_bytes(secret: str) -> bytes:
    return hashlib.sha256(secret.encode("utf-8")).digest()


def _fernet_instance(secret: str) -> Optional[Any]:
    if Fernet is None:
        return None
    key_b64 = base64.urlsafe_b64encode(_derive_key_bytes(secret))
    return Fernet(key_b64)


def encrypt_secret(plaintext: str, settings: Settings) -> str:
    """Encrypt a sensitive string (such as a Grok API key) for MongoDB storage."""
    if not plaintext:
        return ""
    fernet = _fernet_instance(settings.encryption_secret)
    if fernet is not None:
        return "f1:" + fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

    # Authenticated stream-cipher fallback when cryptography is not installed
    key = _derive_key_bytes(settings.encryption_secret)
    nonce = secrets.token_bytes(16)
    data = plaintext.encode("utf-8")
    stream = bytearray()
    counter = 0
    while len(stream) < len(data):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        stream.extend(block)
        counter += 1
    cipher = bytes(a ^ b for a, b in zip(data, stream[: len(data)]))
    mac = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
    payload = base64.urlsafe_b64encode(nonce + mac + cipher).decode("utf-8")
    return "s1:" + payload


def decrypt_secret(ciphertext: str, settings: Settings) -> str:
    """Decrypt a stored secret encrypted by encrypt_secret()."""
    if not ciphertext:
        return ""
    if ciphertext.startswith("f1:"):
        fernet = _fernet_instance(settings.encryption_secret)
        if fernet is None:
            raise ValueError("cryptography package required to decrypt Fernet secret.")
        try:
            return fernet.decrypt(ciphertext[3:].encode("utf-8")).decode("utf-8")
        except InvalidToken as exc:
            raise ValueError("Unable to decrypt stored secret.") from exc

    if ciphertext.startswith("s1:"):
        raw = base64.urlsafe_b64decode(ciphertext[3:].encode("utf-8"))
        nonce, mac, cipher = raw[:16], raw[16:48], raw[48:]
        key = _derive_key_bytes(settings.encryption_secret)
        expected_mac = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected_mac):
            raise ValueError("Unable to verify stored secret MAC.")
        stream = bytearray()
        counter = 0
        while len(stream) < len(cipher):
            block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
            stream.extend(block)
            counter += 1
        plain = bytes(a ^ b for a, b in zip(cipher, stream[: len(cipher)]))
        return plain.decode("utf-8")

    # Legacy/unencrypted fallback
    return ciphertext


def mask_api_key(api_key: str) -> str:
    """Return a masked display string for an API key (e.g., xai-****abcd)."""
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}...{api_key[-4:]}"


def verify_google_credentials(
    id_token_str: Optional[str],
    email: Optional[str],
    name: Optional[str],
    picture: Optional[str],
    settings: Settings,
) -> dict[str, str]:
    """Verify Google Sign-In token or fallback Google email in dev mode."""
    if id_token_str:
        try:
            audience = settings.google_client_id or None
            idinfo = google_id_token.verify_oauth2_token(
                id_token_str,
                google_requests.Request(),
                audience=audience,
            )
            verified_email = (idinfo.get("email") or "").strip().lower()
            if not verified_email:
                raise ValueError("Google token does not contain an email address.")
            if idinfo.get("email_verified") is False:
                raise ValueError("Google email is not verified.")
            return {
                "email": verified_email,
                "name": idinfo.get("name") or name or verified_email.split("@")[0],
                "picture": idinfo.get("picture") or picture or "",
                "google_sub": str(idinfo.get("sub") or ""),
            }
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid Google ID token: {exc}",
            ) from exc

    if not settings.allow_dev_google_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token is required.",
        )

    cleaned_email = (email or "").strip().lower()
    if not cleaned_email or not _EMAIL_RE.match(cleaned_email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide a valid Google email address.",
        )

    return {
        "email": cleaned_email,
        "name": (name or "").strip() or cleaned_email.split("@")[0],
        "picture": (picture or "").strip(),
        "google_sub": "",
    }


def create_access_token(user_id: str, email: str, settings: Settings) -> str:
    """Create a signed JWT access token for the user."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and validate a signed JWT access token."""
    return jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[settings.jwt_algorithm],
    )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Resolve the currently authenticated user document from MongoDB."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    try:
        payload = decode_access_token(credentials.credentials, settings)
        user_id = payload.get("sub")
        if not user_id:
            raise ValueError("Missing subject in token.")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token.",
        ) from exc

    user = await mongo_manager.collection("users").find_one({"user_id": user_id})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
        )
    return user

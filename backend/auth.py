"""PBKDF2 password hashing and stateless HMAC-SHA256 bearer token authentication."""

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request, status

from backend.config import JWT_SECRET_PATH, ensure_storage_dirs
from backend.database import db_session

TOKEN_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days


def _get_secret() -> bytes:
    """Load or generate a persistent local HMAC signing secret."""
    ensure_storage_dirs()
    if JWT_SECRET_PATH.exists():
        secret = JWT_SECRET_PATH.read_bytes().strip()
        if len(secret) >= 32:
            return secret
    secret = secrets.token_bytes(48)
    JWT_SECRET_PATH.write_bytes(secret)
    return secret


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000
    ).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, salt, digest_hex = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        computed = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000
        ).hex()
        return hmac.compare_digest(computed, digest_hex)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def create_access_token(user_id: int, username: str) -> str:
    """Create a signed bearer token containing user_id, username, and expiration."""
    payload = {
        "uid": int(user_id),
        "sub": username,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> Optional[dict[str, Any]]:
    """Validate and decode a bearer token; return None if invalid or expired."""
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            _get_secret(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def _extract_token_from_request(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()
    query_token = request.query_params.get("token")
    if query_token:
        return query_token.strip()
    return None


def get_user_by_token(token: str) -> Optional[dict[str, Any]]:
    """Look up an active user row from a valid token."""
    payload = decode_access_token(token)
    if not payload:
        return None
    uid = payload.get("uid")
    if not uid:
        return None
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp, created_at "
            "FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
    return dict(row) if row else None


def get_optional_user(request: Request) -> Optional[dict[str, Any]]:
    """FastAPI dependency returning the authenticated user dict or None."""
    token = _extract_token_from_request(request)
    if not token:
        return None
    return get_user_by_token(token)


def get_current_user(
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> dict[str, Any]:
    """FastAPI dependency enforcing an authenticated user."""
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação necessária. Faça login para continuar.",
        )
    return user

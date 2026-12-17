"""Localhost admin session auth backed by BOOKREC_ADMIN_PASSWORD."""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from fastapi import Request

COOKIE_NAME = "bookrec_admin_session"
SESSION_TTL_S = 8 * 3600


class AdminAuth:
    """In-memory random session store for the localhost admin workbench."""

    def __init__(
        self,
        password: str | None = None,
        *,
        ttl_s: float = SESSION_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        raw = os.environ.get("BOOKREC_ADMIN_PASSWORD") if password is None else password
        self._password = (raw or "").strip()
        self._ttl_s = float(ttl_s)
        self._clock = clock
        self._sessions: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """True when a non-empty admin password is configured."""
        return bool(self._password)

    def verify_password(self, candidate: str) -> bool:
        """Constant-time check against the configured password."""
        if not self.enabled or not isinstance(candidate, str):
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), self._password.encode("utf-8"))

    def create_session(self) -> str:
        """Issue a fresh random session token and record its expiration."""
        token = secrets.token_urlsafe(32)
        exp = self._clock() + self._ttl_s
        with self._lock:
            self._prune_locked(self._clock())
            self._sessions[token] = exp
        return token

    def _prune_locked(self, now: float) -> None:
        expired = [k for k, exp in self._sessions.items() if exp <= now]
        for k in expired:
            del self._sessions[k]

    def is_valid(self, token: str | None) -> bool:
        """Return True iff admin auth is enabled and token exists and has not expired."""
        if not self.enabled or not token:
            return False
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            return token in self._sessions

    def revoke(self, token: str | None) -> None:
        """Invalidate a session token on logout."""
        if not token:
            return
        with self._lock:
            self._sessions.pop(token, None)

    def is_request_authenticated(self, request: Request) -> bool:
        """Validate the session cookie carried by an incoming request."""
        return self.is_valid(request.cookies.get(COOKIE_NAME))


def safe_next_url(next_url: str | None, default: str = "/admin/") -> str:
    """Allow only local relative paths starting with '/' to prevent open redirects."""
    if not next_url:
        return default
    if any(ch in next_url for ch in ("\r", "\n", "\\")):
        return default
    if not next_url.startswith("/") or next_url.startswith("//"):
        return default
    parsed = urlsplit(next_url)
    if parsed.scheme or parsed.netloc:
        return default
    return next_url

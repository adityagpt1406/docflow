"""API-key authentication, role-based authorisation and rate limiting.

For production SSO, replace ``get_principal`` with an OIDC/JWT verifier that returns the same
``Principal``; route code is unaffected.
"""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request

PERMISSIONS: dict[str, set[str]] = {
    "admin": {"read", "ingest", "review", "admin"},
    "reviewer": {"read", "ingest", "review"},
    "ingest": {"ingest"},
}


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    @property
    def permissions(self) -> set[str]:
        return PERMISSIONS[self.role]


def get_principal(request: Request, x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Principal:
    if not x_api_key:
        raise HTTPException(401, "Missing API key", headers={"WWW-Authenticate": "ApiKey"})
    found: Principal | None = None
    for key, (role, name) in request.app.state.api_keys.items():
        if hmac.compare_digest(key.encode(), x_api_key.encode()):  # constant time
            found = Principal(name, role)
    if found is None:
        raise HTTPException(401, "Invalid API key", headers={"WWW-Authenticate": "ApiKey"})
    return found


def require(permission: str):
    def dependency(principal: Principal = Depends(get_principal)) -> Principal:
        if permission not in principal.permissions:
            raise HTTPException(403, f"Your role ({principal.role}) cannot perform this action")
        return principal

    return dependency


class RateLimiter:
    """Sliding-window limiter (per process). Use Redis or the API gateway when running many replicas."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, cost: int = 1) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) + cost > self.per_minute:
                return False
            hits.extend([now] * cost)
            return True

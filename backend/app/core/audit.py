"""Secret-safe administrative audit trail.

Every mutation under /api/ is recorded by the HTTP middleware with the
authenticated user, path, status and client IP. High-value operations can add
explicit detail through :func:`audit`; those requests set ``audit_skip`` so the
middleware does not write a second generic entry.

Nothing written here may contain credentials: values under password/token/
secret-like keys are replaced, and camera URLs are reduced to a marker.
"""

import ipaddress
import json
import queue
import re
import time
from typing import Any
from urllib.parse import parse_qsl

from app.storage.database import db_queue

_SENSITIVE_KEY = re.compile(
    r"(password|passwd|pwd|secret|token|api[_-]?key|auth|credential|cookie|session)",
    re.IGNORECASE,
)
_URL_WITH_CREDENTIALS = re.compile(r"([a-z][a-z0-9+.-]*://)[^\s/@]+:[^\s/@]+@", re.IGNORECASE)
_RTSP_URL = re.compile(r"rtsps?://[^\s\"']+", re.IGNORECASE)
_MAX_STRING = 500


def _scrub_string(value: str) -> str:
    value = _RTSP_URL.sub("[camera-url-redacted]", value)
    value = _URL_WITH_CREDENTIALS.sub(r"\1[credentials-redacted]@", value)
    if len(value) > _MAX_STRING:
        value = value[:_MAX_STRING] + "…"
    return value


def scrub(value: Any) -> Any:
    """Recursively redact credential-like fields and camera URLs."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if _SENSITIVE_KEY.search(str(key)):
                out[str(key)[:80]] = "[redacted]"
            else:
                out[str(key)[:80]] = scrub(item)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub(item) for item in value[:50]]
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _scrub_string(str(value))


def _is_loopback_peer(host: str) -> bool:
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def trusted_client_ip(request) -> str:
    """Resolve client IP safely, trusting X-Forwarded-For only from a loopback proxy."""
    client = getattr(request, "client", None)
    peer = str(getattr(client, "host", "") or "").strip()
    if _is_loopback_peer(peer):
        headers = getattr(request, "headers", None)
        xff = headers.get("x-forwarded-for", "") if headers else ""
        for part in reversed(xff.split(",")):
            candidate = part.strip()
            if not candidate:
                continue
            try:
                ipaddress.ip_address(candidate)
                return candidate[:64]
            except ValueError:
                continue
    return peer[:64]


def rate_limit_key(request) -> str:
    """SlowAPI-compatible key function (parameter must be named `request`)."""
    return trusted_client_ip(request) or "127.0.0.1"


def _client_ip(request) -> str:
    return trusted_client_ip(request)


def audit(request, action: str, target: str | None = None, details: dict | None = None,
          username: str | None = None) -> None:
    """Queue an audit entry without blocking the request path."""
    if request is not None:
        request.state.audit_skip = True
        user = username or getattr(request.state, "user", None) or "anonymous"
    else:
        user = username or "system"
    entry = {
        "timestamp": time.time(),
        "username": str(user)[:64],
        "action": str(action)[:80],
        "target": _scrub_string(str(target))[:200] if target else None,
        "details": json.dumps(scrub(details), default=str) if details else None,
        "ip_address": _client_ip(request) if request is not None else "local",
    }
    try:
        db_queue.put_nowait({"action": "add_audit", "data": entry})
    except queue.Full:
        print("[Audit] Queue full; audit entry dropped")


def audit_action_for(method: str, path: str) -> str:
    """Human-readable action for the generic middleware trail."""
    rules = (
        ("/api/v1/config/cameras", {"POST": "camera.save", "PUT": "camera.bulk_update",
                                    "DELETE": "camera.delete"}),
        ("/api/v1/config/zones", {"POST": "zones.update", "PUT": "zones.update"}),
        ("/api/v1/config/detection", {"PUT": "config.detection_update"}),
        ("/api/v1/config/notifications", {"PUT": "config.notifications_update"}),
        ("/api/v1/config", {"PUT": "config.update"}),
        ("/api/v1/models", {"PUT": "model.update", "POST": "model.toggle"}),
        ("/api/v1/system/restart", {"POST": "system.restart"}),
        ("/api/v1/system/purge-data", {"POST": "system.purge_data"}),
        ("/api/v1/system/storage/auto-purge", {"POST": "system.auto_purge"}),
        ("/api/v1/system/restore", {"POST": "system.restore"}),
        ("/api/v1/system/siren", {"POST": "system.siren"}),
        ("/api/v1/notify/", {"POST": "notification.test"}),
        ("/api/v1/persons", {"POST": "person.save", "DELETE": "person.delete"}),
        ("/api/v1/events", {"DELETE": "event.delete"}),
        ("/api/v1/cameras", {"POST": "camera.zones_update"}),
    )
    for prefix, actions in rules:
        if path.startswith(prefix):
            return actions.get(method.upper(), f"api.{method.lower()}")
    return f"api.{method.lower()}"


def audit_mutation(request, status_code: int) -> None:
    """Middleware hook: record every mutating API request exactly once."""
    if getattr(request.state, "audit_skip", False):
        return
    query = dict(parse_qsl(request.url.query, keep_blank_values=False)) if request.url.query else None
    audit(
        request,
        audit_action_for(request.method, request.url.path),
        target=request.url.path,
        details={
            "method": request.method,
            "status": status_code,
            "query": query,
        },
    )

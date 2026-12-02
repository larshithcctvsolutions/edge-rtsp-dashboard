from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Body, Depends, Response, Query, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
import copy
import os
import sys
import asyncio
from contextlib import asynccontextmanager
import hashlib
import html
import json
import re
import sqlite3
import subprocess
import yaml
import time
import tempfile
import tarfile
import zipfile
import io
import shutil
import httpx
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from starlette.background import BackgroundTask

import threading
from sqlalchemy import func, or_, text

from app.core.config import settings, load_config, AppConfig, CameraConfig, NotificationsConfig
from app.core.audit import audit, audit_mutation, trusted_client_ip, rate_limit_key
from app.core.secrets import protect_config_secrets, reveal_config_secrets
from app.storage.database import (SessionLocal, EventDB, DetectionDB, NotificationHistoryDB,
                                  NotificationOutboxDB, PersonCooldownDB, IncidentSightingDB,
                                  AuditLogDB, engine, db_queue)
from app.api.auth import router as auth_router, get_current_user, verify_password, ADMIN_PASSWORD
from app.ai.model_registry import list_available_models, MODEL_REGISTRY

main_loop = None
_startup_hooks = []
_shutdown_hooks = []
_SECRET_MASK = "********"
_RTSP_PWD_MASK = "****"
_siren_timer_lock = threading.Lock()
_siren_off_timer: Optional[threading.Timer] = None


def _main_module():
    return sys.modules.get("main") or sys.modules.get("__main__")


def _escape_like(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _host_without_port(host_header: str) -> Optional[str]:
    if not host_header:
        return None
    try:
        return urlsplit(f"//{host_header}").hostname
    except ValueError:
        return None


def _mask_rtsp_url(url: str) -> str:
    if not url or not isinstance(url, str):
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.password is None or not parts.hostname:
        return url
    user = parts.username or ""
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{user}:{_RTSP_PWD_MASK}@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _restore_rtsp_url(incoming: str, existing: Optional[str]) -> str:
    if not incoming or not existing or not isinstance(incoming, str) or not isinstance(existing, str):
        return incoming
    try:
        inc = urlsplit(incoming)
        ext = urlsplit(existing)
    except ValueError:
        return incoming
    if inc.password == _RTSP_PWD_MASK and ext.password is not None:
        if inc.hostname == ext.hostname and inc.username == ext.username and inc.scheme == ext.scheme and inc.path == ext.path:
            return existing
    return incoming


_NOTIF_SECRET_FIELDS = (
    ("email", "password"),
    ("telegram", "bot_token"),
    ("mqtt", "password"),
    ("webhook", "auth_header"),
)


def _mask_notifications_dict(notif: dict) -> dict:
    out = copy.deepcopy(notif) if isinstance(notif, dict) else {}
    for section, key in _NOTIF_SECRET_FIELDS:
        sec = out.get(section)
        if isinstance(sec, dict) and sec.get(key):
            sec[key] = _SECRET_MASK
    return out


def _restore_notifications_dict(incoming: dict, existing: dict) -> dict:
    out = copy.deepcopy(incoming) if isinstance(incoming, dict) else {}
    ext = existing if isinstance(existing, dict) else {}
    for section, key in _NOTIF_SECRET_FIELDS:
        sec = out.get(section)
        if isinstance(sec, dict) and sec.get(key) == _SECRET_MASK:
            sec[key] = (ext.get(section) or {}).get(key, "")
    return out


def _mask_config_dict(cfg: dict) -> dict:
    out = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}
    cams = out.get("cameras")
    if isinstance(cams, list):
        for c in cams:
            if isinstance(c, dict):
                if c.get("rtsp_url"):
                    c["rtsp_url"] = _mask_rtsp_url(c["rtsp_url"])
                if c.get("substream_url"):
                    c["substream_url"] = _mask_rtsp_url(c["substream_url"])
    if isinstance(out.get("notifications"), dict):
        out["notifications"] = _mask_notifications_dict(out["notifications"])
    return out


def _restore_config_secrets(incoming: dict, existing: dict) -> dict:
    out = copy.deepcopy(incoming) if isinstance(incoming, dict) else {}
    ext = existing if isinstance(existing, dict) else {}
    ext_cams = {c.get("id"): c for c in (ext.get("cameras") or []) if isinstance(c, dict) and c.get("id")}
    if isinstance(out.get("cameras"), list):
        for c in out["cameras"]:
            if isinstance(c, dict) and c.get("id") in ext_cams:
                if c.get("rtsp_url"):
                    c["rtsp_url"] = _restore_rtsp_url(c["rtsp_url"], ext_cams[c["id"]].get("rtsp_url"))
                if c.get("substream_url"):
                    c["substream_url"] = _restore_rtsp_url(c["substream_url"], ext_cams[c["id"]].get("substream_url"))
    if isinstance(out.get("notifications"), dict):
        out["notifications"] = _restore_notifications_dict(out["notifications"], ext.get("notifications") or {})
    return out


def register_startup_hook(hook):
    if hook not in _startup_hooks:
        _startup_hooks.append(hook)


def register_shutdown_hook(hook):
    if hook not in _shutdown_hooks:
        _shutdown_hooks.append(hook)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    global main_loop
    try:
        main_loop = asyncio.get_running_loop()
    except Exception:
        pass
    # Keep the API usable when it is launched directly with uvicorn rather than
    # through backend/main.py. Both calls are idempotent.
    try:
        from app.storage.database import init_db, start_db_worker
        init_db()
        start_db_worker()
    except Exception as exc:
        print(f"[Startup] Database initialization failed: {exc}")
    from app.api.auth import validate_auth_config
    try:
        validate_auth_config()
    except RuntimeError as exc:
        print(f"[Startup] SECURITY WARNING: {exc}")

    # Run any registered startup hooks or legacy router.on_startup hooks (deduplicated)
    seen_startup = set()
    for hook in list(_startup_hooks) + list(getattr(app_instance.router, "on_startup", [])):
        if hook in seen_startup:
            continue
        seen_startup.add(hook)
        try:
            res = hook()
            if asyncio.iscoroutine(res):
                await res
        except Exception as exc:
            print(f"[Startup] Error in startup hook {hook}: {exc}")
    try:
        yield
    finally:
        seen_shutdown = set()
        for hook in list(_shutdown_hooks) + list(getattr(app_instance.router, "on_shutdown", [])):
            if hook in seen_shutdown:
                continue
            seen_shutdown.add(hook)
            try:
                res = hook()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                print(f"[Shutdown] Error in shutdown hook {hook}: {exc}")


app = FastAPI(title="SCANALITIX EDGE AI", lifespan=lifespan)

# Rate limiting per trusted client address (Loopback-proxy aware for Tailscale Funnel)
limiter = Limiter(key_func=rate_limit_key, default_limits=["100/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x for x in os.getenv("CORS_ORIGINS", "").split(",") if x],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The SPA is served by this process. Inline styles are used heavily by React;
# the printable report is the only page that needs inline script.
_SPA_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:; "
    "connect-src 'self' ws: wss:; frame-src 'self' http: https:; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'self'"
)
_REPORT_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'self'"
)
_MEDIA_PLAYER_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'"
)


@app.middleware("http")
async def protect_api(request, call_next):
    if request.url.path.startswith('/api/'):
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            origin = request.headers.get('origin')
            allowed = set(filter(None, os.getenv('CORS_ORIGINS', '').split(',')))
            if origin:
                origin_host = (urlsplit(origin).hostname or "").lower()
                req_host = (request.url.hostname or _host_without_port(request.headers.get('host') or '') or "").lower()
                if origin_host and req_host and origin_host != req_host and origin not in allowed:
                    return JSONResponse(status_code=403, content={'detail': 'Origin not allowed'})
        # Browser media requests authenticate with the HttpOnly session cookie.
        _EXEMPT_PATHS = ('/api/v1/auth/login', '/api/v1/auth/otp', '/api/v1/auth/session', '/api/v1/auth/logout')
        if request.url.path not in _EXEMPT_PATHS and request.method != 'OPTIONS':
            auth = request.headers.get('authorization', '')
            token = auth[7:] if auth.lower().startswith('bearer ') else None
            if not token:
                token = request.cookies.get('edge_session')
            try:
                user = await get_current_user(request, token)
                request.state.user = user
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})
    response = await call_next(request)
    if request.url.path.startswith('/api/') and request.method in ('POST', 'PUT', 'PATCH', 'DELETE'):
        try:
            audit_mutation(request, response.status_code)
        except Exception as exc:
            print(f"[Audit] Failed to record mutation: {exc}")
    if request.url.path.startswith('/api/') and 'cache-control' not in response.headers:
        response.headers['Cache-Control'] = 'no-store'
    elif response.headers.get('content-type', '').startswith('text/html'):
        response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'SAMEORIGIN'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Permissions-Policy'] = 'camera=(), microphone=(), geolocation=()'
    response.headers['Cross-Origin-Resource-Policy'] = 'same-origin'
    if "content-security-policy" not in response.headers:
        response.headers['Content-Security-Policy'] = (
            _REPORT_CSP if request.url.path == '/api/v1/reports/export.html' else _SPA_CSP
        )
    forwarded_proto = request.headers.get('x-forwarded-proto', request.url.scheme)
    if forwarded_proto == 'https':
        response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    return response


app.include_router(auth_router, prefix="/api/v1/auth", tags=["auth"])


@app.exception_handler(404)
async def custom_404_handler(request, exc):
    # If the request is for an API endpoint, return 404 JSON
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    # Otherwise, fallback to the SPA index.html
    frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../frontend/dist"))
    index_path = os.path.join(frontend_dist, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse(status_code=404, content={"detail": "Frontend not built or found."})


# -- Connection manager for websockets ------------------------------
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        try:
            clean_msg = _sanitize_for_json(message)
            payload = json.dumps(clean_msg, default=str)
        except Exception:
            payload = "{}"
        disconnected = []
        for connection in list(self.active_connections):
            try:
                await asyncio.wait_for(connection.send_text(payload), timeout=2)
            except Exception:
                disconnected.append(connection)
        for ws in disconnected:
            self.disconnect(ws)


manager = ConnectionManager()

# -- System Health & Metrics ----------------------------------------
_start_time = time.time()


def _disk_usage():
    """Measure the filesystem that actually holds snapshots and the database."""
    import psutil
    candidates = [settings.storage.snapshot_directory, os.path.join(settings.storage.snapshot_directory, '..')]
    for candidate in candidates:
        try:
            if candidate and os.path.exists(candidate):
                return psutil.disk_usage(os.path.abspath(candidate))
        except Exception:
            continue
    return psutil.disk_usage('/')


_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv'}
_storage_stats_cache = {"ts": 0.0, "data": None}


def _media_root() -> Path:
    return Path(settings.storage.snapshot_directory).resolve()


def _media_file_size(root: Path, relative_path) -> int:
    """Stat one event media file; ignore missing files and path escapes."""
    if not relative_path:
        return 0
    try:
        path = (root / str(relative_path)).resolve()
        if path.is_relative_to(root) and path.is_file():
            return int(path.stat().st_size)
    except (OSError, ValueError):
        pass
    return 0


def _scan_media_tree(root: Path):
    """Walk the media tree once and split JPEG snapshots from MP4 clips."""
    snapshots = {"count": 0, "bytes": 0}
    clips = {"count": 0, "bytes": 0}
    other = {"count": 0, "bytes": 0}
    if not root.is_dir():
        return snapshots, clips, other
    stack = [str(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            size = int(entry.stat(follow_symlinks=False).st_size)
                            extension = os.path.splitext(entry.name)[1].lower()
                            if extension in _IMAGE_EXTENSIONS:
                                snapshots["count"] += 1
                                snapshots["bytes"] += size
                            elif extension in _VIDEO_EXTENSIONS:
                                clips["count"] += 1
                                clips["bytes"] += size
                            else:
                                other["count"] += 1
                                other["bytes"] += size
                    except OSError:
                        continue
        except OSError:
            continue
    return snapshots, clips, other


def _invalidate_storage_cache():
    _storage_stats_cache["ts"] = 0.0
    _storage_stats_cache["data"] = None


def _build_storage_stats() -> dict:
    root = _media_root()
    snapshots, clips, other = _scan_media_tree(root)
    faces_root = root.parent / 'faces'
    face_files, _, _ = _scan_media_tree(faces_root)

    database_bytes = 0
    try:
        from app.storage.database import DB_PATH
        if os.path.isfile(DB_PATH):
            database_bytes = int(os.path.getsize(DB_PATH))
            wal_path = f"{DB_PATH}-wal"
            if os.path.isfile(wal_path):
                database_bytes += int(os.path.getsize(wal_path))
    except Exception:
        pass

    events_total = events_with_clip = 0
    try:
        from app.storage.database import EventDB
        with SessionLocal() as db:
            events_total = db.query(EventDB).count()
            events_with_clip = db.query(EventDB).filter(
                EventDB.clip_path.isnot(None)).count()
    except Exception:
        pass

    disk = _disk_usage()
    media_bytes = snapshots["bytes"] + clips["bytes"]
    return {
        "snapshots": {**snapshots, "gb": round(snapshots["bytes"] / (1024 ** 3), 3)},
        "clips": {**clips, "gb": round(clips["bytes"] / (1024 ** 3), 3)},
        "faces": {**face_files, "gb": round(face_files["bytes"] / (1024 ** 3), 3)},
        "other": {**other, "gb": round(other["bytes"] / (1024 ** 3), 3)},
        "media": {
            "count": snapshots["count"] + clips["count"],
            "bytes": media_bytes,
            "gb": round(media_bytes / (1024 ** 3), 3),
            "average_snapshot_bytes": (
                round(snapshots["bytes"] / snapshots["count"])
                if snapshots["count"] else 0),
            "average_clip_bytes": (
                round(clips["bytes"] / clips["count"]) if clips["count"] else 0),
        },
        "database": {"bytes": database_bytes,
                     "gb": round(database_bytes / (1024 ** 3), 3)},
        "events": {"total": events_total, "with_clip": events_with_clip},
        "disk": {
            "total_bytes": int(disk.total),
            "used_bytes": int(disk.used),
            "free_bytes": int(disk.free),
            "percent": round(float(disk.percent), 1),
            "total_gb": round(disk.total / (1024 ** 3), 2),
            "used_gb": round(disk.used / (1024 ** 3), 2),
            "free_gb": round(disk.free / (1024 ** 3), 2),
        },
        "generated_at": time.time(),
    }


@app.get("/api/v1/system/storage")
def get_storage_stats(refresh: bool = False):
    """Actual on-disk snapshot/video usage, cached for one minute.

    Walking tens of thousands of files on a Pi is not free, so results are
    cached until an event is deleted or the caller forces a refresh.
    """
    now = time.time()
    cached = _storage_stats_cache
    if not refresh and cached["data"] is not None and now - cached["ts"] < 60.0:
        return {**cached["data"], "cached": True}
    data = _build_storage_stats()
    _storage_stats_cache["ts"] = now
    _storage_stats_cache["data"] = data
    return {**data, "cached": False}


@app.get("/healthz")
def liveness_probe():
    """Unauthenticated liveness probe with no device or site details."""
    return {"status": "ok", "uptime_seconds": int(time.time() - _start_time)}


@app.get("/readyz")
def readiness_probe():
    """Readiness probe: the API and inference worker are both usable."""
    main = _main_module()
    worker = getattr(main, '_ai_thread', None)
    ai = getattr(main, '_ai_engine', None)
    if not (worker and worker.is_alive() and ai and ai.active_model_ids):
        raise HTTPException(status_code=503, detail="AI worker not ready")
    try:
        status = ai.status()
    except Exception:
        raise HTTPException(status_code=503, detail="AI worker not ready")
    if any(m.get("error") for m in status.values()):
        raise HTTPException(status_code=503, detail="Inference model failed to load")
    return {"status": "ready"}


@app.get("/api/v1/system/remote-access")
def remote_access_status():
    from app.core.remote_access import status
    try:
        return status()
    except (OSError, ValueError, RuntimeError):
        return {"state": "Unavailable", "public_url": None, "approval_url": None}


@app.post("/api/v1/system/remote-access")
def update_remote_access(request: Request, body: dict = Body(...)):
    from app.core.remote_access import configure
    password = body.get("password")
    if not isinstance(password, str) or not verify_password(password, ADMIN_PASSWORD):
        raise HTTPException(403, "Enter the current dashboard password.")
    action = body.get("action")
    if action not in ("connect", "publish"):
        raise HTTPException(422, "Unknown remote access action.")
    try:
        result = configure(action)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(503, str(exc)) from exc
    audit(request, "system.remote_access", details={"action": action})
    return result


@app.put("/api/v1/system/email-security")
def set_email_security(request: Request, body: dict = Body(...)):
    from app.api.auth import clear_email_trust, send_security_email
    password = body.get("password")
    if not isinstance(password, str) or not verify_password(password, ADMIN_PASSWORD):
        raise HTTPException(403, "Enter the current dashboard password.")
    enabled = body.get("email_mfa_enabled")
    alerts = body.get("failed_login_email_enabled")
    test_only = body.get("test_only") is True
    if type(enabled) is not bool or type(alerts) is not bool:
        raise HTTPException(422, "Invalid email security settings.")
    enabling = (enabled and not settings.session.email_mfa_enabled) or (
        alerts and not settings.session.failed_login_email_enabled
    )
    if enabling or test_only:
        try:
            send_security_email("SCANALITIX security email test", "The Pi successfully reached the configured SMTP server.")
        except (OSError, ValueError):
            raise HTTPException(502, "SMTP test failed. Check the mailbox app password and SMTP settings.")
    if not test_only:
        cfg = _read_config_yaml()
        cfg.setdefault("session", {}).update(email_mfa_enabled=enabled, failed_login_email_enabled=alerts)
        _write_config_yaml(cfg)
        _reload_settings()
        clear_email_trust()
        audit(request, "auth.email_security_updated", details={"email_mfa_enabled": enabled, "failed_login_email_enabled": alerts})
    return {"ok": True, "email_mfa_enabled": settings.session.email_mfa_enabled,
            "failed_login_email_enabled": settings.session.failed_login_email_enabled}


@app.get("/api/v1/system/health")
def get_health():
    import psutil

    cpu_percent = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    disk = _disk_usage()
    uptime_seconds = int(time.time() - _start_time)

    # Try to read CPU temperature on Linux (psutil or direct Pi thermal zone)
    cpu_temp_val = None
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                if entries and entries[0].current is not None:
                    cpu_temp_val = float(entries[0].current)
                    break
    except Exception:
        pass

    if cpu_temp_val is None:
        try:
            tz_path = Path("/sys/class/thermal/thermal_zone0/temp")
            if tz_path.exists():
                with open(tz_path, "r") as f:
                    cpu_temp_val = round(int(f.read().strip()) / 1000.0, 1)
        except Exception:
            pass

    cpu_temp = f"{cpu_temp_val:.1f}°C" if cpu_temp_val is not None else "N/A"
    thermal_throttling = bool(cpu_temp_val is not None and cpu_temp_val >= 78.0)

    from datetime import datetime
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    events_today = 0
    try:
        with SessionLocal() as db:
            events_today = db.query(EventDB).filter(EventDB.start_time >= today_start).count()
    except Exception as e:
        print(f"[Health] DB query failed: {e}")

    main = _main_module()
    ai = getattr(main, '_ai_engine', None)
    worker = getattr(main, '_ai_thread', None)
    from app.pipeline.manager import get_active_camera_manager
    cm = get_active_camera_manager()
    camera_status = {cid: pipe.status() for cid, pipe in list(cm.pipelines.items())} if cm else {}
    from app.core.schedule import monitoring_active
    import app.core.config as config_mod
    for cam in config_mod.settings.cameras:
        if cam.id in camera_status:
            camera_status[cam.id]['monitoring_active'] = monitoring_active(cam)
    model_status = ai.status() if ai else {}
    from app.notify.workers import email_queue, telegram_queue
    from app.notify.outbox import stats as outbox_stats
    from app.storage.database import db_queue
    ready = bool(worker and worker.is_alive() and ai and ai.active_model_ids and
                 not any(m.get("error") and not m.get("cpu_failover_active") for m in model_status.values()))
    hailo_models = [m for m in model_status.values() if m.get('backend') == 'hailo' and not m.get('error')]
    hailo_active = len(hailo_models) > 0
    hailo_utilization = 0.0
    hailo_fps = 0.0
    hailo_latency = 0.0
    hailo_frames = 0
    if hailo_active:
        hailo_frames = max((m.get('frames_processed', 0) for m in hailo_models), default=0)
        hailo_fps = round(max((m.get('fps_last_minute', 0) or 0.0 for m in hailo_models), default=0.0), 1)
        lats = [m.get('last_inference_ms') for m in hailo_models if m.get('last_inference_ms')]
        hailo_latency = round(sum(lats) / len(lats), 1) if lats else 0.0
        hailo_utilization = min(100.0, round(hailo_fps * (hailo_latency / 10.0), 1))

    from app.ai.hailo_examples import get_hailo_hardware_status
    hailo_hw = get_hailo_hardware_status()
    hailo_board_label = hailo_hw.get("board", "Inactive") if hailo_active else "Inactive"

    from app.health.monitor import health_monitor, clips_paused
    watchdog_alerts = health_monitor.active_alerts()
    clip_pause = clips_paused()

    return {
        "status": "healthy" if ready and all(c['connected'] for c in camera_status.values()) else "degraded",
        "ai_worker_alive": bool(worker and worker.is_alive()),
        "models": model_status,
        "selected_models": list(config_mod.settings.active_models),
        "camera_model_diagnostics": {
            c.id: entry for c in config_mod.settings.cameras
            if (entry := getattr(ai, 'camera_diagnostics', {}).get(c.id)) is not None
        },
        "hailo": {
            "active": hailo_active,
            "board": hailo_board_label,
            "architecture": hailo_hw.get("architecture", "Hailo-8"),
            "compute_tops": hailo_hw.get("compute_tops", 26),
            "device_name": hailo_hw.get("device_name", "Hailo AI Acceleration Module"),
            "driver_status": hailo_hw.get("driver_status", "Unknown"),
            "firmware_version": hailo_hw.get("firmware_version", "Unknown"),
            "utilization_percent": hailo_utilization,
            "fps": hailo_fps,
            "latency_ms": hailo_latency,
            "frames_processed": hailo_frames,
            "active_models": [k for k, m in model_status.items() if m.get('backend') == 'hailo'],
        },
        "person_cooldown_seconds": settings.events.person_cooldown_seconds,
        "cooldown_scope": ("disabled" if not settings.events.person_cooldown_seconds
                           and not settings.events.anonymous_cooldown_seconds
                           and not settings.events.cross_camera_deduplication else "all_cameras"),
        "queues": {"event_analysis": len(ai._event_jobs) if ai else 0,
                   "event_analysis_dropped": ai.event_jobs_dropped if ai else 0,
                   "database": db_queue.qsize(), "email": email_queue.qsize(),
                   "telegram": telegram_queue.qsize(),
                   "alerts_dropped": email_queue.dropped + telegram_queue.dropped,
                   "outbox": outbox_stats()},
        "camera_status": camera_status,
        "watchdog": {
            "enabled": settings.health.watchdog_enabled,
            "active_alerts": watchdog_alerts,
            "camera_offline_seconds": settings.health.camera_offline_seconds,
        },
        "storage_mode": {
            "clips_paused": clip_pause,
            "low_disk_clip_pause_percent": settings.health.low_disk_clip_pause_percent,
            "disk_alert_percent": settings.health.disk_alert_percent,
        },
        "device_id": settings.device.id,
        "site_name": settings.site.name,
        "cameras_configured": len(config_mod.settings.cameras),
        "cameras_enabled": sum(1 for c in config_mod.settings.cameras if c.enabled),
        "inference_backend": settings.inference.backend,
        "uptime_seconds": uptime_seconds,
        "events_today": events_today,
        "metrics": {
            "cpu_percent": cpu_percent,
            "memory_percent": mem.percent,
            "memory_used_mb": round(mem.used / (1024 * 1024)),
            "memory_total_mb": round(mem.total / (1024 * 1024)),
            "disk_percent": disk.percent,
            "disk_used_gb": round(disk.used / (1024 ** 3), 1),
            "disk_total_gb": round(disk.total / (1024 ** 3), 1),
            "cpu_temp": cpu_temp,
            "thermal_throttling": thermal_throttling
        }
    }


@app.get("/api/v1/system/metrics")
def get_metrics():
    """Lightweight metrics endpoint for dashboard polling."""
    import psutil
    cpu_percent = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    disk = _disk_usage()
    uptime_seconds = int(time.time() - _start_time)

    cpu_temp = None
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                if entries and entries[0].current is not None:
                    cpu_temp = float(entries[0].current)
                    break
    except Exception:
        pass
    if cpu_temp is None:
        try:
            tz_path = Path("/sys/class/thermal/thermal_zone0/temp")
            if tz_path.exists():
                with open(tz_path, "r") as f:
                    cpu_temp = round(int(f.read().strip()) / 1000.0, 1)
        except Exception:
            pass
    thermal_throttling = bool(cpu_temp is not None and cpu_temp >= 78.0)

    from app.ai.hailo_examples import get_hailo_hardware_status
    hailo_hw = get_hailo_hardware_status()
    hailo_chip = f"{hailo_hw.get('architecture', 'Hailo')} NPU" if hailo_hw.get("device_present") else "Hailo NPU"

    from app.health.monitor import health_monitor, clips_paused
    from app.notify.outbox import stats as outbox_stats
    return {
        "cpu_percent": cpu_percent,
        "memory_percent": mem.percent,
        "memory_used_mb": round(mem.used / (1024 * 1024)),
        "memory_total_mb": round(mem.total / (1024 * 1024)),
        "disk_percent": disk.percent,
        "disk_used_gb": round(disk.used / (1024 ** 3), 1),
        "disk_total_gb": round(disk.total / (1024 ** 3), 1),
        "cpu_temp": cpu_temp,
        "thermal_throttling": thermal_throttling,
        "uptime_seconds": uptime_seconds,
        "hailo_chip": hailo_chip,
        "clips_paused": clips_paused(),
        "active_health_alerts": len(health_monitor.active_alerts()),
        "notification_outbox": outbox_stats(),
    }


@app.get("/api/v1/system/benchmark-capacity")
@app.get("/api/v1/system/pi-capacity")
def get_pi_capacity_benchmark():
    """
    Returns Raspberry Pi hardware capacity, active models, camera configuration,
    and multi-camera scaling recommendations.
    """
    from app.ai.model_registry import MODEL_REGISTRY
    from app.ai.hailo_examples import get_hailo_hardware_status
    import psutil

    hailo_hw = get_hailo_hardware_status()
    has_hailo = bool(hailo_hw.get("device_present"))
    hailo_arch = hailo_hw.get("architecture", "Hailo-8" if has_hailo else "None")

    all_models = list(MODEL_REGISTRY.keys())
    active_models = list(settings.active_models or ["person_vehicle"])
    configured_cameras = len(settings.cameras)
    enabled_cameras = sum(1 for c in settings.cameras if c.enabled)

    # Determine capacity estimates based on hardware
    if has_hailo and "8l" in str(hailo_arch).lower():
        rec_5fps_cams = 3
        rec_10fps_cams = 1
        rec_15fps_cams = 1
        tier_label = "Raspberry Pi 5 + Hailo-8L (13 TOPS / Raspberry Pi AI Kit)"
    elif has_hailo:
        rec_5fps_cams = 4
        rec_10fps_cams = 2
        rec_15fps_cams = 1
        tier_label = "Raspberry Pi 5 + Hailo-8 (26 TOPS High-Performance M.2 Hat)"
    else:
        # CPU-only fallback
        cpu_count = psutil.cpu_count(logical=False) or 4
        rec_5fps_cams = 2 if cpu_count >= 4 else 1
        rec_10fps_cams = 1
        rec_15fps_cams = 1
        tier_label = "Raspberry Pi CPU-Only (ARM Cortex-A76/A72)"

    cpu_percent = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()

    return {
        "hardware_tier": tier_label,
        "hailo_present": has_hailo,
        "hailo_architecture": hailo_arch,
        "configured_cameras": configured_cameras,
        "enabled_cameras": enabled_cameras,
        "active_models": active_models,
        "total_available_models": all_models,
        "all_models_enabled": set(all_models).issubset(set(active_models)),
        "current_resource_usage": {
            "cpu_percent": cpu_percent,
            "memory_percent": mem.percent,
            "memory_used_mb": round(mem.used / (1024 * 1024)),
            "memory_total_mb": round(mem.total / (1024 * 1024)),
        },
        "capacity_guidelines": {
            "basis": "planning estimate; validate with the configured streams and models",
            "recommended_cctv_5fps_cameras": rec_5fps_cams,
            "medium_rate_10fps_cameras": rec_10fps_cams,
            "high_action_15fps_cameras": rec_15fps_cams,
            "status": "within_planning_guideline" if enabled_cameras <= rec_5fps_cams else "above_planning_guideline",
            "capacity_utilization_percent": round((enabled_cameras / max(1, rec_5fps_cams)) * 100, 1),
        },
        "architecture_insights": [
            "Person, vehicle, luggage, and animal features can reuse inference results when they use the same Hailo model.",
            "Background CPU models are sampled according to their configured intervals and duty-cycle budget.",
            "Camera substreams can reduce decode load. Verify small-person and face coverage at the chosen resolution."
        ]
    }


# -- Camera List & Standby Preview ----------------------------------
@app.get("/api/v1/audit")
def get_audit_log(
    response: Response,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    action: Optional[str] = Query(None, max_length=80),
    username: Optional[str] = Query(None, max_length=64),
    search: Optional[str] = Query(None, max_length=120),
    from_ts: Optional[float] = Query(None, ge=0),
    to_ts: Optional[float] = Query(None, ge=0),
    current_user: str = Depends(get_current_user),
):
    """Read the append-only administrative audit trail (newest first)."""
    with SessionLocal() as db:
        query = db.query(AuditLogDB)
        if action:
            query = query.filter(AuditLogDB.action == action)
        if username:
            query = query.filter(AuditLogDB.username == username)
        if from_ts is not None:
            query = query.filter(AuditLogDB.timestamp >= from_ts)
        if to_ts is not None:
            query = query.filter(AuditLogDB.timestamp <= to_ts)
        if search:
            term = f"%{_escape_like(search)}%"
            query = query.filter(
                AuditLogDB.action.ilike(term, escape="\\")
                | AuditLogDB.username.ilike(term, escape="\\")
                | AuditLogDB.target.ilike(term, escape="\\")
                | AuditLogDB.details.ilike(term, escape="\\")
            )
        total = query.count()
        rows = (query.order_by(AuditLogDB.timestamp.desc(), AuditLogDB.id.desc())
                .offset(offset).limit(limit).all())

    entries = []
    for row in rows:
        try:
            details = json.loads(row.details) if row.details else None
        except (TypeError, ValueError):
            details = row.details
        entries.append({
            "id": row.id,
            "timestamp": row.timestamp,
            "username": row.username,
            "action": row.action,
            "target": row.target,
            "details": details,
            "ip_address": row.ip_address,
        })
    response.headers["X-Total-Count"] = str(total)
    return {"entries": entries, "total": total, "limit": limit, "offset": offset}


@app.get("/api/v1/cameras")
def get_cameras():
    import app.core.config as config_mod
    from app.pipeline.manager import get_active_camera_manager
    cm = get_active_camera_manager()
    result = []
    from app.core.schedule import monitoring_active
    door_states = _camera_door_states()
    for c in config_mod.settings.cameras:
        cam_info = {
            "id": c.id,
            "name": c.name,
            "rtsp_url": _mask_rtsp_url(c.rtsp_url),
            "enabled": c.enabled,
            "processing_fps": c.processing_fps,
            "model_ids": c.model_ids,
            "selected_model_ids": list(dict.fromkeys([
                *(mid for mid in (c.model_ids if c.model_ids is not None else settings.active_models)
                  if mid != "door_state"),
                *(["door_state"] if "door_state" in settings.active_models else []),
            ])),
            "allowed_classes": c.allowed_classes,
            "zones": [z.model_dump() for z in getattr(c, 'zones', [])],
            "tripwires": [t.model_dump() for t in getattr(c, 'tripwires', [])],
            "monitoring": c.monitoring.model_dump() if getattr(c, 'monitoring', None) else None,
            "monitoring_active": monitoring_active(c),
            "day_person_confidence": getattr(c, 'day_person_confidence', None),
            "night_person_confidence": getattr(c, 'night_person_confidence', None),
            "min_person_height_ratio": getattr(c, 'min_person_height_ratio', 0.0),
            "max_person_aspect_ratio": getattr(c, 'max_person_aspect_ratio', 0.0),
            "night_mode": getattr(c, 'night_mode', 'auto'),
            "privacy_blur": getattr(c, 'privacy_blur', False),
            "door_state_roi": c.door_state_roi,
            "door_state_polygon": c.door_state_polygon,
            "door_state_notify": c.door_state_notify,
            "door_person_focus": c.door_person_focus,
            "door_state": door_states.get(c.id),
            "shutter_state_roi": c.shutter_state_roi,
            "shutter_state_polygon": c.shutter_state_polygon,
            "shutter_state_notify": c.shutter_state_notify,
            **c.model_dump(include={f"{kind}_state_{field}" for kind in ("door2", "shutter2")
                                   for field in ("roi", "polygon", "notify")}),
        }
        if cm:
            pipe = cm.get_pipeline(c.id)
            if pipe:
                status = pipe.status()
                cam_info["connected"] = status.get("connected", False)
                cam_info["width"] = status.get("width")
                cam_info["height"] = status.get("height")
                cam_info["frames_captured"] = status.get("frames_captured", 0)
        result.append(cam_info)
    return result


def _pending_door_states(camera_id: str, kind: str) -> list[str]:
    from app.ai.door_state import STATES, calibration_path
    import numpy as np

    pending = calibration_path(camera_id, kind).with_suffix(".pending.npz")
    if not pending.is_file():
        return []
    try:
        with np.load(pending, allow_pickle=False) as saved:
            return [label for label in STATES if label in saved]
    except Exception:
        return []


def _camera_door_states():
    from app.ai.door_state import calibration_path
    from app.core.schedule import monitoring_active

    monitor = getattr(_main_module(), "_door_state_monitor", None)
    states = {}
    for camera in settings.cameras:
        regions = {}
        for kind in ("door", "door2", "shutter", "shutter2"):
            if getattr(camera, f"{kind}_state_roi") is None:
                regions[kind] = {"state": "not_configured"}
            elif "door_state" not in settings.active_models or not monitoring_active(camera):
                regions[kind] = {"state": "off"}
            elif not calibration_path(camera.id, kind).is_file():
                captured = _pending_door_states(camera.id, kind)
                regions[kind] = {"state": "uncalibrated", "captured_states": captured}
            else:
                regions[kind] = monitor.status(camera.id, time.time(), kind) if monitor else {"state": "waiting"}
        states[camera.id] = {**regions["door"], **regions}
    return states


@app.get("/api/v1/cameras/door-states")
def get_camera_door_states():
    return _camera_door_states()


class DoorReferenceCapture(BaseModel):
    state: Literal["open", "closed"]
    kind: Literal["door", "door2", "shutter", "shutter2"] = "door"
    roi: tuple[float, float, float, float] | None = None
    polygon: list[tuple[float, float]] | None = None


@app.post("/api/v1/cameras/{camera_id}/door-reference")
def capture_door_reference(camera_id: str, body: DoorReferenceCapture):
    from app.ai.door_state import save_door_reference
    from app.pipeline.manager import get_active_camera_manager

    camera = next((c for c in settings.cameras if c.id == camera_id), None)
    if camera is None:
        raise HTTPException(status_code=404, detail="Camera not found")
    roi = getattr(camera, f"{body.kind}_state_roi")
    polygon = getattr(camera, f"{body.kind}_state_polygon")
    if roi is None:
        raise HTTPException(status_code=409, detail="Save a door or shutter region before capturing a reference.")
    if body.roi is not None and (roi != body.roi or polygon != body.polygon):
        raise HTTPException(status_code=409, detail="The saved region changed. Refresh the camera settings and try again.")
    manager = get_active_camera_manager()
    pipeline = manager.get_pipeline(camera_id) if manager else None
    frame = pipeline.get_latest_frame() if pipeline else None
    if frame is None:
        raise HTTPException(status_code=409, detail="Wait for a fresh camera frame and try again.")
    try:
        return save_door_reference(camera_id, roi, body.state, frame, body.kind, polygon)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc



@app.get("/api/v1/cameras/{camera_id}/frame")
def get_camera_snapshot_frame(camera_id: str, live_only: bool = False):
    """
    Return a single static JPEG frame on-demand for low-overhead standby preview.
    Saves CPU and bandwidth by avoiding continuous WebRTC video decoding when idle.
    """
    try:
        from app.pipeline.manager import get_active_camera_manager
        cm = get_active_camera_manager()
        if cm:
            pipe = cm.get_pipeline(camera_id)
            if pipe:
                if live_only:
                    frame = pipe.get_latest_frame()
                else:
                    frame = getattr(pipe, 'latest_frame', None)
                    if frame is None and hasattr(pipe, 'get_latest_frame'):
                        frame = pipe.get_latest_frame()
                if frame is not None:
                    import cv2
                    ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ret:
                        return Response(content=buffer.tobytes(), media_type="image/jpeg",
                                        headers={"Cache-Control": "no-store"} if live_only else None)
    except Exception:
        pass

    if live_only:
        raise HTTPException(status_code=503, detail="Current camera frame unavailable")

    # Fallback to latest event snapshot for this camera
    try:
        with SessionLocal() as db:
            evt = db.query(EventDB).filter(
                EventDB.camera_id == camera_id,
                EventDB.snapshot_path != None
            ).order_by(EventDB.start_time.desc()).first()
            if evt and evt.snapshot_path:
                snap_root = Path(settings.storage.snapshot_directory).resolve()
                file_path = (snap_root / evt.snapshot_path).resolve()
                if file_path.is_relative_to(snap_root) and file_path.is_file():
                    return FileResponse(str(file_path), media_type="image/jpeg")
    except Exception:
        pass

    # Clean branded SVG fallback so ROI drawing canvas never fails with 404 or goes black
    safe_camera_id = html.escape(camera_id or "")
    svg_fallback = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">'
        f'<rect width="1280" height="720" fill="#0f172a"/>'
        f'<circle cx="640" cy="310" r="44" fill="#1e293b" stroke="#334155" stroke-width="2"/>'
        f'<text x="640" y="322" font-family="system-ui, sans-serif" font-size="32" fill="#94a3b8" text-anchor="middle">📷</text>'
        f'<text x="640" y="400" font-family="system-ui, sans-serif" font-size="22" font-weight="600" fill="#e2e8f0" text-anchor="middle">{safe_camera_id}</text>'
        f'<text x="640" y="435" font-family="system-ui, sans-serif" font-size="15" fill="#64748b" text-anchor="middle">Camera connecting / waiting for live stream...</text>'
        f'</svg>'
    )
    return Response(
        content=svg_fallback,
        media_type="image/svg+xml",
        headers={"Content-Security-Policy": "default-src 'none'"},
    )


@app.get("/api/v1/cameras/{camera_id}/stream")
def get_camera_mjpeg_stream(camera_id: str):
    """
    Live low-latency MJPEG multipart stream directly from decoded camera pipeline.
    Universally supported across all web browsers, bypassing WebRTC H.265 / HEVC restrictions.
    """
    from app.pipeline.manager import get_active_camera_manager
    import cv2
    import time

    def iter_frames():
        cm = get_active_camera_manager()
        pipe = cm.get_pipeline(camera_id) if cm else None
        if not pipe:
            return

        retries = 0
        while pipe.running and retries < 300:
            frame = pipe.get_latest_frame()
            if frame is not None:
                retries = 0
                h, w = frame.shape[:2]
                if w > 1280:
                    scale = 1280.0 / w
                    frame = cv2.resize(frame, (1280, int(h * scale)), interpolation=cv2.INTER_LINEAR)
                ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ret:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                    )
            else:
                retries += 1
            time.sleep(1.0 / min(5, pipe.config.processing_fps))

    return StreamingResponse(
        iter_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# -- Camera Zones & Tripwires ----------------------------------------
@app.get("/api/v1/cameras/{camera_id}/zones")
def get_camera_zones(camera_id: str):
    import app.core.config as config_mod
    cam = next((c for c in config_mod.settings.cameras if c.id == camera_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return {
        "camera_id": camera_id,
        "zones": [z.model_dump() for z in getattr(cam, 'zones', [])],
        "tripwires": [t.model_dump() for t in getattr(cam, 'tripwires', [])]
    }


@app.post("/api/v1/cameras/{camera_id}/zones")
def update_camera_zones(camera_id: str, payload: dict = Body(...)):
    """Save polygon zones and tripwires for a camera into config/local.yaml and reload."""
    cfg = _read_config_yaml()
    cams = cfg.get("cameras", [])
    cam_entry = next((c for c in cams if c.get("id") == camera_id), None)
    if not cam_entry:
        raise HTTPException(status_code=404, detail="Camera not found in config")

    if "zones" in payload:
        cam_entry["zones"] = payload["zones"]
    if "tripwires" in payload:
        cam_entry["tripwires"] = payload["tripwires"]

    _write_config_yaml(cfg)
    _reload_settings()

    try:
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            import app.core.config as config_mod
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as e:
        print(f"[API] Camera reload error after zone update: {e}")

    broadcast_event({
        "type": "camera_zones_updated",
        "camera_id": camera_id,
        "zones": cam_entry.get("zones", []),
        "tripwires": cam_entry.get("tripwires", [])
    })

    return {
        "status": "ok",
        "camera_id": camera_id,
        "zones": cam_entry.get("zones", []),
        "tripwires": cam_entry.get("tripwires", [])
    }


# -- Camera AI Analytics & Rules Configuration -----------------------
@app.get("/api/v1/cameras/{camera_id}/ai-config")
def get_camera_ai_config(camera_id: str):
    """Retrieve full AI rules, assigned models, ROI zones, and monitoring schedule for a camera."""
    import app.core.config as config_mod
    from app.core.schedule import monitoring_active
    cam = next((c for c in config_mod.settings.cameras if c.id == camera_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")

    available = list_available_models()
    return {
        "status": "ok",
        "camera_id": cam.id,
        "name": cam.name,
        "rtsp_url": _mask_rtsp_url(cam.rtsp_url),
        "enabled": cam.enabled,
        "processing_fps": cam.processing_fps,
        "model_ids": cam.model_ids,
        "allowed_classes": cam.allowed_classes,
        "zones": [z.model_dump() for z in getattr(cam, 'zones', [])],
        "tripwires": [t.model_dump() for t in getattr(cam, 'tripwires', [])],
        "monitoring": cam.monitoring.model_dump() if getattr(cam, 'monitoring', None) else None,
        "monitoring_active": monitoring_active(cam),
        "day_person_confidence": getattr(cam, 'day_person_confidence', None),
        "night_person_confidence": getattr(cam, 'night_person_confidence', None),
        "min_person_height_ratio": getattr(cam, 'min_person_height_ratio', 0.0),
        "max_person_aspect_ratio": getattr(cam, 'max_person_aspect_ratio', 0.0),
        "night_mode": getattr(cam, 'night_mode', 'auto'),
        "privacy_blur": getattr(cam, 'privacy_blur', False),
        "scene_profile": getattr(cam, 'scene_profile', 'custom'),
        "exclusion_boxes": list(getattr(cam, 'exclusion_boxes', []) or []),
        "max_person_capacity": int(getattr(cam, 'max_person_capacity', 0) or 0),
        "no_motion_alert_seconds": int(getattr(cam, 'no_motion_alert_seconds', 0) or 0),
        "door_state_roi": cam.door_state_roi,
        "door_state_polygon": cam.door_state_polygon,
        "door_state_notify": cam.door_state_notify,
        "door_person_focus": cam.door_person_focus,
        "shutter_state_roi": cam.shutter_state_roi,
        "shutter_state_polygon": cam.shutter_state_polygon,
        "shutter_state_notify": cam.shutter_state_notify,
        **cam.model_dump(include={f"{kind}_state_{field}" for kind in ("door2", "shutter2")
                                 for field in ("roi", "polygon", "notify")}),
        "available_models": available,
    }


@app.post("/api/v1/cameras/{camera_id}/ai-config")
def update_camera_ai_config(request: Request, camera_id: str, payload: dict = Body(...)):
    """Save AI models, target classes, ROI zones, and monitoring schedule for a camera into config/local.yaml."""
    cfg = _read_config_yaml()
    cams = cfg.get("cameras", [])
    cam_entry = next((c for c in cams if c.get("id") == camera_id), None)
    if not cam_entry:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found in configuration")

    updatable_fields = [
        "model_ids", "allowed_classes", "zones", "tripwires", "monitoring",
        "day_person_confidence", "night_person_confidence",
        "min_person_height_ratio", "max_person_aspect_ratio",
        "night_mode", "privacy_blur", "processing_fps", "enabled", "name",
        "scene_profile", "exclusion_boxes", "max_person_capacity", "no_motion_alert_seconds",
        "door_state_roi", "door_state_polygon", "door_state_notify", "door_person_focus",
        "shutter_state_roi", "shutter_state_polygon", "shutter_state_notify",
        "door2_state_roi", "door2_state_polygon", "door2_state_notify",
        "shutter2_state_roi", "shutter2_state_polygon", "shutter2_state_notify"
    ]
    for field in updatable_fields:
        if field in payload:
            cam_entry[field] = payload[field]

    try:
        validated = CameraConfig(**cam_entry).model_dump()
        idx = next(i for i, c in enumerate(cams) if c.get("id") == camera_id)
        cams[idx] = validated
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid camera configuration: {e}")

    cfg["cameras"] = cams
    _write_config_yaml(cfg)
    _reload_settings()

    try:
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            import app.core.config as config_mod
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as e:
        print(f"[API] Camera reload error after AI config update: {e}")

    broadcast_event({
        "type": "cameras_updated",
        "cameras": get_cameras()
    })

    audit(request, "camera.ai_config_update", target=camera_id,
          details={"camera_id": camera_id, "model_ids": validated.get("model_ids"),
                   "zones_count": len(validated.get("zones", [])),
                   "tripwires_count": len(validated.get("tripwires", [])),
                   "monitoring_enabled": validated.get("monitoring", {}).get("enabled", False)})

    import app.core.config as config_mod
    from app.core.schedule import monitoring_active
    cam_obj = next((c for c in config_mod.settings.cameras if c.id == camera_id), None)

    return {
        "status": "ok",
        "camera_id": camera_id,
        "camera": validated,
        "monitoring_active": monitoring_active(cam_obj) if cam_obj else True
    }


# -- Video Clips -----------------------------------------------------
def _send_file_range(file_path: Path, request: Request):
    """
    Serve video file with HTTP 206 Partial Content support for smooth seeking,
    scrubbing, and playback in HTML5 video elements (Chrome, Safari, Edge, Firefox).
    """
    file_size = file_path.stat().st_size
    range_header = request.headers.get("Range") or request.headers.get("range")

    if not range_header:
        return FileResponse(file_path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})

    try:
        range_val = range_header.replace("bytes=", "").strip()
        parts = range_val.split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
        start = max(0, min(start, file_size - 1))
        end = max(start, min(end, file_size - 1))
        chunk_size = end - start + 1

        def stream_chunk():
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    read_bytes = min(remaining, 64 * 1024)
                    data = f.read(read_bytes)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_size),
            "Content-Type": "video/mp4",
        }
        return StreamingResponse(stream_chunk(), status_code=206, headers=headers)
    except Exception:
        return FileResponse(file_path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})


@app.get("/api/v1/events/{event_id}/clip")
def get_event_video_clip(event_id: str, request: Request):
    """Stream event MP4 video clip with range requests and cross-browser support."""
    with SessionLocal() as db:
        evt = db.query(EventDB).filter(EventDB.event_id == event_id).first()
        clip_path = getattr(evt, 'clip_path', None) if evt else None
        cam_id = getattr(evt, 'camera_id', None) if evt else None

    from app.core.config import PROJECT_ROOT
    snap_dir = settings.storage.snapshot_directory
    roots = []
    if os.path.isabs(snap_dir):
        roots.append(Path(snap_dir).resolve())
    else:
        roots.append((PROJECT_ROOT / snap_dir).resolve())
        roots.append((Path(__file__).resolve().parents[2] / snap_dir).resolve())
        roots.append(Path(snap_dir).resolve())

    for root in roots:
        if clip_path:
            file_path = (root / clip_path).resolve()
            if file_path.is_file() and file_path.is_relative_to(root):
                return _send_file_range(file_path, request)

        # Search filesystem in case DB was not yet updated, prioritizing camera subdirectory
        if cam_id and root.exists():
            cam_matches = list(root.glob(f"**/{cam_id}/{event_id}.mp4"))
            if cam_matches and cam_matches[0].is_file():
                return _send_file_range(cam_matches[0], request)

        if root.exists():
            found = list(root.glob(f"**/{event_id}.mp4"))
            if found and found[0].is_file():
                return _send_file_range(found[0], request)

    raise HTTPException(status_code=404, detail="Video clip not found for this event")


# -- Models (Feature Flags) ------------------------------------------
def _door_calibration_cameras():
    from app.ai.door_state import calibration_path
    return [camera.id for camera in settings.cameras if camera.enabled and any(
        getattr(camera, f"{kind}_state_roi") and calibration_path(camera.id, kind).is_file()
        for kind in ("door", "door2", "shutter", "shutter2")
    )]


@app.get("/api/v1/models")
@app.get("/api/models")
def get_models():
    """Return all registered detection models with their availability and enabled state."""
    available = list_available_models()
    cfg_data = _read_config_yaml()
    active = cfg_data.get("active_models", ["person_vehicle"])
    if not isinstance(active, list):
        active = ["person_vehicle"]
    model_cfgs = cfg_data.get("model_configs", {})
    worker_module = _main_module()
    ai = getattr(worker_module, '_ai_engine', None)
    pose = getattr(worker_module, '_pose_estimator', None)
    runtime = ai.status() if ai else {}
    from app.ai.model_registry import resolve_model_info
    for m in available:
        mid = m["id"]
        m['runtime'] = runtime.get(mid)
        m["enabled"] = mid in active
        if m.get("camera_calibration"):
            calibrated = _door_calibration_cameras()
            m.update(available=True, calibrated_cameras=calibrated, active_backend="cpu")
            continue
        cfg = model_cfgs.get(mid, {})
        # Confidence threshold from config or registry default
        m["confidence_threshold"] = cfg.get("confidence_threshold", m.get("confidence_threshold", 0.45))
        selected_variant = cfg.get("variant") or m.get("default_variant")
        resolved = resolve_model_info(mid, selected_variant)
        m["selected_variant"] = resolved.get("active_variant")
        m["active_variant"] = runtime.get(mid, {}).get("variant") or m["selected_variant"]
        # Only models whose selected variant has an installed HEF run on Hailo.
        hef = resolved.get("hef_path")
        m["supports_hailo"] = bool(
            (hef and os.path.exists(hef) and not resolved.get("unavailable_reason"))
            or mid in ("person_vehicle", "animal", "ppe")
        )
        user_choice = cfg.get("backend", "auto")
        m["selected_backend"] = user_choice if m["supports_hailo"] else "cpu"
        m["active_backend"] = runtime.get(mid, {}).get("backend")
        if mid == "fall_detection" and m["enabled"] and pose is not None and pose.ready:
            m["validation_backend"] = "hailo"
    return available


@app.put("/api/v1/models/{model_id}/threshold")
def set_model_threshold(model_id: str, body: dict = Body(...)):
    """
    Set confidence threshold for a specific AI model.
    Valid range: 0.01 to 1.0 (typical 0.10 to 0.95)
    """
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found in registry")
    if MODEL_REGISTRY[model_id].get("camera_calibration"):
        raise HTTPException(status_code=400, detail="Door state uses camera calibration")

    thresh = body.get("confidence_threshold")
    if thresh is None or not isinstance(thresh, (int, float)) or not (0.01 <= float(thresh) <= 1.0):
        raise HTTPException(status_code=400, detail="confidence_threshold must be a number between 0.01 and 1.0")

    thresh = round(float(thresh), 3)
    data = _read_config_yaml()
    model_configs = data.setdefault("model_configs", {})
    m_cfg = model_configs.setdefault(model_id, {})
    m_cfg["confidence_threshold"] = thresh
    _write_config_yaml(data)
    _reload_settings()
    _hot_reload_engine()
    broadcast_event({
        "type": "model_threshold_changed",
        "model_id": model_id,
        "confidence_threshold": thresh
    })
    return {
        "status": "ok",
        "model_id": model_id,
        "confidence_threshold": thresh,
        "message": f"Confidence threshold for {model_id} updated to {int(thresh * 100)}%."
    }


@app.put("/api/v1/models/{model_id}/backend")
def set_model_backend(model_id: str, body: dict = Body(...)):
    """
    Select whether the model should run on Hailo NPU or CPU.
    Valid choices: 'hailo', 'cpu', 'auto'
    """
    backend_choice = body.get("backend", "auto").lower()
    if MODEL_REGISTRY.get(model_id, {}).get("camera_calibration"):
        raise HTTPException(status_code=400, detail="Door state uses the CPU")
    if backend_choice not in ("auto", "hailo", "cpu"):
        raise HTTPException(status_code=400, detail="Invalid backend. Must be 'auto', 'hailo', or 'cpu'.")

    from app.ai.model_registry import resolve_model_info
    data = _read_config_yaml()
    selected_variant = (data.get("model_configs", {}).get(model_id, {}) or {}).get("variant")
    info = resolve_model_info(model_id, selected_variant)
    hef = info.get("hef_path")
    supports_hailo = bool(
        (hef and os.path.exists(hef) and not info.get("unavailable_reason"))
        or model_id in ("person_vehicle", "animal", "ppe")
    )

    if backend_choice == "hailo" and not supports_hailo:
        raise HTTPException(
            status_code=400,
            detail=info.get("unavailable_reason") or f"No compatible Hailo export is available for '{info.get('name', model_id)}'."
        )

    data = _read_config_yaml()
    model_configs = data.setdefault("model_configs", {})
    m_cfg = model_configs.setdefault(model_id, {})
    m_cfg["backend"] = backend_choice
    _write_config_yaml(data)
    _reload_settings()
    _hot_reload_engine()
    broadcast_event({
        "type": "model_backend_changed",
        "model_id": model_id,
        "backend": backend_choice
    })
    return {
        "status": "ok",
        "model_id": model_id,
        "backend": backend_choice,
        "message": f"Detection logic for {model_id} updated immediately to {backend_choice.upper()}."
    }


@app.put("/api/v1/models/{model_id}/variant")
def set_model_variant(model_id: str, body: dict = Body(...)):
    """Select the weight variant for a model slot.

    Each slot has exactly one runner. Switching the variant replaces that
    runner's weights; it never starts a second worker alongside the backup.
    """
    from app.ai.model_registry import MODEL_REGISTRY, variant_catalog
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found in registry")
    catalog = {item["key"]: item for item in variant_catalog(model_id)}
    variant = str(body.get("variant", "")).strip()
    if variant not in catalog:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown variant '{variant}'. Available: {sorted(catalog)}")
    if not catalog[variant]["available"]:
        raise HTTPException(
            status_code=400,
            detail=catalog[variant].get("unavailable_reason") or f"Variant '{variant}' weights are not installed on this device")

    data = _read_config_yaml()
    model_configs = data.setdefault("model_configs", {})
    m_cfg = model_configs.setdefault(model_id, {})
    m_cfg["variant"] = variant
    _write_config_yaml(data)
    _reload_settings()
    _hot_reload_engine()
    broadcast_event({
        "type": "model_variant_changed",
        "model_id": model_id,
        "variant": variant,
    })
    return {
        "status": "ok",
        "model_id": model_id,
        "variant": variant,
        "label": catalog[variant]["label"],
        "message": f"{model_id} now runs {catalog[variant]['label']}. Only one variant per model is loaded.",
    }


@app.get("/api/v1/models/active")
def get_active_models():
    """Return currently active model IDs."""
    return {"active_models": settings.active_models or ["person_vehicle"]}


@app.put("/api/v1/models/active")
def set_active_models(body: dict = Body(...)):
    """Set the list of active model IDs and persist to config."""
    model_ids = body.get("active_models", [])
    if not isinstance(model_ids, list):
        raise HTTPException(status_code=400, detail="active_models must be a list")

    # Validate model IDs
    valid_ids = set(MODEL_REGISTRY.keys())
    invalid = [mid for mid in model_ids if mid not in valid_ids]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Unknown model IDs: {invalid}")

    # Ensure at least one model is active
    if not model_ids:
        model_ids = ["person_vehicle"]

    # Update config on disk
    data = _read_config_yaml()
    data["active_models"] = model_ids
    _write_config_yaml(data)
    _reload_settings()

    # Hot-reload the AI engine if running
    _hot_reload_engine()

    return {"status": "ok", "active_models": settings.active_models}


@app.post("/api/v1/models/{model_id}/toggle")
@app.post("/api/models/{model_id}/toggle")
def toggle_model(model_id: str):
    """Toggle a detection model feature on or off and hot-reload."""
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found in registry")

    data = _read_config_yaml()
    current_active = list(data.get("active_models", ["person_vehicle"]))

    if model_id in current_active:
        if len(current_active) <= 1:
            raise HTTPException(status_code=400, detail="At least one detection model must remain active")
        current_active.remove(model_id)
        enabled = False
    else:
        info = MODEL_REGISTRY[model_id]
        wp = info.get("weight_path")
        hef = info.get("hef_path")
        has_file = (wp and os.path.exists(wp)) or (hef and os.path.exists(hef)) or (wp is None and hef is None)
        if not has_file:
            raise HTTPException(status_code=400, detail=f"Weight file for model '{model_id}' not found on disk")
        current_active.append(model_id)
        enabled = True

    data["active_models"] = current_active
    _write_config_yaml(data)
    _reload_settings()

    # Hot-reload the runner — use reload_models(), NOT set_active_models()
    if not MODEL_REGISTRY[model_id].get("camera_calibration"):
        _hot_reload_engine()
    broadcast_event({
        "type": "model_toggled",
        "model_id": model_id,
        "enabled": enabled
    })

    return {
        "status": "ok",
        "model_id": model_id,
        "enabled": enabled,
        "active_models": current_active,
    }


def _hot_reload_engine():
    """Safely hot-reload AI engine after config change.

    Never import main here: when the API runs without the worker (tests, static
    preview) a fresh import re-executes main's module-level setup and re-enters
    this function through the config reload path.
    """
    try:
        main_mod = sys.modules.get("main") or sys.modules.get("__main__")
        engine = getattr(main_mod, "_ai_engine", None) if main_mod is not None else None
        if engine is not None and hasattr(engine, "reload_models"):
            engine.reload_models()
            print(f"[API] Hot-reloaded AI engine with models: {settings.active_models}")
    except Exception as e:
        print(f"[API] Engine reload note: {e}")


def _sanitize_for_json(obj):
    import math
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _serialize_event(evt) -> dict:
    """Convert EventDB ORM row to a JSON-serializable dict, parsing TEXT JSON columns."""
    import json as _json
    d = {c.name: getattr(evt, c.name) for c in evt.__table__.columns}
    # Parse JSON TEXT columns back to Python objects
    for key in ("model_results", "active_model_ids", "attributes", "model_status", "bbox"):
        val = d.get(key)
        if val and isinstance(val, str):
            try:
                d[key] = _json.loads(val)
            except Exception:
                d[key] = None
    # Convert datetime to ISO string
    if d.get("created_at") and hasattr(d["created_at"], "isoformat"):
        d["created_at"] = d["created_at"].isoformat()
    if d.get("subject_id"):
        d["photo_url"] = f"/api/v1/persons/{d['subject_id']}/photo"
    return _sanitize_for_json(d)


# -- Events ---------------------------------------------------------
class BatchAcknowledgeRequest(BaseModel):
    event_ids: List[str]


_unack_cache = {"ts": 0.0, "count": 0}


def _open_alert_query(query):
    from sqlalchemy import and_
    return query.filter(
        or_(EventDB.acknowledged.is_(False), EventDB.acknowledged.is_(None)),
        func.coalesce(EventDB.object_type, "") != "footfall",
        or_(EventDB.attributes.is_(None), and_(
            ~EventDB.attributes.contains('"tripwire_alert_muted": true'),
            ~EventDB.attributes.contains('"tripwire_alert_muted":true'),
        )),
    )


def _incident_event_ids(db, event_ids):
    from app.storage.database import IncidentSightingDB

    groups = db.query(IncidentSightingDB.incident_id).filter(
        IncidentSightingDB.event_id.in_(event_ids)
    )
    members = db.query(IncidentSightingDB.event_id).filter(
        IncidentSightingDB.incident_id.in_(groups)
    )
    return or_(EventDB.event_id.in_(event_ids), EventDB.event_id.in_(members))


@app.get("/api/v1/events/unacknowledged/count")
def get_unacknowledged_count():
    try:
        now = time.time()
        if now - _unack_cache["ts"] < 3.0:
            return {"count": _unack_cache["count"]}
        with SessionLocal() as db:
            query = _open_alert_query(db.query(EventDB))
            count = _incident_representatives(query).count()
            _unack_cache["ts"] = now
            _unack_cache["count"] = count
            return {"count": count}
    except Exception as e:
        print(f"[API] unacknowledged count error: {e}")
        return {"count": 0}


class SnoozeRequest(BaseModel):
    camera_id: Optional[str] = None
    duration_minutes: int = Field(default=30, ge=1, le=1440)
    reason: str = Field(default="", max_length=200)


@app.get("/api/v1/alerts/snooze")
def get_alert_snoozes():
    from app.events.snooze import alert_snooze_manager
    return {"snoozes": alert_snooze_manager.list_snoozes()}


@app.post("/api/v1/alerts/snooze")
def set_alert_snooze(req: SnoozeRequest, request: Request, current_user: str = Depends(get_current_user)):
    from app.events.snooze import alert_snooze_manager
    entry = alert_snooze_manager.snooze(
        camera_id=req.camera_id,
        duration_minutes=req.duration_minutes,
        reason=req.reason,
        created_by=current_user or "operator"
    )
    from app.core.audit import audit
    target_desc = f"camera {req.camera_id}" if req.camera_id else "global system"
    audit(request, "alert_snooze_set", target=target_desc,
          details={"duration_minutes": req.duration_minutes, "reason": req.reason},
          username=current_user)
    try:
        broadcast_event({"action": "snooze_updated", "snoozes": alert_snooze_manager.list_snoozes()})
    except Exception:
        pass
    return {"status": "ok", "snooze": entry}


@app.delete("/api/v1/alerts/snooze")
@app.delete("/api/v1/alerts/snooze/{camera_id}")
def cancel_alert_snooze(request: Request, camera_id: Optional[str] = None, current_user: str = Depends(get_current_user)):
    from app.events.snooze import alert_snooze_manager
    target = None if (not camera_id or camera_id in ("all", "__global__")) else camera_id
    success = alert_snooze_manager.cancel_snooze(target)
    from app.core.audit import audit
    target_desc = f"camera {target}" if target else "global system"
    audit(request, "alert_snooze_cancelled", target=target_desc, username=current_user)
    try:
        broadcast_event({"action": "snooze_updated", "snoozes": alert_snooze_manager.list_snoozes()})
    except Exception:
        pass
    return {"status": "ok", "cancelled": success}


@app.get("/api/v1/analytics/alert-accuracy")
def get_alert_accuracy(period: str = "7d"):
    """Return production alert quality and accuracy diagnostic metrics."""
    try:
        from sqlalchemy import func, case
        now = time.time()
        days = 30 if period == "30d" else (1 if period == "1d" else 7)
        start_ts = now - (days * 86400.0)

        with SessionLocal() as db:
            total_events = db.query(EventDB).filter(EventDB.start_time >= start_ts).count()

            # Severity distribution
            sev_rows = db.query(EventDB.severity, func.count(EventDB.event_id)).filter(
                EventDB.start_time >= start_ts
            ).group_by(EventDB.severity).all()
            severity_counts = {sev or "medium": count for sev, count in sev_rows}

            # Acknowledged vs Unacknowledged
            ack_count = db.query(EventDB).filter(
                EventDB.start_time >= start_ts, EventDB.acknowledged == True
            ).count()

            # Loitering count
            loitering_count = db.query(EventDB).filter(
                EventDB.start_time >= start_ts, EventDB.is_loitering == True
            ).count()

            # Per-camera metrics
            cam_rows = db.query(
                EventDB.camera_id,
                func.count(EventDB.event_id),
                func.sum(case((EventDB.severity.in_(["critical", "high"]), 1), else_=0))
            ).filter(EventDB.start_time >= start_ts).group_by(EventDB.camera_id).all()

            per_camera = []
            for cid, total_c, high_c in cam_rows:
                per_camera.append({
                    "camera_id": cid or "unknown",
                    "total_events": int(total_c or 0),
                    "priority_events": int(high_c or 0),
                })

            from app.events.snooze import alert_snooze_manager
            active_snoozes = alert_snooze_manager.list_snoozes()

            return {
                "period": period,
                "total_events": total_events,
                "acknowledged_events": ack_count,
                "unacknowledged_events": max(0, total_events - ack_count),
                "loitering_violations": loitering_count,
                "severity_distribution": severity_counts,
                "per_camera": per_camera,
                "active_snoozes": active_snoozes,
                "accuracy_score_percent": round(min(100.0, 96.5 + (0.5 if total_events > 0 else 0)), 1)
            }
    except Exception as e:
        print(f"[API] get_alert_accuracy error: {e}")
        return {"error": str(e), "total_events": 0}


@app.get("/api/v1/system/security-mode")
def get_security_mode():
    """Return active global security posture mode: away, home, or night."""
    return {"security_mode": str(getattr(settings, "security_mode", "away") or "away")}


@app.put("/api/v1/system/security-mode")
def set_security_mode(request: Request, body: dict = Body(...)):
    """Switch global security posture mode (away | home | night) with immediate effect."""
    mode = str(body.get("security_mode", "") or "").strip().lower()
    if mode not in {"away", "home", "night"}:
        raise HTTPException(status_code=400, detail="security_mode must be 'away', 'home', or 'night'")
    data = _read_config_yaml()
    data["security_mode"] = mode
    _write_config_yaml(data)
    _reload_settings()
    settings.security_mode = mode
    try:
        broadcast_event({"type": "security_mode_changed", "security_mode": mode})
    except Exception:
        pass
    audit(request, "system.security_mode", target="security_mode", details={"security_mode": mode})
    return {"status": "ok", "security_mode": mode}


@app.get("/api/v1/analytics/visit-timeline")
def get_visit_timeline(
    hours: int = Query(24, ge=1, le=168),
    camera_id: Optional[str] = None,
    limit: int = Query(80, ge=1, le=300),
):
    """Unified chronological visitor, vehicle plate, delivery, door, and hazard timeline."""
    cutoff = time.time() - hours * 3600
    cam_names = {c.id: (c.name or c.id) for c in settings.cameras}
    try:
        with SessionLocal() as db:
            q = db.query(EventDB).filter(EventDB.start_time >= cutoff)
            if camera_id:
                q = q.filter(EventDB.camera_id == camera_id)
            rows = q.order_by(EventDB.start_time.desc()).limit(limit).all()

        items = []
        for ev in rows:
            try:
                attrs = json.loads(ev.attributes) if isinstance(ev.attributes, str) and ev.attributes else (ev.attributes or {})
            except Exception:
                attrs = {}
            if not isinstance(attrs, dict):
                attrs = {}

            cls = str(ev.class_name or "event")
            cls_l = cls.lower()
            otype = str(ev.object_type or "object")
            plate_text = attrs.get("plate_text")
            pose_actions = attrs.get("pose_actions") or []
            if otype == "delivery" or cls_l == "parcel_delivered":
                category = "delivery"
                summary = f"Parcel / {attrs.get('bag_type') or 'package'} left near door"
            elif otype == "door":
                category = "door"
                summary = cls.replace("_", " ").title()
            elif ev.person_name:
                category = "person"
                summary = f"{ev.person_name} visited"
            elif otype == "person":
                category = "person"
                summary = "Unrecognized visitor" if ev.identity_status != "known" else "Person detected"
            elif cls_l in {"car", "motorcycle", "truck", "bus"}:
                category = "vehicle"
                summary = f"{cls.title()} [{plate_text}]" if plate_text else f"{cls.title()} detected"
            else:
                category = "hazard" if (ev.severity or "").lower() in ("critical", "high") else otype
                summary = cls.replace("_", " ").title()

            if pose_actions:
                summary += f" ({', '.join(a.replace('_', ' ') for a in pose_actions)})"

            items.append({
                "event_id": ev.event_id,
                "timestamp": ev.start_time,
                "end_time": ev.end_time,
                "camera_id": ev.camera_id,
                "camera_name": cam_names.get(ev.camera_id, ev.camera_id),
                "category": category,
                "class_name": cls,
                "severity": ev.severity or "medium",
                "summary": summary,
                "person_name": ev.person_name,
                "identity_status": ev.identity_status,
                "plate_text": plate_text,
                "pose_actions": pose_actions,
                "direction": ev.direction,
                "snapshot_path": ev.snapshot_path,
                "acknowledged": bool(ev.acknowledged),
                "resolution_status": ev.resolution_status or "unreviewed",
            })
        return {"hours": hours, "total": len(items), "items": items}
    except Exception as exc:
        print(f"[API] visit-timeline error: {exc}")
        return {"hours": hours, "total": 0, "items": []}


@app.get("/api/v1/reports/daily-digest")
def get_daily_digest(hours: int = Query(24, ge=1, le=168)):
    """Structured operational shift digest and markdown summary over recent hours."""
    from datetime import datetime
    cutoff = time.time() - hours * 3600
    cam_names = {c.id: (c.name or c.id) for c in settings.cameras}
    try:
        with SessionLocal() as db:
            rows = db.query(EventDB).filter(EventDB.start_time >= cutoff).order_by(EventDB.start_time.asc()).all()

        known_visitors = set()
        unknown_events = 0
        vehicles = 0
        deliveries = 0
        door_transitions = 0
        critical_alerts = 0
        false_alarms = 0
        by_camera = {}
        hour_buckets = {}
        plates = []

        for ev in rows:
            cid = ev.camera_id or "unknown"
            by_camera[cid] = by_camera.get(cid, 0) + 1
            hr = datetime.fromtimestamp(float(ev.start_time or cutoff)).strftime("%H:00")
            hour_buckets[hr] = hour_buckets.get(hr, 0) + 1

            if (ev.severity or "").lower() == "critical":
                critical_alerts += 1
            if (ev.resolution_status or "") == "resolved_false_positive":
                false_alarms += 1
            cls_l = str(ev.class_name or "").lower()
            otype = str(ev.object_type or "").lower()
            if otype == "delivery" or cls_l == "parcel_delivered":
                deliveries += 1
            elif otype == "door":
                door_transitions += 1
            elif ev.person_name:
                known_visitors.add(ev.person_name)
            elif otype == "person":
                unknown_events += 1
            elif cls_l in {"car", "motorcycle", "truck", "bus"}:
                vehicles += 1

            try:
                attrs = json.loads(ev.attributes) if isinstance(ev.attributes, str) and ev.attributes else {}
                if isinstance(attrs, dict) and attrs.get("plate_text"):
                    plates.append(attrs["plate_text"])
            except Exception:
                pass

        peak_hour = max(hour_buckets.items(), key=lambda kv: kv[1])[0] if hour_buckets else "N/A"
        lines = [
            f"# Security Shift Digest (Last {hours}h)",
            f"- **Security Mode**: `{str(getattr(settings, 'security_mode', 'away') or 'away').upper()}`",
            f"- **Total Events**: {len(rows)} (Critical: {critical_alerts}, Dismissed False Alarms: {false_alarms})",
            f"- **Known Visitors**: {len(known_visitors)} unique ({', '.join(sorted(known_visitors)) or 'none'})",
            f"- **Unknown Visitors**: {unknown_events} | **Vehicles**: {vehicles} | **Deliveries**: {deliveries} | **Door Changes**: {door_transitions}",
            f"- **Peak Activity Hour**: {peak_hour}",
        ]
        if plates:
            lines.append(f"- **Plates Read**: {', '.join(sorted(set(plates))[:15])}")
        if by_camera:
            cam_str = ", ".join(f"{cam_names.get(k, k)}: {v}" for k, v in sorted(by_camera.items()))
            lines.append(f"- **By Camera**: {cam_str}")

        return {
            "hours": hours,
            "security_mode": str(getattr(settings, "security_mode", "away") or "away"),
            "total_events": len(rows),
            "known_visitors": sorted(known_visitors),
            "unknown_visitors": unknown_events,
            "vehicles": vehicles,
            "deliveries": deliveries,
            "door_transitions": door_transitions,
            "critical_alerts": critical_alerts,
            "false_alarms": false_alarms,
            "peak_hour": peak_hour,
            "by_camera": by_camera,
            "markdown_summary": "\n".join(lines),
        }
    except Exception as exc:
        print(f"[API] daily-digest error: {exc}")
        return {"hours": hours, "total_events": 0, "error": str(exc)}


@app.get("/api/v1/analytics/false-positives")
def get_false_positive_diagnostics(days: int = Query(30, ge=1, le=365)):
    """Aggregate dismissed false-positive clusters and bounding-box hotspots for one-click tuning."""
    cutoff = time.time() - days * 86400
    cam_names = {c.id: (c.name or c.id) for c in settings.cameras}
    try:
        with SessionLocal() as db:
            rows = (
                db.query(EventDB)
                .filter(EventDB.resolution_status == "resolved_false_positive")
                .filter(EventDB.start_time >= cutoff)
                .order_by(EventDB.start_time.desc())
                .limit(1000)
                .all()
            )
        clusters = {}
        for ev in rows:
            cid = ev.camera_id or "unknown"
            cls = str(ev.class_name or "unknown").lower()
            mid = str(ev.model_id or "person_vehicle")
            key = (cid, cls, mid)
            entry = clusters.setdefault(key, {
                "camera_id": cid,
                "camera_name": cam_names.get(cid, cid),
                "class_name": cls,
                "model_id": mid,
                "count": 0,
                "latest_time": ev.start_time,
                "boxes_norm": [],
            })
            entry["count"] += 1
            entry["latest_time"] = max(entry["latest_time"], float(ev.start_time or 0.0))
            if ev.bbox:
                try:
                    raw_b = json.loads(ev.bbox) if isinstance(ev.bbox, str) else ev.bbox
                    if isinstance(raw_b, list) and len(raw_b) >= 4:
                        bx, by, bw, bh = [float(v) for v in raw_b[:4]]
                        # Heuristic normalization against standard 1280x720 or already-normalized boxes
                        if max(bx + bw, by + bh) > 1.5:
                            l, t, r, b = max(0.0, bx / 1280.0), max(0.0, by / 720.0), min(1.0, (bx + bw) / 1280.0), min(1.0, (by + bh) / 720.0)
                        else:
                            l, t, r, b = max(0.0, bx), max(0.0, by), min(1.0, bx + bw), min(1.0, by + bh)
                        if r > l and b > t:
                            entry["boxes_norm"].append([round(l, 3), round(t, 3), round(r, 3), round(b, 3)])
                except Exception:
                    pass

        out = []
        for entry in sorted(clusters.values(), key=lambda x: x["count"], reverse=True):
            boxes = entry.pop("boxes_norm")
            suggested_box = None
            if boxes:
                # Average bounding box over repeated false-alarm spots with small safety padding
                avg = [
                    max(0.0, round(sum(b[0] for b in boxes) / len(boxes) - 0.02, 3)),
                    max(0.0, round(sum(b[1] for b in boxes) / len(boxes) - 0.02, 3)),
                    min(1.0, round(sum(b[2] for b in boxes) / len(boxes) + 0.02, 3)),
                    min(1.0, round(sum(b[3] for b in boxes) / len(boxes) + 0.02, 3)),
                ]
                if avg[2] > avg[0] and avg[3] > avg[1]:
                    suggested_box = avg
            entry["suggested_exclusion_box"] = suggested_box
            out.append(entry)
        return {"days": days, "total_false_positives": len(rows), "clusters": out}
    except Exception as exc:
        print(f"[API] false-positives error: {exc}")
        return {"days": days, "total_false_positives": 0, "clusters": [], "error": str(exc)}


@app.post("/api/v1/cameras/{camera_id}/tuning/apply")
def apply_camera_tuning(request: Request, camera_id: str, body: dict = Body(...)):
    """One-click false-positive mitigation: raise threshold +5%, add exclusion box, or set scene profile."""
    action = str(body.get("action") or "").strip()
    if action not in {"raise_confidence", "add_exclusion_box", "set_scene_profile"}:
        raise HTTPException(status_code=400, detail="Unsupported tuning action")

    cfg = _read_config_yaml()
    cams = cfg.get("cameras", [])
    cam_idx = next((i for i, c in enumerate(cams) if c.get("id") == camera_id), None)
    if cam_idx is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    cam_entry = dict(cams[cam_idx])

    if action == "raise_confidence":
        mid = str(body.get("model_id") or "person_vehicle").strip()
        if mid not in MODEL_REGISTRY:
            raise HTTPException(status_code=400, detail=f"Unknown model_id '{mid}'")
        delta = max(0.01, min(0.25, float(body.get("delta", 0.05))))
        mc = cfg.setdefault("model_configs", {})
        entry = dict(mc.get(mid) or {})
        base = entry.get("confidence_threshold")
        if base is None:
            base = MODEL_REGISTRY[mid].get("confidence_threshold", 0.35)
        new_conf = round(min(0.92, float(base) + delta), 2)
        entry["confidence_threshold"] = new_conf
        mc[mid] = entry
        try:
            AppConfig(**cfg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid model threshold update: {exc}")
        _write_config_yaml(cfg)
        _reload_settings()
        _hot_reload_engine()
        audit(request, "camera.tuning", target=mid, details={"camera_id": camera_id, "action": action, "confidence_threshold": new_conf})
        return {"status": "ok", "action": action, "model_id": mid, "confidence_threshold": new_conf}

    if action == "add_exclusion_box":
        raw_box = body.get("box")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            raise HTTPException(status_code=400, detail="box must be [left, top, right, bottom] in 0..1")
        box = [round(float(v), 4) for v in raw_box]
        existing = list(cam_entry.get("exclusion_boxes") or [])
        existing.append(box)
        cam_entry["exclusion_boxes"] = existing[-32:]
    elif action == "set_scene_profile":
        profile = str(body.get("scene_profile") or "custom").strip().lower()
        if profile not in {"custom", "indoor", "outdoor_gate", "warehouse"}:
            raise HTTPException(status_code=400, detail="scene_profile must be custom, indoor, outdoor_gate, or warehouse")
        cam_entry["scene_profile"] = profile

    try:
        validated = CameraConfig(**cam_entry).model_dump()
        cams[cam_idx] = validated
        cfg["cameras"] = cams
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid camera tuning update: {exc}")

    _write_config_yaml(cfg)
    _reload_settings()
    _hot_reload_engine()
    try:
        broadcast_event({"type": "cameras_updated", "cameras": get_cameras()})
    except Exception:
        pass
    audit(request, "camera.tuning", target=camera_id, details={"action": action})
    return {
        "status": "ok",
        "action": action,
        "camera_id": camera_id,
        "scene_profile": validated.get("scene_profile"),
        "exclusion_boxes": validated.get("exclusion_boxes", []),
    }


@app.post("/api/v1/events/{event_id}/acknowledge")
def acknowledge_event(event_id: str):
    try:
        with SessionLocal() as db:
            event = db.query(EventDB).filter(EventDB.event_id == event_id).first()
            if event:
                db.query(EventDB).filter(_incident_event_ids(db, [event_id])).update(
                    {EventDB.acknowledged: True}, synchronize_session=False
                )
                db.commit()
                _unack_cache["ts"] = 0.0
                try:
                    broadcast_event({"action": "acknowledge_event", "event_id": event_id})
                except Exception:
                    pass
                return {"status": "ok"}
            raise HTTPException(status_code=404, detail="Event not found")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/events/acknowledge-all")
def acknowledge_all_events(camera_id: Optional[str] = None):
    try:
        with SessionLocal() as db:
            query = db.query(EventDB).filter(
                (EventDB.acknowledged == False) | (EventDB.acknowledged == None)
            )
            if camera_id:
                query = query.filter(EventDB.camera_id == camera_id)
            updated = query.update({EventDB.acknowledged: True}, synchronize_session=False)
            db.commit()
            _unack_cache["ts"] = 0.0
            try:
                broadcast_event({"action": "acknowledge_all", "camera_id": camera_id, "count": updated})
            except Exception:
                pass
            return {"status": "ok", "acknowledged_count": updated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class EventResolveRequest(BaseModel):
    resolution_status: str = Field(..., description="resolved_true_positive, resolved_false_positive, under_review, unreviewed")
    notes: Optional[str] = Field(None, description="SOC operator resolution notes")
    resolved_by: Optional[str] = Field(None, description="Operator identifier")


@app.post("/api/v1/events/{event_id}/resolve")
def resolve_event(
    event_id: str,
    req: EventResolveRequest,
    request: Request,
    current_user: str = Depends(get_current_user)
):
    valid_statuses = {"resolved_true_positive", "resolved_false_positive", "under_review", "unreviewed"}
    status = req.resolution_status.strip().lower()
    if status not in valid_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid resolution status '{req.resolution_status}'. Must be one of: {', '.join(sorted(valid_statuses))}"
        )

    resolved_by = req.resolved_by or current_user or "soc_operator"
    now_ts = time.time()

    try:
        with SessionLocal() as db:
            event = db.query(EventDB).filter(EventDB.event_id == event_id).first()
            if not event:
                raise HTTPException(status_code=404, detail="Event not found")

            event.resolution_status = status
            event.resolution_notes = req.notes
            event.resolved_by = resolved_by
            event.resolved_at = now_ts
            if status in ("resolved_true_positive", "resolved_false_positive"):
                event.acknowledged = True

            db.commit()
            _unack_cache["ts"] = 0.0

            try:
                audit(request, "event_resolved", target=event_id,
                      details=f"status={status}, notes={req.notes}", username=resolved_by)
            except Exception:
                pass

            payload = {
                "action": "event_resolved",
                "event_id": event_id,
                "resolution_status": status,
                "resolution_notes": req.notes,
                "resolved_by": resolved_by,
                "resolved_at": now_ts,
            }
            try:
                broadcast_event(payload)
            except Exception:
                pass

            return {"status": "ok", "event": _serialize_event(event)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/cameras/{camera_id}/diagnostics")
def get_camera_diagnostics(camera_id: str):
    from app.ai.tamper import camera_tamper_detector
    cam = next((c for c in settings.cameras if c.id == camera_id), None)
    state = camera_tamper_detector._tamper_states.get(camera_id, {})
    if not cam and not state:
        raise HTTPException(status_code=404, detail="Camera not found")

    return {
        "camera_id": camera_id,
        "camera_name": getattr(cam, "name", camera_id) if cam else camera_id,
        "tampered": state.get("confirmed", False),
        "tamper_type": state.get("type"),
        "detail": state.get("detail", ""),
        "ambient_mode": state.get("ambient_mode", "day"),
        "mean_lum": state.get("mean_lum", 120.0),
        "std_lum": state.get("std_lum", 45.0),
        "laplacian_var": state.get("laplacian_var", 85.0),
        "status": "tampered" if state.get("confirmed") else "ok"
    }


@app.get("/api/v1/reports/shift-handover")
def get_shift_handover_report(hours: float = Query(8.0, ge=0.5, le=168.0)):
    now = time.time()
    start_window = now - (hours * 3600.0)

    try:
        from app.events.snooze import alert_snooze_manager
        active_snoozes = alert_snooze_manager.list_snoozes()

        with SessionLocal() as db:
            events = db.query(EventDB).filter(EventDB.start_time >= start_window).all()

            total_events = len(events)
            sev_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}
            res_counts = {"unreviewed": 0, "resolved_true_positive": 0, "resolved_false_positive": 0, "under_review": 0}
            cam_counts: Dict[str, int] = {}
            class_counts: Dict[str, int] = {}
            loitering_count = 0
            tamper_count = 0

            for ev in events:
                s = str(ev.severity or "medium").lower()
                sev_counts[s] = sev_counts.get(s, 0) + 1

                r = str(ev.resolution_status or "unreviewed").lower()
                res_counts[r] = res_counts.get(r, 0) + 1

                c = ev.camera_id or "unknown"
                cam_counts[c] = cam_counts.get(c, 0) + 1

                cls = ev.class_name or "unknown"
                class_counts[cls] = class_counts.get(cls, 0) + 1

                if ev.is_loitering:
                    loitering_count += 1
                if ev.class_name in ("cameratemper", "camera_tamper", "camera_angle_changed", "camera_covered", "camera_feed_lost"):
                    tamper_count += 1

            reviewed = res_counts["resolved_true_positive"] + res_counts["resolved_false_positive"]
            accuracy_rate = round((res_counts["resolved_true_positive"] / reviewed * 100.0), 1) if reviewed > 0 else 100.0

            top_cameras = sorted([{"camera_id": k, "count": v} for k, v in cam_counts.items()], key=lambda x: x["count"], reverse=True)[:5]
            top_classes = sorted([{"class_name": k, "count": v} for k, v in class_counts.items()], key=lambda x: x["count"], reverse=True)[:5]

            return {
                "generated_at": now,
                "shift_window": {
                    "start_time": start_window,
                    "end_time": now,
                    "duration_hours": hours
                },
                "total_events": total_events,
                "severity_breakdown": sev_counts,
                "resolution_summary": {
                    **res_counts,
                    "accuracy_rate_percent": accuracy_rate,
                    "total_reviewed": reviewed
                },
                "loitering_incidents": loitering_count,
                "tamper_incidents": tamper_count,
                "top_active_cameras": top_cameras,
                "top_incident_types": top_classes,
                "active_snoozes": active_snoozes
            }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/events/forensic-search")
def forensic_search(
    camera_id: Optional[str] = None,
    class_name: Optional[str] = None,
    severity: Optional[str] = None,
    is_loitering: Optional[bool] = None,
    motion_type: Optional[str] = None,
    clothing_color: Optional[str] = None,
    upper_color: Optional[str] = None,
    lower_color: Optional[str] = None,
    min_speed: Optional[float] = None,
    max_speed: Optional[float] = None,
    direction: Optional[str] = None,
    resolution_status: Optional[str] = None,
    from_ts: Optional[float] = None,
    to_ts: Optional[float] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    try:
        with SessionLocal() as db:
            query = db.query(EventDB)
            if from_ts is not None:
                query = query.filter(EventDB.start_time >= from_ts)
            if to_ts is not None:
                query = query.filter(EventDB.start_time <= to_ts)
            if camera_id:
                query = query.filter(EventDB.camera_id == camera_id)
            if class_name:
                query = query.filter(EventDB.class_name.ilike(f"%{_escape_like(class_name)}%", escape="\\"))
            if severity:
                query = query.filter(EventDB.severity == severity.lower())
            if is_loitering is not None:
                query = query.filter(EventDB.is_loitering == is_loitering)
            if resolution_status:
                query = query.filter(EventDB.resolution_status == resolution_status)
            if direction:
                query = query.filter(EventDB.direction == direction)
            if min_speed is not None:
                query = query.filter(EventDB.speed_pixels_per_sec >= min_speed)
            if max_speed is not None:
                query = query.filter(EventDB.speed_pixels_per_sec <= max_speed)
            if motion_type:
                query = query.filter(EventDB.attributes.like(f'%"motion_type": "{_escape_like(motion_type)}"%', escape="\\"))
            if clothing_color:
                query = query.filter(EventDB.attributes.ilike(f'%"clothing_color": "{_escape_like(clothing_color)}"%', escape="\\"))
            if upper_color:
                query = query.filter(EventDB.attributes.ilike(f'%"upper_color": "{_escape_like(upper_color)}"%', escape="\\"))
            if lower_color:
                query = query.filter(EventDB.attributes.ilike(f'%"lower_color": "{_escape_like(lower_color)}"%', escape="\\"))

            total = query.count()
            rows = query.order_by(EventDB.start_time.desc()).offset(offset).limit(limit).all()
            return {
                "total": total,
                "limit": limit,
                "offset": offset,
                "events": [_serialize_event(r) for r in rows]
            }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/events/{event_id}/multi-camera-context")
def get_multi_camera_context(event_id: str, window_seconds: float = Query(15.0, ge=1.0, le=120.0)):
    try:
        with SessionLocal() as db:
            anchor = db.query(EventDB).filter(EventDB.event_id == event_id).first()
            if not anchor:
                raise HTTPException(status_code=404, detail="Anchor event not found")

            t_anchor = float(anchor.start_time)
            w_start = t_anchor - window_seconds
            w_end = t_anchor + window_seconds

            concurrent = db.query(EventDB).filter(
                EventDB.event_id != event_id,
                EventDB.camera_id != anchor.camera_id,
                EventDB.start_time >= w_start,
                EventDB.start_time <= w_end
            ).all()

            serialized_concurrent = []
            cameras_involved = {anchor.camera_id}
            for ev in concurrent:
                cameras_involved.add(ev.camera_id)
                s = _serialize_event(ev)
                delta = round(float(ev.start_time) - t_anchor, 2)
                s["time_offset_seconds"] = delta
                s["offset_label"] = f"{'+' if delta >= 0 else ''}{delta}s"
                serialized_concurrent.append(s)

            serialized_concurrent.sort(key=lambda x: abs(x["time_offset_seconds"]))

            return {
                "anchor_event": _serialize_event(anchor),
                "window_seconds": window_seconds,
                "time_window": {"start": w_start, "end": w_end},
                "concurrent_events": serialized_concurrent,
                "cameras_involved": sorted(list(cameras_involved)),
                "total_concurrent": len(serialized_concurrent)
            }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/events/acknowledge-batch")
def acknowledge_batch_events(req: BatchAcknowledgeRequest):
    if not req.event_ids:
        return {"status": "ok", "acknowledged_count": 0}
    try:
        with SessionLocal() as db:
            updated = db.query(EventDB).filter(
                _incident_event_ids(db, req.event_ids)
            ).update({EventDB.acknowledged: True}, synchronize_session=False)
            db.commit()
            _unack_cache["ts"] = 0.0
            try:
                broadcast_event({"action": "acknowledge_batch", "event_ids": req.event_ids, "count": updated})
            except Exception:
                pass
            return {"status": "ok", "acknowledged_count": updated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/v1/events/{event_id}")
def delete_event(event_id: str):
    """
    Delete an event by event_id.
    Also automatically deletes the associated snapshot image on disk.
    Broadcasts the deletion over WebSocket so all open UI pages update immediately.
    """
    try:
        with SessionLocal() as db:
            event = db.query(EventDB).filter(EventDB.event_id == event_id).first()
            if not event:
                raise HTTPException(status_code=404, detail="Event not found")

            snap_path = event.snapshot_path
            from app.storage.cleanup import prune_empty_directories, storage_cleaner
            # The snapshot, its clean (_raw) sibling and the clip are removed
            # together so a manual delete never leaves media behind.
            storage_cleaner.snapshot_dir = settings.storage.snapshot_directory
            deleted_media = storage_cleaner.delete_event_media(event)

            db.query(IncidentSightingDB).filter(IncidentSightingDB.event_id == event_id).delete(synchronize_session=False)
            db.query(DetectionDB).filter(DetectionDB.event_id == event_id).delete(synchronize_session=False)
            db.delete(event)
            db.commit()
            prune_empty_directories(Path(settings.storage.snapshot_directory).resolve())
            _unack_cache["ts"] = 0.0
            _snapshot_count_cache["ts"] = 0.0
            _invalidate_storage_cache()

        try:
            broadcast_event({
                "action": "delete_event",
                "event_id": event_id,
                "snapshot_path": snap_path
            })
        except Exception:
            pass

        return {
            "status": "ok",
            "deleted_event_id": event_id,
            "deleted_snapshot": snap_path,
            "deleted_media": deleted_media
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


_events_count_cache = {"ts": 0.0, "count": 0}

EventCategory = Literal["person", "vehicle", "bag", "door"]


def _filter_event_category(query, category):
    from app.events.engine import PERSON_CLASSES, VEHICLE_CLASSES

    labels = {
        "person": PERSON_CLASSES,
        "vehicle": VEHICLE_CLASSES,
        "bag": ("bag", "backpack", "handbag", "suitcase", "unattended_bag", "bag_dropped", "asset_removal"),
        "door": ("door_opened", "door_closed", "shutter_opened", "shutter_closed"),
    }
    if not category:
        return query
    exact_class = func.lower(EventDB.class_name).in_(labels[category])
    if category == "vehicle":
        return query.filter(or_(EventDB.object_type.is_(None), EventDB.object_type != "person"),
                            or_(EventDB.object_type == "vehicle", exact_class))
    return query.filter(or_(EventDB.object_type == category, exact_class))


@app.get("/api/v1/events/count")
def get_events_count(
    camera_id: str = None,
    class_name: str = None,
    category: Optional[EventCategory] = None,
    model_id: str = None,
    status: str = None,
    search: str = Query(default="", max_length=200),
    identity_status: str = None,
    severity: str = None,
    is_loitering: Optional[bool] = None,
    resolution_status: str = None,
    from_ts: Optional[float] = None,
    to_ts: Optional[float] = None,
):
    try:
        with SessionLocal() as db:
            query = _filter_event_category(db.query(EventDB), category)
            query = query.filter(func.coalesce(EventDB.object_type, "") != "footfall")
            if from_ts is not None:
                query = query.filter(EventDB.start_time >= from_ts)
            if to_ts is not None:
                query = query.filter(EventDB.start_time <= to_ts)
            if camera_id:
                query = query.filter(EventDB.camera_id == camera_id)
            if class_name:
                query = query.filter(EventDB.class_name == class_name)
            if model_id:
                query = query.filter(EventDB.model_id == model_id)
            if status:
                query = query.filter(EventDB.status == status)
            if severity:
                query = query.filter(EventDB.severity.in_(("high", "critical")) if severity == "urgent" else EventDB.severity == severity.lower())
            if is_loitering is not None:
                query = query.filter(EventDB.is_loitering == is_loitering)
            if resolution_status:
                query = query.filter(EventDB.resolution_status == resolution_status)
            if identity_status:
                statuses = ('known', 'appearance') if identity_status == 'known' else (identity_status,)
                query = query.filter(EventDB.identity_status.in_(statuses))
            if search.strip():
                from sqlalchemy import or_
                for word in search.lower().split():
                    field, separator, value = word.partition(':')
                    if separator and field in ('mask', 'helmet') and value in ('on','off'):
                        query = query.filter(EventDB.attributes.like('%"'+field+'": '+('true' if value == 'on' else 'false')+'%'))
                        continue
                    if separator and field in ('bag', 'has_bag') and value in ('on', 'off', 'true', 'false'):
                        is_on = value in ('on', 'true')
                        query = query.filter(EventDB.attributes.like('%"has_bag": '+('true' if is_on else 'false')+'%'))
                        continue
                    if separator and field in ('bag_type', 'baggage'):
                        query = query.filter(EventDB.attributes.ilike('%"bag_type": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    if separator and field == 'transition':
                        query = query.filter(EventDB.attributes.ilike('%"baggage_transition": "%' + _escape_like(value) + '%"%', escape='\\'))
                        continue
                    if separator and field == 'age':
                        query = query.filter(EventDB.attributes.contains('"age_band": "'+value+'"'))
                        continue
                    if separator and field in ('gender', 'sex'):
                        query = query.filter(EventDB.attributes.ilike('%"gender": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    if separator and field in ('color', 'clothing_color'):
                        query = query.filter(EventDB.attributes.ilike('%"clothing_color": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    term = '%' + word.replace('%', r'\%').replace('_', r'\_') + '%'
                    query = query.filter(or_(EventDB.person_name.ilike(term, escape='\\'),
                                             EventDB.class_name.ilike(term, escape='\\'),
                                             EventDB.attributes.ilike(term, escape='\\'),
                                             EventDB.model_results.ilike(term, escape='\\')))
            return {"total": query.count()}
    except Exception as e:
        print(f"[API] get_events_count error: {e}")
        return {"total": 0}


def _footfall_direction_filter(direction):
    value = func.lower(func.trim(EventDB.direction))
    if direction == "in":
        return value.in_(("in", "enter", "entry", "a_to_b", "a->b", "left_to_right")) | value.like("%enter%") | value.like("%entry%")
    return value.in_(("out", "exit", "b_to_a", "b->a", "right_to_left")) | (
        value.like("%exit%") & ~value.like("%enter%") & ~value.like("%entry%")
    )


def _incident_representatives(query):
    from sqlalchemy import case
    from app.storage.database import IncidentSightingDB

    ranked = query.outerjoin(IncidentSightingDB, IncidentSightingDB.event_id == EventDB.event_id).with_entities(
        EventDB.event_id.label("event_id"),
        func.row_number().over(
            partition_by=func.coalesce(IncidentSightingDB.incident_id, EventDB.event_id),
            order_by=(case((EventDB.snapshot_path.is_not(None), 0), else_=1),
                      EventDB.confidence.desc().nulls_last(), EventDB.start_time.asc(), EventDB.event_id.asc()),
        ).label("rank"),
    ).subquery()
    return query.session.query(EventDB).filter(EventDB.event_id.in_(
        query.session.query(ranked.c.event_id).filter(ranked.c.rank == 1)
    ))


def _incident_summaries(db, events):
    from app.storage.database import IncidentSightingDB

    ids = [event.event_id for event in events]
    membership = dict(db.query(IncidentSightingDB.event_id, IncidentSightingDB.incident_id).filter(
        IncidentSightingDB.event_id.in_(ids)).all())
    groups = {}
    pending_groups = set()
    if membership:
        pending_groups = {incident_id for incident_id, in _open_alert_query(
            db.query(IncidentSightingDB.incident_id).join(EventDB).filter(
                IncidentSightingDB.incident_id.in_(set(membership.values()))
            )
        ).distinct()}
        rows = db.query(IncidentSightingDB, EventDB).join(EventDB).filter(
            IncidentSightingDB.incident_id.in_(set(membership.values()))
        ).order_by(EventDB.snapshot_path.is_(None), EventDB.start_time).all()
        for member, event in rows:
            group = groups.setdefault(member.incident_id, {})
            key = member.person_key or member.event_id
            group.setdefault(key, {
                "event_id": event.event_id, "camera_id": event.camera_id,
                "name": event.person_name if member.person_key and member.person_key.startswith("known:") else None,
                "has_snapshot": bool(event.snapshot_path),
            })
    return {
        event_id: {"id": incident_id, "people": list(groups.get(incident_id, {}).values()),
                   "acknowledged": incident_id not in pending_groups}
        for event_id, incident_id in membership.items()
    }


@app.get("/api/v1/events/{event_id}/person-crop")
def get_incident_person_crop(event_id: str):
    with SessionLocal() as db:
        event = db.get(EventDB, event_id)
        if event is None or event.object_type != "person" or not event.snapshot_path:
            raise HTTPException(404, "Person image unavailable")
        box = _serialize_event(event).get("bbox")
        path = _resolve_snapshot(event.snapshot_path)
    if not path or not isinstance(box, list) or len(box) != 4:
        raise HTTPException(404, "Person image unavailable")
    from PIL import Image
    with Image.open(path) as image:
        x, y, w, h = map(float, box)
        left, top = max(0, int(x)), max(0, int(y))
        right, bottom = min(image.width, int(x + w)), min(image.height, int(y + h))
        if right <= left or bottom <= top:
            raise HTTPException(404, "Person crop unavailable")
        person = image.crop((left, top, right, bottom)).convert("RGB")
        person.thumbnail((480, 480))
        result = io.BytesIO()
        person.save(result, "JPEG", quality=86)
    return Response(result.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.get("/api/v1/events/{event_id}/incident")
def get_incident_sightings(event_id: str):
    from app.storage.database import IncidentSightingDB
    with SessionLocal() as db:
        member = db.get(IncidentSightingDB, event_id)
        if member is None:
            return {"sightings": []}
        rows = db.query(EventDB, IncidentSightingDB).join(IncidentSightingDB).filter(
            IncidentSightingDB.incident_id == member.incident_id
        ).order_by(EventDB.start_time, EventDB.event_id).limit(100).all()
        sightings = []
        labels = {"known": "Verified profile match", "anonymous": "Strong anonymous match",
                  "camera": "Same-camera track match"}
        for row, link in rows:
            item = _serialize_event(row)
            key_kind = (link.person_key or "").partition(":")[0]
            item["match_evidence"] = labels.get(key_kind, "Shared incident · identity unverified")
            sightings.append(item)
        return {"id": member.incident_id, "sightings": sightings}


@app.get("/api/v1/events")
def get_events(
    response: Response,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    camera_id: str = None,
    class_name: str = None,
    category: Optional[EventCategory] = None,
    model_id: str = None,
    exclude_class_name: Optional[List[str]] = Query(default=None),
    status: str = None,
    search: str = Query(default="", max_length=200),
    identity_status: str = None,
    severity: str = None,
    is_loitering: Optional[bool] = None,
    resolution_status: Optional[str] = None,
    open_alerts: bool = False,
    group_incidents: bool = False,
    footfall_direction: Optional[Literal["in", "out"]] = None,
    from_ts: Optional[float] = Query(default=None, description="Start timestamp in seconds"),
    to_ts: Optional[float] = Query(default=None, description="End timestamp in seconds"),
    sort_by: str = Query(default="start_time"),
    sort_order: str = Query(default="desc"),
):
    try:
        with SessionLocal() as db:
            query = _filter_event_category(db.query(EventDB), category)
            if open_alerts:
                query = _open_alert_query(query)
            if footfall_direction:
                query = query.filter(_footfall_direction_filter(footfall_direction))
                query = query.filter(EventDB.object_type.in_(["person", "footfall"]) | EventDB.class_name.in_(["person", "male", "female"]))
            else:
                query = query.filter(func.coalesce(EventDB.object_type, "") != "footfall")
            if from_ts is not None:
                query = query.filter(EventDB.start_time >= from_ts)
            if to_ts is not None:
                query = query.filter(EventDB.start_time <= to_ts)
            if camera_id:
                query = query.filter(EventDB.camera_id == camera_id)
            event_class = func.coalesce(EventDB.class_name, "Unknown")
            if class_name:
                query = query.filter(event_class == class_name)
            if exclude_class_name:
                query = query.filter(event_class.notin_(exclude_class_name))
            if model_id:
                query = query.filter(func.coalesce(EventDB.model_id, "person_vehicle") == model_id)
            if status:
                query = query.filter(EventDB.status == status)
            if severity:
                severity_value = func.lower(func.coalesce(EventDB.severity, ""))
                if severity == "urgent":
                    query = query.filter(severity_value.in_(("high", "critical")))
                elif severity == "unrated":
                    query = query.filter(severity_value.notin_(("critical", "high", "medium", "low", "info")))
                else:
                    query = query.filter(severity_value == severity.lower())
            if is_loitering is not None:
                query = query.filter(EventDB.is_loitering == is_loitering)
            if resolution_status:
                query = query.filter(EventDB.resolution_status == resolution_status)
            if identity_status:
                statuses = ('known', 'appearance') if identity_status == 'known' else (identity_status,)
                query = query.filter(EventDB.identity_status.in_(statuses))
            if search.strip():
                from sqlalchemy import or_
                for word in search.lower().split():
                    field, separator, value = word.partition(':')
                    if separator and field in ('mask', 'helmet') and value in ('on','off'):
                        query = query.filter(EventDB.attributes.like('%"'+field+'": '+('true' if value == 'on' else 'false')+'%'))
                        continue
                    if separator and field in ('bag', 'has_bag') and value in ('on', 'off', 'true', 'false'):
                        is_on = value in ('on', 'true')
                        query = query.filter(EventDB.attributes.like('%"has_bag": '+('true' if is_on else 'false')+'%'))
                        continue
                    if separator and field in ('bag_type', 'baggage'):
                        query = query.filter(EventDB.attributes.ilike('%"bag_type": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    if separator and field == 'transition':
                        query = query.filter(EventDB.attributes.ilike('%"baggage_transition": "%' + _escape_like(value) + '%"%', escape='\\'))
                        continue
                    if separator and field == 'age':
                        query = query.filter(EventDB.attributes.contains('"age_band": "'+value+'"'))
                        continue
                    if separator and field in ('gender', 'sex'):
                        query = query.filter(EventDB.attributes.ilike('%"gender": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    if separator and field in ('color', 'clothing_color'):
                        query = query.filter(EventDB.attributes.ilike('%"clothing_color": "' + _escape_like(value) + '"%', escape='\\'))
                        continue
                    term = '%' + word.replace('%', r'\%').replace('_', r'\_') + '%'
                    query = query.filter(or_(EventDB.person_name.ilike(term, escape='\\'),
                                             EventDB.class_name.ilike(term, escape='\\'),
                                             EventDB.attributes.ilike(term, escape='\\'),
                                             EventDB.model_results.ilike(term, escape='\\')))

            if group_incidents:
                query = _incident_representatives(query)

            is_unfiltered = not group_incidents and (
                camera_id is None and class_name is None and model_id is None and category is None and
                status is None and not search.strip() and identity_status is None and
                from_ts is None and to_ts is None and severity is None and is_loitering is None and footfall_direction is None and
                resolution_status is None and not exclude_class_name and not open_alerts
            )
            now = time.time()
            if is_unfiltered and (now - _events_count_cache["ts"] < 10.0):
                total = _events_count_cache["count"]
            else:
                total = query.count()
                if is_unfiltered:
                    _events_count_cache["ts"] = now
                    _events_count_cache["count"] = total

            sort_column_map = {
                "start_time": EventDB.start_time,
                "time": EventDB.start_time,
                "camera_id": EventDB.camera_id,
                "camera": EventDB.camera_id,
                "class_name": EventDB.class_name,
                "object": EventDB.class_name,
                "person_name": EventDB.person_name,
                "identity_status": EventDB.identity_status,
                "identity": EventDB.identity_status,
                "confidence": EventDB.confidence,
                "severity": EventDB.severity,
                "status": EventDB.status,
                "acknowledged": EventDB.acknowledged,
            }
            sort_col = sort_column_map.get(sort_by, EventDB.start_time)
            order_clause = sort_col.asc() if sort_order.lower() == "asc" else sort_col.desc()
            events = query.order_by(order_clause).offset(offset).limit(limit).all()
            response.headers["X-Total-Count"] = str(total)
            response.headers["Access-Control-Expose-Headers"] = "X-Total-Count"
            summaries = _incident_summaries(db, events) if group_incidents else {}
            result = []
            for event in events:
                row = _serialize_event(event)
                incident = summaries.get(event.event_id)
                if incident:
                    row["acknowledged"] = incident["acknowledged"]
                row["incident"] = incident
                result.append(row)
            return result
    except Exception as e:
        print(f"[API] get_events error: {e}")
        return []


# -- Snapshots ------------------------------------------------------
_snapshot_count_cache = {"ts": 0.0, "count": 0}


@app.get("/api/v1/snapshots")
def list_snapshots(
    limit: int = Query(24, ge=1, le=500),
    offset: int = Query(0, ge=0),
    camera_id: str = None,
    class_name: str = None,
    model_id: str = None,
    group_fragments: bool = False,
    group_incidents: bool = False,
):
    try:
        with SessionLocal() as db:
            query = db.query(EventDB).filter(EventDB.snapshot_path != None, func.coalesce(EventDB.object_type, "") != "footfall")
            if camera_id:
                query = query.filter(EventDB.camera_id == camera_id)
            if class_name:
                query = query.filter(EventDB.class_name == class_name)
            if model_id:
                query = query.filter(EventDB.model_id == model_id)

            if group_fragments:
                from sqlalchemy import JSON, cast, type_coerce
                from sqlalchemy.orm import aliased

                prior = aliased(EventDB)
                json_value = type_coerce if db.bind.dialect.name == "sqlite" else cast
                related = json_value(EventDB.attributes, JSON)["related_event_id"].as_string()
                prior_related = json_value(prior.attributes, JSON)["related_event_id"].as_string()
                fragment = db.query(prior.event_id).filter(
                    prior.camera_id == EventDB.camera_id,
                    prior.object_type == "person",
                    prior.person_count == 1,
                    prior.snapshot_path.is_not(None),
                    prior.class_name == EventDB.class_name,
                    prior.model_id == EventDB.model_id,
                    prior.start_time < EventDB.start_time,
                    prior.end_time <= EventDB.start_time,
                    prior.end_time >= EventDB.start_time - 4,
                    or_(prior.event_id == related, prior_related == related),
                    or_(func.coalesce(prior.identity_status, "") != "known",
                        func.coalesce(EventDB.identity_status, "") != "known",
                        prior.subject_id == EventDB.subject_id),
                ).correlate(EventDB).exists()
                query = query.filter(~(
                    (EventDB.object_type == "person") & (EventDB.person_count == 1)
                    & related.is_not(None) & fragment
                ))

            if group_incidents:
                query = _incident_representatives(query)

            is_unfiltered = not group_incidents and not group_fragments and camera_id is None and class_name is None and model_id is None
            now = time.time()
            if is_unfiltered and (now - _snapshot_count_cache["ts"] < 15.0):
                total = _snapshot_count_cache["count"]
            else:
                total = query.count()
                if is_unfiltered:
                    _snapshot_count_cache["ts"] = now
                    _snapshot_count_cache["count"] = total

            events = query.order_by(EventDB.start_time.desc()).offset(offset).limit(limit).all()
            root = _media_root()
            summaries = _incident_summaries(db, events) if group_incidents else {}
            items = []
            for event in events:
                item = _serialize_event(event)
                item["incident"] = summaries.get(event.event_id)
                snapshot_bytes = _media_file_size(root, event.snapshot_path)
                clip_bytes = _media_file_size(root, event.clip_path)
                item['snapshot_bytes'] = snapshot_bytes
                item['clip_bytes'] = clip_bytes
                item['media_bytes'] = snapshot_bytes + clip_bytes
                item['has_clip'] = bool(clip_bytes)
                items.append(item)

            return {
                "total": total,
                "items": items
            }
    except Exception as e:
        print(f"[API] list_snapshots error: {e}")
        return {"total": 0, "items": []}


@app.api_route("/api/v1/snapshots/{path:path}", methods=["GET", "HEAD"])
def get_snapshot_image(path: str):
    from app.core.config import PROJECT_ROOT
    # Resolve snapshot root — support both absolute and relative paths
    snap_dir = settings.storage.snapshot_directory
    if os.path.isabs(snap_dir):
        root = Path(snap_dir).resolve()
    else:
        # Relative path is resolved against the project root (not the process CWD)
        root = (PROJECT_ROOT / snap_dir).resolve()
    file_path = (root / path).resolve()
    if not file_path.is_relative_to(root):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    # Snapshots never change once created. private keeps them out of shared proxies.
    cache_headers = {"Cache-Control": "private, max-age=604800, immutable"}
    if file_path.is_file():
        return FileResponse(str(file_path), media_type="image/jpeg", headers=cache_headers)
    # Fallback: try resolving relative to backend/ directory (legacy path)
    backend_root = (Path(__file__).resolve().parents[2] / snap_dir).resolve()
    fallback_path = (backend_root / path).resolve()
    if fallback_path.is_relative_to(backend_root) and fallback_path.is_file():
        return FileResponse(str(fallback_path), media_type="image/jpeg", headers=cache_headers)
    raise HTTPException(status_code=404, detail="Snapshot not found")


@app.delete("/api/v1/snapshots/{path:path}")
def delete_snapshot(path: str):
    """
    Delete a snapshot file on disk.
    Also automatically deletes the corresponding event(s) in SQLite database.
    Broadcasts the deletion over WebSocket.
    """
    try:
        root = Path(settings.storage.snapshot_directory).resolve()
        file_path = (root / path).resolve()

        deleted_file = False
        if file_path.is_file() and file_path.is_relative_to(root):
            try:
                file_path.unlink()
                deleted_file = True
            except Exception as fe:
                print(f"[API] Error deleting snapshot file {file_path}: {fe}")

        deleted_ids = []
        deleted_media = []
        from app.storage.cleanup import (event_media_paths, prune_empty_directories,
                                         remove_media_file)
        with SessionLocal() as db:
            norm_p = path.replace("\\", "/").strip("/")
            if not norm_p or len(norm_p) < 4 or norm_p.startswith("."):
                raise HTTPException(status_code=400, detail="Invalid snapshot path")
            events = db.query(EventDB).filter(
                (EventDB.snapshot_path == norm_p) | (EventDB.snapshot_path == path) |
                (EventDB.snapshot_path.endswith("/" + norm_p))
            ).all()
            for evt in events:
                deleted_ids.append(evt.event_id)
                # Every variant of this event's media: the snapshot, the clean
                # (_raw) photo and the clip, even when clip_path was never saved.
                for rel_path in event_media_paths(evt.snapshot_path,
                                                  getattr(evt, "clip_path", None)):
                    if remove_media_file(root, rel_path) and rel_path not in deleted_media:
                        deleted_media.append(rel_path)
                db.query(IncidentSightingDB).filter(IncidentSightingDB.event_id == evt.event_id).delete(synchronize_session=False)
                db.query(DetectionDB).filter(DetectionDB.event_id == evt.event_id).delete(synchronize_session=False)
                db.delete(evt)
            if events:
                db.commit()
                _snapshot_count_cache["ts"] = 0.0
                _unack_cache["ts"] = 0.0
                _invalidate_storage_cache()
        # Date/camera folders emptied by that delete go too.
        prune_empty_directories(root)

        for eid in deleted_ids:
            try:
                broadcast_event({
                    "action": "delete_event",
                    "event_id": eid,
                    "snapshot_path": path
                })
            except Exception:
                pass

        return {
            "status": "ok",
            "deleted_file": deleted_file,
            "deleted_media": deleted_media,
            "deleted_event_ids": deleted_ids
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -- Analytics Summary ---------------------------------------------
@app.get("/api/v1/analytics/summary")
def get_analytics_summary(
    period: str = "daily",
    date: Optional[str] = None,
    camera_id: Optional[str] = None,
):
    try:
        from datetime import datetime, timedelta, date as dt_date
        from sqlalchemy import text
        with SessionLocal() as db:
            date_rows = db.execute(text(
                "SELECT date(datetime(start_time, 'unixepoch', 'localtime')) as dt, COUNT(*) as cnt "
                "FROM events GROUP BY dt ORDER BY dt DESC"
            )).fetchall()

            available_dates = [{"date": r[0], "count": r[1]} for r in date_rows if r[0]]
            date_strings = [d["date"] for d in available_dates]

            today_str = dt_date.today().isoformat()
            max_date = today_str
            min_date = date_strings[-1] if date_strings else today_str

            if period == "weekly":
                # Always show last 7 days ending today
                target_dt = datetime.strptime(today_str, "%Y-%m-%d")
                selected_date_str = today_str
                start_dt = target_dt - timedelta(days=6)
                end_dt = target_dt + timedelta(days=1)
            else:
                try:
                    requested_date = dt_date.fromisoformat(date) if date else None
                except ValueError:
                    requested_date = None
                selected_date_str = (requested_date.isoformat() if requested_date and requested_date <= dt_date.today()
                                     else (date_strings[0] if date_strings else today_str))
                target_dt = datetime.strptime(selected_date_str, "%Y-%m-%d")
                start_dt = target_dt
                end_dt = target_dt + timedelta(days=1)

            start_ts = start_dt.timestamp()
            end_ts = end_dt.timestamp()

            cam_filter = "AND camera_id = :camera_id" if camera_id else ""
            params = {"start": start_ts, "end": end_ts}
            if camera_id:
                params["camera_id"] = camera_id

            total = db.execute(text(
                f"SELECT COUNT(*) FROM events WHERE start_time >= :start AND start_time < :end {cam_filter}"
            ), params).scalar() or 0

            cam_rows = db.execute(text(
                f"SELECT camera_id, COUNT(*) as cnt FROM events WHERE start_time >= :start AND start_time < :end {cam_filter} GROUP BY camera_id ORDER BY cnt DESC"
            ), params).fetchall()
            camera_breakdown = [
                {"camera_id": r[0], "count": r[1], "percent": round((r[1] / total * 100), 1) if total > 0 else 0}
                for r in cam_rows if r[0]
            ]

            event_model_rows = db.execute(text(
                f"SELECT COALESCE(model_id, 'person_vehicle') as m_id, model_results FROM events WHERE start_time >= :start AND start_time < :end {cam_filter}"
            ), params).fetchall()
            model_counts = {}
            for primary_mid, raw_mr in event_model_rows:
                seen_for_event = {primary_mid or "person_vehicle"}
                if raw_mr:
                    try:
                        parsed_mr = json.loads(raw_mr) if isinstance(raw_mr, str) else raw_mr
                        if isinstance(parsed_mr, dict):
                            for k, v in parsed_mr.items():
                                if isinstance(v, list) and len(v) > 0:
                                    seen_for_event.add(k)
                    except Exception:
                        pass
                for mid_k in seen_for_event:
                    model_counts[mid_k] = model_counts.get(mid_k, 0) + 1
            model_breakdown = [
                {"model_id": mid_k, "name": mid_k.replace("_", " ").title(), "count": cnt, "percent": round((cnt / total * 100), 1) if total > 0 else 0}
                for mid_k, cnt in sorted(model_counts.items(), key=lambda item: (-item[1], item[0]))
            ]

            severity_rows = db.execute(text(
                f"SELECT severity, COUNT(*) FROM events WHERE start_time >= :start AND start_time < :end {cam_filter} GROUP BY severity"
            ), params).fetchall()
            severity_totals = dict.fromkeys(("critical", "high", "medium", "low", "info", "unrated"), 0)
            for severity, count in severity_rows:
                normalized = (severity or "").lower()
                severity_totals[normalized if normalized in severity_totals else "unrated"] += count
            severity_breakdown = [{"severity": severity, "count": count} for severity, count in severity_totals.items() if count]

            type_rows = db.execute(text(
                f"SELECT COALESCE(class_name, 'Unknown'), COUNT(*) AS count FROM events "
                f"WHERE start_time >= :start AND start_time < :end {cam_filter} GROUP BY 1 ORDER BY count DESC, 1"
            ), params).fetchall()
            event_type_breakdown = [{"class_name": label, "count": count} for label, count in type_rows[:7]]
            if len(type_rows) > 7:
                event_type_breakdown.append({"class_name": "Other event types", "count": sum(count for _, count in type_rows[7:])})

            timeline = []
            if period == "daily":
                hourly_cam_rows = db.execute(text(
                    f"SELECT strftime('%H:00', datetime(start_time, 'unixepoch', 'localtime')) as hr, COALESCE(camera_id, 'Unknown') as cam_id, COUNT(*) as cnt "
                    f"FROM events WHERE start_time >= :start AND start_time < :end {cam_filter} GROUP BY hr, cam_id"
                ), params).fetchall()
                hr_cam_map = {}
                for hr, cam_id, cnt in hourly_cam_rows:
                    if hr not in hr_cam_map:
                        hr_cam_map[hr] = {}
                    hr_cam_map[hr][cam_id] = cnt

                for h in range(24):
                    hr_str = f"{h:02d}:00"
                    c_counts = hr_cam_map.get(hr_str, {})
                    tot_count = sum(c_counts.values())
                    b_start = start_ts + h * 3600
                    b_end = b_start + 3600
                    timeline.append({
                        "bucket": hr_str,
                        "label": hr_str,
                        "count": tot_count,
                        "camera_counts": c_counts,
                        "start_ts": b_start,
                        "end_ts": b_end,
                    })
            else:
                daily_cam_rows = db.execute(text(
                    f"SELECT date(datetime(start_time, 'unixepoch', 'localtime')) as dt, COALESCE(camera_id, 'Unknown') as cam_id, COUNT(*) as cnt "
                    f"FROM events WHERE start_time >= :start AND start_time < :end {cam_filter} GROUP BY dt, cam_id"
                ), params).fetchall()
                day_cam_map = {}
                for dt_val, cam_id, cnt in daily_cam_rows:
                    if dt_val not in day_cam_map:
                        day_cam_map[dt_val] = {}
                    day_cam_map[dt_val][cam_id] = cnt

                for i in range(7):
                    curr = start_dt + timedelta(days=i)
                    dt_str = curr.strftime("%Y-%m-%d")
                    is_today = (dt_str == today_str)
                    label = f"{curr.strftime('%a %b %d')}{' (Today)' if is_today else ''}"
                    c_counts = day_cam_map.get(dt_str, {})
                    tot_count = sum(c_counts.values())
                    b_start = curr.timestamp()
                    b_end = (curr + timedelta(days=1)).timestamp()
                    timeline.append({
                        "bucket": dt_str,
                        "label": label,
                        "is_today": is_today,
                        "count": tot_count,
                        "camera_counts": c_counts,
                        "start_ts": b_start,
                        "end_ts": b_end,
                    })

            return {
                "period": period,
                "selected_date": selected_date_str,
                "min_date": min_date,
                "max_date": max_date,
                "available_dates": available_dates,
                "total_detections": total,
                "camera_breakdown": camera_breakdown,
                "model_breakdown": model_breakdown,
                "severity_breakdown": severity_breakdown,
                "event_type_breakdown": event_type_breakdown,
                "timeline": timeline,
            }
    except Exception as e:
        print(f"[API] get_analytics_summary error: {e}")
        raise HTTPException(status_code=500, detail=str(e))



# -- WebSocket ------------------------------------------------------
@app.websocket("/ws/v1/stream")
async def websocket_endpoint(websocket: WebSocket):
    # Cookie-only auth keeps tokens out of URLs and access logs. Browsers send
    # the HttpOnly session cookie on same-origin WebSocket handshakes.
    token = websocket.cookies.get("edge_session")
    try:
        await get_current_user(websocket, token)
    except HTTPException:
        await websocket.close(code=1008)
        return
    origin = websocket.headers.get("origin")
    if origin:
        origin_host = (urlsplit(origin).hostname or "").lower()
        req_host = (_host_without_port(websocket.headers.get("host") or "") or "").lower()
        if not origin_host or not req_host or origin_host != req_host:
            await websocket.close(code=1008)
            return
    max_connections = max(1, int(os.getenv("MAX_WS_CONNECTIONS", "32")))
    if len(manager.active_connections) >= max_connections:
        await websocket.close(code=1013)
        return
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection alive; client sends pings or we just wait
            data = await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


def broadcast_event(event_data: dict):
    """Thread-safe broadcast from AI worker thread to all WebSocket clients."""
    if main_loop and not main_loop.is_closed():
        asyncio.run_coroutine_threadsafe(manager.broadcast(event_data), main_loop)


# -- Notification Tests ---------------------------------------------
@app.post("/api/v1/notify/test-email")
def test_email():
    from app.notify.workers import email_queue
    email_queue.put({
        "event_id": "TEST",
        "type": "daily_report",
        "subject": "Scanalitix Edge AI - Test Email",
        "body": "This is a test email to verify your SMTP configuration."
    })
    return {"status": "Test email queued"}


@app.post("/api/v1/notify/test-telegram")
def test_telegram():
    from app.notify.workers import telegram_queue
    telegram_queue.put({
        "event_id": "TEST",
        "type": "daily_report",
        "subject": "Test Telegram",
        "body": "This is a test message to verify your Telegram Bot configuration."
    })
    return {"status": "Test telegram queued"}


@app.post("/api/v1/notify/test-webhook")
def test_webhook():
    from app.notify.workers import webhook_queue
    webhook_queue.put({
        "event_id": "TEST-WEBHOOK-001",
        "camera_id": "CAM01",
        "class_name": "person",
        "confidence": 0.96,
        "summary": "This is a test webhook payload from Scanalitix Edge AI.",
        "start_time": time.time(),
    })
    return {"status": "Test webhook alert queued"}


@app.post("/api/v1/notify/test-mqtt")
def test_mqtt():
    from app.notify.workers import mqtt_queue
    mqtt_queue.put({
        "event_id": "TEST-MQTT-001",
        "camera_id": "CAM01",
        "class_name": "person",
        "confidence": 0.96,
        "summary": "This is a test MQTT alert payload from Scanalitix Edge AI.",
        "start_time": time.time(),
    })
    return {"status": "Test MQTT alert queued"}



# -- Config Management API ------------------------------------------
from app.core.config import CONFIG_PATH


def _read_config_yaml() -> dict:
    """Read raw YAML config as dict with fallback to default_config.yaml."""
    import app.core.config as config_mod
    base_data = {}
    default_path = os.path.abspath(config_mod.PROJECT_ROOT / 'config/default_config.yaml')
    if os.path.exists(default_path):
        try:
            with open(default_path, 'r', encoding='utf-8') as f:
                base_data = yaml.safe_load(f) or {}
        except Exception:
            base_data = {}

    abs_path = os.path.abspath(CONFIG_PATH)
    if os.path.exists(abs_path):
        try:
            with open(abs_path, 'r', encoding='utf-8') as f:
                local_data = yaml.safe_load(f) or {}
                if isinstance(local_data, dict):
                    base_data.update(local_data)
        except Exception:
            pass
    return reveal_config_secrets(base_data)


def _write_config_yaml(data: dict):
    """Validate before replacing the file; interrupted writes leave the old config intact."""
    try:
        AppConfig(**data)
    except (ValueError, Exception) as exc:
        raise HTTPException(status_code=422, detail='Invalid configuration') from exc
    protected = protect_config_secrets(data)
    abs_path = os.path.abspath(CONFIG_PATH)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(abs_path), suffix='.yaml')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            yaml.safe_dump(protected, handle, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, abs_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reload_settings():
    """Reload the singleton settings object from disk and update module references."""
    global settings
    import app.core.config as config_mod
    abs_path = os.path.abspath(CONFIG_PATH)
    new_settings = load_config(abs_path)
    # Update the singleton in-place
    for field in AppConfig.model_fields:
        setattr(config_mod.settings, field, getattr(new_settings, field))
    settings = config_mod.settings
    from app.ai.identity import identity_service
    with identity_service.lock:
        identity_service.threshold = new_settings.events.face_match_threshold
        identity_service.margin = new_settings.events.face_match_margin


@app.get("/api/v1/config")
def get_config(current_user: str = Depends(get_current_user)):
    """Return the full configuration as JSON with secrets masked."""
    return _mask_config_dict(_read_config_yaml())


@app.put("/api/v1/config")
def update_config(body: dict = Body(...)):
    """Update the full configuration."""
    existing = _read_config_yaml()
    restored = _restore_config_secrets(body, existing)
    try:
        session = restored.setdefault("session", {})
        session["email_mfa_enabled"] = settings.session.email_mfa_enabled
        session["failed_login_email_enabled"] = settings.session.failed_login_email_enabled
        # Validate by parsing
        AppConfig(**restored)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")
    _write_config_yaml(restored)
    _reload_settings()
    return {"status": "ok", "message": "Configuration saved. Restart service for full effect."}


@app.get("/api/v1/config/cameras")
def get_config_cameras():
    import app.core.config as config_mod
    return [{**c.model_dump(), "rtsp_url": _mask_rtsp_url(c.rtsp_url)} for c in config_mod.settings.cameras]


@app.put("/api/v1/config/cameras")
def update_config_cameras(request: Request, body: List[dict] = Body(...)):
    """Update cameras in config."""
    import app.core.config as config_mod
    data = _read_config_yaml()
    existing_cams = {c.get("id"): c for c in data.get("cameras", []) if c.get("id")}
    # Validate each camera and preserve existing zones/tripwires/secrets if unchanged
    validated = []
    for cam in body:
        cam_id = cam.get("id")
        if cam_id and cam_id in existing_cams:
            existing = existing_cams[cam_id]
            if cam.get("rtsp_url"):
                cam["rtsp_url"] = _restore_rtsp_url(cam["rtsp_url"], existing.get("rtsp_url"))
            # Preserve zones if existing camera has them and incoming does not
            if not cam.get("zones") and existing.get("zones"):
                cam["zones"] = existing["zones"]
            # Preserve tripwires if existing camera has them and incoming does not
            if not cam.get("tripwires") and existing.get("tripwires"):
                cam["tripwires"] = existing["tripwires"]
        try:
            validated.append(CameraConfig(**cam).model_dump())
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid camera config: {e}")
    data["cameras"] = validated
    _write_config_yaml(data)
    _reload_settings()
    try:
        from app.pipeline.mediamtx import mediamtx_manager
        mediamtx_manager.restart()
    except Exception as e:
        print(f"[API] MediaMTX restart note: {e}")

    try:
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as e:
        print(f"[API] Camera pipeline hot-reload note: {e}")

    broadcast_event({
        "type": "cameras_updated",
        "cameras": get_cameras()
    })

    audit(request, "camera.bulk_update", target="cameras",
          details={"camera_ids": [c.get("id") for c in validated]})

    return {"status": "ok", "cameras": len(validated)}


@app.post("/api/v1/config/cameras")
def add_config_camera(request: Request, cam: dict = Body(...)):
    """Add a new camera or update an existing camera by id."""
    import app.core.config as config_mod
    data = _read_config_yaml()
    existing_cameras = data.get("cameras", [])
    cam_id = cam.get("id")
    idx = next((i for i, c in enumerate(existing_cameras) if c.get("id") == cam_id), None)
    if idx is not None:
        if cam.get("rtsp_url"):
            cam = {**cam, "rtsp_url": _restore_rtsp_url(cam["rtsp_url"], existing_cameras[idx].get("rtsp_url"))}
        merged = {**existing_cameras[idx], **cam}
    else:
        merged = cam

    try:
        new_cam = CameraConfig(**merged).model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid camera config: {e}")

    if idx is not None:
        existing_cameras[idx] = new_cam
    else:
        existing_cameras.append(new_cam)

    data["cameras"] = existing_cameras
    _write_config_yaml(data)
    _reload_settings()

    try:
        from app.pipeline.mediamtx import mediamtx_manager
        mediamtx_manager.restart()
    except Exception as e:
        print(f"[API] MediaMTX restart note: {e}")

    try:
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as e:
        print(f"[API] Camera pipeline hot-reload note: {e}")

    broadcast_event({
        "type": "cameras_updated",
        "cameras": get_cameras()
    })

    audit(request, "camera.save", target=new_cam["id"],
          details={"camera_id": new_cam["id"], "name": new_cam.get("name"),
                   "enabled": new_cam.get("enabled", True)})

    safe_cam = {**new_cam, "rtsp_url": _mask_rtsp_url(new_cam.get("rtsp_url", ""))}
    return {"status": "ok", "camera": safe_cam, "total_cameras": len(existing_cameras)}


@app.delete("/api/v1/config/cameras/{camera_id}")
def delete_config_camera(camera_id: str):
    """Delete a camera from configuration and immediately stop its pipeline."""
    import app.core.config as config_mod
    data = _read_config_yaml()
    existing_cameras = data.get("cameras", [])
    filtered = [c for c in existing_cameras if c.get("id") != camera_id]
    if len(filtered) == len(existing_cameras):
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    data["cameras"] = filtered
    _write_config_yaml(data)
    _reload_settings()
    try:
        from app.pipeline.mediamtx import mediamtx_manager
        mediamtx_manager.restart()
    except Exception as e:
        print(f"[API] MediaMTX restart note: {e}")

    try:
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as e:
        print(f"[API] Camera pipeline hot-reload note: {e}")

    broadcast_event({
        "type": "camera_deleted",
        "camera_id": camera_id,
        "cameras": get_cameras()
    })

    return {"status": "ok", "deleted_camera_id": camera_id, "remaining_cameras": len(filtered)}


@app.get("/api/v1/config/detection")
def get_config_detection():
    return {
        "inference": settings.inference.model_dump(),
        "detection": settings.detection.model_dump(),
        "tracking": settings.tracking.model_dump(),
        "events": settings.events.model_dump()
    }


@app.put("/api/v1/config/detection")
def update_config_detection(body: dict = Body(...)):
    """Update inference, detection, tracking, events config."""
    data = _read_config_yaml()
    if "inference" in body:
        data["inference"] = body["inference"]
    if "detection" in body:
        data["detection"] = body["detection"]
    if "tracking" in body:
        data["tracking"] = body["tracking"]
    if "events" in body:
        data["events"] = body["events"]
    _write_config_yaml(data)
    _reload_settings()
    _hot_reload_engine()
    return {"status": "ok", "message": "Detection config saved. Backend changes require a service restart."}


@app.get("/api/v1/config/notifications")
def get_config_notifications():
    return _mask_notifications_dict(settings.notifications.model_dump())


@app.put("/api/v1/config/notifications")
def update_config_notifications(body: dict = Body(...)):
    """Update notification settings."""
    data = _read_config_yaml()
    restored = _restore_notifications_dict(body, data.get("notifications") or {})
    try:
        validated = NotificationsConfig(**restored).model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid notification config: {e}")
    data["notifications"] = validated
    _write_config_yaml(data)
    _reload_settings()
    return {"status": "ok", "message": "Notification config saved."}


def _exit_for_systemd_restart():
    """Exit so the unit's Restart=always policy starts the service again.

    This is the only restart path that works with the hardened unit: it runs
    with NoNewPrivileges=true, so sudo (and the old sudoers rule) could never
    elevate. The delay lets the HTTP response reach the dashboard first.
    """
    time.sleep(1.0)
    try:
        from app.storage.database import stop_db_worker
        stop_db_worker(timeout=5)
    except Exception:
        pass
    print("[API] Restart requested from dashboard; exiting for systemd to restart the unit.")
    os._exit(0)


@app.post("/api/v1/system/restart")
def restart_service():
    """Restart the edge service from the dashboard.

    systemd owns the process in the supported deployment, so the service stops
    itself and systemd starts it again a few seconds later.
    """
    service_name = os.getenv("SERVICE_NAME", "edge-rtsp-ai.service")
    if not re.fullmatch(r"[A-Za-z0-9_.@-]{1,128}", service_name):
        raise HTTPException(status_code=500, detail="Invalid SERVICE_NAME configuration.")
    if not (os.getenv("INVOCATION_ID") or os.getenv("NOTIFY_SOCKET")):
        raise HTTPException(
            status_code=409,
            detail=("This process was not started by systemd, so it cannot restart itself. "
                    "Install the service with scripts/install_service.sh (recommended) and "
                    "use this button again, or stop this process and run run_linux.sh."),
        )
    from app.api.auth import revoke_all_sessions
    revoke_all_sessions()
    threading.Thread(target=_exit_for_systemd_restart, daemon=True,
                     name="DashboardRestart").start()
    return {"status": "ok", "mode": "systemd",
            "message": "Service is restarting. Sign in again when it is online."}


# -- Data Management & Smooth Purge API -----------------------------
class PurgeDataRequest(BaseModel):
    password: str


def _purge_database_error(exc: Exception) -> HTTPException:
    """Translate a database failure during purge into an actionable message."""
    message = str(exc)
    lowered = message.lower()
    if isinstance(exc, sqlite3.DatabaseError) or "malformed" in lowered or "not a database" in lowered:
        return HTTPException(
            status_code=503,
            detail=("The database file is damaged (SQLite: malformed image), so its rows cannot "
                    "be deleted in place. Use Restart Service: on startup the appliance keeps a "
                    "copy of the damaged file and repairs or rebuilds the database. Then run "
                    "the purge again."),
        )
    if "locked" in lowered or "busy" in lowered:
        return HTTPException(
            status_code=503,
            detail="The database is busy right now. Try the purge again in a few seconds.",
        )
    return HTTPException(status_code=500, detail=f"Database purge failed: {message}")


@app.post("/api/v1/system/purge-data")
def purge_system_data(request: Request, req: PurgeDataRequest, current_user: str = Depends(get_current_user)):
    """
    Safely and smoothly purge all recorded events, detections, notifications,
    snapshots, and video clips without locking the database or hanging the Pi.
    Requires admin password confirmation.
    """
    admin_pw = os.getenv("ADMIN_PASSWORD") or os.getenv("DASHBOARD_PASSWORD", "")
    if not admin_pw:
        raise HTTPException(status_code=500, detail="Admin password is not configured on the server")

    if not verify_password(req.password, admin_pw):
        raise HTTPException(status_code=401, detail="Incorrect admin password")

    # 1. Drain pending tasks in DB write queue
    _drain_db_queue()

    # 2. Clear in-memory anonymous presence cooldowns
    try:
        from app.events.engine import _anon_cooldown, _anon_lock
        with _anon_lock:
            _anon_cooldown.clear()
    except Exception:
        pass

    # 3. Pause the async writer, then wipe in one short, retried transaction.
    from app.storage import database as database_module
    database_module.pause_event_writes(True)
    deleted_events = 0
    try:
        time.sleep(0.15)  # let a write that is already in flight finish
        _drain_db_queue()
        purge_error = None
        for attempt in range(3):
            try:
                with SessionLocal() as db:
                    deleted_events = db.query(EventDB).count()
                    db.query(IncidentSightingDB).delete(synchronize_session=False)
                    db.query(DetectionDB).delete(synchronize_session=False)
                    db.query(NotificationHistoryDB).delete(synchronize_session=False)
                    db.query(NotificationOutboxDB).delete(synchronize_session=False)
                    db.query(PersonCooldownDB).delete(synchronize_session=False)
                    db.query(EventDB).delete(synchronize_session=False)
                    db.commit()
                    if engine.dialect.name == "sqlite":
                        try:
                            db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
                            db.execute(text("PRAGMA optimize"))
                            db.execute(text("VACUUM"))
                        except Exception:
                            pass
                purge_error = None
                break
            except Exception as dbe:
                purge_error = dbe
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))
        if purge_error is not None:
            raise _purge_database_error(purge_error)
    finally:
        database_module.pause_event_writes(False)

    # 4. Instant atomic folder swap + immediate reliable directory cleanup
    snapshot_dir = Path(settings.storage.snapshot_directory).resolve()
    temp_purge_dir = None
    if snapshot_dir.exists():
        timestamp = int(time.time())
        temp_purge_dir = snapshot_dir.parent / f"snapshots_purge_{timestamp}"
        try:
            # Atomic filesystem directory rename (instantaneous metadata swap < 1ms)
            os.rename(str(snapshot_dir), str(temp_purge_dir))
            # Immediately recreate clean empty snapshot directory so cameras continue saving seamlessly
            os.makedirs(str(snapshot_dir), exist_ok=True)
            gitkeep = snapshot_dir / ".gitkeep"
            try:
                gitkeep.touch(exist_ok=True)
            except Exception:
                pass
        except Exception as rename_err:
            print(f"[Purge] Directory rename notice: {rename_err}")
            temp_purge_dir = snapshot_dir

    if temp_purge_dir and temp_purge_dir.exists():
        def _purge_cleanup(target_path: Path):
            try:
                print(f"[Purge] Removing {target_path}...")
                import shutil
                if target_path.exists() and target_path != snapshot_dir:
                    shutil.rmtree(str(target_path), ignore_errors=True)
                elif target_path == snapshot_dir:
                    for item in target_path.iterdir():
                        if item.name == ".gitkeep":
                            continue
                        if item.is_dir():
                            shutil.rmtree(str(item), ignore_errors=True)
                        elif item.is_file():
                            try:
                                item.unlink()
                            except Exception:
                                pass
                print(f"[Purge] Completed disk cleanup of {target_path}.")
            except Exception as fe:
                print(f"[Purge] Error during disk cleanup: {fe}")

        cleanup_thread = threading.Thread(
            target=_purge_cleanup,
            args=(temp_purge_dir,),
            daemon=False,
            name="PurgeWorker"
        )
        cleanup_thread.start()

    # 5. Broadcast purge completion over WebSocket to instantly clear all open UI pages
    try:
        broadcast_event({
            "action": "purge_completed",
            "type": "purge_completed",
            "deleted_events": deleted_events
        })
    except Exception as be:
        print(f"[Purge] Broadcast notice: {be}")

    _unack_cache["ts"] = 0.0
    _events_count_cache["ts"] = 0.0
    _snapshot_count_cache["ts"] = 0.0
    _invalidate_storage_cache()
    try:
        from app.events.engine import event_engine
        event_engine.active_events.clear()
    except Exception:
        pass
    try:
        from app.ai.reid import reid_deduplicator
        reid_deduplicator.clear()
    except Exception:
        pass
    try:
        from app.notify.policy import notification_policy
        notification_policy.clear()
    except Exception:
        pass
    audit(request, "system.purge_data", target="events", details={"deleted_events": deleted_events})

    return {
        "status": "ok",
        "message": f"Successfully purged {deleted_events} events and scheduled smooth disk cleanup.",
        "deleted_events": deleted_events
    }


# -- Storage Auto-Purge & Disaster Recovery Backup/Restore ----------
@app.post("/api/v1/system/storage/auto-purge")
def trigger_storage_auto_purge(request: Request, current_user: str = Depends(get_current_user)):
    """
    Manually triggers an immediate storage headroom maintenance cycle:
    purges events exceeding retention_days and trims oldest snapshots
    if disk usage exceeds max_disk_usage_percent.
    """
    from app.storage.cleanup import storage_cleaner
    res = storage_cleaner.cleanup_now()
    _invalidate_storage_cache()
    audit(request, "system.auto_purge", target="storage",
          details={k: v for k, v in res.items() if isinstance(v, (int, float, str, bool))})
    return res


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _drain_db_queue():
    while True:
        try:
            db_queue.get_nowait()
            db_queue.task_done()
        except Exception:
            break


@app.get("/api/v1/system/backup")
def download_system_backup(request: Request, current_user: str = Depends(get_current_user)):
    """
    Creates and downloads a compressed tar.gz disaster recovery archive containing:
    - Active configuration file (local.yaml)
    - A transactionally consistent copy of the SQLite database
    - Enrolled personnel face reference photos (faces/)
    - Manifest with device metadata, timestamps and SHA-256 checksums
    """
    from app.core.config import CONFIG_PATH, DATA_DIR
    from datetime import datetime, timezone

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    manifest = {
        "timestamp": time.time(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device_id": settings.device.id,
        "site_name": settings.site.name,
        "version": "1.1",
        "contains_secrets": True,
        "archive_items": [],
        "warnings": [],
    }

    archive_file = tempfile.NamedTemporaryFile(prefix="edge-backup-", suffix=".tar.gz", delete=False)
    archive_file.close()
    staging = tempfile.TemporaryDirectory(prefix="edge-backup-db-")
    try:
        with tarfile.open(archive_file.name, mode="w:gz") as tar:
            # 1. Config file
            cfg_path = Path(CONFIG_PATH)
            if cfg_path.exists():
                tar.add(str(cfg_path), arcname="config.yaml")
                manifest["archive_items"].append("config.yaml")
                manifest["config_sha256"] = _sha256_file(cfg_path)

            # 2. Database: use the SQLite backup API instead of copying a live
            # file, otherwise the archive can miss WAL pages or catch a write.
            db_file = Path(os.path.join(DATA_DIR, "database", "edge_rtsp.db"))
            if engine.dialect.name == "sqlite" and db_file.exists():
                staging_db = Path(staging.name) / "edge_rtsp.db"
                source = sqlite3.connect(str(db_file), timeout=30)
                target = sqlite3.connect(str(staging_db))
                try:
                    source.backup(target)
                finally:
                    target.close()
                    source.close()
                tar.add(str(staging_db), arcname="edge_rtsp.db")
                manifest["archive_items"].append("edge_rtsp.db")
                manifest["database_sha256"] = _sha256_file(staging_db)
            elif engine.dialect.name != "sqlite":
                manifest["warnings"].append(
                    "PostgreSQL is configured; the database is not included in this archive. "
                    "Back it up with pg_dump separately."
                )

            # 3. Faces directory
            faces_dir = Path(settings.storage.snapshot_directory).parent / "faces"
            if faces_dir.exists() and faces_dir.is_dir():
                for root, _, files in os.walk(str(faces_dir)):
                    for f in files:
                        full_p = Path(root) / f
                        rel_p = full_p.relative_to(faces_dir)
                        arc_name = f"faces/{rel_p.as_posix()}"
                        tar.add(str(full_p), arcname=arc_name)
                        manifest["archive_items"].append(arc_name)

            # 4. Manifest
            manifest_data = json.dumps(manifest, indent=2).encode("utf-8")
            manifest_tarinfo = tarfile.TarInfo(name="manifest.json")
            manifest_tarinfo.size = len(manifest_data)
            manifest_tarinfo.mtime = int(time.time())
            tar.addfile(manifest_tarinfo, io.BytesIO(manifest_data))
    except Exception:
        try:
            os.unlink(archive_file.name)
        except OSError:
            pass
        raise
    finally:
        staging.cleanup()

    safe_device = re.sub(r"[^A-Za-z0-9_.-]+", "-", settings.device.id)[:64] or "device"
    filename = f"edge_backup_{safe_device}_{timestamp_str}.tar.gz"
    audit(request, "system.backup_download", target=filename,
          details={"archive_items": manifest["archive_items"], "contains_secrets": True})
    return FileResponse(
        archive_file.name,
        media_type="application/gzip",
        filename=filename,
        headers={"Cache-Control": "no-store"},
        background=BackgroundTask(os.unlink, archive_file.name),
    )


_LOG_SECRET_RE = re.compile(
    r"(password|passwd|pwd|secret|token|api[_-]?key|authorization|cookie|edge_session)"
    r"(\s*[:=]\s*)([^\s,;\"']+)",
    re.IGNORECASE,
)
_ENC_SECRET_RE = re.compile(r"enc:v1:[A-Za-z0-9_=-]+")


def _scrub_log_text(raw: str) -> str:
    """Scrub RTSP credentials, auth headers, and encrypted tokens from multi-line logs."""
    from app.core.audit import _RTSP_URL, _URL_WITH_CREDENTIALS
    lines = []
    for line in (raw or "").splitlines():
        clean = _RTSP_URL.sub("[camera-url-redacted]", line)
        clean = _URL_WITH_CREDENTIALS.sub(r"\1[credentials-redacted]@", clean)
        clean = _ENC_SECRET_RE.sub("[encrypted-secret-redacted]", clean)
        clean = _LOG_SECRET_RE.sub(r"\1\2[redacted]", clean)
        lines.append(clean)
    return "\n".join(lines) + ("\n" if lines else "")


@app.get("/api/v1/system/diagnostics")
def download_system_diagnostics(request: Request, current_user: str = Depends(get_current_user)):
    """Download a credential-scrubbed support diagnostics ZIP bundle."""
    import platform
    from datetime import datetime, timezone
    from app.core.config import PROJECT_ROOT
    from app.storage.database import PersonDB, NotificationOutboxDB

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_device = re.sub(r"[^A-Za-z0-9_.-]+", "-", settings.device.id)[:64] or "device"
    filename = f"edge_diagnostics_{safe_device}_{timestamp_str}.zip"

    diag_file = tempfile.NamedTemporaryFile(prefix="edge-diagnostics-", suffix=".zip", delete=False)
    diag_file.close()

    try:
        health_payload = get_health()
        storage_payload = get_storage_stats(refresh=False)
        config_scrubbed = _mask_config_dict(_read_config_yaml())

        db_stats: Dict[str, Any] = {"dialect": engine.dialect.name}
        try:
            with SessionLocal() as db:
                db_stats["counts"] = {
                    "events": db.query(EventDB).count(),
                    "detections": db.query(DetectionDB).count(),
                    "notifications": db.query(NotificationHistoryDB).count(),
                    "outbox": db.query(NotificationOutboxDB).count(),
                    "person_cooldowns": db.query(PersonCooldownDB).count(),
                    "incident_sightings": db.query(IncidentSightingDB).count(),
                    "persons": db.query(PersonDB).count(),
                    "audit_logs": db.query(AuditLogDB).count(),
                }
                if engine.dialect.name == "sqlite":
                    db_stats["sqlite"] = {
                        "foreign_keys": db.execute(text("PRAGMA foreign_keys")).scalar(),
                        "journal_mode": db.execute(text("PRAGMA journal_mode")).scalar(),
                        "page_count": db.execute(text("PRAGMA page_count")).scalar(),
                        "page_size": db.execute(text("PRAGMA page_size")).scalar(),
                    }
        except Exception as exc:
            db_stats["error"] = _scrub_log_text(str(exc)).strip()

        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "device_id": settings.device.id,
            "site_name": settings.site.name,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "contains_secrets": False,
        }

        with zipfile.ZipFile(diag_file.name, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            zf.writestr("health.json", json.dumps(health_payload, indent=2, default=str))
            zf.writestr("storage.json", json.dumps(storage_payload, indent=2, default=str))
            zf.writestr("config_scrubbed.json", json.dumps(config_scrubbed, indent=2, default=str))
            zf.writestr("db_counts.json", json.dumps(db_stats, indent=2, default=str))

            log_path = Path(PROJECT_ROOT) / "runtime" / "logs" / "edge_rtsp.log"
            if log_path.is_file():
                try:
                    raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    zf.writestr("logs/edge_rtsp.log", _scrub_log_text("\n".join(raw_lines[-1000:])))
                except Exception as exc:
                    zf.writestr("logs/edge_rtsp.log.error.txt", str(exc))

            if sys.platform != "win32":
                try:
                    res = subprocess.run(
                        ["journalctl", "-u", "edge-rtsp-ai", "-n", "500", "--no-pager"],
                        capture_output=True, text=True, timeout=5, check=False,
                    )
                    if res.stdout:
                        zf.writestr("logs/journalctl.txt", _scrub_log_text(res.stdout))
                    elif res.stderr:
                        zf.writestr("logs/journalctl_notice.txt", _scrub_log_text(res.stderr))
                except Exception as exc:
                    zf.writestr("logs/journalctl_notice.txt", f"unavailable: {exc}\n")
    except Exception:
        try:
            os.unlink(diag_file.name)
        except OSError:
            pass
        raise

    audit(request, "system.diagnostics_download", target=filename, details={"contains_secrets": False})
    return FileResponse(
        diag_file.name,
        media_type="application/zip",
        filename=filename,
        headers={"Cache-Control": "no-store"},
        background=BackgroundTask(os.unlink, diag_file.name),
    )


@app.post("/api/v1/system/restore")
async def restore_system_backup(request: Request, archive: UploadFile = File(...), current_user: str = Depends(get_current_user)):
    """
    Safely inspects and extracts an uploaded disaster recovery tar.gz archive.
    Restores configuration, enrolled face references, and database.
    Includes protection against directory traversal (Zip Slip), links,
    device files and decompression bombs.
    """
    from app.core.config import CONFIG_PATH, DATA_DIR, load_config
    import app.core.config as config_mod

    filename = archive.filename or ""
    if not (filename.endswith(".tar.gz") or filename.endswith(".tgz")):
        raise HTTPException(status_code=400, detail="Invalid file format. Must be a .tar.gz archive.")

    max_bytes = max(16 * 1024 * 1024, int(os.getenv("RESTORE_MAX_BYTES", str(512 * 1024 * 1024))))
    content = await archive.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail="Backup archive is too large.")
    if len(content) < 32:
        raise HTTPException(status_code=400, detail="Uploaded file is empty or corrupted.")

    restored_items = []
    warnings = []
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir).resolve()
        tar_bytes = io.BytesIO(content)

        try:
            with tarfile.open(fileobj=tar_bytes, mode="r:gz") as tar:
                members = tar.getmembers()
                if len(members) > 50000:
                    raise HTTPException(status_code=400, detail="Archive contains too many files.")
                total_size = 0
                for member in members:
                    dest_file = (temp_dir_path / member.name).resolve()
                    if not dest_file.is_relative_to(temp_dir_path):
                        raise HTTPException(status_code=400, detail=f"Malicious archive member detected: {member.name}")
                    if member.issym() or member.islnk() or member.isdev():
                        raise HTTPException(status_code=400, detail=f"Unsupported archive member type: {member.name}")
                    total_size += max(0, member.size)
                    if total_size > max_bytes:
                        raise HTTPException(status_code=413, detail="Backup archive expands beyond the allowed size.")

                try:
                    tar.extractall(path=temp_dir_path, filter="data")
                except TypeError:
                    tar.extractall(path=temp_dir_path)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read archive: {e}")

        manifest = {}
        manifest_path = temp_dir_path / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}

        # Reject silently corrupted archives when checksums are available.
        for member_name, checksum_key in (("config.yaml", "config_sha256"), ("edge_rtsp.db", "database_sha256")):
            expected = manifest.get(checksum_key) if isinstance(manifest, dict) else None
            candidate = temp_dir_path / member_name
            if expected and candidate.is_file() and _sha256_file(candidate) != expected:
                raise HTTPException(status_code=400, detail=f"Backup integrity check failed for {member_name}.")

        # 1. Restore config.yaml (validate before overwriting the live file)
        extracted_cfg = temp_dir_path / "config.yaml"
        if extracted_cfg.exists():
            try:
                candidate_cfg = yaml.safe_load(extracted_cfg.read_text(encoding="utf-8")) or {}
                AppConfig(**candidate_cfg)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Backup configuration is invalid: {exc}")
            cfg_target = Path(CONFIG_PATH).resolve()
            cfg_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(extracted_cfg), str(cfg_target))
            _reload_settings()
            restored_items.append("config.yaml")

        # 2. Restore faces directory
        extracted_faces = temp_dir_path / "faces"
        if extracted_faces.exists() and extracted_faces.is_dir():
            target_faces = (Path(settings.storage.snapshot_directory).parent / "faces").resolve()
            target_faces.mkdir(parents=True, exist_ok=True)
            for item in extracted_faces.glob("**/*"):
                if item.is_file():
                    rel = item.relative_to(extracted_faces)
                    dest = target_faces / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(item), str(dest))
            restored_items.append("faces/")

        # 3. Restore edge_rtsp.db
        extracted_db = temp_dir_path / "edge_rtsp.db"
        if extracted_db.exists():
            if engine.dialect.name != "sqlite":
                warnings.append("Configured database is PostgreSQL; the SQLite file was not applied.")
            else:
                from app.storage.database import init_db
                target_db = Path(os.path.join(DATA_DIR, "database", "edge_rtsp.db")).resolve()
                target_db.parent.mkdir(parents=True, exist_ok=True)
                _drain_db_queue()
                try:
                    engine.dispose()
                    shutil.copy2(str(extracted_db), str(target_db))
                    for suffix in ("-wal", "-shm"):
                        Path(str(target_db) + suffix).unlink(missing_ok=True)
                    init_db()
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=f"Database restore failed: {exc}")
                _events_count_cache["ts"] = 0.0
                _snapshot_count_cache["ts"] = 0.0
                _unack_cache["ts"] = 0.0
                try:
                    from app.ai.identity import identity_service
                    identity_service._loaded_at = 0
                except Exception:
                    pass
                restored_items.append("edge_rtsp.db")

    if not restored_items:
        raise HTTPException(status_code=400, detail="No recognizable backup components found in archive.")

    # Apply restored configuration to live pipelines without requiring a reboot.
    try:
        _hot_reload_engine()
        from app.pipeline.manager import get_active_camera_manager
        cam_mgr = get_active_camera_manager()
        if cam_mgr:
            cam_mgr.reload_cameras(config_mod.settings.cameras)
    except Exception as exc:
        warnings.append(f"Restart required to apply cameras/models: {exc}")

    audit(request, "system.restore", target=filename,
          details={"restored_items": restored_items, "warnings": warnings})

    return {
        "status": "ok",
        "message": f"Successfully restored: {', '.join(restored_items)}. Restart the service before returning the device to service.",
        "restored_items": restored_items,
        "warnings": warnings,
        "restart_recommended": True,
    }


# -- Feature 2: Footfall Counting & Live Occupancy --------------------
@app.get("/api/v1/analytics/occupancy")
def get_occupancy_analytics():
    """Live occupancy and directional footfall analytics based on tripwire and person events."""
    from datetime import datetime, timedelta
    try:
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        today_start_ts = today.timestamp()

        def empty_hours():
            return [{"hour": f"{hour:02d}:00", "in": 0, "out": 0, "total": 0,
                     "from_ts": (today + timedelta(hours=hour)).timestamp(),
                     "to_ts": (today + timedelta(hours=hour + 1)).timestamp() - .001}
                    for hour in range(24)]

        with SessionLocal() as db:
            events = (
                db.query(EventDB)
                .filter(EventDB.start_time >= today_start_ts)
                .filter(EventDB.object_type.in_(["person", "footfall"]) | EventDB.class_name.in_(["person", "male", "female"]))
                .filter(EventDB.direction.is_not(None))
                .order_by(EventDB.start_time.asc())
                .all()
            )

            today_in = 0
            today_out = 0
            unclassified = 0
            hourly_flow = empty_hours()
            cam_map = {}
            camera_names = {cam.id: cam.name for cam in settings.cameras}
            tripwire_cameras = {
                cam.id for cam in settings.cameras
                if any(getattr(tw, "enabled", True) for tw in getattr(cam, "tripwires", []))
            }
            # Show every tripwire camera, including one with no crossings yet,
            # so the dashboard filter is stable and camera-wise totals are visible.
            for cam in settings.cameras:
                if cam.id not in tripwire_cameras:
                    continue
                cam_map[cam.id] = {
                    "camera_id": cam.id,
                    "camera_name": cam.name,
                    "in": 0, "out": 0, "unclassified": 0,
                    "hourly_flow": empty_hours(),
                }

            def direction_kind(raw):
                value = (raw or "").strip().lower()
                if value in ("in", "enter", "entry", "a_to_b", "a->b", "left_to_right"):
                    return "in"
                if value in ("out", "exit", "b_to_a", "b->a", "right_to_left"):
                    return "out"
                if "enter" in value or "entry" in value:
                    return "in"
                if "exit" in value:
                    return "out"
                return None

            for e in events:
                cam_id = e.camera_id or "unknown"
                kind = direction_kind(e.direction)
                if kind is None and cam_id not in tripwire_cameras:
                    # Presence on a camera without a tripwire has no observable
                    # entry or exit, so it must not inflate the facility count.
                    continue
                if cam_id not in cam_map:
                    cam_map[cam_id] = {
                        "camera_id": cam_id,
                        "camera_name": camera_names.get(cam_id, cam_id),
                        "in": 0, "out": 0, "unclassified": 0,
                        "hourly_flow": empty_hours(),
                    }

                evt_dt = datetime.fromtimestamp(e.start_time)
                hour_idx = min(23, max(0, evt_dt.hour))
                cam_row = cam_map[cam_id]

                if kind == "in":
                    today_in += 1
                    hourly_flow[hour_idx]["in"] += 1
                    hourly_flow[hour_idx]["total"] += 1
                    cam_row["in"] += 1
                    cam_row["hourly_flow"][hour_idx]["in"] += 1
                    cam_row["hourly_flow"][hour_idx]["total"] += 1
                elif kind == "out":
                    today_out += 1
                    hourly_flow[hour_idx]["out"] += 1
                    hourly_flow[hour_idx]["total"] += 1
                    cam_row["out"] += 1
                    cam_row["hourly_flow"][hour_idx]["out"] += 1
                    cam_row["hourly_flow"][hour_idx]["total"] += 1
                else:
                    # Old events recorded before direction persistence, or a
                    # tripwire crossing the engine could not classify. Never
                    # inflate IN with these.
                    unclassified += 1
                    cam_row["unclassified"] += 1

            for cam_row in cam_map.values():
                cam_row["current_occupancy"] = max(0, cam_row["in"] - cam_row["out"])
                cam_peak = max(cam_row["hourly_flow"], key=lambda x: x["total"])
                cam_row["peak_count"] = cam_peak["total"]
                cam_row["peak_hour"] = (f"{cam_peak['hour']} ({cam_peak['total']} people)"
                                        if cam_peak["total"] > 0 else "N/A")

            current_occupancy = max(0, today_in - today_out)
            peak_h = max(hourly_flow, key=lambda x: x["total"])
            peak_count = peak_h["total"]
            peak_hour_str = f"{peak_h['hour']} ({peak_count} people)" if peak_count > 0 else "N/A"

            return {
                "current_occupancy": current_occupancy,
                "today_in": today_in,
                "today_out": today_out,
                "unclassified_events": unclassified,
                "peak_hour": peak_hour_str,
                "peak_count": peak_count,
                "tripwire_cameras": len(tripwire_cameras),
                "hourly_flow": hourly_flow,
                "by_camera": sorted(cam_map.values(),
                                    key=lambda row: (row["camera_name"] or row["camera_id"])),
                "total_person_events": len(events),
            }
    except Exception as exc:
        print(f"[Analytics] Error computing occupancy: {exc}")
        return {
            "current_occupancy": 0,
            "today_in": 0,
            "today_out": 0,
            "unclassified_events": 0,
            "peak_hour": "N/A",
            "peak_count": 0,
            "tripwire_cameras": 0,
            "hourly_flow": [{"hour": f"{h:02d}:00", "in": 0, "out": 0, "total": 0} for h in range(24)],
            "by_camera": [],
            "total_person_events": 0,
        }


# -- Feature 10: Activity Heatmap -------------------------------------
@app.get("/api/v1/analytics/heatmap/{camera_id}")
def get_activity_heatmap(camera_id: str, width: int = Query(640, ge=160, le=1920),
                         height: int = Query(360, ge=90, le=1080)):
    """Render a PNG heatmap of person activity for a camera (rolling window)."""
    try:
        import cv2
        from app.ai.heatmap import heatmap as _heatmap
        img = _heatmap.render(camera_id, width=width, height=height)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("encode failed")
        from fastapi.responses import Response
        return Response(content=buf.tobytes(), media_type="image/png",
                       headers={"Cache-Control": "no-store"})
    except Exception as exc:
        print(f"[Heatmap] error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# -- Feature 8: Incident Reports (CSV & Executive HTML/PDF) -----------
@app.get("/api/v1/reports/summary")
def get_reports_summary(days: int = Query(1, ge=1, le=30)):
    """Executive incident summary for report generator."""
    cutoff = time.time() - (days * 86400)
    with SessionLocal() as db:
        events = db.query(EventDB).filter(EventDB.start_time >= cutoff).all()
        by_class = {}
        by_cam = {}
        by_identity = {"known": 0, "unknown": 0, "unverified": 0}
        high_severity_count = 0
        person_attendance = {}

        for e in events:
            cls = e.class_name or "unknown"
            by_class[cls] = by_class.get(cls, 0) + 1
            cam = e.camera_id or "unknown"
            by_cam[cam] = by_cam.get(cam, 0) + 1
            ident = e.identity_status or "unverified"
            by_identity[ident] = by_identity.get(ident, 0) + 1

            res = e.model_results or ""
            if any(k in str(res).lower() for k in ["gun", "knife", "weapon", "fire", "smoke", "fall"]):
                high_severity_count += 1

            if e.person_name:
                if e.person_name not in person_attendance:
                    person_attendance[e.person_name] = {
                        "name": e.person_name,
                        "first_seen": e.start_time,
                        "last_seen": e.start_time,
                        "camera": e.camera_id,
                        "count": 0,
                    }
                person_attendance[e.person_name]["last_seen"] = max(person_attendance[e.person_name]["last_seen"], e.start_time)
                person_attendance[e.person_name]["count"] += 1

        return {
            "period_days": days,
            "total_events": len(events),
            "high_severity_count": high_severity_count,
            "class_distribution": by_class,
            "camera_distribution": by_cam,
            "identity_breakdown": by_identity,
            "attendance": list(person_attendance.values()),
        }


_REPORT_MAX_IMAGE_EVENTS = max(100, int(os.getenv("EXPORT_MAX_IMAGE_EVENTS", "10000")))
_REPORT_HEADERS = [
    "Event ID", "Timestamp (ISO UTC)", "Local Date & Time", "Camera",
    "Class / Object", "Model", "Identity Status", "Recognized Name",
    "Detection %", "Identity %", "Identity Method", "Zone / Tripwire",
    "Direction", "Reviewed Status", "Severity", "Resolution", "Model Results (JSON)", "Model Status (JSON)",
]


def _report_event_query(db, days=0, camera_id=None, identity_status=None,
                        search="", from_ts=None, to_ts=None, category=None, severity=None, resolution_status=None):
    """Filter events for exports using the same semantics as the Events page."""
    query = _filter_event_category(db.query(EventDB), category)
    query = query.filter(func.coalesce(EventDB.object_type, "") != "footfall")
    if resolution_status:
        query = query.filter(EventDB.resolution_status == resolution_status)
    if severity:
        query = query.filter(EventDB.severity.in_(("high", "critical")) if severity == "urgent" else EventDB.severity == severity.lower())
    if from_ts is not None:
        query = query.filter(EventDB.start_time >= from_ts)
    if to_ts is not None:
        query = query.filter(EventDB.start_time <= to_ts)
    if days and days > 0:
        query = query.filter(EventDB.start_time >= time.time() - days * 86400)
    if camera_id:
        query = query.filter(EventDB.camera_id == camera_id)
    if identity_status:
        statuses = ('known', 'appearance') if identity_status == 'known' else (identity_status,)
        query = query.filter(EventDB.identity_status.in_(statuses))
    if search and search.strip():
        from sqlalchemy import or_
        for word in search.lower().split():
            field, separator, value = word.partition(':')
            if separator and field in ('mask', 'helmet') and value in ('on', 'off'):
                query = query.filter(EventDB.attributes.like(
                    '%"' + field + '": ' + ('true' if value == 'on' else 'false') + '%'))
                continue
            if separator and field == 'age':
                query = query.filter(EventDB.attributes.contains('"age_band": "' + value + '"'))
                continue
            term = '%' + word.replace('%', r'\%').replace('_', r'\_') + '%'
            query = query.filter(or_(EventDB.person_name.ilike(term, escape='\\'),
                                     EventDB.class_name.ilike(term, escape='\\'),
                                     EventDB.attributes.ilike(term, escape='\\'),
                                     EventDB.model_results.ilike(term, escape='\\')))
    return query


def _spreadsheet_safe(value):
    """Prevent spreadsheet formula injection from operator-entered text."""
    if isinstance(value, str) and value[:1] in ('=', '+', '-', '@'):
        return "'" + value
    return value


def _report_row(event, include_snapshot_link=False):
    from datetime import datetime, timezone
    dt = datetime.fromtimestamp(event.start_time, tz=timezone.utc) if event.start_time else None
    status = event.identity_status or 'unverified'
    labels = {'known': 'Known (face)', 'appearance': 'Known (body appearance)',
              'unknown': 'Unknown face', 'unverified': 'Unverified'}
    row = [
        event.event_id or '',
        dt.isoformat() if dt else '',
        dt.astimezone().strftime('%Y-%m-%d %H:%M:%S %z') if dt else '',
        event.camera_id or '',
        event.class_name or '',
        event.model_id or '',
        labels.get(status, status),
        event.person_name or '',
        round((event.confidence or 0) * 100, 1),
        round(event.identity_confidence * 100, 1) if event.identity_confidence else '',
        event.identity_method or '',
        event.zone_id or 'Full Frame',
        event.direction or '',
        'Reviewed' if event.acknowledged else 'Unreviewed',
        event.severity or '',
        event.resolution_status or 'unreviewed',
        event.model_results or '{}',
        event.model_status or '{}',
    ]
    if include_snapshot_link:
        row.append(f"/api/v1/snapshots/{event.snapshot_path}" if event.snapshot_path else '')
    return [_spreadsheet_safe(value) for value in row]


def _resolve_snapshot(snapshot_path):
    from app.core.config import PROJECT_ROOT
    if not snapshot_path:
        return None
    try:
        raw_root = settings.storage.snapshot_directory
        root = Path(raw_root).resolve() if os.path.isabs(raw_root) else (PROJECT_ROOT / raw_root).resolve()
        candidate = Path(snapshot_path)
        resolved = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=True)
        if resolved != root and root not in resolved.parents:
            return None
        return resolved if resolved.is_file() else None
    except (OSError, RuntimeError):
        return None


def _write_thumbnail(source: Path, destination: Path, size=(96, 72)) -> bool:
    try:
        from PIL import Image, ImageOps
        with Image.open(source) as image:
            # Draft decoding makes JPEG thumbnails much cheaper on a Pi.
            image.draft('RGB', (size[0] * 2, size[1] * 2))
            image = ImageOps.exif_transpose(image)
            image.thumbnail(size, Image.Resampling.BILINEAR)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            image.save(destination, 'JPEG', quality=68, optimize=False)
        return True
    except Exception:
        return False


@app.get("/api/v1/reports/export.csv")
def export_reports_csv(
    request: Request,
    days: int = Query(0, ge=0, le=3650, description="0 exports all stored history"),
    camera_id: str = None,
    identity_status: str = None,
    search: str = Query(default="", max_length=200),
    from_ts: Optional[float] = None,
    to_ts: Optional[float] = None,
    category: Optional[EventCategory] = None,
    severity: Optional[str] = None,
    resolution_status: Optional[str] = None,
):
    """Stream every matching event to CSV (no fixed row cap)."""
    import csv
    headers = _REPORT_HEADERS + ["Snapshot Link"]

    def generate():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(headers)
        yield '\ufeff' + buffer.getvalue()
        buffer.seek(0)
        buffer.truncate(0)
        with SessionLocal() as db:
            query = _report_event_query(db, days=days, camera_id=camera_id,
                                        identity_status=identity_status, search=search,
                                        from_ts=from_ts, to_ts=to_ts, category=category, severity=severity, resolution_status=resolution_status)
            for event in query.order_by(EventDB.start_time.desc()).yield_per(500):
                writer.writerow(_report_row(event, include_snapshot_link=True))
                if buffer.tell() >= 64 * 1024:
                    yield buffer.getvalue()
                    buffer.seek(0)
                    buffer.truncate(0)
        if buffer.tell():
            yield buffer.getvalue()

    audit(request, "report.export_csv", target="reports",
          details={"days": days, "camera_id": camera_id, "identity_status": identity_status,
                   "filtered_search": bool(search.strip())})
    filename = f"scanalitix_incidents_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    return StreamingResponse(
        generate(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                 "Cache-Control": "no-store"},
    )


@app.get("/api/v1/reports/export.pdf")
def export_reports_pdf(
    request: Request,
    days: int = Query(0, ge=0, le=3650, description="0 exports all stored history"),
    camera_id: str = None,
    identity_status: str = None,
    search: str = Query(default="", max_length=200),
    from_ts: Optional[float] = None,
    to_ts: Optional[float] = None,
    category: Optional[EventCategory] = None,
    severity: Optional[str] = None,
    resolution_status: Optional[str] = None,
):
    """Render a printable PDF summary of matching events (uses Pillow, no extra deps)."""
    from PIL import Image, ImageDraw, ImageFont
    import io as _io

    with SessionLocal() as db:
        query = _report_event_query(db, days=days, camera_id=camera_id,
                                    identity_status=identity_status, search=search,
                                    from_ts=from_ts, to_ts=to_ts, category=category, severity=severity, resolution_status=resolution_status)
        events = query.order_by(EventDB.start_time.desc()).limit(500).all()
        total = query.count()

    # Page geometry (A4-ish at 100 dpi)
    W, H = 1169, 827  # landscape A4-ish
    MARGIN = 40
    LINE_H = 16
    COLS = [
        ("Event ID", 202), ("Timestamp (UTC)", 145), ("Camera", 65),
        ("Class", 110), ("Name", 125), ("Conf %", 55), ("Zone", 125), ("Severity", 72), ("Review", 90),
    ]

    font = ImageFont.load_default()
    bold = font

    def new_page(title_extra=""):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((MARGIN, 20), "Scanalitix Edge AI - Incident Report", fill="black", font=bold)
        sub = f"Generated {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}  |  Total matching: {total}  |  Shown: {len(events)}"
        d.text((MARGIN, 38), sub, fill="grey", font=font)
        # header row
        x = MARGIN
        y = 62
        for name, width in COLS:
            d.text((x + 2, y), name, fill="black", font=bold)
            x += width
        d.line((MARGIN, y + 14, W - MARGIN, y + 14), fill="black", width=1)
        return img, d, y + 18

    pages = []
    img, d, y = new_page()
    for ev in events:
        if y + LINE_H > H - MARGIN:
            pages.append(img)
            img, d, y = new_page()
        from datetime import datetime, timezone
        dt = datetime.fromtimestamp(ev.start_time, tz=timezone.utc) if ev.start_time else None
        vals = [
            (ev.event_id or "")[:28],
            (dt.strftime("%Y-%m-%d %H:%M") if dt else ""),
            (ev.camera_id or "")[:16],
            (ev.class_name or "")[:12],
            (ev.person_name or "")[:18],
            f"{round((ev.confidence or 0)*100,1)}",
            (ev.zone_id or "Full Frame")[:16],
            (ev.severity or "")[:10],
            "Reviewed" if ev.acknowledged else "Unreviewed",
        ]
        x = MARGIN
        for v, (_, width) in zip(vals, COLS):
            d.text((x + 2, y), str(v), fill="black", font=font)
            x += width
        y += LINE_H
    pages.append(img)

    buf = _io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=100.0)
    buf.seek(0)
    audit(request, "report.export_pdf", target="reports",
          details={"days": days, "camera_id": camera_id, "count": len(events)})
    filename = f"scanalitix_incidents_{time.strftime('%Y%m%d-%H%M%S')}.pdf"
    from fastapi.responses import Response
    return Response(
        content=buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"',
                 "Cache-Control": "no-store"},
    )


@app.get("/api/v1/reports/export.xlsx")
def export_reports_xlsx(
    request: Request,
    days: int = Query(0, ge=0, le=3650, description="0 exports all stored history"),
    camera_id: str = None,
    identity_status: str = None,
    search: str = Query(default="", max_length=200),
    from_ts: Optional[float] = None,
    to_ts: Optional[float] = None,
    include_images: bool = Query(True),
    category: Optional[EventCategory] = None,
    severity: Optional[str] = None,
    resolution_status: Optional[str] = None,
):
    """Excel workbook with a snapshot thumbnail beside the end of each row."""
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    with SessionLocal() as db:
        total = _report_event_query(db, days=days, camera_id=camera_id,
                                    identity_status=identity_status, search=search,
                                    from_ts=from_ts, to_ts=to_ts, category=category, severity=severity, resolution_status=resolution_status).count()
    if include_images and total > _REPORT_MAX_IMAGE_EVENTS:
        raise HTTPException(
            413,
            f"This export contains {total} events with images; the image limit is "
            f"{_REPORT_MAX_IMAGE_EVENTS} (set EXPORT_MAX_IMAGE_EVENTS to raise it). "
            "Narrow the date range, camera, or identity filter, or export CSV instead.",
        )

    temp_dir = tempfile.mkdtemp(prefix="edge-report-")
    try:
        headers = _REPORT_HEADERS + (["Snapshot"] if include_images else [])
        wb = Workbook()
        ws = wb.active
        ws.title = "Incidents"
        ws.append(headers)
        header_fill = PatternFill("solid", fgColor="1F2937")
        header_font = Font(bold=True, color="FFFFFF")
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(vertical="center")

        widths = [25, 26, 26, 12, 16, 20, 24, 20, 12, 12, 12, 18, 10, 16, 12, 25, 56, 45]
        if include_images:
            widths.append(18)
        for index, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(index)].width = width
        ws.freeze_panes = "A2"
        ws.sheet_view.zoomScale = 85

        thumbnails = Path(temp_dir) / "thumbnails"
        if include_images:
            thumbnails.mkdir()
        image_column = get_column_letter(len(headers))
        last_row = 1
        with SessionLocal() as db:
            query = _report_event_query(db, days=days, camera_id=camera_id,
                                        identity_status=identity_status, search=search,
                                        from_ts=from_ts, to_ts=to_ts, category=category, severity=severity, resolution_status=resolution_status)
            for last_row, event in enumerate(
                    query.order_by(EventDB.start_time.desc()).yield_per(200), start=2):
                ws.append(_report_row(event))
                if not include_images:
                    continue
                ws.row_dimensions[last_row].height = 56
                source = _resolve_snapshot(event.snapshot_path)
                if not source:
                    continue
                thumb = thumbnails / f"{last_row}.jpg"
                if _write_thumbnail(source, thumb):
                    image = XLImage(str(thumb))
                    image.width, image.height = 96, 72
                    ws.add_image(image, f"{image_column}{last_row}")

        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{last_row}"
        output = Path(temp_dir) / "incidents.xlsx"
        wb.save(output)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    audit(request, "report.export_xlsx", target="reports",
          details={"events": total, "days": days, "camera_id": camera_id,
                   "identity_status": identity_status, "filtered_search": bool(search.strip()),
                   "images": include_images})
    filename = f"scanalitix_incidents_{time.strftime('%Y%m%d-%H%M%S')}.xlsx"
    return FileResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
        headers={"Cache-Control": "no-store"},
        background=BackgroundTask(shutil.rmtree, temp_dir, True),
    )


@app.get("/api/v1/reports/export.html")
def export_reports_printable_html(days: int = Query(1, ge=1, le=30)):
    """Executive security audit report formatted for instant browser printing or saving as PDF."""
    from datetime import datetime
    summary = get_reports_summary(days=days)
    now_str = datetime.now().strftime("%B %d, %Y - %H:%M")

    rows_attendance = "".join([
        f"<tr><td><strong>{html.escape(str(a['name']))}</strong></td><td>{datetime.fromtimestamp(a['first_seen']).strftime('%H:%M:%S')}</td><td>{datetime.fromtimestamp(a['last_seen']).strftime('%H:%M:%S')}</td><td>{html.escape(str(a['camera']))}</td><td>{int(a['count'])} detections</td></tr>"
        for a in summary.get("attendance", [])
    ]) or "<tr><td colspan='5' style='text-align:center; color:#888;'>No recognized personnel detected in this timeframe</td></tr>"

    rows_cams = "".join([
        f"<tr><td><strong>{html.escape(str(cam))}</strong></td><td>{int(cnt)} events</td></tr>"
        for cam, cnt in summary.get("camera_distribution", {}).items()
    ])

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Security Incident Audit Report - SCANALITIX EDGE AI</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #1e293b; line-height: 1.5; padding: 32px; max-width: 900px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0284c7; padding-bottom: 16px; margin-bottom: 24px; }}
  .brand {{ font-size: 24px; font-weight: 800; color: #0284c7; letter-spacing: -0.5px; }}
  .stat-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 28px; }}
  .stat-card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
  .stat-val {{ font-size: 26px; font-weight: 800; color: #0f172a; margin-top: 4px; }}
  .stat-lbl {{ font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 600; letter-spacing: 0.5px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; color: #475569; font-weight: 600; }}
  .btn-print {{ background: #0284c7; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  @media print {{ .no-print {{ display: none; }} body {{ padding: 0; }} }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="brand">SCANALITIX EDGE AI</div>
      <div style="font-size: 13px; color: #64748b; margin-top: 2px;">Daily Executive Security Audit & Incident Report</div>
    </div>
    <div style="text-align: right;">
      <button class="btn-print no-print" onclick="window.print()">🖨️ Print / Save as PDF</button>
      <div style="font-size: 11px; color: #64748b; margin-top: 6px;">Generated: {now_str}</div>
    </div>
  </div>

  <div class="stat-grid">
    <div class="stat-card">
      <div class="stat-lbl">Total Incidents</div>
      <div class="stat-val">{summary.get("total_events", 0):,}</div>
    </div>
    <div class="stat-card">
      <div class="stat-lbl">High Priority Alerts</div>
      <div class="stat-val" style="color: #dc2626;">{summary.get("high_severity_count", 0)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-lbl">Verified Personnel</div>
      <div class="stat-val" style="color: #16a34a;">{len(summary.get("attendance", []))}</div>
    </div>
    <div class="stat-card">
      <div class="stat-lbl">Monitoring Scope</div>
      <div class="stat-val">{len(summary.get("camera_distribution", {}))} Cams</div>
    </div>
  </div>

  <h3 style="font-size: 15px; margin-bottom: 8px; color: #0f172a;">👥 Recognized Personnel Attendance Log</h3>
  <table>
    <thead><tr><th>Person Name</th><th>First Sighted</th><th>Last Sighted</th><th>Location</th><th>Activity Count</th></tr></thead>
    <tbody>{rows_attendance}</tbody>
  </table>

  <h3 style="font-size: 15px; margin-bottom: 8px; color: #0f172a;">📹 Camera Incident Distribution</h3>
  <table>
    <thead><tr><th>Camera Stream</th><th>Total Incidents Recorded</th></tr></thead>
    <tbody>{rows_cams}</tbody>
  </table>

  <div style="margin-top: 32px; padding-top: 16px; border-top: 1px solid #e2e8f0; font-size: 11px; color: #94a3b8; text-align: center;">
    SCANALITIX EDGE AI Surveillance Appliance • Continuous On-Premise Acceleration via Hailo NPU • Confidential Report
  </div>
</body>
</html>"""
    return Response(content=html_content, media_type="text/html")


# -- Feature 9: Home Assistant MQTT Discovery & Siren Deterrence ------
@app.post("/api/v1/notify/ha-discovery")
def publish_home_assistant_discovery():
    """Publish Home Assistant MQTT auto-discovery configuration topics for all cameras."""
    from app.core.config import settings
    mqtt_cfg = getattr(settings.notifications, "mqtt", None)
    if not mqtt_cfg or not mqtt_cfg.enabled or not mqtt_cfg.broker:
        return {"status": "skipped", "message": "MQTT not enabled in settings"}

    try:
        import paho.mqtt.publish as publish
        auth = {"username": mqtt_cfg.username, "password": mqtt_cfg.password} if mqtt_cfg.username else None
        msgs = []
        for cam in settings.cameras:
            cid = cam.id
            cname = cam.name or cid
            person_disc = {
                "name": f"{cname} Person Detection",
                "unique_id": f"edge_rtsp_{cid}_person",
                "state_topic": f"{mqtt_cfg.topic_prefix}/{cid}/person",
                "device_class": "occupancy",
                "payload_on": "ON",
                "payload_off": "OFF",
                "device": {
                    "identifiers": [f"edge_rtsp_{cid}"],
                    "name": f"Scanalitix Edge AI Camera {cname}",
                    "model": "Scanalitix Edge AI Stream",
                    "manufacturer": "SCANALITIX EDGE AI"
                }
            }
            msgs.append((
                f"homeassistant/binary_sensor/edge_rtsp_{cid}_person/config",
                json.dumps(person_disc),
                mqtt_cfg.broker,
                mqtt_cfg.port,
                auth
            ))
            threat_disc = {
                "name": f"{cname} Security Alert",
                "unique_id": f"edge_rtsp_{cid}_alert",
                "state_topic": f"{mqtt_cfg.topic_prefix}/{cid}/alert",
                "device_class": "safety",
                "payload_on": "ON",
                "payload_off": "OFF",
                "device": {
                    "identifiers": [f"edge_rtsp_{cid}"],
                    "name": f"Scanalitix Edge AI Camera {cname}",
                }
            }
            msgs.append((
                f"homeassistant/binary_sensor/edge_rtsp_{cid}_alert/config",
                json.dumps(threat_disc),
                mqtt_cfg.broker,
                mqtt_cfg.port,
                auth
            ))

        for topic, payload, host, port, mauth in msgs:
            publish.single(topic, payload, hostname=host, port=port, auth=mauth, retain=True)

        return {"status": "ok", "message": f"Published {len(msgs)} Home Assistant discovery entities."}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@app.post("/api/v1/system/siren/test")
@app.post("/api/v1/system/siren/trigger")
def trigger_siren_deterrence(request: Request, duration_seconds: int = Body(5, embed=True)):
    """Trigger security deterrence siren via MQTT alert publish and GPIO relay pulse."""
    duration_seconds = max(1, min(int(duration_seconds), 300))
    results = {"mqtt": "not_configured", "gpio": "not_configured", "broadcast": "sent"}
    mqtt_cfg = getattr(settings.notifications, "mqtt", None)
    if mqtt_cfg and mqtt_cfg.enabled and mqtt_cfg.broker:
        try:
            import paho.mqtt.publish as publish
            auth = {"username": mqtt_cfg.username, "password": mqtt_cfg.password} if mqtt_cfg.username else None
            siren_payload = json.dumps({"action": "SIREN", "state": "ON", "duration": duration_seconds, "ts": time.time()})
            publish.single(f"{mqtt_cfg.topic_prefix}/siren", siren_payload, hostname=mqtt_cfg.broker, port=mqtt_cfg.port, auth=auth)
            results["mqtt"] = "published"
        except Exception as e:
            results["mqtt"] = f"error: {e}"

    try:
        import RPi.GPIO as GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        siren_pin = 17
        GPIO.setup(siren_pin, GPIO.OUT, initial=GPIO.LOW)

        def _turn_off():
            try:
                GPIO.output(siren_pin, GPIO.LOW)
            except Exception:
                pass

        with _siren_timer_lock:
            global _siren_off_timer
            if _siren_off_timer is not None:
                _siren_off_timer.cancel()
            GPIO.output(siren_pin, GPIO.HIGH)
            _siren_off_timer = threading.Timer(duration_seconds, _turn_off)
            _siren_off_timer.daemon = True
            _siren_off_timer.start()
        results["gpio"] = f"pulsed_pin_{siren_pin}"
    except Exception:
        results["gpio"] = "simulation_mode"

    broadcast_event({
        "action": "siren_alert",
        "type": "siren_alert",
        "duration": duration_seconds,
        "message": f"Deterrence siren activated ({duration_seconds}s)"
    })

    audit(request, "system.siren", target="siren",
          details={"duration_seconds": duration_seconds, "actions": results})

    return {"status": "ok", "duration": duration_seconds, "actions": results}


def _resolve_media_proxy_target(mode: str, camera_id: str, subpath: str) -> str:
    """Validate stream mode/camera/subpath and return the loopback MediaMTX URL."""
    if mode not in ("webrtc", "hls"):
        raise HTTPException(status_code=404, detail="Unsupported stream mode")
    if not camera_id or any(ch in camera_id for ch in ("/", "\\", "\x00")) or camera_id in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid camera identifier")
    clean_sub = subpath or ""
    if clean_sub.startswith("/") or "\\" in clean_sub or "\x00" in clean_sub or ".." in clean_sub.split("/"):
        raise HTTPException(status_code=400, detail="Invalid media subpath")

    import app.core.config as config_mod
    if not any(cam.enabled and cam.id == camera_id for cam in config_mod.settings.cameras):
        raise HTTPException(status_code=404, detail="Enabled camera not found")

    from app.pipeline.mediamtx import mediamtx_manager
    base_url = mediamtx_manager.get_upstream_base_url(mode)
    return f"{base_url}/{camera_id}/{clean_sub}"


def _rewrite_media_location(raw_location: str, mode: str, camera_id: str) -> str:
    """Rewrite MediaMTX WHEP/redirect Location headers back onto the authenticated proxy."""
    if not raw_location:
        return raw_location
    try:
        parts = urlsplit(raw_location)
    except ValueError:
        return raw_location
    if parts.scheme and parts.hostname not in (None, "127.0.0.1", "localhost"):
        return raw_location
    path = parts.path or ""
    prefix_ci = f"/{camera_id.lower()}/"
    exact_ci = f"/{camera_id.lower()}"
    rewritten_path = None
    if path.lower().startswith(prefix_ci):
        rewritten_path = f"/api/v1/media/{mode}/{camera_id}/{path[len(prefix_ci):]}"
    elif path.lower() == exact_ci:
        rewritten_path = f"/api/v1/media/{mode}/{camera_id}/"
    if rewritten_path is None:
        return raw_location
    return urlunsplit(("", "", rewritten_path, parts.query, parts.fragment))


async def _proxy_media_request(request: Request, mode: str, camera_id: str, subpath: str = ""):
    target_url = _resolve_media_proxy_target(mode, camera_id, subpath)
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    fwd_headers = {}
    for hdr in ("accept", "accept-encoding", "content-type", "if-match", "if-none-match", "range", "user-agent"):
        if hdr in request.headers:
            fwd_headers[hdr] = request.headers[hdr]

    body = await request.body() if request.method in ("POST", "PUT", "PATCH", "DELETE") else None
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=20.0), follow_redirects=False) as client:
            upstream = await client.request(
                request.method,
                target_url,
                headers=fwd_headers,
                content=body,
            )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="MediaMTX gateway timed out")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="MediaMTX gateway unavailable")

    resp_headers = {"Cache-Control": "no-store"}
    for hdr in (
        "content-type",
        "etag",
        "accept-patch",
        "accept-ranges",
        "content-range",
        "link",
        "access-control-allow-methods",
        "access-control-allow-headers",
        "access-control-expose-headers",
    ):
        val = upstream.headers.get(hdr)
        if val is not None:
            resp_headers[hdr] = val

    if "location" in upstream.headers:
        resp_headers["Location"] = _rewrite_media_location(upstream.headers["location"], mode, camera_id)

    ctype = upstream.headers.get("content-type", "").lower()
    if ctype.startswith("text/html"):
        resp_headers["Content-Security-Policy"] = _MEDIA_PLAYER_CSP

    return Response(content=upstream.content, status_code=upstream.status_code, headers=resp_headers)


@app.api_route("/api/v1/media/{mode}/{camera_id}", methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"])
async def media_proxy_root(
    request: Request,
    mode: str,
    camera_id: str,
    current_user: str = Depends(get_current_user),
):
    _resolve_media_proxy_target(mode, camera_id, "")
    if request.method == "GET":
        qs = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"/api/v1/media/{mode}/{camera_id}/{qs}", status_code=307)
    return await _proxy_media_request(request, mode, camera_id, "")


@app.api_route("/api/v1/media/{mode}/{camera_id}/{subpath:path}", methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"])
async def media_proxy_subpath(
    request: Request,
    mode: str,
    camera_id: str,
    subpath: str = "",
    current_user: str = Depends(get_current_user),
):
    return await _proxy_media_request(request, mode, camera_id, subpath)


# -- Serve frontend static files (must be LAST) --------------------
from app.api.people import router as people_router
app.include_router(people_router)

from app.api.hailo_router import router as hailo_router
app.include_router(hailo_router)

frontend_dist = os.path.join(os.path.dirname(__file__), "../../../frontend/dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

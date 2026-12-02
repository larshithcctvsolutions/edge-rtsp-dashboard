"""Two-way Telegram bot command handler strictly scoped to configured chat_id."""

import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import requests

import app.core.config as config_mod
from app.core.config import CONFIG_PATH, load_config, settings


_VALID_MODES = ("away", "home", "night")


def is_authorized_chat(chat_id: object, configured_chat_id: object) -> bool:
    """Reject empty or mismatched chat IDs so arbitrary users cannot control the appliance."""
    cfg_id = str(configured_chat_id or "").strip()
    incoming = str(chat_id or "").strip()
    return bool(cfg_id and incoming and incoming == cfg_id)


def _persist_security_mode(mode: str) -> str:
    import yaml

    mode_l = str(mode or "").strip().lower()
    if mode_l not in _VALID_MODES:
        raise ValueError(f"Unsupported security mode: {mode}")

    cfg_path = config_mod.CONFIG_PATH
    data = {}
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data["security_mode"] = mode_l
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)
    fresh = load_config(str(cfg_path))
    for field in config_mod.AppConfig.model_fields:
        setattr(config_mod.settings, field, getattr(fresh, field))
    config_mod.settings.security_mode = mode_l
    return mode_l


def handle_telegram_command(text: str, chat_id: object) -> Tuple[Optional[str], Optional[bytes]]:
    """Execute one slash command from Telegram, returning (message, optional_jpeg_bytes)."""
    tg = getattr(getattr(settings, "notifications", None), "telegram", None)
    configured = getattr(tg, "chat_id", "") if tg else ""
    if not is_authorized_chat(chat_id, configured):
        return None, None

    raw = str(text or "").strip()
    if not raw.startswith("/"):
        return None, None

    parts = raw.split()
    cmd = parts[0].split("@")[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        return (
            "SCANALITIX Edge AI Commands:\n"
            "/status - System mode, cameras & active alerts\n"
            "/snap [cam_id] - Latest frame snapshot\n"
            "/door - Door/shutter state summary\n"
            "/mode [away|home|night] - Get or switch security mode\n"
            "/mute [minutes] - Snooze non-critical alerts (default 30m)\n"
            "/unmute - Resume notifications\n"
            "/ack - Acknowledge open events"
        ), None

    if cmd == "/status":
        from app.events.snooze import alert_snooze_manager
        from app.storage.database import EventDB, SessionLocal

        mode = str(getattr(settings, "security_mode", "away") or "away").upper()
        online_cams = 0
        total_cams = len(getattr(settings, "cameras", []) or [])
        try:
            main_mod = sys.modules.get("main") or sys.modules.get("__main__")
            mgr = getattr(main_mod, "_camera_manager", None)
            if mgr:
                for c in settings.cameras:
                    p = mgr.get_pipeline(c.id)
                    if p and p.status().get("connected"):
                        online_cams += 1
        except Exception:
            pass
        unack = 0
        try:
            with SessionLocal() as db:
                unack = db.query(EventDB).filter(EventDB.acknowledged == False).count()
        except Exception:
            pass
        snoozes = len(alert_snooze_manager.list_snoozes())
        return (
            f"Site: {getattr(getattr(settings, 'site', None), 'name', 'Edge Site')}\n"
            f"Security Mode: {mode}\n"
            f"Cameras Online: {online_cams}/{total_cams}\n"
            f"Unacknowledged Events: {unack}\n"
            f"Active Snoozes: {snoozes}"
        ), None

    if cmd == "/door":
        lines = []
        try:
            main_mod = sys.modules.get("main") or sys.modules.get("__main__")
            mon = getattr(main_mod, "_door_state_monitor", None)
            for c in getattr(settings, "cameras", []) or []:
                for kind in ("door", "door2", "shutter", "shutter2"):
                    if getattr(c, f"{kind}_state_roi", None) is None:
                        continue
                    st = mon.status(c.id, time.time(), kind).get("state", "waiting") if mon else "waiting"
                    lines.append(f"{c.name or c.id} ({kind}): {st}")
        except Exception:
            pass
        return ("\n".join(lines) if lines else "No door/shutter ROIs configured."), None

    if cmd == "/mode":
        if not arg:
            cur = str(getattr(settings, "security_mode", "away") or "away")
            return f"Current security mode: {cur}\nUsage: /mode away | home | night", None
        try:
            updated = _persist_security_mode(arg)
            return f"Security mode updated to: {updated.upper()}", None
        except ValueError:
            return "Invalid mode. Choose one of: away, home, night", None

    if cmd == "/mute":
        from app.events.snooze import alert_snooze_manager
        try:
            mins = max(1, min(1440, int(arg))) if arg else 30
        except ValueError:
            mins = 30
        alert_snooze_manager.snooze(None, mins, reason="Muted via Telegram", created_by="telegram")
        return f"Non-critical notifications muted for {mins} minute(s). Life-safety alerts remain active.", None

    if cmd == "/unmute":
        from app.events.snooze import alert_snooze_manager
        alert_snooze_manager.cancel_snooze(None)
        return "Notifications resumed (global snooze cleared).", None

    if cmd == "/ack":
        from app.storage.database import EventDB, SessionLocal
        try:
            with SessionLocal() as db:
                updated = db.query(EventDB).filter(EventDB.acknowledged == False).update({"acknowledged": True})
                db.commit()
            return f"Acknowledged {int(updated or 0)} open event(s).", None
        except Exception as exc:
            return f"Could not acknowledge events: {exc}", None

    if cmd == "/snap":
        try:
            main_mod = sys.modules.get("main") or sys.modules.get("__main__")
            mgr = getattr(main_mod, "_camera_manager", None)
            if not mgr:
                return "Camera pipelines are not active yet.", None
            target = arg or next((c.id for c in settings.cameras if getattr(c, "enabled", True)), None)
            pipe = mgr.get_pipeline(target) if target else None
            if pipe is None:
                return f"Camera '{target}' not found.", None
            frame = pipe.get_evidence_frame() if hasattr(pipe, "get_evidence_frame") else pipe.get_latest_frame()
            if frame is None:
                return f"No fresh frame available for camera '{target}'.", None
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                return "Failed to encode JPEG snapshot.", None
            return f"Snapshot: {target}", bytes(buf)
        except Exception as exc:
            return f"Snapshot failed: {exc}", None

    return "Unknown command. Send /help for available commands.", None


def telegram_command_loop(stop_event: Optional[threading.Event] = None):
    """Long-poll Telegram Bot API getUpdates when commands_enabled is True."""
    offset = 0
    while stop_event is None or not stop_event.is_set():
        tg = getattr(getattr(settings, "notifications", None), "telegram", None)
        if not tg or not tg.enabled or not getattr(tg, "commands_enabled", False) or not tg.bot_token or not tg.chat_id:
            time.sleep(5)
            continue
        token = str(tg.bot_token).strip()
        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params={"timeout": 25, "offset": offset, "allowed_updates": '["message"]'},
                timeout=30,
            )
            if resp.status_code != 200:
                time.sleep(5)
                continue
            payload = resp.json() or {}
            for upd in payload.get("result", []) or []:
                uid = int(upd.get("update_id", 0))
                offset = max(offset, uid + 1)
                msg = upd.get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                text = msg.get("text") or ""
                reply, photo = handle_telegram_command(text, chat_id)
                if reply is None and photo is None:
                    continue
                if photo:
                    requests.post(
                        f"https://api.telegram.org/bot{token}/sendPhoto",
                        data={"chat_id": str(tg.chat_id), "caption": reply or ""},
                        files={"photo": ("snap.jpg", photo, "image/jpeg")},
                        timeout=15,
                    )
                else:
                    requests.post(
                        f"https://api.telegram.org/bot{token}/sendMessage",
                        json={"chat_id": str(tg.chat_id), "text": reply},
                        timeout=10,
                    )
        except Exception:
            time.sleep(5)

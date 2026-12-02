"""Unattended-site health watchdog.

Turns silent failures into one alert (plus periodic re-alerts) instead of a
dashboard nobody is watching: blind cameras, failing inference, disk pressure,
thermal throttling, and a dead AI worker. Alerts are written to the event DB,
broadcast to the dashboard, and sent through the configured notification
channels with the same retry/outbox path as detection alerts.
"""

import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.storage.database import db_queue

log = logging.getLogger(__name__)


def read_cpu_temperature() -> Optional[float]:
    try:
        import psutil
        temps = psutil.sensors_temperatures()
        if temps:
            for entries in temps.values():
                if entries and entries[0].current is not None:
                    return float(entries[0].current)
    except Exception:
        pass
    try:
        path = Path("/sys/class/thermal/thermal_zone0/temp")
        if path.exists():
            return round(int(path.read_text().strip()) / 1000.0, 1)
    except Exception:
        pass
    return None


def disk_percent() -> float:
    try:
        import psutil
        return psutil.disk_usage(os.path.abspath(settings.storage.snapshot_directory)).percent
    except Exception:
        return 0.0


def clips_paused() -> bool:
    """Stop encoding clips near disk-full; snapshots and event rows continue."""
    return disk_percent() >= settings.health.low_disk_clip_pause_percent


class HealthMonitor:
    def __init__(self):
        self._stop = threading.Event()
        self._thread = None
        self._alerts = {}
        self._state_lock = threading.Lock()
        self._camera_down_since = {}
        self._last_clip_pause_log = 0.0

    # ── lifecycle ────────────────────────────────────────────────
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="HealthWatchdog")
        self._thread.start()
        log.info("Health watchdog started (every %ss)", settings.health.check_interval_seconds)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self):
        self._restore_camera_alerts()
        next_health_check = time.monotonic() + 15
        while not self._stop.is_set():
            try:
                self._check_cameras()
                now = time.monotonic()
                if settings.health.watchdog_enabled and now >= next_health_check:
                    next_health_check = now + settings.health.check_interval_seconds
                    self._check_disk()
                    self._check_thermal()
                    self._check_inference()
            except Exception as exc:
                log.warning("Health watchdog iteration failed: %s", exc)
            if self._stop.wait(1):
                break

    def _restore_camera_alerts(self):
        from app.storage.database import EventDB, SessionLocal

        try:
            with SessionLocal() as db, self._state_lock:
                for camera in settings.cameras:
                    latest = db.query(EventDB.class_name, EventDB.start_time).filter(
                        EventDB.camera_id == camera.id,
                        EventDB.class_name.in_(("camera_offline", "camera_online", "camera_feed_lost")),
                    ).order_by(EventDB.start_time.desc()).first()
                    if latest and latest.class_name != "camera_online":
                        self._alerts[f"camera:{camera.id}"] = {
                            "active": True, "last_sent": latest.start_time,
                        }
        except Exception:
            log.exception("Could not restore camera alert state")

    # ── checks ───────────────────────────────────────────────────
    def _check_cameras(self):
        from app.pipeline.manager import get_active_camera_manager
        cm = get_active_camera_manager()
        if not cm:
            return
        now = time.monotonic()
        for cam in settings.cameras:
            key = f"camera:{cam.id}"
            if not cam.enabled:
                self._camera_down_since.pop(cam.id, None)
                # Do NOT pop self._alerts[key] here — that would discard the
                # "already sent offline" flag, causing a duplicate offline
                # event when the schedule window reopens while the camera is
                # still down.
                continue

            pipeline = cm.get_pipeline(cam.id)
            status = pipeline.status() if pipeline else {}
            age = status.get("frame_age_seconds")
            if status.get("connected") and (age is None or age < settings.health.camera_offline_seconds):
                self._camera_down_since.pop(cam.id, None)
                self._transition(
                    key, False,
                    camera_id=cam.id,
                    class_name="camera_online",
                    title=f"Camera back online: {cam.name}",
                    message=(f"Camera {cam.name} ({cam.id}) is delivering frames again "
                             f"(reconnects: {status.get('reconnects', 0)})."),
                    severity="info",
                )
                continue

            since = self._camera_down_since.setdefault(cam.id, now)
            if (age if age is not None else now - since) < settings.health.camera_offline_seconds:
                continue

            self._transition(
                key, True,
                camera_id=cam.id,
                class_name="camera_offline",
                title=f"Camera offline: {cam.name}",
                message=(f"No frames from camera {cam.name} ({cam.id}) for at least "
                         f"{settings.health.camera_offline_seconds}s. "
                         f"State: {status.get('state', 'offline')}; "
                         f"reconnects: {status.get('reconnects', 0)}; "
                         f"last error: {status.get('last_error') or 'none'}. "
                         "Check PoE power, switch port, and RTSP credentials."),
                severity="critical",
            )

    def _check_disk(self):
        pct = disk_percent()
        limit = settings.health.disk_alert_percent
        if pct >= limit:
            self._transition(
                "disk", True,
                camera_id="SYSTEM",
                class_name="disk_pressure",
                title="Storage almost full",
                message=(f"Disk usage is {pct:.1f}% (alert threshold {limit}%). "
                         f"Automatic cleanup keeps events for {settings.storage.retention_days} days. "
                         f"New clips pause at {settings.health.low_disk_clip_pause_percent}% while "
                         "snapshots and event rows continue."),
                severity="warning",
                re_alert_seconds=settings.health.disk_re_alert_seconds,
            )
        else:
            self._transition(
                "disk", False,
                camera_id="SYSTEM",
                class_name="disk_recovered",
                title="Storage recovered",
                message=f"Disk usage is back to {pct:.1f}%; clip recording is available.",
                severity="info",
            )

    def _check_thermal(self):
        temp = read_cpu_temperature()
        if temp is None:
            return
        limit = settings.health.thermal_alert_celsius
        if temp >= limit:
            self._transition(
                "thermal", True,
                camera_id="SYSTEM",
                class_name="thermal_throttle",
                title="CPU overheating",
                message=(f"CPU temperature is {temp:.1f}°C (threshold {limit:.0f}°C). "
                         "Inference may throttle or the Pi may shut down. Check airflow, fan, "
                         "and enclosure ventilation."),
                severity="critical",
                re_alert_seconds=settings.health.thermal_re_alert_seconds,
            )
        elif temp <= limit - 2:
            # Clear as soon as the SoC is a safe margin below the warning line.
            # A 5°C hysteresis kept the alert stuck on units whose fan was
            # already at maximum in a warm room.
            self._transition(
                "thermal", False,
                camera_id="SYSTEM",
                class_name="thermal_recovered",
                title="CPU temperature recovered",
                message=f"CPU temperature is back to {temp:.1f}°C.",
                severity="info",
            )

    def _check_inference(self):
        main = sys.modules.get("main") or sys.modules.get("__main__")
        ai = getattr(main, "_ai_engine", None)
        if ai is None:
            return
        try:
            status = ai.status()
        except Exception as exc:
            self._transition(
                "inference", True,
                camera_id="SYSTEM",
                class_name="inference_failure",
                title="Inference engine unavailable",
                message=f"Could not read AI engine status: {exc}",
                severity="critical",
                re_alert_seconds=1800,
            )
            return

        errors = {mid: (m.get("error") or "unknown error")
                  for mid, m in status.items() if m.get("error")}
        if settings.inference.backend == "hailo" and settings.health.hailo_alert_enabled:
            hailo_ready = any(m.get("backend") == "hailo" and not m.get("error")
                              for m in status.values())
            if not hailo_ready:
                errors["hailo"] = "No Hailo model is active"
        if errors:
            detail = "; ".join(f"{mid}: {msg}" for mid, msg in sorted(errors.items()))
            self._transition(
                "inference", True,
                camera_id="SYSTEM",
                class_name="inference_failure",
                title="Detection model failure",
                message=f"Detection is degraded: {detail}. Check HEF files, HAILO_ARCH, and model settings.",
                severity="critical",
                re_alert_seconds=1800,
            )
        else:
            self._transition(
                "inference", False,
                camera_id="SYSTEM",
                class_name="inference_recovered",
                title="Detection models recovered",
                message="All configured detection models are loaded and running.",
                severity="info",
            )

        worker = getattr(main, "_ai_thread", None)
        running = bool(getattr(main, "ai_running", False))
        worker_dead = running and (worker is None or not worker.is_alive())
        if worker_dead:
            self._transition(
                "ai_worker", True,
                camera_id="SYSTEM",
                class_name="ai_worker_down",
                title="AI worker stopped",
                message=("The AI worker thread is not running; cameras are not being analysed. "
                         "The systemd watchdog should restart the service automatically."),
                severity="critical",
                re_alert_seconds=900,
            )
        elif not worker_dead:
            self._transition(
                "ai_worker", False,
                camera_id="SYSTEM",
                class_name="ai_worker_recovered",
                title="AI worker running",
                message="The AI worker thread is healthy.",
                severity="info",
            )

    # ── alert state / delivery ───────────────────────────────────
    def active_alerts(self):
        now = time.time()
        enabled_cameras = {c.id for c in settings.cameras if c.enabled}
        with self._state_lock:
            return [
                {"alert": key, "active_for_seconds": round(now - state["last_sent"]),
                 "severity": "active"}
                for key, state in self._alerts.items()
                if state["active"] and not (
                    key.startswith("camera:") and key.split(":", 1)[1] not in enabled_cameras
                )
            ]

    def _transition(self, key, active, *, camera_id, class_name, title, message,
                    severity="warning", re_alert_seconds=3600):
        now = time.time()
        with self._state_lock:
            state = self._alerts.setdefault(key, {"active": False, "last_sent": 0.0})
            if key.startswith("camera:"):
                # Strict single-transition policy for cameras:
                # Exactly ONE event when camera goes offline, and ONE event when it comes back online.
                # No repeated offline alerts while it remains down.
                should_emit = bool(active and not state["active"])
                should_clear = bool(not active and state["active"])
            else:
                should_emit = bool(active and (not state["active"] or
                                               now - state["last_sent"] >= re_alert_seconds))
                should_clear = bool(not active and state["active"])
            if should_emit or should_clear:
                state["active"] = bool(active)
                state["last_sent"] = now
        if should_emit or should_clear:
            self._emit(camera_id, class_name, title, message, severity)

    def _emit(self, camera_id, class_name, title, message, severity):
        event_id = f"SYS-{uuid.uuid4().hex[:12]}"
        payload = {
            "event_id": event_id,
            "camera_id": camera_id,
            "object_id": 0,
            "event_type": "system",
            "object_type": "system",
            "class_name": class_name,
            "model_id": "health_monitor",
            "start_time": time.time(),
            "end_time": time.time(),
            "duration": 0.0,
            "confidence": 1.0,
            "severity": severity,
            "state": "CONFIRMED",
            "action": "add_event",
            "title": title,
            "message": message,
            "attributes": {"severity": severity, "title": title, "message": message},
        }
        log.warning("[Health] %s (%s): %s", title, camera_id, message)

        try:
            db_queue.put({"action": "add_event", "data": payload}, timeout=2.0)
        except Exception as exc:
            log.error("Could not persist health event: %s", exc)

        try:
            from app.notify.workers import email_queue, telegram_queue, mqtt_queue, webhook_queue
            if settings.notifications.email.enabled:
                email_queue.put(dict(payload), timeout=1.0)
            if settings.notifications.telegram.enabled:
                telegram_queue.put(dict(payload), timeout=1.0)
            if getattr(settings.notifications, "mqtt", None) and settings.notifications.mqtt.enabled:
                mqtt_queue.put(dict(payload), timeout=1.0)
            if getattr(settings.notifications, "webhook", None) and settings.notifications.webhook.enabled:
                webhook_queue.put(dict(payload), timeout=1.0)
        except Exception as exc:
            log.error("Could not enqueue health alert: %s", exc)

        try:
            from app.api.server import broadcast_event
            broadcast_event(payload)
        except Exception:
            pass

    def clip_pause_notice(self):
        """Log the low-disk safe-mode transition at most once per five minutes."""
        now = time.monotonic()
        if now - self._last_clip_pause_log > 300:
            self._last_clip_pause_log = now
            log.warning("Disk %.1f%% >= %.0f%%; pausing clip recording",
                        disk_percent(), settings.health.low_disk_clip_pause_percent)


health_monitor = HealthMonitor()

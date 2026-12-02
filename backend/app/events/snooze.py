"""
Alert Snooze & Silence Engine.

Allows operators to temporarily silence / snooze alert notifications
for a specific camera or globally across the entire facility (e.g. during
maintenance, deliveries, lawn mowing, cleaning) without disabling AI recording.
Snoozes persist in SQLite/PostgreSQL so server restarts do not lose active states.
"""

import threading
import time
from typing import Dict, Any, List, Optional, Tuple
from app.storage.database import SessionLocal, AlertSnoozeDB


class AlertSnoozeManager:
    def __init__(self):
        self._lock = threading.Lock()
        # In-memory fast cache: key = camera_id or "__global__" -> dict
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._initialized = False

    def _ensure_loaded(self):
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            now = time.time()
            try:
                with SessionLocal() as db:
                    rows = db.query(AlertSnoozeDB).filter(AlertSnoozeDB.snooze_until > now).all()
                    for r in rows:
                        key = r.camera_id if r.camera_id else "__global__"
                        self._cache[key] = {
                            "id": r.id,
                            "camera_id": r.camera_id,
                            "snooze_until": r.snooze_until,
                            "reason": r.reason or "",
                            "created_at": r.created_at,
                            "created_by": r.created_by or "operator",
                        }
                    # Clean up expired in DB
                    db.query(AlertSnoozeDB).filter(AlertSnoozeDB.snooze_until <= now).delete()
                    db.commit()
            except Exception as e:
                print(f"[AlertSnooze] Error loading snoozes from DB: {e}")
            self._initialized = True

    def snooze(self, camera_id: Optional[str], duration_minutes: int, reason: str = "",
               created_by: str = "operator") -> Dict[str, Any]:
        """Snooze alerts for a specific camera or globally."""
        self._ensure_loaded()
        now = time.time()
        snooze_until = now + (max(1, duration_minutes) * 60.0)
        target_key = camera_id if camera_id else "__global__"

        with self._lock:
            # Upsert into database
            try:
                with SessionLocal() as db:
                    # Remove existing active snooze for this target
                    existing = db.query(AlertSnoozeDB).filter(
                        AlertSnoozeDB.camera_id == (camera_id if camera_id else None)
                    ).first()
                    if existing:
                        existing.snooze_until = snooze_until
                        existing.reason = reason
                        existing.created_at = now
                        existing.created_by = created_by
                        snooze_id = existing.id
                    else:
                        rec = AlertSnoozeDB(
                            camera_id=camera_id if camera_id else None,
                            snooze_until=snooze_until,
                            reason=reason,
                            created_at=now,
                            created_by=created_by,
                        )
                        db.add(rec)
                        db.flush()
                        snooze_id = rec.id
                    db.commit()
            except Exception as e:
                print(f"[AlertSnooze] Error saving snooze to DB: {e}")
                snooze_id = int(now)

            entry = {
                "id": snooze_id,
                "camera_id": camera_id,
                "snooze_until": snooze_until,
                "remaining_seconds": max(0, int(snooze_until - now)),
                "reason": reason,
                "created_at": now,
                "created_by": created_by,
            }
            self._cache[target_key] = entry
            return entry

    def cancel_snooze(self, camera_id: Optional[str] = None) -> bool:
        """Cancel an active snooze for a camera or global."""
        self._ensure_loaded()
        target_key = camera_id if camera_id else "__global__"
        with self._lock:
            self._cache.pop(target_key, None)
            try:
                with SessionLocal() as db:
                    db.query(AlertSnoozeDB).filter(
                        AlertSnoozeDB.camera_id == (camera_id if camera_id else None)
                    ).delete()
                    db.commit()
                return True
            except Exception as e:
                print(f"[AlertSnooze] Error canceling snooze in DB: {e}")
                return False

    def is_snoozed(self, camera_id: Optional[str], event_type: Optional[str] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Check if alerts for a camera (or globally) are currently snoozed."""
        self._ensure_loaded()
        now = time.time()
        # Auto-bypass snooze for critical safety events
        if event_type and event_type in {"weapon", "knife", "gun", "fire", "falldown", "cameratemper"}:
            return False, None
        with self._lock:
            # Check global snooze first
            glob = self._cache.get("__global__")
            if glob:
                if glob["snooze_until"] > now:
                    res = dict(glob)
                    res["remaining_seconds"] = max(0, int(glob["snooze_until"] - now))
                    return True, res
                else:
                    self._cache.pop("__global__", None)

            # Check specific camera snooze
            if camera_id:
                cam_snz = self._cache.get(camera_id)
                if cam_snz:
                    if cam_snz["snooze_until"] > now:
                        res = dict(cam_snz)
                        res["remaining_seconds"] = max(0, int(cam_snz["snooze_until"] - now))
                        return True, res
                    else:
                        self._cache.pop(camera_id, None)

        return False, None

    def list_snoozes(self) -> List[Dict[str, Any]]:
        """List all currently active snoozes with remaining seconds."""
        self._ensure_loaded()
        now = time.time()
        active = []
        with self._lock:
            expired = []
            for k, entry in self._cache.items():
                if entry["snooze_until"] > now:
                    item = dict(entry)
                    item["remaining_seconds"] = max(0, int(entry["snooze_until"] - now))
                    active.append(item)
                else:
                    expired.append(k)
            for k in expired:
                self._cache.pop(k, None)
        return active


alert_snooze_manager = AlertSnoozeManager()

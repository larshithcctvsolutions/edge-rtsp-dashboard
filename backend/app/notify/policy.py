"""Identity-aware notification policy.

The event engine removes duplicate detections; this gate decides whether a
confirmed event should actually reach email, Telegram, MQTT, or a webhook.
Unknown-person alerts are held for a short identity grace period so the face
and body resolvers can still promote a known person, are dropped below a
minimum dwell time, and are rate-limited per camera. Muted/ignored identities
never notify.
"""

import copy
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings

VERIFIED_STATUSES = ('known', 'appearance')


@dataclass
class Decision:
    action: str  # send | pending | drop
    reason: str = ''


class NotificationPolicy:
    def __init__(self):
        self._lock = threading.Lock()
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._announced: Dict[str, float] = {}
        self._announced_watchlist: Dict[str, float] = {}
        self._last_unknown: Dict[str, float] = {}
        self._last_prune = 0.0

    @staticmethod
    def _is_unknown_person(data: Dict[str, Any]) -> bool:
        return (data.get('object_type') == 'person'
                and data.get('identity_status') not in VERIFIED_STATUSES)

    def _evaluate(self, data: Dict[str, Any], now: float, allow_pending: bool) -> Decision:
        state = data.get('state')
        if state not in ('CONFIRMED', 'ACTIVE', 'COMPLETED'):
            return Decision('drop', 'not_confirmed')
        if not data.get('notify', True):
            return Decision('drop', 'notify_disabled')
        if data.get('ignored'):
            return Decision('drop', 'ignored_visitor')
        if data.get('suppress_alerts'):
            return Decision('drop', 'alerts_muted')
        if data.get('tripwire_alert_muted'):
            return Decision('drop', 'tripwire_direction')
        # Watchlist / VIP persons and critical life-safety threats bypass snooze.
        if data.get('watchlist'):
            return Decision('send', 'watchlist')
        cls = (data.get('class_name') or '').lower()
        is_life_safety = (
            data.get('severity') == 'critical'
            or cls in {'weapon', 'knife', 'gun', 'fire', 'smoke', 'falldown', 'cameratemper'}
        )
        sec_mode = str(getattr(settings, 'security_mode', 'away') or 'away').lower()
        if sec_mode == 'home' and not is_life_safety:
            if cls not in {
                'door_opened', 'door_closed', 'shutter_opened', 'shutter_closed',
                'parcel_delivered', 'unattended_bag',
            }:
                return Decision('drop', 'security_mode_home')
        if is_life_safety:
            pass  # Bypass snooze for life-safety events
        else:
            from app.events.snooze import alert_snooze_manager
            is_snz, snz_info = alert_snooze_manager.is_snoozed(data.get('camera_id'), event_type=cls)
            if is_snz:
                reason = (snz_info or {}).get('reason') or 'active maintenance snooze'
                return Decision('drop', f"snoozed: {reason}")
        if not self._is_unknown_person(data):
            return Decision('send', 'known_or_non_person')

        cfg = settings.notifications.unknown_person
        if not cfg.enabled:
            return Decision('drop', 'unknown_alerts_disabled')
        start = float(data.get('start_time') or now)
        duration = max(0.0, now - start)
        ready_at = start + max(float(cfg.identity_grace_seconds),
                               float(cfg.min_duration_seconds))
        if duration < float(cfg.min_duration_seconds):
            if allow_pending and state != 'COMPLETED':
                return Decision('pending', 'dwell')
            return Decision('drop', 'below_min_duration')
        if allow_pending and state != 'COMPLETED' and now < ready_at:
            return Decision('pending', 'identity_grace')
        return Decision('send', 'unknown_person')

    def _cooldown_ok(self, camera_id: str, now: float) -> bool:
        cooldown = float(getattr(settings.notifications.unknown_person, 'cooldown_seconds', 900.0) or 0.0)
        if cooldown <= 0 or camera_id not in self._last_unknown:
            return True
        last = self._last_unknown[camera_id]
        return now - last >= cooldown

    def submit(self, data: Dict[str, Any], camera_name: Optional[str] = None,
               now: Optional[float] = None) -> Decision:
        """Evaluate one emitted event; the caller sends only on ``send``."""
        current = time.time() if now is None else now
        data = copy.deepcopy(data)
        event_id = data.get('event_id')
        if not event_id:
            return Decision('drop', 'missing_event_id')

        with self._lock:
            self._prune(current)
            if event_id in self._announced:
                if (data.get('watchlist') and event_id not in self._announced_watchlist
                        and self._evaluate(data, current, allow_pending=False).action == 'send'):
                    self._announced_watchlist[event_id] = current
                    return Decision('send', 'watchlist')
                return Decision('drop', 'already_announced')

            decision = self._evaluate(data, current, allow_pending=True)
            if decision.action == 'pending':
                existing = self._pending.get(event_id)
                if existing:
                    # ACTIVE emissions refresh the snapshot so a late face/body
                    # match is included when the grace period expires.
                    existing['data'] = data
                    existing['camera_name'] = camera_name or existing.get('camera_name')
                elif data.get('state') in ('CONFIRMED', 'ACTIVE'):
                    self._pending[event_id] = {
                        'due_at': float(data.get('start_time') or current) + max(
                            float(settings.notifications.unknown_person.identity_grace_seconds),
                            float(settings.notifications.unknown_person.min_duration_seconds)),
                        'data': data,
                        'camera_name': camera_name,
                    }
                return decision

            self._pending.pop(event_id, None)
            if decision.action != 'send':
                return decision

            if data.get('object_type') == 'person' and not data.get('watchlist'):
                if data.get('identity_status') != 'known':
                    if not self._cooldown_ok(data.get('camera_id', ''), current):
                        return Decision('drop', 'unknown_cooldown')
                    self._last_unknown[data.get('camera_id', '')] = current
            self._announced[event_id] = current
            if data.get('watchlist'):
                self._announced_watchlist[event_id] = current
            return decision

    def flush(self, now: Optional[float] = None) -> List[Tuple[Dict[str, Any], Optional[str]]]:
        """Return pending notifications whose grace period has elapsed."""
        current = time.time() if now is None else now
        ready: List[Tuple[Dict[str, Any], Optional[str]]] = []
        with self._lock:
            self._prune(current)
            for event_id, entry in list(self._pending.items()):
                if entry['due_at'] > current:
                    continue
                data = entry['data']
                del self._pending[event_id]
                decision = self._evaluate(data, current, allow_pending=False)
                if decision.action != 'send':
                    continue
                if data.get('object_type') == 'person' and not data.get('watchlist') and self._is_unknown_person(data):
                    if not self._cooldown_ok(data.get('camera_id', ''), current):
                        continue
                    self._last_unknown[data.get('camera_id', '')] = current
                self._announced[event_id] = current
                if data.get('watchlist'):
                    self._announced_watchlist[event_id] = current
                ready.append((data, entry['camera_name']))
        return ready

    def clear(self):
        with self._lock:
            self._pending.clear()
            self._announced.clear()
            self._announced_watchlist.clear()
            self._last_unknown.clear()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def has_pending(self, event_id: str) -> bool:
        with self._lock:
            return event_id in self._pending

    def _prune(self, current: float):
        if current - self._last_prune < 60:
            return
        self._announced = {k: t for k, t in self._announced.items()
                           if current - t < 6 * 3600}
        self._pending = {k: v for k, v in self._pending.items()
                         if current - v['due_at'] < 600}
        cooldown = max(3600.0, float(settings.notifications.unknown_person.cooldown_seconds) * 2)
        self._last_unknown = {k: t for k, t in self._last_unknown.items()
                              if current - t < cooldown}
        self._last_prune = current


notification_policy = NotificationPolicy()

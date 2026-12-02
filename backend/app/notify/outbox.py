"""Durable notification outbox.

Every alert is committed to SQLite/PostgreSQL before delivery, then claimed by
one channel worker. Failed deliveries stay queued with exponential backoff and
survive service restarts instead of being lost with an in-memory queue.
"""

import json
import time
from typing import Callable

from sqlalchemy.exc import IntegrityError

from app.storage.database import SessionLocal, NotificationOutboxDB, NotificationDeliveryKeyDB

_RETRY_BASE_SECONDS = 60
_RETRY_MAX_SECONDS = 3600
_STALE_SENDING_SECONDS = 900
_HISTORY_RETENTION_SECONDS = 7 * 86400


def _sanitize_val(val):
    import math
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    elif hasattr(val, 'item') and callable(getattr(val, 'item')):
        try:
            return _sanitize_val(val.item())
        except Exception:
            return 0.0
    elif isinstance(val, dict):
        return {str(k): _sanitize_val(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple, set)):
        return [_sanitize_val(v) for v in val]
    return val


def enqueue(channel: str, event: dict) -> bool:
    """Commit an alert to the outbox. Raises only if the database write fails."""
    now = time.time()
    payload = json.dumps(_sanitize_val(event), default=str)
    event_id = str(event.get("event_id") or "SYSTEM")[:128]
    with SessionLocal() as db:
        if event_id != "SYSTEM":
            key = (channel, event_id, "watchlist" if event.get("watchlist") else "standard")
            db.add(NotificationDeliveryKeyDB(channel=key[0], event_id=key[1], variant=key[2]))
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                if db.get(NotificationDeliveryKeyDB, key) is not None:
                    return False
                raise
        db.add(NotificationOutboxDB(
            event_id=event_id,
            channel=channel,
            payload=payload,
            status="pending",
            attempts=0,
            next_attempt_at=now,
            created_at=now,
            updated_at=now,
        ))
        db.commit()
    return True


def pending_count(channel: str) -> int:
    try:
        with SessionLocal() as db:
            return db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.channel == channel,
                NotificationOutboxDB.status.in_(("pending", "sending")),
            ).count()
    except Exception:
        return 0


def stats() -> dict:
    """Outbox health for dashboard and alerting."""
    try:
        with SessionLocal() as db:
            pending = db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.status.in_(("pending", "sending"))).count()
            dead = db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.status == "dead").count()
            sent_24h = db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.status == "sent",
                NotificationOutboxDB.sent_at >= time.time() - 86400).count()
        return {"pending": pending, "dead": dead, "sent_24h": sent_24h}
    except Exception:
        return {"pending": 0, "dead": 0, "sent_24h": 0}


def recover_stale_claims() -> int:
    """Requeue rows left in 'sending' by an interrupted process."""
    cutoff = time.time() - _STALE_SENDING_SECONDS
    try:
        with SessionLocal() as db:
            count = db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.status == "sending",
                NotificationOutboxDB.updated_at < cutoff,
            ).update({
                "status": "pending",
                "next_attempt_at": time.time(),
                "updated_at": time.time(),
                "last_error": "delivery interrupted by restart",
            })
            db.commit()
            if count:
                print(f"[Notify] Requeued {count} interrupted notification(s)")
            return count
    except Exception as exc:
        print(f"[Notify] Stale claim recovery failed: {exc}")
        return 0


def prune_outbox() -> None:
    cutoff = time.time() - _HISTORY_RETENTION_SECONDS
    try:
        with SessionLocal() as db:
            db.query(NotificationOutboxDB).filter(
                NotificationOutboxDB.status.in_(("sent", "dead")),
                NotificationOutboxDB.updated_at < cutoff,
            ).delete(synchronize_session=False)
            db.commit()
    except Exception as exc:
        print(f"[Notify] Outbox prune failed: {exc}")


def claim(channel: str, limit: int = 25, grouping_window: float = 0.0, *, defer_partial: bool = False) -> list:
    """Atomically claim due rows for one channel.

    When grouping is enabled, keep collecting for the configured window so
    email and Telegram alerts still batch during a burst of detections.
    """
    claimed = []
    deadline = None
    while True:
        now = time.time()
        with SessionLocal() as db:
            rows = (db.query(NotificationOutboxDB)
                    .filter(NotificationOutboxDB.channel == channel,
                            NotificationOutboxDB.status == "pending",
                            NotificationOutboxDB.next_attempt_at <= now)
                    .order_by(NotificationOutboxDB.id.asc())
                    .limit(limit - len(claimed))
                    .all())
            if rows:
                if defer_partial and len(rows) < limit:
                    oldest_due = min(max(row.created_at, row.next_attempt_at) for row in rows)
                    if now - oldest_due < grouping_window:
                        return []
                ids = [row.id for row in rows]
                updated = (db.query(NotificationOutboxDB)
                           .filter(NotificationOutboxDB.id.in_(ids),
                                   NotificationOutboxDB.status == "pending")
                           .update({"status": "sending", "updated_at": now},
                                   synchronize_session=False))
                db.commit()
                if updated > 0:
                    claimed_rows = (db.query(NotificationOutboxDB)
                                    .filter(NotificationOutboxDB.id.in_(ids),
                                            NotificationOutboxDB.status == "sending",
                                            NotificationOutboxDB.updated_at == now)
                                    .all())
                    claimed.extend({
                        "id": row.id,
                        "event_id": row.event_id,
                        "attempts": row.attempts or 0,
                        "max_attempts": row.max_attempts or 6,
                        "event": json.loads(row.payload),
                    } for row in claimed_rows)
                if len(claimed) >= limit:
                    return claimed
        if not claimed:
            return []
        if defer_partial or grouping_window <= 0:
            return claimed
        if deadline is None:
            deadline = time.time() + grouping_window
        if time.time() >= deadline:
            return claimed
        time.sleep(min(0.3, max(0.0, deadline - time.time())))


def finish(claimed: list, success: bool, error: str | None = None) -> None:
    """Persist delivery outcome and schedule bounded retries with backoff."""
    now = time.time()
    try:
        with SessionLocal() as db:
            for item in claimed:
                row = db.get(NotificationOutboxDB, item["id"])
                if not row:
                    continue
                row.attempts = (row.attempts or 0) + 1
                row.updated_at = now
                if success:
                    row.status = "sent"
                    row.sent_at = now
                    row.last_error = None
                else:
                    row.last_error = (error or "delivery failed")[:500]
                    if row.attempts >= (row.max_attempts or 6):
                        row.status = "dead"
                    else:
                        row.status = "pending"
                        delay = min(_RETRY_MAX_SECONDS, _RETRY_BASE_SECONDS * (2 ** (row.attempts - 1)))
                        row.next_attempt_at = now + delay
            db.commit()
    except Exception as exc:
        print(f"[Notify] Could not persist outbox outcome: {exc}")


def record_history(channel: str, events: list, success: bool, error: str | None,
                   recipient: str | Callable[[], str]) -> None:
    """Write one notification history row per event for the dashboard."""
    from app.storage.database import db_queue
    try:
        recipient_value = recipient() if callable(recipient) else recipient
    except Exception:
        recipient_value = ""
    for event in events:
        try:
            db_queue.put_nowait({
                "action": "add_notification",
                "data": {
                    "notification_id": f"NOTIFY-{channel.upper()}-{event.get('event_id', 'NA')}-{int(time.time() * 1000)}",
                    "event_id": str(event.get("event_id") or "SYSTEM")[:128],
                    "channel": channel.title(),
                    "recipient": str(recipient_value)[:200],
                    "status": "SENT" if success else "FAILED",
                    "error": error,
                },
            })
        except Exception:
            pass

from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, Text, create_engine, text, event
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime, timezone
import json
import os
import queue
import threading
import time

Base = declarative_base()


def _utc_now():
    return datetime.now(timezone.utc)


class EventDB(Base):
    __tablename__ = "events"

    event_id = Column(String, primary_key=True)
    camera_id = Column(String, index=True)
    object_id = Column(Integer)
    event_type = Column(String)
    object_type = Column(String)
    class_name = Column(String, index=True)
    model_id = Column(String, nullable=True, index=True)          # Primary detection model that classified this object
    # JSON-encoded dict: { model_id -> [{"class_name", "confidence", "bbox"}, ...] }
    model_results = Column(Text, nullable=True)
    # JSON-encoded list of model IDs that fired on this event's frame
    active_model_ids = Column(Text, nullable=True)
    subject_id = Column(String, nullable=True, index=True)
    person_name = Column(String, nullable=True)
    identity_status = Column(String, nullable=True)
    identity_confidence = Column(Float, nullable=True)
    identity_method = Column(String, nullable=True)   # face | body
    attributes = Column(Text, nullable=True)
    model_status = Column(Text, nullable=True)
    bbox = Column(Text, nullable=True)
    start_time = Column(Float, index=True)
    end_time = Column(Float)
    duration = Column(Float)
    confidence = Column(Float)
    snapshot_path = Column(String, nullable=True, index=True)
    clip_path = Column(String, nullable=True)
    zone_id = Column(String, nullable=True)
    direction = Column(String, nullable=True)
    status = Column(String)
    acknowledged = Column(Boolean, default=False, index=True)
    severity = Column(String, default="medium", index=True)
    is_loitering = Column(Boolean, default=False)
    resolution_status = Column(String, default="unreviewed", index=True)
    resolution_notes = Column(Text, nullable=True)
    resolved_by = Column(String, nullable=True)
    resolved_at = Column(Float, nullable=True)
    speed_pixels_per_sec = Column(Float, nullable=True, default=0.0)
    person_count = Column(Integer, nullable=True, default=1)
    # Set when the event snapshot has been checked for a face; prevents rescanning.
    identity_scan_at = Column(Float, nullable=True)
    created_at = Column(DateTime, default=_utc_now)


class IncidentSightingDB(Base):
    __tablename__ = "incident_sightings"

    event_id = Column(String, ForeignKey("events.event_id", ondelete="CASCADE"), primary_key=True)
    incident_id = Column(String, nullable=False, index=True)
    incident_start = Column(Float, nullable=False)
    person_key = Column(String, nullable=True, index=True)
    person_window_start = Column(Float, nullable=False)


class PersonDB(Base):
    __tablename__ = 'persons'
    id = Column(String, primary_key=True)
    name = Column(String, nullable=True)
    created_at = Column(Float)
    last_seen = Column(Float, index=True)
    # Operator policies applied when this person (or ignored visitor) is matched.
    suppress_alerts = Column(Boolean, default=False)
    ignored = Column(Boolean, default=False)
    # Watchlist / VIP: always alert when this person is detected.
    watchlist = Column(Boolean, default=False)
    watchlist_note = Column(String, nullable=True)

class FaceVectorDB(Base):
    __tablename__ = 'face_vectors'
    id = Column(String, primary_key=True)
    # Holds either PersonDB.id (named/muted) or an anonymous review cluster UUID
    person_id = Column(String, index=True)
    vector = Column(Text)
    camera_id = Column(String, nullable=True)
    event_id = Column(String, nullable=True)
    # Face crop relative to the faces directory, so review shows the exact match.
    photo_path = Column(String, nullable=True)
    created_at = Column(Float)

class AppearanceProfileDB(Base):
    """Body/side-profile descriptor for a person without a usable frontal face."""
    __tablename__ = 'appearance_profiles'
    id = Column(String, primary_key=True)
    # Holds either PersonDB.id or a transient anonymous track ID
    person_id = Column(String, index=True)
    vector = Column(Text)          # JSON 408-d normalized hue/sat/value descriptor
    upper_color = Column(String)
    lower_color = Column(String)
    aspect_ratio = Column(Float)
    camera_id = Column(String, nullable=True)
    created_at = Column(Float)

class PersonCooldownDB(Base):
    __tablename__ = 'person_cooldowns'
    subject_id = Column(String, primary_key=True)
    event_id = Column(String)
    alerted_at = Column(Float)

class DetectionDB(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String, index=True)
    camera_id = Column(String)
    object_id = Column(Integer)
    frame_timestamp = Column(Float)
    class_name = Column(String)
    confidence = Column(Float)
    x = Column(Float)
    y = Column(Float)
    width = Column(Float)
    height = Column(Float)


class NotificationHistoryDB(Base):
    __tablename__ = "notifications"

    notification_id = Column(String, primary_key=True)
    event_id = Column(String, nullable=True, index=True)
    channel = Column(String)
    recipient = Column(String)
    status = Column(String)
    error = Column(String, nullable=True)
    sent_at = Column(DateTime, default=_utc_now)
    retry_count = Column(Integer, default=0)


class AuditLogDB(Base):
    """Append-only record of administrative and security-relevant actions."""
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(Float, index=True)
    username = Column(String, index=True)
    action = Column(String, index=True)
    target = Column(String, nullable=True)
    details = Column(Text, nullable=True)
    ip_address = Column(String, nullable=True)


class NotificationOutboxDB(Base):
    """Durable notification queue: survives restarts and retries with backoff."""
    __tablename__ = "notification_outbox"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String, index=True)
    channel = Column(String, index=True)
    payload = Column(Text)
    status = Column(String, index=True, default="pending")   # pending | sending | sent | dead
    attempts = Column(Integer, default=0)
    max_attempts = Column(Integer, default=6)
    next_attempt_at = Column(Float, index=True)
    last_error = Column(Text, nullable=True)
    created_at = Column(Float)
    updated_at = Column(Float)
    sent_at = Column(Float, nullable=True)


class NotificationDeliveryKeyDB(Base):
    __tablename__ = "notification_delivery_keys"

    channel = Column(String, primary_key=True)
    event_id = Column(String, primary_key=True)
    variant = Column(String, primary_key=True)


class SchemaMigrationDB(Base):
    """Applied schema migrations, so upgrades are ordered and auditable."""
    __tablename__ = "schema_migrations"

    version = Column(Integer, primary_key=True)
    name = Column(String)
    applied_at = Column(Float)


class AlertSnoozeDB(Base):
    """Active notification silence / snooze periods per camera or global."""
    __tablename__ = "alert_snoozes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(String, nullable=True, index=True)  # NULL = global
    snooze_until = Column(Float, index=True)
    reason = Column(String, nullable=True)
    created_at = Column(Float)
    created_by = Column(String, nullable=True)


# ── Database Engine ────────────────────────────────────────────────────────────
DB_URL = os.getenv("DB_URL", "")
engine = None

if DB_URL and ("postgres" in DB_URL):
    try:
        import psycopg2
        _eng = create_engine(DB_URL, pool_size=3, max_overflow=2, pool_pre_ping=True)
        with _eng.connect() as conn:
            pass
        engine = _eng
        print(f"[Database] Using PostgreSQL backend: {DB_URL.split('@')[-1] if '@' in DB_URL else ''}")
    except Exception as e:
        print(f"[Database] PostgreSQL connection failed ({e}). Falling back to SQLite.")
        raise RuntimeError("Configured PostgreSQL database is unavailable") from e

if engine is None:
    from app.core.config import DATA_DIR
    DB_PATH = os.path.join(DATA_DIR, "database", "edge_rtsp.db")
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    # Forward slashes for sqlite url across Windows and Linux
    db_uri_path = DB_PATH.replace("\\", "/")
    engine = create_engine(f"sqlite:///{db_uri_path}", connect_args={"check_same_thread": False, "timeout": 30})
    print(f"[Database] Using SQLite fallback backend at: {db_uri_path}")

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

if engine.dialect.name == "sqlite":
    @event.listens_for(engine, "connect")
    def set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=15000")
        cursor.execute("PRAGMA cache_size=-64000")
        cursor.execute("PRAGMA wal_autocheckpoint=1000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def sqlite_quick_check(eng) -> tuple:
    """Return (ok, detail) for a fast SQLite integrity check.

    Heartbeat interruptions and SD-card power loss can leave a malformed file;
    without this the first symptom is a 500 on the first write or purge.
    """
    try:
        with eng.connect() as conn:
            result = conn.execute(text("PRAGMA quick_check(1)")).scalar()
    except Exception as exc:
        return False, str(exc) or exc.__class__.__name__
    detail = str(result if result is not None else '').strip()
    return detail.lower() == 'ok', detail or 'no integrity result'


def recover_sqlite_database(eng, db_path: str, reason: str) -> str:
    """Preserve a corrupt SQLite file and rebuild a usable database.

    The damaged file (plus its -wal/-shm siblings) is moved aside first, never
    overwritten, so it can still be inspected. Rows are salvaged with the
    sqlite3 CLI's .recover when that tool is installed; otherwise the schema is
    rebuilt empty. Snapshots and clips live outside the database and are
    untouched. Returns 'salvaged' or 'rebuilt'.
    """
    import shutil
    import subprocess

    print(f"[Database] CORRUPT DATABASE DETECTED: {reason}")
    try:
        eng.dispose()
    except Exception:
        pass

    stamp = time.strftime('%Y%m%d-%H%M%S')
    backup = f"{db_path}.corrupt-{stamp}"
    for suffix in ('', '-wal', '-shm'):
        source = db_path + suffix
        if not os.path.exists(source):
            continue
        try:
            os.replace(source, backup + suffix)
        except OSError as exc:
            print(f"[Database] Could not preserve {source}: {exc}")
            try:
                os.remove(source)
            except OSError:
                pass
    print(f"[Database] Damaged database preserved at {backup}")

    sqlite_bin = shutil.which('sqlite3')
    if sqlite_bin:
        try:
            dump = subprocess.run([sqlite_bin, backup, '.recover'],
                                  capture_output=True, timeout=180)
            if dump.returncode == 0 and dump.stdout.strip():
                load = subprocess.run([sqlite_bin, db_path], input=dump.stdout,
                                      capture_output=True, timeout=180)
                if load.returncode == 0:
                    ok, detail = sqlite_quick_check(eng)
                    if ok:
                        print("[Database] Salvaged data from the damaged file into a new database.")
                        return 'salvaged'
                    print(f"[Database] Salvaged copy still fails integrity ({detail}); rebuilding empty.")
        except Exception as exc:
            print(f"[Database] Salvage attempt failed: {exc}")

    for suffix in ('', '-wal', '-shm'):
        try:
            os.remove(db_path + suffix)
        except OSError:
            pass
    print("[Database] Starting with an empty database; event media files are untouched.")
    return 'rebuilt'


def _run_migration(conn, sql: str, description: str):
    """Run a migration SQL statement, ignoring errors (column already exists etc.)."""
    try:
        conn.execute(text(sql))
        print(f"[Database] Migration applied: {description}")
    except Exception:
        pass  # Column/table already exists — expected on subsequent startups


def init_db():
    """Create all tables and apply any pending versioned migrations."""
    if engine.dialect.name == 'sqlite':
        integrity_ok, integrity_detail = sqlite_quick_check(engine)
        if not integrity_ok:
            if os.getenv('DB_AUTO_REPAIR', '1').lower() in ('0', 'false', 'no', 'off'):
                raise RuntimeError(
                    f"SQLite database is corrupt ({integrity_detail}). Automatic repair is "
                    "disabled (DB_AUTO_REPAIR); restore a backup or remove DB_AUTO_REPAIR.")
            recover_sqlite_database(engine, DB_PATH, integrity_detail)

    Base.metadata.create_all(bind=engine)

    with engine.begin() as conn:
        if engine.dialect.name == 'sqlite':
            conn.execute(text('PRAGMA journal_mode=WAL'))

    from app.storage.migrations import run_migrations
    run_migrations(engine)

    print("[Database] Tables initialized successfully.")


# ── Async DB Worker ────────────────────────────────────────────────────────────
# Offloads all DB writes from the AI worker loop to prevent blocking.
db_queue: queue.Queue = queue.Queue(maxsize=1024)
_audit_writes = 0

# Set while the operator purges data, so the writer thread drops in-flight event
# writes instead of racing the wipe transaction.
_writes_paused = threading.Event()


def pause_event_writes(paused: bool):
    if paused:
        _writes_paused.set()
    else:
        _writes_paused.clear()

# Fields that exist as columns in EventDB
_EVENT_DB_COLUMNS = {c.key for c in EventDB.__table__.columns}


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


def _serialize_json_fields(data: dict) -> dict:
    """Serialize dict/list fields to JSON strings for TEXT columns, sanitizing NaNs."""
    out = dict(data)
    for key in ("model_results", "active_model_ids", "attributes", "model_status", "bbox"):
        if key in out and not isinstance(out[key], str):
            try:
                clean = _sanitize_val(out[key])
                out[key] = json.dumps(clean, default=str)
            except Exception:
                out[key] = None
    return out


def merge_event_metadata(db, event_id, data):
    """Merge independent tracking and background analysis without losing completed columns."""
    record = db.get(EventDB, event_id)
    if not record:
        return data
    result = dict(data)
    # 1. A verified known or appearance profile must never be overwritten by an unverified/unknown update.
    if record.identity_status in ('known', 'appearance') and record.person_name:
        result.update(
            subject_id=record.subject_id,
            person_name=record.person_name,
            identity_status=record.identity_status,
            identity_method=record.identity_method or result.get('identity_method'),
            identity_confidence=record.identity_confidence or result.get('identity_confidence'),
        )
    # 2. For anonymous/unknown visitors, preserve existing subject_id & identity fields
    # when subsequent updates (e.g. tracking completion, baggage) omit or pass None for them.
    elif not result.get('subject_id') and record.subject_id:
        result['subject_id'] = record.subject_id
        if not result.get('person_name') and record.person_name:
            result['person_name'] = record.person_name
        if not result.get('identity_status') and record.identity_status:
            result['identity_status'] = record.identity_status
        if not result.get('identity_method') and record.identity_method:
            result['identity_method'] = record.identity_method
        if not result.get('identity_confidence') and record.identity_confidence:
            result['identity_confidence'] = record.identity_confidence
    elif (result.get('subject_id') == record.subject_id and record.identity_status == 'unknown'
          and result.get('identity_status') == 'unknown'
          and (record.identity_confidence or 0) > (result.get('identity_confidence') or 0)):
        result['identity_confidence'] = record.identity_confidence
        result['identity_method'] = record.identity_method
    prior_statuses = json.loads(record.model_status or '{}') or {}
    prior_results = json.loads(getattr(record, 'model_results', None) or '{}') or {}
    incoming_statuses = result.get('model_status') or {}
    incoming_results = result.get('model_results') or {}
    primary_model_id = getattr(record, 'model_id', None)
    protected_live_models = {'age_estimation', 'person_vehicle'}
    if primary_model_id:
        protected_live_models.add(primary_model_id)
    for key in ('model_results', 'model_status', 'attributes'):
        if key not in result or not isinstance(result[key], dict):
            continue
        previous = json.loads(getattr(record, key) or '{}') or {}
        for mid, value in result[key].items():
            if key == 'model_results':
                prior_status = prior_statuses.get(mid) or {}
                incoming_status = incoming_statuses.get(mid) or {}
                if mid in protected_live_models and prior_results.get(mid) and not value:
                    continue
                if incoming_status.get('source') == 'event_image':
                    if incoming_status.get('state') != 'ok':
                        continue
                elif (prior_status.get('source') == 'event_image'
                      and not (mid == 'age_estimation' and value and not prior_results.get(mid))) or (
                          not value and previous.get(mid)):
                    continue
            if key == 'model_status':
                prior_status = previous.get(mid)
                incoming_vals = incoming_results.get(mid)
                if mid in protected_live_models and prior_results.get(mid) and not incoming_vals:
                    continue
                if isinstance(prior_status, dict):
                    if not isinstance(value, dict):
                        continue
                    if (prior_status.get('source') == 'event_image' and value.get('source') != 'event_image'
                            and not (mid == 'age_estimation' and incoming_vals and not prior_results.get(mid))):
                        continue
            if key == 'model_results' and isinstance(value, list):
                from app.ai.multi_runner import deduplicate_model_detections
                value = deduplicate_model_detections(mid, value)
            previous[mid] = value
        result[key] = previous
    # Derive searchable attributes from completed model columns.
    attributes = json.loads(record.attributes or '{}')
    attributes.update(result.get('attributes') or {})
    for mid, values in (result.get('model_results') or {}).items():
        if mid in ('helmet', 'mask') and values:
            best = max(values, key=lambda d: d.get('confidence', 0))
            if mid == 'helmet':
                attributes['helmet_carried'] = any(d['class_name'] == 'Helmet (carried)' for d in values)
                if any(d['class_name'].lower() == 'helmet' for d in values):
                    attributes['helmet'] = True
            else:
                attributes[mid] = not best['class_name'].lower().startswith(('no-', 'no_', 'no '))
        elif mid == 'ppe' and values:
            for d in values:
                cn = d.get('class_name', '').lower()
                is_no = cn.startswith(('no ', 'no_', 'no-'))
                if 'helmet' in cn or 'hardhat' in cn:
                    attributes['helmet'] = not is_no
                if 'vest' in cn:
                    attributes['safety_vest'] = not is_no
                if 'mask' in cn:
                    attributes['mask'] = not is_no
                if 'gloves' in cn:
                    attributes['gloves'] = not is_no
                if 'shoes' in cn:
                    attributes['shoes'] = not is_no
        elif mid == 'gender' and (incoming_statuses.get(mid) or {}).get('source') == 'event_image':
            if (incoming_statuses.get(mid) or {}).get('state') == 'ok':
                from app.ai.attributes import gender_observations
                for key in ('gender', 'gender_confidence', 'face_view_estimate'):
                    attributes.pop(key, None)
                attributes.update(gender_observations(values))
        elif mid == 'age_gender_retail' and values:
            best = max(values, key=lambda d: d.get('confidence', 0))
            cn_g = best.get('class_name', '')
            if cn_g.lower() in ('male', 'female'):
                attributes['gender'] = cn_g.capitalize()
            elif cn_g in ('M_face', 'm_side_face'):
                attributes['gender'] = 'Male'
            elif cn_g in ('F_face', 'f_side_face'):
                attributes['gender'] = 'Female'
            if best.get('estimated_age'):
                age = best['estimated_age']
                attributes.update(estimated_age=age, age_band=f'{age//10*10}-{age//10*10+9}')
        elif mid == 'age_estimation' and values and values[0].get('estimated_age') is not None:
            age = values[0]['estimated_age']
            attributes.update(estimated_age=age, age_band=values[0].get('age_band') or f'{age//10*10}-{age//10*10+9}')
    for model_id in ('helmet', 'mask'):
        status = incoming_statuses.get(model_id) or {}
        if status.get('state') == 'ok' and status.get('source') == 'event_image':
            values = (result.get('model_results') or {}).get(model_id, [])
            if not values:
                attributes.pop(model_id, None)
                attributes.pop(f'{model_id}_violation', None)
                if model_id == 'helmet':
                    attributes.pop('helmet_carried', None)
            elif model_id == 'helmet' and not any(d.get('class_name', '').lower() == 'helmet' for d in values):
                attributes.pop('helmet', None)
    result['attributes'] = attributes
    return result


def db_worker_loop():
    while True:
        try:
            task = db_queue.get()
            if task is None:
                db_queue.task_done()
                break

            action = task.get("action")
            data = task.get("data", {})

            if _writes_paused.is_set() and action in ("add_event", "update_event", "add_notification"):
                continue

            with SessionLocal() as db:
                if action == "add_event":
                    # Keep only columns that exist in EventDB
                    filtered_data = {k: v for k, v in data.items() if k in _EVENT_DB_COLUMNS}
                    if "state" in data:
                        filtered_data["status"] = data["state"]
                    if "event_type" not in filtered_data:
                        filtered_data["event_type"] = "detection"
                    if "confidence" not in filtered_data:
                        filtered_data["confidence"] = 0.0
                    if "duration" not in filtered_data:
                        filtered_data["duration"] = 0.0

                    filtered_data = _serialize_json_fields(filtered_data)
                    record = EventDB(**filtered_data)
                    saved = db.merge(record)
                    if saved.object_type == "person":
                        from app.events.incidents import link_person_incident
                        link_person_incident(db, saved)
                    db.commit()

                elif action == "update_event":
                    filtered_data = {
                        k: v for k, v in data.items()
                        if k in _EVENT_DB_COLUMNS and k != "event_id"
                    }
                    if "state" in data:
                        filtered_data["status"] = data["state"]

                    filtered_data = merge_event_metadata(db, data["event_id"], filtered_data)
                    filtered_data = _serialize_json_fields(filtered_data)
                    updated = db.query(EventDB).filter(EventDB.event_id == data["event_id"]).update(filtered_data)
                    if updated and {"end_time", "person_count", "subject_id", "identity_status"} & filtered_data.keys():
                        from app.events.incidents import link_person_incident
                        link_person_incident(db, db.get(EventDB, data["event_id"]))
                    db.commit()
                    if not updated and filtered_data.get("clip_path"):
                        from app.core.config import settings
                        from app.storage.cleanup import remove_media_file
                        remove_media_file(settings.storage.snapshot_directory, filtered_data["clip_path"])

                elif action == "add_notification":
                    record = NotificationHistoryDB(**data)
                    db.add(record)
                    db.commit()

                elif action == "add_audit":
                    db.add(AuditLogDB(**data))
                    db.commit()
                    global _audit_writes
                    _audit_writes += 1
                    if _audit_writes % 500 == 0:
                        # Keep the trail bounded on long-lived edge devices.
                        db.execute(text(
                            "DELETE FROM audit_log WHERE id NOT IN "
                            "(SELECT id FROM audit_log ORDER BY id DESC LIMIT 20000)"
                        ))
                        db.commit()

        except Exception as e:
            import traceback
            print(f"[Database Worker Error] {e}")
            traceback.print_exc()
        finally:
            if task is not None:
                db_queue.task_done()


_db_worker_lock = threading.Lock()
_db_worker_thread = None


def start_db_worker():
    """Start the single writer thread once, even if called from main and the API app."""
    global _db_worker_thread
    with _db_worker_lock:
        if _db_worker_thread is not None and _db_worker_thread.is_alive():
            return _db_worker_thread
        _db_worker_thread = threading.Thread(target=db_worker_loop, daemon=True, name="DBWorker")
        _db_worker_thread.start()
        return _db_worker_thread


def stop_db_worker(timeout: float = 10.0) -> None:
    """Flush queued event writes and stop the writer thread on shutdown."""
    global _db_worker_thread
    thread = _db_worker_thread
    if thread is None or not thread.is_alive():
        return
    try:
        # FIFO sentinel: everything queued before it is written first.
        db_queue.put(None, timeout=1.0)
    except queue.Full:
        print("[Database] Queue full during shutdown; some writes may be dropped")
    thread.join(timeout)
    if thread.is_alive():
        print("[Database] Writer did not drain before shutdown timeout")
    _db_worker_thread = None

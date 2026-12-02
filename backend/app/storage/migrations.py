"""Versioned, idempotent schema migrations.

`Base.metadata.create_all()` creates missing tables, but existing installations
still need ordered column/index upgrades. Each entry runs exactly once and is
recorded in `schema_migrations`, so a future release can add new versions
without re-running old statements or guessing the live schema.
"""

import re
import time

from sqlalchemy import text

# Statements are individually best-effort: a column or index that already
# exists raises on some backends and is harmless on an upgraded device.
MIGRATIONS = [
    (
        1,
        "events metadata columns and hot-path indexes",
        [
            "ALTER TABLE events ADD COLUMN acknowledged BOOLEAN DEFAULT FALSE",
            "ALTER TABLE events ADD COLUMN model_results TEXT",
            "ALTER TABLE events ADD COLUMN active_model_ids TEXT",
            "ALTER TABLE events ADD COLUMN subject_id TEXT",
            "ALTER TABLE events ADD COLUMN person_name TEXT",
            "ALTER TABLE events ADD COLUMN identity_status TEXT",
            "ALTER TABLE events ADD COLUMN identity_confidence FLOAT",
            "ALTER TABLE events ADD COLUMN identity_method TEXT",
            "ALTER TABLE events ADD COLUMN attributes TEXT",
            "ALTER TABLE events ADD COLUMN model_status TEXT",
            "ALTER TABLE events ADD COLUMN bbox TEXT",
            "ALTER TABLE events ADD COLUMN clip_path TEXT",
            "CREATE INDEX IF NOT EXISTS idx_events_start_time ON events (start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_events_snapshot_time ON events (snapshot_path, start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_events_ack ON events (acknowledged)",
            "CREATE INDEX IF NOT EXISTS idx_events_cam_time ON events (camera_id, start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_events_class_time ON events (class_name, start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_events_model_time ON events (model_id, start_time DESC)",
        ],
    ),
    (
        2,
        "durable notification outbox indexes",
        [
            "CREATE INDEX IF NOT EXISTS idx_outbox_channel_status "
            "ON notification_outbox (channel, status, next_attempt_at)",
        ],
    ),
    (
        3,
        "audit trail lookup indexes",
        [
            "CREATE INDEX IF NOT EXISTS idx_audit_action_time ON audit_log (action, timestamp DESC)",
            "CREATE INDEX IF NOT EXISTS idx_audit_user_time ON audit_log (username, timestamp DESC)",
        ],
    ),
    (
        4,
        "person alert policies and anonymous identity indexes",
        [
            "ALTER TABLE persons ADD COLUMN suppress_alerts BOOLEAN DEFAULT FALSE",
            "ALTER TABLE persons ADD COLUMN ignored BOOLEAN DEFAULT FALSE",
            "CREATE INDEX IF NOT EXISTS idx_persons_last_seen ON persons (last_seen DESC)",
            "CREATE INDEX IF NOT EXISTS idx_face_vectors_person ON face_vectors (person_id)",
        ],
    ),
    (
        5,
        "event face scan state and reference photo provenance",
        [
            "ALTER TABLE events ADD COLUMN identity_scan_at FLOAT",
            "ALTER TABLE face_vectors ADD COLUMN event_id TEXT",
            "ALTER TABLE face_vectors ADD COLUMN photo_path TEXT",
            "CREATE INDEX IF NOT EXISTS idx_events_identity_scan ON events (identity_scan_at, start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_events_subject_time ON events (subject_id, start_time DESC)",
            "CREATE INDEX IF NOT EXISTS idx_face_vectors_event ON face_vectors (event_id)",
        ],
    ),
    (
        6,
        "person_count column for crowd detection and event sizing",
        [
            "ALTER TABLE events ADD COLUMN person_count INTEGER DEFAULT 1",
            "CREATE INDEX IF NOT EXISTS idx_events_person_count ON events (person_count)",
        ],
    ),
    (
        7,
        "person watchlist / VIP alert flags",
        [
            "ALTER TABLE persons ADD COLUMN watchlist BOOLEAN DEFAULT FALSE",
            "ALTER TABLE persons ADD COLUMN watchlist_note TEXT",
        ],
    ),
    (
        8,
        "event alert severity, loitering indicators, and alert snooze table",
        [
            "ALTER TABLE events ADD COLUMN severity TEXT DEFAULT 'medium'",
            "ALTER TABLE events ADD COLUMN is_loitering BOOLEAN DEFAULT FALSE",
            "CREATE INDEX IF NOT EXISTS idx_events_severity ON events (severity)",
            """CREATE TABLE IF NOT EXISTS alert_snoozes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT,
                snooze_until FLOAT,
                reason TEXT,
                created_at FLOAT,
                created_by TEXT
            )""",
            "CREATE INDEX IF NOT EXISTS idx_alert_snoozes_cam ON alert_snoozes (camera_id, snooze_until)",
        ],
    ),
    (
        9,
        "incident resolution lifecycle, false-alarm tracking, and speed estimation",
        [
            "ALTER TABLE events ADD COLUMN resolution_status TEXT DEFAULT 'unreviewed'",
            "ALTER TABLE events ADD COLUMN resolution_notes TEXT",
            "ALTER TABLE events ADD COLUMN resolved_by TEXT",
            "ALTER TABLE events ADD COLUMN resolved_at FLOAT",
            "ALTER TABLE events ADD COLUMN speed_pixels_per_sec FLOAT DEFAULT 0.0",
            "CREATE INDEX IF NOT EXISTS idx_events_resolution ON events (resolution_status)",
        ],
    ),
    (
        10,
        "foreign key orphan cleanup for incident_sightings",
        [
            "DELETE FROM incident_sightings WHERE event_id NOT IN (SELECT event_id FROM events)",
        ],
    ),
]


_DECOUPLED_FK_TABLES = ("notifications", "face_vectors", "appearance_profiles", "detections")
_TABLE_FK_RE = re.compile(
    r",?\s*(?:CONSTRAINT\s+\S+\s+)?FOREIGN\s+KEY\s*\([^)]+\)\s*REFERENCES\s+[^\s(,]+\s*\([^)]+\)"
    r"(?:\s+ON\s+(?:DELETE|UPDATE)\s+(?:CASCADE|SET\s+NULL|SET\s+DEFAULT|RESTRICT|NO\s+ACTION))*",
    re.IGNORECASE,
)
_INLINE_FK_RE = re.compile(
    r"\s+REFERENCES\s+[^\s(,]+\s*\([^)]+\)"
    r"(?:\s+ON\s+(?:DELETE|UPDATE)\s+(?:CASCADE|SET\s+NULL|SET\s+DEFAULT|RESTRICT|NO\s+ACTION))*",
    re.IGNORECASE,
)


def _strip_sqlite_table_fks(create_sql: str, table: str, tmp_table: str) -> str:
    stripped = _TABLE_FK_RE.sub("", create_sql)
    stripped = _INLINE_FK_RE.sub("", stripped)
    stripped = re.sub(r"\(\s*,\s*", "(", stripped)
    stripped = re.sub(r",\s*\)", ")", stripped)
    return re.sub(
        rf'^(CREATE\s+TABLE\s+)(?:["`\[]?){re.escape(table)}(?:["`\]]?)',
        rf"\1{tmp_table}",
        stripped,
        count=1,
        flags=re.IGNORECASE,
    )


def _drop_decoupled_fks_if_sqlite(engine) -> None:
    """Rebuild legacy SQLite tables whose IDs intentionally decouple from parent tables."""
    if engine.dialect.name != "sqlite":
        return
    with engine.connect() as conn:
        pending = [
            tbl for tbl in _DECOUPLED_FK_TABLES
            if conn.execute(text(f"PRAGMA foreign_key_list('{tbl}')")).fetchall()
        ]
    if not pending:
        return

    raw = engine.raw_connection()
    cur = raw.cursor()
    try:
        # Must run outside an active SQLite transaction
        raw.rollback()
        cur.execute("PRAGMA foreign_keys=OFF")
        cur.execute("BEGIN")
        try:
            for tbl in pending:
                cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (tbl,))
                row = cur.fetchone()
                create_sql = row[0] if row else None
                if not create_sql:
                    continue
                cur.execute(
                    "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
                    (tbl,),
                )
                idx_rows = cur.fetchall()
                cur.execute(f"PRAGMA table_info('{tbl}')")
                cols = [r[1] for r in cur.fetchall()]
                if not cols:
                    continue
                tmp_tbl = f"_{tbl}_fk_rebuild"
                col_list = ", ".join(f'"{c}"' for c in cols)
                cur.execute(f'DROP TABLE IF EXISTS "{tmp_tbl}"')
                cur.execute(_strip_sqlite_table_fks(create_sql, tbl, tmp_tbl))
                cur.execute(f'INSERT OR IGNORE INTO "{tmp_tbl}" ({col_list}) SELECT {col_list} FROM "{tbl}"')
                cur.execute(f'DROP TABLE "{tbl}"')
                cur.execute(f'ALTER TABLE "{tmp_tbl}" RENAME TO "{tbl}"')
                for (idx_sql,) in idx_rows:
                    cur.execute(idx_sql)
            raw.commit()
        except Exception:
            raw.rollback()
            raise
    finally:
        try:
            cur.execute("PRAGMA foreign_keys=ON")
        except Exception:
            pass
        cur.close()
        raw.close()


# Backward-compatible alias in case external helpers invoke the older name
_drop_notifications_fk_if_sqlite = _drop_decoupled_fks_if_sqlite


def run_migrations(engine) -> int:
    """Apply pending migrations in order. Returns the number applied."""
    applied_count = 0
    _drop_decoupled_fks_if_sqlite(engine)
    with engine.begin() as conn:
        rows = conn.execute(text("SELECT version FROM schema_migrations")).fetchall()
        applied = {row[0] for row in rows}
        for version, name, statements in MIGRATIONS:
            if version in applied:
                continue
            for sql in statements:
                try:
                    with conn.begin_nested():
                        conn.execute(text(sql))
                except Exception as exc:
                    reason = str(exc).splitlines()[0]
                    print(f"[Database] Migration {version} statement already applied or skipped: {reason}")
            conn.execute(
                text("INSERT INTO schema_migrations (version, name, applied_at) "
                     "VALUES (:version, :name, :applied_at)"),
                {"version": version, "name": name, "applied_at": time.time()},
            )
            applied_count += 1
            print(f"[Database] Migration {version} applied: {name}")
    return applied_count


def applied_versions(engine) -> list:
    try:
        with engine.connect() as conn:
            return [row[0] for row in conn.execute(
                text("SELECT version FROM schema_migrations ORDER BY version")).fetchall()]
    except Exception:
        return []

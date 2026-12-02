"""Enrolled body-appearance identity for side and back views.

Reuses the 408-d multi-zone HSV descriptor already computed for anonymous ReID
deduplication, compared against profiles an operator explicitly enrolled. No
extra model, pretrained weights, or licence obligation is required, which keeps
the Pi CPU/Hailo budget and the commercial licence surface unchanged.

A body match is *not* a biometric face identity: it is reported as
``identity_status='appearance'`` and requires several consistent hits before it
is applied, so a single ambiguous frame cannot label a person.
"""

import json
import threading
import time
import uuid
from typing import Any, Dict, Optional

import numpy as np

from app.ai.identity import DuplicateNameError, find_duplicate_name
from app.ai.reid import compute_appearance_similarity
from app.core.config import settings
from app.storage.database import AppearanceProfileDB, EventDB, PersonDB, SessionLocal

VECTOR_DIM = 408
_MAX_PROFILES_PER_PERSON = 20


def _profile_features(row: AppearanceProfileDB) -> Optional[Dict[str, Any]]:
    try:
        vector = np.asarray(json.loads(row.vector), dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if vector.size != VECTOR_DIM:
        return None
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        return None
    return {
        "vector": vector / norm,
        "upper_color": row.upper_color or "unknown",
        "lower_color": row.lower_color or "unknown",
        "aspect_ratio": float(row.aspect_ratio or 2.0),
    }


class BodyIdentityService:
    def __init__(self):
        self._lock = threading.RLock()
        self._loaded_at = 0.0
        self._profiles = []
        self._matrix = None
        self._meta = []
        self.error = None

    def _refresh(self):
        now_mono = time.monotonic()
        if self._loaded_at and now_mono - self._loaded_at < 5:
            return
        with self._lock:
            if self._loaded_at and now_mono - self._loaded_at < 5:
                return
            profiles = []
            try:
                with SessionLocal() as db:
                    rows = (
                        db.query(AppearanceProfileDB, PersonDB)
                        .join(PersonDB, PersonDB.id == AppearanceProfileDB.person_id)
                        .filter(PersonDB.name.isnot(None))
                        .all()
                    )
                    for profile, person in rows:
                        feat = _profile_features(profile)
                        if feat:
                            profiles.append((person.id, person.name, bool(person.ignored),
                                             bool(person.suppress_alerts), bool(getattr(person, 'watchlist', False)),
                                             feat, profile.camera_id))
                self.error = None
            except Exception as exc:
                self.error = str(exc)
                return
            self._profiles = profiles
            self._meta = profiles
            self._matrix = (np.stack([entry[5]["vector"] for entry in profiles])
                            if profiles else None)
            self._loaded_at = time.monotonic()

    def status(self) -> Dict[str, Any]:
        self._refresh()
        return {
            "available": bool(self._profiles),
            "enabled": settings.events.body_identity_enabled,
            "profiles": len(self._profiles),
            "threshold": settings.events.body_similarity_threshold,
            "provider": "OpenCV HSV body descriptor (no extra model)",
            "error": self.error,
        }

    def identify(self, feat: Optional[Dict[str, Any]],
                 camera_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not settings.events.body_identity_enabled or not feat:
            return None
        vector = feat.get("vector")
        if vector is None:
            return None
        vector = np.asarray(vector, dtype=np.float32)
        if vector.size != VECTOR_DIM:
            return None
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            return None

        self._refresh()
        with self._lock:
            if self._matrix is None or not self._meta:
                return None

            query = vector / norm
            sims = self._matrix @ query
            meta = self._meta  # snapshot under lock
        k = min(8, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k] if k < sims.shape[0] else np.arange(sims.shape[0])

        threshold = float(settings.events.body_similarity_threshold)
        cross_threshold = float(settings.events.body_cross_camera_similarity_threshold)
        best = None
        for idx in top:
            person_id, name, ignored, suppress_alerts, watchlist, ref, profile_camera = meta[int(idx)]
            score = compute_appearance_similarity(feat, ref)
            required = threshold
            if camera_id and profile_camera and profile_camera != camera_id:
                required = max(threshold, cross_threshold)
            if score >= required and (best is None or score > best["identity_confidence"]):
                best = {
                    "subject_id": person_id,
                    "person_name": name,
                    "identity_status": "appearance",
                    "identity_method": "body",
                    "identity_confidence": score,
                    "needs_face_confirmation": True,
                    "ignored": ignored,
                    "suppress_alerts": suppress_alerts,
                    "watchlist": watchlist,
                }
        return best

    def enroll(self, feat: Optional[Dict[str, Any]], name: Optional[str] = None,
               person_id: Optional[str] = None, camera_id: Optional[str] = None,
               merge_existing: bool = False) -> Dict[str, Any]:
        if not feat or feat.get("vector") is None:
            raise ValueError("No usable body appearance could be extracted")
        vector = np.asarray(feat["vector"], dtype=np.float32)
        if vector.size != VECTOR_DIM:
            raise ValueError("Unsupported body descriptor")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid body descriptor")
        vector = vector / norm

        with self._lock, SessionLocal() as db:
            now = time.time()
            person = db.get(PersonDB, person_id) if person_id else None
            if person_id and person is None:
                raise ValueError("Person not found")
            requested_name = name.strip() if name and name.strip() else None
            if person is None:
                if not requested_name:
                    raise ValueError("Enter a name")
                duplicate = find_duplicate_name(db, requested_name)
                if duplicate is not None:
                    if not merge_existing:
                        raise DuplicateNameError(duplicate.id, duplicate.name)
                    person = duplicate
                else:
                    person = PersonDB(id=uuid.uuid4().hex, name=requested_name,
                                      created_at=now, last_seen=now)
                    db.add(person)
            elif requested_name and requested_name != person.name:
                duplicate = find_duplicate_name(db, requested_name, exclude_id=person.id)
                if duplicate is not None:
                    raise DuplicateNameError(duplicate.id, duplicate.name)
                person.name = requested_name
                db.query(EventDB).filter_by(subject_id=person.id).update(
                    {"person_name": requested_name}, synchronize_session=False)
            if not person.name:
                raise ValueError("Enter a name for this person")
            count = db.query(AppearanceProfileDB).filter_by(person_id=person.id).count()
            if count >= _MAX_PROFILES_PER_PERSON:
                raise ValueError(
                    f"Maximum {_MAX_PROFILES_PER_PERSON} body profiles per person; remove older references first"
                )
            db.add(AppearanceProfileDB(
                id=uuid.uuid4().hex,
                person_id=person.id,
                vector=json.dumps([round(float(v), 4) for v in vector]),
                upper_color=feat.get("upper_color"),
                lower_color=feat.get("lower_color"),
                aspect_ratio=float(feat.get("aspect_ratio") or 2.0),
                camera_id=camera_id,
                created_at=now,
            ))
            db.commit()
            self._loaded_at = 0.0
            return {"id": person.id, "name": person.name, "method": "body"}


class BodyIdentityResolver:
    """Require repeated consistent matches before promoting a track's identity."""

    def __init__(self):
        self._lock = threading.Lock()
        self._states = {}
        self._last_prune = 0.0

    def match(self, camera_id: str, object_id: int, feat: Optional[Dict[str, Any]],
              now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not settings.events.body_identity_enabled or not feat:
            return None
        hit = body_identity_service.identify(feat, camera_id=camera_id)
        current = time.monotonic() if now is None else now
        key = (camera_id, object_id)

        with self._lock:
            state = self._states.get(key) or {"person_id": None, "hits": 0, "last": current}
            if hit and hit["subject_id"] == state["person_id"]:
                state["hits"] += 1
            elif hit:
                state["person_id"] = hit["subject_id"]
                state["hits"] = 1
            else:
                state["hits"] = max(0, state["hits"] - 1)
                if state["hits"] == 0:
                    state["person_id"] = None
            state["last"] = current
            self._states[key] = state

            if current - self._last_prune > 60:
                self._states = {k: v for k, v in self._states.items()
                                if current - v["last"] < 60}
                self._last_prune = current

            required = max(1, int(settings.events.body_confirmation_hits))
            if hit and state["hits"] >= required:
                return hit
            return None

    def clear(self):
        with self._lock:
            self._states.clear()


body_identity_service = BodyIdentityService()
body_identity_resolver = BodyIdentityResolver()

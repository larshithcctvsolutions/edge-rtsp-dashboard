"""Backfill face identity from saved event snapshots.

Live tracking can miss a face when a person enters from the top frame edge or
turns away for the first seconds. The event snapshot is saved later, once the
track is confirmed, so scanning it recovers those faces and links them to a
known person or to the unknown-visitor review queue.

The scanner is deliberately bounded for Raspberry Pi CPU safety: a small batch
per interval, one attempt per event (``identity_scan_at``), and the same YuNet +
SFace models already used live. Events whose face cannot be read fall back to
the enrolled body/side-profile descriptor.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from sqlalchemy import or_

from app.ai.body_identity import body_identity_service
from app.ai.identity import identity_service
from app.ai.person_crop import padded_person_view
from app.ai.reid import extract_appearance_features
from app.core.config import settings
from app.storage.database import EventDB, SessionLocal

PERSON_CLASSES = (
    'person', 'male', 'female', 'customer_male', 'customer_female',
    'staff_male', 'staff_female', 'security', 'm_face', 'f_face',
)


class EventFaceScanner:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_result = None
        self.last_run = 0.0

    def start(self):
        if not settings.events.event_face_scan_enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='EventFaceScan')
        self._thread.start()
        print('[EventFaceScan] Background snapshot scanner started')

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _loop(self):
        # Let camera pipelines and the notification workers settle first.
        if self._stop.wait(45):
            return
        while not self._stop.is_set():
            if identity_service.status().get('available'):
                try:
                    self.scan(
                        limit=settings.events.event_face_scan_batch_size,
                        days=settings.events.event_face_scan_lookback_days,
                        min_age_seconds=settings.events.event_face_scan_min_age_seconds,
                    )
                except Exception as exc:
                    print(f'[EventFaceScan] Snapshot scan failed: {exc}')
            self._stop.wait(max(10, settings.events.event_face_scan_interval_seconds))

    def scan(self, limit: int = 10, days: int = 7, min_age_seconds: float = 0.0):
        """Scan a bounded batch of person events and persist any faces found."""
        result = {'scanned': 0, 'faces': 0, 'known': 0, 'unknown': 0,
                  'new_unknowns': 0, 'no_face': 0, 'skipped_small': 0,
                  'retried_wide': 0, 'errors': 0, 'remaining': 0}
        status = identity_service.status()
        if not status.get('available'):
            return {**result, 'error': status.get('error') or 'Face models not available'}
        if not self._lock.acquire(blocking=False):
            return {**result, 'busy': True}

        try:
            now = time.time()
            cutoff = now - max(1, int(days)) * 86400
            age_cutoff = now - max(0.0, float(min_age_seconds))
            with SessionLocal() as db:
                base_filters = (
                    EventDB.snapshot_path.isnot(None),
                    EventDB.snapshot_path != '',
                    EventDB.identity_scan_at.is_(None),
                    EventDB.start_time >= cutoff,
                    EventDB.start_time <= age_cutoff,
                    or_(EventDB.identity_status.is_(None),
                        EventDB.identity_status == 'unverified',
                        EventDB.subject_id.is_(None)),
                    or_(EventDB.object_type == 'person',
                        EventDB.class_name.in_(PERSON_CLASSES)),
                )
                total = db.query(EventDB.event_id).filter(*base_filters).count()
                rows = (db.query(EventDB.event_id, EventDB.camera_id,
                                 EventDB.snapshot_path, EventDB.bbox)
                        .filter(*base_filters)
                        .order_by(EventDB.start_time.desc())
                        .limit(max(1, int(limit)))
                        .all())
                candidates = [tuple(row) for row in rows]
            result['remaining'] = max(0, total - len(candidates))

            root = Path(settings.storage.snapshot_directory).resolve()
            min_height = max(32, int(settings.events.event_face_scan_min_person_height))
            for event_id, camera_id, snapshot_path, bbox_text in candidates:
                result['scanned'] += 1
                matched = None
                try:
                    bbox = self._parse_bbox(bbox_text)
                    # A 160 px-tall person is already only ~12 px of face at
                    # these camera distances; stop loading those snapshots.
                    if bbox is None or bbox[3] < min_height:
                        result['skipped_small'] += 1
                        continue
                    path = (root / snapshot_path).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise FileNotFoundError(snapshot_path)
                    frame = cv2.imread(str(path))
                    if frame is None or frame.size == 0:
                        raise ValueError('unreadable snapshot')
                    crop, near_box = padded_person_view(frame, bbox)
                    if crop is None or min(crop.shape[:2]) < 32:
                        raise ValueError('person crop too small')

                    vector = face = None
                    review_image = review_box = None
                    try:
                        # Only a face in this person's head zone counts. The
                        # snapshot can contain the next person's face inside a
                        # wide crop, and largest-face selection used to name the
                        # event after the neighbour.
                        vector, face, face_box = identity_service.embedding_with_face_box(
                            crop, near_box=near_box, face_zone='head')
                        review_image, review_box = crop, face_box
                    except ValueError:
                        # A head entering from the frame edge is often clipped
                        # by the person box and undetectable inside the crop.
                        # Retry on the full frame and keep only a face near the
                        # event box, so a bystander cannot be assigned.
                        if self._touches_edge(frame, bbox):
                            result['retried_wide'] += 1
                            vector, face, face_box = self._read_frame_face(frame, bbox)
                            if vector is not None:
                                review_image, review_box = frame, face_box
                    if vector is not None:
                        result['faces'] += 1
                        # A readable face is primary biometric evidence.
                        matched = identity_service.match_event_face(
                            vector, camera_id=camera_id, face=face, event_id=event_id,
                            create_missing=False, review_image=review_image,
                            review_box=review_box)
                        if matched is None:
                            matched = identity_service.match_event_face(
                                vector, camera_id=camera_id, face=face, event_id=event_id,
                                review_image=review_image, review_box=review_box)

                        # Dual-modal mapping: If face matched an enrolled person, check if body confirms
                        if matched and matched.get('identity_status') == 'known' and matched.get('subject_id'):
                            body_match = self._match_body(frame, bbox, camera_id)
                            if body_match and body_match.get('subject_id') == matched.get('subject_id'):
                                matched['identity_method'] = 'face+body'
                                f_conf = float(matched.get('identity_confidence') or 0.5)
                                # Keep identity_confidence strictly equal to biometric face score
                                matched['identity_confidence'] = round(f_conf, 4)
                    else:
                        result['no_face'] += 1
                        # Biometric security policy: Body matching alone (color histogram)
                        # must NEVER classify an unknown person as a known enrolled person.
                        # Dual confirmation (face + body) is required to declare known identity.
                        body_match = self._match_body(frame, bbox, camera_id)
                        matched = None
                        if body_match:
                            # Record body candidate in attributes for forensic search without falsely naming the event
                            self._record_body_candidate(event_id, body_match, now)

                    if matched:
                        if matched.get('identity_status') in ('known', 'face+body'):
                            result['known'] += 1
                        else:
                            result['unknown'] += 1
                            if matched.get('is_new'):
                                result['new_unknowns'] += 1
                        self._apply_match(event_id, matched, now)
                except FileNotFoundError:
                    result['errors'] += 1
                except Exception:
                    result['errors'] += 1
                finally:
                    self._mark_scanned(event_id, now)

            result['at'] = now
            self.last_result = result
            self.last_run = now
            return result
        finally:
            self._lock.release()

    @staticmethod
    def _parse_bbox(bbox_text):
        try:
            values = json.loads(bbox_text) if bbox_text else None
            x, y, w, h = (float(value) for value in values)
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 1 or h <= 1:
            return None
        return x, y, w, h

    @staticmethod
    def _touches_edge(frame, bbox):
        x, y, w, h = bbox
        frame_h, frame_w = frame.shape[:2]
        return (x <= w * 0.30 or y <= h * 0.30
                or x + w >= frame_w - w * 0.30
                or y + h >= frame_h - h * 0.30)

    @staticmethod
    def _read_frame_face(frame, bbox):
        try:
            return identity_service.embedding_with_face_box(
                frame, max_side=1280, near_box=bbox)
        except ValueError:
            return None, None, None

    @staticmethod
    def _match_body(frame, bbox, camera_id=None):
        """Match a side/back view to an operator-enrolled body profile."""
        if not bbox or len(bbox) != 4 or not settings.events.body_identity_enabled:
            return None
        try:
            x, y, w, h = [int(v) for v in bbox]
        except (TypeError, ValueError):
            return None
        x = max(0, x)
        y = max(0, y)
        body = frame[y:min(frame.shape[0], y + h), x:min(frame.shape[1], x + w)]
        feat = extract_appearance_features(body)
        if not feat:
            return None
        return body_identity_service.identify(feat, camera_id=camera_id)

    @staticmethod
    def _record_body_candidate(event_id, body_match, scanned_at):
        """Record body match candidate in event attributes for forensics without setting known person."""
        try:
            with SessionLocal() as db:
                event = db.get(EventDB, event_id)
                if event is None:
                    return
                raw_attrs = getattr(event, 'attributes', None)
                attrs = json.loads(raw_attrs) if raw_attrs else {}
                if not isinstance(attrs, dict):
                    attrs = {}
                attrs['appearance_candidate'] = body_match.get('person_name')
                attrs['appearance_similarity'] = body_match.get('identity_confidence')
                event.attributes = json.dumps(attrs)
                event.identity_scan_at = scanned_at
                db.commit()
        except Exception:
            pass

    @staticmethod
    def _apply_match(event_id, match, scanned_at):
        with SessionLocal() as db:
            event = db.get(EventDB, event_id)
            if event is None:
                return
            # A live worker may have resolved the identity after the batch query.
            if event.identity_status in ('known', 'appearance') and event.subject_id:
                event.identity_scan_at = scanned_at
                db.commit()
                return
            # Keep an established anonymous subject unless a verified profile
            # resolves it. For the same subject, retain the strongest evidence.
            if (event.subject_id and match.get('identity_status') != 'known'
                    and (event.subject_id != match.get('subject_id')
                         or (event.identity_confidence or 0) >= (match.get('identity_confidence') or 0))):
                event.identity_scan_at = scanned_at
                db.commit()
                return
            # New anonymous person: set the subject_id and identity from the match.
            event.subject_id = match.get('subject_id')
            event.person_name = match.get('person_name')
            event.identity_status = match.get('identity_status') or 'unknown'
            event.identity_confidence = match.get('identity_confidence')
            event.identity_method = match.get('identity_method') or 'face'
            event.identity_scan_at = scanned_at
            from app.events.incidents import link_person_incident
            link_person_incident(db, event)
            db.commit()

    @staticmethod
    def _mark_scanned(event_id, scanned_at):
        try:
            with SessionLocal() as db:
                event = db.get(EventDB, event_id)
                if event is not None and event.identity_scan_at is None:
                    event.identity_scan_at = scanned_at
                    db.commit()
        except Exception:
            pass


event_face_scanner = EventFaceScanner()

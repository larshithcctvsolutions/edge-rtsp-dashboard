"""Authenticated local enrollment; vectors are never returned through the API."""
import base64
import html
import io
import json
import os
import re
import threading
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query, Response, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, or_
from app.ai.identity import (DuplicateNameError, find_duplicate_name,
                             identity_service, normalise_vector, trusted_references)
from app.ai.attributes import overlap_fraction
from app.ai.body_identity import body_identity_service
from app.ai.event_scan import event_face_scanner
from app.ai.person_crop import padded_person_crop, padded_person_view
from app.ai.reid import extract_appearance_features
from app.ai.unknown_clusters import MAX_CLUSTER_INPUT, cluster_face_vectors
from app.core.audit import audit
from app.core.config import settings
from app.storage.database import SessionLocal, PersonDB, FaceVectorDB, AppearanceProfileDB, PersonCooldownDB, EventDB

router = APIRouter(prefix='/api/v1')


def _get_faces_dir() -> Path:
    d = Path(settings.storage.snapshot_directory).parent / "faces"
    d.mkdir(parents=True, exist_ok=True)
    return d


_MAX_IMAGE_PIXELS = 16_000_000


def _decode_bounded_image(data: bytes):
    """Reject compressed image bombs before decoding into full OpenCV arrays."""
    with Image.open(io.BytesIO(data)) as check:
        if check.width * check.height > _MAX_IMAGE_PIXELS:
            raise ValueError('Image is too large; maximum 16 megapixels')
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or getattr(frame, 'size', 0) == 0:
        raise ValueError('Unable to decode uploaded image')
    return frame


@router.get('/persons/status')
def identity_status():
    return {**identity_service.status(), 'body': body_identity_service.status(),
            'event_scan': event_face_scanner.last_result}


@router.get('/persons')
def list_people():
    faces_dir = _get_faces_dir()
    with SessionLocal() as db:
        people = (db.query(PersonDB).filter(PersonDB.name.isnot(None))
                  .order_by(PersonDB.name).all())
        name_counts = {}
        for person in people:
            key = person.name.strip().casefold()
            name_counts[key] = name_counts.get(key, 0) + 1
        result = []
        for p in people:
            latest_evt = (
                db.query(EventDB)
                .filter_by(subject_id=p.id)
                .order_by(EventDB.start_time.desc())
                .first()
            )
            evt_count = db.query(EventDB).filter_by(subject_id=p.id).count()
            body_count = db.query(AppearanceProfileDB).filter_by(person_id=p.id).count()
            rows = (db.query(FaceVectorDB).filter_by(person_id=p.id)
                    .order_by(FaceVectorDB.created_at).all())
            parsed = []
            for row in rows:
                try:
                    vector = normalise_vector(
                        np.asarray(json.loads(row.vector), dtype=np.float32))
                except (TypeError, ValueError, json.JSONDecodeError):
                    vector = None
                parsed.append((row, vector))
            usable = [(row, vector) for row, vector in parsed if vector is not None]
            vectors = [vector for _, vector in usable]
            trusted = trusted_references(vectors)
            trust_by_id = {row.id: bool(flag)
                           for (row, _), flag in zip(usable, trusted)}
            agreements = {}
            if len(vectors) > 1:
                matrix = np.stack(vectors)
                similarities = matrix @ matrix.T
                np.fill_diagonal(similarities, -1.0)
                maxima = similarities.max(axis=1)
                agreements = {row.id: float(value)
                              for (row, _), value in zip(usable, maxima)}
            references = []
            for row, vector in parsed:
                has_photo = bool(row.photo_path) and (
                    faces_dir / row.photo_path).is_file()
                references.append({
                    'id': row.id,
                    'camera_id': row.camera_id,
                    'created_at': row.created_at,
                    'event_id': row.event_id,
                    'has_photo': has_photo,
                    'suspect': vector is None or not trust_by_id.get(row.id, False),
                    'agreement': (round(agreements[row.id], 4)
                                  if row.id in agreements else None),
                    'photo_url': (
                        f'/api/v1/persons/{p.id}/references/{row.id}/photo'
                        f'?v={int(row.created_at or 0)}'),
                })
            result.append({
                'id': p.id,
                'name': p.name,
                'created_at': p.created_at,
                'last_seen': p.last_seen,
                'photo_url': f'/api/v1/persons/{p.id}/photo?v={int(p.last_seen or 0)}',
                'event_count': evt_count,
                'reference_count': len(references),
                'body_reference_count': body_count,
                'suspect_count': sum(1 for ref in references if ref['suspect']),
                'duplicate_name_count': name_counts.get(p.name.strip().casefold(), 1),
                'suppress_alerts': bool(p.suppress_alerts),
                'ignored': bool(p.ignored),
                'watchlist': bool(getattr(p, 'watchlist', False)),
                'latest_camera': latest_evt.camera_id if latest_evt else None,
                'latest_snapshot': latest_evt.snapshot_path if latest_evt else None,
                'latest_confidence': latest_evt.identity_confidence if latest_evt else None,
                'references': references,
                'body_references': [
                    {'id': v.id, 'camera_id': v.camera_id, 'created_at': v.created_at,
                     'upper_color': v.upper_color, 'lower_color': v.lower_color}
                    for v in db.query(AppearanceProfileDB).filter_by(person_id=p.id).all()
                ]
            })
        return result


@router.get('/persons/activity')
def list_known_people_activity(limit: int = 10):
    """Recent detections of recognized known people for dashboard and event viewer."""
    with SessionLocal() as db:
        events = (
            db.query(EventDB)
            .filter(
                EventDB.identity_status == 'known',
                EventDB.person_name.isnot(None),
                EventDB.person_name != '',
            )
            .order_by(EventDB.start_time.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "event_id": e.event_id,
                "person_name": e.person_name,
                "subject_id": e.subject_id,
                "camera_id": e.camera_id,
                "start_time": e.start_time,
                "confidence": e.confidence,
                "identity_confidence": e.identity_confidence,
                "snapshot_path": e.snapshot_path,
                "photo_url": f"/api/v1/persons/{e.subject_id}/photo" if e.subject_id else None,
                "zone_id": e.zone_id,
            }
            for e in events
        ]


_face_search_lock = threading.Lock()
_face_search_cache = {"sig": None, "buckets": {}}


def _get_face_search_buckets(db):
    """Build or reuse cached normalized float32 matrices per embedding dimension."""
    sig_row = (
        db.query(
            func.count(FaceVectorDB.id),
            func.coalesce(func.max(FaceVectorDB.created_at), 0.0),
            func.coalesce(func.sum(func.length(func.coalesce(PersonDB.name, ""))), 0),
        )
        .outerjoin(PersonDB, PersonDB.id == FaceVectorDB.person_id)
        .first()
    )
    sig = (int(sig_row[0] or 0), float(sig_row[1] or 0.0), int(sig_row[2] or 0))
    with _face_search_lock:
        if _face_search_cache["sig"] == sig:
            return _face_search_cache["buckets"]

    rows = (
        db.query(
            FaceVectorDB.person_id,
            FaceVectorDB.vector,
            FaceVectorDB.camera_id,
            FaceVectorDB.event_id,
            PersonDB.name,
            PersonDB.last_seen,
        )
        .outerjoin(PersonDB, PersonDB.id == FaceVectorDB.person_id)
        .all()
    )
    grouped: dict[int, tuple[list, list]] = {}
    for pid, vec_json, camera_id, event_id, person_name, last_seen in rows:
        if not pid:
            continue
        try:
            ref = np.asarray(json.loads(vec_json), dtype=np.float32)
            norm = float(np.linalg.norm(ref))
            if ref.ndim != 1 or not np.isfinite(norm) or norm <= 0:
                continue
            ref = ref / norm
        except Exception:
            continue
        vecs, meta = grouped.setdefault(int(ref.size), ([], []))
        vecs.append(ref)
        meta.append((pid, person_name, last_seen, camera_id, event_id))

    buckets = {
        dim: (np.stack(vecs).astype(np.float32, copy=False), meta)
        for dim, (vecs, meta) in grouped.items()
    }
    with _face_search_lock:
        _face_search_cache["sig"] = sig
        _face_search_cache["buckets"] = buckets
    return buckets


@router.post('/persons/search')
async def search_person_by_image(image: UploadFile = File(...), threshold: float = Form(0.40)):
    """Reverse image search across named people and anonymous review faces."""
    data = await image.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, 'Image must be under 8 MB')
    try:
        frame = _decode_bounded_image(data)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        query_vector = identity_service.embedding(frame)
    except ValueError as exc:
        raise HTTPException(422, f'No clear face detected in image: {exc}')

    query_norm = np.asarray(query_vector, dtype=np.float32)
    q_mag = float(np.linalg.norm(query_norm))
    if np.isfinite(q_mag) and q_mag > 0:
        query_norm = query_norm / q_mag

    with SessionLocal() as db:
        buckets = _get_face_search_buckets(db)
        scores_by_person = {}
        source_events = {}
        bucket = buckets.get(int(query_norm.size))
        if bucket is not None:
            matrix, meta = bucket
            sims = matrix @ query_norm
            for sim_val, (pid, pname, last_seen, cam_id, evt_id) in zip(sims.tolist(), meta):
                name = pname if pname else None
                current = scores_by_person.get(pid)
                if current is None or sim_val > current['similarity']:
                    scores_by_person[pid] = {
                        'person_id': pid,
                        'person_name': name,
                        'name': name or 'Unknown visitor',
                        'display_name': name or 'Unknown visitor',
                        'is_unknown': not bool(name),
                        'similarity': float(sim_val),
                        'camera_id': cam_id,
                        'last_seen': last_seen,
                        'event_count': 0,
                    }
                if evt_id:
                    source_events.setdefault(evt_id, pid)

        matched_pids = [pid for pid, item in scores_by_person.items()
                        if item['similarity'] >= threshold]
        matches = sorted(
            (dict(item) for pid, item in scores_by_person.items() if pid in matched_pids),
            key=lambda item: item['similarity'], reverse=True)[:20]
        if matches:
            event_counts = dict(
                db.query(EventDB.subject_id, func.count(EventDB.event_id))
                .filter(EventDB.subject_id.in_([m['person_id'] for m in matches]))
                .group_by(EventDB.subject_id).all())
            for item in matches:
                item['similarity'] = round(item['similarity'], 4)
                item['event_count'] = int(event_counts.get(item['person_id'], 0))
                item['photo_url'] = f"/api/v1/persons/{item['person_id']}/photo"
        best_match = matches[0] if matches else None

        # Build the sightings timeline. Anonymous review faces often have the
        # source event id on the face vector even when the event row itself is
        # not linked by subject_id, so include both sources.
        timeline_events = {}
        if matched_pids:
            for event in (
                db.query(EventDB)
                .filter(EventDB.subject_id.in_(matched_pids))
                .order_by(EventDB.start_time.desc())
                .limit(200)
                .all()
            ):
                timeline_events[event.event_id] = event
        source_ids = [event_id for event_id in source_events if event_id not in timeline_events]
        if source_ids:
            for event in (db.query(EventDB)
                          .filter(EventDB.event_id.in_(source_ids))
                          .all()):
                pid = source_events.get(event.event_id)
                if pid in matched_pids:
                    timeline_events[event.event_id] = event

        timeline = []
        for event in sorted(timeline_events.values(),
                            key=lambda row: row.start_time or 0, reverse=True)[:40]:
            pid = event.subject_id or source_events.get(event.event_id)
            score = scores_by_person.get(pid, {}).get('similarity', 0)
            named = bool(event.person_name)
            timeline.append({
                'event_id': event.event_id,
                'start_time': event.start_time,
                'camera_id': event.camera_id,
                'class_name': event.class_name,
                'person_name': event.person_name,
                'display_name': event.person_name or (
                    'Unknown visitor' if pid else event.class_name),
                'is_unknown': bool(pid) and not named,
                'subject_id': pid,
                'snapshot_path': event.snapshot_path,
                'photo_url': f'/api/v1/persons/{pid}/photo' if pid else None,
                'similarity': round(score, 4),
                'confidence': event.confidence,
            })

        return {
            'matched': bool(best_match),
            'best_match': best_match,
            'similarity': round(best_match['similarity'], 4) if best_match else 0,
            'total_timeline_events': len(timeline),
            'timeline': timeline,
            'matches': matches,
            'known_matches': sum(1 for item in matches if not item['is_unknown']),
            'unknown_matches': sum(1 for item in matches if item['is_unknown']),
        }


_SAFE_ID = re.compile(r'^[A-Za-z0-9_-]{1,64}$')


# A review grid loads many thumbnails at once. Serialize the one-off face
# extraction so a Raspberry Pi is not asked to run dozens of detections in
# parallel, and never hold a DB session while decoding a snapshot.
_photo_extract_lock = threading.Lock()


@router.get('/persons/{person_id}/photo')
def get_person_photo(person_id: str):
    """Serve an aligned face thumbnail, never a head-clipped body crop when avoidable."""
    if not _SAFE_ID.fullmatch(person_id):
        raise HTTPException(404, 'Person not found')
    faces_dir = _get_faces_dir()
    face_file = faces_dir / f"{person_id}.jpg"
    review_file = faces_dir / "review" / f"{person_id}.jpg"
    aligned_file = faces_dir / "aligned" / f"{person_id}.jpg"
    crop_file = faces_dir / "crops" / f"{person_id}.jpg"
    name = None
    snapshot_path = None
    bbox_text = None

    with SessionLocal() as db:
        person = db.get(PersonDB, person_id)
        name = person.name if person else None
        is_anonymous = person is None or not person.name
        # A native-resolution review crop is clearer than the 112x112 SFace
        # aligned thumbnail, especially for distant faces.
        if review_file.is_file():
            return FileResponse(str(review_file), media_type="image/jpeg")
        # An aligned face is always the best review thumbnail. A legacy/enrolled
        # photo is used when no face has been captured yet (e.g. body-only staff).
        if aligned_file.is_file():
            return FileResponse(str(aligned_file), media_type="image/jpeg")
        if not is_anonymous and face_file.is_file():
            return FileResponse(str(face_file), media_type="image/jpeg")
        if crop_file.is_file():
            return FileResponse(str(crop_file), media_type="image/jpeg")

        event = (
            db.query(EventDB)
            .filter_by(subject_id=person_id)
            .filter(EventDB.snapshot_path.isnot(None))
            .order_by(EventDB.start_time.desc())
            .first()
        )
        if event and event.snapshot_path:
            snapshot_path = event.snapshot_path
            bbox_text = event.bbox

    if snapshot_path:
        root = Path(settings.storage.snapshot_directory).resolve()
        snap_path = (root / snapshot_path).resolve()
        if snap_path.is_relative_to(root) and snap_path.is_file():
            try:
                img = cv2.imread(str(snap_path))
                if img is not None:
                    crop = img
                    if bbox_text:
                        crop = padded_person_crop(img, json.loads(bbox_text))
                    if crop is not None and crop.size > 0:
                        with _photo_extract_lock:
                            # Another thumbnail request may have finished first.
                            if aligned_file.is_file():
                                return FileResponse(str(aligned_file), media_type="image/jpeg")
                            if crop_file.is_file():
                                return FileResponse(str(crop_file), media_type="image/jpeg")
                            aligned_file.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                _, aligned = identity_service.embedding_with_face(crop)
                                if cv2.imwrite(str(aligned_file), aligned, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                                    return FileResponse(str(aligned_file), media_type="image/jpeg")
                            except (ValueError, OSError, cv2.error):
                                pass
                            # No detectable face: cache the padded crop separately
                            # so it never blocks a later real aligned face.
                            crop_file.parent.mkdir(parents=True, exist_ok=True)
                            if cv2.imwrite(str(crop_file), crop, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                                return FileResponse(str(crop_file), media_type="image/jpeg")
            except (OSError, ValueError, cv2.error, json.JSONDecodeError):
                pass

    if face_file.is_file():
        return FileResponse(str(face_file), media_type="image/jpeg")
    name_initial = (name[0] if name else "?").upper()

    # Clean fallback SVG avatar with initial
    safe_initial = html.escape(name_initial)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#0369a1"/>
    </linearGradient>
  </defs>
  <rect width="128" height="128" rx="64" fill="url(#g)"/>
  <text x="64" y="80" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif" font-size="54" font-weight="700" fill="#ffffff" text-anchor="middle">{safe_initial}</text>
</svg>'''
    return Response(content=svg, media_type="image/svg+xml",
                    headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})


@router.get('/persons/{person_id}/references/{reference_id}/photo')
def get_reference_photo(person_id: str, reference_id: str):
    """Serve the exact face crop stored for one reference vector."""
    if not _SAFE_ID.fullmatch(person_id) or not _SAFE_ID.fullmatch(reference_id):
        raise HTTPException(404, 'Reference not found')
    with SessionLocal() as db:
        row = db.get(FaceVectorDB, reference_id)
        if row is None or row.person_id != person_id:
            raise HTTPException(404, 'Reference not found')
        relative = row.photo_path
    if relative:
        faces_dir = _get_faces_dir().resolve()
        path = (faces_dir / relative).resolve()
        if path.is_relative_to(faces_dir) and path.is_file():
            return FileResponse(str(path), media_type='image/jpeg')
    return get_person_photo(person_id)


# Face vectors that are this close to the newly registered face are the same
# person seen again; anything further stays unlinked for manual review instead
# of contaminating a named profile.
_LINK_SIM = 0.50
# Require strong similarity when merging unknown cluster members into a named
# profile so unrelated visitors grouped loosely cannot poison named galleries.
_CLUSTER_LINK_SIM = 0.50


def _face_preview(face):
    ok, buffer = cv2.imencode('.jpg', face, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.tobytes()).decode('ascii')


def _select_registration_face(candidates, face_index=None, near_box=None):
    """Pick a face by explicit index, or by the event person's head zone."""
    if face_index is not None:
        index = int(face_index)
        if index < 0 or index >= len(candidates):
            raise ValueError('That face is no longer available; detect faces again')
        return candidates[index]
    if near_box is not None:
        index = identity_service.pick_face_index(candidates, near_box, zone='head')
        return candidates[index] if index is not None else None
    return max(candidates, key=lambda item: item['box'][2] * item['box'][3])


def _move_coherent_faces(db, old_id, new_id, anchor, limit=50):
    """Move only refs that fingerprint the same face; leave the rest in review."""
    anchor = normalise_vector(anchor)
    if anchor is None:
        return 0
    total = db.query(FaceVectorDB).filter_by(person_id=new_id).count()
    moved = 0
    for row in db.query(FaceVectorDB).filter_by(person_id=old_id).all():
        if total >= limit:
            break
        try:
            vector = normalise_vector(
                np.asarray(json.loads(row.vector), dtype=np.float32))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if vector is not None and float(vector @ anchor) >= _LINK_SIM:
            row.person_id = new_id
            total += 1
            moved += 1
    return moved


def _merge_cooldown(db, old_id, new_id):
    old = db.get(PersonCooldownDB, old_id)
    if old is None or old_id == new_id:
        return
    current = db.get(PersonCooldownDB, new_id)
    if current is None or (old.alerted_at or 0) > (current.alerted_at or 0):
        db.merge(PersonCooldownDB(subject_id=new_id, event_id=old.event_id,
                                  alerted_at=old.alerted_at))
    db.delete(old)


def _get_clean_event_frame(event: EventDB, root: Path):
    """
    Returns (frame, raw_rel_path).
    Prioritizes:
    1. {event_id}_raw.jpg (dedicated clean, unannotated camera frame)
    2. {event_id}.mp4 (extracts best clear unannotated frame from clip if _raw.jpg not present)
    3. {event_id}.jpg (annotated fallback)
    """
    if not event or not event.snapshot_path:
        return None, None

    # 1. Clean raw image if saved
    raw_rel = str(event.snapshot_path).replace(".jpg", "_raw.jpg")
    raw_path = (root / raw_rel).resolve()
    if raw_path.is_relative_to(root) and raw_path.is_file():
        img = cv2.imread(str(raw_path))
        if img is not None and img.size > 0:
            return img, raw_rel

    # 2. Extract from MP4 clip if available (for past events)
    if getattr(event, "clip_path", None):
        clip_rel = str(event.clip_path)
        clip_path = (root / clip_rel).resolve()
        if clip_path.is_relative_to(root) and clip_path.is_file():
            cap = None
            try:
                cap = cv2.VideoCapture(str(clip_path))
                best_frame = None
                best_face_score = -1.0
                frame_count = 0
                bbox = None
                try:
                    bbox = json.loads(event.bbox) if event.bbox else None
                except Exception:
                    bbox = None

                while cap.isOpened() and frame_count < 25:
                    ret, f = cap.read()
                    if not ret or f is None:
                        break
                    frame_count += 1
                    target = f
                    if bbox and len(bbox) == 4:
                        crop, _ = padded_person_view(f, bbox)
                        if crop is not None and crop.size:
                            target = crop
                    try:
                        faces = identity_service.detect_faces(target, max_side=640)
                        if faces:
                            score = float(faces[0].get("score", 0.0))
                            if score > best_face_score:
                                best_face_score = score
                                best_frame = f.copy()
                                if score > 0.8:
                                    break
                    except Exception:
                        pass
                    if best_frame is None and frame_count >= 1:
                        best_frame = f.copy()

                if best_frame is not None:
                    try:
                        cv2.imwrite(str(raw_path), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    except Exception:
                        pass
                    return best_frame, raw_rel
            except Exception:
                pass
            finally:
                if cap is not None:
                    cap.release()

    # 3. Fallback to standard snapshot
    path = (root / event.snapshot_path).resolve()
    if path.is_relative_to(root) and path.is_file():
        img = cv2.imread(str(path))
        if img is not None:
            return img, None

    return None, None


@router.post('/persons/faces/detect')
async def detect_registration_faces(
    image: UploadFile | None = File(None),
    event_id: str = Form(''),
):
    """List every usable face so two people in one frame can be named separately."""
    frame = None
    event = None
    raw_rel = None
    if event_id:
        with SessionLocal() as db:
            event = db.get(EventDB, event_id)
            if event is None or not event.snapshot_path:
                raise HTTPException(404, 'Event image not found')
            root = Path(settings.storage.snapshot_directory).resolve()
            frame, raw_rel = _get_clean_event_frame(event, root)
        if frame is None:
            raise HTTPException(422, 'Unable to read event image')
    elif image is not None:
        data = await image.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            raise HTTPException(413, 'Image must be under 8 MB')
        try:
            frame = _decode_bounded_image(data)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        raise HTTPException(422, 'Choose an image or an event')
    bbox = None
    if event is not None:
        try:
            bbox = json.loads(event.bbox) if event.bbox else None
        except (TypeError, ValueError):
            bbox = None
        if not isinstance(bbox, list) or len(bbox) != 4:
            bbox = None

    # Detect faces across the entire frame so any person in the scene can be registered
    candidates = []
    try:
        candidates = identity_service.detect_faces(frame, max_side=1280)
    except Exception:
        candidates = []

    # If full-frame scan found no faces but a person bbox exists, try a close-up crop
    if not candidates and bbox:
        crop, near_box = padded_person_view(frame, bbox)
        if crop is not None and crop.size:
            try:
                candidates = identity_service.detect_faces(crop, max_side=1280)
            except Exception:
                candidates = []

    event_face_index = (identity_service.pick_face_index(candidates, bbox, zone='head')
                        if bbox is not None and candidates else (0 if candidates else None))

    # Discover all persons in this scene so the user can choose which person to register
    persons_in_frame = []
    if event is not None and frame is not None:
        raw_m = {}
        try:
            raw_m = json.loads(event.model_results) if event.model_results else {}
        except Exception:
            pass
        person_classes = {"person", "male", "female", "customer_male", "customer_female", "staff_male", "staff_female", "security"}
        p_dets = []
        for mid, dets in raw_m.items():
            if isinstance(dets, list):
                for d in dets:
                    if isinstance(d, dict) and d.get("class_name", "").lower() in person_classes and len(d.get("bbox", [])) == 4:
                        p_dets.append(d)
        p_boxes = []
        for d in p_dets:
            bx = d["bbox"]
            if not any(overlap_fraction(bx, pb) > 0.6 for pb in p_boxes):
                p_boxes.append(bx)
        if bbox and not any(overlap_fraction(bbox, pb) > 0.6 for pb in p_boxes):
            p_boxes.insert(0, bbox)
        elif not p_boxes and bbox:
            p_boxes = [bbox]

        fh, fw = frame.shape[:2]
        for p_idx, p_b in enumerate(p_boxes):
            px, py, pw, ph = [int(v) for v in p_b]
            x1 = max(0, px)
            y1 = max(0, py)
            x2 = min(fw, px + pw)
            y2 = min(fh, py + ph)
            if x2 > x1 + 20 and y2 > y1 + 30:
                p_crop = frame[y1:y2, x1:x2]
                thumb = cv2.resize(p_crop, (72, 108)) if p_crop.size else None
                preview_b64 = _face_preview(thumb) if thumb is not None else None
                is_evt = bool(bbox and overlap_fraction(bbox, p_b) > 0.6)
                persons_in_frame.append({
                    "index": p_idx,
                    "box": [px, py, pw, ph],
                    "preview": preview_b64,
                    "is_event_person": is_evt,
                    "label": f"Person #{p_idx + 1}" + (" (This event)" if is_evt else ""),
                })

    return {
        'faces': [
            {'index': index,
             'score': round(candidate['score'], 4),
             'box': [round(value, 1) for value in candidate['box']],
             'preview': _face_preview(candidate['aligned'])}
            for index, candidate in enumerate(candidates)
        ],
        'persons': persons_in_frame,
        'event_id': event_id or None,
        'event_face_index': event_face_index,
        'suggested_person_id': event.subject_id if event is not None else None,
        'raw_snapshot_path': raw_rel,
    }


def _enroll_face_from_frame(frame, name, person_id, face_index, merge_existing,
                            near_box=None):
    candidates = identity_service.detect_faces(frame, max_side=1280)
    if not candidates:
        raise ValueError('No clear face detected in the image')
    chosen = _select_registration_face(candidates, face_index=face_index,
                                       near_box=near_box)
    if chosen is None:
        raise ValueError('No face belongs to this person; choose a face manually')
    result = identity_service.enroll(chosen['vector'], name, person_id,
                                     face=chosen['aligned'],
                                     merge_existing=merge_existing)
    result['face_index'] = candidates.index(chosen)
    result['faces_detected'] = len(candidates)

    # Dual-enroll body appearance descriptor alongside face vector for robust identity fusion
    try:
        body_crop = frame
        if near_box and len(near_box) == 4:
            x, y, w, h = [int(v) for v in near_box]
            exact = frame[max(0, y):min(frame.shape[0], y + h),
                          max(0, x):min(frame.shape[1], x + w)]
            if exact.size:
                body_crop = exact
        body_feat = extract_appearance_features(body_crop)
        if body_feat:
            body_identity_service.enroll(body_feat, name, result['id'], merge_existing=True)
            result['body_enrolled'] = True
    except Exception:
        pass
    return result


@router.post('/persons/enroll')
async def enroll_upload(request: Request, image: UploadFile = File(...),
                        name: str = Form(''), person_id: str = Form(''),
                        face_index: int | None = Form(None),
                        merge_existing: bool = Form(False)):
    data = await image.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, 'Image must be under 8 MB')
    try:
        frame = _decode_bounded_image(data)
        result = _enroll_face_from_frame(frame, name[:100], person_id or None,
                                         face_index, merge_existing)
        audit(request, 'person.enroll_face', target=result.get('id'),
              details={'person_id': result.get('id'), 'name': result.get('name'),
                       'face_index': result.get('face_index'),
                       'faces_detected': result.get('faces_detected')})
        return result
    except DuplicateNameError as exc:
        raise HTTPException(409, detail={
            'message': str(exc), 'duplicate_person_id': exc.person_id,
            'duplicate_name': exc.name}) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post('/persons/enroll-batch')
async def enroll_batch_upload(request: Request,
                              images: list[UploadFile] = File(...),
                              name: str = Form(''), person_id: str = Form(''),
                              merge_existing: bool = Form(True)):
    """Enroll multiple photos (e.g. 4+ diverse facial angles) for a single person."""
    if not images:
        raise HTTPException(422, 'Please select at least one image to enroll')
    if len(images) > 20:
        raise HTTPException(413, 'Maximum 20 images per batch enrollment')

    enrolled_results = []
    current_person_id = person_id.strip() or None
    current_name = name.strip()[:100] or None

    for idx, img_file in enumerate(images):
        try:
            data = await img_file.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024:
                enrolled_results.append({
                    'filename': img_file.filename,
                    'status': 'error',
                    'error': 'Image exceeds 8 MB size limit',
                })
                continue
            try:
                frame = _decode_bounded_image(data)
            except (ValueError, OSError) as decode_err:
                enrolled_results.append({
                    'filename': img_file.filename,
                    'status': 'error',
                    'error': str(decode_err),
                })
                continue

            result = _enroll_face_from_frame(
                frame,
                current_name,
                current_person_id,
                face_index=None,
                merge_existing=True if (current_person_id or idx > 0) else merge_existing,
            )
            current_person_id = result.get('id')
            current_name = result.get('name') or current_name
            enrolled_results.append({
                'filename': img_file.filename,
                'status': 'success',
                'vector_id': result.get('vector_id'),
                'faces_detected': result.get('faces_detected', 1),
                'body_enrolled': result.get('body_enrolled', False),
            })
        except Exception as exc:
            enrolled_results.append({
                'filename': img_file.filename,
                'status': 'error',
                'error': str(exc),
            })

    successful_count = sum(1 for r in enrolled_results if r['status'] == 'success')
    audit(request, 'person.enroll_batch', target=current_person_id,
          details={'person_id': current_person_id, 'name': current_name,
                   'total': len(images), 'success': successful_count})
    return {
        'id': current_person_id,
        'name': current_name,
        'total_images': len(images),
        'enrolled_count': successful_count,
        'results': enrolled_results,
    }


@router.post('/persons/enroll-appearance')
async def enroll_appearance_upload(request: Request, image: UploadFile = File(...),
                                   name: str = Form(''), person_id: str = Form(''),
                                   merge_existing: bool = Form(False)):
    """Enroll a side/back view or full-body photo as an appearance profile."""
    data = await image.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, 'Image must be under 8 MB')
    try:
        frame = _decode_bounded_image(data)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    feat = extract_appearance_features(frame)
    if not feat:
        raise HTTPException(422, 'Unable to extract a body appearance; use a clearer full-body crop')
    try:
        result = body_identity_service.enroll(feat, name[:100], person_id or None,
                                              merge_existing=merge_existing)
    except DuplicateNameError as exc:
        raise HTTPException(409, detail={
            'message': str(exc), 'duplicate_person_id': exc.person_id,
            'duplicate_name': exc.name}) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        profile_photo = _get_faces_dir() / f"{result['id']}.jpg"
        if not profile_photo.is_file():
            cv2.imwrite(str(profile_photo), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    except Exception:
        pass

    # Dual-enroll face vector if a clear face is visible in the uploaded body image
    try:
        candidates = identity_service.detect_faces(frame, max_side=1280)
        if candidates:
            chosen = _select_registration_face(candidates, face_index=0)
            if chosen:
                identity_service.enroll(chosen['vector'], name[:100], result['id'],
                                        face=chosen['aligned'], merge_existing=True)
                result['face_enrolled'] = True
    except Exception:
        pass

    audit(request, 'person.enroll_body', target=result.get('id'),
          details={'person_id': result.get('id'), 'name': result.get('name')})
    return result


class EventEnrollment(BaseModel):
    name: str = Field(default='', max_length=100)
    person_id: str | None = None
    face_index: int | None = None
    person_box: list[float] | None = None
    link_event: bool = True
    merge_existing: bool = False


@router.post('/events/{event_id}/enroll')
def enroll_event(event_id: str, request_data: Request, payload: EventEnrollment):
    with SessionLocal() as db:
        event = db.get(EventDB, event_id)
        if not event or not event.snapshot_path:
            raise HTTPException(404, 'Event image not found')
        root = Path(settings.storage.snapshot_directory).resolve()
        frame, _ = _get_clean_event_frame(event, root)
        if frame is None:
            raise HTTPException(422, 'Unable to read event image')
        try:
            bbox = json.loads(event.bbox) if event.bbox else None
        except (TypeError, ValueError):
            bbox = None
        if bbox is not None and (not isinstance(bbox, list) or len(bbox) != 4):
            bbox = None
        previous_person = db.get(PersonDB, event.subject_id) if event.subject_id else None
        target = payload.person_id or (
            event.subject_id if payload.link_event and previous_person
            and previous_person.name is None else None)
        method = 'face'
        vector = None
        target_box = payload.person_box or bbox
        try:
            # Detect on full frame so chosen face_index from the full scene is matched
            eff_box = target_box
            candidates = identity_service.detect_faces(frame, max_side=1280)
            if not candidates and target_box:
                c_crop, n_box = padded_person_view(frame, target_box)
                if c_crop is not None and c_crop.size:
                    candidates = identity_service.detect_faces(c_crop, max_side=1280)
                    eff_box = n_box
            if not candidates:
                raise ValueError('No clear face detected in this snapshot')
            chosen = _select_registration_face(
                candidates, face_index=payload.face_index, near_box=eff_box)
            if chosen is None:
                raise ValueError('No face belongs to this person in the snapshot')
            vector, aligned_face = chosen['vector'], chosen['aligned']
            result = identity_service.enroll(vector, payload.name, target, event.camera_id,
                                             face=aligned_face, event_id=event_id,
                                             merge_existing=payload.merge_existing)
            # Dual-enroll body appearance descriptor alongside face vector for robust identity fusion
            try:
                body_crop = frame
                if target_box and len(target_box) == 4:
                    x, y, w, h = [int(v) for v in target_box]
                    exact = frame[max(0, y):min(frame.shape[0], y + h),
                                  max(0, x):min(frame.shape[1], x + w)]
                    if exact.size:
                        body_crop = exact
                feat = extract_appearance_features(body_crop)
                if feat:
                    body_identity_service.enroll(feat, payload.name, result['id'],
                                                 camera_id=event.camera_id,
                                                 merge_existing=True)
                    result['body_enrolled'] = True
            except Exception:
                pass
        except DuplicateNameError as exc:
            raise HTTPException(409, detail={
                'message': str(exc), 'duplicate_person_id': exc.person_id,
                'duplicate_name': exc.name}) from exc
        except ValueError as face_exc:
            # Side/back views have no frontal face for YuNet/SFace. Enrol the
            # body appearance descriptor for the selected person instead.
            body_crop = frame
            if target_box and len(target_box) == 4:
                x, y, w, h = [int(v) for v in target_box]
                exact = frame[max(0, y):min(frame.shape[0], y + h),
                              max(0, x):min(frame.shape[1], x + w)]
                if exact.size:
                    body_crop = exact
            feat = extract_appearance_features(body_crop)
            if not feat:
                raise HTTPException(
                    422, f'No clear face or usable full-body view in this snapshot: {face_exc}') from face_exc
            try:
                result = body_identity_service.enroll(feat, payload.name, target,
                                                      event.camera_id,
                                                      merge_existing=payload.merge_existing)
            except DuplicateNameError as exc:
                raise HTTPException(409, detail={
                    'message': str(exc), 'duplicate_person_id': exc.person_id,
                    'duplicate_name': exc.name}) from exc
            except ValueError as body_exc:
                raise HTTPException(422, str(body_exc)) from body_exc
            method = 'body'
            # Use the body view as a profile thumbnail only when no face crop exists.
            try:
                face_file = _get_faces_dir() / f"{result['id']}.jpg"
                aligned_file = _get_faces_dir() / 'aligned' / f"{result['id']}.jpg"
                if not face_file.is_file() and not aligned_file.is_file():
                    face_file.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(face_file), body_crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            except (OSError, cv2.error):
                pass

        old_subject = event.subject_id
        moved_faces = 0
        if payload.link_event:
            if (old_subject and old_subject != result['id'] and previous_person
                    and previous_person.name is None):
                if vector is not None:
                    moved_faces = _move_coherent_faces(
                        db, old_subject, result['id'], vector)
                db.query(AppearanceProfileDB).filter_by(person_id=old_subject).update(
                    {'person_id': result['id']}, synchronize_session=False)
                db.query(EventDB).filter(EventDB.subject_id == old_subject).update({
                    'subject_id': result['id'], 'person_name': result['name'],
                    'identity_status': 'known'}, synchronize_session=False)
                _merge_cooldown(db, old_subject, result['id'])
                db.flush()
                remaining_faces = db.query(FaceVectorDB).filter_by(
                    person_id=old_subject).count()
                remaining_body = db.query(AppearanceProfileDB).filter_by(
                    person_id=old_subject).count()
                old = db.get(PersonDB, old_subject)
                if old is not None and old.name is None and not remaining_faces and not remaining_body:
                    db.delete(old)
            event.subject_id, event.person_name = result['id'], result['name']
            event.identity_status = 'known'
            event.identity_method = method
            from app.events.incidents import link_person_incident
            link_person_incident(db, event)
        db.commit()
        identity_service._loaded_at = 0
        body_identity_service._loaded_at = 0
        audit(request_data, 'person.enroll_event', target=result.get('id'),
              details={'event_id': event_id, 'person_id': result.get('id'),
                       'name': result.get('name'), 'method': method,
                       'face_index': payload.face_index,
                       'linked_event': bool(payload.link_event),
                       'moved_faces': moved_faces})
        return {**result, 'method': method, 'linked_event': bool(payload.link_event),
                'moved_faces': moved_faces}


@router.delete('/persons/{person_id}')
def delete_person(person_id: str, request: Request):
    person_name = None
    with identity_service.lock, SessionLocal() as db:
        person = db.get(PersonDB, person_id)
        if not person:
            raise HTTPException(404, 'Person not found')
        person_name = person.name
        identity_service._delete_identity_artifacts(db, [person_id])
        db.query(EventDB).filter_by(subject_id=person_id).update({'subject_id': None, 'person_name': None, 'identity_status': 'unverified'})
        db.delete(person)
        db.commit()
        identity_service._loaded_at = 0
        body_identity_service._loaded_at = 0
    audit(request, 'person.delete', target=person_id,
          details={'person_id': person_id, 'name': person_name})
    return {'status': 'deleted'}


@router.delete('/persons/{person_id}/references/{reference_id}')
def delete_reference(person_id: str, reference_id: str, request: Request):
    photo_path = None
    with identity_service.lock, SessionLocal() as db:
        row = db.get(FaceVectorDB, reference_id)
        if row is None or row.person_id != person_id:
            raise HTTPException(404, 'Reference not found')
        photo_path = row.photo_path
        db.delete(row)
        db.commit()
        identity_service._loaded_at = 0
    if photo_path:
        try:
            faces_dir = _get_faces_dir().resolve()
            photo = (faces_dir / photo_path).resolve()
            if photo.is_relative_to(faces_dir) and photo.is_file():
                photo.unlink()
        except (OSError, ValueError):
            pass
    audit(request, 'person.reference_delete', target=reference_id,
          details={'person_id': person_id, 'reference_id': reference_id, 'kind': 'face'})
    return {'status': 'deleted'}


@router.delete('/persons/{person_id}/appearance-references/{reference_id}')
def delete_appearance_reference(person_id: str, reference_id: str, request: Request):
    with body_identity_service._lock, SessionLocal() as db:
        count = db.query(AppearanceProfileDB).filter_by(id=reference_id, person_id=person_id).delete()
        if not count:
            raise HTTPException(404, 'Body reference not found')
        db.commit()
        body_identity_service._loaded_at = 0
    audit(request, 'person.reference_delete', target=reference_id,
          details={'person_id': person_id, 'reference_id': reference_id, 'kind': 'body'})
    return {'status': 'deleted'}


@router.delete('/persons/{person_id}/appearance-references')
def delete_all_person_appearance_references(person_id: str, request: Request):
    """Purge all body/clothing appearance vectors for this enrolled person, keeping their face biometric vectors intact."""
    with body_identity_service._lock, SessionLocal() as db:
        count = db.query(AppearanceProfileDB).filter_by(person_id=person_id).delete()
        db.commit()
        body_identity_service._loaded_at = 0
    audit(request, 'person.appearance_purge', target=person_id,
          details={'person_id': person_id, 'deleted_count': count})
    return {'status': 'deleted', 'count': count}


@router.post('/persons/appearance-references/purge-stale')
def purge_all_stale_appearance_references(request: Request, max_age_hours: int = 24):
    """Purge temporary body appearance profiles older than max_age_hours across all persons."""
    with body_identity_service._lock, SessionLocal() as db:
        cutoff = time.time() - (max_age_hours * 3600)
        count = db.query(AppearanceProfileDB).filter(AppearanceProfileDB.created_at < cutoff).delete()
        db.commit()
        body_identity_service._loaded_at = 0
    audit(request, 'appearance.purge_stale', details={'max_age_hours': max_age_hours, 'deleted_count': count})
    return {'status': 'purged', 'count': count}


# ── Unknown-visitor review ────────────────────────────────────────────────
# SQLite cap for a single IN(...) list. Chunking keeps merges safe even when a
# cluster contains more than a thousand sightings.
_SQL_CHUNK = 900
# Bound the side-by-side review payload for large clusters.
_MAX_CLUSTER_MEMBERS = 60


def _chunks(values):
    for index in range(0, len(values), _SQL_CHUNK):
        yield values[index:index + _SQL_CHUNK]


def _valid_subject_ids(values):
    return sorted({value for value in values or []
                   if isinstance(value, str) and _SAFE_ID.fullmatch(value)})


class PersonPolicyUpdate(BaseModel):
    suppress_alerts: bool | None = None
    ignored: bool | None = None
    watchlist: bool | None = None
    name: str | None = Field(default=None, max_length=100)


class PersonMergeRequest(BaseModel):
    source_ids: list[str] = Field(min_length=1, max_length=20)


class ClusterNameRequest(BaseModel):
    person_id: str = Field(min_length=1, max_length=64)
    name: str = Field(default='', max_length=100)
    subject_ids: list[str] = Field(default_factory=list, max_length=2000)
    suppress_alerts: bool = False
    merge_into_existing: bool = False
    target_person_id: str | None = None


class ClusterActionRequest(BaseModel):
    subject_ids: list[str] = Field(min_length=1, max_length=2000)


@router.get('/persons/unknown-clusters')
def list_unknown_clusters(threshold: float = 0.38, min_sightings: int = 1,
                          days: int = 7, limit: int = 100):
    """Recurring anonymous faces grouped for one-click naming or ignoring."""
    threshold = min(0.95, max(0.15, float(threshold)))
    min_sightings = min(100, max(1, int(min_sightings)))
    days = min(30, max(1, int(days)))
    limit = min(200, max(1, int(limit)))
    cutoff = time.time() - days * 86400

    with SessionLocal() as db:
        event_backed = db.query(EventDB.subject_id).filter(EventDB.subject_id.isnot(None))
        rows = (
            db.query(FaceVectorDB, PersonDB)
            .join(PersonDB, PersonDB.id == FaceVectorDB.person_id)
            .filter(PersonDB.name.is_(None), PersonDB.last_seen >= cutoff)
            # Tracking can create anonymous ids without a usable face or an
            # event. They cannot be reviewed or named, so keep them out of the
            # clustering input and reserve the 1,200-entry budget for real ones.
            .filter(or_(
                and_(FaceVectorDB.photo_path.isnot(None), FaceVectorDB.photo_path != ''),
                FaceVectorDB.event_id.isnot(None),
                PersonDB.id.in_(event_backed),
            ))
            .order_by(FaceVectorDB.created_at.desc())
            .limit(MAX_CLUSTER_INPUT * 4)
            .all()
        )
        latest = {}
        flags = {}
        camera_ids = {}
        for vector_row, person in rows:
            if person.id not in latest:
                if len(latest) >= MAX_CLUSTER_INPUT:
                    break
                try:
                    vector = np.asarray(json.loads(vector_row.vector), dtype=np.float32)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if vector.size == 0:
                    continue
                latest[person.id] = {
                    'person_id': person.id,
                    'vector': vector,
                    'first_seen': float(person.created_at or 0),
                    'last_seen': float(person.last_seen or 0),
                    'camera_ids': [],
                }
                flags[person.id] = (bool(person.ignored), bool(person.suppress_alerts))
                camera_ids[person.id] = set()
            # A row whose stored vector is unreadable is skipped above; it has no
            # entry in camera_ids, so guard instead of raising KeyError and
            # failing the whole review page over one corrupt row.
            if vector_row.camera_id and person.id in camera_ids:
                camera_ids[person.id].add(vector_row.camera_id)

        for person_id, ids in camera_ids.items():
            latest[person_id]['camera_ids'] = sorted(ids)

        clusters = cluster_face_vectors(list(latest.values()), threshold, min_sightings)[:limit]
        all_ids = [pid for cluster in clusters for pid in cluster['subject_ids']]
        event_counts = {}
        body_counts = {}
        latest_events = {}
        for chunk in _chunks(all_ids):
            event_counts.update(dict(
                db.query(EventDB.subject_id, func.count(EventDB.event_id))
                .filter(EventDB.subject_id.in_(chunk))
                .group_by(EventDB.subject_id)
                .all()
            ))
            body_counts.update(dict(
                db.query(AppearanceProfileDB.person_id,
                         func.count(AppearanceProfileDB.id))
                .filter(AppearanceProfileDB.person_id.in_(chunk))
                .group_by(AppearanceProfileDB.person_id)
                .all()
            ))
            ranked = (
                db.query(EventDB.subject_id, EventDB.event_id,
                         EventDB.snapshot_path, EventDB.start_time,
                         func.row_number().over(
                             partition_by=EventDB.subject_id,
                             order_by=EventDB.start_time.desc()).label('rn'))
                .filter(EventDB.subject_id.in_(chunk),
                        EventDB.snapshot_path.isnot(None))
                .subquery()
            )
            for subject_id, event_id, snapshot, started in (
                    db.query(ranked.c.subject_id, ranked.c.event_id,
                             ranked.c.snapshot_path, ranked.c.start_time)
                    .filter(ranked.c.rn == 1).all()):
                latest_events[subject_id] = (event_id, snapshot, started)
        for cluster in clusters:
            members = cluster['subject_ids']
            cluster['event_count'] = sum(event_counts.get(pid, 0) for pid in members)
            cluster['body_profile_count'] = sum(body_counts.get(pid, 0) for pid in members)
            cluster['ignored'] = all(flags.get(pid, (False, False))[0] for pid in members)
            cluster['suppress_alerts'] = all(flags.get(pid, (False, False))[1] for pid in members)
            cluster['photo_url'] = (
                f"/api/v1/persons/{cluster['representative_id']}/photo"
                f"?v={int(cluster.get('last_seen') or 0)}")
            cluster['last_camera'] = (cluster['camera_ids'] or [None])[-1]
            representative_event = latest_events.get(cluster['representative_id'])
            cluster['latest_event_id'] = representative_event[0] if representative_event else None
            cluster['latest_snapshot_url'] = (
                f'/api/v1/snapshots/{representative_event[1]}'
                if representative_event and representative_event[1] else None)
            # Each member is an individual sighting with its own aligned face.
            representative_info = latest.get(cluster['representative_id'])
            representative_vector = (normalise_vector(representative_info['vector'])
                                     if representative_info else None)
            entries = []
            for person_id in members[:_MAX_CLUSTER_MEMBERS]:
                info = latest.get(person_id)
                if not info:
                    continue
                member_event = latest_events.get(person_id)
                member_vector = normalise_vector(info['vector'])
                similarity = (round(float(representative_vector @ member_vector), 4)
                              if representative_vector is not None
                              and member_vector is not None
                              and representative_vector.shape == member_vector.shape else None)
                entries.append({
                    'person_id': person_id,
                    'representative': person_id == cluster['representative_id'],
                    'similarity': similarity,
                    'photo_url': (
                        f'/api/v1/persons/{person_id}/photo'
                        f"?v={int(info['last_seen'] or 0)}"),
                    'first_seen': info['first_seen'],
                    'last_seen': info['last_seen'],
                    'camera_ids': info['camera_ids'],
                    'event_count': event_counts.get(person_id, 0),
                    'body_profile_count': body_counts.get(person_id, 0),
                    'ignored': flags.get(person_id, (False, False))[0],
                    'latest_event_id': member_event[0] if member_event else None,
                    'latest_snapshot_url': (
                        f'/api/v1/snapshots/{member_event[1]}'
                        if member_event and member_event[1] else None),
                })
            entries.sort(key=lambda entry: entry['last_seen'], reverse=True)
            cluster['members'] = entries
            cluster['members_truncated'] = len(members) > len(entries)

        return {
            'scanned_persons': len(latest),
            'threshold': threshold,
            'clusters': clusters,
        }


@router.post('/persons/unknown-clusters/name')
def name_unknown_cluster(payload: ClusterNameRequest, request: Request):
    """Merge a cluster of anonymous sightings into one named person."""
    target_id = payload.target_person_id or payload.person_id
    if not _SAFE_ID.fullmatch(target_id):
        raise HTTPException(422, 'Invalid person id')
    if payload.subject_ids and target_id not in payload.subject_ids and not payload.merge_into_existing and not payload.target_person_id:
        raise HTTPException(422, 'Choose one of the selected faces as the profile to keep')
    members = _valid_subject_ids([target_id, *payload.subject_ids])
    if not members:
        raise HTTPException(422, 'No valid cluster members')

    name = payload.name.strip()
    faces_dir = _get_faces_dir()
    with identity_service.lock, SessionLocal() as db:
        target = db.get(PersonDB, target_id)
        if not target:
            raise HTTPException(404, 'Person not found')
        if target.name:
            name = target.name
        else:
            if not name:
                raise HTTPException(422, 'Enter a name')
            duplicate = find_duplicate_name(db, name, exclude_id=target_id)
            if duplicate is not None:
                if not payload.merge_into_existing:
                    raise HTTPException(409, detail={
                        'message': f'"{name}" already exists; merge this cluster into '
                                   'that profile or choose another name',
                        'duplicate_person_id': duplicate.id,
                        'duplicate_name': duplicate.name})
                target = duplicate
                target_id = duplicate.id
                name = target.name
        people = []
        for chunk in _chunks(members):
            people.extend(db.query(PersonDB).filter(PersonDB.id.in_(chunk)).all())
        if not any(person.id == target_id for person in people):
            people.append(target)
        other_named = [p.id for p in people if p.name and p.id != target_id]
        if other_named:
            raise HTTPException(409, 'Cluster contains an already named person')
        members = [p.id for p in people]
        if not members:
            raise HTTPException(404, 'Cluster members not found')

        face_rows = []
        for chunk in _chunks(members):
            face_rows.extend(
                db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_(chunk)).all())
        anchor_vectors = []
        for row in face_rows:
            if row.person_id != target_id:
                continue
            try:
                vector = normalise_vector(
                    np.asarray(json.loads(row.vector), dtype=np.float32))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if vector is not None:
                anchor_vectors.append(vector)
        if anchor_vectors:
            anchor_matrix = np.stack(anchor_vectors)
            anchor_matrix = anchor_matrix[trusted_references(anchor_vectors)]
            anchor_centroid = normalise_vector(anchor_matrix.mean(axis=0)) if len(anchor_matrix) else None
        else:
            anchor_matrix = None
            anchor_centroid = None

        def coherent_rows(rows):
            if anchor_matrix is None or len(anchor_matrix) == 0:
                return list(rows)
            kept = []
            for row in rows:
                try:
                    vector = normalise_vector(
                        np.asarray(json.loads(row.vector), dtype=np.float32))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if vector is None:
                    continue
                sims = anchor_matrix @ vector
                if float(sims.max()) < _CLUSTER_LINK_SIM:
                    continue
                if len(anchor_matrix) >= 3 and anchor_centroid is not None and float(anchor_centroid @ vector) < 0.40:
                    continue
                kept.append(row)
            return kept

        merged_members = [target_id]
        skipped_members = []
        rows_by_person = {}
        for row in face_rows:
            rows_by_person.setdefault(row.person_id, []).append(row)
        for member_id in members:
            if member_id == target_id:
                continue
            member_rows = rows_by_person.get(member_id, [])
            keep = coherent_rows(member_rows)
            if not keep:
                skipped_members.append(member_id)
                continue
            merged_members.append(member_id)
            for row in keep:
                row.person_id = target_id

        target.name = name
        target.ignored = False
        target.suppress_alerts = bool(payload.suppress_alerts)
        seen_times = [float(p.last_seen) for p in people if p.last_seen]
        if seen_times:
            target.last_seen = max(seen_times)
        created_times = [float(p.created_at) for p in people if p.created_at]
        if created_times:
            target.created_at = min(created_times)

        for chunk in _chunks(merged_members):
            db.query(AppearanceProfileDB).filter(
                AppearanceProfileDB.person_id.in_(chunk),
                AppearanceProfileDB.person_id != target_id).update(
                {'person_id': target_id}, synchronize_session=False)
            db.query(EventDB).filter(EventDB.subject_id.in_(chunk)).update(
                {'subject_id': target_id, 'person_name': name,
                 'identity_status': 'known'}, synchronize_session=False)
            for member_id in chunk:
                if member_id != target_id:
                    _merge_cooldown(db, member_id, target_id)

        # Preserve one thumbnail for the merged identity, preferring an aligned face.
        target_photo = faces_dir / f'{target_id}.jpg'
        target_aligned = faces_dir / 'aligned' / f'{target_id}.jpg'
        target_crop = faces_dir / 'crops' / f'{target_id}.jpg'
        if not target_photo.is_file() and not target_aligned.is_file() and not target_crop.is_file():
            for member_id in merged_members:
                candidates = (
                    (faces_dir / 'aligned' / f'{member_id}.jpg', target_aligned),
                    (faces_dir / f'{member_id}.jpg', target_photo),
                    (faces_dir / 'crops' / f'{member_id}.jpg', target_crop),
                )
                for candidate, destination in candidates:
                    if candidate.is_file():
                        try:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            candidate.replace(destination)
                        except OSError:
                            pass
                        break
                if target_photo.is_file() or target_aligned.is_file() or target_crop.is_file():
                    break
        db.flush()
        for member_id in merged_members:
            if member_id == target_id:
                continue
            # Incoherent faces stay in review under the old anonymous id; only
            # remove the person row when nothing is left to review.
            remaining_faces = db.query(FaceVectorDB).filter_by(
                person_id=member_id).count()
            remaining_body = db.query(AppearanceProfileDB).filter_by(
                person_id=member_id).count()
            if remaining_faces or remaining_body:
                continue
            _remove_person_thumbnails(member_id)
            person = db.get(PersonDB, member_id)
            if person is not None:
                db.delete(person)
        db.commit()

    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.cluster_name', target=target_id,
          details={'person_id': target_id, 'name': name,
                   'merged': len(merged_members),
                   'skipped': len(skipped_members)})
    return {'id': target_id, 'name': name, 'merged': len(merged_members),
            'skipped': len(skipped_members),
            'suppress_alerts': bool(payload.suppress_alerts)}


@router.post('/persons/unknown-clusters/ignore')
def ignore_unknown_cluster(payload: ClusterActionRequest, request: Request):
    members = _valid_subject_ids(payload.subject_ids)
    if not members:
        raise HTTPException(422, 'No valid cluster members')
    with identity_service.lock, SessionLocal() as db:
        updated = 0
        for chunk in _chunks(members):
            updated += db.query(PersonDB).filter(PersonDB.id.in_(chunk)).update(
                {'ignored': True, 'suppress_alerts': True}, synchronize_session=False)
        db.commit()
    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.ignore', target=members[0],
          details={'subject_ids': members[:100], 'count': updated})
    return {'status': 'ignored', 'updated': updated}


@router.post('/persons/unknown-clusters/restore')
def restore_unknown_cluster(payload: ClusterActionRequest, request: Request):
    members = _valid_subject_ids(payload.subject_ids)
    if not members:
        raise HTTPException(422, 'No valid cluster members')
    with identity_service.lock, SessionLocal() as db:
        updated = 0
        for chunk in _chunks(members):
            updated += db.query(PersonDB).filter(PersonDB.id.in_(chunk)).update(
                {'ignored': False, 'suppress_alerts': False}, synchronize_session=False)
        db.commit()
    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.restore', target=members[0],
          details={'subject_ids': members[:100], 'count': updated})
    return {'status': 'restored', 'updated': updated}


@router.post('/persons/unknown-clusters/delete')
def delete_unknown_cluster(payload: ClusterActionRequest, request: Request):
    """Permanently delete anonymous visitors and their associated face vectors & body profiles."""
    members = _valid_subject_ids(payload.subject_ids)
    if not members:
        raise HTTPException(422, 'No valid cluster members to delete')
    with identity_service.lock, SessionLocal() as db:
        # Delete face crops, FaceVectorDB, AppearanceProfileDB, PersonCooldownDB
        identity_service._delete_identity_artifacts(db, members)
        # Unlink events that referenced these anonymous subjects
        for chunk in _chunks(members):
            db.query(EventDB).filter(EventDB.subject_id.in_(chunk)).update(
                {'subject_id': None, 'person_name': None, 'identity_status': 'unverified'},
                synchronize_session=False)
            db.query(PersonDB).filter(PersonDB.id.in_(chunk)).delete(synchronize_session=False)
        db.commit()
    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.unknown_delete', target=members[0],
          details={'subject_ids': members[:100], 'count': len(members)})
    return {'status': 'deleted', 'count': len(members)}


@router.post('/persons/scan-events')
def scan_event_images(
    request: Request,
    limit: int = Query(20, ge=1, le=50),
    days: int = Query(30, ge=1, le=90),
    min_age_seconds: int = Query(5, ge=0, le=3600),
):
    """Backfill faces from saved person-event snapshots into the review queue."""
    result = event_face_scanner.scan(limit=limit, days=days,
                                     min_age_seconds=min_age_seconds)
    if result.get('busy'):
        raise HTTPException(409, 'An event image scan is already running')
    if result.get('error'):
        raise HTTPException(503, result['error'])
    audit(request, 'person.scan_events', target='events',
          details={'limit': limit, 'days': days,
                   **{key: result.get(key) for key in
                      ('scanned', 'faces', 'known', 'unknown', 'new_unknowns',
                       'remaining', 'errors')}})
    return result


@router.patch('/persons/{person_id}')
def update_person_policy(person_id: str, payload: PersonPolicyUpdate, request: Request):
    """Rename a profile or mute alerts for a known/ignored person."""
    if not _SAFE_ID.fullmatch(person_id):
        raise HTTPException(404, 'Person not found')
    requested_name = payload.name.strip() if payload.name is not None else None
    if payload.name is not None and not requested_name:
        raise HTTPException(422, 'Enter a name')
    with identity_service.lock, SessionLocal() as db:
        person = db.get(PersonDB, person_id)
        if not person:
            raise HTTPException(404, 'Person not found')
        renamed = False
        if requested_name and requested_name != person.name:
            duplicate = find_duplicate_name(db, requested_name, exclude_id=person_id)
            if duplicate is not None:
                raise HTTPException(409, detail={
                    'message': f'"{requested_name}" is already used by another profile; '
                               'merge the two profiles instead',
                    'duplicate_person_id': duplicate.id,
                    'duplicate_name': duplicate.name})
            was_anonymous = not person.name
            person.name = requested_name
            if was_anonymous:
                person.ignored = False
                person.suppress_alerts = False
            values = {'person_name': requested_name}
            if was_anonymous:
                values['identity_status'] = 'known'
            db.query(EventDB).filter_by(subject_id=person_id).update(
                values, synchronize_session=False)
            renamed = True
        if payload.suppress_alerts is not None:
            person.suppress_alerts = bool(payload.suppress_alerts)
        if payload.watchlist is not None:
            person.watchlist = bool(payload.watchlist)
        if payload.ignored is not None:
            person.ignored = bool(payload.ignored)
            if person.ignored:
                person.suppress_alerts = True
        db.commit()
        result = {'id': person.id, 'name': person.name,
                  'ignored': bool(person.ignored),
                  'suppress_alerts': bool(person.suppress_alerts),
                  'watchlist': bool(getattr(person, 'watchlist', False)),
                  'renamed': renamed}
    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.update', target=person_id,
          details={'name': result['name'], 'renamed': renamed,
                   'ignored': result['ignored'],
                   'suppress_alerts': result['suppress_alerts']})
    return result


def _remove_person_thumbnails(person_id):
    faces_dir = _get_faces_dir()
    for relative in (f'{person_id}.jpg', f'aligned/{person_id}.jpg',
                     f'crops/{person_id}.jpg'):
        try:
            path = faces_dir / relative
            if path.is_file():
                path.unlink()
        except OSError:
            pass


@router.post('/persons/{person_id}/merge')
def merge_people(person_id: str, payload: PersonMergeRequest, request: Request):
    """Combine duplicate named profiles; references can then be pruned individually."""
    if not _SAFE_ID.fullmatch(person_id):
        raise HTTPException(404, 'Person not found')
    source_ids = [value for value in _valid_subject_ids(payload.source_ids)
                  if value != person_id]
    if not source_ids:
        raise HTTPException(422, 'Choose at least one other profile to merge')
    with identity_service.lock, SessionLocal() as db:
        target = db.get(PersonDB, person_id)
        if not target:
            raise HTTPException(404, 'Person not found')
        if not target.name:
            raise HTTPException(422, 'Name this profile before merging')
        sources = []
        for chunk in _chunks(source_ids):
            sources.extend(db.query(PersonDB).filter(PersonDB.id.in_(chunk)).all())
        if not sources:
            raise HTTPException(404, 'Merge profiles not found')
        total_refs = db.query(FaceVectorDB).filter_by(person_id=person_id).count()
        for source in sources:
            total_refs += db.query(FaceVectorDB).filter_by(person_id=source.id).count()
        if total_refs > 50:
            raise HTTPException(
                409, f'Combined face references ({total_refs}) exceed 50; '
                     'delete poor references before merging')
        faces_dir = _get_faces_dir()
        has_thumbnail = any((faces_dir / relative).is_file() for relative in (
            f'{person_id}.jpg', f'aligned/{person_id}.jpg', f'crops/{person_id}.jpg'))
        events = 0
        for source in sources:
            if not has_thumbnail:
                for relative in (f'aligned/{source.id}.jpg', f'{source.id}.jpg',
                                 f'crops/{source.id}.jpg'):
                    candidate = faces_dir / relative
                    if candidate.is_file():
                        destination = faces_dir / relative.replace(
                            source.id, person_id, 1)
                        try:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            candidate.replace(destination)
                            has_thumbnail = True
                        except OSError:
                            pass
                        break
            db.query(FaceVectorDB).filter_by(person_id=source.id).update(
                {'person_id': person_id}, synchronize_session=False)
            db.query(AppearanceProfileDB).filter_by(person_id=source.id).update(
                {'person_id': person_id}, synchronize_session=False)
            events += db.query(EventDB).filter_by(subject_id=source.id).update({
                'subject_id': person_id, 'person_name': target.name,
                'identity_status': 'known'}, synchronize_session=False)
            _merge_cooldown(db, source.id, person_id)
            _remove_person_thumbnails(source.id)
            db.delete(source)
        db.commit()
        result = {'id': person_id, 'name': target.name,
                  'merged': len(sources), 'references': total_refs,
                  'events': events}
    identity_service._loaded_at = 0
    body_identity_service._loaded_at = 0.0
    audit(request, 'person.merge', target=person_id,
          details={'source_ids': source_ids[:100], 'merged': result['merged'],
                   'references': result['references'], 'events': result['events']})
    return result

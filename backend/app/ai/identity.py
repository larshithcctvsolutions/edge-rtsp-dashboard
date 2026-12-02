"""Local face embeddings. Never substitute clothing similarity for a person's identity."""
import json
import math
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from app.core.config import PROJECT_ROOT, settings
from app.storage.database import (
    AppearanceProfileDB, EventDB, FaceVectorDB, PersonCooldownDB, PersonDB,
    SessionLocal,
)

# Per-camera rate limit for anonymous face enrollment.
# Prevents busy scenes from flooding the DB with thousands of unknown-person rows.
_ANON_ENROLL_COOLDOWN = 3.0   # seconds between anonymous enrollments per camera
_anon_enroll_last: dict = {}   # camera_id -> last_enrolled_at (monotonic)
_anon_enroll_lock = threading.Lock()

# Reuse the most recent anonymous id only on genuine face similarity
# (0.46 avoids merging unrelated visitors while linking repeat sightings).
_ANON_MATCH_SIM = 0.46
_ANON_MATCH_TTL = 600.0
_anon_recent: dict = {}        # camera_id -> (monotonic, subject_id, list_of_vectors)

# Anonymous ids that never produced an event or a stored face photo are only
# short-lived tracking artefacts. Removing them keeps the review queue and the
# anonymous gallery free of blank profiles that an operator cannot act on.
_UNLINKED_ANON_GRACE = 24 * 3600

# A named profile can collect faces from several enrollments and from cluster
# merges. References that disagree with the profile's core cluster are usually
# extreme side profiles, blurry crops, or wrong-person merges; keep them out of matching.
_REF_TRUST_SIM = 0.38

# Head-zone association: a face can only belong to a track when it sits near
# the top-centre of that track's body box. Without this, an adjacent person's
# face inside a padded crop labels the wrong track.
# Bounds are relative to the body box (not the padded crop). A little outside
# the left/right edge is allowed because detector boxes lag a turning person.
_HEAD_X_MIN, _HEAD_X_MAX = -0.25, 1.15
_HEAD_Y_MIN, _HEAD_Y_MAX = -0.15, 0.45


def normalise_vector(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0:
        return None
    return vector / norm


class DuplicateNameError(ValueError):
    """A name is already used by another profile; callers can offer a merge."""

    def __init__(self, person_id, name):
        super().__init__(
            f'"{name}" is already registered; add this face to that person '
            'or choose another name')
        self.person_id = person_id
        self.name = name


def find_duplicate_name(db, name, exclude_id=None):
    """Case-insensitive named-profile lookup, safe for non-ASCII names."""
    key = (name or '').strip().casefold()
    if not key:
        return None
    for candidate in db.query(PersonDB).filter(PersonDB.name.isnot(None)).all():
        if candidate.id != exclude_id and candidate.name.strip().casefold() == key:
            return candidate
    return None


def trusted_references(vectors):
    """Return a keep-mask retaining only references coherent with the core profile cluster."""
    if len(vectors) < 3:
        return [True] * len(vectors)
    matrix = np.stack(vectors)
    similarities = matrix @ matrix.T
    np.fill_diagonal(similarities, -1.0)
    n = len(vectors)
    neighbours = (similarities >= _REF_TRUST_SIM).sum(axis=1)
    medians = np.array([
        float(np.median(np.delete(similarities[i], i))) for i in range(n)
    ])
    pivot = max(range(n), key=lambda i: (int(neighbours[i]), float(medians[i])))
    if neighbours[pivot] == 0:
        # No coherent pair exists yet; keep all rather than hiding a brand-new profile.
        return [True] * len(vectors)
    core_indices = [
        i for i in range(n) if i == pivot or similarities[pivot, i] >= _REF_TRUST_SIM
    ]
    core_centroid = normalise_vector(matrix[core_indices].mean(axis=0))
    return [
        i == pivot
        or similarities[pivot, i] >= _REF_TRUST_SIM
        or (core_centroid is not None and float(matrix[i] @ core_centroid) >= 0.44)
        for i in range(n)
    ]


def _face_box_in_zone(box, near_box, zone='head'):
    """True when a face box plausibly belongs to the person's body box."""
    if box is None or near_box is None:
        return False
    x, y, w, h = (float(value) for value in near_box)
    fx, fy, fw, fh = (float(value) for value in box[:4])
    if w <= 1 or h <= 1:
        return False
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    if zone == 'head':
        return (x + _HEAD_X_MIN * w <= cx <= x + _HEAD_X_MAX * w
                and y + _HEAD_Y_MIN * h <= cy <= y + _HEAD_Y_MAX * h
                and fw <= max(w * 1.15, 24.0))
    return (x - 0.5 * w <= cx <= x + 1.5 * w
            and y - 0.7 * h <= cy <= y + 1.2 * h)


def _zone_distance(box, near_box):
    x, y, w, h = (float(value) for value in near_box)
    fx, fy, fw, fh = (float(value) for value in box[:4])
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    dx = (cx - (x + 0.5 * w)) / max(w, 1.0)
    dy = (cy - (y + 0.14 * h)) / max(h, 1.0)
    return dx * dx + dy * dy


class IdentityService:
    def __init__(self):
        self.lock = threading.RLock()
        self.detector = self.recognizer = None
        self.error = 'Face models not installed. Run scripts/install_face_models.py.'
        # 0.48 is validated on this site's profile views. The old 0.55 rejected
        # visible known faces; head association and reference
        # trust keep the lower threshold safe.
        self.threshold = float(settings.events.face_match_threshold)
        self.margin = float(settings.events.face_match_margin)
        self._gallery = []
        self._loaded_at = 0
        self._pruned_at = 0

    def status(self):
        self._load()
        return {'available': self.recognizer is not None, 'error': self.error,
                'threshold': self.threshold, 'margin': self.margin,
                'provider': 'OpenCV YuNet + SFace',
                'cooldown_scope': 'all_cameras', 'gallery_persons': len({g[0] for g in self._gallery})}

    def _load(self):
        with self.lock:
            if self.recognizer is not None:
                return
            folder = PROJECT_ROOT / 'weights' / 'face-detection'
            if not folder.exists():
                folder = PROJECT_ROOT / 'weights' / 'face'
            if not all((folder / f).is_file() for f in ('yunet.onnx', 'sface.onnx')):
                return
            try:
                self.detector = cv2.FaceDetectorYN.create(str(folder / 'yunet.onnx'), '', (320, 320), 0.55, 0.3)
                self.recognizer = cv2.FaceRecognizerSF.create(str(folder / 'sface.onnx'), '')
                self.error = None
            except Exception as exc:
                self.error = str(exc)

    def embedding_with_face(self, image):
        """Return (normalized embedding, aligned face crop) for the largest face."""
        vector, aligned, _ = self.embedding_with_face_box(image)
        return vector, aligned

    def _detect_candidates(self, image, max_side=640):
        """Detect, align and embed every usable face in input coordinates."""
        if image is None or min(image.shape[:2]) < 32:
            raise ValueError('Face image is too small; use a clear, closer view')
        scale = min(1.0, max_side / max(image.shape[:2]))
        original = image
        image = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return []
        candidates = []
        for face in faces:
            # Detect on a small image for speed, but align on native pixels:
            # upscaling a 25 px detection crop loses the detail SFace needs.
            native_face = np.array(face, dtype=np.float32, copy=True)
            if scale < 1:
                native_face[:14] /= scale
            if min(native_face[2:4]) < 32:
                continue
            det_score = float(face[14]) if len(face) > 14 else 0.5
            if det_score < 0.62:
                continue
            # Eye-span normalized by face width + facial vertical landmark order:
            # rejects extreme 90-deg side profiles, dark hair clumps, ears, and clothing folds.
            if len(native_face) >= 8 and (native_face[4] != 0.0 or native_face[6] != 0.0):
                eye_dx = abs(float(native_face[6]) - float(native_face[4]))
                eye_span = math.hypot(
                    float(native_face[6]) - float(native_face[4]),
                    float(native_face[7]) - float(native_face[5]),
                )
                if eye_dx < 4.5 or (eye_span / max(1.0, float(native_face[2]))) < 0.22:
                    continue
                if len(native_face) >= 14 and (native_face[9] > 0.0 or native_face[11] > 0.0):
                    eye_mid_y = (float(native_face[5]) + float(native_face[7])) / 2.0
                    mouth_mid_y = (float(native_face[11]) + float(native_face[13])) / 2.0
                    if float(native_face[9]) < eye_mid_y - 2.0 or mouth_mid_y <= float(native_face[9]) - 1.0:
                        continue
            aligned = self.recognizer.alignCrop(original, native_face)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            # Filter blurry, pitch-dark, or washed-out crops so embeddings stay distinct
            if cv2.Laplacian(gray, cv2.CV_64F).var() < 45.0:
                continue
            mean_b = float(gray.mean())
            if float(gray.std()) < 20.0 or mean_b < 20.0 or mean_b > 240.0:
                continue
            vector = self.recognizer.feature(aligned).flatten().astype(np.float32)
            vector = normalise_vector(vector)
            if vector is None:
                continue
            box = [float(value) for value in native_face[:4]]
            candidates.append({
                'vector': vector,
                'aligned': aligned,
                'box': box,
                'score': det_score,
                'center': (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0),
            })
        candidates.sort(key=lambda item: (round(item['center'][0]), round(item['center'][1])))
        return candidates

    def detect_faces(self, image, max_side=1280, limit=12):
        """Return usable faces ordered left-to-right, for explicit registration."""
        with self.lock:
            self._load()
            if self.recognizer is None:
                raise ValueError(self.error)
            return self._detect_candidates(image, max_side=max_side)[:limit]

    @staticmethod
    def pick_face_index(candidates, near_box, zone='head'):
        """Index of the face that belongs to a person box, or None."""
        matches = [(index, candidate) for index, candidate in enumerate(candidates)
                   if _face_box_in_zone(candidate['box'], near_box, zone)]
        if not matches:
            return None
        return min(matches, key=lambda item: _zone_distance(item[1]['box'], near_box))[0]

    def embedding_details(self, image, max_side=640, near_box=None, face_zone='body'):
        """Return vector, aligned face, face box and face detection score."""
        with self.lock:
            self._load()
            if self.recognizer is None:
                raise ValueError(self.error)
            candidates = self._detect_candidates(image, max_side=max_side)
            if not candidates:
                raise ValueError('No face detected in crop')
            if near_box is not None:
                index = self.pick_face_index(candidates, near_box, zone=face_zone)
                if index is None:
                    raise ValueError('No face near this person')
                chosen = candidates[index]
            else:
                chosen = max(candidates, key=lambda item: item['box'][2] * item['box'][3])
            return chosen['vector'], chosen['aligned'], chosen['box'], float(chosen.get('score', 0.5))

    def embedding_with_face_box(self, image, max_side=640, near_box=None, face_zone='body'):
        """Like embedding_with_face, plus the face box in the input coordinates.

        With ``near_box`` only a face that plausibly belongs to that person is
        accepted. Use ``face_zone='head'`` for live tracks and event enrollment;
        the wider ``'body'`` zone is only for full-frame edge-clipped retries.
        """
        vector, aligned, box, _ = self.embedding_details(
            image, max_side=max_side, near_box=near_box, face_zone=face_zone
        )
        return vector, aligned, box

    def embedding(self, image):
        vector, _ = self.embedding_with_face(image)
        return vector

    @staticmethod
    def _faces_dir() -> Path:
        folder = Path(settings.storage.snapshot_directory).parent / 'faces'
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _save_aligned_face(self, person_id, face, overwrite=False):
        """Cache the aligned face used for review thumbnails (never a clipped body box)."""
        if face is None or getattr(face, 'size', 0) == 0:
            return None
        try:
            folder = self._faces_dir() / 'aligned'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{person_id}.jpg'
            if path.is_file() and not overwrite:
                return path
            if cv2.imwrite(str(path), face, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                # A padded body-crop fallback is no longer needed once a real
                # aligned face is available for this person.
                try:
                    stale_crop = self._faces_dir() / 'crops' / f'{person_id}.jpg'
                    if stale_crop.is_file():
                        stale_crop.unlink()
                except OSError:
                    pass
                return path
        except (OSError, cv2.error):
            pass
        return None

    def _save_review_face(self, person_id, image, face_box=None, overwrite=False):
        """Save a larger, native-resolution face view for human review.

        SFace aligns to 112x112, which is too small to recognise a distant
        visitor in the review grid. This keeps a padded crop from the original
        pixels (up to 512 px) alongside the biometric thumbnail.
        """
        if image is None or getattr(image, 'size', 0) == 0:
            return None
        try:
            height, width = image.shape[:2]
            crop = image
            if face_box is not None and len(face_box) >= 4:
                x, y, w, h = (float(value) for value in face_box[:4])
                if w >= 8 and h >= 8:
                    side = max(w, h) * 2.8
                    cx, cy = x + w / 2.0, y + h / 2.0
                    x1 = int(max(0, cx - side / 2.0))
                    y1 = int(max(0, cy - side / 2.0))
                    x2 = int(min(width, cx + side / 2.0))
                    y2 = int(min(height, cy + side / 2.0))
                    if x2 - x1 >= 16 and y2 - y1 >= 16:
                        crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                return None
            longest = max(crop.shape[:2])
            if longest > 512:
                scale = 512.0 / longest
                crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_AREA)
            elif longest < 200:
                scale = min(3.0, 200.0 / max(1, longest))
                crop = cv2.resize(crop, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
            folder = self._faces_dir() / 'review'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{person_id}.jpg'
            if path.is_file() and not overwrite:
                return path
            if cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                return path
        except (OSError, cv2.error, TypeError, ValueError):
            pass
        return None

    def _save_reference_face(self, vector_id, face):
        if face is None or getattr(face, 'size', 0) == 0:
            return None
        try:
            faces_dir = self._faces_dir()
            (faces_dir / 'refs').mkdir(parents=True, exist_ok=True)
            relative = f'refs/{vector_id}.jpg'
            if cv2.imwrite(str(faces_dir / relative), face, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                return relative
        except (OSError, cv2.error):
            pass
        return None

    @staticmethod
    def _delete_identity_artifacts(db, person_ids):
        if not person_ids:
            return
        reference_photos = []
        for chunk in range(0, len(person_ids), 900):
            rows = db.query(FaceVectorDB.photo_path).filter(
                FaceVectorDB.person_id.in_(person_ids[chunk:chunk + 900]),
                FaceVectorDB.photo_path.isnot(None)).all()
            reference_photos.extend(row[0] for row in rows if row[0])
        db.query(FaceVectorDB).filter(FaceVectorDB.person_id.in_(person_ids)).delete(synchronize_session=False)
        db.query(AppearanceProfileDB).filter(AppearanceProfileDB.person_id.in_(person_ids)).delete(synchronize_session=False)
        db.query(PersonCooldownDB).filter(PersonCooldownDB.subject_id.in_(person_ids)).delete(synchronize_session=False)
        faces_dir = Path(settings.storage.snapshot_directory).parent / 'faces'
        root = faces_dir.resolve()
        for pid in person_ids:
            for relative in (f'{pid}.jpg', f'aligned/{pid}.jpg', f'crops/{pid}.jpg',
                             f'review/{pid}.jpg'):
                try:
                    photo = (faces_dir / relative).resolve()
                    if photo.is_relative_to(root) and photo.is_file():
                        photo.unlink()
                except (OSError, ValueError):
                    pass
        for relative in reference_photos:
            try:
                photo = (faces_dir / relative).resolve()
                if photo.is_relative_to(root) and photo.is_file():
                    photo.unlink()
            except (OSError, ValueError):
                pass

    @classmethod
    def _delete_people(cls, db, person_ids):
        for start in range(0, len(person_ids), 900):
            chunk = person_ids[start:start + 900]
            cls._delete_identity_artifacts(db, chunk)
            db.query(PersonDB).filter(PersonDB.id.in_(chunk)).delete(synchronize_session=False)

    def _refresh(self, db):
        now_mono = time.monotonic()
        if self._loaded_at and now_mono - self._loaded_at < 5:
            return
        now = time.time()
        anonymous_cutoff = now - settings.events.anonymous_identity_retention_hours * 3600
        ignored_cutoff = now - settings.events.ignored_identity_retention_days * 86400
        # 0 is the "never pruned" sentinel. Subtracting it directly would skip
        # the first prune for an hour after boot on a fresh device.
        if not self._pruned_at or now_mono - self._pruned_at > 3600:
            # Anonymous visitors expire on a long review clock; ignored visitors
            # keep their id long enough for an operator to undo the flag. A hard
            # record cap keeps SD-card usage bounded on an unattended device.
            candidates = db.query(PersonDB).filter(
                PersonDB.name.is_(None), PersonDB.last_seen < anonymous_cutoff).all()
            expired = [p.id for p in candidates if not p.ignored or p.last_seen < ignored_cutoff]
            unlinked_cutoff = now - _UNLINKED_ANON_GRACE
            linked_events = db.query(EventDB.subject_id).filter(EventDB.subject_id.isnot(None))
            photographed = db.query(FaceVectorDB.person_id).filter(
                FaceVectorDB.photo_path.isnot(None), FaceVectorDB.photo_path != '')
            expired.extend(row[0] for row in (
                db.query(PersonDB.id)
                .filter(PersonDB.name.is_(None),
                        PersonDB.last_seen < unlinked_cutoff,
                        ~PersonDB.id.in_(linked_events),
                        ~PersonDB.id.in_(photographed))
                .limit(1000)
                .all()))
            if expired:
                self._delete_people(db, list(dict.fromkeys(expired)))
            max_records = max(100, int(settings.events.anonymous_identity_max_records))
            anonymous = (db.query(PersonDB.id)
                         .filter(PersonDB.name.is_(None))
                         .order_by(PersonDB.last_seen.desc())
                         .all())
            if len(anonymous) > max_records:
                expired_set = set(expired)
                excess = [row[0] for row in anonymous[max_records:]
                          if row[0] not in expired_set]
                if excess:
                    self._delete_people(db, excess)
            db.commit()
            self._pruned_at = time.monotonic()
        rows = db.query(FaceVectorDB, PersonDB).join(PersonDB, PersonDB.id == FaceVectorDB.person_id).filter(
            (PersonDB.name.isnot(None)) | (PersonDB.last_seen >= anonymous_cutoff)
            | (PersonDB.ignored.is_(True))).all()
        by_person = {}
        for vector_row, person in rows:
            try:
                vector = normalise_vector(np.asarray(json.loads(vector_row.vector), dtype=np.float32))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if vector is None:
                continue
            by_person.setdefault(person.id, {'person': person, 'refs': []})['refs'].append(vector)
        gallery = []
        for entry in by_person.values():
            person, vectors = entry['person'], entry['refs']
            trusted = trusted_references(vectors)
            for vector, is_trusted in zip(vectors, trusted):
                gallery.append((person.id, person.name, bool(person.ignored),
                                bool(person.suppress_alerts), bool(getattr(person, 'watchlist', False)),
                                vector, is_trusted))
        self._gallery = gallery
        self._loaded_at = time.monotonic()

    def _score_gallery(self, vector):
        """Return the best named and anonymous matches for a normalised vector.

        A named profile always outranks an anonymous holding slot. Before this,
        an anonymous face that scored a few thousandths higher hid a known
        person and produced the wrong-name / "visible but not known" reports.
        Evaluate the ambiguity margin across profile IDs. Display names are
        not unique and must never hide a competing identity.
        """
        named_groups, anonymous = {}, {}
        for pid, name, ignored, suppress_alerts, watchlist, ref, trusted in self._gallery:
            if not trusted or ref.size != vector.size:
                continue
            score = float(vector @ ref)
            if name:
                grp = named_groups.setdefault(pid, {
                    'meta': {'subject_id': pid, 'person_name': name,
                             'ignored': ignored, 'suppress_alerts': suppress_alerts,
                             'watchlist': watchlist},
                    'scores': [],
                    'refs': [],
                })
                grp['scores'].append(score)
                grp['refs'].append(ref)
            else:
                current = anonymous.get(pid)
                if current is None or score > current['identity_confidence']:
                    anonymous[pid] = {'subject_id': pid, 'person_name': None,
                                      'ignored': ignored, 'suppress_alerts': suppress_alerts,
                                      'watchlist': watchlist,
                                      'identity_confidence': score}

        named_candidates = []
        for grp in named_groups.values():
            scores_desc = sorted(grp['scores'], reverse=True)
            best_sim = scores_desc[0]
            if len(scores_desc) >= 3:
                second_sim = scores_desc[1]
                centroid = normalise_vector(np.mean(grp['refs'], axis=0))
                centroid_sim = float(vector @ centroid) if centroid is not None else best_sim
                # Require multi-reference consensus unless a clear ultra-high frontal hit occurs
                if best_sim < 0.78 and second_sim < 0.42 and centroid_sim < 0.36:
                    continue
            named_candidates.append({**grp['meta'], 'identity_confidence': best_sim})

        named = sorted(named_candidates, key=lambda item: item['identity_confidence'],
                       reverse=True)
        best_named = None
        min_named = max(self.threshold, 0.54)
        if named and named[0]['identity_confidence'] >= min_named:
            runner_up = named[1]['identity_confidence'] if len(named) > 1 else -1.0
            if named[0]['identity_confidence'] - runner_up >= self.margin:
                best_named = named[0]
        best_anonymous = max(anonymous.values(),
                             key=lambda item: item['identity_confidence'], default=None)
        anon_threshold = max(0.46, min(self.threshold, 0.48))
        if (best_anonymous is not None
                and best_anonymous['identity_confidence'] < anon_threshold):
            best_anonymous = None
        return best_named, best_anonymous

    @staticmethod
    def _match_payload(candidate, known, is_new=False):
        payload = {'subject_id': candidate['subject_id'],
                   'person_name': candidate['person_name'],
                   'identity_status': 'known' if known else 'unknown',
                   'identity_method': 'face',
                   'identity_confidence': candidate['identity_confidence'],
                   'ignored': candidate['ignored'],
                   'suppress_alerts': candidate['suppress_alerts'],
                   'watchlist': candidate.get('watchlist', False),
                   'is_new': is_new}
        if 'face_score' in candidate:
            payload['face_score'] = candidate['face_score']
        if 'face_box' in candidate:
            payload['face_box'] = candidate['face_box']
        return payload

    def identify(self, image, camera_id, near_box=None, face_zone='head'):
        try:
            vector, aligned_face, face_box, face_score = self.embedding_details(
                image, near_box=near_box, face_zone=face_zone,
            )
        except ValueError as exc:
            return {'identity_status': 'unverified', 'identity_reason': str(exc)}
        with self.lock, SessionLocal() as db:
            self._refresh(db)
            best_named, best_anonymous = self._score_gallery(vector)
            if best_named is not None:
                pid = best_named['subject_id']
                person = db.get(PersonDB, pid)
                if person is not None:
                    person.last_seen = time.time()
                db.commit()
                self._save_aligned_face(pid, aligned_face)
                self._save_review_face(pid, image, face_box)
                best_named['face_score'] = face_score
                best_named['face_box'] = face_box
                return self._match_payload(best_named, known=True)
            if best_anonymous is not None:
                self._stamp_last_seen(db, best_anonymous['subject_id'])
                self._save_aligned_face(best_anonymous['subject_id'], aligned_face)
                self._save_review_face(best_anonymous['subject_id'], image, face_box)
                best_anonymous['face_score'] = face_score
                best_anonymous['face_box'] = face_box
                return self._match_payload(best_anonymous, known=False)
            # An ambiguous face must not inherit another person's cooldown.
            now_m = time.monotonic()
            with _anon_enroll_lock:
                cached = _anon_recent.get(camera_id)
                if cached and now_m - cached[0] < _ANON_MATCH_TTL:
                    cached_vecs = cached[2] if isinstance(cached[2], list) else [cached[2]]
                    sims = [float(vector @ v) for v in cached_vecs]
                    if max(sims) >= _ANON_MATCH_SIM:
                        if len(cached_vecs) < 5 and max(sims) < 0.85:
                            cached_vecs.append(vector)
                        _anon_recent[camera_id] = (now_m, cached[1], cached_vecs)
                        self._save_aligned_face(cached[1], aligned_face)
                        self._save_review_face(cached[1], image, face_box)
                        return {'subject_id': cached[1], 'person_name': None,
                                'identity_status': 'unknown', 'identity_method': 'face',
                                'identity_confidence': None,
                                'face_score': face_score, 'face_box': face_box,
                                'ignored': False, 'suppress_alerts': False, 'watchlist': False,
                                'is_new': False}
                # Rate-limit anonymous enrollments per camera to avoid DB row explosion
                # in busy scenes (e.g. retail checkout with dozens of faces/minute).
                last = _anon_enroll_last.get(camera_id, 0)
                if now_m - last < _ANON_ENROLL_COOLDOWN:
                    # Too soon — return unverified rather than creating a new DB row
                    return {'identity_status': 'unverified', 'identity_method': 'face',
                            'face_score': face_score, 'face_box': face_box,
                            'identity_reason': 'Anonymous enrollment rate limit'}
                _anon_enroll_last[camera_id] = now_m
            pid = uuid.uuid4().hex
            vector_id = uuid.uuid4().hex
            now = time.time()
            photo_path = self._save_reference_face(vector_id, aligned_face)
            self._save_aligned_face(pid, aligned_face, overwrite=True)
            self._save_review_face(pid, image, face_box, overwrite=True)
            db.add(PersonDB(id=pid, name=None, created_at=now, last_seen=now))
            db.add(FaceVectorDB(id=vector_id, person_id=pid, vector=json.dumps(vector.tolist()),
                                camera_id=camera_id, created_at=now, photo_path=photo_path))
            db.commit()
            self._loaded_at = 0
            with _anon_enroll_lock:
                _anon_recent[camera_id] = (now_m, pid, [vector])
            return {'subject_id': pid, 'person_name': None,
                    'identity_status': 'unknown', 'identity_method': 'face',
                    'identity_confidence': None,
                    'face_score': face_score, 'face_box': face_box,
                    'ignored': False, 'suppress_alerts': False, 'watchlist': False, 'is_new': True}

    @staticmethod
    def _stamp_last_seen(db, person_id):
        person = db.get(PersonDB, person_id)
        if person is not None:
            person.last_seen = time.time()
            db.commit()

    def match_event_face(self, vector, camera_id=None, face=None, event_id=None,
                         create_missing=True, review_image=None, review_box=None):
        """Match a vector extracted from a saved snapshot, or create an anonymous record.

        Used by the event-snapshot backfill, where the live track may have missed
        the face (for example while a person entered from the top frame edge).
        With ``create_missing=False`` this only performs the gallery lookup. A
        caller must not fall back to body appearance when a readable face exists.
        ``review_image``/``review_box`` keep a native-resolution crop for review.
        """
        vector = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            return None
        vector = vector / norm
        with self.lock, SessionLocal() as db:
            self._refresh(db)
            best_named, best_anonymous = self._score_gallery(vector)
            best = best_named or best_anonymous
            if best is not None:
                self._stamp_last_seen(db, best['subject_id'])
                self._save_aligned_face(best['subject_id'], face)
                self._save_review_face(best['subject_id'], review_image, review_box)
                payload = self._match_payload(best, known=best_named is not None)
                payload['identity_confidence'] = round(best['identity_confidence'], 4)
                return payload
            if not create_missing:
                return None
            # No confident match: keep the face for review instead of dropping it.
            pid = uuid.uuid4().hex
            vector_id = uuid.uuid4().hex
            now = time.time()
            photo_path = self._save_reference_face(vector_id, face)
            self._save_aligned_face(pid, face, overwrite=True)
            self._save_review_face(pid, review_image, review_box, overwrite=True)
            db.add(PersonDB(id=pid, name=None, created_at=now, last_seen=now))
            db.add(FaceVectorDB(id=vector_id, person_id=pid, vector=json.dumps(vector.tolist()),
                                camera_id=camera_id, created_at=now, event_id=event_id,
                                photo_path=photo_path))
            db.commit()
            self._loaded_at = 0
            return {'subject_id': pid, 'person_name': None,
                    'identity_status': 'unknown', 'identity_method': 'face',
                    'identity_confidence': None,
                    'ignored': False, 'suppress_alerts': False, 'watchlist': False, 'is_new': True}

    def enroll(self, vector, name=None, person_id=None, camera_id=None,
               face=None, event_id=None, merge_existing=False):
        with self.lock, SessionLocal() as db:
            now = time.time()
            person = db.get(PersonDB, person_id) if person_id else None
            if person_id and person is None:
                raise ValueError('Person not found')
            requested_name = name.strip() if name and name.strip() else None
            if person is None:
                if not requested_name:
                    raise ValueError('Enter a name')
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
                # Keep historical event labels in step with the renamed profile.
                db.query(EventDB).filter_by(subject_id=person.id).update(
                    {'person_name': requested_name}, synchronize_session=False)
            if not person.name:
                raise ValueError('Enter a name for this person')
            if db.query(FaceVectorDB).filter_by(person_id=person.id).count() >= 50:
                raise ValueError('Maximum 50 reference faces per person; remove poor references first')
            vector_id = uuid.uuid4().hex
            photo_path = self._save_reference_face(vector_id, face)
            self._save_aligned_face(person.id, face)
            db.add(FaceVectorDB(id=vector_id, person_id=person.id,
                                vector=json.dumps(vector.tolist()),
                                camera_id=camera_id, created_at=now,
                                event_id=event_id, photo_path=photo_path))
            db.commit()
            self._loaded_at = 0
            return {'id': person.id, 'name': person.name,
                    'reference_id': vector_id, 'photo_path': photo_path}

identity_service = IdentityService()

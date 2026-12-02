"""Opt-in door state classification for a calibrated, fixed camera view."""

from pathlib import Path
import os
import tempfile
from threading import Lock

import cv2
import numpy as np

from app.core.config import DATA_DIR


STATES = ("closed", "open")
SAMPLE_SECONDS = 0.2
MAX_SAMPLE_GAP_SECONDS = 2.25
REBASELINE_SECONDS = 30.0
FEATURE_SHAPE = (32, 24, 3)
_capture_lock = Lock()


def _region_key(camera_id, kind):
    return camera_id if kind == "door" else f"{camera_id}.{kind}"


def calibration_path(camera_id, kind="door"):
    return Path(DATA_DIR) / "door-state" / f"{_region_key(camera_id, kind)}.npz"


def door_crop(frame, roi):
    height, width = frame.shape[:2]
    left, top, right, bottom = roi
    x, y, x2, y2 = round(left * width), round(top * height), round(right * width), round(bottom * height)
    return frame[y:y2, x:x2], [x, y, x2 - x, y2 - y]


def door_features(crop, roi=None, polygon=None):
    if min(crop.shape[:2]) < 12:
        return None
    mask = None
    if polygon:
        height, width = crop.shape[:2]
        left, top, right, bottom = roi
        points = np.array([((x - left) / (right - left) * (width - 1),
                            (y - top) / (bottom - top) * (height - 1))
                           for x, y in polygon]).round().astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 1)
        crop = np.where(mask[:, :, None], crop, 0)
    small = cv2.resize(crop, (FEATURE_SHAPE[1], FEATURE_SHAPE[0]), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) / 255
    if mask is None:
        lab[:, :, 0] -= np.median(lab[:, :, 0])
    else:
        inside = cv2.resize(mask, (FEATURE_SHAPE[1], FEATURE_SHAPE[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        if not inside.any():
            return None
        lab[:, :, 0] -= np.median(lab[:, :, 0][inside])
        lab[~inside] = 0
    return lab


def calibration_matches(saved, roi, polygon):
    return tuple(saved["roi"]) == tuple(roi) and np.array_equal(
        saved.get("polygon", []), polygon or [])


def save_door_reference(camera_id, roi, state, image, kind="door", polygon=None):
    features = door_features(door_crop(image, roi)[0], roi, polygon)
    if features is None:
        raise ValueError("The door region is too small in the current frame")
    path = calibration_path(camera_id, kind)
    pending = path.with_suffix(".pending.npz")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _capture_lock:
        references = {}
        try:
            with np.load(pending, allow_pickle=False) as saved:
                if calibration_matches(saved, roi, polygon):
                    references = {label: saved[label] for label in STATES if label in saved}
        except (OSError, ValueError, KeyError):
            pass
        references[state] = features[None]
        complete = all(label in references for label in STATES)
        if complete and np.abs(references["open"] - references["closed"]).mean() < 0.025:
            raise ValueError("Open and closed references look too similar. Reposition the door and capture again.")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(handle, roi=roi, polygon=polygon or [], **references)
            os.replace(temporary, path if complete else pending)
            if complete:
                pending.unlink(missing_ok=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {"saved": state, "complete": complete}


def classify_door(features, references):
    distances = []
    for state in STATES:
        errors = np.abs(references[state] - features).mean(axis=(1, 2, 3))
        distances.append(float(errors.min()))
    winner = int(np.argmin(distances))
    distance, other = distances[winner], distances[1 - winner]
    # A partially open door can resemble both templates. Estimate progress
    # along the closed-to-open appearance change and reject unrelated motion.
    closed = references["closed"][0]
    open_ref = min(references["open"], key=lambda ref: np.abs(ref - features).mean())
    change = open_ref - closed
    magnitude = float(np.sum(change * change))
    if magnitude > 0:
        progress = float(np.sum((features - closed) * change) / magnitude)
        residual = float(np.abs(features - (closed + min(1.0, progress) * change)).mean())
        if 0.25 <= progress <= 1.20 and residual <= 0.015:
            return "open", round(distances[1], 4), round(distances[0], 4)
    if distance > 0.14 or other - distance < 0.025:
        return None
    return STATES[winner], round(distance, 4), round(other, 4)


class DoorStateMonitor:
    def __init__(self):
        self._cameras = {}

    def reset(self, camera_id, kind=None):
        for region in ("door", "door2", "shutter", "shutter2") if kind is None else (kind,):
            self._cameras.pop(_region_key(camera_id, region), None)

    def status(self, camera_id, now, kind="door"):
        entry = self._cameras.get(_region_key(camera_id, kind))
        if not entry:
            return {"state": "waiting"}
        if entry["refs"] is None:
            return {"state": "uncalibrated"}
        sampled_at = entry["sampled_at"]
        if now - sampled_at > MAX_SAMPLE_GAP_SECONDS:
            return {"state": "waiting"}
        stable = entry["stable"]
        return {"state": stable if stable and entry["pending"] == stable else "uncertain",
                "last_confirmed_state": stable, "last_sample_at": sampled_at}

    def doorway_may_be_open(self, camera_id, now):
        entry = self._cameras.get(_region_key(camera_id, "door"))
        return bool(entry and now - entry["sampled_at"] <= MAX_SAMPLE_GAP_SECONDS
                    and (entry["stable"] == "open" or entry["pending"] == "open"))

    def observe(self, camera_id, frame, roi, now, kind="door", polygon=None):
        path = calibration_path(camera_id, kind)
        key = _region_key(camera_id, kind)
        try:
            revision = (tuple(roi), tuple(map(tuple, polygon or [])), path.stat().st_mtime_ns)
        except OSError:
            self._cameras.pop(key, None)
            return None
        entry = self._cameras.get(key)
        if entry is None or entry["revision"] != revision:
            try:
                with np.load(path, allow_pickle=False) as calibration:
                    refs = {state: calibration[state].astype(np.float32) for state in STATES}
                    if not calibration_matches(calibration, roi, polygon) or any(
                        values.ndim != 4 or values.shape[1:] != FEATURE_SHAPE
                        or not 1 <= len(values) <= 20 or not np.isfinite(values).all()
                        for values in refs.values()
                    ):
                        raise ValueError("Invalid door references for this region")
            except (OSError, ValueError, KeyError):
                refs = None
            entry = {"revision": revision, "refs": refs, "sampled_at": -float("inf"),
                     "stable": None, "pending": None, "hits": 0}
            self._cameras[key] = entry
        elapsed = now - entry["sampled_at"]
        if entry["refs"] is None or elapsed < SAMPLE_SECONDS:
            return None
        if elapsed > MAX_SAMPLE_GAP_SECONDS:
            entry.update(pending=None, hits=0)
        if elapsed > REBASELINE_SECONDS:
            entry["stable"] = None
        entry["sampled_at"] = now
        crop, bbox = door_crop(frame, roi)
        features = door_features(crop, roi, polygon)
        observation = classify_door(features, entry["refs"]) if features is not None else None
        if observation is None:
            entry.update(pending=None, hits=0)
            return None
        state, distance, other_distance = observation
        if state != entry["pending"]:
            entry.update(pending=state, hits=0)
        entry["hits"] += 1
        if entry["hits"] < 3 or state == entry["stable"]:
            return None
        previous = entry["stable"]
        entry["stable"] = state
        if previous is None:
            return None
        return {"from_state": previous, "door_state": state, "bbox": bbox,
                "template_distance": distance, "alternative_distance": other_distance}

"""Build a local door-state calibration from labeled full-frame camera images."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ai.door_state import door_crop, door_features
from app.core.config import DATA_DIR, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera_id")
    parser.add_argument("--open", nargs="+", required=True, type=Path)
    parser.add_argument("--closed", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    camera = next((cam for cam in settings.cameras if cam.id == args.camera_id), None)
    if camera is None or camera.door_state_roi is None:
        parser.error("Set door_state_roi for the selected camera first")
    references = {}
    for state in ("open", "closed"):
        paths = getattr(args, state)
        if not 1 <= len(paths) <= 20:
            parser.error("Provide between 1 and 20 images per state")
        features = []
        for path in paths:
            frame = cv2.imread(str(path))
            value = door_features(door_crop(frame, camera.door_state_roi)[0],
                                  camera.door_state_roi, camera.door_state_polygon) if frame is not None else None
            if value is None:
                parser.error(f"Cannot read a usable door crop from {path}")
            features.append(value)
        references[state] = np.stack(features)
    folder = Path(DATA_DIR) / "door-state"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, roi=camera.door_state_roi, polygon=camera.door_state_polygon or [], **references)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, folder / f"{camera.id}.npz")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Calibrated {camera.id} using {len(references['open'])} open and {len(references['closed'])} closed examples")


if __name__ == "__main__":
    main()

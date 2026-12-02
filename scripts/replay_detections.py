"""Replay a local clip through CPU inference without creating live events."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ai.filter import DetectionFilter, enhance_night_frame, night_state
from app.ai.multi_runner import ModelRunner
from app.core.config import settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--every", type=int, default=5, help="Analyze every Nth frame")
    parser.add_argument("--no-enhance", action="store_true")
    args = parser.parse_args()
    camera = next((camera for camera in settings.cameras if camera.id == args.camera), None)
    if camera is None or args.every < 1 or not args.clip.is_file():
        parser.error("Provide a configured camera, a local clip and a positive frame interval")
    model_ids = args.model or (camera.model_ids if camera.model_ids is not None else settings.active_models)
    runners = []
    for model_id in dict.fromkeys(model_ids):
        if model_id == "door_state":
            continue
        runner = ModelRunner(model_id, force_cpu=True)
        if not runner.info.get("event_only"):
            runner.load()
            if runner._model is None:
                raise RuntimeError(f"CPU weights unavailable for {model_id}")
            runners.append(runner)

    capture = cv2.VideoCapture(str(args.clip))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    detection_filter = DetectionFilter()
    try:
        if not capture.isOpened():
            raise RuntimeError("Could not open replay clip")
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % args.every == 0:
                night = night_state(camera, frame)
                enhance = night or float(frame[::16, ::16, 1].mean()) < 65.0
                sample = enhance_night_frame(frame, clahe) if enhance and not args.no_enhance else frame
                raw = [detection for runner in runners for detection in runner.detect(sample)]
                counts = Counter(detection["model_id"] for detection in raw)
                accepted = detection_filter.filter_detections(raw, camera.id, frame.shape[:2], night)
                print(json.dumps({
                    "frame": index, "seconds": capture.get(cv2.CAP_PROP_POS_MSEC) / 1000,
                    "night": night, "candidates": counts,
                    "accepted": Counter(detection["model_id"] for detection in accepted),
                }))
            index += 1
    finally:
        capture.release()
        for runner in runners:
            runner.stop()


if __name__ == "__main__":
    main()

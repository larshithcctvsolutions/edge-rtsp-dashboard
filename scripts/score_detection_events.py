"""Score timestamped alert predictions against independently labeled footage."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def seconds(value, low, high):
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Timestamp or duration outside [{low}, {high}]")
    return value


def score(clips, tolerance):
    totals = {}
    clip_ids = set()
    for clip in clips:
        clip_id = clip["id"]
        mode = clip["mode"]
        if clip_id in clip_ids or mode not in {"day", "ir"}:
            raise ValueError("Each clip needs a unique ID and mode day or ir")
        clip_ids.add(clip_id)
        duration = seconds(clip["duration_seconds"], 0, math.inf)
        if duration == 0:
            raise ValueError("Clip duration must be positive")
        totals.setdefault(mode, Counter())["seconds"] += duration
        labels = {}
        for label in clip["labels"]:
            start = seconds(label["start"], 0, duration)
            end = seconds(label["end"], start, duration)
            labels.setdefault(label["class"].strip().lower(), []).append((start, end))
        predictions = {}
        for prediction in clip["predictions"]:
            timestamp = seconds(prediction["time"], 0, duration)
            predictions.setdefault(prediction["class"].strip().lower(), []).append(timestamp)
        for name in sorted(labels.keys() | predictions.keys()):
            unmatched = sorted(labels.get(name, []), key=lambda interval: interval[1])
            detected = sorted(predictions.get(name, []))
            tp = 0
            for timestamp in detected:
                for index, (start, end) in enumerate(unmatched):
                    if start - tolerance <= timestamp <= end + tolerance:
                        unmatched.pop(index)
                        tp += 1
                        break
            for bucket in (mode, f"{mode}/{name}", "overall"):
                counts = totals.setdefault(bucket, Counter())
                counts.update(tp=tp, fp=len(detected) - tp, fn=len(unmatched))
    totals.setdefault("overall", Counter())["seconds"] = sum(totals.get(mode, {}).get("seconds", 0) for mode in ("day", "ir"))
    results = {}
    for bucket, counts in sorted(totals.items()):
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        mode = bucket.split("/", 1)[0]
        hours = totals[mode]["seconds"] / 3600
        results[bucket] = {
            "camera_hours": hours, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_alerts_per_camera_hour": fp / hours if hours else None,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tolerance", type=float, default=1.0, help="Allowed seconds outside the labeled interval")
    args = parser.parse_args()
    try:
        clips = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(json.dumps(score(clips, seconds(args.tolerance, 0, math.inf)), indent=2))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

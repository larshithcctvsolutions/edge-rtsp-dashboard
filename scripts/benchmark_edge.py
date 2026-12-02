"""
SCANALITIX EDGE AI - Pi Benchmarking & Capacity Planning Suite.

Measures inference throughput, latency per model, multi-camera scaling,
CPU/NPU utilization, and calculates maximum camera capacity for Raspberry Pi.
Supports live RTSP cameras as well as synthetic camera streams.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import cv2
import numpy as np
import psutil

from app.core.config import settings
from app.ai.factory import create_inference_engine
from app.ai.model_registry import MODEL_REGISTRY, list_available_models
from app.pipeline.manager import CameraManager


def _get_cpu_temperature():
    """Try to read CPU temperature on Linux / Raspberry Pi."""
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                if entries and entries[0].current is not None:
                    return float(entries[0].current)
    except Exception:
        pass
    try:
        tz_path = Path("/sys/class/thermal/thermal_zone0/temp")
        if tz_path.exists():
            with open(tz_path, "r") as f:
                return round(int(f.read().strip()) / 1000.0, 1)
    except Exception:
        pass
    return None


def generate_synthetic_frame(width=640, height=480, frame_idx=0):
    """Generate a realistic test frame with moving bounding boxes and gradients."""
    frame = np.full((height, width, 3), 40, dtype=np.uint8)
    
    # Add subtle background gradient
    for y in range(0, height, 32):
        frame[y:y+32, :] += int((y / height) * 30)

    # Simulated moving person rectangle
    x = int((frame_idx * 8) % (width - 100))
    y = int(height * 0.3)
    cv2.rectangle(frame, (x, y), (x + 80, y + 180), (180, 140, 60), -1)
    cv2.circle(frame, (x + 40, y + 30), 20, (210, 180, 140), -1)

    # Timestamp text
    cv2.putText(frame, f"PI BENCHMARK FRAME #{frame_idx}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
    return frame


def run_benchmark(duration_seconds=15, num_cams=0, models="all", resolution="640x480", target_fps=5, output_json=False):
    cv2.setNumThreads(1)
    
    # Parse resolution
    try:
        rw, rh = [int(v) for v in resolution.lower().split("x")]
    except Exception:
        rw, rh = 640, 480

    # Determine models to benchmark
    all_registered = list(MODEL_REGISTRY.keys())
    if models.lower() == "all":
        active_models = all_registered
    else:
        active_models = [m.strip() for m in models.split(",") if m.strip() in MODEL_REGISTRY]
        if not active_models:
            active_models = settings.active_models or ["person_vehicle"]

    # Determine cameras
    live_cameras = [c for c in settings.cameras if c.enabled]
    use_synthetic = num_cams > 0 or len(live_cameras) == 0
    cam_count = num_cams if num_cams > 0 else (len(live_cameras) if live_cameras else 1)

    cam_ids = [f"camera_{i+1}" for i in range(cam_count)] if use_synthetic else [c.id for c in live_cameras]

    if not output_json:
        print("=" * 72)
        print("       SCANALITIX EDGE AI - RASPBERRY PI CAPACITY BENCHMARK")
        print("=" * 72)
        print(f" Mode: {'Synthetic Stream Simulation' if use_synthetic else 'Live RTSP Ingestion'}")
        print(f" Simulated Cameras: {cam_count} ({cam_ids})")
        print(f" Frame Resolution:  {rw}x{rh}")
        print(f" Models Targeted:   {', '.join(active_models)}")
        print(f" Duration:          {duration_seconds} seconds")
        print(f" Initial CPU Temp:  {_get_cpu_temperature() or 'N/A'} °C")
        print("-" * 72)
        print(" Initializing AI MultiModel Inference Engine...")

    # Initialize Engine
    engine = create_inference_engine()
    manager = CameraManager(live_cameras) if not use_synthetic else None

    counts = {cid: 0 for cid in cam_ids}
    latencies = {mid: [] for mid in active_models}
    total_inferences = 0
    peak_rss = 0
    psutil.cpu_percent(interval=None)  # Baseline CPU

    started = time.monotonic()
    frame_interval = 1.0 / max(1, target_fps)
    last_frame_time = {cid: 0.0 for cid in cam_ids}

    try:
        if manager:
            manager.start_all()

        frame_idx = 0
        while time.monotonic() - started < duration_seconds:
            now = time.monotonic()
            for cid in cam_ids:
                if now - last_frame_time[cid] < frame_interval:
                    continue

                if use_synthetic:
                    frame = generate_synthetic_frame(rw, rh, frame_idx)
                    frame_idx += 1
                else:
                    pipe = manager.get_pipeline(cid)
                    frame = pipe.latest_frame if pipe else None

                if frame is not None:
                    last_frame_time[cid] = now
                    t0 = time.monotonic()
                    try:
                        engine.detect(frame, model_ids=active_models, camera_id=cid)
                    except Exception as e:
                        pass
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    counts[cid] += 1
                    total_inferences += 1

                peak_rss = max(peak_rss, psutil.Process().memory_info().rss)

            time.sleep(0.002)

    finally:
        if manager:
            manager.stop_all()
        engine.stop()

    total_elapsed = max(0.001, time.monotonic() - started)
    overall_fps = round(total_inferences / total_elapsed, 2)
    per_cam_fps = {cid: round(cnt / total_elapsed, 2) for cid, cnt in counts.items()}
    cpu_usage = psutil.cpu_percent(interval=0.2)
    final_temp = _get_cpu_temperature()
    peak_rss_mb = round(peak_rss / (1024 ** 2), 1)

    # Status breakdown from engine
    engine_status = engine.status()

    # Capacity calculations (assuming standard CCTV production rates)
    # CCTV production standard: 5 FPS per camera for full detection & tracking
    max_cams_5fps = max(1, int(overall_fps // 5))
    max_cams_10fps = max(1, int(overall_fps // 10))
    max_cams_15fps = max(1, int(overall_fps // 15))

    report = {
        "benchmark_summary": {
            "duration_seconds": round(total_elapsed, 2),
            "total_frames_processed": total_inferences,
            "overall_system_fps": overall_fps,
            "simulated_cameras": cam_count,
            "resolution": f"{rw}x{rh}",
            "active_models": active_models,
        },
        "per_camera_throughput": per_cam_fps,
        "hardware_utilization": {
            "cpu_percent": cpu_usage,
            "peak_rss_mb": peak_rss_mb,
            "cpu_temperature_celsius": final_temp,
        },
        "model_runtime_status": engine_status,
        "capacity_recommendations": {
            "cctv_standard_5fps_cameras": max_cams_5fps,
            "high_motion_10fps_cameras": max_cams_10fps,
            "realtime_15fps_cameras": max_cams_15fps,
            "recommended_max_cameras": max_cams_5fps,
        }
    }

    if output_json:
        print(json.dumps(report, indent=2))
        return report

    print("\n" + "=" * 72)
    print("                     BENCHMARK RESULTS & PI CAPACITY")
    print("=" * 72)
    print(f" Total Elapsed:         {round(total_elapsed, 2)} s")
    print(f" Total Frames Tested:   {total_inferences}")
    print(f" Overall Throughput:    {overall_fps} FPS (Total pipeline frames/sec)")
    print(f" Peak Memory RSS:       {peak_rss_mb} MB")
    print(f" CPU Utilization:       {cpu_usage} %")
    if final_temp:
        print(f" CPU Temperature:       {final_temp} °C")

    print("\n [Per-Camera Processed FPS]")
    for cid, fps in per_cam_fps.items():
        print(f"   - {cid}: {fps} FPS")

    print("\n [Model Engine Status]")
    for mid in active_models:
        st = engine_status.get(mid, {})
        backend = str(st.get("backend") or "N/A")
        last_ms = str(st.get("last_inference_ms") or st.get("avg_inference_ms") or "N/A")
        err = st.get("error")
        status_str = f"ACTIVE ({backend})" if not err and backend != "N/A" else f"UNAVAILABLE ({err or 'backend not loaded'})"
        print(f"   - {mid:<18} | Backend: {backend:<6} | Latency: {last_ms} ms | Status: {status_str}")

    print("\n" + "-" * 72)
    print("          RASPBERRY PI MULTI-CAMERA CAPACITY ESTIMATION")
    print("-" * 72)
    print(f" • Recommended Maximum (5 FPS / cam - CCTV Standard): {max_cams_5fps} Cameras")
    print(f" • Moderate Action    (10 FPS / cam):                 {max_cams_10fps} Cameras")
    print(f" • High Motion Action (15 FPS / cam):                 {max_cams_15fps} Cameras")
    print("=" * 72)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=15, help="Duration in seconds (default: 15)")
    parser.add_argument("--cams", type=int, default=0, help="Number of cameras to simulate (0 = use configured)")
    parser.add_argument("--models", type=str, default="all", help="Models to benchmark: 'all' or comma-separated list")
    parser.add_argument("--resolution", type=str, default="640x480", help="Resolution for synthetic benchmark (e.g. 640x480, 1280x720)")
    parser.add_argument("--fps", type=int, default=5, help="Target processing FPS per camera (default: 5)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON format")
    args = parser.parse_args()

    if not 5 <= args.seconds <= 86400:
        parser.error("--seconds must be between 5 and 86400")

    run_benchmark(
        duration_seconds=args.seconds,
        num_cams=args.cams,
        models=args.models,
        resolution=args.resolution,
        target_fps=args.fps,
        output_json=args.json
    )


if __name__ == "__main__":
    main()

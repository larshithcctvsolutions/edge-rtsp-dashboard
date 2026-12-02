# Edge deployment and acceptance testing

This change is validated on a Raspberry Pi with a Hailo-8 (26 TOPS) and five live cameras: `/readyz`, Hailo HEF inference, all camera pipelines, the audit trail, and durable outbox health were checked on 2026-10-20. It remains a hardening baseline, not a certification: Hailo-8L (13 TOPS) architecture selection is implemented but was not exercised on 13 TOPS hardware, and long-duration soak/acceptance testing below is still required at each site. The supported accelerator adapter is for Hailo-8/8L detection HEFs with built-in HAILO_NMS, RGB uint8 input and normalized per-class boxes. Raw YOLO heads, segmentation, Hailo-10 and board-specific NPUs need separate adapters.

## Install on a 64-bit Linux board

Use Python 3.10–3.13 and a board/vendor-supported OS. Raspberry Pi and Banana Pi are families of devices: decoder support, PCIe routing, kernel drivers and available RAM vary. Hailo requires the board to expose a compatible PCIe device, matching HailoRT driver/firmware/Python packages and a HEF compiled for that chip. Installing a Python package alone does not provide acceleration.

```sh
python3 -m venv --system-site-packages backend/.venv
backend/.venv/bin/pip install -r requirements-pi.txt
cp .env.example .env
cp config/default_config.yaml config/local.yaml
```

Set `ADMIN_PASSWORD` to a unique password of at least 12 characters and `JWT_SECRET` to a random secret of at least 32 characters. `python3 -c "import secrets; print(secrets.token_urlsafe(48))"` generates a suitable signing secret. Missing credentials prevent startup. Protect `.env` and `config/local.yaml` with file permissions. Camera and notification secrets belong only in the local file; rotate credentials formerly committed to repository history.

Build the dashboard with Node 22: `cd frontend && npm ci && npm run build`. Then run `./run_linux.sh` from the repository root, or install the service with `SERVICE_USER=youruser sudo -E bash scripts/install_service.sh`. The unit runs as a non-root account with `Type=notify`, a 180-second watchdog, bounded restarts, read-only system paths and no new privileges. The installer also adds a sudoers rule scoped to restarting only `edge-rtsp-ai.service`, which enables the dashboard restart button. Remote deployments: `PI_PASSWORD=... python scripts/deploy_to_pi.py <IP> <USER>` fast-forwards `origin/main`, backs up config/secrets/database, refreshes the unit, and only reports success after `/readyz` returns 200.

Existing local camera settings were preserved in `config/local.yaml`. That file takes precedence over the safe default template. `CONFIG_PATH` overrides both. Review the existing active models before using a small board: they may select several expensive CPU models.

## Start with a measured 2–4 camera configuration

Use each camera's H.264 substream at approximately 640x360 or 640x480, 5–10 source FPS, and initially 2 processing FPS per camera. Start with only `person_vehicle`; set `model_ids: [person_vehicle]` on each camera. Use `cpu_threads: 2` and `image_size: 640`; 320 can reduce CPU cost at a potential accuracy loss. Add cameras and optional models one at a time while measuring. Use cooling, adequate power and preferably SSD storage.

The capture path uses FFmpeg with explicit open/read deadlines. It continuously drains decoded frames and retains one sampled frame per camera. Inference consumes each sample at most once and drops old frames rather than building a latency queue. This does not eliminate source decoding cost or guarantee hardware decoding. Preview uses at most 5 FPS; multiple viewers still add JPEG encoding cost.

## Hailo

On supported Raspberry Pi OS installations install the vendor's Hailo packages and verify `hailortcli fw-control identify`. On Banana Pi use the vendor-supported kernel and Hailo installation procedure for that exact board. The virtual environment must see `hailo_platform`.

Set `HAILO_HEF_PATH` to the appropriate COCO YOLO11s detection HEF (Hailo-8 and Hailo-8L files are different). Leave it unset on units where the repository weights are present: the registry detects the chip with `hailortcli fw-control identify` (or `HAILO_ARCH=h8` for 26 TOPS / `h8l` for 13 TOPS) and tries the matching `yolov11s_h8*.hef` first, then the `yolov8s_h8*.hef` backup. Both are selectable per slot on the AI Models page; only one variant runs. In `auto` mode failure falls back to CPU with a reason visible in health data. In `hailo` mode the base model fails explicitly rather than silently using CPU. Custom `.pt` models still run on CPU; they do not become Hailo models automatically. Model/backend/variant changes are hot-reloaded from the dashboard; a service restart is only needed if the runtime reports a load error.

Official reference: https://github.com/hailo-ai/Hailo-Application-Code-Examples/blob/main/runtime/python/common/hailo_inference.py

Check `/api/v1/system/health` after login: `models.person_vehicle.backend` must say `hailo`, `frames_processed` must increase, and `error` must be null. An installed SDK without a working compatible HEF does not count as acceleration. The dashboard's configured backend alone is not proof.

## Acceptance checks before unattended deployment

1. Run `python -m unittest discover -s tests -v`, then frontend lint and build.
2. Stop the service and run `backend/.venv/bin/python scripts/benchmark_edge.py --seconds 300`. This opens configured cameras and performs inference without saving events or sending notifications. It reports measured per-camera throughput and memory. Repeat with two, three and four cameras; do not run it alongside the service.
3. Start the service and run a 24-hour soak: check temperature, CPU, memory trend, inference counts, frame age, database queue depth and dropped notification count. Ensure the model error fields remain empty.
4. Disconnect/reconnect each camera and the network. Confirm stale previews disappear and inference counts stop on that camera. Confirm other cameras continue; reconnection backoff reaches at most 30 seconds.
5. Verify person entry, sustained presence, departure, occlusion, crowded scenes, zone boundaries and two nearby people. Measure missed/false alerts using real recorded examples. Histogram deduplication can suppress distinct people with similar appearance; turn it off when that is unacceptable.
6. Check snapshot attachments, notification failures, disk pressure cleanup, power-loss recovery, and configured database outages. Alerts are committed to a durable outbox before delivery, retried with exponential backoff (six attempts) and survive restarts; `queues.outbox.dead` in health data counts alerts that exhausted retries. Database writes apply backpressure and failed writes are logged.
7. Verify anonymous HTTP/WebSocket access is rejected. Put the service behind TLS or a trusted VPN and set `COOKIE_SECURE=true` with HTTPS; see [docs/TLS.md](TLS.md) for a Caddy reverse-proxy sample. Use one backend process: multiple workers would duplicate camera capture and inference.

The Docker path is CPU-oriented and includes the project configuration/model paths. Run `cp config/default_config.yaml config/local.yaml` on a fresh deployment and configure `.env` before `docker compose up --build`. Hailo containers need a separately validated runtime/device setup. PostgreSQL and backend ports are internal to Compose; only the dashboard is published.

MediaMTX is optional and disabled by default. Enabling it requires installing a verified binary manually; control/WebRTC listeners bind to loopback. The dashboard's direct MJPEG mode works without it. Legacy direct WebRTC/HLS options require an authenticated reverse proxy and further deployment configuration.

Custom YOLOv5 checkpoints require a compatible reviewed local checkout supplied through `YOLOV5_SOURCE`. Startup no longer downloads and executes an unpinned GitHub repository. Only load trusted model checkpoints. `requirements-pi.txt` pins the versions verified on the deployed Raspberry Pi 5/Hailo-8 device; update it only after re-running the acceptance checks. Schema upgrades are versioned in `schema_migrations` and applied automatically at startup.

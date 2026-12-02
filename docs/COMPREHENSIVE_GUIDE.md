# SCANALITIX EDGE AI (`edge-rtsp-ai`) — Comprehensive System Documentation

**Enterprise-Grade Edge AI Video Analytics & Surveillance Appliance**  
**Hardware Target:** Raspberry Pi 5 + Hailo-8 AI Accelerator (26 TOPS / 13 TOPS)  
**Supported Platforms:** Raspberry Pi 5, Banana Pi M5 (CPU), x86_64 Edge Servers  
**Repository:** `larshithcctvsolutions/edge-rtsp-ai`

---

## 1. System Overview & Core Philosophy

**SCANALITIX EDGE AI** is a production-hardened, self-contained edge artificial intelligence system designed for continuous 24/7 CCTV surveillance, automated threat detection, facial recognition, and site analytics.

### Core Architecture Principles:
- **100% Local Edge Processing:** Zero dependency on third-party cloud APIs. All computer vision, inference, face recognition, and database operations execute locally on the appliance.
- **Hardware Elasticity (Hailo NPU + CPU Dual-Engine):** Heavy deep-learning models execute on the dedicated **Hailo-8 / Hailo-8L NPU** in sub-15ms, offloading the Raspberry Pi CPU. If a model is not compiled for Hailo or if CPU execution is preferred, the engine transparently routes execution to the CPU backend using Ultralytics/PyTorch with zero downtime.
- **Universal Multi-Format Streaming:** Integrates direct low-latency MJPEG multipart streaming (compatible across 100% of modern web browsers and mobile devices, bypassing browser H.265/HEVC restrictions) alongside an optional MediaMTX WebRTC gateway.
- **Non-Blocking Fault-Tolerant Pipelines:** Frame decimation, video decoding, AI inference, and database logging run on isolated asynchronous threads. A database lock or notification delay will never drop frames or stall live RTSP capture.

---

## 2. Complete End-to-End Feature Inventory

### A. Video Ingestion & Streaming Subsystem
1. **Multi-Camera RTSP Capture:**
   - Independent capture threads for each camera stream utilizing OpenCV and GStreamer pipelines.
   - Automatic reconnect and stream recovery watchdog: if an IP camera loses power or network connection, the capture thread automatically attempts reconnections without restarting the application.
   - Configurable processing FPS decimation (e.g. process 3–5 FPS for AI while maintaining camera stream stability).
2. **Universal Low-Latency Browser Streaming (`/api/v1/cameras/{id}/stream`):**
   - Direct HTTP multipart MJPEG stream generated from the backend's decoded frames.
   - Supports cameras sending H.264, H.265 (HEVC), or MJPEG streams transparently.
   - Auto-downscaled (max 1280px width) with 75% JPEG compression quality for ultra-smooth live viewing across low-bandwidth connections.
3. **Optional WebRTC Gateway (MediaMTX):**
   - Built-in integration with MediaMTX for ultra-low latency (<200ms) WebRTC and WHEP streaming.
   - Dynamic configuration generation matching active cameras in `config/local.yaml`.
4. **Dynamic Camera Lifecycle Management:**
   - Add new cameras via the web dashboard with custom ID, name, RTSP URL, and processing FPS.
   - Real-time camera updates without downtime.
   - **Persistent Instant Deletion (`DELETE /api/v1/config/cameras/{id}`):** Gracefully stops the RTSP capture pipeline, frees hardware resources, updates MediaMTX, persists changes to `config/local.yaml`, and broadcasts deletion via WebSockets.

---

### B. AI Multi-Model Inference & Vision Intelligence
The system features a centralized **Multi-Model Runner** (`backend/app/ai/multi_runner.py`) capable of running multiple concurrent detection tasks with per-model hardware targeting:

| Model ID | Model Name | Classes & Detection Scope | Target Hardware | Default Confidence |
| :--- | :--- | :--- | :--- | :---: |
| `person_vehicle` | **Person & Vehicle** | Person, Bicycle, Car, Motorcycle, Bus, Truck | **Hailo NPU** (or CPU fallback) | 0.35 |
| `weapon` | **Weapon Detection** | Firearms, guns, sticks, dangerous implements | CPU (PyTorch / YOLOv5) | 0.65 |
| `pet` | **Pet / Animal Detection** | Domestic dogs and cats | **Hailo NPU** / CPU | 0.50 |
| `vehicle_advanced` | **Advanced Vehicle** | Bus, car, truck, auto-rickshaw, pickup van, tractor | CPU (PyTorch / YOLOv5) | 0.75 |
| `animal_detection` | **Wild Animals** | Birds, horses, sheep, cows, elephants, bears, zebras, etc. | **Hailo NPU** / CPU | 0.50 |
| `deepfashion` | **Apparel & Fashion** | Tops, outerwear, vests, shorts, trousers, skirts, dresses | CPU (PyTorch / YOLOv5) | 0.45 |
| `malabar_staff_customer`| **Staff vs Customer** | Customer (M/F), Staff (M/F), Security, Frisking | CPU (PyTorch / YOLOv5) | 0.70 |
| `helmet` | **Industrial Safety (PPE)**| Hardhat / Helmet vs NO-Hardhat | CPU / Hailo NPU | 0.65 |
| `mask` | **Face Mask (PPE)** | Mask vs NO-Mask | CPU / Hailo NPU | 0.65 |
| `gender_2class` / `gender_4class` | **Gender & Face Orientation** | Male/Female, Front face, Side face, Blur face | CPU (PyTorch / YOLOv5) | 0.45 |
| `age_estimation` | **Estimated Age** | Facial age prediction via ONNX Runtime | CPU (ONNX) | 0.90 |

#### Dynamic Runtime Hardware Switching:
Operators can toggle any supported model between **Hailo NPU** and **CPU** directly from the **Settings > AI Models** dashboard. Changes take effect immediately in the inference dispatcher without restarting the background service.

---

### C. Face Recognition & Known People Management
- **Face Detection:** OpenCV YuNet ONNX model (`weights/faces/yunet.onnx`), providing robust face detection across diverse lighting and angles.
- **Face Embeddings:** OpenCV SFace ONNX model (`weights/faces/sface.onnx`) producing 512-dimensional normalized feature vectors.
- **Identity Matching:** Cosine similarity comparison against registered gallery embeddings with a 0.48 similarity threshold and a 0.05 margin over the next-best person.
- **Known People Directory:** Web UI for creating identities, uploading reference photos, assigning names/roles, and associating captured events with known individuals.
- **Profile Manager:** Rename a person, merge duplicate profiles, inspect every registered face reference (with match-agreement score), delete a wrong reference photo, and remove an entire profile from one dialog.
- **Multi-Face Enrollment:** When one frame contains two people, **Detect faces** lists every face separately. Select one face at a time, give each person their own name, and optionally leave **Link this event** unticked so the same event can register both people.
- **Event Face Chooser:** Opening any person event auto-detects the faces in its snapshot and lets the operator pick which face to enroll, so registering the wrong person is avoided.
- **Anonymous Enrollment Protection:** Per-camera rate-limiting (10s cooldown) prevents busy public scenes from overloading the database with unknown face entries.

---

### D. Tracking, Temporal Filtering & Zone Logic
- **Centroid Tracker:** Maintains persistent object IDs across frames to track paths and avoid duplicate alerts for the same stationary subject.
- **Confirmation Frames:** Objects must be detected across multiple consecutive frames (default: 3 frames) before an event is triggered, eliminating single-frame flicker and sensor noise.
- **Edge Boundary Margin Filter:** Suppresses false triggers caused by objects partially clipped at the edges of the camera lens.

---

### E. Storage, Database & Data Retention
- **SQLite with WAL Mode:** Configured with `PRAGMA journal_mode=WAL` and `busy_timeout=5000` for high-concurrency read/write operations.
- **Asynchronous DB Worker Thread:** Inference threads push database records into an in-memory queue (`db_queue`). The worker thread writes to SQLite asynchronously, completely decoupling disk latency from inference speed.
- **Snapshots Engine:** Crops detection frames and stores full-scene and object-focused JPEG images next to a matching MP4 clip in `runtime/snapshots/YYYY/MM/DD/CAMxx/`.
- **Live Storage Accounting (`GET /api/v1/system/storage`):** The API walks the media tree (cached for 60 seconds) and reports real on-disk bytes and file counts split into snapshots, video clips, face references, and other files, plus SQLite size (including WAL) and the SD card's total/used/free space. The Overview and Snapshots pages display these figures instead of any fixed estimate.
- **Per-Event Media Cost:** The Snapshots API enriches every row with `snapshot_bytes`, `clip_bytes`, `media_bytes`, and `has_clip`, so the gallery shows the exact space occupied by that one image plus its video.
- **Path Traversal Security:** Every snapshot request and deletion operation verifies path boundaries using Python's `Path.is_relative_to(DATA_DIR)`.
- **Automated Retention Cleaner (`storage/cleanup.py`):** Runs continuously in the background to enforce:
  - Retention limit (e.g., automatically prune records and images older than 30 days).
  - Disk usage safety threshold (e.g., prune oldest files if disk usage exceeds 80%).
  - Orphan sweep for media that has no database row (files younger than 24 hours are left alone).
- **Synchronized Two-Way Deletion:** Deleting an event in the Events table removes its JPEG and MP4 files. Deleting a snapshot in the Snapshots gallery deletes the event and detection records too. When an older database row has no `clip_path`, the server derives the sibling MP4 from the snapshot filename so the video is never left behind. The storage cache is invalidated immediately after any deletion.

---

### F. Alerts & Notification Engine
- **Email (SMTP):** Sends HTML alert emails with embedded JPEG snapshot attachments directly to security teams.
- **Telegram Bot:** Real-time push alerts with photo attachments sent to specified Telegram chat IDs.
- **Alert Grouping & Throttling:** Configurable aggregation window (default: 10s) combines rapid consecutive detections into a single digest to prevent inbox flooding.
- **Monitoring Schedules:** Define active surveillance hours (e.g., after-hours 18:00–08:00) or 24/7 continuous alerting.

---

### G. Security & Access Control
- **JWT Authentication:** OAuth2 bearer token authentication with 12-hour session expiration.
- **Encrypted Session Cookies:** Strict HttpOnly cookies for secure browser sessions.
- **Constant-Time Verification:** Passwords verified using Python's `secrets.compare_digest` to prevent timing attacks.
- **CORS Protection:** Origin headers validated against configurable allowed domains (`CORS_ORIGINS`).

---

### H. Modern React Dashboard (SPA)
- **Overview Dashboard:** Live system health indicators, CPU/RAM usage, thermal temperature monitor, Hailo NPU status and inference latency (ms), 24-hour event analytics bar chart, and active camera status. Storage cards show real **Snapshot + Video** usage with separate image/video tags and the actual **SD Card** used/free/total space.
- **Live Cameras:** Dynamic camera grid with responsive video tiles, PTZ controls, fullscreen mode, and live connection status badges.
- **Events View:** Detailed log table with timestamp, camera name, detection labels, confidence scores, and thumbnail images. Includes full-screen image expansion modal with bounding boxes and face-by-face enrollment.
- **Snapshots Gallery:** Infinite-scroll visual gallery with camera filters, real per-file image and video size tags, deletion controls that free both files, and lightbox zoom.
- **People View:** Known face management, profile manager (rename, merge, delete wrong references), multi-face enrollment, and identity verification logs.
- **Settings View:** Tabbed configuration for Cameras (Add/Edit/Delete), AI Models (Enable/Disable & Hailo/CPU toggle), Notifications (SMTP/Telegram), Storage retention, and Service control.
- **Error Boundary Architecture:** Wrapped in `<ErrorBoundary>` to isolate errors and prevent white-screen crashes during tab transitions.

---

## 3. End-to-End System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Cameras["IP CCTV Cameras (ONVIF / RTSP)"]
        CAM1["CAM01 (RTSP H.264/H.265)"]
        CAM2["CAM02 (RTSP H.264/H.265)"]
        CAM3["CAM03 (RTSP H.264/H.265)"]
    end

    subgraph Ingestion["Video Ingestion Layer"]
        CM["CameraManager"]
        P1["Pipeline Thread 1"]
        P2["Pipeline Thread 2"]
        P3["Pipeline Thread 3"]
        CM --> P1 & P2 & P3
        CAM1 --> P1
        CAM2 --> P2
        CAM3 --> P3
    end

    subgraph Streaming["Streaming Layer"]
        MJPEG["MJPEG Streamer (/api/v1/cameras/{id}/stream)"]
        MMTX["MediaMTX WebRTC Gateway (:8889)"]
        P1 & P2 & P3 --> MJPEG
        CAM1 & CAM2 & CAM3 -.-> MMTX
    end

    subgraph AI["AI Multi-Model Engine (multi_runner.py)"]
        MR["MultiRunner Dispatcher"]
        P1 & P2 & P3 --> MR
        HNPU["Hailo-8 NPU (HailoRT)\nPerson, Vehicle, Animals, Pets\n(~13.8ms)"]
        CPUE["CPU PyTorch / ONNX\nWeapon, PPE, Gender, Fashion, Malabar"]
        FACE["Face Engine (YuNet + SFace)\nIdentity Matching"]
        MR -->|hailo| HNPU
        MR -->|cpu| CPUE
        MR --> FACE
    end

    subgraph Filter["Temporal & Tracking"]
        TRACK["Centroid Tracker"]
        CONF["Confirmation Filter (3 frames)"]
        HNPU & CPUE --> TRACK --> CONF
    end

    subgraph Storage["Storage & Persistence"]
        DBQ["db_queue (Async Queue)"]
        DBW["DB Worker Thread"]
        SQL["SQLite Database (WAL Mode)"]
        FS["runtime/snapshots/ (JPEG + MP4)"]
        CONF --> DBQ --> DBW --> SQL
        CONF --> FS
    end

    subgraph Notify["Notification Engine"]
        AQ["AlertQueue"]
        SMTP["Email Worker (SMTP)"]
        TG["Telegram Worker"]
        CONF --> AQ
        AQ --> SMTP & TG
    end

    subgraph API["FastAPI Application (:8000)"]
        REST["REST API Endpoints"]
        WS["WebSocket Server (/ws/v1/stream)"]
        SPA["React 19 SPA Dashboard"]
        CONF -->|Realtime Event| WS
        SQL & FS --> REST
    end

    subgraph Clients["Operator Clients"]
        BROWSER["Web Browser (Desktop / Mobile)"]
        MJPEG & WS & REST & SPA --> BROWSER
    end
```

---

## 4. Hardware & Software Compatibility Matrix

| Component | Tested & Supported | Minimum Requirement | Notes |
| :--- | :--- | :--- | :--- |
| **SBC Board** | Raspberry Pi 5 (8 GB or 4 GB) | Raspberry Pi 5 (4 GB) | Pi 4 supported in CPU mode with reduced FPS |
| **AI Accelerator** | Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS) | None (can run in CPU-only mode) | Requires PCIe Gen 2/3 enabled in `/boot/firmware/config.txt` |
| **Cooling** | Raspberry Pi Active Cooler | Heatsink + 5V Fan | Essential to maintain thermal limits (<75°C) |
| **Operating System**| Raspberry Pi OS 64-bit (Debian 12 Bookworm) | 64-bit Linux (Debian/Ubuntu) | 32-bit OS is NOT supported |
| **Python** | Python 3.11 (64-bit) | Python 3.10 – 3.12 (64-bit) | Must match HailoRT system site-packages |
| **Node.js** | Node.js 22.x | Node.js 18.x | Only needed if modifying and rebuilding frontend |
| **Cameras** | IP Cameras with RTSP H.264/H.265 | Standard RTSP stream | Substream recommended for AI inference (640×360 or 640×480) |
| **Network** | Gigabit Ethernet Switch / PoE | 100 Mbps Ethernet | Wi-Fi is NOT recommended for continuous multi-stream RTSP |

---

## 5. Step-by-Step Guide: Running on a Brand New Raspberry Pi

Follow these exact steps to deploy the project onto a brand-new Raspberry Pi 5.

### Step 1: Hardware Assembly & Preparation
1. Mount the **Hailo-8 / Hailo-8L M.2 HAT** onto the Raspberry Pi 5 with the provided ribbon cable.
2. Install the **Raspberry Pi Active Cooler** (fan + heatsink).
3. Connect the Pi and all IP cameras to the same network switch using Ethernet.
4. Flash **Raspberry Pi OS 64-bit (Bookworm)** onto a high-end MicroSD card (A2 grade) or NVMe SSD.

### Step 2: Enable PCIe Gen 3 & Install Hailo Drivers
1. Boot the Pi, open a terminal, and edit `/boot/firmware/config.txt`:
   ```bash
   sudo nano /boot/firmware/config.txt
   ```
2. Add the following lines under `[all]`:
   ```ini
   dtparam=pciex1
   dtparam=pciex1_gen=3
   ```
   Save (**Ctrl+O**, **Enter**) and exit (**Ctrl+X**).
3. Install system updates and Hailo drivers:
   ```bash
   sudo apt update && sudo apt full-upgrade -y
   sudo apt install -y dkms hailo-all
   sudo reboot
   ```
4. After reboot, verify the Hailo accelerator is detected:
   ```bash
   hailortcli fw-control identify
   ```
   *Expected Output:* Device reports `HAILO8` or `HAILO8L` with firmware version and PCIe link active.

### Step 3: Clone Repository & Install System Dependencies
1. Install base utilities:
   ```bash
   sudo apt update
   sudo apt install -y git git-lfs python3-venv python3-pip libgl1 libglib2.0-0
   git lfs install
   ```
2. Clone the repository into your home directory:
   ```bash
   cd ~
   git clone https://github.com/larshithcctvsolutions/edge-rtsp-ai.git
   cd edge-rtsp-ai
   git lfs pull
   ```

### Step 4: Python Virtual Environment Setup
Create a Python virtual environment with `--system-site-packages` so Python can access the system-installed `hailo_platform` libraries:
```bash
python3 -m venv --system-site-packages backend/.venv
source backend/.venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Install AI Model Weights
Run the official model setup scripts to download verified weights:
```bash
# 1. Download face detection & recognition models (YuNet & SFace)
python scripts/install_face_models.py

# 2. Download helmet & mask safety models
python scripts/install_ppe_models.py

# 3. Download legacy model runtime (if using custom YOLOv5 models)
python scripts/install_legacy_models.py

# 4. Optional: Download WebRTC gateway binary (MediaMTX)
python scripts/install_mediamtx.py
```
> [!NOTE]
> Verify that `yolov8n.pt` exists in the project root. For Hailo NPU acceleration, ensure `yolov11s_h8.hef` (for Hailo-8) or `yolov11s_h8l.hef` (for Hailo-8L) is present under `weights/person-detection/`; the previous `yolov8s_h8*.hef` remains selectable as the backup variant. See [Detection Models & Variants](MODELS.md).

### Step 6: Configure Environment & Credentials
1. Copy the environment configuration template:
   ```bash
   cp .env.example .env
   chmod 600 .env
   nano .env
   ```
2. Configure the following critical parameters:
   - `ADMIN_USERNAME=admin`
   - `ADMIN_PASSWORD=your_strong_password_here` (minimum 12 characters)
   - `JWT_SECRET=your_random_secret_token` (generate via: `python3 -c "import secrets; print(secrets.token_urlsafe(48))"`)
   - `PORT=8000`
   - If using Hailo, specify your model path if not standard:
     `HAILO_HEF_PATH=/home/pi/edge-rtsp-ai/weights/person-detection/yolov11s_h8.hef`
   Save and exit.

3. Run the automated device verification script:
   ```bash
   python scripts/check_device.py
   ```
   *All checks must report `OK`.*

### Step 7: Install and Enable Systemd Background Service
To make the surveillance system start automatically on boot:
```bash
bash scripts/install_service.sh
```
This script creates `/etc/systemd/system/edge-rtsp-ai.service`, registers it with systemd, and starts the service.

Check service status:
```bash
sudo systemctl status edge-rtsp-ai.service
```

### Step 8: Access Dashboard & Add Cameras
1. Open your browser and navigate to:
   ```
   http://<YOUR_PI_IP>:8000
   ```
   *(Find the IP by running `hostname -I` on the Pi).*
2. Log in with your configured username and password.
3. Go to **Settings > Cameras**:
   - Click **Add Camera**.
   - Enter Camera ID (e.g., `CAM01`), Name (e.g., `Front Entrance`), and the camera's RTSP URL (e.g., `rtsp://admin:pass@192.168.1.50:554/cam/realmonitor?channel=1&subtype=1`).
   - Set Processing FPS to `3` or `5`.
   - Click **Save Camera**.
4. Navigate to **Live Cameras** to verify the real-time stream.
5. Check **Overview** to confirm Hailo NPU status is `ONLINE` with ~13ms latency.

---

## 6. PyTorch to Hailo Model Conversion Workflow

To convert a custom-trained PyTorch YOLO model (`best.pt`) to run on the Hailo-8 NPU:

```
[PyTorch: best.pt] ──► [ONNX: model.onnx] ──► [Hailo HAR: model.har] ──► [INT8 Quantization] ──► [Hailo HEF: model.hef]
```

### Requirements:
- An **x86_64 PC or Server** running Ubuntu 22.04 with Python 3.10 and the **Hailo Dataflow Compiler (DFC)** installed. *(Compilation cannot be performed on the ARM64 Raspberry Pi).*
- A calibration dataset consisting of **1,000–2,000 snapshot images** from your actual CCTV cameras in `.npy` or image folder format.

### Step-by-Step Compilation:
1. **Export PyTorch model to ONNX:**
   ```bash
   yolo export model=best.pt format=onnx opset=11 imgsz=640
   ```
2. **Parse ONNX into Hailo Archive (HAR):**
   ```bash
   hailo parser onnx best.onnx --hw-arch hailo8 --start-node-names "images" --end-node-names "output0"
   ```
3. **Optimize & Quantize with Calibration Data:**
   ```bash
   hailo optimize best.har --calib-set-path ./calibration_images/ --hw-arch hailo8
   ```
4. **Compile to Hardware Execution Format (HEF):**
   ```bash
   hailo compiler best_quantized.har --hw-arch hailo8 --output-file best_h8.hef
   ```
5. **Deploy to Raspberry Pi:**
   - Copy `best_h8.hef` to `/home/pi/edge-rtsp-ai/models/best_h8.hef` on the Pi.
   - Configure the path in `backend/app/ai/model_registry.py` or `.env`.
   - The system will automatically use the Hailo NPU when target is set to `hailo` and fallback to `best.pt` when set to `cpu`.

---

## 7. Troubleshooting & Operational Playbook

### Diagnostic Commands

| Task | Command |
| :--- | :--- |
| **Check Live Service Status** | `sudo systemctl status edge-rtsp-ai.service` |
| **View Real-Time System Logs** | `sudo journalctl -u edge-rtsp-ai.service -f -n 100` |
| **Check Hailo NPU Hardware** | `hailortcli fw-control identify` |
| **Check Hailo RT Device Stats** | `hailortcli monitor` |
| **Restart Surveillance Service**| `sudo systemctl restart edge-rtsp-ai.service` |
| **Check Storage Space** | `df -h /home/pi/edge-rtsp-ai/data` |
| **Verify Configuration File** | `cat /home/pi/edge-rtsp-ai/config/local.yaml` |

### Frequently Encountered Issues

1. **Camera shows 'Reconnecting' or stream fails:**
   - Verify camera IP reachability: `ping 192.168.1.X`.
   - Test RTSP URL directly using FFmpeg:
     `ffmpeg -rtsp_transport tcp -i "rtsp://user:pass@192.168.1.X:554/..." -vframes 1 test.jpg`
   - Ensure the camera substream resolution is set to H.264, 640×360 or 640×480, and 5–10 FPS in the camera's web configuration page.

2. **Hailo NPU shows 'OFFLINE' or CPU fallback:**
   - Run `hailortcli fw-control identify`. If it fails, check ribbon cable seating and ensure PCIe Gen 3 is enabled in `/boot/firmware/config.txt`.
   - Verify Python environment was built with `--system-site-packages`:
     `backend/.venv/bin/python -c "import hailo_platform; print('Hailo OK')"`

3. **High CPU Temperature (>80°C):**
   - Ensure the Raspberry Pi Active Cooler fan is spinning.
   - Avoid running multiple high-resolution H.265 mainstream 4K feeds; switch camera inputs to H.264 substreams.
   - Move detection models from CPU to Hailo in **Settings > AI Models**.

---

*Document version: 2.0 (Production Release)*  
*Maintained by: LCS Surveillance Engineering Team*

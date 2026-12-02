# Step-by-step installation

These instructions run on the board, not on your Windows computer. A “Terminal” is the application where you paste the command boxes below. Paste one box at a time and wait for it to finish. If a command reports an error, stop and use the troubleshooting section instead of skipping it.

The two dashboard defaults are **username: admin** and **port: 8000**. There is no default password: setup asks you to choose one.

## 1. Prepare your hardware

Connect the board and cameras to the same router or network switch with Ethernet. Power IP cameras using their normal power supplies or a suitable PoE switch. USB on the board is not needed for RTSP cameras.

For **Raspberry Pi 5 8 GB**, use a 64-bit Raspberry Pi OS installation supported by your Hailo software, a suitable power supply, and active cooling. Connect the Hailo hardware with power unplugged, following its supplier's instructions. Raspberry Pi's current guide uses 64-bit Raspberry Pi OS Trixie. This installer accepts 64-bit Python 3.10–3.13; the Hailo Python bindings must match the system Python.

For **Banana Pi M5 4 GB**, use a maintained 64-bit Debian/Ubuntu-based image supported by the board vendor, with Python 3.10–3.13. Use the CPU profile. Do not install Raspberry Pi OS or assume a Pi Hailo HAT works on this board. The board-specific source links are in [HARDWARE.md](HARDWARE.md).

You will need the camera's IP address, RTSP stream address, camera username and camera password. Ask your camera installer for the **H.264 substream RTSP address**. A browser/web-admin address is not an RTSP address.

## 2. Put the project on the board

If this updated project is already on your board, open a Terminal inside its folder and continue to step 3. If you received a ZIP, extract it into your home folder. Copy the cleaned, updated version of the project: changes in this workspace are not automatically published to GitHub.

Do not copy a Windows `.venv` or `node_modules` folder onto Linux. Installed packages are device-specific. Keep `frontend/dist`, `yolov8n.pt`, and the `weights` folder. Keep any supplied `.hef` accelerator model file too. Configure private `.env` and camera settings for each device instead of reusing another site's credentials.

If the updated code has been published to your repository, you can use Git instead:

```sh
sudo apt update
sudo apt install -y git git-lfs
git lfs install
git clone https://github.com/larshithcctvsolutions/edge-rtsp-ai.git
cd edge-rtsp-ai
git lfs pull
```

For a folder copied to your home directory, enter it with:

```sh
cd ~/edge-rtsp-ai
```

If your folder has a different name, use that name. `ls` should show `README.md`, `backend`, `frontend`, `scripts` and `yolov8n.pt`.

## 3. Raspberry Pi + Hailo only: prepare the accelerator

Skip this step on Banana Pi M5.

The hardware you described is **Hailo-8L (13 TOPS)** or **Hailo-8 (26 TOPS)**. Both are supported by this project's adapter. Hailo-10 / AI HAT+ 2 is a different target and is not supported by this adapter.

Follow [Raspberry Pi's official Hailo installation guide](https://www.raspberrypi.com/documentation/computers/ai.html). For the AI Kit / AI HAT+ with Hailo-8/8L, its current package instructions include:

```sh
sudo apt update
sudo apt install -y dkms hailo-all
sudo reboot
```

Reboot closes the Terminal. Reopen it, return to `~/edge-rtsp-ai`, then check:

```sh
hailortcli fw-control identify
```

**Success:** the command identifies a Hailo device and reports `HAILO8L` or `HAILO8` architecture. If it fails, fix the HAT/cable/power/driver installation first. The project cannot fix a missing physical PCIe connection. Do not force PCIe settings without the official instructions for your exact AI Kit/HAT.

### Choose the matching model file

A Hailo model ends in `.hef`. It must be compiled for the correct chip, with COCO detection classes and built-in detection NMS. A `.pt` file is not interchangeable with it.

- **13 TOPS:** use a Hailo-8L model, for example `yolov11s_h8l.hef` (backup: `yolov8s_h8l.hef`).
- **26 TOPS:** use a Hailo-8 model, for example `yolov11s_h8.hef` (backup: `yolov8s_h8.hef`).

The project checks `/usr/share/hailo-models/`, the project root, `backend/` and `weights/` for recognised filenames. The current YOLO11s and YOLOv8s HEFs are tracked under `weights/person-detection/`; if an older clone lacks them, run `git pull`. Obtain a matching detection HEF from your Hailo supplier/model distribution if it is missing. See [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) for model resources; compiling a custom HEF is an advanced task.

For a model elsewhere, after setup edit the root `.env` file:

```sh
nano .env
```

Add a line such as `HAILO_HEF_PATH='/home/YOUR_USER/edge-rtsp-ai/weights/person-detection/yolov11s_h8l.hef'`, replacing the whole path with the real file location. Save with **Ctrl+O**, **Enter**, then exit with **Ctrl+X**. Never point the 13-TOPS installation to a model compiled only for the 26-TOPS chip.

## 4. Run guided setup

Run as your regular user, without `sudo` at the start:

```sh
bash scripts/setup_linux.sh
```

Choose **1** for Banana Pi M5 or **2** for Raspberry Pi 5 with Hailo. If prompted for your Linux password by `sudo`, enter the password used to log into the board. This is separate from your new dashboard password.

The installer creates the Python environment, installs application packages, and asks for a dashboard password of at least 12 characters. The password characters are hidden while typing; that is normal. It creates a random signing secret automatically.

Existing `.env` credentials and `config/local.yaml` settings are preserved. On a new device, the Banana profile selects CPU and a smaller 320-pixel input; the Pi profile requires Hailo. The installer does not change an existing camera configuration to the new profile. If you already had settings, review them in step 6.

The built dashboard is included in the cleaned project. Only if it is missing do you need Node.js 22 and the rebuild commands in [OPERATING.md](OPERATING.md).

If the final check says the Hailo model is missing, finish choosing the HEF path above and rerun:

```sh
backend/.venv/bin/python scripts/check_device.py
```

## 5. Start and log in

```sh
bash run_linux.sh
```

Keep this Terminal open. Open a browser on the board at **http://localhost:8000**. Log in as **admin**, using the dashboard password chosen during setup.

To use your phone or another computer, find the board's address in a second Terminal:

```sh
hostname -I
```

If it shows `192.168.1.50`, open **http://192.168.1.50:8000** on a device connected to the same network. Use the board's Ethernet address; your address will usually be different. Do not type `0.0.0.0` into the browser.

## 6. Add cameras with conservative settings

Open **Settings → Cameras**, choose **Add Camera**, enter its name and RTSP address, and save. Use simple IDs such as `CAM01`; avoid spaces or punctuation in IDs.

For **Banana Pi M5**, begin with **one camera**, **1 processing FPS**, a **640×360 H.264 substream**, and only **Person & Vehicle** detection. Use CPU backend and image size 320. More cameras and heavier AI features must be measured before enabling them.

For **Pi 5 + Hailo**, begin with **two cameras**, **3 processing FPS per camera**, **640×360 or 640×480 H.264 substreams**, and only **Person & Vehicle** detection. After checking the system, add a third and fourth camera. These are starting settings, not a measured capacity promise.

In the camera itself, set the substream to approximately 5–10 FPS. Processing FPS in this dashboard does not change the camera's transmitted frame rate or remove decoding work. Leave live preview paused when you do not need it.

If upgrading an existing installation, disable other models in Settings and check any `model_ids` overrides in `config/local.yaml`. Image size and per-camera model overrides can be changed in that file; ask your installer if you are unsure. Stop the service before editing YAML, keep its indentation, and restart afterwards. Model/backend changes require restart.

Check acceleration from another Terminal:

```sh
backend/.venv/bin/python scripts/check_device.py --running
```

On the Pi, `person_vehicle` must report **hailo** and an increasing processed-frame count. For Banana, **cpu** is expected. A `CHECK` line needs attention; it is not a success message.

## 7. Start automatically after a power cycle

When the manual run works, press **Ctrl+C** in its Terminal. Then run:

```sh
bash scripts/install_service.sh
```

This installs and starts a background service under your current non-root account. You can now close the Terminal. Reboot and confirm the dashboard returns. Do not run `run_linux.sh` while the background service is already running.

## Windows testing (optional)

Linux is the intended board deployment. For a Windows test, install 64-bit Python 3.11, open PowerShell in the project folder, and run:

```powershell
python -m venv backend/.venv
backend/.venv/Scripts/python.exe -m pip install -r requirements.txt
backend/.venv/Scripts/python.exe scripts/setup_device.py --profile banana-m5
.\run_windows.bat
```

The Banana profile here means CPU mode; it does not identify the PC as a Banana Pi. Hailo acceleration is not validated on Windows by this project.

# SCANALITIX EDGE AI

Local RTSP camera monitoring and analytics. The dashboard includes live camera management, per-camera AI rules and ROI editing, event evidence with model results and confidence, camera and model breakdowns, footfall, and attendance. Person events can refresh their evidence when the same track becomes more visible shortly after the initial alert.

## Rebuild a Raspberry Pi 5 SD card

For the guided setup, copy [`scripts/onboard_pi5.sh`](scripts/onboard_pi5.sh) to a fresh Pi and run `bash onboard_pi5.sh` as your normal sudo-capable user. It installs Hailo, guides you through the private repo's read-only deploy key, pulls the Git LFS models through the installer, and starts and enables the systemd service. If asked to reboot, run the same script again after reboot. The script prompts for your dashboard password during first-time setup. The steps below are the manual equivalent.

1. In Raspberry Pi Imager, select **Raspberry Pi OS Lite (64-bit), Trixie**. Set a device hostname, a non-root user and network access. Enable SSH if administering remotely. Flash a fresh card and boot the Pi.
2. For the Hailo-8 or Hailo-8L AI HAT+ or AI Kit, install the kernel driver, firmware, runtime and Python bindings from the Raspberry Pi package repository. For the AI Kit, follow the vendor instructions for PCIe Gen 3 if needed.

   ```bash
   sudo apt update
   sudo apt full-upgrade -y
   sudo rpi-eeprom-update -a
   sudo reboot
   ```

   After reboot:

   ```bash
   sudo apt install -y dkms hailo-all git git-lfs
   sudo reboot
   ```

   The reference Pi uses Trixie ARM64, Python 3.13 and HailoRT 4.23.0. Use matching kernel and runtime packages. The fresh Pi profile enables the same 11 analytics as the reference Pi. This checkout includes HEFs for Hailo-8 and Hailo-8L. See [Raspberry Pi AI software](https://www.raspberrypi.com/documentation/computers/ai.html) for hardware-specific instructions.
3. Sign in as the normal device user. For the private repository, generate a separate read-only deploy key on each Pi. The private key remains on that Pi. In GitHub, add the printed public key under **Settings → Deploy keys** with **Allow write access** unchecked. GitHub deploy keys have no automatic expiration and can be revoked individually. Verify the GitHub SSH host fingerprint before accepting it on first connection.

   ```bash
   hailortcli fw-control identify
   install -d -m 700 ~/.ssh
   ssh-keygen -t ed25519 -f ~/.ssh/edge_rtsp_ai_deploy -C "edge-rtsp-ai-$(hostname)"
   cat ~/.ssh/edge_rtsp_ai_deploy.pub
   ```

   After adding the public key, clone with that identity:

   ```bash
   git lfs install
   GIT_SSH_COMMAND="ssh -o IdentitiesOnly=yes -i $HOME/.ssh/edge_rtsp_ai_deploy" \
     git clone git@github.com:larshithcctvsolutions/edge-rtsp-ai.git
   cd edge-rtsp-ai
   git config core.sshCommand "ssh -o IdentitiesOnly=yes -i $HOME/.ssh/edge_rtsp_ai_deploy"
   git lfs pull
   bash scripts/setup_linux.sh pi5-hailo
   bash scripts/install_service.sh
   ```

   The installer creates the Python environment, installs FFmpeg, checks the built dashboard, and prompts for the initial admin password. The model library uses Git LFS. On the optional download prompt, choose **n** when the assets already arrived with the clone.
4. Verify the service, then open port 8000 on the Pi from your browser.

   ```bash
   systemctl is-active edge-rtsp-ai
   curl -fsS http://127.0.0.1:8000/readyz
   backend/.venv/bin/python scripts/check_device.py --running
   ```

   Add RTSP cameras in Settings. Use **AI Models** to select variants and confirm acceleration. Hailo-compatible HEFs can use the accelerator. OpenVINO models and calibrated door/shutter monitoring run on CPU. Configure the door or shutter rule, ROI and calibration for each camera. Review [operating procedures](docs/OPERATING.md) for calibration and maintenance.
5. To migrate an existing device rather than start fresh, transfer its private configuration, database, face profiles and door calibration assets separately using a trusted backup. Stop the destination service while restoring its data and use a consistent source database backup. Store credentials, camera URLs, recorded media and personal data outside Git. The clone restores the application, dashboard and models. The private backup restores site-specific state.

## Optional native driver archives

The three archives from the local Resource library are in [deploy/driver-bundles](deploy/driver-bundles). They contain Java/JNI and native OpenVINO/OpenCV wrappers for the Raspberry Pi 5, Banana Pi M5, and Intel x86-64. The Python dashboard uses its own dependencies and the Raspberry Pi Hailo kernel packages in step 2. These archives are available for future native integrations and can be checked with `cd deploy/driver-bundles && sha256sum -c SHA256SUMS`.

## Repository layout

- `backend/` contains the API, inference pipeline, event processing and storage.
- `frontend/src/` contains the React dashboard. `frontend/dist/` contains the production dashboard used by the service.
- `weights/` contains models used by the app. `models/` contains supplemental model assets. An asset in the library needs a compatible runtime and model registry entry to be selectable.
- `scripts/` contains installation, hardware checks and calibration tools. `config/default_config.yaml` defines the fresh-install defaults.

For deployment options and troubleshooting, see [Setup](docs/SETUP.md) and [Operating procedures](docs/OPERATING.md). For frontend development, run `npm ci`, `npm run lint`, and `npm run build` from `frontend/` using Node.js 22.

## Email sign-in security

Configure the SMTP mailbox in **Settings → Notifications**. In **Settings → System → Email sign-in security**, use **Test email**, confirm it arrived, then enable the five-minute sign-in code and rejected sign-in alerts. The security messages go to the SMTP username, or the sender address if no username is configured. Test the login in a separate browser session before signing out of the current one.

On HTTPS, the code screen can trust the current browser until midnight on the Pi. Password verification still runs at every sign-in. Restarting the service or updating email security clears browser trust.

If delivery fails, generate a replacement app password with your mail provider and update **Settings → Notifications** from an existing dashboard session. If you are locked out, use the trusted Pi console to set `session.email_mfa_enabled: false` in the active private configuration (usually `config/local.yaml`), then run `sudo systemctl restart edge-rtsp-ai`. Sign in, replace the SMTP password, test delivery and re-enable email verification.

## Tailscale remote access on a new Pi

Install Tailscale and start `tailscaled` on the Pi. As a one-time host setup, run `sudo tailscale set --operator=pi` (replace `pi` with the systemd service user). Open the dashboard on the Pi's local network and go to **Settings → System → Tailscale remote access**. Connect Tailscale, follow the approval link if shown, then refresh status and select **Publish public HTTPS**. Funnel may need approval in the tailnet policy. The HTTPS address appears after refreshing status. Dashboard authentication still applies.

## Validate each new site before enabling alerts

Use a unique dashboard password, JWT secret, SSH deploy key and camera credentials for each site. Keep `.env`, the private camera configuration and the deploy private key on the device with owner-only permissions. Enable HTTPS and verify email sign-in before sharing the site URL. Test a fresh sign-in, protected camera images, restart sign-out, and recovery from an SMTP failure.

Verify each camera against labeled day and IR clips before enabling notifications. Include empty scenes, glare, occluded people, common carried objects, and examples of each enabled class. Record precision, recall and false alerts per camera-hour separately for each class. The [clip replay command](scripts/replay_detections.py) helps compare CPU detector output and live filters on the same video. Use a separate validation set for release decisions. A sample of emitted events alone cannot measure misses or substantiate a 99% detection claim.

Use `python3 scripts/score_detection_events.py site-validation.json` to score a set of independently labeled recordings against the timestamped alerts from the deployment under test. Use seconds relative to the beginning of each clip and include recordings with zero real events so their camera-hours count. Use disjoint time ranges for each camera. A label spans the period in which one alert is expected. Repeated alerts for a single label count as false alerts after the first match. The replay tool prints frame candidates and is useful for diagnosis. The scorer expects the actual emitted alerts.

```json
[
  {
    "id": "CAM07-day-01",
    "mode": "day",
    "duration_seconds": 60,
    "labels": [{"class": "person", "start": 8, "end": 12}],
    "predictions": [{"class": "person", "time": 9}]
  },
  {
    "id": "CAM07-ir-01",
    "mode": "ir",
    "duration_seconds": 60,
    "labels": [],
    "predictions": []
  }
]
```

# SCANALITIX EDGE AI: everyday operation

Open **http://BOARD-IP:8000** on a phone or computer connected to the same network. For the current home Pi use **http://192.168.1.11:8000**. Log in with your dashboard account; the board's SSH password is a separate credential.

## First checks

1. Open Overview. Hailo should say **ACTIVE** when a compatible accelerator and HEF are loaded.
2. Check camera images and the model list. **Enabled** means requested; **Running** means loaded. A load error needs attention.
3. Walk through each camera and open Events. Click its image for detection details, confidence, and the threshold used. Previous/Next buttons and arrow keys browse the current results page. Snapshots has the same viewer.
4. Review an event with **Acknowledge**. This does not delete it.

## Edit a camera or monitoring hours

Open **Settings > Cameras**. Change the existing camera's RTSP URL or name, then **Save Cameras**. Do not delete and recreate it. Keep its Camera ID unchanged to preserve the relationship with old events.

Enable **Only detect during these hours**, choose weekdays, start/end times and a timezone, then save. Monday is the first day. Overnight windows belong to the day on which they start. Equal start/end means the whole selected day. An enabled schedule with no windows pauses detection. Outside hours no detection events or alerts are generated; live preview can still be used.

## Known people and duplicate alerts

Open **Known People**, enter a name and upload a clear photograph containing exactly one face. Add several good views for the same person, preferably from each camera. Avoid distant, blurred or covered faces. You can also open an event image, let **Detect faces** find every face in the snapshot, select the correct face tile, and choose **Create a new person** or an existing name before **Save face reference**. This prevents the wrong person in a shared frame from being registered.

To register **two people in one frame**, leave the event open, select the first face tile, name that person and save. Then select the second face tile, enter a different name, untick **Link this event**, and save again. Each face is stored as its own profile.

Open **Known People → ⚙ Manage** on any profile to rename it, merge a duplicate profile into it, inspect every registered face reference with its match-agreement score, delete a reference photo that belongs to someone else, or delete the whole profile. When a newly entered name already exists, the dashboard offers to merge the selected faces into that existing profile instead of creating a second one with the same name.

Face references stay on this server. Each person can have up to 50 references. Deleting a person removes their references and clears their identity from saved events. Unknown face references stay in review for 30 days (bounded to 4,000 records on the device); registered references remain until deleted. Ignored visitors are also retained for 30 days so they can be reviewed or restored.

Use **Body / Side Profile** enrollment when a camera only sees a person from the side or back. It saves a clothing/silhouette profile instead of a face. Body matches are labelled **Appearance** (not biometric), need consistent matches across repeated frames, and are most reliable with one profile per outfit and camera angle.

A face match must be seen on two consecutive attempts, or be a strong match, before it labels a tracked person. This stops a single ambiguous frame from attaching the wrong name.

Open **Known People > Unknown Face Review** to review anonymous visitors. Faces read from live tracks and from saved event images appear here until they are named. Anonymous ids that never produced an event or a stored face photo are hidden from review, so every card has an image you can name. Look-alike faces from the selected 7- or 30-day period are grouped. Click a face for a full-size view, use the left/right arrows to move through the group, then **select only the faces that belong to the same person**. **Merge selected & Save** relinks only those faces, their body profiles, cooldowns and saved events to one known person; unselected faces stay in review. Enable **Mute alerts** when that person is expected. **Ignore** silences alerts while keeping events searchable, and **Restore** undoes it.

Review images are saved from the camera frame at up to 512 pixels on the longest side, not just the 112×112 recognition thumbnail, so distant faces remain readable. In the full-view window use the **+ / −** buttons (or click the image) to zoom up to 500%, drag the scrollbars to pan, and press **Fit** to return to the whole image. The **Review & Name** tiles are also shown large enough to compare faces without opening each one.

**Reverse Face Search** (Known People > Reverse Search) searches known profiles **and** anonymous review faces. Upload a photo taken from any angle and the results show every profile above the similarity threshold, split into known and unknown counts. An unknown match is highlighted in amber; click **Name this visitor** to name it directly from the search results. Naming relabels that person's past sightings and applies known-person alert rules from then on.

The device also backfills faces from saved person-event snapshots in background batches. Use **Scan Event Images** to process queued images immediately. Each event is attempted once, so repeated clicks only process newer images. Faces are recovered from a padded crop with head room, which avoids the clipped heads produced by a tight body box. A person at the frame edge is retried on the full snapshot at higher resolution, so a head cut by the image border or the detector box can still be read. People shorter than about 160 pixels are marked scanned without loading the image, because their face is too small to identify; use **Body / Side Profile** enrollment for those distant cameras. Scans are deliberately rate-limited to keep CPU available for live detection.

The default cooldown is **900 seconds (15 minutes), across all cameras**. Each matched person has their own cooldown. A second or third person remains eligible for an alert immediately after normal detection confirmation. Cooldowns survive a restart. An ongoing tracked presence stays one event.

**Known** means a match to an enrolled person. **Unknown** means a usable face without a named match. **Unverified** means the face was missing, too small, blurred, ambiguous, or face recognition was unavailable. Unverified people are not merged by clothing color. A face that cannot be matched reliably can produce another event; no system can guarantee cross-camera identity when the face is not visible. Test this with your camera positions before relying on unattended alerts.

## Reduce false and repeated alerts

**Settings > Notifications > Unknown Person Alert Policy** controls alerts for people who are not recognized. **Identity grace** holds the alert briefly so a late face or body match can identify a known person. **Minimum dwell** drops short pass-through detections. **Per-camera cooldown** limits how often an unknown-person alert can repeat. Muted known people, ignored visitors and disabled notifications are never sent.

**Settings > Cameras > Detection tuning** handles difficult scenes per camera. Set day and night person confidence separately (night can be lower for infrared), reject people below a minimum height, and reject wide, flat boxes above a maximum width/height ratio. Night mode `auto` treats a dark frame as night. Tune one camera at a time and review Events after each change.

**Maximum Person Width ÷ Height** compares the width of a person's bounding box with its height. It is a shape filter, not a confidence score. A standing adult is usually **0.25–0.60**; a person crouching, a seated reflection, a wide shadow or a vehicle fragment can exceed **1.0**. Enter **0** to disable it. Use **1.0** to reject only boxes at least as wide as they are tall, or **0.8** for stricter filtering on cameras that frequently see wide shadows or reflections. Do not set it below about **0.6** on overhead/fisheye cameras where people genuinely appear wide, or real visitors will be dropped.

## Footfall, tripwires and occupancy

Draw tripwires in the camera zone editor (**Cameras → Zones & Tripwires → Tripwires**). Each tripwire has two independent settings:

- **Alert direction** — which physical crossing raises a notification. Every crossing is still recorded as an event; the crossing against the alert arrow is saved with a **Counted only** badge and does not raise the unread badge or chime.
- **Count as IN** — which physical crossing is treated as an entry in **Facility Footfall & Live Occupancy**. The opposite crossing is counted as **OUT**.
- **Detect classes** — which object classes this tripwire reacts to. Select **Person only** on a security/footfall camera; select **Persons + vehicles**, **Vehicles only**, or **All classes** on a traffic camera. Classes not selected create no tripwire events, so a road tripwire cannot flood the Events page with every car.

A common setup is to point the tripwire across a doorway and set **Count as IN** to the direction a visitor moves when entering the site. Do not assume left-to-right: check the camera preview and pick the direction that matches entry. Changing **Count as IN** does not change which crossings alert; the two settings are separate. Setting **Alert direction** to one arrow therefore still produces both IN and OUT counts — only one of them notifies.

The Facility Footfall card has a camera selector and a camera-wise table (IN, OUT, Inside, Unclassified), so two tripwire cameras never have to be read as one combined figure. Choose **All tripwire cameras** for the site total or a single camera to update the cards, peak hour and 24-hour chart.

Only cameras with an enabled tripwire contribute IN/OUT counts. Events from cameras without a tripwire are excluded entirely, because a lobby or lift camera cannot observe an entry or exit. On a tripwire camera, a person event without a crossing direction is not guessed as IN — it is reported as **unclassified** under the footfall chart so legacy events cannot inflate the entry count. If OUT stays at zero, confirm the doorway camera has an enabled tripwire, confirm the entry crossing direction, then cross the line once in each direction and check that new events appear with IN and OUT the next day.

## Reports and exports

Events and Snapshots export to CSV or Excel. CSV has no fixed row cap. Excel places each event's snapshot thumbnail in the final column; large exports are capped by `EXPORT_MAX_IMAGE_EVENTS` to protect the board's memory.

## Storage, snapshots and videos

Overview and Snapshots show measured storage, not an estimate. The Overview cards report **Snapshot + Video** bytes with separate 📸 image and 🎬 video tags, and **SD Card Used** with real used/free/total capacity. Snapshots shows a chip for image bytes and count, video bytes and clip count, total media, and SD-card usage. Each event card carries the exact size of its JPEG, its MP4, and the sum for that event — even when only one snapshot exists.

Every event snapshot is stored beside its video clip in `runtime/snapshots/<year>/<month>/<day>/<camera>/`. Deleting a snapshot from the gallery, or deleting an event from Events, removes **both** the image and the video and frees that space immediately. If an older database record is missing its `clip_path`, the server still looks for the matching `.mp4` next to the `.jpg` and deletes it. Deleting a person's face reference only removes that face image; it does not remove events.

Cleanup runs hourly: events older than `retention_days` are pruned in small batches, orphaned media without a database row is removed after it is at least 24 hours old, and if the SD card exceeds `max_disk_usage_percent`, the oldest events are deleted until usage drops 5 points below the limit. Events from the last two hours are protected. When disk usage crosses the clip-pause threshold, video recording pauses while snapshots and detection continue. **Settings → Storage** controls these values; **Purge all data** on the same page requires the admin password and wipes events, detections, notifications, snapshots and clips.

The storage API is cached for 60 seconds so walking a large media tree does not burden the Pi. Viewing the Snapshots page forces a fresh count after a deletion.

## Models and search

Settings > AI Models has separate Helmet, Mask and Estimated Age switches, plus the original models. Hailo accelerates the compatible base HEF. The legacy checkpoints, PPE features, face recognition and age model run on CPU. A PyTorch file does not automatically run on Hailo.

Person & Vehicle defaults to YOLO11s on the Hailo NPU with the previous YOLOv8s detector kept as a selectable backup. Face Detection defaults to YuNet with the Intel Retail detector as backup. Use the **Model variant** selector on the model card; only the selected variant runs, so a backup never creates a second worker. See [detection models and variants](MODELS.md) for the full comparison, why the other nine slots were not swapped, and the rollback steps.

Slower models run in a background worker, with one pending current frame per camera. The base detector keeps running while these features execute. By default features are sampled about every 10 seconds per camera (clothing: 30 seconds); busy systems take longer. New confirmed events also queue analysis of their captured image, so model columns can finish after a brief visit ends. This queue is bounded to eight pending images; the health endpoint reports dropped jobs if overloaded. The default background duty budget is 35%, leaving cooling and camera headroom. Values are attached only when a detection overlaps the event subject; stale live-frame results are dropped. Event-image results remain valid for that captured image. A model or monitoring schedule disabled before analysis runs cancels that pending analysis.

On a five-camera Pi 5, 3–4 fps per camera plus the 35% background budget keeps the CPU below the thermal warning line. The thermal watchdog alerts at 79°C and clears 2°C below it. If the fan already runs at full speed and the temperature stays near 79°C, improve the heatsink/fan or enclosure airflow; software throttling cannot replace adequate cooling. Background analytics are delayed first when the board is busy; person detection and event capture continue.

Events shows separate model columns. **No detection**, **Between samples**, **Unavailable** and **Not recorded** have different meanings. Old events do not gain predictions retroactively. Age values are estimates, not verified ages. The percentage beside an age result is the face detection confidence, not confidence in the age estimate.

Search examples: `blue`, a registered name, `mask:on`, `mask:off`, `helmet:on`, `helmet:off`, `age:20-29`. Multiple terms are combined. Color is an approximate central-clothing color and can change under infrared/night lighting. Helmet means a safety hardhat class from the installed PPE model; other helmet types need site validation.

## Stop, start and restart

Open a Terminal on the board:

```sh
sudo systemctl status edge-rtsp-ai --no-pager
sudo systemctl restart edge-rtsp-ai
```

To stop monitoring use `sudo systemctl stop edge-rtsp-ai`. To start again use `sudo systemctl start edge-rtsp-ai`. To read recent errors use:

```sh
journalctl -u edge-rtsp-ai -n 100 --no-pager
```

The service restarts automatically after a crash. It also sends a watchdog heartbeat; if the AI worker thread dies while the dashboard process is still up, systemd restarts the whole unit within about three minutes instead of leaving the cameras unmonitored. Re-run `SERVICE_USER=pi bash scripts/install_service.sh` after updating to refresh the unit.

**Restart from the dashboard.** Settings → System → Restart Service uses systemd itself: the service stops on request and `Restart=always` starts it again within a few seconds. It needs no sudo and works with the hardened unit. If the message says the process was not started by systemd, the app was launched manually with `run_linux.sh`; stop it and start it again, or install the service so the button can work.

**Damaged database.** A power cut or a failing SD card can leave the SQLite file unreadable; the dashboard then reports `database disk image is malformed` when saving or purging. On every start the appliance runs a fast integrity check. If the file is damaged it is kept next to the database as `edge_rtsp.db.corrupt-<timestamp>`, readable rows are salvaged when the `sqlite3` tool is installed, and a clean database is created so detection and alerts keep working. Snapshots and clips are separate files and are not touched. Set `DB_AUTO_REPAIR=false` in `.env` only if you would rather the service refuse to start and restore a backup yourself.

## Backup and update

Back up `.env`, `config/local.yaml`, `data/`, custom `weights/`, and your HEF to a private drive. For a consistent simple backup, stop the service while copying the database and restart afterwards. Do not publish these private files. The deploy script also creates an on-device backup (config, `.env`, online SQLite backup, unit file) under `data/deploy-backups/` before each update and keeps the five most recent.

From a workstation, deploy the pushed `origin/main` and verify it:

```sh
python scripts/deploy_to_pi.py 192.168.1.11 pi
```

It refuses to overwrite uncommitted tracked changes on the Pi, fast-forwards the checkout, preserves `config/local.yaml`, installs changed dependencies, refreshes the service, and reports success only after `/readyz` returns 200. `config/local.yaml` is never touched by `git pull`.

Manual update fallback on the Pi:

```sh
cd ~/edge-rtsp-ai
git status --short
git pull --ff-only
git lfs pull
backend/.venv/bin/python -m pip install -r backend/requirements.txt
sudo systemctl restart edge-rtsp-ai
backend/.venv/bin/python scripts/check_device.py --running
```

If Git reports local changes or an error, preserve those changes and ask for help instead of resetting the folder. The built dashboard is included. Hard-refresh the browser after an update.

## Optional model installation

From the project folder, run the desired installers, then enable the feature in Settings:

```sh
backend/.venv/bin/python scripts/install_legacy_models.py
backend/.venv/bin/python scripts/install_face_models.py
backend/.venv/bin/python scripts/install_ppe_models.py
backend/.venv/bin/python scripts/install_age_model.py
sudo systemctl restart edge-rtsp-ai
```

Installers need Internet access. Detection runs locally afterwards. Age adds a roughly 345 MB model and substantial CPU/memory work; leave it off on a busy 4 GB board. See THIRD_PARTY_MODELS.md for sources and license declarations.
## Door state from a fixed camera

Open **AI Analytics → Camera Rules → Configure regions** on any camera.
Choose **Draw door region** or **Draw shutter region** to open a current
camera frame. Click around the opening, then right-click or select **Close outline**.
Choose **Freehand** if you prefer to drag. Select **Save region** to save
and close the popup. Choose the part of the opening that changes most
clearly between open and closed. To disable monitoring for an opening,
edit its region, select **Clear drawing**, then **Remove saved region**.
After drawing a new region, capture one reference in each position. Door and shutter
regions and calibrations are independent. The new calibration takes effect
after both positions are saved.

For batch calibration with saved images from the same stream and framing,
use the following command after saving the camera region.

```bash
backend/.venv/bin/python scripts/calibrate_door.py CAM08 \
  --open open-day.jpg open-night.jpg --closed closed-day.jpg closed-night.jpg
```

The calibration is stored locally under `DATA_DIR/door-state/`. Enable
**Door & shutter open / close** under **Settings > AI Models**. The toggle applies to
all calibrated cameras. Check the calibration with separate clips before
enabling notifications for a camera. The current state is shown under **AI
Analytics**. Open **Events → Doors & shutters** for confirmed transitions and their
snapshots. The first stable reading establishes a baseline, and uncertain
readings do not change it. Three matching samples are required for a
transition. Repeat calibration if the camera position, crop, or stream framing
changes. A very brief opening or an obscured doorway can go unrecorded.

### Validate detection changes

Label continuous passages and door transitions in representative day and IR clips. Include quiet clips, quick crossings, overlapping people, brief occlusions, glare, and previous false alarms. Run the same set before and after a release. Record each occurrence once, with its class and clip-relative time. Populate predictions with timestamped **events** from the same recording interval or a controlled replay. Frame-level observations from the CPU replay tool are diagnostic input and should not be counted as separate events.

Run the scorer with `python scripts/score_detection_events.py evaluation.json --tolerance 1`. The manifest is an array with one entry per clip. Each clip requires `id`, `mode` (day or ir), `duration_seconds`, `labels`, and `predictions`. Labels use `class`, `start`, and `end`. Predictions use `class` and `time`. Use one manifest per camera for per-camera scores. Include quiet clips with empty label arrays.

### Check site recovery and access

Use private tailnet access for routine camera and dashboard administration. For an existing public deployment, verify that email MFA works from a fresh session before distributing the public URL. Use the per-site read-only deploy key described in the README.

On a spare Pi, restore a private backup with its service stopped and notifications disabled on that isolated test device. Check that event counts, sample snapshots, and door calibration are present. Boot the spare Pi and check readiness, sign-in, recording, and an open/close cycle before enabling notification delivery or moving it to the site network.

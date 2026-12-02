# Detection models and variants

The appliance exposes 11 model slots. Each slot has exactly **one runner**.
A slot can offer two weight variants; selecting one unloads the other, so the
backup never becomes a duplicate worker. Everything below was checked against
the installed HailoRT 4.23 runtime on the Hailo-8 (26 TOPS) device. Hailo-8L
units use the matching `_h8l` HEF; the selector resolves the file
automatically from `HAILO_ARCH`/`hailortcli`.

## What runs on Hailo

| Slot | Active default | Backup | Runtime | Hailo NPU |
| --- | --- | --- | --- | --- |
| Person & Vehicle | **YOLO11s** (`yolov11s_h8.hef`, 45.1 mAP) | YOLOv8s (`yolov8s_h8.hef`, 43.9 mAP) | Hailo NMS | Yes |
| Animal & Pet | COCO detector (shares Person & Vehicle engine) | — | Hailo NMS | Yes |
| PPE & Safety Gear | Custom YOLOv8 (`ppe_best.hef`) | — | Hailo / PyTorch fallback | Yes |
| Face Detection | **YuNet** (OpenCV 2023) | Intel Retail 0004 | CPU | No |
| Age & Gender | Intel age-gender-retail-0013 | — | CPU | No |
| Emotion | OpenVINO emotion classifier | — | CPU | No |
| Weapon | Custom OpenVINO YOLO | — | CPU | No |
| Fire & Smoke | Custom OpenVINO YOLO | — | CPU | No |
| Fall Detection | Custom OpenVINO YOLO | — | CPU | No |
| Color Classifier | Custom OpenVINO classifier | — | CPU | No |
| Mask | Custom OpenVINO mask detector | — | CPU | No |

YOLO11s and YOLOv8s were compared from the Hailo Model Zoo v2.18 Hailo-8
tables. YOLO11s has the same 640×640 RGB input, the same 80 COCO class order
and the same `HAILO_NMS_BY_CLASS` output tensor shape `(80, 5, 100)`, so the
swap needs no post-processing change. The newer model is the default; the
previous YOLOv8s HEF remains installed as the rollback option.

Face Detection moved to YuNet because the identity pipeline already uses
YuNet + SFace and the 2018 Intel Retail 0004 detector misses more side and
small faces. The Intel model remains selectable as the backup.

## Why the other slots were not replaced

A model was only replaced when an open-source alternative was both
**demonstrably newer/better** and **runnable safely on this hardware**:

- Hailo Model Zoo has no precompiled weapon, fire/smoke, fall, mask,
  age/gender, emotion or color HEF. Moving those to the NPU would require
  compiling custom HEFs with Hailo DFC on an x86 Linux host, which cannot be
  done on the Pi.
- Fall detection is better solved with pose + temporal rules than another
  single-frame detector; that is a larger feature and was not swapped
  blindly.
- Weapon/fire models in public datasets have weak, site-specific recall. A
  swap without a validated site dataset would look newer but be less safe.
- YOLO26 HEFs (50.6 mAP for `yolo26m`) exist, but those HEFs export raw
  detection heads. This runtime only accepts HEFs with built-in NMS
  (`HAILO_NMS_BY_CLASS`). Do not switch to YOLO26 until raw-head
  post-processing is added and validated.

## Switching a variant from the dashboard

1. Open **Settings → AI Models**.
2. On a slot with more than one variant, use **Model variant** and select the
   recommended or backup entry.
3. The API saves the choice in `model_configs.<slot>.variant`, then reloads
   every runner once (needed because the Hailo device is shared). The card
   shows the runtime backend and the selected variant.
4. Only one variant per slot is loaded. The other files stay on disk and are
   listed as available for rollback.

Recommended validation after a swap: keep the backup installed, compare the
event and alert stream for 24–48 hours, and check `GET /api/v1/system/health`
for `hailo.active`, model errors and FPS. Roll back by selecting the backup
variant; no restart is required.

## API

- `GET /api/v1/models` — includes `variants`, `default_variant`,
  `selected_variant`, `active_variant` and runtime backend.
- `PUT /api/v1/models/{model_id}/variant` with `{"variant": "yolov8s"}` —
  selects one variant for the slot and hot-reloads the runners.
- `PUT /api/v1/models/{model_id}/backend` — `auto`, `hailo` or `cpu`.
- `PUT /api/v1/models/{model_id}/threshold` — confidence threshold.

Switching a model **off** still uses the enable/disable toggle. A variant
switch never enables a disabled slot.

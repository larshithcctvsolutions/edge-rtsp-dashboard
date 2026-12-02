# Hailo-8 NPU Hardware Acceleration & Model Conversion Guide

This guide details the hardware acceleration architecture of **SCANALITIX EDGE AI** on Raspberry Pi 5 with the **Hailo-8 (26 TOPS)** AI accelerator.

---

## 1. Current Model Acceleration Overview

By default, the system routes high-throughput vision models to the **Hailo-8 NPU (2ms latency)**, while secondary analytical models run on OpenVINO CPU:

| Model ID | Function | Current Acceleration | Hardware Backend |
| :--- | :--- | :--- | :--- |
| **`person_vehicle`** | Person & Vehicle Detection | **Hailo-8 NPU (2ms)** | `yolov11s_h8.hef` (backup: `yolov8s_h8.hef`) |
| **`person_hailo_hq`** | Dedicated Person & Gender HQ | **Hailo-8 NPU (2ms)** | `person-gender-640-highaccuracy.hef` |
| **`animal`** | Animal & Pet Detection (Cows, Dogs, Cats, Cattle) | **Hailo-8 NPU (2ms)** | Shares the active Person & Vehicle COCO HEF |
| **`ppe`** | Safety Gear (Helmet, Vest, Gloves, Shoes) | **Hailo-8 NPU (2ms)** | `ppe_best.hef` |
| **`helmet`** | Helmet Compliance Detection | **Hailo-8 NPU (2ms)** | `ppe_best.hef` |
| **`pose_estimation`** | 18-Keypoint Human Skeleton | **Hailo-8 NPU (2ms)** | `yolov8s_pose_h8.hef` |
| **`face_detection`** | Face Detection | CPU (YuNet default, Intel backup) | `yunet.onnx` / `face-detection-retail-0004.xml` |
| **`fire_smoke`** | Fire & Smoke Detection | OpenVINO CPU (Ready to compile) | `fire-smoke.xml` |
| **`weapon`** | Firearms & Stick Detection | OpenVINO CPU (Ready to compile) | `weapon.xml` |
| **`fall_detection`** | Fall Down & Tamper Detection | OpenVINO CPU (Ready to compile) | `fallDown.xml` |
| **`color_classifier`**| Dominant Garment/Object Color | OpenVINO CPU (Ready to compile) | `colorClassifire.xml` |
| **`attire_segmentation`**| Clothing Item Segmentation | OpenVINO CPU (Ready to compile) | `attireSegmentation.xml` |

---

## 2. Why Are Custom Models in OpenVINO / PyTorch Initially?

- **OpenVINO and PyTorch** execute on CPU cores using general-purpose matrix libraries (MKL, OpenBLAS).
- **Hailo-8** is a specialized hardware dataflow architecture. It does not run Python or standard graphs directly; it requires layers to be quantized into 8-bit integers (INT8) and mapped to hardware compute nodes as a compiled binary file called `.hef` (Hailo Executable Format).

---

## 3. How to Convert Any Model to Hailo `.hef`

Compilation requires the **Hailo Dataflow Compiler (DFC)**, which runs on an x86_64 PC (Windows WSL2 or Linux):

### Step A: Download Hailo Dataflow Compiler (Free)
1. Go to the [Hailo Developer Zone Software Downloads](https://hailo.ai/developer-zone/software-downloads/).
2. Create a free account or log in.
3. Download the **Hailo Dataflow Compiler** package:
   - Python Wheel: `hailo_dataflow_compiler-3.XX.X-py3-none-linux_x86_64.whl`
   - Or the **Hailo AI Software Suite Docker container**.

### Step B: Install in WSL2 or Linux
```bash
# Inside WSL2 Ubuntu or Linux x86_64:
pip install hailo_dataflow_compiler-3.XX.X-py3-none-linux_x86_64.whl
```

### Step C: Compile in One Command
Use our built-in compiler tool:
```bash
# Check status
python scripts/compile_to_hailo.py --status

# Compile any model to Hailo-8 HEF
python scripts/compile_to_hailo.py --model weights/fire-smoke-detection/fire-smoke.onnx --name fire_smoke --hw hailo8
```

The script will automatically:
1. Parse the ONNX network into Hailo graph (`.har`).
2. Quantize weights using Post-Training Quantization (PTQ).
3. Compile the network into a `.hef` binary file.
4. Place the `.hef` directly in `weights/<model-name>/`.

---

## 4. Enabling the New `.hef` in the System

Once a `.hef` file is generated, simply add or verify the path in `backend/app/ai/model_registry.py`:
```python
"fire_smoke": {
    "id": "fire_smoke",
    "name": "Fire & Smoke Detection",
    "hef_path": _wp("fire-smoke-detection", "fire_smoke.hef"),
    "model_type": "yolov8_coco",  # or custom
    ...
}
```
The surveillance pipeline will immediately route inference to the **Hailo-8 NPU**, running at 2 ms per frame with near-zero CPU load!

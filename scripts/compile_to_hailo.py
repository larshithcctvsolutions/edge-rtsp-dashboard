#!/usr/bin/env python3
"""
Hailo Model Conversion & Compilation Tool (Hailo-8 / Hailo-8L)
==============================================================

Automates the translation of vision models (PyTorch .pt, OpenVINO .xml, or ONNX)
into Hailo Executable Format (.hef) for the Hailo-8 NPU (26 TOPS).

Prerequisites:
  Hailo Dataflow Compiler (DFC) must be installed.
  DFC is provided by Hailo as a Python wheel or Docker container via
  https://hailo.ai/developer-zone/software-downloads/

Usage:
  # Check status of compiler and models
  python scripts/compile_to_hailo.py --status

  # Compile a model (example: PyTorch or ONNX to HEF)
  python scripts/compile_to_hailo.py --model weights/ppe-detection/best.pt --name ppe --hw hailo8
  python scripts/compile_to_hailo.py --model weights/fire-smoke-detection/fire-smoke.onnx --name fire_smoke
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"


def check_hailo_dfc():
    """Verify if Hailo Dataflow Compiler is installed in current Python environment."""
    try:
        from hailo_sdk_client import ClientRunner
        return True, "Python hailo_sdk_client (OK)"
    except ImportError:
        pass

    # Check CLI
    try:
        res = subprocess.run(["hailo", "--version"], capture_output=True, text=True)
        if res.returncode == 0:
            return True, f"Hailo CLI {res.stdout.strip()}"
    except FileNotFoundError:
        pass

    return False, "Not Installed"


def export_pt_to_onnx(pt_path: Path, output_onnx: Path, imgsz: int = 640):
    """Export Ultralytics YOLO .pt model to ONNX format."""
    print(f"[*] Exporting PyTorch model to ONNX: {pt_path} -> {output_onnx}")
    try:
        from ultralytics import YOLO
        model = YOLO(str(pt_path))
        exported_path = model.export(format="onnx", opset=11, imgsz=imgsz, simplify=True)
        if exported_path and Path(exported_path).exists():
            if Path(exported_path) != output_onnx:
                Path(exported_path).replace(output_onnx)
            print(f"[+] Successfully exported ONNX: {output_onnx}")
            return True
    except Exception as e:
        print(f"[x] ONNX export failed: {e}")
        return False
    return False


def compile_onnx_to_hef(onnx_path: Path, output_hef: Path, model_name: str, hw_arch: str = "hailo8", calib_dir: Path = None):
    """Compile an ONNX model to Hailo HEF using the Hailo Dataflow Compiler."""
    has_dfc, dfc_info = check_hailo_dfc()
    if not has_dfc:
        print("\n" + "=" * 70)
        print("  HAILO DATAFLOW COMPILER REQUIRED")
        print("=" * 70)
        print("The Hailo Dataflow Compiler (DFC) is required to compile models into .hef.")
        print("DFC runs on x86_64 Linux or Docker.")
        print("\nQuick Setup using Hailo Docker:")
        print("  1. Download the Hailo AI Software Suite Docker / DFC wheel from:")
        print("     https://hailo.ai/developer-zone/software-downloads/")
        print("  2. Run the Docker container or install in WSL2:")
        print("     pip install hailo_dataflow_compiler-*.whl")
        print(f"\nManual compilation commands for '{model_name}':")
        print(f"  hailo parser onnx {onnx_path} --hw-arch {hw_arch} --output-har-path {model_name}.har")
        print(f"  hailo optimize {model_name}.har --hw-arch {hw_arch} --output-har-path {model_name}_quant.har")
        print(f"  hailo compiler {model_name}_quant.har --hw-arch {hw_arch} --output-hef-path {output_hef}")
        print("=" * 70 + "\n")
        return False

    print(f"[*] Parsing ONNX model with Hailo Dataflow Compiler: {onnx_path}")
    har_path = output_hef.with_suffix(".har")
    quant_har_path = output_hef.with_name(f"{model_name}_quant.har")

    # Step 1: Parse
    parse_cmd = [
        "hailo", "parser", "onnx", str(onnx_path),
        "--hw-arch", hw_arch,
        "--output-har-path", str(har_path)
    ]
    res = subprocess.run(parse_cmd)
    if res.returncode != 0:
        print("[x] Hailo parser failed.")
        return False

    # Step 2: Optimize & Quantize
    opt_cmd = [
        "hailo", "optimize", str(har_path),
        "--hw-arch", hw_arch,
        "--output-har-path", str(quant_har_path)
    ]
    if calib_dir and calib_dir.exists():
        opt_cmd.extend(["--calib-set-path", str(calib_dir)])
    res = subprocess.run(opt_cmd)
    if res.returncode != 0:
        print("[x] Hailo optimization/quantization failed.")
        return False

    # Step 3: Compile
    compile_cmd = [
        "hailo", "compiler", str(quant_har_path),
        "--hw-arch", hw_arch,
        "--output-hef-path", str(output_hef)
    ]
    res = subprocess.run(compile_cmd)
    if res.returncode != 0:
        print("[x] Hailo compiler failed.")
        return False

    print(f"\n[+] Successfully compiled Hailo-8 HEF: {output_hef}!")
    return True


def list_status():
    """Print the current hardware acceleration status of all models in the project."""
    from app.ai.model_registry import MODEL_REGISTRY

    print("\n" + "=" * 80)
    print("  EDGE RTSP AI - MODEL ACCELERATION STATUS")
    print("=" * 80)
    print(f"{'Model ID':<22} {'Function':<28} {'Acceleration':<18} {'Weights Status'}")
    print("-" * 80)

    has_dfc, dfc_info = check_hailo_dfc()
    for mid, info in sorted(MODEL_REGISTRY.items()):
        name = info.get("name", mid)
        hef = info.get("hef_path")
        wp = info.get("weight_path")
        mtype = info.get("model_type", "")

        hef_exists = bool(hef and os.path.exists(hef))
        wp_exists = bool(wp and os.path.exists(wp))

        if hef_exists:
            accel = "Hailo-8 NPU (2ms)"
            status = f"HEF: {os.path.basename(hef)}"
        elif "openvino" in mtype and wp_exists:
            accel = "OpenVINO CPU"
            status = f"XML: {os.path.basename(wp)}"
        elif wp_exists:
            accel = "PyTorch CPU"
            status = f"PT: {os.path.basename(wp)}"
        else:
            accel = "Available"
            status = "Ready"

        print(f"{mid:<22} {name:<28} {accel:<18} {status}")

    print("-" * 80)
    print(f"Hailo Compiler SDK on this host: {dfc_info}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Compile vision models for Hailo-8 NPU")
    parser.add_argument("--status", action="store_true", help="Show acceleration status of all models")
    parser.add_argument("--model", type=str, help="Path to input model (.pt, .onnx, or .xml)")
    parser.add_argument("--name", type=str, help="Model name identifier")
    parser.add_argument("--hw", type=str, default="hailo8", choices=["hailo8", "hailo8l"], help="Target hardware architecture")
    parser.add_argument("--calib", type=str, help="Optional path to folder of calibration images")
    args = parser.parse_args()

    # Add backend to sys.path so app imports work
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

    if args.status or len(sys.argv) == 1:
        list_status()
        return 0

    if not args.model:
        print("[x] Error: specify --model <path> or use --status")
        return 1

    input_path = Path(args.model).resolve()
    if not input_path.exists():
        print(f"[x] Error: File not found: {input_path}")
        return 1

    model_name = args.name or input_path.stem
    output_dir = input_path.parent
    output_hef = output_dir / f"{model_name}.hef"

    onnx_file = input_path
    if input_path.suffix == ".pt":
        onnx_file = output_dir / f"{model_name}.onnx"
        if not onnx_file.exists():
            success = export_pt_to_onnx(input_path, onnx_file)
            if not success:
                return 1

    calib_path = Path(args.calib).resolve() if args.calib else None
    success = compile_onnx_to_hef(onnx_file, output_hef, model_name, hw_arch=args.hw, calib_dir=calib_path)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

import os
import sys
import glob
try:
    import openvino as ov
    core = ov.Core()
except Exception as e:
    print(f"OpenVINO import failed: {e}")
    sys.exit(1)

base_dir = "/home/pi/edge-rtsp-ai/weights" if os.path.exists("/home/pi/edge-rtsp-ai/weights") else os.path.abspath("weights")
xml_files = sorted(glob.glob(os.path.join(base_dir, "**/*.xml"), recursive=True))

print(f"Found {len(xml_files)} OpenVINO models in {base_dir}:")
for x in xml_files:
    rel = os.path.relpath(x, base_dir)
    try:
        model = core.read_model(x)
        inputs = [(inp.get_any_name() if inp.get_names() else "in", list(inp.shape) if inp.get_partial_shape().is_static else str(inp.get_partial_shape())) for inp in model.inputs]
        outputs = [(out.get_any_name() if out.get_names() else "out", list(out.shape) if out.get_partial_shape().is_static else str(out.get_partial_shape())) for out in model.outputs]
        print(f"\nModel: {rel}")
        print(f"  Inputs:  {inputs}")
        print(f"  Outputs: {outputs}")
    except Exception as exc:
        print(f"\nModel: {rel} -> ERROR: {exc}")

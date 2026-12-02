# Hardware and stability

## Raspberry Pi 5 with Hailo

13 TOPS is Hailo-8L; 26 TOPS is Hailo-8. Use the HEF compiled for the actual chip. Hailo support here requires the PCIe driver and matching HailoRT Python bindings. Official setup: https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html

The connected home Pi reports Hailo-8, HailoRT firmware 4.23.0, and about 16 GB installed RAM. The initial three-camera measurement was about 43% CPU and 73 degrees C while only the base model ran. Eight enabled custom models were failing; those initial readings cannot establish capacity with all features enabled.

Use active cooling, reliable power, wired Ethernet, and H.264 camera substreams around 640x360 or 640x480 for inference. Camera decoding still uses CPU even when inference uses Hailo. High-resolution H.265 main streams can dominate the workload. Use SSD storage for sustained event databases/snapshots, and a small UPS where power interruptions are common.

## Banana Pi M5, 4 GB

Use a supported 64-bit board OS and the CPU profile. Start with one camera, low resolution, and the base model at a low processing rate. Measure before adding a second camera. Four cameras with all models have not been validated and should not be promised on this board.

The standard M5 does not expose the Raspberry Pi AI HAT PCIe connection. A 40-pin GPIO header is not an equivalent connection. Manufacturer documentation: https://docs.banana-pi.org/en/BPI-M5/BananaPi_BPI-M5

## Improve accuracy and uptime

- Position an entrance camera to capture front-facing, well-lit faces at adequate size. Add reference faces from each camera and test lookalikes and simultaneous arrivals.
- Review labelled daytime/night-time examples; adjust per-model thresholds based on measured false and missed detections. Do not treat sample inference success as accuracy validation.
- Convert frequently used custom models to compatible, validated Hailo HEFs on a supported compilation workstation. Each model needs the correct postprocessing adapter and class mapping.
- Use fewer CPU features per camera and longer sampling intervals for expensive clothing or age estimates. These are descriptive features, not a substitute for fast person detection.
- Add a VPN or authenticated HTTPS reverse proxy for remote access. Keep camera passwords out of public repositories.
- Run a 24-hour soak test including crowded scenes, camera disconnect/reconnect, reboot, disk cleanup and a power recovery test before unattended production acceptance.

Dashboard application-busy percentage measures wall time spent executing a model, over the last minute. It is not hardware NPU utilization. The dashboard explicitly reports hardware utilization as unavailable when the runtime does not expose it.

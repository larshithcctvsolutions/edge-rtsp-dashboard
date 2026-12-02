# Third-party model sources

Models run locally. Optional binary weights are installed separately and are not added to Git. Installers pin revisions and verify SHA256 hashes.

- Face detection/embeddings: OpenCV Zoo YuNet (2023mar) and SFace (2021dec), revision `47534e27c9851bb1128ccc0102f1145e27f23f98`. Source and per-model license files: https://github.com/opencv/opencv_zoo/tree/47534e27c9851bb1128ccc0102f1145e27f23f98/models . The SFace folder declares Apache 2.0 and YuNet includes its license. Installation verifies the official LFS object hashes.
- Legacy runtime: official Ultralytics YOLOv5 revision `f9578796b8a64889aa9e66dc06914d19f40d338e`, https://github.com/ultralytics/yolov5 . Follow the upstream AGPL licensing terms. User-supplied PyTorch checkpoints are trusted executable model data; do not install arbitrary checkpoints into this service.
- Helmet/mask: Hansung Cho, https://huggingface.co/Hansung-Cho/yolov8-ppe-detection , revision `ac0027bd38bc619d5ce4f52b4cc01beb87d8b958`, SHA256 `2419700bbe3b8d38f9000655d9cf952a4bc93ef6c143baf8b49a0abde5d0760f`. Model card declares MIT; the Ultralytics runtime has its separate upstream license. Classes include Hardhat, NO-Hardhat, Mask, NO-Mask. Results need camera-specific validation, especially small/night-time faces.
- Age: ONNX Community conversion of abhilash88/age-gender-prediction, https://huggingface.co/onnx-community/age-gender-prediction-ONNX , revision `6c138f6454d37dd55e5d4648e23e1ec23844e705`, SHA256 `0c35c868ea8ffba6d5fe727c1a6b82d9da600e690342d58ca268270560e28304`. Model card declares Apache 2.0. The project uses only the estimated age output. Predictions are approximate and should not be used for age verification.

Keep upstream license and attribution requirements when distributing a product. The declarations above identify the publishers' model cards; they do not change the licenses of datasets, dependencies, or the existing custom models.

# ONNX-Only Edge Runtime

The edge runtime executes computer vision inference strictly through CPU-only `onnxruntime` with zero `torch` or `ultralytics` runtime dependencies. It loads a configurable YOLO-format `.onnx` model path and configurable YAML class-ID mappings for bird and veto classes so a pretrained COCO YOLOv11n model runs out of the box and custom fine-tuned models exported from a separate GPU host (such as a DGX Spark) drop in without changing pipeline code.

## Considered Options

- **Bundling PyTorch / Ultralytics on the edge host**: Rejected because of large image footprint, higher RAM/CPU overhead on x86_64/ARM64 Linux mini PCs or Raspberry Pi hosts, and tighter coupling between training and runtime environments.
- **CPU-only `onnxruntime` with configurable `.onnx` + class map**: Chosen to keep deployments lean, deterministic, and decoupled from training/export scripts.

## Consequences

- Model training and `.onnx` export stay outside this package's runtime dependency tree.
- Automated tests can construct minimal YOLO-shaped `.onnx` graphs using `onnx` as a dev-only dependency and run them through a real `onnxruntime.InferenceSession`.
- Any custom model must retain veto-class labels (`person`, `cat`, `dog`) alongside bird classes if **Safety Veto** protection is required.

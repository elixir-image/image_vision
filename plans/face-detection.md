# Face detection

**Status:** implemented (v0.2.0), 2026-12-11

`Image.FaceDetection` ships `detect/2`, `boxes/2`, `crop_largest/2` and `draw_boxes/3`, backed by YuNet 2023-March (MIT, about 340 KB). `crop_largest/2` is where `image_plug` hooks in face-aware cropping: `gravity: :face`, ImageKit `z-`, Cloudflare `face-zoom` and Cloudinary `e_pixelate_faces` can all use it once the `image_plug` interpreter passes detection results to its resize and pixelate operations. This document keeps the model research that led to the default.

## Conventions

The default model follows the same conventions as `Image.Background`, `Image.Detection` and `Image.Segmentation`:

* An ONNX export, loaded with Ortex, compiled only when `ImageVision.ortex_configured?()`.

* Hosted on HuggingFace under a stable namespace.

* A permissive licence (MIT or Apache 2.0, never AGPL).

* A sensible-defaults API: `detect/2` returns boxes, scores and landmarks.

## Candidates

* **YuNet (OpenCV), chosen** — [`opencv/face_detection_yunet`](https://huggingface.co/opencv/face_detection_yunet), an export of the [opencv_zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). About 340 KB, MIT, boxes plus five landmarks and a score, 320×320 input, real time on CPU, maintained by the OpenCV team. Small enough to ship in a Docker image without bloating the layer.

* **SCRFD, for higher accuracy** — [`onnx-community/scrfd_2.5g_bnkps`](https://huggingface.co/onnx-community/scrfd_2.5g_bnkps), or `scrfd_10g_bnkps` for servers. 3 MB to about 17 MB, MIT (InsightFace), the same output shape as YuNet, and slightly better mAP on WIDER FACE, especially for small or occluded faces. Selectable through the `:repo` and `:model_file` options.

* **BlazeFace (MediaPipe), ultra-light** — community exports of [MediaPipe BlazeFace](https://github.com/google/mediapipe) such as [`Xenova/blazeface`](https://huggingface.co/Xenova/blazeface). About 250 KB, Apache 2.0, boxes plus six landmarks. Good for front-facing portraits, worse than YuNet or SCRFD on group photos and occluded faces.

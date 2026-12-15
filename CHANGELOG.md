# Changelog

## [0.7.0] 2026-12-15

### Breaking changes

* `:exla` is an optional dependency, so a host that only uses the Ortex-backed modules no longer compiles EXLA. Hosts using `Image.Classification`, `Image.Captioning` or `Image.ZeroShot` add `{:exla, "~> 0.12"}` themselves.

## [0.6.0] 2026-12-14

### Breaking changes

* Every public function returns `{:ok, value}` or `{:error, %Image.Error{}}`, including `detect/2`, `segment/2`, `labels/2`, `classify/3`, `caption/2` and `mask/2`, which returned bare values. Bad input, a failed download or a failed inference is an error, never a raise.

* `Image.FaceDetection.crop_largest/2` returns `%Image.Error{reason: :no_face_detected}` instead of the bare `:no_face_detected` atom.

* Every result describes the picture the right way up: boxes, prompts, masks and cutouts of an image with an EXIF orientation tag are in the upright frame, and functions that draw or composite turn the image upright first. Call `Image.autorotate/1` before cropping with a box.

### Added

* A bang variant of every public function (`detect!/2`, `segment!/2`, `labels!/2`, …) that returns the value or raises `Image.Error`.

* `ImageVision.ModelRegistry` keeps loaded models in a supervised ETS table, replacing lazy `:persistent_term` writes. A host can own it with `runtime: false`; the README lists the applications to start and the release setting that needs.

* `mix image_vision.download_models --face` pre-downloads the YuNet face detection model, and a run with no flags now includes it.

### Changed

* Requires `image` 1.1.

* Options are checked against their documented type and range, so `min_score: "0.5"` or `opacity: 2` returns `:invalid_argument`. Such values raised, were passed on, or gave an empty result.

### Fixed

* A Bumblebee-backed call whose serving is not running on any connected node returns `:serving_not_started`, and one that stops during the call `:inference_failed`, instead of exiting. `compose_overlay/3` reports a failed overlay instead of skipping it.

* A model for another task returns `:inference_failed` or `:model_load_failed`, and a cache directory that cannot be written to, or a full disk, `:cache_dir_unavailable`. They raised, or returned the raw tensors as a result.

* A model download when the `:req` application is not started returns `:download_failed`, with a message that says so, instead of raising.

* An image with an EXIF orientation tag gets correct boxes, masks and overlays; they were scaled to the unrotated image. Classification, embedding, captioning and zero-shot see it the right way up.

* An animation or document opened with `pages: :all` is used as its first page, as when it is opened without that option. Detection, segmentation and background removal failed on it, and the other tasks described all of its pages stacked as one picture.

* `Image.Detection.draw_bbox_with_labels/3` draws a label as plain text. One with `&`, `<` or a control character failed with an XML parse error, and markup in a label was drawn as part of the picture.

* `Image.Segmentation.segment_panoptic/2` also limits the long side of the model's input to 1333 pixels, as the model was trained. A 3000 x 100 image takes under a second instead of over a minute, and scores change for images longer than 5:3.

* Declares `nx_image` as a dependency, so `Image.Segmentation` and `Image.Background` work without Bumblebee. Builds without Bumblebee no longer warn.

* `Image.FaceDetection` letterboxes instead of stretching to the model's square input, so it finds faces in images wider or taller than about 2:1, with boxes of the right shape. Images far from square are also searched in up to 24 overlapping tiles, so small faces are found at full resolution.

* The ONNX-backed modules convert and post-process tensors on Nx's default backend instead of `Nx.BinaryBackend`. With EXLA configured, a face detection pass drops from about 400 ms to 30 ms.

## [0.5.0] 2026-12-11

### Breaking changes

* Requires `image ~> 1.0`, so errors from `image` are `%Image.Error{}` structs with atom reasons. Projects still on Image 0.x stay on `image_vision` 0.4.

### Changed

* Caps `fine` at `~> 0.1.6`, so EXLA 0.13 (the newest EXLA that Ortex's Nx requirement allows) compiles on a fresh resolution.

* Drops the `:plug` dependency, which `color` 1.2 no longer needs to compile.

* `json_polyfill` is now a dev and test dependency only, as in `image` and `color`. On OTP 26, add `{:json_polyfill, "~> 0.2 or ~> 1.0"}` to your own deps.

### Fixed

* `Image.Classification.classifier/1` and `embedder/1` return `{:error, reason}` when the featurizer fails to load, instead of raising `MatchError`.

## [0.4.0] 2026-05-23

### Updated

* Loosen the default crop in face detection.

## [0.3.0] 2026-05-21

### Updated

* Update `nx` and `exla` to `~> 0.12`.

## [0.2.0] 2026-05-02

### Added

* **`Image.FaceDetection`** — fast face detection with bounding boxes, confidence scores, and the five canonical facial landmarks (right eye, left eye, nose tip, right mouth corner, left mouth corner). Default model is [YuNet 2023-March](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) hosted at [`opencv/face_detection_yunet`](https://huggingface.co/opencv/face_detection_yunet) — MIT licensed, ~340 KB on disk, real-time on CPU. Functions: `detect/2`, `boxes/2`, `crop_largest/2`, `draw_boxes/3`. The `crop_largest/2` helper is the wire-in point for face-aware crop bias used by sibling `image_plug` (`gravity: :face`, ImageKit `z-`, Cloudflare `face-zoom`).

* **`Image.Background`** — class-agnostic foreground/background separation. `remove/2` returns the input image with the background made transparent (alpha mask applied); `mask/2` returns the foreground mask alone for custom compositing. Default model is [BiRefNet lite](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) (MIT, ~210 MB), powered by Ortex.

* **`Image.Captioning`** — natural-language description of an image. `caption/2` returns a string like `"a man riding a horse with a bird of prey"`. Default model is [BLIP base](https://huggingface.co/Salesforce/blip-image-captioning-base) (BSD-3-Clause, ~990 MB), powered by Bumblebee. Heavy enough that it is not autostarted by default; configure `autostart: true` or add the child spec to your supervisor.

* **`Image.ZeroShot`** — classify an image against arbitrary labels you supply at call time, no retraining. `classify/3` returns `[%{label, score}]` sorted descending; `label/3` returns just the best label; `similarity/3` computes CLIP-space cosine similarity between two images. Default model is [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (MIT, ~600 MB), powered by Bumblebee. Default prompt template `"a photo of {label}"` boosts accuracy on bare-noun labels; override or disable as needed.

* New flags `--background`, `--caption`, and `--zero-shot` for `mix image_vision.download_models` to pre-fetch the new defaults.

### Changed

* The `:files` list in `mix.exs` now ships `logo.jpg` so the docs render the project logo on hexdocs.pm.

See the [README](https://github.com/elixir-image/image_vision/blob/v0.2.0/README.md) for the full feature list and the [background](https://github.com/elixir-image/image_vision/blob/v0.2.0/guides/background.md), [captioning](https://github.com/elixir-image/image_vision/blob/v0.2.0/guides/captioning.md), and [zero-shot](https://github.com/elixir-image/image_vision/blob/v0.2.0/guides/zero_shot.md) guides for detail on the new tasks.

## ImageVision v0.1.0

`image_vision` is a thin, opinionated wrapper around the Elixir ML ecosystem (Bumblebee, Ortex, Nx) that sits next to the [`image`](https://hex.pm/packages/image) library. It exposes three vision tasks through a small API designed for developers who are not ML experts: pass a `t:Vix.Vips.Image.t/0` in, get useful results out. Strong, permissively-licensed defaults handle model selection, backend configuration, and weight downloads automatically.

### Highlights

* **Image classification** via `Image.Classification.classify/2` and `Image.Classification.labels/2` — returns ImageNet-1k labels with confidence scores. Default model is `facebook/convnext-tiny-224` (Apache 2.0, ~110 MB), powered by Bumblebee.

* **Image embeddings** via `Image.Classification.embed/2` — returns a 768-dim feature vector suitable for similarity search, clustering, or as input to a downstream classifier. Default model is `facebook/dinov2-base` (Apache 2.0, ~340 MB).

* **Object detection** via `Image.Detection.detect/2` — returns bounding boxes with class labels and scores across the 80 COCO classes. Default model is `onnx-community/rtdetr_r50vd` (Apache 2.0, ~175 MB), an NMS-free real-time transformer detector that beats YOLOv8 on COCO without YOLO's AGPL licensing constraints.

* **Promptable segmentation** via `Image.Segmentation.segment/2` — point, box, or multi-point prompts produce precise pixel masks via SAM 2. Default model is `SharpAI/sam2-hiera-tiny-onnx` (Apache 2.0, ~150 MB encoder + decoder).

* **Panoptic segmentation** via `Image.Segmentation.segment_panoptic/2` — every region in the image gets a class label across 133 COCO panoptic categories (things and stuff). Default model is `Xenova/detr-resnet-50-panoptic` (Apache 2.0, ~175 MB). Includes a baked-in canonical COCO panoptic id→label map so common stuff classes resolve correctly even on repos with incomplete `config.json` entries.

* **Result composition helpers** that return `t:Vix.Vips.Image.t/0` directly: `Image.Detection.draw_bbox_with_labels/3` (configurable opacity, stroke width, font size, palette), `Image.Segmentation.compose_overlay/3` (colour-coded overlay of all panoptic segments), and `Image.Segmentation.apply_mask/2` (mask as alpha channel for cutouts).

* **Automatic model weight management** via `ImageVision.ModelCache` — ONNX weights download from HuggingFace on first call and cache on disk. Cache directory is configurable via `config :image_vision, :cache_dir, ...`; defaults to an XDG-compliant per-user cache. Bumblebee weights use Bumblebee's own HF cache.

* **`mix image_vision.download_models`** task pre-fetches every default model so first-call latency is eliminated and the library can run offline. Pass `--classify`, `--detect`, or `--segment` to limit scope. Honours user overrides for the Bumblebee classifier and embedder.

* **Optional ML dependencies** — `:bumblebee`, `:nx`, and `:ortex` are all `optional: true` in `mix.exs`. The library compiles cleanly without them; each task module is compile-time gated on its underlying runtime so you only pay for what you use.

* **Strong, opinionated defaults** chosen for permissive licensing (Apache 2.0 / MIT only — no AGPL/GPL, no non-commercial), reasonable size (<500 MB), broad applicability, and proven quality. Power users can override every default through options or app config.

See the [README](https://github.com/elixir-image/image_vision/blob/v0.1.0/README.md) for installation, prerequisites (toolchain, disk space, Livebook Desktop), and quick-start examples. The [classification](https://github.com/elixir-image/image_vision/blob/v0.1.0/guides/classification.md), [detection](https://github.com/elixir-image/image_vision/blob/v0.1.0/guides/detection.md), and [segmentation](https://github.com/elixir-image/image_vision/blob/v0.1.0/guides/segmentation.md) guides cover each task in depth, including how to swap in alternative models.

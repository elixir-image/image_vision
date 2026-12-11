# TODO

The work planned for `image_vision`. Design documents are under [plans/](plans/).

## Open

* [ ] **Replace the lazy `:persistent_term` model caches** — every Ortex model, the panoptic labels and the zero-shot serving are written to `:persistent_term` on first use, which is a node-wide GC per write. Keep them in an ETS table owned by a supervised process instead, which a host can own.

* [ ] **Return errors instead of raising** — the preprocess and draw paths use bang calls and `{:ok, _} =` matches, and `ImageVision.ModelCache` raises when a download fails, so bad input or a failed download raises instead of returning `{:error, _}`.

* [ ] **Check the build without optional dependencies in CI** — add a `mix compile --no-optional-deps --warnings-as-errors` step so the compile-time gating on Bumblebee and Ortex stays correct.

* [ ] **Pre-download the face detection model** — `mix image_vision.download_models` has no flag for the YuNet model used by `Image.FaceDetection`.

## In progress

* [ ] **Support Image 1.0** — release 0.5.0 requiring `image ~> 1.0`. The requirement, credo fixes, CI, README and livebooks have landed.

## Deferred

* [ ] **Pose estimation** — MediaPipe Pose or RT-Pose, for pose-aware cropping of sports and fashion imagery. Niche; revive if a consumer asks for it.

* [ ] **OCR-aware detection** — expose "where are the text regions" in the style of `Image.FaceDetection`. Probably belongs in `image_ocr` itself.

* [ ] **Aesthetic-quality scoring** — rate composition, sharpness and exposure to pick the best frame or variant. Waiting for a NIMA or MUSIQ variant with a clean ONNX export and a permissive licence.

## Done

* [x] **Add `Image.FaceDetection`** — YuNet face boxes, landmarks and face-aware crops. 2026-05-02, v0.2.0. Research in [plans/face-detection.md](plans/face-detection.md).

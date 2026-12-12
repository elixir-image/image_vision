# ImageVision

`ImageVision` is a simple, opinionated image vision library for Elixir. It sits alongside the [`image`](https://hex.pm/packages/image) library and answers common questions about an image — **what's in it**, **where are the objects**, **which pixels belong to which object**, **what's the foreground**, **describe it in words**, **does it match these labels** — with strong defaults and no ML expertise required.

## Features

* **Classification** — `Image.Classification.labels/2` names what is in an image, and `Image.Classification.embed/2` returns a feature vector for similarity search.

* **Object detection** — `Image.Detection.detect/2` returns labelled bounding boxes, and `Image.Detection.draw_bbox_with_labels/3` draws them.

* **Segmentation** — `Image.Segmentation.segment/2` isolates the object at a point or in a box, and `Image.Segmentation.segment_panoptic/2` labels every region of an image.

* **Background removal** — `Image.Background.remove/2` cuts out the foreground of any image, whatever its class.

* **Face detection** — `Image.FaceDetection.detect/2` returns face boxes and five facial landmarks, and `Image.FaceDetection.crop_largest/2` crops to the largest face.

* **Captioning** — `Image.Captioning.caption/2` describes an image in a sentence.

* **Zero-shot classification** — `Image.ZeroShot.classify/3` scores an image against labels you supply, with no retraining.

* **Strong defaults** — one permissively licensed model per task, downloaded and cached on first use.

## Supported Elixir and OTP versions

`image_vision` supports **Elixir 1.17** and later on **OTP 26** and later.

On OTP 26, also add the [json_polyfill](https://hex.pm/packages/json_polyfill) package, `{:json_polyfill, "~> 0.2 or ~> 1.0"}`: it provides the OTP 27 `:json` module that `Image.Segmentation.segment_panoptic/2` and the `color` dependency use. OTP 27 and later need no extra dependency.

## Installation

Add `:image_vision` to `mix.exs` along with whichever optional ML runtime the tasks you use need:

```elixir
def deps do
  [
    {:image_vision, "~> 0.6"},

    # Required for Image.Classification, Image.Captioning and Image.ZeroShot
    {:bumblebee, "~> 0.7"},

    # Required for Image.Detection, Image.Segmentation, Image.Background
    # and Image.FaceDetection
    {:ortex, "~> 0.1"}
  ]
end
```

`:bumblebee` and `:ortex` are optional: omit either one and the modules that need it are not compiled. `:nx` and `:exla` are dependencies of `image_vision` itself, so they need no entry of their own, except with `runtime: false` (see [Loaded models](#loaded-models)).

## Quick start

The examples use the images in the repository's `test/support/images/` directory. `Image.Classification` and `Image.Captioning` need their servings started first; see [Configuration](#configuration).

```elixir
# Classification — what is in this image?
iex> car = Image.open!("test/support/images/lamborghini-forsennato-concept.jpg")
iex> Image.Classification.labels(car)
{:ok, ["sports car", "sport car"]}

# Detection — where are the objects and what are they?
iex> meetup = Image.open!("test/support/images/elixir_warsaw_meetup.png")
iex> {:ok, detections} = Image.Detection.detect(meetup)
iex> hd(detections)
%{label: "laptop", score: 0.961, box: {170, 323, 831, 612}}

# Draw bounding boxes on the image
iex> {:ok, annotated} = Image.Detection.draw_bbox_with_labels(detections, meetup)

# Segmentation — which pixels belong to which object?
iex> {:ok, segments} = Image.Segmentation.segment_panoptic(meetup)
iex> Enum.map(segments, & &1.label)
["cup", "person", "person", "chair", "laptop", "chair", "wall-other-merged", "person", ...]

# Colour-coded overlay of all segments
iex> {:ok, overlay} = Image.Segmentation.compose_overlay(meetup, segments)

# Promptable segmentation — isolate the object at a specific point
iex> puppy = Image.open!("test/support/images/puppy.webp")
iex> {:ok, %{mask: mask}} = Image.Segmentation.segment(puppy, prompt: {:point, 650, 433})
iex> {:ok, cutout} = Image.Segmentation.apply_mask(puppy, mask)

# Embedding — 768-dim feature vector for similarity search
iex> Image.Classification.embed(puppy)
{:ok,
 #Nx.Tensor<
   f32[768]
   [0.0935, -1.1350, -0.4464, 1.8722, ...]
 >}

# Background removal — class-agnostic foreground cutout
iex> {:ok, cutout} = Image.Background.remove(puppy)

# Face detection — bounding boxes + 5 facial landmarks
iex> portrait = Image.open!("test/support/images/jose.png")
iex> {:ok, [%{box: _, score: _, landmarks: _} | _]} = Image.FaceDetection.detect(portrait)
iex> {:ok, cropped_to_face} = Image.FaceDetection.crop_largest(portrait, padding: 0.2)

# Image captioning — natural-language description
iex> Image.Captioning.caption(puppy)
{:ok, "a small dog is sitting in the tall grass"}

# Zero-shot classification — your labels, no retraining required
iex> Image.ZeroShot.classify(puppy, ["a dog", "a cat", "a horse"])
{:ok, [%{label: "a dog", score: 0.993}, %{label: "a horse", score: 0.005}, %{label: "a cat", score: ...}]}
```

## Prerequisites

For the vast majority of users on Linux x86_64, macOS (Intel and Apple Silicon), and Windows x86_64, **no native toolchain is required**. The libraries used here ship precompiled native binaries for those platforms and `mix deps.get` is all you need.

If your platform isn't covered by precompiled binaries — uncommon Linux distros, ARM Linux, glibc mismatches — you'll need:

* **A Rust toolchain** for `:ortex` (the ONNX runtime wrapper used by detection and segmentation) and for `:tokenizers` (pulled in transitively by `:bumblebee`). Install via [rustup](https://rustup.rs):

  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```

* **A C compiler** for `:vix` (the libvips wrapper used by `:image`). On Linux install `build-essential` (Debian/Ubuntu) or `gcc` (Fedora/RHEL); on macOS install Xcode Command Line Tools (`xcode-select --install`).

* **`libvips`** if you need advanced libvips features beyond what the precompiled NIF includes. On macOS: `brew install vips`. On Linux: your distro's `libvips-dev` / `vips-devel` package. Most users don't need this.

If you see Cargo or `cc` errors during `mix deps.compile`, you've likely landed on a platform without precompiled coverage — install the toolchain above and re-run.

### Disk space and first-call latency

Model weights are downloaded on first call and cached on disk. Across all default models the total is approximately:

| Task | Default model | Size |
|---|---|---|
| Classification | `facebook/convnext-tiny-224` | ~110 MB |
| Embedding | `facebook/dinov2-base` | ~340 MB |
| Detection | `onnx-community/rtdetr_r50vd` | ~175 MB |
| Segmentation (SAM 2) | `SharpAI/sam2-hiera-tiny-onnx` | ~150 MB |
| Segmentation (panoptic) | `Xenova/detr-resnet-50-panoptic` | ~175 MB |
| Background removal | `onnx-community/BiRefNet_lite-ONNX` | ~210 MB |
| Face detection | `opencv/face_detection_yunet` | ~340 KB |
| Captioning | `Salesforce/blip-image-captioning-base` | ~990 MB |
| Zero-shot classification | `openai/clip-vit-base-patch32` | ~605 MB |

The first call to each task therefore appears to "hang" while weights download — that's expected, not a bug.

To pre-download all default models before first use (recommended for production deployments and CI):

```bash
mix image_vision.download_models
```

Pass `--classify`, `--detect`, `--face`, `--segment`, `--background`, `--caption`, or `--zero-shot` to limit scope.

### Livebook Desktop

Livebook Desktop launches as a GUI application and **does not inherit your shell's `PATH`**. Tools installed via `rustup`, `mise`, `asdf`, or Homebrew aren't visible to it by default — even if `cargo` works fine in your terminal.

If you hit "cargo: command not found" or similar during `Mix.install` inside Livebook Desktop, create `~/.livebookdesktop.sh` and add the relevant directories to `PATH`. A reasonable starting point:

```bash
# ~/.livebookdesktop.sh

# Rust (rustup)
export PATH="$HOME/.cargo/bin:$PATH"

# Homebrew (Apple Silicon)
export PATH="/opt/homebrew/bin:$PATH"

# mise — uncomment if you use it
# eval "$(mise activate bash)"

# asdf — uncomment if you use it
# . "$HOME/.asdf/asdf.sh"
```

Restart Livebook Desktop after creating this file. See the [Livebook Desktop documentation](https://github.com/livebook-dev/livebook/blob/main/README.md#livebook-desktop) for details.

## Default models

All models are permissively licensed. Weights are downloaded automatically on first call and cached on disk — no manual setup required.

| Task | Model | License | Size |
|---|---|---|---|
| Classification | [`facebook/convnext-tiny-224`](https://huggingface.co/facebook/convnext-tiny-224) | Apache 2.0 | ~110 MB |
| Embedding | [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) | Apache 2.0 | ~340 MB |
| Object detection | [`onnx-community/rtdetr_r50vd`](https://huggingface.co/onnx-community/rtdetr_r50vd) | Apache 2.0 | ~175 MB |
| Promptable segmentation | [`SharpAI/sam2-hiera-tiny-onnx`](https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx) | Apache 2.0 | ~150 MB |
| Panoptic segmentation | [`Xenova/detr-resnet-50-panoptic`](https://huggingface.co/Xenova/detr-resnet-50-panoptic) | Apache 2.0 | ~175 MB |
| Background removal | [`onnx-community/BiRefNet_lite-ONNX`](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX) | MIT | ~210 MB |
| Face detection | [`opencv/face_detection_yunet`](https://huggingface.co/opencv/face_detection_yunet) | MIT | ~340 KB |
| Captioning | [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base) | BSD-3-Clause | ~990 MB |
| Zero-shot classification | [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) | MIT | ~605 MB |

## Configuration

### Tensor backend

Images are converted to tensors, and model outputs post-processed, on Nx's default backend. Set it to EXLA, which `image_vision` already depends on, in `config/config.exs`:

```elixir
config :nx, default_backend: EXLA.Backend
```

Without it, Nx uses its pure-Elixir `Nx.BinaryBackend`, and the tensor work around each model call runs far slower: a face detection pass takes about 400 ms instead of 30 ms.

### Model cache

ONNX model weights are cached in a per-user directory by default (`~/.cache/image_vision` on Linux, `~/Library/Caches/image_vision` on macOS). Override in `config/runtime.exs`:

```elixir
config :image_vision, :cache_dir, "/var/lib/my_app/models"
```

### Loaded models

Each task loads its model on first use and keeps it in `ImageVision.ModelRegistry`, a process the `:image_vision` application starts and supervises. Nothing needs configuring.

To own that process yourself, set the dependency to `runtime: false`. Mix then starts neither `:image_vision` nor the applications only it depends on, and leaves `:image_vision` out of releases, so `mix.exs` has to name them:

```elixir
# mix.exs
def project do
  [
    # ...
    releases: [my_app: [applications: [image_vision: :load]]]
  ]
end

def application do
  [
    mod: {MyApp.Application, []},
    extra_applications: [:logger, :exla, :image, :req]
  ]
end

defp deps do
  [
    {:image_vision, "~> 0.6", runtime: false}
    # :bumblebee and :ortex as above, without `runtime: false`
  ]
end
```

Then add the registry, and the servings you use, to your own supervision tree. They are not autostarted with `runtime: false`:

```elixir
# application.ex
children = [
  ImageVision.ModelRegistry,
  Image.Classification.classifier()
]
```

Each application has to be started before your own:

* **`:exla`** — runs the Bumblebee models, and the tensor work when it is the default backend. Without it, a serving in your `children` stops your application from booting, and calls exit with "no process" for `EXLA.Client`.

* **`:req`** — downloads the ONNX models. Without it, the first download returns an error with the reason `:download_failed`.

* **`:image`** — starts the process and the applications that `image` itself relies on, such as `:vix`.

The `releases:` entry adds `:image_vision` to the release without starting it. Without it, the release fails to boot because `ImageVision.ModelRegistry` does not exist.

### Classification serving

`Image.Classification` runs a supervised [Bumblebee](https://hex.pm/packages/bumblebee) serving. It does not autostart by default. Start it in your application's supervision tree:

```elixir
# application.ex
def start(_type, _args) do
  children = [
    Image.Classification.classifier(),
    Image.Classification.embedder()   # omit if you do not need embeddings
  ]

  Supervisor.start_link(children, strategy: :one_for_one)
end
```

Or enable autostart via config so `ImageVision.Supervisor` handles it:

```elixir
# config/runtime.exs
config :image_vision, :classifier, autostart: true
```

To use a different model:

```elixir
config :image_vision, :classifier,
  model: {:hf, "facebook/convnext-large-224-22k-1k"},
  featurizer: {:hf, "facebook/convnext-large-224-22k-1k"},
  autostart: true
```

## Documentation

* **[Overview](https://hexdocs.pm/image_vision/overview.html)** — the four task families (classification, detection, segmentation, description), a table mapping what you want to the module that does it, worked recipes, and composing tasks (face-aware crops, background swap, visual search, custom-taxonomy moderation).

* **[Classification](https://hexdocs.pm/image_vision/classification.html)** — classifying images and computing embeddings.

* **[Detection](https://hexdocs.pm/image_vision/detection.html)** — bounding-box object detection.

* **[Face detection](https://hexdocs.pm/image_vision/face_detection.html)** — face boxes, landmarks and face-aware crops.

* **[Segmentation](https://hexdocs.pm/image_vision/segmentation.html)** — promptable and panoptic segmentation.

* **[Background removal](https://hexdocs.pm/image_vision/background.html)** — class-agnostic foreground cutout.

* **[Captioning](https://hexdocs.pm/image_vision/captioning.html)** — natural-language image descriptions.

* **[Zero-shot classification](https://hexdocs.pm/image_vision/zero_shot.html)** — classifying against arbitrary labels with CLIP.

The full API documentation is on [HexDocs](https://hexdocs.pm/image_vision).

## License

`image_vision` is licensed under the Apache License 2.0; see [LICENSE.md](https://github.com/elixir-image/image_vision/blob/v0.6.0/LICENSE.md).

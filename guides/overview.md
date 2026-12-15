# Computer-vision tasks at a glance

`image_vision` ships seven public modules, each wrapping a different ONNX or Bumblebee-served model. This guide is a map: it explains which module solves which kind of problem, shows the call shape for each, and points you at the per-module guides for the depth.

Four task families cover everything in the library:

* **Classification** — "what is this image about?". Returns a list of labels.

* **Detection** — "where are the things?". Returns bounding boxes plus labels.

* **Segmentation** — "which pixels belong to which thing?". Returns pixel masks.

* **Description** — "what's happening in this image, in words?". Returns a natural-language sentence.

Most computer-vision tasks reduce to one of these four. Some applications — face-aware crops, background removal, content moderation — stitch two or three together.

## The decision table

| You want… | Use | Returns |
|---|---|---|
| One-line label for what's in the image | `Image.Classification.labels/2` | `{:ok, ["Blenheim spaniel"]}` |
| Embedding vector for similarity / search | `Image.Classification.embed/2` | `{:ok, Nx.Tensor}` (768-dim by default) |
| Classify against custom labels (no retraining) | `Image.ZeroShot.classify/3` | `{:ok, [%{label: "cat", score: 0.92}, …]}` |
| Bounding boxes around every detected object | `Image.Detection.detect/2` | `{:ok, [%{box: {x, y, w, h}, label: "dog", score: 0.87}, …]}` |
| Bounding boxes around every face (plus landmarks) | `Image.FaceDetection.detect/2` | `{:ok, [%{box: …, score: …, landmarks: [{x, y}, …]}, …]}` |
| Cut out a specific object from a click or box | `Image.Segmentation.segment/2` | `{:ok, %{mask: …, score: …}}` |
| Class-labeled regions for the whole scene | `Image.Segmentation.segment_panoptic/2` | `{:ok, [%{label: "sky", mask: …}, …]}` |
| Extract just the foreground subject | `Image.Background.remove/2` | `{:ok, image}` with alpha |
| Natural-language caption for the image | `Image.Captioning.caption/2` | `{:ok, "a dog sitting on a park bench"}` |

The same `t:Vix.Vips.Image.t/0` is the input for everything; the modules differ only in what they extract from it.

Every result describes the picture the right way up. A photo with an EXIF orientation tag, as phones usually store them, is turned upright before the model sees it, and boxes, prompts, masks and cutouts are in the coordinates of the upright picture. The functions that draw or composite turn the image upright too; call `Image.autorotate/1` on it yourself before using a box or a mask with any other function, such as `Image.crop/5`.

Every result is about one picture. An animated GIF or a PDF opened with `pages: :all` holds every page, and only the first is used. To use them all, split it with `Image.extract_pages/1` and call the task on each page.

## Classification — "what is this image about?"

`Image.Classification` runs an ImageNet-trained backbone (ConvNeXt by default) and returns the top labels. It's the cheapest task in the library — fast inference, small model, no per-pixel work — so it's a good first reach for content tagging, search indexing, or anything that needs a coarse "what kind of image is this?" signal. It runs in a serving that has to be started first; see [Servings](#servings).

```elixir
puppy = Image.open!("test/support/images/puppy.webp")

Image.Classification.labels(puppy, min_score: 0.2)
#=> {:ok, ["Blenheim spaniel"]}

Image.Classification.labels(puppy, min_score: 0.1)
#=> {:ok, ["Blenheim spaniel", "Sussex spaniel", "cocker spaniel", "English cocker spaniel", "cocker"]}
```

For similarity search — "find me other images that look like this" — use `embed/2` instead. It uses a second model, DINOv2, in a serving of its own, and returns a feature vector as an `Nx.Tensor`, which you can dot-product against pre-computed embeddings of your library:

```elixir
{:ok, query_vec} = Image.Classification.embed(puppy)
# Compare against pre-stored vectors via cosine similarity, etc.
```

When ImageNet's 1000 categories don't cover your labels — "branded vs non-branded", "indoor vs outdoor", "edited vs unedited" — reach for `Image.ZeroShot` instead. It uses CLIP to classify against arbitrary labels you supply at request time:

```elixir
Image.ZeroShot.classify(puppy, ["a dog", "a cat", "a horse"])
#=> {:ok, [%{label: "a dog", score: 0.993...}, %{label: "a horse", score: 0.004...}, …]}
```

CLIP is heavier than ConvNeXt (a vision transformer plus a text transformer) but the labels are free-form, which makes it the right tool for any taxonomy you didn't train against.

See [`classification.md`](classification.md) and [`zero_shot.md`](zero_shot.md) for the full API surface.

## Detection — "where are the things?"

`Image.Detection` and `Image.FaceDetection` both return bounding boxes; they differ in what they look for and how rich the per-box metadata is.

`Image.Detection` uses RT-DETR (real-time detection transformer) trained on COCO, so it knows ~80 object categories — people, vehicles, animals, household items, food. Box plus label plus confidence:

```elixir
meetup = Image.open!("test/support/images/elixir_warsaw_meetup.png")

Image.Detection.detect(meetup)
#=> {:ok,
#=>  [
#=>    %{label: "laptop", box: {170, 323, 831, 612}, score: 0.9610008597373962},
#=>    %{label: "cup", box: {140, 593, 196, 153}, score: 0.9338346123695374},
#=>    %{label: "person", box: {993, 373, 269, 476}, score: 0.8782752156257629},
#=>    ...
#=>  ]}
```

`Image.FaceDetection` uses YuNet, a much smaller and faster model specialised for faces. The trade-off: only one class (faces), but you also get five-point landmarks (eyes, nose, mouth corners) per box:

```elixir
portrait = Image.open!("test/support/images/jose.png")

Image.FaceDetection.detect(portrait)
#=> {:ok,
#=>  [
#=>    %{
#=>      box: {88, 30, 67, 99},
#=>      score: 0.9446417906559043,
#=>      landmarks: [{104.0, 73.1}, {138.5, 70.4}, {122.2, 91.0}, {108.7, 104.4}, {141.4, 101.4}]
#=>    }
#=>  ]}
```

Each module has a function that draws its results on the image — `Image.Detection.draw_bbox_with_labels/3` and `Image.FaceDetection.draw_boxes/3` — useful for debugging and for the "show the user what the model saw" UX.

`Image.FaceDetection` is the basis for `image_plug`'s `gravity: :face` crop and `Ops.PixelateFaces`. See [`detection.md`](detection.md) for the general object case and [`image_plug`'s face-aware guide](https://hexdocs.pm/image_plug/face_aware.html) for the face-aware crop integration.

## Segmentation — "which pixels belong to which thing?"

`Image.Segmentation` is the heaviest task by far — it produces per-pixel masks rather than just boxes. Two flavours, with very different shapes:

* **Promptable** (`segment/2`) — you give it a hint ("here's where the object is") and it returns one mask. Backed by SAM 2. Good for "the user clicked here, cut out what they pointed at".

* **Panoptic** (`segment_panoptic/2`) — no prompt, returns one mask per detected region with a class label. Good for scene parsing — sky, road, building, person, car all separated automatically.

Promptable, with a click point:

```elixir
photo = Image.open!("test/support/images/puppy.webp")
{:ok, %{mask: mask}} = Image.Segmentation.segment(photo, prompt: {:point, 650, 433})

# Apply the mask: blank out everything outside the segmented object.
{:ok, isolated} = Image.Segmentation.apply_mask(photo, mask)
```

Promptable, with a bounding box:

```elixir
{:ok, %{mask: mask}} = Image.Segmentation.segment(photo, prompt: {:box, 470, 300, 360, 370})
```

Panoptic — every region gets a class:

```elixir
meetup = Image.open!("test/support/images/elixir_warsaw_meetup.png")

Image.Segmentation.segment_panoptic(meetup)
#=> {:ok,
#=>  [
#=>    %{label: "cup", score: 0.99..., mask: %Vix.Vips.Image{...}},
#=>    %{label: "person", score: 0.99..., mask: %Vix.Vips.Image{...}},
#=>    ...
#=>  ]}
```

`Image.Background` is segmentation's narrowest and most ergonomic case: foreground vs background, no prompt needed. It's what you reach for when the only thing you actually want is "give me the subject with a transparent background":

```elixir
{:ok, cutout} = Image.Background.remove(photo)
# `cutout` is the original image with everything outside the detected
# foreground subject made transparent.
```

`Image.Background.remove/2` is a class-agnostic foreground extractor — it works on any subject (person, product, pet, plant) without needing to be told what to look for. For arbitrary user-pointed segmentation (the "click anywhere" UX), use `Image.Segmentation.segment/2` instead.

See [`segmentation.md`](segmentation.md) and [`background.md`](background.md) for the full call shapes.

## Description — "what's happening, in words?"

`Image.Captioning` produces a natural-language sentence describing the image, using BLIP (Bootstrapping Language-Image Pre-training):

```elixir
photo = Image.open!("test/support/images/puppy.webp")

Image.Captioning.caption(photo)
#=> {:ok, "a small dog is sitting in the tall grass"}
```

Captions are useful for accessibility (`alt` text generation), search (full-text indexing on caption strings), and content workflows (auto-tagging that would have to enumerate labels otherwise). The default settings use greedy decoding, so the same image always gets the same caption, which is what an index needs.

BLIP is the heaviest model in the library — a vision encoder plus a language decoder, ~990 MB on disk, with one pass through the decoder for every word it writes. For high-throughput captioning you want EXLA on a GPU; CPU works for low-volume use. Like classification, it runs in a serving that has to be started first; see [Servings](#servings).

See [`captioning.md`](captioning.md) for starting the serving, choosing a larger model, and changing the generation settings.

## Composing tasks

A few common combinations:

* **Face-aware crop** — `FaceDetection.detect/2` → take the highest-confidence box → turn the image upright with `Image.autorotate/1` → crop to that region with padding. This is what `image_plug`'s `gravity: :face` does end-to-end.

* **Pixelate faces** — `FaceDetection.detect/2` → for each box, apply pixelation only inside the region. This is `Image.Plug.Pipeline.Ops.PixelateFaces`.

* **Caption + tag** — `Captioning.caption/2` for a sentence + `Classification.labels/2` for indexable labels. Caption is human-readable, labels are queryable; storing both gives you free-text search plus faceted filtering.

* **Background swap** — `Background.remove/2` to extract the subject → composite onto a different background image with `Image.compose/3`. The "studio shot" effect from arbitrary phone photos.

* **Object-aware blur** — `Detection.detect/2` → for each detection over a confidence threshold, blur inside the box. Useful for privacy redaction at scale.

* **Visual search** — `Classification.embed/2` on every image at index time → store the vectors in a vector database → at query time, `embed` the query image and dot-product. This is the standard "more like this" search.

* **Custom-taxonomy moderation** — `ZeroShot.classify/3` with your moderation labels (`["safe", "violent", "explicit", …]`). No training data, no model fine-tuning — just label strings.

The library is designed to be composable: the modules don't share state, every function takes a `Vix.Vips.Image`, and every output is either another `Vix.Vips.Image` (so you can pipe it into the next step) or a plain Elixir term (so you can serialise / store / route it).

## Optional dependencies and model loading

Different modules need different runtimes:

| Module | Runtime | Notes |
|---|---|---|
| `Image.Classification`, `Image.Captioning`, `Image.ZeroShot` | Bumblebee | Runs on EXLA, on a CPU or a GPU. |
| `Image.Detection`, `Image.Segmentation`, `Image.Background` | Ortex | ONNX Runtime, on the CPU. |
| `Image.FaceDetection` | Ortex | ONNX Runtime, on the CPU. The model is ~340 KB. |

Add `:image_vision` to your deps plus the runtime stack you need. The minimum to use everything is:

```elixir
def deps do
  [
    {:image_vision, "~> 0.7"},
    {:bumblebee, "~> 0.7"},
    {:exla, "~> 0.12"},
    {:ortex, "~> 0.1"}
  ]
end
```

If you only need Ortex-backed tasks (Detection / Segmentation / Background / FaceDetection), you can drop Bumblebee and EXLA, and skip building EXLA's C++, which takes many minutes. If you only need Bumblebee-backed tasks (Classification / Captioning / ZeroShot), you can drop Ortex.

### Servings

`Image.Classification` and `Image.Captioning` each run in a Bumblebee serving, a supervised process that loads its model once. None is started by default, and until it is running a call returns an error with the reason `:serving_not_started`. Turn on the ones you use in `config/runtime.exs`:

```elixir
config :image_vision, :classifier, autostart: true
config :image_vision, :embedder, autostart: true
config :image_vision, :captioner, autostart: true
```

The classifier serves `classify/2` and `labels/2`, and the embedder serves `embed/2`. To run them in your own supervision tree instead, see [`classification.md`](classification.md) and [`captioning.md`](captioning.md).

The other modules need no process of their own. They load their model on the first call and keep it in memory.

### Model cache

Every model is downloaded from HuggingFace on first use and cached on disk. The models that run on Ortex are in the `image_vision` cache directory. By default that is:

* **macOS** — `~/Library/Caches/image_vision/`.

* **Linux** — `~/.cache/image_vision/`.

To use another directory, set `config :image_vision, :cache_dir, "/path/to/cache"`.

The models that run on Bumblebee are in Bumblebee's own cache directory, which the `BUMBLEBEE_CACHE_DIR` environment variable sets. Its default is `~/Library/Caches/bumblebee/` on macOS and `~/.cache/bumblebee/` on Linux.

In a containerised deployment, mount both directories as volumes so the model weights survive container restarts, or run `mix image_vision.download_models` while building the image.

### CPU vs GPU

Every model runs on the CPU out of the box. The models that run on Bumblebee use a GPU when EXLA is built for one: CUDA for NVIDIA or ROCm for AMD, both on Linux. EXLA has no GPU support on macOS. See the [EXLA documentation](https://hexdocs.pm/exla/EXLA.html) for how to choose the build. The models that run on Ortex always use the CPU.

On a CPU too, when your application has EXLA, set `config :nx, default_backend: EXLA.Backend`. The images are converted and the results processed on Nx's default backend, and Nx's own pure-Elixir one is far slower.

## Related

* [`classification.md`](classification.md) — full Classification API including `embed/2` and the model-config knobs.

* [`zero_shot.md`](zero_shot.md) — CLIP-based custom-label classification.

* [`detection.md`](detection.md) — RT-DETR object detection, and drawing the boxes and labels.

* [`face_detection.md`](face_detection.md) — YuNet face detection, landmarks and face-aware crops.

* [`segmentation.md`](segmentation.md) — promptable (SAM 2) and panoptic segmentation.

* [`background.md`](background.md) — class-agnostic foreground extraction.

* [`captioning.md`](captioning.md) — BLIP-based natural-language captioning.

* [`image_plug`'s face-aware guide](https://hexdocs.pm/image_plug/face_aware.html) — `Image.FaceDetection` integrated into the URL-driven transform pipeline.

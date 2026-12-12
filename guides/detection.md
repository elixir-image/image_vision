# Object Detection

`Image.Detection` answers "where are the objects in this image and what are they?". It returns a list of bounding boxes with class labels and confidence scores.

Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`, and has a bang variant (`detect!/2`, `draw_bbox_with_labels!/3`) that returns the value or raises the error.

## Basic detection

```elixir
iex> meetup = Image.open!("test/support/images/elixir_warsaw_meetup.png")
iex> {:ok, detections} = Image.Detection.detect(meetup)
iex> hd(detections)
%{label: "laptop", score: 0.9610008597373962, box: {170, 323, 831, 612}}
```

Each detection is a map with:

* `:label` — one of 80 COCO class names (`person`, `bicycle`, `car`, `dog`, …).

* `:score` — confidence score in `[0.0, 1.0]`.

* `:box` — `{x, y, width, height}` in pixel coordinates of the image the right way up.

Results are sorted by descending confidence.

## Filtering by confidence

The default minimum score is `0.5`. Raise it to get only high-confidence detections:

```elixir
iex> {:ok, detections} = Image.Detection.detect(meetup, min_score: 0.8)
iex> length(detections)
5
```

## Drawing bounding boxes

`draw_bbox_with_labels/3` annotates the image:

```elixir
iex> {:ok, detections} = Image.Detection.detect(meetup)
iex> {:ok, annotated} = Image.Detection.draw_bbox_with_labels(detections, meetup)
iex> Image.write!(annotated, "annotated.jpg")
```

It accepts the same image that `detect/2` was called on. Pipeline, with the bang variants:

```elixir
iex> meetup
...> |> Image.Detection.detect!()
...> |> Image.Detection.draw_bbox_with_labels!(meetup)
...> |> Image.write!("annotated.jpg")
```

## Photos with an orientation tag

Phones usually store a photo unrotated, with an EXIF tag that says which way up it is. Boxes are in the coordinates of the picture the right way up, as a viewer shows it, and `draw_bbox_with_labels/3` draws on it that way up, so the two line up.

`Image.crop/5` and the other functions of `image` work on the stored pixels, so turn the image upright yourself before using a box with them:

```elixir
iex> [%{box: {x, y, width, height}} | _] = detections
iex> {:ok, {upright, _flags}} = Image.autorotate(meetup)
iex> {:ok, laptop} = Image.crop(upright, x, y, width, height)
iex> {Image.width(laptop), Image.height(laptop)}
{831, 612}
```

## Available classes

The default RT-DETR model is trained on COCO 80 classes:

```elixir
iex> Image.Detection.classes()
["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", ...]
```

## Using a different model

`detect/2` accepts `:repo` and `:filename` to swap in any RT-DETR-family ONNX model from HuggingFace:

```elixir
# Smaller R18 backbone (~80 MB) — faster, slightly less accurate
iex> {:ok, detections} = Image.Detection.detect(image, repo: "onnx-community/rtdetr_r18vd")

# Quantized variant of the default (~45 MB INT8) — much smaller download, some accuracy cost
iex> {:ok, detections} = Image.Detection.detect(image, filename: "onnx/model_quantized.onnx")
```

For one-off use, pass options per call. To make a non-default model the project default, you can wrap the call:

```elixir
defp detect(image) do
  Image.Detection.detect(image, repo: "onnx-community/rtdetr_r18vd")
end
```

To pre-download a model into the cache:

```bash
mix image_vision.download_models --detect
```

(The download task fetches the configured default; if you've changed the repo for a single call site, the cache will populate on first use.)

### Caveat: COCO 80 labels are hardcoded

`detect/2` maps class indices to label strings using a baked-in COCO 80 list ([detection.ex](https://github.com/elixir-image/image_vision/blob/main/lib/detection.ex)). RT-DETR models trained on a different label set (e.g. Open Images, custom domains) will produce indices the wrapper can't translate — labels will be wrong even though boxes and scores are correct. For non-COCO models, use the underlying `Ortex.run/2` directly with the model's own `id2label`.

## Default model

RT-DETR (`onnx-community/rtdetr_r50vd`) is a real-time transformer-based detector that outperforms YOLOv8 on COCO while being **Apache 2.0 licensed** (YOLOv8/11 are AGPL). It is NMS-free — no Non-Maximum Suppression post-processing is needed.

Model weights are downloaded on first call and cached. Configure the cache directory with:

```elixir
config :image_vision, :cache_dir, "/path/to/cache"
```

## Dependencies

Detection requires `:ortex`. Add to `mix.exs`:

```elixir
{:ortex, "~> 0.1"}
```

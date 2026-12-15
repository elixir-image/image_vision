# Image Classification

`Image.Classification` answers "what's in this image?" and "how similar are these two images?".

Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`, and has a bang variant (`classify!/2`, `labels!/2`, `embed!/2`) that returns the value or raises the error. When the serving a function needs is not running, the error reason is `:serving_not_started`.

## Starting the servings

Classification and embedding each run in a supervised [Bumblebee](https://hexdocs.pm/bumblebee) serving, which loads its model once. Neither is started by default. Turn on the ones you use in `config/runtime.exs`:

```elixir
config :image_vision, :classifier, autostart: true
config :image_vision, :embedder, autostart: true
```

…or add them to your own supervision tree:

```elixir
# application.ex
children = [
  Image.Classification.classifier(),
  Image.Classification.embedder()
]
```

`classify/2` and `labels/2` use the classifier, and `embed/2` uses the embedder.

## Getting labels

The simplest entry point is `labels/2`. It returns a list of human-readable labels for whatever is most prominent in the image:

```elixir
iex> car = Image.open!("test/support/images/lamborghini-forsennato-concept.jpg")
iex> Image.Classification.labels(car)
{:ok, ["sports car", "sport car"]}
```

Labels come from the model's training dataset (ImageNet-1k for the default ConvNeXt model — 1000 everyday categories). The default minimum confidence threshold is 0.5; adjust with `:min_score`:

```elixir
iex> puppy = Image.open!("test/support/images/puppy.webp")
iex> Image.Classification.labels(puppy)
{:ok, []}

iex> Image.Classification.labels(puppy, min_score: 0.2)
{:ok, ["Blenheim spaniel"]}

iex> Image.Classification.labels(puppy, min_score: 0.1)
{:ok, ["Blenheim spaniel", "Sussex spaniel", "cocker spaniel", "English cocker spaniel", "cocker"]}
```

## Getting raw predictions with scores

`classify/2` returns the full prediction map including scores:

```elixir
iex> {:ok, %{predictions: preds}} = Image.Classification.classify(puppy)
iex> hd(preds)
%{label: "Blenheim spaniel", score: 0.36534345149993896}
```

## Computing embeddings

`embed/2` returns a 768-dimensional feature vector. Vectors for visually similar images will be close together in this space — useful for "find images like this one" or feeding into a custom classifier.

```elixir
iex> cat = Image.open!("test/support/images/cat.png")
iex> {:ok, v1} = Image.Classification.embed(puppy)
iex> {:ok, v2} = Image.Classification.embed(cat)

# Cosine similarity: closer to 1.0 = more similar
iex> norms = Nx.multiply(Nx.LinAlg.norm(v1), Nx.LinAlg.norm(v2))
iex> v1
...> |> Nx.dot(v2)
...> |> Nx.divide(norms)
...> |> Nx.to_number()
0.07934251427650452
```

## Configuration

To use a larger, more accurate model, set it in `config/runtime.exs`:

```elixir
config :image_vision, :classifier,
  model: {:hf, "facebook/convnext-large-224-22k-1k"},
  featurizer: {:hf, "facebook/convnext-large-224-22k-1k"},
  autostart: true
```

The embedder is configured the same way, independently:

```elixir
config :image_vision, :embedder,
  model: {:hf, "facebook/dinov2-large"},
  featurizer: {:hf, "facebook/dinov2-large"},
  autostart: true
```

Any image classification or image embedding model that Bumblebee can load works as a drop-in replacement — anything from the [HuggingFace image-classification](https://huggingface.co/models?pipeline_tag=image-classification) or [feature-extraction](https://huggingface.co/models?pipeline_tag=feature-extraction) catalogue with a corresponding featurizer. Larger models trade speed and memory for accuracy. The label set will be whatever the chosen model was trained on — for example, `convnext-large-224-22k-1k` returns the same 1000 ImageNet labels as the default, while a model fine-tuned on a different dataset returns that dataset's labels.

`classifier()` and `embedder()`, called without arguments, read the same configuration, so it also applies to a serving in your own supervision tree.

Configuration changes take effect when the serving starts. After editing `config/runtime.exs`, restart the application; a new model is downloaded as its serving starts, and cached.

To download the configured classifier and embedder beforehand, so that the application starts without waiting for them:

```bash
mix image_vision.download_models --classify
```

## Dependencies

Classification requires `:bumblebee` and `:exla`, which runs the model; without EXLA one image takes more than ten minutes. Add to `mix.exs`:

```elixir
{:bumblebee, "~> 0.7"},
{:exla, "~> 0.12"}
```

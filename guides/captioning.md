# Image Captioning

`Image.Captioning` answers "describe this image in plain English". Useful for accessibility (alt text), image search and indexing (caption as a search field), assistive tooling, content moderation pipelines that want a quick natural-language summary, and any product surface where you'd otherwise need a human to write descriptions for thousands of images.

## Quick start

The captioner is a heavyweight Bumblebee serving — it loads ~990 MB of weights and JIT-compiles a transformer decoder. It is **not** autostarted by default. Until it is running, `caption/2` returns an error with the reason `:serving_not_started`. Either configure autostart:

```elixir
# config/runtime.exs
config :image_vision, :captioner, autostart: true
```

…or add the child spec to your own supervision tree:

```elixir
# application.ex
children = [Image.Captioning.captioner()]
Supervisor.start_link(children, strategy: :one_for_one)
```

Then:

```elixir
iex> photo = Image.open!("test/support/images/puppy.webp")
iex> Image.Captioning.caption(photo)
{:ok, "a small dog is sitting in the tall grass"}
```

## Choosing a model

The default is BLIP base (`Salesforce/blip-image-captioning-base`, BSD-3-Clause, ~990 MB) — a solid baseline that produces concise, generally accurate captions.

For higher-quality captions at about twice the size (~1.9 GB):

```elixir
config :image_vision, :captioner,
  model: {:hf, "Salesforce/blip-image-captioning-large"},
  featurizer: {:hf, "Salesforce/blip-image-captioning-large"},
  tokenizer: {:hf, "Salesforce/blip-image-captioning-large"},
  generation_config: {:hf, "Salesforce/blip-image-captioning-large"},
  autostart: true
```

Avoid BLIP-2 (`Salesforce/blip2-*`) — its OPT decoder has non-commercial licensing.

## Tuning generation

The serving uses the generation settings published with the model. For the default model that is at most 20 tokens with greedy decoding, so the same image always gets the same caption. For most use cases the defaults are fine.

`captioner/1` does not take other settings. To change them, build the serving with Bumblebee, start it under a name of your own, and pass that name as `:server`:

```elixir
# application.ex
repository = {:hf, "Salesforce/blip-image-captioning-base"}
{:ok, model} = Bumblebee.load_model(repository)
{:ok, featurizer} = Bumblebee.load_featurizer(repository)
{:ok, tokenizer} = Bumblebee.load_tokenizer(repository)
{:ok, generation_config} = Bumblebee.load_generation_config(repository)

# Up to 40 tokens, sampled, so captions vary from call to call
generation_config =
  Bumblebee.configure(generation_config,
    max_new_tokens: 40,
    strategy: %{type: :multinomial_sampling, top_p: 0.9}
  )

serving =
  Bumblebee.Vision.image_to_text(model, featurizer, tokenizer, generation_config,
    compile: [batch_size: 1],
    defn_options: [compiler: EXLA]
  )

children = [{Nx.Serving, serving: serving, name: MyApp.Captioner, batch_timeout: 100}]
```

```elixir
iex> {:ok, caption} = Image.Captioning.caption(photo, server: MyApp.Captioner)
```

## Pre-downloading

The default BLIP weights are ~990 MB — by far the heaviest of the library's defaults. They are downloaded when the serving first starts. Pre-download them so that the application does not wait:

```bash
mix image_vision.download_models --caption
```

## Why captioning is heavy

A vision classifier runs the encoder once per image and is done. A captioner runs the encoder once, then runs the text decoder *autoregressively* — one forward pass per generated token. A 20-word caption is ~20 forward passes through the decoder. That's why generation is slower than classification, and why it runs in a serving: the model loads once, when the serving starts, and every call uses it.

## Default model

[BLIP base captioning](https://huggingface.co/Salesforce/blip-image-captioning-base) — Salesforce, BSD-3-Clause licensed, ~990 MB. Trained on 129M image-text pairs. The base variant trades some descriptive richness for size and speed compared to the large variant.

## Dependencies

Captioning requires `:bumblebee` and `:exla`, which runs the model; without EXLA one image takes more than ten minutes. Add to `mix.exs`:

```elixir
{:bumblebee, "~> 0.7"},
{:exla, "~> 0.12"}
```

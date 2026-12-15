if ImageVision.bumblebee_configured?() do
  defmodule Image.ZeroShot do
    @moduledoc """
    Zero-shot image classification — classify an image against
    arbitrary labels you supply at call time, without retraining.

    Where `Image.Classification` is constrained to whatever 1000
    ImageNet labels its model was trained on, `Image.ZeroShot` lets
    you provide your own set of candidate labels and asks the model
    "which of these best describes this image?". Powered by CLIP, a
    contrastive vision-language model.

    Three entry points cover different needs:

    * `classify/3` — return all candidate labels with scores, sorted
      descending. Best when you want to see the full distribution.

    * `label/3` — return just the single highest-scoring label.

    * `similarity/3` — compute cosine similarity between two images
      in CLIP's embedding space, useful for "find similar images".

    ## Quick start

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, [%{label: "dog", score: _} | _]} =
        ...>   Image.ZeroShot.classify(puppy, ["dog", "cat", "horse"])
        iex> Image.ZeroShot.label(puppy, ["dog", "cat", "horse"])
        {:ok, "dog"}

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`classify!/3`, `label!/3`, `similarity!/3`)
    that returns the value or raises the error.

    ## Default model

    [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)
    — MIT licensed, ~600 MB. The original CLIP, broad training
    coverage and well-validated zero-shot behaviour. Override via the
    `:repo` option to use a larger CLIP variant.

    ## Prompt templates

    CLIP's accuracy on short labels improves significantly when each
    label is wrapped in a natural-language sentence. The default
    template is `"a photo of {label}"`, applied to every label before
    tokenisation. Override with the `:template` option:

        Image.ZeroShot.classify(image, ["dog", "cat"],
          template: "a close-up photograph of {label}")

    Pass `template: nil` to disable the template entirely (useful if
    your labels are already full sentences).

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. The model is given the picture the right way
    up, as a viewer shows it.

    ## Animations and documents

    An animated GIF or a PDF opened with `pages: :all` holds every page.
    The model is given the first page. Split the image with
    `Image.extract_pages/1` to use every page.

    ## Optional dependency

    This module is only available when [Bumblebee](https://hex.pm/packages/bumblebee)
    is in your application's `mix.exs`. Add [EXLA](https://hex.pm/packages/exla)
    as well, which `image_vision` declares as optional: it compiles the
    model, and without it one image takes more than ten minutes on Nx's
    pure-Elixir evaluator.

    """

    alias Vix.Vips.Image, as: Vimage

    @default_repo "openai/clip-vit-base-patch32"
    @default_template "a photo of {label}"

    @classify_options [repo: :string, template: :string_or_nil]

    @doc """
    Classifies an image against a list of candidate labels.

    Wraps each label in the prompt template (default
    `"a photo of {label}"`), tokenises it, and asks CLIP which label
    best matches the image. Returns all labels scored and sorted
    descending.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `labels` is a non-empty list of label strings to classify
      against, e.g. `["a dog", "a cat", "a sports car"]`.

    * `options` is a keyword list of options.

    ### Options

    * `:repo` is the HuggingFace repository for the CLIP model. The
      default is `"#{@default_repo}"`.

    * `:template` is a prompt template — a string with `{label}` as a
      placeholder. The default is `"#{@default_template}"`. Pass
      `nil` to use labels verbatim.

    ### Returns

    * `{:ok, scores}` where `scores` is a list of
      `%{label: String.t(), score: float()}` maps sorted by descending
      `:score`. Scores sum to `1.0`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `labels` is not a non-empty list of
      strings, or an option is not valid, and `:model_load_failed` when
      the model cannot be loaded or is not a CLIP model.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, [%{label: "a dog", score: score}, %{label: "a cat"}]} =
        ...>   Image.ZeroShot.classify(puppy, ["a dog", "a cat"], template: nil)
        iex> score > 0.9
        true

    """
    @dialyzer {:nowarn_function, {:classify, 2}}
    @dialyzer {:nowarn_function, {:classify, 3}}

    @spec classify(Vimage.t(), [String.t(), ...], Keyword.t()) ::
            {:ok, [%{label: String.t(), score: float()}]} | {:error, Image.Error.t()}
    def classify(image, labels, options \\ [])

    def classify(%Vimage{} = image, [_ | _] = labels, options) do
      with :ok <- ImageVision.Options.validate(options, :classify, @classify_options) do
        if ImageVision.Options.list_of?(labels, &ImageVision.Options.text?/1) do
          template = Keyword.get(options, :template, @default_template)
          classify_valid(image, labels, template, options)
        else
          invalid_labels(labels, :classify)
        end
      end
    end

    def classify(%Vimage{}, labels, _options) do
      invalid_labels(labels, :classify)
    end

    def classify(image, _labels, _options) do
      ImageVision.Errors.invalid_image(image, :classify)
    end

    @doc """
    Classifies an image against a list of candidate labels, like
    `classify/3`, and returns the scores or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `labels` is a non-empty list of label strings.

    * `options` is a keyword list of options.

    ### Options

    * The options of `classify/3`.

    ### Returns

    * A list of `%{label: String.t(), score: float()}` maps sorted by
      descending `:score`.

    ### Raises

    * `Image.Error` with the reasons `classify/3` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> [%{label: "dog"} | _] = Image.ZeroShot.classify!(puppy, ["dog", "cat"])

    """
    @dialyzer {:nowarn_function, {:classify!, 2}}
    @dialyzer {:nowarn_function, {:classify!, 3}}

    @spec classify!(Vimage.t(), [String.t(), ...], Keyword.t()) ::
            [%{label: String.t(), score: float()}]
    def classify!(image, labels, options \\ []) do
      image
      |> classify(labels, options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Returns the single highest-scoring label for an image.

    Convenience wrapper over `classify/3` for the common "just tell
    me which one it is" case.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `labels` is a non-empty list of label strings.

    * `options` is a keyword list of options. Same as `classify/3`.

    ### Returns

    * `{:ok, label}` with the label string that has the highest
      score, or

    * `{:error, %Image.Error{}}` with the reasons `classify/3` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> Image.ZeroShot.label(puppy, ["a dog", "a cat"])
        {:ok, "a dog"}

    """
    @dialyzer {:nowarn_function, {:label, 2}}
    @dialyzer {:nowarn_function, {:label, 3}}

    @spec label(Vimage.t(), [String.t(), ...], Keyword.t()) ::
            {:ok, String.t()} | {:error, Image.Error.t()}
    def label(image, labels, options \\ []) do
      with {:ok, [%{label: label} | _rest]} <- classify(image, labels, options) do
        {:ok, label}
      end
    end

    @doc """
    Returns the single highest-scoring label for an image, like
    `label/3`, or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `labels` is a non-empty list of label strings.

    * `options` is a keyword list of options.

    ### Options

    * The options of `classify/3`.

    ### Returns

    * The label string with the highest score.

    ### Raises

    * `Image.Error` with the reasons `classify/3` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> Image.ZeroShot.label!(puppy, ["a dog", "a cat"])
        "a dog"

    """
    @dialyzer {:nowarn_function, {:label!, 2}}
    @dialyzer {:nowarn_function, {:label!, 3}}

    @spec label!(Vimage.t(), [String.t(), ...], Keyword.t()) :: String.t()
    def label!(image, labels, options \\ []) do
      image
      |> label(labels, options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Computes cosine similarity between two images in CLIP's
    embedding space.

    Returns a value in `[-1.0, 1.0]` where higher means more
    visually similar. CLIP's image embeddings capture semantic
    content, so two images of different dogs typically score
    higher than a dog and a car, even if pixel-level differences
    are large.

    ### Arguments

    * `image1` and `image2` are any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:repo` is the HuggingFace repository for the CLIP model. The
      default is `"#{@default_repo}"`.

    ### Returns

    * `{:ok, similarity}` with a float in `[-1.0, 1.0]`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when either argument is not an image or an option is not valid,
      and `:model_load_failed` when the model cannot be loaded or is
      not a CLIP model.

    ### Example

        iex> a = Image.open!("./test/support/images/puppy.webp")
        iex> b = Image.open!("./test/support/images/cat.png")
        iex> {:ok, similarity} = Image.ZeroShot.similarity(a, b)
        iex> similarity > -1.0 and similarity < 1.0
        true

    """
    @dialyzer {:nowarn_function, {:similarity, 2}}
    @dialyzer {:nowarn_function, {:similarity, 3}}

    @spec similarity(Vimage.t(), Vimage.t(), Keyword.t()) ::
            {:ok, float()} | {:error, Image.Error.t()}
    def similarity(image1, image2, options \\ [])

    def similarity(%Vimage{} = image1, %Vimage{} = image2, options) do
      with :ok <- ImageVision.Options.validate(options, :similarity, repo: :string),
           {:ok, clip} <- load_clip(options),
           {:ok, embedding1} <- image_embedding(image1, clip),
           {:ok, embedding2} <- image_embedding(image2, clip) do
        similarity =
          embedding1
          |> l2_normalize()
          |> Nx.dot(l2_normalize(embedding2))
          |> Nx.to_number()

        {:ok, similarity}
      end
    end

    def similarity(%Vimage{}, image2, _options) do
      ImageVision.Errors.invalid_image(image2, :similarity)
    end

    def similarity(image1, _image2, _options) do
      ImageVision.Errors.invalid_image(image1, :similarity)
    end

    @doc """
    Computes cosine similarity between two images, like
    `similarity/3`, and returns it or raises.

    ### Arguments

    * `image1` and `image2` are any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `similarity/3`.

    ### Returns

    * A float in `[-1.0, 1.0]`.

    ### Raises

    * `Image.Error` with the reasons `similarity/3` returns.

    ### Example

        iex> a = Image.open!("./test/support/images/puppy.webp")
        iex> Image.ZeroShot.similarity!(a, a) > 0.99
        true

    """
    @dialyzer {:nowarn_function, {:similarity!, 2}}
    @dialyzer {:nowarn_function, {:similarity!, 3}}

    @spec similarity!(Vimage.t(), Vimage.t(), Keyword.t()) :: float()
    def similarity!(image1, image2, options \\ []) do
      image1
      |> similarity(image2, options)
      |> ImageVision.Errors.unwrap!()
    end

    # --- Private --------------------------------------------------------

    defp invalid_labels(labels, operation) do
      ImageVision.Errors.invalid_argument(labels, operation, "a non-empty list of label strings")
    end

    defp classify_valid(image, labels, template, options) do
      with {:ok, probabilities} <- predict_probabilities(image, labels, template, options) do
        scores =
          labels
          |> Enum.zip(probabilities)
          |> Enum.map(fn {label, score} -> %{label: label, score: score} end)
          |> Enum.sort_by(& &1.score, :desc)

        {:ok, scores}
      end
    end

    defp predict_probabilities(image, labels, template, options) do
      with {:ok, clip} <- load_clip(options),
           {:ok, stb} <- image_to_stb(image) do
        %{params: params, featurizer: featurizer, tokenizer: tokenizer, predict_fn: predict_fn} =
          clip

        prompts = apply_template(labels, template)

        pixel_inputs = Bumblebee.apply_featurizer(featurizer, [stb])
        text_inputs = Bumblebee.apply_tokenizer(tokenizer, prompts)

        inputs = Map.merge(text_inputs, pixel_inputs)

        outputs = predict_fn.(params, inputs)

        probabilities =
          outputs.logits_per_image
          |> Nx.squeeze(axes: [0])
          |> Axon.Activations.softmax()
          |> Nx.to_list()

        {:ok, probabilities}
      end
    end

    defp apply_template(labels, nil) do
      labels
    end

    defp apply_template(labels, template) do
      Enum.map(labels, &String.replace(template, "{label}", &1))
    end

    # Keep the CLIP params, featurizer, tokenizer and JIT-compiled
    # predict function in ImageVision.ModelRegistry keyed by repo. First
    # call downloads + compiles (slow); subsequent calls reuse everything.
    # Only these are kept, not the Axon graph in `model_info.model` or
    # closures over it: every registry read copies the entry, and the
    # graph alone is several megabytes.
    defp load_clip(options) do
      repo = Keyword.get(options, :repo, @default_repo)
      ImageVision.ModelRegistry.fetch({__MODULE__, repo}, fn -> build_clip(repo) end)
    end

    defp build_clip(repo) do
      repository = {:hf, repo}

      with {:ok, model_info} <- load_clip_model(repository),
           {:ok, featurizer} <-
             ImageVision.BumblebeeModel.load(&Bumblebee.load_featurizer/2, repository, []),
           {:ok, tokenizer} <-
             ImageVision.BumblebeeModel.load(&Bumblebee.load_tokenizer/2, repository, []) do
        {_init_fn, predict_fn} = Axon.build(model_info.model)

        {:ok,
         %{
           params: model_info.params,
           featurizer: featurizer,
           tokenizer: tokenizer,
           predict_fn: maybe_jit(predict_fn)
         }}
      end
    end

    # Another model loads without complaint and fails when it is run,
    # since its outputs are not CLIP's.
    defp load_clip_model(repository) do
      with {:ok, model_info} <-
             ImageVision.BumblebeeModel.load(&Bumblebee.load_model/2, repository, []) do
        if is_struct(model_info.spec, Bumblebee.Multimodal.Clip) do
          {:ok, model_info}
        else
          ImageVision.BumblebeeModel.load_error(repository, "it is not a CLIP model")
        end
      end
    end

    defp image_embedding(image, clip) do
      %{params: params, featurizer: featurizer, predict_fn: predict_fn} = clip

      with {:ok, stb} <- image_to_stb(image) do
        inputs = Bumblebee.apply_featurizer(featurizer, [stb])

        outputs =
          predict_fn.(
            params,
            Map.merge(inputs, %{
              "input_ids" => Nx.tensor([[0]], type: :u32),
              "attention_mask" => Nx.tensor([[1]], type: :u32)
            })
          )

        embedding =
          outputs.image_embedding
          |> Nx.squeeze(axes: [0])

        {:ok, embedding}
      end
    end

    defp maybe_jit(fun) do
      if Code.ensure_loaded?(EXLA) do
        Nx.Defn.jit(fun, compiler: EXLA)
      else
        fun
      end
    end

    defp image_to_stb(%Vimage{} = image) do
      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb) do
        Image.to_nx(srgb, shape: :hwc, backend: Nx.BinaryBackend)
      end
    end

    defp l2_normalize(tensor) do
      norm =
        tensor
        |> Nx.pow(2)
        |> Nx.sum()
        |> Nx.sqrt()
        |> Nx.add(1.0e-12)

      Nx.divide(tensor, norm)
    end
  end
end

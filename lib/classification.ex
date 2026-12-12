if ImageVision.bumblebee_configured?() do
  defmodule Image.Classification do
    @moduledoc """
    Image classification — what's in this image?

    Pass a `t:Vix.Vips.Image.t/0` to `classify/2` or `labels/2` and
    get back human-readable labels like `"sports car"` or
    `"Blenheim spaniel"`. Pass it to `embed/2` to get a fixed-size
    feature vector you can use for similarity search or downstream
    learning.

    ## Quick start

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, [label | _rest]} = Image.Classification.labels(puppy, min_score: 0.1)
        iex> label
        "Blenheim spaniel"

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`classify!/2`, `labels!/2`, `embed!/2`)
    that returns the value or raises the error. The error reason is
    `:serving_not_started` when the serving process the call needs is
    not running.

    ## Default models

    The defaults are chosen for permissive licensing (Apache 2.0),
    reasonable size (<400 MB), and broad applicability:

    * **Classification** — `facebook/convnext-tiny-224`. ~110 MB,
      ~82.1% top-1 ImageNet, Apache 2.0. Returns one of 1000 ImageNet
      labels with a confidence score.

    * **Embedding** — `facebook/dinov2-base`. ~340 MB, Apache 2.0.
      Returns a 768-dim feature vector. Useful for "find similar
      images", clustering, or as input to a custom classifier.

    Power users can override every default through configuration or
    `classifier/1` options — see the configuration section below.

    ## Configuration

    Both classifier and embedder are configurable independently. The
    defaults are:

        # config/runtime.exs
        config :image_vision, :classifier,
          model: {:hf, "facebook/convnext-tiny-224"},
          featurizer: {:hf, "facebook/convnext-tiny-224"},
          model_options: [],
          featurizer_options: [],
          batch_size: 10,
          name: Image.Classification.Server,
          autostart: true

        config :image_vision, :embedder,
          model: {:hf, "facebook/dinov2-base"},
          featurizer: {:hf, "facebook/dinov2-base"},
          model_options: [],
          featurizer_options: [],
          batch_size: 10,
          name: Image.Classification.EmbeddingServer,
          autostart: false

    ## Servings and supervision

    Bumblebee servings are heavyweight processes — a model load can
    take several seconds and consume hundreds of megabytes. Each
    classification or embedding entry point runs against a named
    serving process so the model loads once and is reused.

    By default the classifier serving is autostarted by
    `ImageVision.Supervisor` when the `:image_vision` application
    starts. The embedding serving is not autostarted (most apps don't
    need it).

    To run a serving in your own supervision tree, set
    `autostart: false` and use `classifier/1` or `embedder/1` to get
    a child spec:

        # application.ex
        def start(_type, _args) do
          children = [
            Image.Classification.classifier(),
            Image.Classification.embedder(model: {:hf, "facebook/dinov2-large"})
          ]

          Supervisor.start_link(children, strategy: :one_for_one)
        end

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. The model is given the picture the right way
    up, as a viewer shows it.

    ## Optional dependency

    This module is only available when [Bumblebee](https://hex.pm/packages/bumblebee),
    [Nx](https://hex.pm/packages/nx), and an Nx compiler such as
    [EXLA](https://hex.pm/packages/exla) are configured in your
    application's `mix.exs`.

    """

    alias Vix.Vips.Image, as: Vimage

    @min_score 0.5

    @default_classifier [
      model: {:hf, "facebook/convnext-tiny-224"},
      featurizer: {:hf, "facebook/convnext-tiny-224"},
      model_options: [],
      featurizer_options: [],
      name: Image.Classification.Server,
      batch_size: 10,
      autostart: false
    ]

    @default_embedder [
      model: {:hf, "facebook/dinov2-base"},
      featurizer: {:hf, "facebook/dinov2-base"},
      model_options: [],
      featurizer_options: [],
      name: Image.Classification.EmbeddingServer,
      batch_size: 10,
      autostart: false
    ]

    @default_classifier_name @default_classifier[:name]
    @default_embedder_name @default_embedder[:name]

    @doc """
    Returns a child spec suitable for starting an image classification
    process as part of a supervision tree.

    ### Arguments

    * `configuration` is a keyword list merged over the default
      configuration.

    ### Options

    * `:model` is any image classification model supported by
      Bumblebee. The default is `{:hf, "facebook/convnext-tiny-224"}`.

    * `:featurizer` is any image featurizer supported by Bumblebee.
      The default is `{:hf, "facebook/convnext-tiny-224"}`.

    * `:model_options` is a keyword list of options passed to
      `Bumblebee.load_model/2`. The default is `[]`.

    * `:featurizer_options` is a keyword list of options passed to
      `Bumblebee.load_featurizer/2`. The default is `[]`.

    * `:name` is the name of the serving process. The default is
      `Image.Classification.Server`.

    * `:batch_size` is the maximum batch size, passed to
      `Bumblebee.Vision.image_classification/3`. The default is `10`.

    ### Returns

    * A child spec tuple suitable for `Supervisor.start_link/2`, or

    * `{:error, %Image.Error{reason: :model_load_failed}}` if the
      model could not be loaded.

    ### Example

        iex> {Nx.Serving, options} = Image.Classification.classifier()
        iex> Keyword.take(options, [:name, :batch_timeout])
        [name: Image.Classification.Server, batch_timeout: 100]

    """
    @spec classifier(configuration :: Keyword.t()) ::
            {Nx.Serving, Keyword.t()} | {:error, Image.error()}
    def classifier(configuration \\ Application.get_env(:image_vision, :classifier, [])) do
      configuration = Keyword.merge(@default_classifier, configuration)

      model = Keyword.fetch!(configuration, :model)
      model_options = Keyword.fetch!(configuration, :model_options)

      featurizer = Keyword.fetch!(configuration, :featurizer)
      featurizer_options = Keyword.fetch!(configuration, :featurizer_options)

      batch_size = Keyword.fetch!(configuration, :batch_size)

      case serving(model, model_options, featurizer, featurizer_options, batch_size) do
        {:ok, serving} ->
          {Nx.Serving, serving: serving, name: configuration[:name], batch_timeout: 100}

        {:error, error} ->
          {:error, error}
      end
    end

    @doc """
    Returns a child spec suitable for starting an image embedding
    process as part of a supervision tree.

    Embeddings are fixed-size feature vectors useful for similarity
    search, clustering, or as input to a downstream classifier.

    ### Arguments

    * `configuration` is a keyword list merged over the default
      configuration.

    ### Options

    * `:model` is any image embedding model supported by Bumblebee.
      The default is `{:hf, "facebook/dinov2-base"}`.

    * `:featurizer` is any image featurizer supported by Bumblebee.
      The default is `{:hf, "facebook/dinov2-base"}`.

    * `:model_options` is a keyword list of options passed to
      `Bumblebee.load_model/2`. The default is `[]`.

    * `:featurizer_options` is a keyword list of options passed to
      `Bumblebee.load_featurizer/2`. The default is `[]`.

    * `:name` is the name of the serving process. The default is
      `Image.Classification.EmbeddingServer`.

    * `:batch_size` is the maximum batch size. The default is `10`.

    ### Returns

    * A child spec tuple suitable for `Supervisor.start_link/2`, or

    * `{:error, %Image.Error{reason: :model_load_failed}}` if the
      model could not be loaded.

    ### Example

        iex> {Nx.Serving, options} = Image.Classification.embedder()
        iex> Keyword.take(options, [:name, :batch_timeout])
        [name: Image.Classification.EmbeddingServer, batch_timeout: 100]

    """
    @spec embedder(configuration :: Keyword.t()) ::
            {Nx.Serving, Keyword.t()} | {:error, Image.error()}
    def embedder(configuration \\ Application.get_env(:image_vision, :embedder, [])) do
      configuration = Keyword.merge(@default_embedder, configuration)

      model = Keyword.fetch!(configuration, :model)
      model_options = Keyword.fetch!(configuration, :model_options)

      featurizer = Keyword.fetch!(configuration, :featurizer)
      featurizer_options = Keyword.fetch!(configuration, :featurizer_options)

      batch_size = Keyword.fetch!(configuration, :batch_size)

      case embedding_serving(model, model_options, featurizer, featurizer_options, batch_size) do
        {:ok, serving} ->
          {Nx.Serving, serving: serving, name: configuration[:name], batch_timeout: 100}

        {:error, error} ->
          {:error, error}
      end
    end

    @doc false
    def serving(model, model_options, featurizer, featurizer_options, batch_size) do
      with {:ok, model_info} <- load_model(model, model_options),
           {:ok, featurizer} <- load_featurizer(featurizer, featurizer_options) do
        serving =
          Bumblebee.Vision.image_classification(model_info, featurizer,
            compile: [batch_size: batch_size],
            defn_options: defn_options()
          )

        {:ok, serving}
      end
    end

    @doc false
    def embedding_serving(model, model_options, featurizer, featurizer_options, batch_size) do
      with {:ok, model_info} <- load_model(model, model_options),
           {:ok, featurizer} <- load_featurizer(featurizer, featurizer_options) do
        serving =
          Bumblebee.Vision.image_embedding(model_info, featurizer,
            compile: [batch_size: batch_size],
            defn_options: defn_options()
          )

        {:ok, serving}
      end
    end

    defp load_model(model, model_options) do
      model
      |> Bumblebee.load_model(model_options)
      |> ImageVision.Errors.wrap_model_load(model)
    end

    defp load_featurizer(featurizer, featurizer_options) do
      featurizer
      |> Bumblebee.load_featurizer(featurizer_options)
      |> ImageVision.Errors.wrap_model_load(featurizer)
    end

    defp defn_options do
      if Code.ensure_loaded?(EXLA) do
        [compiler: EXLA]
      else
        []
      end
    end

    @doc """
    Classifies an image and returns the full prediction map.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:backend` is any valid Nx backend. The default is
      `Nx.default_backend/0`. When the serving is on another node,
      that node must be able to read the backend's tensors: EXLA can
      when both nodes have it, and `Nx.BinaryBackend` always can.

    * `:server` is the serving to call: its name, as `Nx.Serving` takes
      it. A name is looked up on this node and then on the connected
      ones, `{:local, name}` only on this node, and
      `{:distributed, name}` on any node. The default is
      `Image.Classification.Server`.

    ### Returns

    * `{:ok, %{predictions: [%{label: String.t(), score: float()}]}}`,
      or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `:serving_not_started` when the
      `:server` is not running, and `:inference_failed` when it fails
      or stops during the call.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, %{predictions: [%{label: _label, score: _score} | _rest]}} =
        ...>   Image.Classification.classify(puppy)

    """
    @dialyzer {:nowarn_function, {:classify, 1}}
    @dialyzer {:nowarn_function, {:classify, 2}}

    @spec classify(image :: Vimage.t(), Keyword.t()) ::
            {:ok, %{predictions: [%{label: String.t(), score: float()}]}}
            | {:error, Image.error()}

    def classify(image, options \\ [])

    def classify(%Vimage{} = image, options) do
      backend = Keyword.get(options, :backend, Nx.default_backend())
      server = Keyword.get(options, :server, @default_classifier_name)

      with {:ok, tensor} <- to_classification_tensor(image, backend) do
        ImageVision.Serving.run(server, tensor, :predictions, :classify)
      end
    end

    def classify(image, _options) do
      ImageVision.Errors.invalid_image(image, :classify)
    end

    @doc """
    Classifies an image, like `classify/2`, and returns the prediction
    map or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `classify/2`.

    ### Returns

    * A map of the form
      `%{predictions: [%{label: String.t(), score: float()}]}`.

    ### Raises

    * `Image.Error` with the reasons `classify/2` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> %{predictions: [%{label: "Blenheim spaniel"} | _rest]} =
        ...>   Image.Classification.classify!(puppy)

    """
    @dialyzer {:nowarn_function, {:classify!, 1}}
    @dialyzer {:nowarn_function, {:classify!, 2}}

    @spec classify!(image :: Vimage.t(), Keyword.t()) ::
            %{predictions: [%{label: String.t(), score: float()}]}
    def classify!(image, options \\ []) do
      image
      |> classify(options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Classifies an image and returns the labels that meet a minimum
    confidence score.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:backend` is any valid Nx backend. The default is
      `Nx.default_backend/0`. When the serving is on another node,
      that node must be able to read the backend's tensors: EXLA can
      when both nodes have it, and `Nx.BinaryBackend` always can.

    * `:min_score` is the minimum score, a float between `0.0` and
      `1.0`, that a label must meet to be returned. The default is
      `0.5`.

    * `:server` is the serving to call: its name, as `Nx.Serving` takes
      it. A name is looked up on this node and then on the connected
      ones, `{:local, name}` only on this node, and
      `{:distributed, name}` on any node. The default is
      `Image.Classification.Server`.

    ### Returns

    * `{:ok, labels}` with a list of labels. The list may be empty if
      no prediction meets `:min_score`, or

    * `{:error, %Image.Error{}}` with the reasons `classify/2` returns,
      or `:invalid_argument` when `:min_score` is not a number in
      `[0.0, 1.0]`.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> Image.Classification.labels(car)
        {:ok, ["sports car", "sport car"]}

    """
    @dialyzer {:nowarn_function, {:labels, 1}}
    @dialyzer {:nowarn_function, {:labels, 2}}

    @spec labels(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, [String.t()]} | {:error, Image.error()}

    def labels(image, options \\ []) do
      {min_score, options} = Keyword.pop(options, :min_score, @min_score)

      if is_number(min_score) and min_score >= 0 and min_score <= 1 do
        filtered_labels(image, min_score, options)
      else
        ImageVision.Errors.invalid_argument(
          min_score,
          :labels,
          "a number in [0.0, 1.0] for :min_score"
        )
      end
    end

    @doc """
    Classifies an image and returns the labels that meet a minimum
    confidence score, like `labels/2`, or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `labels/2`.

    ### Returns

    * A list of labels, which may be empty.

    ### Raises

    * `Image.Error` with the reasons `labels/2` returns.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> Image.Classification.labels!(car)
        ["sports car", "sport car"]

    """
    @dialyzer {:nowarn_function, {:labels!, 1}}
    @dialyzer {:nowarn_function, {:labels!, 2}}

    @spec labels!(image :: Vimage.t(), options :: Keyword.t()) :: [String.t()]
    def labels!(image, options \\ []) do
      image
      |> labels(options)
      |> ImageVision.Errors.unwrap!()
    end

    defp filtered_labels(image, min_score, options) do
      with {:ok, %{predictions: predictions}} <- classify(image, options) do
        labels =
          predictions
          |> Enum.filter(fn %{score: score} -> score >= min_score end)
          |> Enum.flat_map(fn %{label: label} -> String.split(label, ", ") end)

        {:ok, labels}
      end
    end

    @doc """
    Computes a feature vector embedding of an image.

    Embeddings are fixed-size dense vectors. Two images with similar
    visual content will have similar embeddings, making this useful
    for similarity search, clustering, or as input to a downstream
    classifier.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:backend` is any valid Nx backend. The default is
      `Nx.default_backend/0`. When the serving is on another node,
      that node must be able to read the backend's tensors: EXLA can
      when both nodes have it, and `Nx.BinaryBackend` always can.

    * `:server` is the serving to call: its name, as `Nx.Serving` takes
      it. A name is looked up on this node and then on the connected
      ones, `{:local, name}` only on this node, and
      `{:distributed, name}` on any node. The default is
      `Image.Classification.EmbeddingServer`.

    ### Returns

    * `{:ok, embedding}` with an `Nx.Tensor` of shape
      `{embedding_size}` (e.g. `{768}` for DINOv2-base), or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `:serving_not_started` when the
      `:server` is not running, and `:inference_failed` when it fails
      or stops during the call.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, embedding} = Image.Classification.embed(puppy)
        iex> Nx.shape(embedding)
        {768}

    """
    @dialyzer {:nowarn_function, {:embed, 1}}
    @dialyzer {:nowarn_function, {:embed, 2}}

    @spec embed(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, Nx.Tensor.t()} | {:error, Image.error()}

    def embed(image, options \\ [])

    def embed(%Vimage{} = image, options) do
      backend = Keyword.get(options, :backend, Nx.default_backend())
      server = Keyword.get(options, :server, @default_embedder_name)

      with {:ok, tensor} <- to_classification_tensor(image, backend),
           {:ok, output} <- ImageVision.Serving.run(server, tensor, :embedding, :embed) do
        {:ok, output.embedding}
      end
    end

    def embed(image, _options) do
      ImageVision.Errors.invalid_image(image, :embed)
    end

    @doc """
    Computes a feature vector embedding of an image, like `embed/2`,
    and returns it or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `embed/2`.

    ### Returns

    * An `Nx.Tensor` of shape `{embedding_size}`.

    ### Raises

    * `Image.Error` with the reasons `embed/2` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> puppy
        ...> |> Image.Classification.embed!()
        ...> |> Nx.shape()
        {768}

    """
    @dialyzer {:nowarn_function, {:embed!, 1}}
    @dialyzer {:nowarn_function, {:embed!, 2}}

    @spec embed!(image :: Vimage.t(), options :: Keyword.t()) :: Nx.Tensor.t()
    def embed!(image, options \\ []) do
      image
      |> embed(options)
      |> ImageVision.Errors.unwrap!()
    end

    defp to_classification_tensor(%Vimage{} = image, backend) do
      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, flattened} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flattened, :srgb) do
        Image.to_nx(srgb, shape: :hwc, backend: backend)
      end
    end
  end
end

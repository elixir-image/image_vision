if ImageVision.bumblebee_configured?() do
  defmodule Image.Captioning do
    @moduledoc """
    Image captioning — generates a natural-language description of an
    image.

    Pass a `t:Vix.Vips.Image.t/0` to `caption/2` and get back a string
    like `"a small dog sitting on a wooden floor"` or `"a man riding
    a horse with a bird of prey"`.

    ## Quick start

        # The captioner serving is heavyweight and not autostarted by
        # default. Either set `autostart: true` in config (see below)
        # or add the child spec to your own supervision tree:
        #
        #     children = [Image.Captioning.captioner()]

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> Image.Captioning.caption(puppy)
        {:ok, "a small dog is sitting in the tall grass"}

    `caption/2` returns `{:ok, caption}` or `{:error, %Image.Error{}}`,
    and `caption!/2` returns the caption or raises the error. The error
    reason is `:serving_not_started` when the captioner serving is not
    running.

    ## Default model

    [`Salesforce/blip-image-captioning-base`](https://huggingface.co/Salesforce/blip-image-captioning-base)
    — BSD-3-Clause licensed, ~990 MB. The base BLIP variant fine-tuned
    for image captioning. Solid baseline quality across general subject
    matter.

    Note that this is by far the heaviest of the library's default
    models — starting the serving for the first time waits for a
    ~990 MB download from HuggingFace.

    ## Configuration

    Configure in `config/runtime.exs`:

        config :image_vision, :captioner,
          model: {:hf, "Salesforce/blip-image-captioning-base"},
          featurizer: {:hf, "Salesforce/blip-image-captioning-base"},
          tokenizer: {:hf, "Salesforce/blip-image-captioning-base"},
          generation_config: {:hf, "Salesforce/blip-image-captioning-base"},
          model_options: [],
          featurizer_options: [],
          tokenizer_options: [],
          generation_config_options: [],
          batch_size: 1,
          name: Image.Captioning.Server,
          autostart: false

    To use the larger and higher-quality variant:

        config :image_vision, :captioner,
          model: {:hf, "Salesforce/blip-image-captioning-large"},
          featurizer: {:hf, "Salesforce/blip-image-captioning-large"},
          tokenizer: {:hf, "Salesforce/blip-image-captioning-large"},
          generation_config: {:hf, "Salesforce/blip-image-captioning-large"}

    ## Servings and supervision

    BLIP is a multi-module model (vision encoder, text decoder,
    cross-attention) and a load takes several seconds. The captioning
    entry point runs against a named serving process so the model
    loads once and is reused.

    The serving is not autostarted by default — most apps either don't
    need captioning at all or want explicit control over when the
    download happens. To run it in your own supervision tree:

        # application.ex
        def start(_type, _args) do
          children = [Image.Captioning.captioner()]
          Supervisor.start_link(children, strategy: :one_for_one)
        end

    Or set `autostart: true` to have `ImageVision.Supervisor` start it
    when the `:image_vision` application starts.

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

    @blip_repo "Salesforce/blip-image-captioning-base"

    @default_captioner [
      model: {:hf, @blip_repo},
      featurizer: {:hf, @blip_repo},
      tokenizer: {:hf, @blip_repo},
      generation_config: {:hf, @blip_repo},
      model_options: [],
      featurizer_options: [],
      tokenizer_options: [],
      generation_config_options: [],
      name: Image.Captioning.Server,
      batch_size: 1,
      autostart: false
    ]

    @captioner_options [
      model: :repository,
      featurizer: :repository,
      tokenizer: :repository,
      generation_config: :repository,
      model_options: :keyword,
      featurizer_options: :keyword,
      tokenizer_options: :keyword,
      generation_config_options: :keyword,
      name: :server_name,
      batch_size: :batch_size
    ]

    @default_captioner_name @default_captioner[:name]

    @doc """
    Returns a child spec suitable for starting an image captioning
    process as part of a supervision tree.

    ### Arguments

    * `configuration` is a keyword list merged over the default
      configuration.

    ### Options

    * `:model` is any BLIP-family image captioning model supported by
      Bumblebee. The default is `{:hf, "#{@blip_repo}"}`.

    * `:featurizer` is the BLIP featurizer. The default is
      `{:hf, "#{@blip_repo}"}`.

    * `:tokenizer` is the BLIP tokenizer. The default is
      `{:hf, "#{@blip_repo}"}`.

    * `:generation_config` is a Bumblebee generation config repo. The
      default is `{:hf, "#{@blip_repo}"}`.

    * `:model_options`, `:featurizer_options`, `:tokenizer_options`,
      and `:generation_config_options` are keyword lists passed to
      the corresponding `Bumblebee.load_*` functions. Defaults are `[]`.

    * `:name` is the name of the serving process. The default is
      `Image.Captioning.Server`.

    * `:batch_size` is the maximum batch size. The default is `1`.

    ### Returns

    * A child spec tuple suitable for `Supervisor.start_link/2`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when an option is not valid, and `:model_load_failed` when the
      model cannot be loaded or is of another type.

    ### Example

        iex> {Nx.Serving, options} = Image.Captioning.captioner()
        iex> Keyword.take(options, [:name, :batch_timeout])
        [name: Image.Captioning.Server, batch_timeout: 100]

    """
    @spec captioner(configuration :: Keyword.t()) ::
            {Nx.Serving, Keyword.t()} | {:error, Image.error()}
    def captioner(configuration \\ Application.get_env(:image_vision, :captioner, [])) do
      with :ok <- ImageVision.Options.validate(configuration, :captioner, @captioner_options) do
        @default_captioner
        |> Keyword.merge(configuration)
        |> captioner_spec()
      end
    end

    defp captioner_spec(configuration) do
      with {:ok, model_info} <-
             load(&Bumblebee.load_model/2, configuration, :model, :model_options),
           {:ok, featurizer} <-
             load(&Bumblebee.load_featurizer/2, configuration, :featurizer, :featurizer_options),
           {:ok, tokenizer} <-
             load(&Bumblebee.load_tokenizer/2, configuration, :tokenizer, :tokenizer_options),
           {:ok, generation_config} <-
             load(
               &Bumblebee.load_generation_config/2,
               configuration,
               :generation_config,
               :generation_config_options
             ),
           {:ok, serving} <-
             ImageVision.BumblebeeModel.serving(
               fn ->
                 Bumblebee.Vision.image_to_text(
                   model_info,
                   featurizer,
                   tokenizer,
                   generation_config,
                   compile: [batch_size: configuration[:batch_size]],
                   defn_options: defn_options()
                 )
               end,
               configuration[:model]
             ) do
        {Nx.Serving, serving: serving, name: configuration[:name], batch_timeout: 100}
      end
    end

    defp load(loader, configuration, key, options_key) do
      ImageVision.BumblebeeModel.load(loader, configuration[key], configuration[options_key])
    end

    defp defn_options do
      if Code.ensure_loaded?(EXLA) do
        [compiler: EXLA]
      else
        []
      end
    end

    @doc """
    Generates a natural-language caption for an image.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:backend` is any valid Nx backend used for the image-to-tensor
      conversion. The default is `Nx.default_backend/0`. When the serving is on another node,
      that node must be able to read the backend's tensors: EXLA can
      when both nodes have it, and `Nx.BinaryBackend` always can.

    * `:server` is the serving to call: its name, as `Nx.Serving` takes
      it. A name is looked up on this node and then on the connected
      ones, `{:local, name}` only on this node, and
      `{:distributed, name}` on any node. The default is
      `Image.Captioning.Server`.

    ### Returns

    * `{:ok, caption}` with the caption as a `t:String.t/0`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `:serving_not_started` when the
      `:server` is not running, and `:inference_failed` when it fails
      or stops during the call.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> Image.Captioning.caption(puppy)
        {:ok, "a small dog is sitting in the tall grass"}

    """
    @dialyzer {:nowarn_function, {:caption, 1}}
    @dialyzer {:nowarn_function, {:caption, 2}}

    @spec caption(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, String.t()} | {:error, Image.error()}
    def caption(image, options \\ [])

    def caption(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :caption, []),
           {:ok, tensor} <- to_caption_tensor(image, options),
           server = Keyword.get(options, :server, @default_captioner_name),
           {:ok, %{results: [%{text: text} | _rest]}} <-
             ImageVision.Serving.run(server, tensor, :results, :caption) do
        {:ok, text}
      end
    end

    def caption(image, _options) do
      ImageVision.Errors.invalid_image(image, :caption)
    end

    @doc """
    Generates a natural-language caption for an image, like
    `caption/2`, and returns it or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `caption/2`.

    ### Returns

    * The caption as a `t:String.t/0`.

    ### Raises

    * `Image.Error` with the reasons `caption/2` returns.

    ### Example

        iex> puppy = Image.open!("./test/support/images/puppy.webp")
        iex> Image.Captioning.caption!(puppy)
        "a small dog is sitting in the tall grass"

    """
    @dialyzer {:nowarn_function, {:caption!, 1}}
    @dialyzer {:nowarn_function, {:caption!, 2}}

    @spec caption!(image :: Vimage.t(), options :: Keyword.t()) :: String.t()
    def caption!(image, options \\ []) do
      image
      |> caption(options)
      |> ImageVision.Errors.unwrap!()
    end

    defp to_caption_tensor(%Vimage{} = image, options) do
      backend = Keyword.get(options, :backend, Nx.default_backend())

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb) do
        Image.to_nx(srgb, shape: :hwc, backend: backend)
      end
    end
  end
end

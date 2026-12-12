if ImageVision.ortex_configured?() do
  defmodule Image.Background do
    @moduledoc """
    Foreground/background separation — "remove the background from
    this image".

    Two entry points cover different use cases:

    * `remove/2` — returns the input image with the foreground mask
      applied as an alpha channel. The background becomes
      transparent. Useful when you want a cutout you can drop onto
      another background or save as a transparent PNG.

    * `mask/2` — returns the foreground mask itself as a single-band
      `t:Vix.Vips.Image.t/0` (white = foreground, black = background).
      Useful when you want to do your own compositing.

    This is class-agnostic salient-object detection: the model
    decides what is "the subject" of the image and separates it from
    the rest. For a class-labeled segmentation use
    `Image.Segmentation.segment_panoptic/2` instead; for promptable
    per-object segmentation use `Image.Segmentation.segment/2`.

    ## Quick start

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, cutout} = Image.Background.remove(image)

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`remove!/2`, `mask!/2`) that returns the
    value or raises the error.

    ## Default model

    [BiRefNet lite](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX)
    — MIT licensed, ~220 MB. Current state-of-the-art for salient
    object detection / dichotomous image segmentation, distilled into
    a smaller variant suitable for general use.

    Override via `:repo` and `:model_file` to use the full BiRefNet
    or another compatible export.

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. The cutout and the mask are the right way up,
    as a viewer shows the photo. Call `Image.autorotate/1` on the image
    yourself before combining it with a mask from `mask/2`.

    ## Animations and documents

    An animated GIF or a PDF opened with `pages: :all` holds every page.
    The cutout and the mask are of the first page. Split the image with
    `Image.extract_pages/1` to use every page.

    ## Optional dependency

    This module is only available when [Ortex](https://hex.pm/packages/ortex)
    is configured in your application's `mix.exs`.

    """

    alias Vix.Vips.Image, as: Vimage

    @default_repo "onnx-community/BiRefNet_lite-ONNX"
    @default_model_file "onnx/model.onnx"

    # BiRefNet expects 1024×1024 RGB input.
    @input_size 1024

    # ImageNet normalisation (BiRefNet uses standard ImageNet stats).
    @imagenet_mean [0.485, 0.456, 0.406]
    @imagenet_std [0.229, 0.224, 0.225]

    @mask_options [repo: :string, model_file: :string]

    # One confidence per pixel.
    @output_shapes [{1, 1, @input_size, @input_size}]

    @doc """
    Removes the background from an image.

    Computes a foreground mask and returns the input image with that
    mask applied as the alpha channel. Background pixels become
    transparent.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:repo` is the HuggingFace repository for the BiRefNet ONNX
      export. The default is `"onnx-community/BiRefNet_lite-ONNX"`.

    * `:model_file` is the ONNX filename within the repo. The default
      is `"onnx/model.onnx"`.

    ### Returns

    * `{:ok, cutout}` where `cutout` is a `t:Vix.Vips.Image.t/0`
      with the foreground only and a soft alpha channel reflecting
      the model's confidence at the boundaries, or

    * `{:error, %Image.Error{}}` with the reasons `mask/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, cutout} = Image.Background.remove(image)
        iex> Image.has_alpha?(cutout)
        true

    """
    @spec remove(Vimage.t(), Keyword.t()) :: {:ok, Vimage.t()} | {:error, Image.error()}
    def remove(image, options \\ [])

    def remove(%Vimage{} = image, options) do
      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, mask_image} <- mask(image, options),
           {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb) do
        Image.add_alpha(srgb, mask_image)
      end
    end

    def remove(image, _options) do
      ImageVision.Errors.invalid_image(image, :remove)
    end

    @doc """
    Removes the background from an image, like `remove/2`, and returns
    the cutout or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `remove/2`.

    ### Returns

    * The cutout, a `t:Vix.Vips.Image.t/0` with an alpha channel.

    ### Raises

    * `Image.Error` with the reasons `remove/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> image
        ...> |> Image.Background.remove!()
        ...> |> Image.has_alpha?()
        true

    """
    @spec remove!(Vimage.t(), Keyword.t()) :: Vimage.t()
    def remove!(image, options \\ []) do
      image
      |> remove(options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Computes a foreground mask for an image.

    Returns a single-band greyscale image with the dimensions of the
    input image the right way up, where pixel intensity reflects the model's confidence that the
    pixel belongs to the foreground.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:repo` is the HuggingFace repository for the BiRefNet ONNX
      export. The default is `"onnx-community/BiRefNet_lite-ONNX"`.

    * `:model_file` is the ONNX filename within the repo. The default
      is `"onnx/model.onnx"`.

    ### Returns

    * `{:ok, mask}` where `mask` is a single-band
      `t:Vix.Vips.Image.t/0` with the width and height of the input
      image the right way up. Pixel values are in `[0, 255]` where higher values are more
      confidently foreground, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image or an option is not valid,
      `:download_failed`, `:cache_dir_unavailable` or
      `:model_load_failed` when the model cannot be fetched or loaded,
      and `:inference_failed` when the model fails to run or is not a
      background removal model.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, mask} = Image.Background.mask(image)
        iex> {Image.width(mask), Image.height(mask)} == {Image.width(image), Image.height(image)}
        true

    """
    @spec mask(Vimage.t(), Keyword.t()) :: {:ok, Vimage.t()} | {:error, Image.error()}
    def mask(image, options \\ [])

    def mask(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :mask, @mask_options) do
        mask_valid(image, options)
      end
    end

    def mask(image, _options) do
      ImageVision.Errors.invalid_image(image, :mask)
    end

    defp mask_valid(image, options) do
      repo = Keyword.get(options, :repo, @default_repo)
      model_file = Keyword.get(options, :model_file, @default_model_file)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, model} <- ImageVision.Onnx.load_cached(__MODULE__, repo, model_file),
           {:ok, tensor} <- preprocess(image),
           {:ok, {logits}} <- ImageVision.Onnx.run(model, tensor, @output_shapes) do
        logits
        |> Nx.backend_transfer(Nx.default_backend())
        |> postprocess(Image.width(image), Image.height(image))
      end
    end

    @doc """
    Computes a foreground mask for an image, like `mask/2`, and returns
    the mask or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `mask/2`.

    ### Returns

    * A single-band `t:Vix.Vips.Image.t/0` with the width and height
      of the input image the right way up.

    ### Raises

    * `Image.Error` with the reasons `mask/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> image
        ...> |> Image.Background.mask!()
        ...> |> Image.bands()
        1

    """
    @spec mask!(Vimage.t(), Keyword.t()) :: Vimage.t()
    def mask!(image, options \\ []) do
      image
      |> mask(options)
      |> ImageVision.Errors.unwrap!()
    end

    # --- Private --------------------------------------------------------

    # Resize to @input_size × @input_size (ignoring aspect — BiRefNet is
    # trained this way), normalise with ImageNet stats, transpose to
    # NCHW, add batch dim. Returns an f32 tensor of shape [1, 3, 1024, 1024].
    defp preprocess(%Vimage{} = image) do
      with {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb),
           {:ok, resized} <- force_resize(srgb),
           {:ok, tensor} <- Image.to_nx(resized) do
        tensor =
          tensor
          |> Nx.as_type(:f32)
          |> Nx.divide(255.0)
          |> NxImage.normalize(Nx.tensor(@imagenet_mean), Nx.tensor(@imagenet_std))
          |> Nx.transpose(axes: [2, 0, 1])
          |> Nx.new_axis(0)

        {:ok, tensor}
      end
    end

    defp force_resize(image) do
      Image.thumbnail(image, @input_size, height: @input_size, resize: :force)
    end

    # Squeeze [1, 1, H, W] → [H, W], apply sigmoid, scale to [0, 255] u8,
    # turn into a Vimage with named axes (so vips reads the row stride
    # correctly), and resize back to the original image dimensions.
    defp postprocess(logits, orig_w, orig_h) do
      tensor =
        logits
        |> Nx.squeeze(axes: [0, 1])
        |> Nx.sigmoid()
        |> Nx.multiply(255)
        |> Nx.as_type(:u8)
        |> Nx.new_axis(2)
        |> Nx.rename([:height, :width, :bands])

      with {:ok, mask} <- Image.from_nx(tensor) do
        Image.resize(mask, orig_w / @input_size, vertical_scale: orig_h / @input_size)
      end
    end
  end
end

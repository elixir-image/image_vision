if ImageVision.ortex_configured?() do
  defmodule Image.Segmentation do
    @moduledoc """
    Image segmentation — which pixels belong to which object?

    Two complementary entry points cover different use cases:

    * `segment/2` — **promptable segmentation** via SAM 2. Click a
      point or draw a box and get back a precise mask for that object.
      Great for "cut out this foreground" or "mask this product".

    * `segment_panoptic/2` — **class-labeled segmentation** via
      DETR-panoptic. Every region in the image gets a class label
      (`person`, `car`, `sky`, `road`…). Great for "what's in this
      image and where?"

    ## Quick start

        # Mask the object at the centre of the image
        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, %{mask: mask, score: _}} = Image.Segmentation.segment(image)

        # Mask the object at a specific point
        iex> {:ok, %{mask: mask}} = Image.Segmentation.segment(image, prompt: {:point, 650, 433})

        # Class-label every region
        iex> meetup = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> {:ok, segments} = Image.Segmentation.segment_panoptic(meetup)
        iex> segments |> Enum.map(& &1.label) |> Enum.uniq() |> Enum.take(3)
        ["cup", "person", "chair"]

    ## Composing results with an image

        # Make the masked object the only visible content (alpha mask)
        iex> {:ok, cutout} = Image.Segmentation.apply_mask(image, mask)

        # Colour-coded overlay of all segments
        iex> {:ok, overlay} = Image.Segmentation.compose_overlay(meetup, segments)

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`segment!/2`, `segment_panoptic!/2`,
    `apply_mask!/2`, `compose_overlay!/3`) that returns the value or
    raises the error.

    ## Default models

    * **Promptable** — `SharpAI/sam2-hiera-tiny-onnx` (SAM 2 Tiny,
      Apache 2.0, encoder ~134 MB + decoder ~21 MB). Downloaded on
      first call via `ImageVision.ModelCache`.

    * **Class-labeled** — `Xenova/detr-resnet-50-panoptic` (DETR
      ResNet-50, Apache 2.0, ~172 MB). 133 COCO panoptic classes
      covering everyday things and stuff.

    Both can be overridden via options — see `segment/2` and
    `segment_panoptic/2` for details.

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. Prompts and masks are in the coordinates of the
    picture the right way up, as a viewer shows it. `apply_mask/2` and
    `compose_overlay/3` turn the image upright before combining it with
    a mask. Call `Image.autorotate/1` on the image yourself before
    combining it with a mask in any other way.

    ## Animations and documents

    An animated GIF or a PDF opened with `pages: :all` holds every page.
    The masks are of the first page, and `apply_mask/2` and
    `compose_overlay/3` return an image made from the first page. Split
    the image with `Image.extract_pages/1` to use every page.

    ## Optional dependency

    This module is only available when
    [Ortex](https://hex.pm/packages/ortex) is configured in your
    application's `mix.exs`.

    """

    import ImageVision.Options, only: [is_coordinate: 1]

    alias Vix.Vips.Image, as: Vimage

    # --- SAM 2 defaults -------------------------------------------------

    @sam_repo "SharpAI/sam2-hiera-tiny-onnx"
    @sam_encoder_file "encoder.onnx"
    @sam_decoder_file "decoder.onnx"
    @sam_input_size 1024

    # --- DETR-panoptic defaults -----------------------------------------

    @detr_repo "Xenova/detr-resnet-50-panoptic"
    @detr_model_file "onnx/model.onnx"
    @detr_config_file "config.json"
    # Resize short side to 800, keeping aspect (standard DETR pre-processing).
    # The sizes the model was trained with, from its preprocessor_config.json.
    @detr_short_side 800
    @detr_long_side 1333
    @detr_no_object_class 250

    # Canonical COCO panoptic id → label map (133 categories, IDs 1-200
    # with gaps), drawn from the official panoptic_coco_categories.json:
    # https://github.com/cocodataset/panopticapi/blob/master/panoptic_coco_categories.json
    #
    # Used as a fallback for IDs where the model's config.json carries
    # a placeholder `"LABEL_n"` instead of the real class name. Both the
    # original `facebook/detr-resnet-50-panoptic` config and the Xenova
    # ONNX repackage drop the names for IDs 183-200 (the COCO panoptic
    # "merged" stuff classes — sky-other-merged, mountain-merged, etc.),
    # even though the model predicts them confidently.
    @coco_panoptic_id2label %{
      1 => "person",
      2 => "bicycle",
      3 => "car",
      4 => "motorcycle",
      5 => "airplane",
      6 => "bus",
      7 => "train",
      8 => "truck",
      9 => "boat",
      10 => "traffic light",
      11 => "fire hydrant",
      13 => "stop sign",
      14 => "parking meter",
      15 => "bench",
      16 => "bird",
      17 => "cat",
      18 => "dog",
      19 => "horse",
      20 => "sheep",
      21 => "cow",
      22 => "elephant",
      23 => "bear",
      24 => "zebra",
      25 => "giraffe",
      27 => "backpack",
      28 => "umbrella",
      31 => "handbag",
      32 => "tie",
      33 => "suitcase",
      34 => "frisbee",
      35 => "skis",
      36 => "snowboard",
      37 => "sports ball",
      38 => "kite",
      39 => "baseball bat",
      40 => "baseball glove",
      41 => "skateboard",
      42 => "surfboard",
      43 => "tennis racket",
      44 => "bottle",
      46 => "wine glass",
      47 => "cup",
      48 => "fork",
      49 => "knife",
      50 => "spoon",
      51 => "bowl",
      52 => "banana",
      53 => "apple",
      54 => "sandwich",
      55 => "orange",
      56 => "broccoli",
      57 => "carrot",
      58 => "hot dog",
      59 => "pizza",
      60 => "donut",
      61 => "cake",
      62 => "chair",
      63 => "couch",
      64 => "potted plant",
      65 => "bed",
      67 => "dining table",
      70 => "toilet",
      72 => "tv",
      73 => "laptop",
      74 => "mouse",
      75 => "remote",
      76 => "keyboard",
      77 => "cell phone",
      78 => "microwave",
      79 => "oven",
      80 => "toaster",
      81 => "sink",
      82 => "refrigerator",
      84 => "book",
      85 => "clock",
      86 => "vase",
      87 => "scissors",
      88 => "teddy bear",
      89 => "hair drier",
      90 => "toothbrush",
      92 => "banner",
      93 => "blanket",
      95 => "bridge",
      100 => "cardboard",
      107 => "counter",
      109 => "curtain",
      112 => "door-stuff",
      118 => "floor-wood",
      119 => "flower",
      122 => "fruit",
      125 => "gravel",
      128 => "house",
      130 => "light",
      133 => "mirror-stuff",
      138 => "net",
      141 => "pillow",
      144 => "platform",
      145 => "playingfield",
      147 => "railroad",
      148 => "river",
      149 => "road",
      151 => "roof",
      154 => "sand",
      155 => "sea",
      156 => "shelf",
      159 => "snow",
      161 => "stairs",
      166 => "tent",
      168 => "towel",
      171 => "wall-brick",
      175 => "wall-stone",
      176 => "wall-tile",
      177 => "wall-wood",
      178 => "water-other",
      180 => "window-blind",
      181 => "window-other",
      184 => "tree-merged",
      185 => "fence-merged",
      186 => "ceiling-merged",
      187 => "sky-other-merged",
      188 => "cabinet-merged",
      189 => "table-merged",
      190 => "floor-other-merged",
      191 => "pavement-merged",
      192 => "mountain-merged",
      193 => "grass-merged",
      194 => "dirt-merged",
      195 => "paper-merged",
      196 => "food-other-merged",
      197 => "building-other-merged",
      198 => "rock-merged",
      199 => "wall-other-merged",
      200 => "rug-merged"
    }

    @default_min_score 0.5

    # ImageNet normalisation (shared by both models).
    # Kept as plain lists — Nx.tensor/1 cannot be called at compile time
    # when the Nx backend is not yet started.
    @imagenet_mean [0.485, 0.456, 0.406]
    @imagenet_std [0.229, 0.224, 0.225]

    @segment_options [
      repo: :string,
      encoder_file: :string,
      decoder_file: :string,
      min_score: :unit_interval
    ]
    @panoptic_options [repo: :string, model_file: :string, min_score: :unit_interval]

    # The encoder's high_res_feats_0, high_res_feats_1 and image_embed.
    @encoder_shapes [{1, nil, nil, nil}, {1, nil, nil, nil}, {1, nil, nil, nil}]
    # Three candidate masks and the score of each.
    @decoder_shapes [{1, 3, 256, 256}, {1, 3}]
    # A class, a box and a mask per query.
    @panoptic_shapes [{1, nil, nil}, {1, nil, 4}, {1, nil, nil, nil}]

    # Colours `compose_overlay/3` cycles through, one per segment.
    @overlay_colors [
      [255, 0, 0],
      [0, 255, 0],
      [0, 0, 255],
      [255, 165, 0],
      [128, 0, 128],
      [0, 255, 255],
      [255, 20, 147],
      [0, 128, 0]
    ]

    @typedoc """
    A segmented region returned by `segment_panoptic/2`.

    * `:label` — COCO panoptic class name, e.g. `"person"` or `"road"`.
    * `:score` — confidence score in `[0.0, 1.0]`.
    * `:mask` — single-band `t:Vix.Vips.Image.t/0` with the dimensions
      of the image the right way up; white (255) pixels belong to this
      segment, black (0) do not.

    """
    @type segment :: %{
            label: String.t(),
            score: float(),
            mask: Vimage.t()
          }

    @typedoc """
    A mask returned by `segment/2`.

    * `:score` — SAM IoU prediction score.
    * `:mask` — single-band `t:Vix.Vips.Image.t/0` with the dimensions
      of the image the right way up; white pixels are the segmented
      object.

    """
    @type mask_result :: %{score: float(), mask: Vimage.t()}

    # --- Public API: segment/2 (SAM 2 promptable) -----------------------

    @doc """
    Segments an object in an image using SAM 2.

    Accepts an optional point or box prompt to select which object to
    segment. With no prompt, the centre of the image is used.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:prompt` selects what to segment, in pixel coordinates of the
      image the right way up:
      * `:auto` — segment the object at the image centre (default).
      * `{:point, x, y}` — segment the object at pixel `(x, y)`.
      * `{:box, x, y, w, h}` — segment the object inside the box.
      * A list of `{:point, x, y}` tuples for multi-point prompting.

    * `:multimask` — when `true`, returns all three SAM candidate masks
      as a list sorted by descending score. When `false` (default),
      returns only the best mask as a single `t:mask_result/0`.

    * `:min_score` — minimum IoU score, a float in `[0.0, 1.0]`, to
      return when `:multimask` is `true`. The default is `0.0`.

    * `:repo` — HuggingFace repo for the SAM 2 ONNX models. Default
      is `"SharpAI/sam2-hiera-tiny-onnx"`.

    * `:encoder_file` — encoder ONNX filename within the repo. Default
      is `"encoder.onnx"`.

    * `:decoder_file` — decoder ONNX filename within the repo. Default
      is `"decoder.onnx"`.

    ### Returns

    * `{:ok, mask_result}` with a `t:mask_result/0` map when
      `:multimask` is `false`, or

    * `{:ok, mask_results}` with a list of `t:mask_result/0` maps
      sorted by descending `:score` when `:multimask` is `true`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `:prompt` is not one of the forms
      above or another option is not valid, `:download_failed`,
      `:cache_dir_unavailable` or `:model_load_failed` when a model
      cannot be fetched or loaded, and `:inference_failed` when a model
      fails to run or is not a SAM 2 model.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, %{score: score, mask: mask}} = Image.Segmentation.segment(image)
        iex> score > 0.0
        true
        iex> match?(%Vix.Vips.Image{}, mask)
        true

    """
    @spec segment(Vimage.t(), Keyword.t()) ::
            {:ok, mask_result() | [mask_result()]} | {:error, Image.Error.t()}
    def segment(image, options \\ [])

    def segment(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :segment, @segment_options),
           {:ok, image} <- ImageVision.Orientation.upright(image) do
        segment_upright(image, options)
      end
    end

    def segment(image, _options) do
      ImageVision.Errors.invalid_image(image, :segment)
    end

    defp segment_upright(image, options) do
      prompt = Keyword.get(options, :prompt, :auto)
      repo = Keyword.get(options, :repo, @sam_repo)
      encoder_file = Keyword.get(options, :encoder_file, @sam_encoder_file)
      decoder_file = Keyword.get(options, :decoder_file, @sam_decoder_file)

      orig_w = Image.width(image)
      orig_h = Image.height(image)
      input_scale = max(orig_w, orig_h) / @sam_input_size

      with {:ok, {point_coords, point_labels}} <-
             encode_sam_prompt(prompt, orig_w, orig_h, input_scale),
           {:ok, encoder} <- ImageVision.Onnx.load_cached(__MODULE__, repo, encoder_file),
           {:ok, decoder} <- ImageVision.Onnx.load_cached(__MODULE__, repo, decoder_file),
           {:ok, {preprocessed, resized_w, resized_h}} <- sam_preprocess(image),
           {:ok, embeddings} <- sam_encode(encoder, preprocessed),
           {:ok, {masks_raw, iou_preds}} <-
             sam_decode(decoder, embeddings, point_coords, point_labels) do
        geometry = {orig_w, orig_h, resized_w, resized_h}
        sam_results(masks_raw, iou_preds, geometry, options)
      end
    end

    @doc """
    Segments an object in an image using SAM 2, like `segment/2`, and
    returns the mask result or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `segment/2`.

    ### Returns

    * A `t:mask_result/0` map, or a list of them when `:multimask` is
      `true`.

    ### Raises

    * `Image.Error` with the reasons `segment/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> %{score: _, mask: mask} = Image.Segmentation.segment!(image)
        iex> Image.bands(mask)
        1

    """
    @spec segment!(Vimage.t(), Keyword.t()) :: mask_result() | [mask_result()]
    def segment!(image, options \\ []) do
      image
      |> segment(options)
      |> ImageVision.Errors.unwrap!()
    end

    # --- Public API: segment_panoptic/2 (DETR-panoptic) ----------------

    @doc """
    Segments and labels every region in an image using DETR-panoptic.

    Returns one segment per detected object or region, each with a
    class label, confidence score, and a binary mask. Covers the 133 COCO
    panoptic categories including everyday objects (`person`, `car`,
    `dog`) and background regions (`sky`, `road`, `grass`).

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:min_score` — minimum confidence score, a float in
      `[0.0, 1.0]`, to include a segment. The default is `0.5`.

    * `:repo` — HuggingFace repo for the ONNX model. Default is
      `"Xenova/detr-resnet-50-panoptic"`.

    * `:model_file` — ONNX filename within the repo. Default is
      `"onnx/model.onnx"`. Use `"onnx/model_quantized.onnx"` (~44 MB)
      for a much smaller model with some accuracy loss.

    ### Returns

    * `{:ok, segments}` where `segments` is a list of `t:segment/0`
      maps sorted by descending `:score`. It may be empty if no segment
      meets `:min_score`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image or an option is not valid,
      `:download_failed`, `:cache_dir_unavailable` or
      `:model_load_failed` when the model or its label map cannot be
      fetched or loaded, and `:inference_failed` when the model fails
      to run or is not a DETR-panoptic model.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, segments} = Image.Segmentation.segment_panoptic(image)
        iex> Enum.all?(segments, &match?(%{label: _, score: _, mask: _}, &1))
        true

    """
    @spec segment_panoptic(Vimage.t(), Keyword.t()) ::
            {:ok, [segment()]} | {:error, Image.Error.t()}
    def segment_panoptic(image, options \\ [])

    def segment_panoptic(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :segment_panoptic, @panoptic_options) do
        segment_panoptic_valid(image, options)
      end
    end

    def segment_panoptic(image, _options) do
      ImageVision.Errors.invalid_image(image, :segment_panoptic)
    end

    defp segment_panoptic_valid(image, options) do
      min_score = Keyword.get(options, :min_score, @default_min_score)
      repo = Keyword.get(options, :repo, @detr_repo)
      model_file = Keyword.get(options, :model_file, @detr_model_file)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, model} <- ImageVision.Onnx.load_cached(__MODULE__, repo, model_file),
           {:ok, id2label} <- load_detr_labels(repo),
           {:ok, batch} <- detr_preprocess(image),
           {:ok, {logits, _pred_boxes, pred_masks}} <-
             ImageVision.Onnx.run(model, batch, @panoptic_shapes) do
        logits = Nx.backend_transfer(logits, Nx.default_backend())
        pred_masks = Nx.backend_transfer(pred_masks, Nx.default_backend())

        detr_postprocess(logits, pred_masks, id2label,
          orig_w: Image.width(image),
          orig_h: Image.height(image),
          min_score: min_score
        )
      end
    end

    @doc """
    Segments and labels every region in an image, like
    `segment_panoptic/2`, and returns the segments or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `segment_panoptic/2`.

    ### Returns

    * A list of `t:segment/0` maps sorted by descending `:score`.

    ### Raises

    * `Image.Error` with the reasons `segment_panoptic/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> segments = Image.Segmentation.segment_panoptic!(image)
        iex> is_list(segments)
        true

    """
    @spec segment_panoptic!(Vimage.t(), Keyword.t()) :: [segment()]
    def segment_panoptic!(image, options \\ []) do
      image
      |> segment_panoptic(options)
      |> ImageVision.Errors.unwrap!()
    end

    # --- Public API: helpers --------------------------------------------

    @doc """
    Applies a mask as the alpha channel of an image.

    White pixels in the mask become fully opaque; black pixels become
    fully transparent. The result is an RGBA image suitable for
    compositing or exporting with transparency. An image or mask with
    an EXIF orientation tag is turned upright first.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `mask` is a single-band `t:Vix.Vips.Image.t/0` of the same
      dimensions, such as the `:mask` field of `t:mask_result/0` or
      `t:segment/0`.

    ### Returns

    * `{:ok, image}` — an RGBA `t:Vix.Vips.Image.t/0`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` or `mask` is not an image.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, %{mask: mask}} = Image.Segmentation.segment(image)
        iex> {:ok, cutout} = Image.Segmentation.apply_mask(image, mask)
        iex> Image.bands(cutout)
        4

    """
    @spec apply_mask(Vimage.t(), Vimage.t()) ::
            {:ok, Vimage.t()} | {:error, Image.error()}
    def apply_mask(%Vimage{} = image, %Vimage{} = mask) do
      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, mask} <- ImageVision.Orientation.upright(mask),
           {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb) do
        Image.add_alpha(srgb, mask)
      end
    end

    def apply_mask(%Vimage{}, mask) do
      ImageVision.Errors.invalid_image(mask, :apply_mask)
    end

    def apply_mask(image, _mask) do
      ImageVision.Errors.invalid_image(image, :apply_mask)
    end

    @doc """
    Applies a mask as the alpha channel of an image, like
    `apply_mask/2`, and returns the result or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `mask` is a single-band `t:Vix.Vips.Image.t/0` of the same
      dimensions.

    ### Returns

    * An RGBA `t:Vix.Vips.Image.t/0`.

    ### Raises

    * `Image.Error` with the reasons `apply_mask/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> %{mask: mask} = Image.Segmentation.segment!(image)
        iex> image
        ...> |> Image.Segmentation.apply_mask!(mask)
        ...> |> Image.has_alpha?()
        true

    """
    @spec apply_mask!(Vimage.t(), Vimage.t()) :: Vimage.t()
    def apply_mask!(image, mask) do
      image
      |> apply_mask(mask)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Overlays colour-coded segment masks on an image.

    Each segment gets a distinct colour. Useful for visualising the
    output of `segment_panoptic/2`. An image or mask with an EXIF
    orientation tag is turned upright first.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `segments` is the list returned by `segment_panoptic/2`, or any
      list of maps with `:mask` and `:label` keys.

    * `options` is a keyword list of options.

    ### Options

    * `:alpha` — opacity of the overlay as a float in `[0.0, 1.0]`.
      The default is `0.5`.

    ### Returns

    * `{:ok, annotated_image}`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image, `segments` is not a list of maps
      with a `:mask` image, or `:alpha` is not a number in
      `[0.0, 1.0]`.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> {:ok, segments} = Image.Segmentation.segment_panoptic(image)
        iex> {:ok, overlay} = Image.Segmentation.compose_overlay(image, segments)
        iex> match?(%Vix.Vips.Image{}, overlay)
        true

    """
    @spec compose_overlay(Vimage.t(), [segment() | mask_result()], Keyword.t()) ::
            {:ok, Vimage.t()} | {:error, Image.error()}
    def compose_overlay(image, segments, options \\ [])

    def compose_overlay(%Vimage{} = image, segments, options) do
      with :ok <- ImageVision.Options.validate(options, :compose_overlay, alpha: :unit_interval) do
        if ImageVision.Options.list_of?(segments, &segment_with_mask?/1) do
          alpha = Keyword.get(options, :alpha, 0.5)
          overlay_segments(image, segments, round(alpha * 255))
        else
          ImageVision.Errors.invalid_argument(
            segments,
            :compose_overlay,
            "a list of maps with a :mask image"
          )
        end
      end
    end

    def compose_overlay(image, _segments, _options) do
      ImageVision.Errors.invalid_image(image, :compose_overlay)
    end

    @doc """
    Overlays colour-coded segment masks on an image, like
    `compose_overlay/3`, and returns the annotated image or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `segments` is the list returned by `segment_panoptic/2`, or any
      list of maps with `:mask` and `:label` keys.

    * `options` is a keyword list of options.

    ### Options

    * The options of `compose_overlay/3`.

    ### Returns

    * The annotated `t:Vix.Vips.Image.t/0`.

    ### Raises

    * `Image.Error` with the reasons `compose_overlay/3` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/puppy.webp")
        iex> segments = Image.Segmentation.segment_panoptic!(image)
        iex> overlay = Image.Segmentation.compose_overlay!(image, segments)
        iex> match?(%Vix.Vips.Image{}, overlay)
        true

    """
    @spec compose_overlay!(Vimage.t(), [segment() | mask_result()], Keyword.t()) :: Vimage.t()
    def compose_overlay!(image, segments, options \\ []) do
      image
      |> compose_overlay(segments, options)
      |> ImageVision.Errors.unwrap!()
    end

    defp segment_with_mask?(%{mask: %Vimage{}}) do
      true
    end

    defp segment_with_mask?(_other) do
      false
    end

    defp overlay_segments(image, segments, opacity) do
      with {:ok, image} <- ImageVision.Orientation.upright(image) do
        segments
        |> Enum.with_index()
        |> Enum.reduce_while({:ok, image}, &overlay_step(&1, &2, opacity))
      end
    end

    defp overlay_step({%{mask: mask}, index}, {:ok, base}, opacity) do
      color = Enum.at(@overlay_colors, rem(index, length(@overlay_colors)))

      case build_color_overlay(mask, color, opacity, base) do
        {:ok, composite} -> {:cont, {:ok, composite}}
        {:error, _reason} = error -> {:halt, error}
      end
    end

    # --- Private: SAM 2 pre/encode/decode -------------------------------

    # Resize so longest edge = @sam_input_size, embed in square canvas
    # at top-left. Returns {tensor [1,3,1024,1024], resized_w, resized_h}.
    defp sam_preprocess(%Vimage{} = image) do
      with {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb),
           {:ok, resized} <- Image.thumbnail(srgb, @sam_input_size),
           {:ok, padded} <- Image.embed(resized, @sam_input_size, @sam_input_size, x: 0, y: 0),
           {:ok, tensor} <- Image.to_nx(padded) do
        {:ok, {normalize(tensor), Image.width(resized), Image.height(resized)}}
      end
    end

    # Scales to [0, 1], applies ImageNet normalisation, transposes HWC to
    # CHW and adds the batch axis.
    defp normalize(tensor) do
      tensor
      |> Nx.as_type(:f32)
      |> Nx.divide(255.0)
      |> NxImage.normalize(Nx.tensor(@imagenet_mean), Nx.tensor(@imagenet_std))
      |> Nx.transpose(axes: [2, 0, 1])
      |> Nx.new_axis(0)
    end

    defp sam_encode(encoder, tensor) do
      # Model outputs in order: high_res_feats_0, high_res_feats_1, image_embed
      with {:ok, {high_res_feats_0, high_res_feats_1, image_embed}} <-
             ImageVision.Onnx.run(encoder, tensor, @encoder_shapes) do
        {:ok, {image_embed, high_res_feats_0, high_res_feats_1}}
      end
    end

    # Converts a user prompt into SAM point_coords + point_labels tensors.
    # Coords are in the 1024×1024 input space.
    defp encode_sam_prompt(:auto, orig_w, orig_h, input_scale) do
      cx = orig_w / 2
      cy = orig_h / 2
      encode_sam_prompt({:point, cx, cy}, orig_w, orig_h, input_scale)
    end

    defp encode_sam_prompt({:point, x, y}, _orig_w, _orig_h, scale)
         when is_coordinate(x) and is_coordinate(y) do
      coords = Nx.tensor([[[x / scale, y / scale]]], type: :f32)
      labels = Nx.tensor([[1]], type: :f32)
      {:ok, {coords, labels}}
    end

    defp encode_sam_prompt({:box, x, y, w, h}, _orig_w, _orig_h, scale)
         when is_coordinate(x) and is_coordinate(y) and is_coordinate(w) and is_coordinate(h) do
      # Box uses two corner points with labels 2 (top-left) and 3 (bottom-right)
      coords =
        Nx.tensor(
          [[[x / scale, y / scale], [(x + w) / scale, (y + h) / scale]]],
          type: :f32
        )

      labels = Nx.tensor([[2, 3]], type: :f32)
      {:ok, {coords, labels}}
    end

    defp encode_sam_prompt([_ | _] = points, _orig_w, _orig_h, scale) do
      if ImageVision.Options.list_of?(points, &point?/1) do
        coords_list = Enum.map(points, fn {:point, x, y} -> [x / scale, y / scale] end)
        labels_list = List.duplicate(1, length(points))
        coords = Nx.tensor([coords_list], type: :f32)
        labels = Nx.tensor([labels_list], type: :f32)
        {:ok, {coords, labels}}
      else
        invalid_prompt(points)
      end
    end

    defp encode_sam_prompt(prompt, _orig_w, _orig_h, _scale) do
      invalid_prompt(prompt)
    end

    defp point?({:point, x, y}) when is_coordinate(x) and is_coordinate(y) do
      true
    end

    defp point?(_other) do
      false
    end

    defp invalid_prompt(prompt) do
      ImageVision.Errors.invalid_argument(
        prompt,
        :segment,
        ":auto, {:point, x, y}, {:box, x, y, w, h} or a list of points for :prompt"
      )
    end

    defp sam_decode(decoder, embeddings, point_coords, point_labels) do
      {image_embed, high_res_feats_0, high_res_feats_1} = embeddings
      mask_input = Nx.broadcast(Nx.tensor(0, type: :f32), {1, 1, 256, 256})
      has_mask = Nx.tensor([0], type: :f32)

      inputs = {
        image_embed,
        high_res_feats_0,
        high_res_feats_1,
        point_coords,
        point_labels,
        mask_input,
        has_mask
      }

      with {:ok, {masks, iou_predictions}} <-
             ImageVision.Onnx.run(decoder, inputs, @decoder_shapes) do
        {:ok,
         {
           Nx.backend_transfer(masks, Nx.default_backend()),
           Nx.backend_transfer(iou_predictions, Nx.default_backend())
         }}
      end
    end

    # masks_raw is [1, 3, 256, 256]: three candidate masks, each upscaled
    # to the original image size.
    defp sam_results(masks_raw, iou_preds, geometry, options) do
      if Keyword.get(options, :multimask, false) do
        min_score = Keyword.get(options, :min_score, 0.0)
        multimask_results(masks_raw, iou_preds, geometry, min_score)
      else
        best_index =
          iou_preds[0]
          |> Nx.argmax()
          |> Nx.to_number()

        mask_result(masks_raw, iou_preds, best_index, geometry)
      end
    end

    defp multimask_results(masks_raw, iou_preds, geometry, min_score) do
      indices = Enum.filter(0..2, &(Nx.to_number(iou_preds[0][&1]) >= min_score))

      with {:ok, results} <-
             ImageVision.Errors.map_ok(indices, &mask_result(masks_raw, iou_preds, &1, geometry)) do
        {:ok, Enum.sort_by(results, & &1.score, :desc)}
      end
    end

    defp mask_result(masks_raw, iou_preds, index, {orig_w, orig_h, resized_w, resized_h}) do
      score = Nx.to_number(iou_preds[0][index])

      with {:ok, mask} <-
             sam_mask_to_image(masks_raw[0][index], orig_w, orig_h, resized_w, resized_h) do
        {:ok, %{score: score, mask: mask}}
      end
    end

    # Converts a SAM output mask tensor {256, 256} (logits) to a
    # single-band Vimage at original image dimensions.
    defp sam_mask_to_image(mask_tensor, orig_w, orig_h, resized_w, resized_h) do
      # The 256×256 mask covers the full 1024×1024 padded input space.
      # Crop to the valid region, which is resized_w×resized_h in input
      # space, scaled to mask space by the factor 256/1024 = 1/4.
      valid_h = round(resized_h * 256 / @sam_input_size)
      valid_w = round(resized_w * 256 / @sam_input_size)

      binary =
        mask_tensor
        |> Nx.slice([0, 0], [valid_h, valid_w])
        |> Nx.greater(0)
        |> Nx.multiply(255)
        |> Nx.as_type(:u8)
        |> Nx.new_axis(2)
        |> Nx.rename([:height, :width, :bands])

      with {:ok, mask} <- Image.from_nx(binary) do
        Image.resize(mask, orig_w / valid_w, vertical_scale: orig_h / valid_h)
      end
    end

    # --- Private: DETR-panoptic pre/post --------------------------------

    # Resize so short side = @detr_short_side, or so long side =
    # @detr_long_side where that gives a smaller image, preserving aspect
    # ratio. Without the second limit a long, thin image is enlarged many
    # times over: 3000 x 100 to 24000 x 800, which takes over a minute.
    # Returns {:ok, {batch_tensor, pixel_mask}}.
    defp detr_preprocess(%Vimage{} = image) do
      orig_w = Image.width(image)
      orig_h = Image.height(image)

      scale =
        min(@detr_short_side / min(orig_w, orig_h), @detr_long_side / max(orig_w, orig_h))

      target_w = max(1, round(orig_w * scale))
      target_h = max(1, round(orig_h * scale))

      with {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb),
           {:ok, resized} <- Image.thumbnail(srgb, target_w, height: target_h),
           {:ok, tensor} <- Image.to_nx(resized) do
        pixel_mask = Nx.broadcast(Nx.tensor(1, type: :s64), {1, 64, 64})
        {:ok, {normalize(tensor), pixel_mask}}
      end
    end

    # Resolves a class index to a human-readable label, preferring the
    # repo's id2label and falling back to the canonical COCO panoptic
    # map when the repo carries a `LABEL_n` placeholder.
    defp lookup_panoptic_label(id2label, class_idx) do
      case Map.get(id2label, to_string(class_idx)) do
        nil -> Map.get(@coco_panoptic_id2label, class_idx, "class_#{class_idx}")
        "LABEL_" <> _ -> Map.get(@coco_panoptic_id2label, class_idx, "class_#{class_idx}")
        name -> name
      end
    end

    # Loads id2label from config.json; kept in ImageVision.ModelRegistry.
    defp load_detr_labels(repo) do
      ImageVision.ModelRegistry.fetch({__MODULE__, :labels, repo}, fn ->
        read_detr_labels(repo)
      end)
    end

    defp read_detr_labels(repo) do
      with {:ok, path} <- ImageVision.ModelCache.fetch(repo, @detr_config_file),
           {:ok, raw} <- read_config(path) do
        decode_labels(raw, path)
      end
    end

    defp read_config(path) do
      case File.read(path) do
        {:ok, raw} ->
          {:ok, raw}

        {:error, reason} ->
          labels_error(path, "cannot read #{path}: #{:file.format_error(reason)}")
      end
    end

    # A config without an id2label map falls back to the canonical COCO
    # panoptic labels in `lookup_panoptic_label/2`. `:json.decode/1`
    # raises on malformed input and has no form that returns an error,
    # so the rescue is the boundary for a corrupt download.
    defp decode_labels(raw, path) do
      case :json.decode(raw) do
        %{"id2label" => %{} = id2label} -> {:ok, id2label}
        _other -> {:ok, %{}}
      end
    rescue
      ErlangError -> labels_error(path, "#{path} is not valid JSON")
    end

    defp labels_error(path, message) do
      {:error,
       Image.Error.exception(
         reason: :model_load_failed,
         operation: :load_labels,
         path: path,
         message: "Cannot load the DETR label map: " <> message
       )}
    end

    # Converts raw DETR-panoptic outputs into a list of segments.
    defp detr_postprocess(logits, pred_masks, id2label, options) do
      min_score = Keyword.fetch!(options, :min_score)
      orig_w = Keyword.fetch!(options, :orig_w)
      orig_h = Keyword.fetch!(options, :orig_h)

      # logits: [1, 100, 251] → numerically-stable softmax, pick top class per query
      query_logits = logits[0]

      scores_per_query =
        query_logits
        |> then(fn x ->
          shifted = Nx.subtract(x, Nx.reduce_max(x, axes: [-1], keep_axes: true))
          exp_x = Nx.exp(shifted)
          Nx.divide(exp_x, Nx.sum(exp_x, axes: [-1], keep_axes: true))
        end)

      best_class = Nx.argmax(scores_per_query, axis: -1)
      best_score = Nx.reduce_max(scores_per_query, axes: [-1])

      class_list = Nx.to_flat_list(best_class)
      score_list = Nx.to_flat_list(best_score)

      # pred_masks: [1, queries, H/4, W/4]
      {1, _num_queries, mask_h, mask_w} = Nx.shape(pred_masks)

      candidates =
        class_list
        |> Enum.zip(score_list)
        |> Enum.with_index()
        |> Enum.filter(fn {{class_idx, score}, _query_idx} ->
          class_idx != @detr_no_object_class and score >= min_score
        end)

      scale = {orig_w / mask_w, orig_h / mask_h}

      with {:ok, segments} <-
             ImageVision.Errors.map_ok(
               candidates,
               &panoptic_segment(&1, pred_masks, id2label, scale)
             ) do
        {:ok, Enum.sort_by(segments, & &1.score, :desc)}
      end
    end

    defp panoptic_segment({{class_idx, score}, query_idx}, pred_masks, id2label, scale) do
      {scale_x, scale_y} = scale

      binary =
        pred_masks[0][query_idx]
        |> Nx.sigmoid()
        |> Nx.greater(0.5)
        |> Nx.multiply(255)
        |> Nx.as_type(:u8)
        |> Nx.new_axis(2)
        |> Nx.rename([:height, :width, :bands])

      with {:ok, mask} <- Image.from_nx(binary),
           {:ok, mask} <- Image.resize(mask, scale_x, vertical_scale: scale_y) do
        label = lookup_panoptic_label(id2label, class_idx)
        {:ok, %{label: label, score: score, mask: mask}}
      end
    end

    # --- Private: overlay helper ----------------------------------------

    # Builds a coloured translucent overlay for one mask and composites
    # it onto the base image.
    defp build_color_overlay(%Vimage{} = mask, [r, g, b], opacity, %Vimage{} = base) do
      w = Image.width(base)
      h = Image.height(base)

      # Scale mask values by the desired opacity fraction (linear: out = in * a + b).
      with {:ok, mask} <- ImageVision.Orientation.upright(mask),
           {:ok, scaled_alpha} <- scale_alpha(mask, opacity),
           {:ok, color_layer} <- Image.new(w, h, color: [r, g, b]),
           {:ok, overlay} <- Image.add_alpha(color_layer, scaled_alpha) do
        Image.compose(base, overlay)
      end
    end

    defp scale_alpha(mask, opacity) do
      Image.Math.multiply(mask, opacity / 255.0)
    end
  end
end

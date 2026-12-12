if ImageVision.ortex_configured?() do
  defmodule Image.Detection do
    @moduledoc """
    Object detection — where are the objects in this image?

    Pass a `t:Vix.Vips.Image.t/0` to `detect/2` and get back a list
    of detected objects with their class labels, confidence scores,
    and bounding boxes.

    ## Quick start

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> {:ok, [%{label: _, score: _, box: _} | _]} = Image.Detection.detect(car)

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`detect!/2`, `draw_bbox_with_labels!/3`)
    that returns the value or raises the error.

    ## Default model

    The default is [RT-DETR](https://huggingface.co/onnx-community/rtdetr_r50vd) —
    a real-time, transformer-based detector that beats YOLOv8 on
    COCO and is **Apache 2.0 licensed** (unlike YOLOv8/11 which are
    AGPL). The ONNX export is hosted at
    `onnx-community/rtdetr_r50vd` and is downloaded on first call
    via `ImageVision.ModelCache`.

    * Model: `onnx-community/rtdetr_r50vd` / `onnx/model.onnx` (~175 MB).

    * Classes: 80 standard COCO classes (`person`, `bicycle`, `car`, …).

    * Output: per-query class scores (sigmoid) and `cxcywh` bounding
      boxes. RT-DETR is NMS-free by design — no Non-Maximum
      Suppression post-processing is required.

    ## Drawing detections

    Use `draw_bbox_with_labels/3` to overlay detections on the
    original image:

        image
        |> Image.Detection.detect!()
        |> Image.Detection.draw_bbox_with_labels!(image)

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. Boxes are in the coordinates of the picture the
    right way up, as a viewer shows it, and `draw_bbox_with_labels/3`
    draws on it that way up, so the two line up. Turn the image upright
    yourself before using a box for anything else, such as a crop:

        {:ok, {upright, _flags}} = Image.autorotate(image)
        {:ok, crop} = Image.crop(upright, x, y, width, height)

    ## Animations and documents

    An animated GIF or a PDF opened with `pages: :all` holds every page.
    `detect/2` finds the objects in the first page, and
    `draw_bbox_with_labels/3` returns the first page with the boxes
    drawn on it. Split the image with `Image.extract_pages/1` to use
    every page.

    ## Optional dependency

    This module is only available when [Ortex](https://hex.pm/packages/ortex)
    is configured in your application's `mix.exs`.

    """

    import ImageVision.Options, only: [is_coordinate: 1, is_unit_interval: 1]

    alias Vix.Vips.Image, as: Vimage

    @default_repo "onnx-community/rtdetr_r50vd"
    @default_filename "onnx/model.onnx"

    @input_size 640
    @num_classes 80
    @default_min_score 0.5

    # A score per class and a box for each query.
    @output_shapes [{1, nil, @num_classes}, {1, nil, 4}]

    @detect_options [repo: :string, filename: :string, min_score: :unit_interval]
    @draw_options [
      opacity: :unit_interval,
      stroke_width: :size,
      font_size: :size,
      palette: :colours
    ]

    # 10-colour high-contrast palette for `draw_bbox_with_labels/3`.
    @default_palette ~w(
      #e6194b #3cb44b #4363d8 #f58231 #911eb4
      #42d4f4 #f032e6 #bfef45 #469990 #9a6324
    )

    # Standard 80-class COCO labels in the order produced by the
    # HuggingFace RT-DETR `id2label` map. Baked at compile time so
    # the module works without `priv/` lookups.
    @coco_classes ~w(
      person bicycle car motorcycle airplane bus train truck boat
      traffic_light fire_hydrant stop_sign parking_meter bench bird
      cat dog horse sheep cow elephant bear zebra giraffe backpack
      umbrella handbag tie suitcase frisbee skis snowboard sports_ball
      kite baseball_bat baseball_glove skateboard surfboard tennis_racket
      bottle wine_glass cup fork knife spoon bowl banana apple sandwich
      orange broccoli carrot hot_dog pizza donut cake chair couch
      potted_plant bed dining_table toilet tv laptop mouse remote
      keyboard cell_phone microwave oven toaster sink refrigerator
      book clock vase scissors teddy_bear hair_drier toothbrush
    )
                  |> Enum.map(&String.replace(&1, "_", " "))

    @typedoc """
    A single detected object.

    * `:label` is one of the 80 COCO class names, e.g. `"person"`.

    * `:score` is the confidence score, a float in `[0.0, 1.0]`.

    * `:box` is `{x, y, width, height}` in pixel coordinates of the
      image the right way up. `(x, y)` is the top-left corner.

    """
    @type detection :: %{
            label: String.t(),
            score: float(),
            box: {non_neg_integer(), non_neg_integer(), pos_integer(), pos_integer()}
          }

    @doc """
    Detects objects in an image and returns a list of detections
    sorted by descending confidence.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:min_score` is the minimum confidence score, a float in
      `[0.0, 1.0]`, that a detection must meet to be returned. The
      default is `0.5`.

    * `:repo` is the HuggingFace repository for the model. The
      default is `"onnx-community/rtdetr_r50vd"`.

    * `:filename` is the ONNX file path within the repository. The
      default is `"onnx/model.onnx"`. Use `"onnx/model_quantized.onnx"`
      (~45 MB INT8) for a much smaller model with some accuracy loss.

    ### Returns

    * `{:ok, detections}` where `detections` is a list of
      `t:detection/0` maps sorted by descending `:score`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image or an option is not valid,
      `:download_failed`, `:cache_dir_unavailable` or
      `:model_load_failed` when the model cannot be fetched or loaded,
      and `:inference_failed` when the model fails to run or is not an
      object detection model.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> {:ok, [%{label: "car", score: _, box: _} | _]} =
        ...>   Image.Detection.detect(car, min_score: 0.5)

    """
    @spec detect(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, [detection()]} | {:error, Image.Error.t()}
    def detect(image, options \\ [])

    def detect(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :detect, @detect_options) do
        detect_valid(image, options)
      end
    end

    def detect(image, _options) do
      ImageVision.Errors.invalid_image(image, :detect)
    end

    defp detect_valid(image, options) do
      min_score = Keyword.get(options, :min_score, @default_min_score)
      repo = Keyword.get(options, :repo, @default_repo)
      filename = Keyword.get(options, :filename, @default_filename)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, model} <- ImageVision.Onnx.load_cached(__MODULE__, repo, filename),
           {:ok, {batch, scale_x, scale_y}} <- preprocess(image),
           {:ok, {logits, pred_boxes}} <-
             ImageVision.Onnx.run(model, batch, @output_shapes) do
        detections =
          postprocess(logits, pred_boxes, scale_x, scale_y,
            original_width: Image.width(image),
            original_height: Image.height(image),
            min_score: min_score
          )

        {:ok, detections}
      end
    end

    @doc """
    Detects objects in an image, like `detect/2`, and returns the list
    or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `detect/2`.

    ### Returns

    * A list of `t:detection/0` maps sorted by descending `:score`.

    ### Raises

    * `Image.Error` with the reasons `detect/2` returns.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> [%{label: "car", score: _, box: _} | _] = Image.Detection.detect!(car)

    """
    @spec detect!(image :: Vimage.t(), options :: Keyword.t()) :: [detection()]
    def detect!(image, options \\ []) do
      image
      |> detect(options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Draws bounding boxes with class labels onto an image.

    Builds an SVG overlay — one box and label per detection — and
    composites it onto the image. Each distinct class label gets a
    consistent colour so multiple detections of the same class are
    easy to identify at a glance.

    ### Arguments

    * `detections` is the list returned from `detect/2`, or any list of
      `t:detection/0` maps. A `:label` can be any text: it is drawn as
      it is, without its control characters.

    * `image` is the image upon which detection was run. It is turned
      upright first if it has an EXIF orientation tag.

    * `options` is a keyword list of options.

    ### Options

    * `:opacity` is the opacity of the label background, a float in
      `[0.0, 1.0]`. The default is `0.85`. Use `1.0` for fully
      opaque label backgrounds.

    * `:stroke_width` is the bounding box stroke width in pixels.
      The default is `2`.

    * `:font_size` is the label text size in pixels. The default
      is `13`.

    * `:palette` is a list of CSS colour strings used to assign
      colours to labels. Cycles if there are more labels than
      colours. The default is a 10-colour high-contrast palette.

    ### Returns

    * `{:ok, annotated_image}`, or

    * `{:error, %Image.Error{reason: :invalid_argument}}` when
      `detections` is not a list of `t:detection/0` maps, `image` is not
      an image, or an option is not valid.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> {:ok, detections} = Image.Detection.detect(car)
        iex> {:ok, annotated} = Image.Detection.draw_bbox_with_labels(detections, car)
        iex> match?(%Vix.Vips.Image{}, annotated)
        true

    """
    @spec draw_bbox_with_labels([detection()], Vimage.t(), Keyword.t()) ::
            {:ok, Vimage.t()} | {:error, Image.Error.t()}
    def draw_bbox_with_labels(detections, image, options \\ [])

    def draw_bbox_with_labels(detections, %Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :draw_bbox_with_labels, @draw_options) do
        if ImageVision.Options.list_of?(detections, &detection?/1) do
          draw_valid_boxes(detections, image, options)
        else
          ImageVision.Errors.invalid_argument(
            detections,
            :draw_bbox_with_labels,
            "a list of detection maps"
          )
        end
      end
    end

    def draw_bbox_with_labels(_detections, image, _options) do
      ImageVision.Errors.invalid_image(image, :draw_bbox_with_labels)
    end

    @doc """
    Draws bounding boxes with class labels onto an image, like
    `draw_bbox_with_labels/3`, and returns the annotated image or
    raises.

    ### Arguments

    * `detections` is the list returned from `detect/2`.

    * `image` is the image upon which detection was run. It is turned
      upright first if it has an EXIF orientation tag.

    * `options` is a keyword list of options.

    ### Options

    * The options of `draw_bbox_with_labels/3`.

    ### Returns

    * The annotated `t:Vix.Vips.Image.t/0`.

    ### Raises

    * `Image.Error` with the reasons `draw_bbox_with_labels/3` returns.

    ### Example

        iex> car = Image.open!("./test/support/images/lamborghini-forsennato-concept.jpg")
        iex> annotated =
        ...>   car
        ...>   |> Image.Detection.detect!()
        ...>   |> Image.Detection.draw_bbox_with_labels!(car)
        iex> match?(%Vix.Vips.Image{}, annotated)
        true

    """
    @spec draw_bbox_with_labels!([detection()], Vimage.t(), Keyword.t()) :: Vimage.t()
    def draw_bbox_with_labels!(detections, image, options \\ []) do
      detections
      |> draw_bbox_with_labels(image, options)
      |> ImageVision.Errors.unwrap!()
    end

    defp detection?(%{label: label, score: score, box: {x, y, w, h}})
         when is_unit_interval(score) and is_coordinate(x) and is_coordinate(y) and
                is_coordinate(w) and is_coordinate(h) do
      ImageVision.Options.text?(label)
    end

    defp detection?(_other) do
      false
    end

    defp draw_valid_boxes(detections, image, options) do
      palette = Keyword.get(options, :palette, @default_palette)
      opacity = Keyword.get(options, :opacity, 0.85)
      stroke_width = Keyword.get(options, :stroke_width, 2)
      font_size = Keyword.get(options, :font_size, 13)

      label_height = font_size + 5
      text_baseline = font_size + 1

      label_colors =
        detections
        |> Enum.map(& &1.label)
        |> Enum.uniq()
        |> Enum.zip(Stream.cycle(palette))
        |> Map.new()

      boxes_svg =
        Enum.map_join(detections, fn %{label: label, score: score, box: {x, y, w, h}} ->
          color = Map.fetch!(label_colors, label)
          text = "#{remove_control_characters(label)} #{Float.round(score * 100.0, 1)}%"
          label_y = max(0, y - label_height)
          label_w = round(String.length(text) * font_size * 0.55) + 8

          """
          <rect x="#{x}" y="#{y}" width="#{w}" height="#{h}"
                fill="none" stroke="#{color}" stroke-width="#{stroke_width}"/>
          <rect x="#{x}" y="#{label_y}" width="#{label_w}" height="#{label_height}"
                fill="#{color}" opacity="#{opacity}"/>
          <text x="#{x + 4}" y="#{label_y + text_baseline}"
                font-family="sans-serif" font-size="#{font_size}" font-weight="bold" fill="white">#{escape(text)}</text>
          """
        end)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, overlay} <- svg_overlay(boxes_svg, image) do
        Image.compose(image, overlay)
      end
    end

    # The characters an XML document cannot hold, even escaped. A label
    # is valid UTF-8 without NUL, which `detection?/1` checks.
    defp remove_control_characters(label) do
      String.replace(label, ~r/[\x{1}-\x{8}\x{B}\x{C}\x{E}-\x{1F}\x{FFFE}\x{FFFF}]/u, "")
    end

    # A label can be any text, so what is special in XML is escaped: it
    # would otherwise break the SVG or add shapes to it.
    defp escape(text) do
      text
      |> String.replace("&", "&amp;")
      |> String.replace("<", "&lt;")
      |> String.replace(">", "&gt;")
    end

    defp svg_overlay(body, image) do
      svg = """
      <svg xmlns="http://www.w3.org/2000/svg" width="#{Image.width(image)}" height="#{Image.height(image)}">
        #{body}
      </svg>
      """

      Image.open(svg, access: :sequential)
    end

    @doc """
    Returns the list of class labels the default model can detect.

    ### Returns

    * A list of 80 COCO class names as binaries, in the order used
      by RT-DETR.

    ### Example

        iex> classes = Image.Detection.classes()
        iex> length(classes)
        80
        iex> Enum.take(classes, 3)
        ["person", "bicycle", "car"]

    """
    @spec classes() :: [String.t()]
    def classes do
      @coco_classes
    end

    # --- Internal: model loading + preprocessing + post-processing ---

    # Prepares an image for RT-DETR: resize so the longest edge is
    # @input_size, pad with black to @input_size × @input_size in the
    # top-left, normalize with ImageNet mean/std, transpose to CHW,
    # add a batch axis. Returns the tensor plus the per-axis scale
    # factor needed to map predictions back to the original image.

    defp preprocess(%Vimage{} = image) do
      with {:ok, flattened} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flattened, :srgb),
           {:ok, resized} <- Image.thumbnail(srgb, @input_size),
           {:ok, padded} <- Image.embed(resized, @input_size, @input_size, x: 0, y: 0),
           {:ok, tensor} <- Image.to_nx(padded) do
        tensor =
          tensor
          |> Nx.as_type(:f32)
          |> Nx.divide(255.0)
          |> Nx.transpose(axes: [2, 0, 1])
          |> Nx.new_axis(0)

        scale_x = Image.width(image) / Image.width(resized)
        scale_y = Image.height(image) / Image.height(resized)

        {:ok, {tensor, scale_x, scale_y}}
      end
    end

    # Converts the raw RT-DETR outputs to a list of detections in
    # original-image pixel coordinates. RT-DETR emits @num_queries
    # query slots; each has @num_classes per-class logits (apply
    # sigmoid for scores) and a `cxcywh` bounding box normalized to
    # the model input. We pick the top class per query, threshold
    # by `:min_score`, scale boxes back to the original image, and
    # return them sorted by descending score.

    defp postprocess(logits, pred_boxes, scale_x, scale_y, options) do
      original_width = Keyword.fetch!(options, :original_width)
      original_height = Keyword.fetch!(options, :original_height)
      min_score = Keyword.fetch!(options, :min_score)

      scores =
        logits[0]
        |> Nx.backend_transfer(Nx.default_backend())
        |> Nx.sigmoid()

      boxes = Nx.backend_transfer(pred_boxes[0], Nx.default_backend())

      best_class = Nx.argmax(scores, axis: 1)
      best_score = Nx.reduce_max(scores, axes: [1])

      best_class_list = Nx.to_flat_list(best_class)
      best_score_list = Nx.to_flat_list(best_score)
      boxes_list = Nx.to_list(boxes)

      box_options = [
        scale_x: scale_x,
        scale_y: scale_y,
        max_width: original_width,
        max_height: original_height
      ]

      Enum.zip([best_class_list, best_score_list, boxes_list])
      |> Enum.flat_map(&query_detection(&1, min_score, box_options))
      |> Enum.sort_by(& &1.score, :desc)
    end

    defp query_detection({class_idx, score, [cx, cy, w, h]}, min_score, box_options) do
      if score >= min_score and class_idx >= 0 and class_idx < @num_classes do
        cx
        |> cxcywh_to_xywh(cy, w, h, box_options)
        |> detection(class_idx, score)
      else
        []
      end
    end

    defp detection(nil, _class_idx, _score) do
      []
    end

    defp detection(box, class_idx, score) do
      [%{label: Enum.at(@coco_classes, class_idx), score: score, box: box}]
    end

    # Converts a normalized `cxcywh` box (each coord in [0, 1] over
    # the model's @input_size × @input_size input) into `{x, y, w, h}`
    # pixel coordinates on the original image. Clips to image bounds
    # and returns nil if the result has zero area.

    defp cxcywh_to_xywh(cx, cy, w, h, options) do
      scale_x = Keyword.fetch!(options, :scale_x)
      scale_y = Keyword.fetch!(options, :scale_y)
      max_width = Keyword.fetch!(options, :max_width)
      max_height = Keyword.fetch!(options, :max_height)

      input_size = @input_size

      cx_px = cx * input_size * scale_x
      cy_px = cy * input_size * scale_y
      w_px = w * input_size * scale_x
      h_px = h * input_size * scale_y

      x1 = max(0, round(cx_px - w_px / 2))
      y1 = max(0, round(cy_px - h_px / 2))
      x2 = min(max_width, round(cx_px + w_px / 2))
      y2 = min(max_height, round(cy_px + h_px / 2))

      width = x2 - x1
      height = y2 - y1

      if width > 0 and height > 0 do
        {x1, y1, width, height}
      else
        nil
      end
    end
  end
end

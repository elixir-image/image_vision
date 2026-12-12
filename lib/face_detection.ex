if ImageVision.ortex_configured?() do
  defmodule Image.FaceDetection do
    @moduledoc """
    Face detection — where are the faces in this image?

    Returns one entry per detected face, each with a bounding box,
    a confidence score, and five facial landmarks (right eye,
    left eye, nose tip, right mouth corner, left mouth corner).

    ## Quick start

        iex> image = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> {:ok, [%{box: _, score: _, landmarks: _} | _]} = Image.FaceDetection.detect(image)

    Every function returns `{:ok, value}` or `{:error, %Image.Error{}}`,
    and has a bang variant (`detect!/2`, `crop_largest!/2`, …) that
    returns the value or raises the error.

    ## Default model

    [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
    — the OpenCV team's production face detector. Roughly **340
    KB on disk**, MIT licensed, real-time on CPU. The 2023-March
    export hosted at `opencv/face_detection_yunet` produces
    decoded boxes + keypoints + scores directly.

    Override the default via `:repo` and `:model_file`. The
    output shape this module decodes is the YuNet 2023-March
    convention; `SCRFD` and `BlazeFace` exports differ enough
    that they need a different post-processor.

    ## Wide and tall images

    The model takes a 640×640 input. The image is resized to fit it
    with its proportions kept, so faces are never squashed. An image
    whose long side is more than 1.2 times its short side is also
    searched in overlapping square tiles as tall (or as wide) as the
    image, so a small face in a landscape photo or a panorama
    reaches the model at full resolution. Each tile is one more model
    pass: a 4:3 photo takes three passes and a 3:1 banner six.

    No image takes more than 25 passes, however long and thin it is.
    Beyond about 12:1 the tiles are longer than they are tall, so the
    smallest face that is found grows with the length of the image.

    ## Drawing detections

    Use `draw_boxes/3` to overlay rectangles + landmarks on the
    original image:

        image
        |> Image.FaceDetection.detect!()
        |> Image.FaceDetection.draw_boxes!(image)

    ## Face-aware crop

    `crop_largest/2` is a convenience for the common "crop to
    the most prominent face" case (used by CDN parameters like
    ImageKit `z-`, Cloudflare `face-zoom`, and `gravity: :face`):

        {:ok, portrait} = Image.FaceDetection.crop_largest(image, padding: 0.2)

    ## Photos with an orientation tag

    Phones usually store a photo unrotated, with an EXIF tag that says
    which way up it is. Boxes and landmarks are in the coordinates of
    the picture the right way up, as a viewer shows it. `draw_boxes/3`
    draws on it, and `crop_largest/2` crops it, that way up. Turn the
    image upright yourself before using a box for anything else:

        {:ok, {upright, _flags}} = Image.autorotate(image)
        {:ok, crop} = Image.crop(upright, x, y, width, height)

    ## Animations and documents

    An animated GIF or a PDF opened with `pages: :all` holds every page.
    `detect/2` finds the faces in the first page, and `draw_boxes/3` and
    `crop_largest/2` return an image made from the first page. Split the
    image with `Image.extract_pages/1` to use every page.

    ## Optional dependency

    This module is only available when [Ortex](https://hex.pm/packages/ortex)
    is configured in your application's `mix.exs`.

    """

    import ImageVision.Options, only: [is_coordinate: 1, is_unit_interval: 1]

    alias Vix.Vips.Image, as: Vimage

    @default_repo "opencv/face_detection_yunet"
    @default_model_file "face_detection_yunet_2023mar.onnx"

    # YuNet's 2023-March ONNX export has a fixed 640×640 input.
    # Older / community exports may differ; configure via the
    # private `@input_size` constant if you swap the model.
    @input_size 640
    @default_min_score 0.6
    @default_nms_iou 0.3

    # The `cls`, `obj`, `bbox` and `kps` outputs, each at strides 8, 16
    # and 32, with a row for every cell of the stride's grid.
    @output_shapes [
      {1, 6400, 1},
      {1, 1600, 1},
      {1, 400, 1},
      {1, 6400, 1},
      {1, 1600, 1},
      {1, 400, 1},
      {1, 6400, 4},
      {1, 1600, 4},
      {1, 400, 4},
      {1, 6400, 10},
      {1, 1600, 10},
      {1, 400, 10}
    ]

    @detect_options [
      repo: :string,
      model_file: :string,
      min_score: :unit_interval,
      nms_iou: :unit_interval
    ]
    @draw_options [
      color: :colour,
      stroke_width: :size,
      landmark_radius: :size,
      font_size: :size
    ]

    # An image whose long side is more than this multiple of its
    # short side is also searched in square tiles (see `regions/2`).
    # Closer to square, a tile gains too little resolution over the
    # whole image to be worth another pass.
    @tile_min_aspect 1.2

    # Bounds on the work an image can ask for. No image is searched
    # in more than @max_tiles tiles, however long and thin it is, and
    # no tile is shorter than a quarter of the model's input: enlarging
    # an image more than four times finds hardly any more faces.
    @max_tiles 24
    @min_tile_length 160

    @typedoc """
    A bounding box `{x, y, width, height}` in pixel coordinates of the
    image the right way up. `(x, y)` is the top-left corner.
    """
    @type box :: {non_neg_integer(), non_neg_integer(), pos_integer(), pos_integer()}

    @typedoc """
    A single detected face.

    * `:box` is `{x, y, width, height}` in pixel coordinates of
      the image the right way up. `(x, y)` is the top-left corner.

    * `:score` is the confidence score, a float in `[0.0, 1.0]`.

    * `:landmarks` is a list of five `{x, y}` tuples in pixel
      coordinates of the same image: right eye, left eye, nose tip, right mouth
      corner, left mouth corner — in that order.
    """
    @type face :: %{
            box: box(),
            score: float(),
            landmarks: [{number(), number()}]
          }

    @doc """
    Detects faces in an image and returns a list of detections
    sorted by descending confidence.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * `:min_score` is the minimum confidence score, a float in
      `[0.0, 1.0]`, that a detection must meet to be returned.
      The default is `#{@default_min_score}`.

    * `:nms_iou` is the IoU threshold, a float in `[0.0, 1.0]`,
      for non-maximum suppression. Detections that overlap more than this
      threshold are collapsed. Lower values keep fewer
      overlapping faces. The default is `#{@default_nms_iou}`.

    * `:repo` is the HuggingFace repository for the YuNet ONNX
      export. Default `"#{@default_repo}"`.

    * `:model_file` is the ONNX filename within the repository.
      Default `"#{@default_model_file}"`.

    ### Returns

    * `{:ok, faces}` where `faces` is a list of `t:face/0` maps sorted
      by descending `:score`, empty when no face meets the threshold,
      or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `image` is not an image or an option is not valid,
      `:download_failed`, `:cache_dir_unavailable` or
      `:model_load_failed` when the model cannot be fetched or loaded,
      and `:inference_failed` when the model fails to run or is not a
      YuNet face detection model.

    ### Example

        iex> image = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> {:ok, faces} = Image.FaceDetection.detect(image, min_score: 0.7)
        iex> Enum.all?(faces, &match?(%{box: _, score: _, landmarks: _}, &1))
        true

    """
    @spec detect(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, [face()]} | {:error, Image.Error.t()}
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
      nms_iou = Keyword.get(options, :nms_iou, @default_nms_iou)
      repo = Keyword.get(options, :repo, @default_repo)
      model_file = Keyword.get(options, :model_file, @default_model_file)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, model} <- ImageVision.Onnx.load_cached(__MODULE__, repo, model_file),
           regions = regions(Image.width(image), Image.height(image)),
           {:ok, faces} <- detect_regions(regions, model, image, min_score, []) do
        faces =
          faces
          |> nms(nms_iou)
          |> Enum.sort_by(& &1.score, :desc)

        {:ok, faces}
      end
    end

    @doc """
    Detects faces in an image, like `detect/2`, and returns the list
    or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `detect/2`.

    ### Returns

    * A list of `t:face/0` maps sorted by descending `:score`.

    ### Raises

    * `Image.Error` with the reasons `detect/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> [%{box: _, score: _, landmarks: _} | _] = Image.FaceDetection.detect!(image)

    """
    @spec detect!(image :: Vimage.t(), options :: Keyword.t()) :: [face()]
    def detect!(image, options \\ []) do
      image
      |> detect(options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Returns just the bounding boxes of detected faces, sorted
    by descending confidence. Convenience over `detect/2` when
    landmarks aren't needed.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is forwarded to `detect/2`.

    ### Returns

    * `{:ok, boxes}` where `boxes` is a list of `{x, y, width, height}`
      tuples in pixel coordinates of the image the right way up, or

    * `{:error, %Image.Error{}}` with the reasons `detect/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> {:ok, [{_x, _y, _width, _height} | _]} = Image.FaceDetection.boxes(image)

    """
    @spec boxes(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, [box()]} | {:error, Image.Error.t()}
    def boxes(image, options \\ []) do
      with {:ok, faces} <- detect(image, options) do
        {:ok, Enum.map(faces, & &1.box)}
      end
    end

    @doc """
    Returns the bounding boxes of detected faces, like `boxes/2`, or
    raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is forwarded to `detect/2`.

    ### Returns

    * A list of `{x, y, width, height}` tuples.

    ### Raises

    * `Image.Error` with the reasons `detect/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/elixir_warsaw_meetup.png")
        iex> [{_x, _y, _width, _height} | _] = Image.FaceDetection.boxes!(image)

    """
    @spec boxes!(image :: Vimage.t(), options :: Keyword.t()) :: [box()]
    def boxes!(image, options \\ []) do
      image
      |> boxes(options)
      |> ImageVision.Errors.unwrap!()
    end

    @doc """
    Crops the image to the largest detected face.

    The largest face is chosen by bounding-box area. The crop
    is expanded by `:padding` (a fraction of each face dimension)
    to leave breathing room around the face, then clipped to
    the image bounds. If no face is detected, returns
    `{:error, %Image.Error{reason: :no_face_detected}}`.

    Used as the wire-in point for face-aware crop bias in
    `image_plug` (`gravity: :face`, ImageKit `z-`,
    Cloudflare `face-zoom`).

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `detect/2` (`:min_score`, `:nms_iou`, `:repo`
      and `:model_file`), which choose the face to crop to.

    * `:padding` is a non-negative float controlling how
      much room is kept around the face. `0.0` is a tight crop
      to the bounding box; `0.5` adds 50% on each side; `1.0`
      doubles the bounding box. Default `0.5` — matches the
      Cloudflare Images `face-zoom=0.5` default and tends to
      include shoulders for portrait-style photos.

    ### Returns

    * `{:ok, cropped_image}`, the right way up, or

    * `{:error, %Image.Error{reason: :no_face_detected}}` if no
      detection met `:min_score`, or

    * `{:error, %Image.Error{}}` with the reasons `detect/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/jose.png")
        iex> {:ok, portrait} = Image.FaceDetection.crop_largest(image, padding: 0.2)
        iex> Image.width(portrait) < Image.width(image)
        true

    """
    @spec crop_largest(image :: Vimage.t(), options :: Keyword.t()) ::
            {:ok, Vimage.t()} | {:error, Image.Error.t()}
    def crop_largest(image, options \\ [])

    def crop_largest(%Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :crop_largest, padding: :size),
           {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, faces} <- detect(image, options) do
        padding = Keyword.get(options, :padding, 0.5)
        crop_to_face(image, largest_face(faces), padding)
      end
    end

    def crop_largest(image, _options) do
      ImageVision.Errors.invalid_image(image, :crop_largest)
    end

    @doc """
    Crops the image to the largest detected face, like
    `crop_largest/2`, and returns the cropped image or raises.

    ### Arguments

    * `image` is any `t:Vix.Vips.Image.t/0`.

    * `options` is a keyword list of options.

    ### Options

    * The options of `crop_largest/2`.

    ### Returns

    * The cropped image.

    ### Raises

    * `Image.Error` with the reasons `crop_largest/2` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/jose.png")
        iex> portrait = Image.FaceDetection.crop_largest!(image, padding: 0.2)
        iex> Image.width(portrait) < Image.width(image)
        true

    """
    @spec crop_largest!(image :: Vimage.t(), options :: Keyword.t()) :: Vimage.t()
    def crop_largest!(image, options \\ []) do
      image
      |> crop_largest(options)
      |> ImageVision.Errors.unwrap!()
    end

    defp crop_to_face(_image, nil, _padding) do
      {:error,
       Image.Error.exception(
         reason: :no_face_detected,
         operation: :crop_largest,
         message: "No face was detected"
       )}
    end

    defp crop_to_face(image, %{box: {x, y, w, h}}, padding) do
      {cx, cy, cw, ch} = expand_box(x, y, w, h, padding, Image.width(image), Image.height(image))
      Image.crop(image, cx, cy, cw, ch)
    end

    defp largest_face([]), do: nil

    defp largest_face(faces) do
      Enum.max_by(faces, fn %{box: {_x, _y, w, h}} -> w * h end)
    end

    defp expand_box(x, y, w, h, padding, max_w, max_h) do
      pad_x = round(w * padding)
      pad_y = round(h * padding)
      x1 = max(x - pad_x, 0)
      y1 = max(y - pad_y, 0)
      x2 = min(x + w + pad_x, max_w)
      y2 = min(y + h + pad_y, max_h)
      {x1, y1, max(x2 - x1, 1), max(y2 - y1, 1)}
    end

    @doc """
    Draws bounding boxes and the five facial landmarks for each
    detection onto an image.

    Builds an SVG overlay (one box + five dots per face) and
    composites it onto the image. The score is rendered as a
    percentage label above each box.

    ### Arguments

    * `detections` is the list returned from `detect/2`.

    * `image` is the image upon which detection was run. It is turned
      upright first if it has an EXIF orientation tag.

    * `options` is a keyword list of options.

    ### Options

    * `:color` is the CSS colour used for boxes and landmarks.
      Default `"#3cb44b"` (a high-contrast green).

    * `:stroke_width` is the bounding-box stroke width in
      pixels. Default `2`.

    * `:landmark_radius` is the radius of each landmark dot in
      pixels. Default `3`.

    * `:font_size` is the score-label text size in pixels.
      Default `13`.

    * `:show_landmarks?` when `false` skips drawing the five
      landmark dots. Default `true`.

    ### Returns

    * `{:ok, annotated_image}`, or

    * `{:error, %Image.Error{}}`. The reason is `:invalid_argument`
      when `detections` is not a list of `t:face/0` maps, `image` is
      not an image, or an option is not valid.

    ### Example

        iex> image = Image.open!("./test/support/images/jose.png")
        iex> {:ok, faces} = Image.FaceDetection.detect(image)
        iex> {:ok, _annotated} = Image.FaceDetection.draw_boxes(faces, image)

    """
    @spec draw_boxes([face()], Vimage.t(), Keyword.t()) ::
            {:ok, Vimage.t()} | {:error, Image.Error.t()}
    def draw_boxes(detections, image, options \\ [])

    def draw_boxes(detections, %Vimage{} = image, options) do
      with :ok <- ImageVision.Options.validate(options, :draw_boxes, @draw_options) do
        if ImageVision.Options.list_of?(detections, &face?/1) do
          draw_valid_boxes(detections, image, options)
        else
          ImageVision.Errors.invalid_argument(detections, :draw_boxes, "a list of face maps")
        end
      end
    end

    def draw_boxes(_detections, image, _options) do
      ImageVision.Errors.invalid_image(image, :draw_boxes)
    end

    @doc """
    Draws bounding boxes and landmarks onto an image, like
    `draw_boxes/3`, and returns the annotated image or raises.

    ### Arguments

    * `detections` is the list returned from `detect/2`.

    * `image` is the image upon which detection was run. It is turned
      upright first if it has an EXIF orientation tag.

    * `options` is a keyword list of options.

    ### Options

    * The options of `draw_boxes/3`.

    ### Returns

    * The annotated `t:Vix.Vips.Image.t/0`.

    ### Raises

    * `Image.Error` with the reasons `draw_boxes/3` returns.

    ### Example

        iex> image = Image.open!("./test/support/images/jose.png")
        iex> image
        ...> |> Image.FaceDetection.detect!()
        ...> |> Image.FaceDetection.draw_boxes!(image)
        ...> |> Image.width()
        240

    """
    @spec draw_boxes!([face()], Vimage.t(), Keyword.t()) :: Vimage.t()
    def draw_boxes!(detections, image, options \\ []) do
      detections
      |> draw_boxes(image, options)
      |> ImageVision.Errors.unwrap!()
    end

    defp face?(%{box: {x, y, w, h}, score: score, landmarks: marks})
         when is_coordinate(x) and is_coordinate(y) and is_coordinate(w) and is_coordinate(h) and
                is_unit_interval(score) do
      ImageVision.Options.list_of?(marks, &landmark?/1)
    end

    defp face?(_other) do
      false
    end

    defp landmark?({x, y}) when is_coordinate(x) and is_coordinate(y) do
      true
    end

    defp landmark?(_other) do
      false
    end

    defp draw_valid_boxes(detections, image, options) do
      color = Keyword.get(options, :color, "#3cb44b")
      stroke_width = Keyword.get(options, :stroke_width, 2)
      radius = Keyword.get(options, :landmark_radius, 3)
      font_size = Keyword.get(options, :font_size, 13)
      show_landmarks? = Keyword.get(options, :show_landmarks?, true)

      label_height = font_size + 5
      text_baseline = font_size + 1

      svg_body =
        Enum.map_join(detections, fn %{box: {x, y, w, h}, score: score, landmarks: marks} ->
          text = "#{Float.round(score * 100.0, 1)}%"
          label_y = max(0, y - label_height)
          label_w = round(String.length(text) * font_size * 0.55) + 8

          landmark_svg = landmark_svg(marks, show_landmarks?, radius, color)

          """
          <rect x="#{x}" y="#{y}" width="#{w}" height="#{h}"
                fill="none" stroke="#{color}" stroke-width="#{stroke_width}"/>
          <rect x="#{x}" y="#{label_y}" width="#{label_w}" height="#{label_height}"
                fill="#{color}"/>
          <text x="#{x + 4}" y="#{label_y + text_baseline}"
                font-family="sans-serif" font-size="#{font_size}" font-weight="bold" fill="white">#{text}</text>
          #{landmark_svg}
          """
        end)

      with {:ok, image} <- ImageVision.Orientation.upright(image),
           {:ok, overlay} <- svg_overlay(svg_body, image) do
        Image.compose(image, overlay)
      end
    end

    defp svg_overlay(body, image) do
      svg = """
      <svg xmlns="http://www.w3.org/2000/svg" width="#{Image.width(image)}" height="#{Image.height(image)}">
        #{body}
      </svg>
      """

      Image.open(svg, access: :sequential)
    end

    defp landmark_svg(_marks, show_landmarks?, _radius, _color)
         when show_landmarks? in [false, nil] do
      ""
    end

    defp landmark_svg(marks, _show_landmarks?, radius, color) do
      Enum.map_join(marks, fn {mx, my} ->
        ~s|<circle cx="#{mx}" cy="#{my}" r="#{radius}" fill="#{color}"/>|
      end)
    end

    # --- Internal: model loading + preprocessing + post-processing ---

    # Detection runs over a list of regions of the image: the whole
    # image, which finds the large faces, and for an image that is
    # not close to square, tiles as tall (or as wide) as the image,
    # which find the small ones. Each region is letterboxed to
    # the model's input, so a tile reaches the model with its short
    # side at @input_size where the whole image reaches it with its
    # long side there.
    #
    # Tiles overlap by half, so any face no wider than half a tile
    # lies wholly within one tile. A tile drops the faces cut by an
    # edge it shares with another tile; a face too large to fit in
    # any tile is found by the whole-image pass. The detections of
    # every region are merged by non-maximum suppression.
    #
    # A tile is square unless that would break a bound on the work:
    # tiles are made longer to keep their number to @max_tiles and
    # their length to at least @min_tile_length.
    defp regions(width, height) do
      whole = region(0, 0, width, height, width, height)
      [whole | tiles(width, height)]
    end

    defp tiles(width, height) when width > height * @tile_min_aspect do
      tile_width = tile_length(width, height)

      for x <- tile_offsets(width, tile_width) do
        region(x, 0, tile_width, height, width, height)
      end
    end

    defp tiles(width, height) when height > width * @tile_min_aspect do
      tile_height = tile_length(height, width)

      for y <- tile_offsets(height, tile_height) do
        region(0, y, width, tile_height, width, height)
      end
    end

    defp tiles(_width, _height) do
      []
    end

    defp tile_length(long_side, short_side) do
      shortest_for_count = ceil(2 * long_side / (@max_tiles + 1))

      short_side
      |> max(@min_tile_length)
      |> max(shortest_for_count)
    end

    # A tile as long as the image is the whole image again.
    defp tile_offsets(long_side, tile_length) when tile_length >= long_side do
      []
    end

    defp tile_offsets(long_side, tile_length) do
      step = div(tile_length + 1, 2)
      last = long_side - tile_length

      0
      |> Stream.iterate(&(&1 + step))
      |> Enum.take_while(&(&1 < last))
      |> Kernel.++([last])
    end

    # An edge is interior when another tile covers the image beyond
    # it, so a face cut by that edge is found whole elsewhere.
    defp region(x, y, width, height, image_width, image_height) do
      %{
        x: x,
        y: y,
        width: width,
        height: height,
        left: x > 0,
        top: y > 0,
        right: x + width < image_width,
        bottom: y + height < image_height
      }
    end

    defp detect_regions([], _model, _image, _min_score, faces) do
      {:ok, faces}
    end

    defp detect_regions([region | rest], model, image, min_score, faces) do
      with {:ok, region_faces} <- detect_region(model, image, region, min_score) do
        detect_regions(rest, model, image, min_score, region_faces ++ faces)
      end
    end

    defp detect_region(model, image, region, min_score) do
      with {:ok, view} <- crop_region(image, region),
           {:ok, {tensor, scale_x, scale_y}} <- preprocess(view),
           {:ok, outputs} <- ImageVision.Onnx.run(model, tensor, @output_shapes) do
        faces =
          outputs
          |> postprocess(scale_x, scale_y,
            min_score: min_score,
            max_width: region.width,
            max_height: region.height
          )
          |> Enum.reject(&cut_by_interior_edge?(&1, region))
          |> Enum.map(&offset_face(&1, region))

        {:ok, faces}
      end
    end

    defp crop_region(image, region) do
      if region.width == Image.width(image) and region.height == Image.height(image) do
        {:ok, image}
      else
        Image.crop(image, region.x, region.y, region.width, region.height)
      end
    end

    # Boxes are clamped to the region, so a face cut by an edge
    # reports a box that reaches it.
    defp cut_by_interior_edge?(%{box: {x, y, width, height}}, region) do
      (region.left and x <= 1) or
        (region.top and y <= 1) or
        (region.right and x + width >= region.width - 1) or
        (region.bottom and y + height >= region.height - 1)
    end

    defp offset_face(%{box: {x, y, width, height}, landmarks: landmarks} = face, region) do
      landmarks =
        Enum.map(landmarks, fn {landmark_x, landmark_y} ->
          {landmark_x + region.x, landmark_y + region.y}
        end)

      %{face | box: {x + region.x, y + region.y, width, height}, landmarks: landmarks}
    end

    # Letterbox to @input_size × @input_size, transpose to NCHW,
    # and add a batch axis. YuNet expects raw `[0, 255]` u8
    # values cast to f32 — no normalisation. Returns the
    # tensor plus the per-axis scale factor needed to map
    # predictions back to the original image.
    #
    # The image is resized to fit the square with its proportions
    # kept and embedded at the top-left corner, so the padding is
    # on the right or the bottom and there is no offset to undo.
    # Stretching it to the square instead squashes the faces in a
    # wide or tall image until the model no longer finds them.
    defp preprocess(%Vimage{} = image) do
      with {:ok, flat} <- Image.flatten(image),
           {:ok, srgb} <- Image.to_colorspace(flat, :srgb),
           {:ok, resized} <- fit_resize(srgb),
           {:ok, letterboxed} <- letterbox(resized),
           {:ok, tensor} <- Image.to_nx(letterboxed) do
        tensor =
          tensor
          |> Nx.as_type(:f32)
          |> Nx.transpose(axes: [2, 0, 1])
          |> Nx.new_axis(0)

        scale_x = Image.width(image) / Image.width(resized)
        scale_y = Image.height(image) / Image.height(resized)

        {:ok, {tensor, scale_x, scale_y}}
      end
    end

    defp fit_resize(image) do
      Image.thumbnail(image, @input_size, height: @input_size)
    end

    defp letterbox(image) do
      Image.embed(image, @input_size, @input_size, x: 0, y: 0, background: [0, 0, 0])
    end

    # YuNet 2023-March emits 12 output tensors in a fixed
    # order: `cls_8, cls_16, cls_32, obj_8, obj_16, obj_32,
    # bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32`.
    #
    # Per stride we have:
    #   * `cls_*` — face classification logits, shape `{1, hw, 1}`
    #   * `obj_*` — objectness logits, shape `{1, hw, 1}`
    #   * `bbox_*` — bbox regression deltas, shape `{1, hw, 4}`
    #     (interpreted as `cx-offset, cy-offset, log_w, log_h`
    #     in stride units)
    #   * `kps_*` — five `(x, y)` keypoint deltas, shape
    #     `{1, hw, 10}` in stride units
    #
    # The score for each anchor is `sigmoid(cls) × sigmoid(obj)`.
    defp postprocess(outputs, scale_x, scale_y, options) do
      min_score = Keyword.fetch!(options, :min_score)
      max_width = Keyword.fetch!(options, :max_width)
      max_height = Keyword.fetch!(options, :max_height)

      tensors =
        outputs
        |> Tuple.to_list()
        |> Enum.map(&Nx.backend_transfer(&1, Nx.BinaryBackend))

      [cls8, cls16, cls32, obj8, obj16, obj32, bbox8, bbox16, bbox32, kps8, kps16, kps32] =
        tensors

      stride_inputs = [
        {8, cls8, obj8, bbox8, kps8},
        {16, cls16, obj16, bbox16, kps16},
        {32, cls32, obj32, bbox32, kps32}
      ]

      Enum.flat_map(stride_inputs, fn {stride, cls, obj, bbox, kps} ->
        decode_stride(cls, obj, bbox, kps,
          stride: stride,
          scale_x: scale_x,
          scale_y: scale_y,
          min_score: min_score,
          max_width: max_width,
          max_height: max_height
        )
      end)
    end

    # For each anchor in the feature map, generate a prior
    # `(cx, cy)` at the centre of its grid cell, decode bbox +
    # keypoints from the regression deltas, and emit a
    # detection if `cls × obj` exceeds the score threshold.
    defp decode_stride(cls, obj, bbox, kps, options) do
      stride = Keyword.fetch!(options, :stride)
      scale_x = Keyword.fetch!(options, :scale_x)
      scale_y = Keyword.fetch!(options, :scale_y)
      min_score = Keyword.fetch!(options, :min_score)
      max_width = Keyword.fetch!(options, :max_width)
      max_height = Keyword.fetch!(options, :max_height)

      grid_size = div(@input_size, stride)
      hw = grid_size * grid_size

      cls_list = cls |> Nx.reshape({hw}) |> Nx.to_flat_list()
      obj_list = obj |> Nx.reshape({hw}) |> Nx.to_flat_list()
      bbox_list = bbox |> Nx.reshape({hw, 4}) |> Nx.to_list()
      kps_list = kps |> Nx.reshape({hw, 10}) |> Nx.to_list()

      context = %{
        grid_size: grid_size,
        stride: stride,
        scale_x: scale_x,
        scale_y: scale_y,
        min_score: min_score,
        max_width: max_width,
        max_height: max_height
      }

      Enum.zip([0..(hw - 1), cls_list, obj_list, bbox_list, kps_list])
      |> Enum.flat_map(&decode_cell(&1, context))
    end

    # YuNet's `cls` and `obj` outputs are already post-sigmoid
    # probabilities in `[0, 1]`. The combined score is the geometric
    # mean of the two — same formula OpenCV's `cv::FaceDetectorYN` uses.
    defp decode_cell({idx, c, o, bbox, k}, context) do
      score = :math.sqrt(max(c * o, 0.0))

      if score >= context.min_score do
        decode_box(idx, score, bbox, k, context)
      else
        []
      end
    end

    defp decode_box(idx, score, [bx, by, bw, bh], k, context) do
      %{grid_size: grid_size, stride: stride, scale_x: scale_x, scale_y: scale_y} = context

      row = div(idx, grid_size)
      col = rem(idx, grid_size)
      # YuNet prior centre is at the top-left corner of the
      # cell, in stride units.
      prior_cx = col * stride
      prior_cy = row * stride

      cx = (bx + col) * stride
      cy = (by + row) * stride
      w = :math.exp(bw) * stride
      h = :math.exp(bh) * stride

      x1 = max((cx - w / 2) * scale_x, 0)
      y1 = max((cy - h / 2) * scale_y, 0)
      x2 = min((cx + w / 2) * scale_x, context.max_width)
      y2 = min((cy + h / 2) * scale_y, context.max_height)

      width = x2 - x1
      height = y2 - y1

      if width > 0 and height > 0 do
        landmarks = decode_landmarks(k, prior_cx, prior_cy, stride, scale_x, scale_y)

        [
          %{
            box: {round(x1), round(y1), round(width), round(height)},
            score: score,
            landmarks: landmarks
          }
        ]
      else
        []
      end
    end

    # Five (x, y) pairs decoded as `prior_centre + delta * stride`.
    defp decode_landmarks(deltas, prior_cx, prior_cy, stride, scale_x, scale_y) do
      deltas
      |> Enum.chunk_every(2)
      |> Enum.map(fn [dx, dy] ->
        x = (dx * stride + prior_cx) * scale_x
        y = (dy * stride + prior_cy) * scale_y
        {Float.round(x, 1), Float.round(y, 1)}
      end)
    end

    # Greedy NMS in pure Elixir. Sort by score, repeatedly pop
    # the highest-scoring detection and drop everything whose
    # IoU with it exceeds the threshold.
    defp nms(detections, iou_threshold) do
      detections
      |> Enum.sort_by(& &1.score, :desc)
      |> nms_loop([], iou_threshold)
    end

    defp nms_loop([], kept, _iou), do: Enum.reverse(kept)

    defp nms_loop([head | rest], kept, iou_threshold) do
      survivors = Enum.reject(rest, fn d -> iou(head.box, d.box) >= iou_threshold end)
      nms_loop(survivors, [head | kept], iou_threshold)
    end

    defp iou({ax, ay, aw, ah}, {bx, by, bw, bh}) do
      ax2 = ax + aw
      ay2 = ay + ah
      bx2 = bx + bw
      by2 = by + bh

      ix1 = max(ax, bx)
      iy1 = max(ay, by)
      ix2 = min(ax2, bx2)
      iy2 = min(ay2, by2)

      iw = max(0, ix2 - ix1)
      ih = max(0, iy2 - iy1)
      intersection = iw * ih
      union = aw * ah + bw * bh - intersection

      if union > 0, do: intersection / union, else: 0.0
    end
  end
end

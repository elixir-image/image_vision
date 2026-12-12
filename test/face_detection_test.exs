defmodule Image.FaceDetectionTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :ortex

  # Fixtures pinned to the smallest face count we expect at the
  # default threshold — exercises both clean portraits and the
  # harder small-face / single-face-against-busy-background
  # cases.
  @face_corpus [
    %{
      path: Path.join(__DIR__, "support/images/Kip_small.jpg"),
      min_faces: 1,
      kind: :portrait
    },
    %{
      path: Path.join(__DIR__, "support/images/jose.png"),
      min_faces: 1,
      kind: :portrait
    },
    %{
      path: Path.join(__DIR__, "support/images/Mongolia-2017-10-0984.jpg"),
      min_faces: 1,
      kind: :single_face_in_scene
    },
    %{
      path: Path.join(__DIR__, "support/images/elixir_warsaw_meetup.png"),
      min_faces: 10,
      kind: :many_small_faces
    }
  ]

  @no_face_image Path.join(__DIR__, "support/images/lamborghini-forsennato-concept.jpg")

  describe "detect/2 — face images" do
    @describetag :ml
    test "every fixture meets its minimum-face count at the default threshold" do
      for %{path: path, min_faces: min_faces, kind: kind} <- @face_corpus do
        image = Image.open!(path)
        faces = Image.FaceDetection.detect!(image)

        assert length(faces) >= min_faces,
               "expected ≥ #{min_faces} #{kind} faces in #{Path.basename(path)}, got #{length(faces)}"
      end
    end

    test "every detection has the expected shape" do
      for %{path: path} <- @face_corpus do
        image = Image.open!(path)
        max_w = Image.width(image)
        max_h = Image.height(image)

        faces = Image.FaceDetection.detect!(image)

        for %{box: {x, y, w, h}, score: score, landmarks: marks} <- faces do
          assert is_integer(x) and x >= 0
          assert is_integer(y) and y >= 0
          assert is_integer(w) and w > 0
          assert is_integer(h) and h > 0
          assert x + w <= max_w
          assert y + h <= max_h

          assert is_float(score) and score >= 0.0 and score <= 1.0
          assert is_list(marks) and length(marks) == 5

          for {mx, my} <- marks do
            assert is_number(mx) and mx >= 0 and mx <= max_w
            assert is_number(my) and my >= 0 and my <= max_h
          end
        end
      end
    end

    test "min_score option filters detections" do
      image = Image.open!(hd(@face_corpus).path)

      {:ok, lo} = Image.FaceDetection.detect(image, min_score: 0.1)
      {:ok, hi} = Image.FaceDetection.detect(image, min_score: 0.99)

      assert length(lo) >= length(hi)

      for %{score: s} <- hi do
        assert s >= 0.99
      end
    end

    test "results are sorted by descending confidence" do
      for %{path: path} <- @face_corpus do
        image = Image.open!(path)

        scores =
          image
          |> Image.FaceDetection.detect!()
          |> Enum.map(& &1.score)

        assert scores == Enum.sort(scores, :desc)
      end
    end
  end

  describe "detect/2 — wide and tall images" do
    @describetag :ml

    # The face in jose.png, placed on grey canvases far from square.
    # Before letterboxing, stretching the canvas to the model's square
    # input squashed the face until it was not found past about 2.5:1.
    setup do
      face = Image.open!(Path.join(__DIR__, "support/images/jose.png"))
      [{x, y, width, height}] = Image.FaceDetection.boxes!(face)
      %{face: face, face_box: {x, y, width, height}}
    end

    test "finds the face, with its own proportions, in wide and tall canvases", context do
      for {canvas_width, canvas_height, face_x, face_y} <- [
            {1200, 400, 900, 80},
            {3000, 600, 2610, 180},
            {6000, 600, 4310, 180},
            {400, 1200, 140, 480},
            {600, 3000, 330, 1380},
            {600, 6000, 330, 4310}
          ] do
        canvas = place_face(context.face, canvas_width, canvas_height, face_x, face_y)

        assert [%{box: box}] = Image.FaceDetection.detect!(canvas),
               "expected one face in #{canvas_width}x#{canvas_height}"

        assert_near_box(box, context.face_box, face_x, face_y, 1.0)
      end
    end

    test "finds a face too large for any tile exactly once", context do
      scale = 390 / 240
      face = Image.resize!(context.face, scale)
      canvas = place_face(face, 1200, 400, 300, 5)

      assert [%{box: box}] = Image.FaceDetection.detect!(canvas)
      assert_near_box(box, context.face_box, 300, 5, scale)
    end

    # One square tile per pixel of length would be 20,000 model passes.
    @tag timeout: 60_000
    test "bounds the work for a long, thin image" do
      for {width, height} <- [{20_000, 2}, {2, 20_000}, {1080, 20}, {600, 2}, {1, 1}] do
        image = Image.new!(width, height, color: [200, 30, 30])
        assert {:ok, []} = Image.FaceDetection.detect(image)
      end
    end
  end

  describe "detect/2 — no-face image" do
    @describetag :ml
    test "returns empty (or near-empty) for a non-face image" do
      image = Image.open!(@no_face_image)
      assert {:ok, faces} = Image.FaceDetection.detect(image)

      assert is_list(faces)
      # YuNet may produce zero or a small number of low-confidence
      # spurious detections on objects; assert structural shape
      # rather than zero count.
      for face <- faces do
        assert match?(%{box: {_, _, _, _}, score: _, landmarks: _}, face)
      end
    end
  end

  describe "boxes/2" do
    @describetag :ml
    test "returns just the bounding-box tuples" do
      image = Image.open!(hd(@face_corpus).path)
      assert {:ok, [_ | _] = boxes} = Image.FaceDetection.boxes(image)
      assert Enum.all?(boxes, &match?({_, _, _, _}, &1))
      assert Image.FaceDetection.boxes!(image) == boxes
    end
  end

  describe "crop_largest/2" do
    @describetag :ml
    test "returns a cropped image for every face-bearing fixture" do
      for %{path: path} <- @face_corpus do
        image = Image.open!(path)

        assert {:ok, cropped} = Image.FaceDetection.crop_largest(image)
        assert match?(%Vix.Vips.Image{}, cropped)
        assert Image.width(cropped) <= Image.width(image)
        assert Image.height(cropped) <= Image.height(image)
      end
    end

    test ":padding > 0 grows the crop relative to the bounding box" do
      image = Image.open!(hd(@face_corpus).path)

      {:ok, tight} = Image.FaceDetection.crop_largest(image, padding: 0.0)
      {:ok, padded} = Image.FaceDetection.crop_largest(image, padding: 0.5)

      tight_area = Image.width(tight) * Image.height(tight)
      padded_area = Image.width(padded) * Image.height(padded)

      assert padded_area >= tight_area
    end

    test "returns :no_face_detected when no face meets the threshold" do
      image = Image.open!(@no_face_image)

      assert {:error, %Image.Error{reason: :no_face_detected}} =
               Image.FaceDetection.crop_largest(image, min_score: 0.99)

      assert_raise Image.Error, fn ->
        Image.FaceDetection.crop_largest!(image, min_score: 0.99)
      end
    end

    test "crop honours EXIF orientation — regression: iPhone photos cropped on wrong region" do
      # `test/support/images/kip_drinking.jpeg` is an iPhone photo
      # stored as landscape pixels with `Orientation = Rotate 90 CW`.
      # Pre-fix, `vips_thumbnail` auto-rotated the model input but
      # the crop ran against the un-rotated buffer, so the box's
      # in-frame coords landed on a different region of the photo
      # (a wine glass) even though the face was detected at score
      # 0.932. The fix is to autorotate consistently before both
      # detection and crop.
      image = Image.open!(Path.join(__DIR__, "support/images/kip_drinking.jpeg"))

      # Sanity-check the fixture itself: this test is only
      # meaningful if the EXIF orientation actually requires
      # rotation. If someone re-encodes the fixture and bakes the
      # rotation into the pixels, the test silently degrades.
      {:ok, exif} = Image.exif(image)
      assert Map.get(exif, :orientation) in ["Rotate 90 CW", "Rotate 180", "Rotate 270 CW"]

      assert {:ok, cropped} = Image.FaceDetection.crop_largest(image)

      # The face crop should be a meaningful share of the
      # autorotated image's area — pre-fix, the box landed at
      # un-rotated coords and the crop area would be wildly
      # different (or the box would clamp to a corner).
      rotated = Image.autorotate!(image)

      area_ratio =
        Image.width(cropped) * Image.height(cropped) /
          (Image.width(rotated) * Image.height(rotated))

      assert area_ratio > 0.02 and area_ratio < 0.5,
             "expected face crop to be 2%–50% of the autorotated image area, got #{area_ratio}"

      # And the crop should be taller than wide (portrait) — a face
      # is. Pre-fix on this fixture the crop came out landscape
      # because it was sliced from the un-rotated frame.
      assert Image.height(cropped) > Image.width(cropped)
    end
  end

  describe "draw_boxes/3" do
    @describetag :ml
    test "returns a same-size Vimage when given an empty detection list" do
      image = Image.open!(hd(@face_corpus).path)
      assert {:ok, annotated} = Image.FaceDetection.draw_boxes([], image)

      assert match?(%Vix.Vips.Image{}, annotated)
      assert Image.width(annotated) == Image.width(image)
      assert Image.height(annotated) == Image.height(image)
    end

    test "draws boxes for real detections without crashing" do
      for %{path: path} <- @face_corpus do
        image = Image.open!(path)
        faces = Image.FaceDetection.detect!(image)
        assert {:ok, %Vix.Vips.Image{}} = Image.FaceDetection.draw_boxes(faces, image)
        assert %Vix.Vips.Image{} = Image.FaceDetection.draw_boxes!(faces, image)
      end
    end

    test "show_landmarks?: false skips landmark dots" do
      image = Image.open!(hd(@face_corpus).path)
      faces = Image.FaceDetection.detect!(image)

      assert {:ok, %Vix.Vips.Image{}} =
               Image.FaceDetection.draw_boxes(faces, image, show_landmarks?: false)
    end
  end

  describe "EXIF orientation" do
    setup do
      %{picture: Image.open!(Path.join(__DIR__, "support/images/Kip_small.jpg"))}
    end

    @tag :ml
    test "detect/2, boxes/2 and crop_largest/2 work on the upright picture", %{picture: picture} do
      assert [_ | _] = faces = Image.FaceDetection.detect!(picture)
      boxes = Image.FaceDetection.boxes!(picture)

      crop =
        picture
        |> Image.FaceDetection.crop_largest!()
        |> OrientedImages.pixels()

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert Image.FaceDetection.detect!(stored) == faces, "orientation #{orientation}"
        assert Image.FaceDetection.boxes!(stored) == boxes, "orientation #{orientation}"

        assert OrientedImages.pixels(Image.FaceDetection.crop_largest!(stored)) == crop,
               "orientation #{orientation}"
      end
    end

    test "draw_boxes/3 draws on the upright picture", %{picture: picture} do
      faces = [%{box: {84, 57, 140, 190}, score: 0.9, landmarks: [{120, 130}, {180, 130}]}]

      expected =
        faces
        |> Image.FaceDetection.draw_boxes!(picture)
        |> OrientedImages.pixels()

      for {orientation, stored} <- OrientedImages.all(picture) do
        drawn = Image.FaceDetection.draw_boxes!(faces, stored)
        assert OrientedImages.pixels(drawn) == expected, "orientation #{orientation}"
      end
    end
  end

  describe "invalid input" do
    # These return before any model is loaded, so they are not tagged
    # :ml and run in every CI row.

    test "a non-image returns :invalid_argument from every function" do
      for bad <- [nil, "", :"", %{}, 42] do
        assert {:error, %Image.Error{reason: :invalid_argument}} = Image.FaceDetection.detect(bad)
        assert {:error, %Image.Error{reason: :invalid_argument}} = Image.FaceDetection.boxes(bad)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.FaceDetection.crop_largest(bad)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.FaceDetection.draw_boxes([], bad)
      end
    end

    test "the bang variants raise Image.Error" do
      assert_raise Image.Error, fn -> Image.FaceDetection.detect!(nil) end
      assert_raise Image.Error, fn -> Image.FaceDetection.crop_largest!(nil) end
    end

    test "an invalid :padding returns :invalid_argument" do
      image = Image.open!(@no_face_image)

      for padding <- [nil, "0.5", -1] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^padding}} =
                 Image.FaceDetection.crop_largest(image, padding: padding)
      end
    end

    test "invalid detections return :invalid_argument" do
      image = Image.open!(@no_face_image)

      for bad <- [nil, "faces", [%{}], [%{box: nil, score: 1.0, landmarks: []}]] do
        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.FaceDetection.draw_boxes(bad, image)
      end
    end

    test "an invalid option of detect/2 returns :invalid_argument from every function" do
      image = Image.open!(@no_face_image)

      invalid = [
        repo: nil,
        repo: "",
        model_file: nil,
        model_file: :model,
        min_score: nil,
        min_score: "x",
        min_score: 1.5,
        nms_iou: nil,
        nms_iou: -1
      ]

      for {_option, value} = bad <- invalid,
          function <- [:detect, :boxes, :crop_largest] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^value}} =
                 apply(Image.FaceDetection, function, [image, [bad]])
      end
    end

    test "options that are not a keyword list return :invalid_argument" do
      image = Image.open!(@no_face_image)

      for bad <- [nil, "options", %{min_score: 0.5}, [{"min_score", 0.5}]] do
        for function <- [:detect, :boxes, :crop_largest] do
          assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                   apply(Image.FaceDetection, function, [image, bad])
        end

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.FaceDetection.draw_boxes([], image, bad)
      end
    end

    test "an invalid drawing option returns :invalid_argument" do
      image = Image.open!(@no_face_image)
      faces = [%{box: {10, 10, 50, 50}, score: 0.5, landmarks: [{20, 20}]}]

      for option <- [:font_size, :stroke_width, :landmark_radius],
          bad <- [nil, "13", {1}, -1, 1.0e308] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.FaceDetection.draw_boxes(faces, image, [{option, bad}])
      end

      for bad <- [nil, [255, 0, 0], "<b>", ""] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.FaceDetection.draw_boxes(faces, image, color: bad)
      end
    end

    test "a face with an invalid score, box or landmark returns :invalid_argument" do
      image = Image.open!(@no_face_image)
      face = %{box: {10, 10, 50, 50}, score: 0.5, landmarks: [{20, 20}]}

      for bad <- [
            [%{face | score: 1.0e308}],
            [%{face | box: {Integer.pow(10, 400), 10, 50, 50}}],
            [%{face | landmarks: [:eye]}],
            [%{face | landmarks: [{1, 2, 3}]}],
            [%{face | landmarks: [{1, 2} | {3, 4}]}],
            [face | :rest]
          ] do
        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.FaceDetection.draw_boxes(bad, image)
      end
    end
  end

  describe "draw_boxes/3 with an integer score" do
    test "draws the same as with a float" do
      image = Image.open!(@no_face_image)

      [from_integer, from_float] =
        for score <- [1, 1.0] do
          faces = [%{box: {10, 10, 50, 50}, score: score, landmarks: [{20, 20}]}]
          OrientedImages.pixels(Image.FaceDetection.draw_boxes!(faces, image))
        end

      assert from_integer == from_float
    end
  end

  describe "detect/2 with a model for another task" do
    @describetag :ml

    test "returns :inference_failed" do
      image = Image.open!(@no_face_image)

      assert {:error, %Image.Error{reason: :inference_failed}} =
               Image.FaceDetection.detect(image,
                 repo: "onnx-community/rtdetr_r50vd",
                 model_file: "onnx/model.onnx"
               )
    end
  end

  defp place_face(face, canvas_width, canvas_height, x, y) do
    canvas_width
    |> Image.new!(canvas_height, color: [128, 128, 128])
    |> Image.compose!(face, x: x, y: y)
  end

  # The box found on the canvas is the face's own box, scaled and
  # moved to where the face was placed, give or take a few pixels.
  defp assert_near_box(
         {x, y, width, height},
         {face_x, face_y, face_width, face_height},
         dx,
         dy,
         scale
       ) do
    tolerance = 12 * scale

    assert abs(x - (face_x * scale + dx)) <= tolerance
    assert abs(y - (face_y * scale + dy)) <= tolerance
    assert abs(width - face_width * scale) <= tolerance
    assert abs(height - face_height * scale) <= tolerance
  end
end

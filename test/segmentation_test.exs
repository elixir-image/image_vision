defmodule Image.SegmentationTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :ortex

  @corpus_dir Path.join(__DIR__, "support/images/segmentation")
  @corpus Path.join(@corpus_dir, "corpus.json")
          |> File.read!()
          |> :json.decode()

  # SAM 2 and DETR-panoptic both load on first call and are kept in
  # ImageVision.ModelRegistry; no serving is needed. Models are heavy so
  # we load lazily.

  describe "segment/2 — SAM 2 promptable segmentation" do
    @describetag :ml
    # Most tests run SAM 2 over the whole corpus, and whichever runs first loads it.
    @describetag timeout: 300_000

    test "returns a mask and score for every corpus image" do
      for entry <- @corpus do
        image = open_image(entry)
        [cx, cy] = entry["prompt_point"]

        assert {:ok, result} = Image.Segmentation.segment(image, prompt: {:point, cx, cy})

        assert %{mask: %Vix.Vips.Image{} = mask, score: score} = result,
               "expected {mask, score} for #{entry["file"]}"

        assert is_float(score), "score should be float for #{entry["file"]}"
        assert score >= 0.0 and score <= 1.0

        assert Image.width(mask) == entry["width"],
               "mask width mismatch for #{entry["file"]}"

        assert Image.height(mask) == entry["height"],
               "mask height mismatch for #{entry["file"]}"
      end
    end

    test "mask covers the prompted foreground region" do
      for entry <- @corpus do
        image = open_image(entry)
        [cx, cy] = entry["prompt_point"]

        %{mask: mask} = Image.Segmentation.segment!(image, prompt: {:point, cx, cy})

        total_pixels = entry["width"] * entry["height"]
        {:ok, mask_t} = Image.to_nx(mask, backend: Nx.BinaryBackend)
        mask_sum = mask_t |> Nx.as_type(:u64) |> Nx.sum() |> Nx.to_number()
        foreground_fraction = mask_sum / (total_pixels * 255)

        assert foreground_fraction > 0.005,
               "mask for #{entry["file"]} covers only #{Float.round(foreground_fraction * 100, 2)}% — expected > 0.5%"
      end
    end

    test "box prompt produces a non-empty mask" do
      entry = hd(@corpus)
      image = open_image(entry)
      [x, y, w, h] = entry["prompt_box"]

      %{mask: mask} = Image.Segmentation.segment!(image, prompt: {:box, x, y, w, h})

      total_pixels = entry["width"] * entry["height"]
      {:ok, mask_t} = Image.to_nx(mask, backend: Nx.BinaryBackend)
      mask_sum = mask_t |> Nx.as_type(:u64) |> Nx.sum() |> Nx.to_number()
      foreground_fraction = mask_sum / (total_pixels * 255)

      assert foreground_fraction > 0.005,
             "box-prompted mask is nearly empty (#{Float.round(foreground_fraction * 100, 2)}%)"
    end

    test "median IoU with ground-truth mask exceeds 0.1 for point prompts" do
      ious =
        for entry <- @corpus do
          image = open_image(entry)
          [cx, cy] = entry["prompt_point"]

          %{mask: pred_mask} = Image.Segmentation.segment!(image, prompt: {:point, cx, cy})

          gt_path = Path.join(@corpus_dir, entry["mask_file"])
          {:ok, gt_mask} = Image.open(gt_path)

          mask_iou(pred_mask, gt_mask)
        end

      median = ious |> Enum.sort() |> Enum.at(div(length(ious), 2))

      assert median > 0.1,
             "median IoU across corpus is #{Float.round(median, 3)} — expected > 0.1 (per-image: #{inspect(Enum.map(ious, &Float.round(&1, 3)))})"
    end
  end

  describe "segment_panoptic/2 — DETR panoptic segmentation" do
    @describetag :ml
    # Most tests run DETR over the whole corpus, and whichever runs first loads it.
    @describetag timeout: 300_000

    test "returns {:ok, segments}" do
      image = open_image(hd(@corpus))

      assert {:ok, [%{label: _, score: _, mask: _} | _]} =
               Image.Segmentation.segment_panoptic(image)
    end

    test "returns a non-empty list of segments for every corpus image" do
      for entry <- @corpus do
        image = open_image(entry)
        segments = Image.Segmentation.segment_panoptic!(image)

        assert is_list(segments) and segments != [],
               "expected non-empty segments for #{entry["file"]}"
      end
    end

    test "each segment has a string label and a mask with correct dimensions" do
      entry = hd(@corpus)
      image = open_image(entry)
      segments = Image.Segmentation.segment_panoptic!(image)

      for %{label: label, mask: mask} <- segments do
        assert is_binary(label), "label should be a string, got #{inspect(label)}"

        assert Image.width(mask) == entry["width"]
        assert Image.height(mask) == entry["height"]
      end
    end

    test "detects 'cat' or 'dog' as a segment label for every corpus image" do
      for entry <- @corpus do
        image = open_image(entry)
        expected = entry["coco_class"]
        segments = Image.Segmentation.segment_panoptic!(image)
        labels = Enum.map(segments, & &1.label)

        assert Enum.any?(labels, &(&1 == expected)),
               "expected label '#{expected}' in #{inspect(labels)} for #{entry["file"]}"
      end
    end

    test "min_score option filters out low-confidence segments" do
      entry = hd(@corpus)
      image = open_image(entry)

      all_segments = Image.Segmentation.segment_panoptic!(image, min_score: 0.1)
      high_segments = Image.Segmentation.segment_panoptic!(image, min_score: 0.9)

      assert length(all_segments) >= length(high_segments),
             "higher min_score should return fewer or equal segments"
    end

    test "gives the model a long image at the size it was trained with" do
      # A strip of desks and people about five times as wide as it is
      # high. Enlarged until its short side is 800 pixels, it is three
      # times too large and the laptop scores 0.7.
      picture = Image.open!(Path.join(__DIR__, "support/images/elixir_warsaw_meetup.png"))
      strip = Image.crop!(picture, 0, 300, Image.width(picture), 250)

      segments = Image.Segmentation.segment_panoptic!(strip, min_score: 0.9)

      assert %{mask: mask} = Enum.find(segments, &(&1.label == "laptop"))
      assert {Image.width(mask), Image.height(mask)} == {Image.width(strip), 250}
    end

    test "returns a list for an image a pixel high or wide" do
      for {width, height} <- [{3000, 1}, {1, 3000}, {1, 1}] do
        image = Image.new!(width, height, color: [120, 120, 120])
        assert {:ok, segments} = Image.Segmentation.segment_panoptic(image)
        assert is_list(segments)
      end
    end
  end

  describe "segment/2 with :multimask" do
    @describetag :ml

    test "returns up to three masks sorted by descending score" do
      image = open_image(hd(@corpus))

      assert {:ok, [_ | _] = results} = Image.Segmentation.segment(image, multimask: true)
      assert length(results) <= 3
      scores = Enum.map(results, & &1.score)
      assert scores == Enum.sort(scores, :desc)

      assert {:ok, []} = Image.Segmentation.segment(image, multimask: true, min_score: 1.0)
    end
  end

  describe "apply_mask/2 and compose_overlay/3" do
    @describetag :ml

    test "apply_mask/2 adds the mask as an alpha band" do
      image = open_image(hd(@corpus))
      %{mask: mask} = Image.Segmentation.segment!(image)

      assert {:ok, cutout} = Image.Segmentation.apply_mask(image, mask)
      assert Image.has_alpha?(cutout)
      assert Image.has_alpha?(Image.Segmentation.apply_mask!(image, mask))
    end

    test "compose_overlay/3 returns an image the size of the original" do
      image = open_image(hd(@corpus))
      segments = Image.Segmentation.segment_panoptic!(image)

      assert {:ok, overlay} = Image.Segmentation.compose_overlay(image, segments)
      assert Image.width(overlay) == Image.width(image)
      assert %Vix.Vips.Image{} = Image.Segmentation.compose_overlay!(image, segments, alpha: 1.0)
    end
  end

  describe "EXIF orientation" do
    setup do
      %{picture: Image.open!(Path.join(__DIR__, "support/images/puppy.webp"))}
    end

    # Eight orientations, three prompts and about a second a call.
    @tag :ml
    @tag timeout: 300_000
    test "segment/2 takes a prompt on, and returns a mask of, the upright picture", context do
      for prompt <- [:auto, {:point, 600, 450}, {:box, 472, 300, 353, 369}] do
        expected = Image.Segmentation.segment!(context.picture, prompt: prompt)

        for {orientation, stored} <- OrientedImages.all(context.picture) do
          result = Image.Segmentation.segment!(stored, prompt: prompt)
          assert same_segment?(result, expected), "orientation #{orientation}"
        end
      end
    end

    @tag :ml
    @tag timeout: 300_000
    test "segment_panoptic/2 returns masks of the upright picture", %{picture: picture} do
      assert [_ | _] = expected = Image.Segmentation.segment_panoptic!(picture)

      for {orientation, stored} <- OrientedImages.all(picture) do
        segments = Image.Segmentation.segment_panoptic!(stored)
        assert length(segments) == length(expected), "orientation #{orientation}"

        for {segment, expected_segment} <- Enum.zip(segments, expected) do
          assert segment.label == expected_segment.label
          assert same_segment?(segment, expected_segment), "orientation #{orientation}"
        end
      end
    end

    test "apply_mask/2 and compose_overlay/3 composite the upright picture", context do
      width = Image.width(context.picture)
      height = Image.height(context.picture)
      {:ok, mask} = Image.new(width, height, color: 0, bands: 1)
      {:ok, mask} = Image.Draw.rect(mask, 472, 300, 353, 369, color: 255)

      cutout =
        context.picture
        |> Image.Segmentation.apply_mask!(mask)
        |> OrientedImages.pixels()

      overlay =
        context.picture
        |> Image.Segmentation.compose_overlay!([%{label: "dog", mask: mask}])
        |> OrientedImages.pixels()

      stored_masks = Map.new(OrientedImages.all(mask))

      for {orientation, stored} <- OrientedImages.all(context.picture),
          # The mask of a result, and one a caller stored like the image.
          stored_mask <- [mask, stored_masks[orientation]] do
        applied = Image.Segmentation.apply_mask!(stored, stored_mask)
        assert OrientedImages.pixels(applied) == cutout, "orientation #{orientation}"

        segments = [%{label: "dog", mask: stored_mask}]
        composed = Image.Segmentation.compose_overlay!(stored, segments)
        assert OrientedImages.pixels(composed) == overlay, "orientation #{orientation}"
      end
    end
  end

  describe "invalid input" do
    # These return before any model is loaded, so they are not tagged
    # :ml and run in every CI row.

    test "a non-image returns :invalid_argument" do
      image = open_image(hd(@corpus))

      for bad <- [nil, "", :"", %{}, 42] do
        assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Segmentation.segment(bad)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.Segmentation.segment_panoptic(bad)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.Segmentation.apply_mask(bad, image)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.Segmentation.apply_mask(image, bad)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.Segmentation.compose_overlay(bad, [])
      end

      assert_raise Image.Error, fn -> Image.Segmentation.segment!(nil) end
      assert_raise Image.Error, fn -> Image.Segmentation.segment_panoptic!(nil) end
      assert_raise Image.Error, fn -> Image.Segmentation.apply_mask!(nil, image) end
      assert_raise Image.Error, fn -> Image.Segmentation.compose_overlay!(nil, []) end
    end

    test "an invalid prompt returns :invalid_argument" do
      image = open_image(hd(@corpus))

      for bad <- [
            nil,
            "",
            :centre,
            {:point, "1", 2},
            {:point, Integer.pow(10, 400), 2},
            {:box, 0, 0, 1},
            {:box, 0, 0, 1.0e300, 1},
            [],
            [{:point, 1, 2}, :x],
            [{:point, 1, 2} | {:point, 3, 4}]
          ] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment(image, prompt: bad)
      end
    end

    test "invalid segments or alpha return :invalid_argument" do
      image = open_image(hd(@corpus))

      for bad <- [nil, "segments", [%{}], [%{mask: "mask"}]] do
        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.Segmentation.compose_overlay(image, bad)
      end

      for bad <- [nil, "0.5", -0.1, 1.5] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.compose_overlay(image, [], alpha: bad)
      end
    end

    test "an invalid option returns :invalid_argument" do
      image = open_image(hd(@corpus))

      for option <- [:repo, :encoder_file, :decoder_file], bad <- [nil, "", :repo, <<255>>] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment(image, [{option, bad}])
      end

      for option <- [:repo, :model_file], bad <- [nil, "", :repo, <<255>>] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment_panoptic(image, [{option, bad}])
      end

      for bad <- [nil, "a", -0.1, 1.5] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment(image, multimask: true, min_score: bad)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment_panoptic(image, min_score: bad)
      end
    end

    test "options that are not a keyword list return :invalid_argument" do
      image = open_image(hd(@corpus))

      for bad <- [nil, "options", %{repo: "repo"}, [{"repo", "repo"}]] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment(image, bad)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.segment_panoptic(image, bad)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Segmentation.compose_overlay(image, [], bad)
      end
    end
  end

  describe "a model for another task" do
    @describetag :ml

    test "segment/2 returns :inference_failed" do
      image = open_image(hd(@corpus))

      assert {:error, %Image.Error{reason: :inference_failed}} =
               Image.Segmentation.segment(image,
                 repo: "onnx-community/BiRefNet_lite-ONNX",
                 encoder_file: "onnx/model.onnx",
                 decoder_file: "onnx/model.onnx"
               )
    end
  end

  # ---------------------------------------------------------------------------
  # Helpers
  # ---------------------------------------------------------------------------

  defp same_segment?(result, expected) do
    result.score == expected.score and
      OrientedImages.pixels(result.mask) == OrientedImages.pixels(expected.mask)
  end

  defp open_image(entry) do
    entry["file"]
    |> then(&Path.join(@corpus_dir, &1))
    |> Image.open!()
  end

  # Compute Intersection-over-Union between two single-band masks.
  # Both masks are expected to be 8-bit greyscale (0 or 255).
  defp mask_iou(%Vix.Vips.Image{} = pred, %Vix.Vips.Image{} = gt) do
    {:ok, pred_t} = Image.to_nx(pred, backend: Nx.BinaryBackend)
    {:ok, gt_t} = Image.to_nx(gt, backend: Nx.BinaryBackend)

    pred_bin = Nx.greater(pred_t, 127)
    gt_bin = Nx.greater(gt_t, 127)

    intersection = Nx.logical_and(pred_bin, gt_bin) |> Nx.sum() |> Nx.to_number()
    union = Nx.logical_or(pred_bin, gt_bin) |> Nx.sum() |> Nx.to_number()

    if union == 0, do: 0.0, else: intersection / union
  end
end

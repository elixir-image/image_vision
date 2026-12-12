defmodule Image.ZeroShotTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :zero_shot

  @images Path.join(__DIR__, "support/images")

  setup_all do
    Application.ensure_all_started(:exla)
    :ok
  end

  describe "classify/3" do
    @describetag :ml

    test "returns {:ok, scores}" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      assert {:ok, [%{label: "a dog", score: _} | _]} =
               Image.ZeroShot.classify(image, ["a dog", "a cat"])
    end

    test "puppy ranks highest against 'a dog'" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      results = Image.ZeroShot.classify!(image, ["a dog", "a cat", "a car"])

      assert is_list(results)
      assert length(results) == 3
      assert [%{label: "a dog"} | _] = results
    end

    test "cat ranks highest against 'a cat'" do
      image = Image.open!(Path.join(@images, "cat.png"))
      results = Image.ZeroShot.classify!(image, ["a dog", "a cat", "a car"])

      assert [%{label: "a cat"} | _] = results
    end

    test "car ranks highest against 'a car'" do
      image = Image.open!(Path.join(@images, "lamborghini-forsennato-concept.jpg"))
      results = Image.ZeroShot.classify!(image, ["a dog", "a cat", "a car"])

      assert [%{label: "a car"} | _] = results
    end

    test "scores are floats summing to ~1.0" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      results = Image.ZeroShot.classify!(image, ["a dog", "a cat", "a horse"])

      total = results |> Enum.map(& &1.score) |> Enum.sum()
      assert_in_delta total, 1.0, 1.0e-3

      Enum.each(results, fn %{score: s} ->
        assert is_float(s)
        assert s >= 0.0 and s <= 1.0
      end)
    end

    test "results are sorted by descending score" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      results = Image.ZeroShot.classify!(image, ["a dog", "a cat", "a horse"])

      scores = Enum.map(results, & &1.score)
      assert scores == Enum.sort(scores, :desc)
    end

    test "honours a custom prompt template" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      results =
        Image.ZeroShot.classify!(image, ["dog", "cat"],
          template: "a high-resolution photograph of a {label}"
        )

      assert [%{label: "dog"} | _] = results
    end

    test "template: nil uses labels verbatim" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      results =
        Image.ZeroShot.classify!(image, ["a photo of a dog", "a photo of a car"], template: nil)

      assert [%{label: "a photo of a dog"} | _] = results
    end
  end

  describe "label/3" do
    @describetag :ml

    test "returns the single best label as a string" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      assert Image.ZeroShot.label(image, ["a dog", "a cat"]) == {:ok, "a dog"}
      assert Image.ZeroShot.label!(image, ["a dog", "a cat"]) == "a dog"
    end
  end

  describe "similarity/3" do
    @describetag :ml

    test "two views of the same subject score higher than two unrelated images" do
      puppy = Image.open!(Path.join(@images, "puppy.webp"))
      cat = Image.open!(Path.join(@images, "cat.png"))
      car = Image.open!(Path.join(@images, "lamborghini-forsennato-concept.jpg"))

      # Both animals (similar feature space) should score higher than animal vs vehicle.
      animals = Image.ZeroShot.similarity!(puppy, cat)
      cross = Image.ZeroShot.similarity!(puppy, car)

      assert animals > cross
    end

    test "similarity is in [-1.0, 1.0]" do
      a = Image.open!(Path.join(@images, "puppy.webp"))
      b = Image.open!(Path.join(@images, "cat.png"))

      assert {:ok, score} = Image.ZeroShot.similarity(a, b)
      assert is_float(score)
      assert score >= -1.0 and score <= 1.0
    end
  end

  describe "EXIF orientation" do
    @describetag :ml

    test "classify/3 and similarity/3 see the upright picture" do
      picture = Image.open!(Path.join(@images, "puppy.webp"))
      cat = Image.open!(Path.join(@images, "cat.png"))
      scores = Image.ZeroShot.classify!(picture, ["a dog", "a cat"])
      similarity = Image.ZeroShot.similarity!(picture, cat)

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert Image.ZeroShot.classify!(stored, ["a dog", "a cat"]) == scores,
               "orientation #{orientation}"

        assert Image.ZeroShot.similarity!(stored, cat) == similarity, "orientation #{orientation}"
        assert Image.ZeroShot.similarity!(cat, stored) == Image.ZeroShot.similarity!(cat, picture)
      end
    end
  end

  describe "invalid input" do
    # These return before any model is loaded, so they are not tagged
    # :ml and run in every CI row.

    test "a non-image returns :invalid_argument" do
      image = Image.open!(Path.join(@images, "cat.png"))

      for bad <- [nil, "", :"", %{}, 42] do
        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.ZeroShot.classify(bad, ["a dog"])

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.ZeroShot.label(bad, ["a dog"])

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.ZeroShot.similarity(bad, image)

        assert {:error, %Image.Error{reason: :invalid_argument}} =
                 Image.ZeroShot.similarity(image, bad)
      end

      assert_raise Image.Error, fn -> Image.ZeroShot.classify!(nil, ["a dog"]) end
      assert_raise Image.Error, fn -> Image.ZeroShot.label!(nil, ["a dog"]) end
      assert_raise Image.Error, fn -> Image.ZeroShot.similarity!(nil, image) end
    end

    test "invalid labels or template return :invalid_argument" do
      image = Image.open!(Path.join(@images, "cat.png"))

      for bad <- [nil, "", [], ["a dog", :cat], [nil], %{}] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.ZeroShot.classify(image, bad)
      end

      for bad <- [:template, 42, ~c"a photo of {label}"] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.ZeroShot.classify(image, ["a dog"], template: bad)
      end
    end

    test "a label or template that is not valid text returns :invalid_argument" do
      image = Image.open!(Path.join(@images, "cat.png"))

      for bad <- [["a dog", <<255, 254>>], ["a dog" | "a cat"]] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.ZeroShot.classify(image, bad)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.ZeroShot.label(image, bad)
      end

      assert {:error, %Image.Error{reason: :invalid_argument, value: <<255>>}} =
               Image.ZeroShot.classify(image, ["a dog"], template: <<255>>)
    end

    test "an invalid :repo or options return :invalid_argument" do
      image = Image.open!(Path.join(@images, "cat.png"))

      for {options, value} <- [
            {[repo: nil], nil},
            {[repo: ""], ""},
            {[repo: {:hf, "repo"}], {:hf, "repo"}},
            {nil, nil},
            {%{repo: "repo"}, %{repo: "repo"}}
          ] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^value}} =
                 Image.ZeroShot.classify(image, ["a dog"], options)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^value}} =
                 Image.ZeroShot.similarity(image, image, options)
      end
    end
  end

  describe "a model that is not CLIP" do
    @describetag :ml

    test "returns :model_load_failed" do
      image = Image.open!(Path.join(@images, "cat.png"))

      for repo <- ["facebook/convnext-tiny-224", "Salesforce/blip-image-captioning-base"] do
        assert {:error, %Image.Error{reason: :model_load_failed}} =
                 Image.ZeroShot.classify(image, ["a dog"], repo: repo)

        assert {:error, %Image.Error{reason: :model_load_failed}} =
                 Image.ZeroShot.similarity(image, image, repo: repo)
      end
    end
  end
end

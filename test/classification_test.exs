defmodule Image.ClassificationTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :ml
  @moduletag :classification

  @images Path.join(__DIR__, "support/images")

  # Start the classifier serving once for the whole suite. Loading
  # ConvNeXt-tiny-224 takes several seconds, so we do it here rather
  # than per-test.
  setup_all do
    Application.ensure_all_started(:exla)
    start_supervised!(Image.Classification.classifier())
    start_supervised!(Image.Classification.embedder())
    :ok
  end

  describe "classify/2" do
    test "returns a predictions map with label and score keys" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      assert {:ok, %{predictions: [%{label: label, score: score} | _rest]}} =
               Image.Classification.classify(image)

      assert %{predictions: [_ | _]} = Image.Classification.classify!(image)

      assert is_binary(label)
      assert is_float(score)
      assert score >= 0.0 and score <= 1.0
    end
  end

  describe "labels/2" do
    test "returns {:ok, labels}" do
      image = Image.open!(Path.join(@images, "lamborghini-forsennato-concept.jpg"))
      assert {:ok, ["sports car" | _]} = Image.Classification.labels(image)
    end

    test "classifies a Cavalier King Charles Spaniel as a Blenheim spaniel" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      labels = Image.Classification.labels!(image, min_score: 0.1)
      assert "Blenheim spaniel" in labels
    end

    test "classifies a Lamborghini as a sports car" do
      image = Image.open!(Path.join(@images, "lamborghini-forsennato-concept.jpg"))
      labels = Image.Classification.labels!(image)
      assert "sports car" in labels
    end

    test "classifies a tabby cat as a cat" do
      image = Image.open!(Path.join(@images, "cat.png"))
      labels = Image.Classification.labels!(image)
      assert Enum.any?(labels, &String.contains?(&1, "cat"))
    end

    test "returns an empty list when min_score is 1.0" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      assert Image.Classification.labels!(image, min_score: 1.0) == []
    end

    test "returns more labels with a lower min_score threshold" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      high = Image.Classification.labels!(image, min_score: 0.8)
      low = Image.Classification.labels!(image, min_score: 0.1)
      assert length(low) >= length(high)
    end
  end

  describe "embed/2" do
    test "returns a 768-element embedding" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      assert {:ok, embedding} = Image.Classification.embed(image)
      assert Nx.shape(embedding) == {768}
      assert Nx.shape(Image.Classification.embed!(image)) == {768}
    end
  end

  describe "EXIF orientation" do
    @tag timeout: 300_000
    test "classify/2, labels/2 and embed/2 see the upright picture" do
      picture = Image.open!(Path.join(@images, "puppy.webp"))
      predictions = Image.Classification.classify!(picture)
      labels = Image.Classification.labels!(picture, min_score: 0.1)
      embedding = Image.Classification.embed!(picture)

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert Image.Classification.classify!(stored) == predictions, "orientation #{orientation}"
        assert Image.Classification.labels!(stored, min_score: 0.1) == labels
        assert Image.Classification.embed!(stored) == embedding, "orientation #{orientation}"
      end
    end
  end

  describe "classifier/1 with a model for another task" do
    test "returns :model_load_failed" do
      assert {:error, %Image.Error{reason: :model_load_failed}} =
               Image.Classification.classifier(model: {:hf, "facebook/dinov2-base"})
    end
  end
end

defmodule Image.ClassificationInputTest do
  # Bad input returns before any serving is called, so these tests need
  # no model, are not tagged :ml, and run in every CI row.
  use ExUnit.Case, async: true

  @image Path.join(__DIR__, "support/images/cat.png")

  test "a non-image returns :invalid_argument" do
    for bad <- [nil, "", :"", %{}, 42] do
      assert {:error, %Image.Error{reason: :invalid_argument}} =
               Image.Classification.classify(bad)

      assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Classification.labels(bad)
      assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Classification.embed(bad)
    end

    assert_raise Image.Error, fn -> Image.Classification.classify!(nil) end
    assert_raise Image.Error, fn -> Image.Classification.labels!(nil) end
    assert_raise Image.Error, fn -> Image.Classification.embed!(nil) end
  end

  test "an invalid :min_score returns :invalid_argument" do
    image = Image.open!(@image)

    for bad <- [nil, "0.5", -0.1, 1.5] do
      assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
               Image.Classification.labels(image, min_score: bad)
    end
  end

  test "a serving that is not running returns :serving_not_started" do
    image = Image.open!(@image)

    assert {:error, %Image.Error{reason: :serving_not_started, value: :no_such_serving}} =
             Image.Classification.classify(image, server: :no_such_serving)

    assert {:error, %Image.Error{reason: :serving_not_started}} =
             Image.Classification.labels(image, server: :no_such_serving)

    assert {:error, %Image.Error{reason: :serving_not_started}} =
             Image.Classification.embed(image, server: :no_such_serving)

    assert {:error, %Image.Error{reason: :invalid_argument}} =
             Image.Classification.classify(image, server: "Server")
  end

  test "options that are not a keyword list return :invalid_argument" do
    image = Image.open!(@image)

    for function <- [:classify, :labels, :embed],
        bad <- [nil, "options", %{server: :server}, [{"server", 1}]] do
      assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
               apply(Image.Classification, function, [image, bad])
    end
  end

  test "an invalid serving configuration returns :invalid_argument" do
    invalid = [
      model: nil,
      model: "facebook/convnext-tiny-224",
      model: {:hf, nil},
      model: {:hf, "owner/model", :main},
      featurizer: nil,
      model_options: nil,
      featurizer_options: "options",
      batch_size: 0,
      batch_size: "1",
      name: nil,
      name: "Server"
    ]

    for function <- [:classifier, :embedder] do
      for {_option, value} = bad <- invalid do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^value}} =
                 apply(Image.Classification, function, [[bad]])
      end

      assert {:error, %Image.Error{reason: :invalid_argument, value: nil}} =
               apply(Image.Classification, function, [nil])
    end
  end

  test "a model that cannot be loaded returns :model_load_failed" do
    for function <- [:classifier, :embedder] do
      assert {:error, %Image.Error{reason: :model_load_failed}} =
               apply(Image.Classification, function, [[model: {:local, "/no/such/directory"}]])
    end
  end
end

defmodule Image.CaptioningTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :ml
  @moduletag :captioning

  @images Path.join(__DIR__, "support/images")

  # Start the captioner serving once for the whole suite. Loading
  # BLIP-base takes ~10s and downloads ~990 MB on first run.
  setup_all do
    Application.ensure_all_started(:exla)
    spec = Image.Captioning.captioner()
    start_supervised!(spec)
    :ok
  end

  describe "caption/2" do
    test "returns a non-empty string for a real image" do
      image = Image.open!(Path.join(@images, "puppy.webp"))
      assert {:ok, caption} = Image.Captioning.caption(image)

      assert is_binary(caption)
      assert byte_size(caption) > 0
    end

    test "captions of different images produce different text" do
      puppy = Image.open!(Path.join(@images, "puppy.webp"))
      car = Image.open!(Path.join(@images, "lamborghini-forsennato-concept.jpg"))

      puppy_caption = Image.Captioning.caption!(puppy)
      car_caption = Image.Captioning.caption!(car)

      assert puppy_caption != car_caption
    end

    test "puppy image caption mentions a dog-related concept" do
      image = Image.open!(Path.join(@images, "puppy.webp"))

      caption =
        image
        |> Image.Captioning.caption!()
        |> String.downcase()

      assert Enum.any?(~w(dog puppy spaniel canine), &String.contains?(caption, &1)),
             "expected dog-related word in caption: #{inspect(caption)}"
    end
  end

  describe "EXIF orientation" do
    test "caption/2 describes the upright picture" do
      picture = Image.open!(Path.join(@images, "puppy.webp"))
      caption = Image.Captioning.caption!(picture)

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert Image.Captioning.caption!(stored) == caption, "orientation #{orientation}"
      end
    end
  end

  describe "captioner/1 with a model for another task" do
    test "returns :model_load_failed" do
      assert {:error, %Image.Error{reason: :model_load_failed}} =
               Image.Captioning.captioner(model: {:hf, "facebook/dinov2-base"})
    end
  end
end

defmodule Image.CaptioningInputTest do
  # Bad input returns before any serving is called, so these tests need
  # no model, are not tagged :ml, and run in every CI row.
  use ExUnit.Case, async: true

  @image Path.join(__DIR__, "support/images/cat.png")

  test "a non-image returns :invalid_argument" do
    for bad <- [nil, "", :"", %{}, 42] do
      assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Captioning.caption(bad)
    end

    assert_raise Image.Error, fn -> Image.Captioning.caption!(nil) end
  end

  test "a serving that is not running returns :serving_not_started" do
    image = Image.open!(@image)

    assert {:error, %Image.Error{reason: :serving_not_started, value: :no_such_serving}} =
             Image.Captioning.caption(image, server: :no_such_serving)

    assert_raise Image.Error, fn -> Image.Captioning.caption!(image, server: :no_such_serving) end
  end

  test "options that are not a keyword list return :invalid_argument" do
    image = Image.open!(@image)

    for function <- [:caption], bad <- [nil, "options", %{server: :server}, [{"server", 1}]] do
      assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
               apply(Image.Captioning, function, [image, bad])
    end
  end

  test "an invalid serving configuration returns :invalid_argument" do
    invalid = [
      model: nil,
      model: "Salesforce/blip-image-captioning-base",
      model: {:hf, nil},
      model: {:hf, "owner/model", :main},
      featurizer: nil,
      tokenizer: 42,
      generation_config: {:hf, ""},
      model_options: nil,
      featurizer_options: "options",
      batch_size: 0,
      batch_size: "1",
      name: nil,
      name: "Server"
    ]

    for function <- [:captioner] do
      for {_option, value} = bad <- invalid do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^value}} =
                 apply(Image.Captioning, function, [[bad]])
      end

      assert {:error, %Image.Error{reason: :invalid_argument, value: nil}} =
               apply(Image.Captioning, function, [nil])
    end
  end

  test "a model that cannot be loaded returns :model_load_failed" do
    for function <- [:captioner] do
      assert {:error, %Image.Error{reason: :model_load_failed}} =
               apply(Image.Captioning, function, [[model: {:local, "/no/such/directory"}]])
    end
  end
end

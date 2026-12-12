defmodule Image.BackgroundTest do
  use ExUnit.Case, async: false

  alias ImageVision.OrientedImages

  @moduletag :ortex

  @image_path Path.join(__DIR__, "support/images/puppy.webp")

  describe "mask/2" do
    @describetag :ml

    test "returns a single-band mask at original image dimensions" do
      image = Image.open!(@image_path)
      assert {:ok, mask} = Image.Background.mask(image)

      assert match?(%Vix.Vips.Image{}, mask)
      assert Image.bands(mask) == 1
      assert Image.width(mask) == Image.width(image)
      assert Image.height(mask) == Image.height(image)
    end

    test "mask covers a meaningful but not overwhelming fraction of pixels" do
      image = Image.open!(@image_path)
      mask = Image.Background.mask!(image)

      total_pixels = Image.width(mask) * Image.height(mask)
      {:ok, mask_t} = Image.to_nx(mask, backend: Nx.BinaryBackend)

      # Count pixels above the half-confidence threshold (128).
      foreground_pixels =
        mask_t
        |> Nx.greater(127)
        |> Nx.as_type(:u32)
        |> Nx.sum()
        |> Nx.to_number()

      fraction = foreground_pixels / total_pixels

      assert fraction > 0.02,
             "mask appears empty: only #{Float.round(fraction * 100, 2)}% above threshold"

      assert fraction < 0.95,
             "mask covers nearly the entire image: #{Float.round(fraction * 100, 2)}% above threshold"
    end
  end

  describe "remove/2" do
    @describetag :ml

    test "returns an image with an alpha channel at original dimensions" do
      image = Image.open!(@image_path)

      {:ok, cutout} = Image.Background.remove(image)

      assert match?(%Vix.Vips.Image{}, cutout)
      assert Image.has_alpha?(cutout)
      assert Image.width(cutout) == Image.width(image)
      assert Image.height(cutout) == Image.height(image)
      assert Image.has_alpha?(Image.Background.remove!(image))
    end

    test "alpha channel reflects foreground confidence (not all opaque, not all transparent)" do
      image = Image.open!(@image_path)
      {:ok, cutout} = Image.Background.remove(image)

      {_bands, alpha} = Image.split_alpha(cutout)
      {:ok, alpha_t} = Image.to_nx(alpha, backend: Nx.BinaryBackend)

      total = Image.width(cutout) * Image.height(cutout)
      transparent = alpha_t |> Nx.less(64) |> Nx.as_type(:u32) |> Nx.sum() |> Nx.to_number()
      opaque = alpha_t |> Nx.greater(192) |> Nx.as_type(:u32) |> Nx.sum() |> Nx.to_number()

      assert transparent / total > 0.05,
             "alpha is too uniformly opaque — background not being removed"

      assert opaque / total > 0.02,
             "alpha is too uniformly transparent — foreground not preserved"
    end
  end

  describe "EXIF orientation" do
    @describetag :ml
    # BiRefNet takes about five seconds a call.
    @describetag timeout: 300_000

    test "mask/2 returns the mask of the upright picture" do
      picture = Image.open!(@image_path)

      mask =
        picture
        |> Image.Background.mask!()
        |> OrientedImages.pixels()

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert OrientedImages.pixels(Image.Background.mask!(stored)) == mask,
               "orientation #{orientation}"
      end
    end

    test "remove/2 returns the cutout of the upright picture" do
      picture = Image.open!(@image_path)

      cutout =
        picture
        |> Image.Background.remove!()
        |> OrientedImages.pixels()

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert OrientedImages.pixels(Image.Background.remove!(stored)) == cutout,
               "orientation #{orientation}"
      end
    end
  end

  describe "invalid input" do
    # These return before any model is loaded, so they are not tagged
    # :ml and run in every CI row.

    test "a non-image returns :invalid_argument" do
      for bad <- [nil, "", :"", %{}, 42] do
        assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Background.mask(bad)
        assert {:error, %Image.Error{reason: :invalid_argument}} = Image.Background.remove(bad)
      end

      assert_raise Image.Error, fn -> Image.Background.remove!(nil) end
      assert_raise Image.Error, fn -> Image.Background.mask!(nil) end
    end

    test "an invalid option returns :invalid_argument" do
      image = Image.open!(@image_path)

      for option <- [:repo, :model_file], bad <- [nil, "", :repo, 42, <<255>>] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Background.mask(image, [{option, bad}])

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Background.remove(image, [{option, bad}])
      end

      for bad <- [nil, "options", %{repo: "repo"}, [{"repo", "repo"}]] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 Image.Background.mask(image, bad)
      end
    end
  end

  describe "mask/2 with a model for another task" do
    @describetag :ml

    test "returns :inference_failed" do
      image = Image.open!(@image_path)

      assert {:error, %Image.Error{reason: :inference_failed}} =
               Image.Background.mask(image,
                 repo: "SharpAI/sam2-hiera-tiny-onnx",
                 model_file: "encoder.onnx"
               )
    end
  end
end

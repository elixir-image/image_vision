defmodule ImageVision.OrientationTest do
  use ExUnit.Case, async: true

  alias ImageVision.Orientation
  alias ImageVision.OrientedImages
  alias Vix.Vips.Image, as: Vimage
  alias Vix.Vips.MutableImage
  alias Vix.Vips.Operation

  describe "upright/1" do
    test "shows the same picture, without a tag, for every orientation" do
      picture = Image.open!(Path.join(__DIR__, "support/images/cat.png"))

      for {orientation, stored} <- OrientedImages.all(picture) do
        assert {:ok, upright} = Orientation.upright(stored)

        assert OrientedImages.pixels(upright) == OrientedImages.pixels(picture),
               "orientation #{orientation}"

        assert {:error, _no_such_field} =
                 Vimage.header_value(upright, "orientation")
      end
    end

    test "gives the first page of an image opened with all its pages" do
      picture = Image.open!(Path.join(__DIR__, "support/images/cat.png"))
      other = Image.new!(Image.width(picture), Image.height(picture), bands: Image.bands(picture))

      assert {:ok, upright} =
               [picture, other, other]
               |> stack(Image.height(picture))
               |> Orientation.upright()

      assert OrientedImages.pixels(upright) == OrientedImages.pixels(picture)
      assert Image.pages(upright) == 1
      assert {:error, _no_such_field} = Vimage.header_value(upright, "page-height")
    end

    test "turns the first page upright for every orientation" do
      picture = Image.open!(Path.join(__DIR__, "support/images/cat.png"))

      for {orientation, stored} <- OrientedImages.all(picture) do
        pages = stack([stored, stored], Image.height(stored))

        assert {:ok, upright} = Orientation.upright(pages)

        assert OrientedImages.pixels(upright) == OrientedImages.pixels(picture),
               "orientation #{orientation}"
      end
    end

    test "uses the whole image when its page height does not divide it into pages" do
      picture = Image.open!(Path.join(__DIR__, "support/images/cat.png"))
      height = Image.height(picture)

      for page_height <- [height, height - 1, height + 1, height * 2] do
        assert {:ok, upright} = Orientation.upright(stack([picture], page_height))
        assert OrientedImages.pixels(upright) == OrientedImages.pixels(picture)
      end
    end
  end

  # As `Image.open/2` gives an animation with `pages: :all`: one tall
  # image, with the number of pages and the height of one in its headers.
  defp stack(pages, page_height) do
    stacked = Operation.arrayjoin!(pages, across: 1)

    {:ok, stacked} =
      Image.mutate(stacked, fn mutable_image ->
        :ok = MutableImage.set(mutable_image, "n-pages", :gint, length(pages))
        MutableImage.set(mutable_image, "page-height", :gint, page_height)
      end)

    stacked
  end
end

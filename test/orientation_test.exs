defmodule ImageVision.OrientationTest do
  use ExUnit.Case, async: true

  alias ImageVision.Orientation
  alias ImageVision.OrientedImages
  alias Vix.Vips.Image, as: Vimage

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
  end
end

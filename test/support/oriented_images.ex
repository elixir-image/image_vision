defmodule ImageVision.OrientedImages do
  @moduledoc false

  # One picture stored in each of the eight ways an EXIF orientation
  # tag describes. A function that turns its image upright gives the
  # same result for all eight as for the picture itself.

  alias Vix.Vips.Image, as: Vimage
  alias Vix.Vips.MutableImage
  alias Vix.Vips.Operation

  @doc """
  Returns `{orientation, image}` for the orientations 1 to 8, where
  each image carries the tag and shows `upright` once the tag is
  applied.
  """
  def all(upright) do
    for orientation <- 1..8 do
      {:ok, tagged} =
        upright
        |> store(orientation)
        |> Image.mutate(&MutableImage.set(&1, "orientation", :gint, orientation))

      {orientation, tagged}
    end
  end

  @doc """
  Returns the shape and pixels of an image, for comparing two images
  exactly.
  """
  def pixels(image) do
    {:ok, binary} = Vimage.write_to_binary(image)
    {Image.shape(image), binary}
  end

  # Each is the inverse of the transform its tag asks a viewer for.
  defp store(image, 1) do
    image
  end

  defp store(image, 2) do
    Operation.flip!(image, :VIPS_DIRECTION_HORIZONTAL)
  end

  defp store(image, 3) do
    Operation.rot!(image, :VIPS_ANGLE_D180)
  end

  defp store(image, 4) do
    Operation.flip!(image, :VIPS_DIRECTION_VERTICAL)
  end

  defp store(image, 5) do
    image
    |> store(8)
    |> store(2)
  end

  defp store(image, 6) do
    Operation.rot!(image, :VIPS_ANGLE_D270)
  end

  defp store(image, 7) do
    image
    |> store(8)
    |> store(4)
  end

  defp store(image, 8) do
    Operation.rot!(image, :VIPS_ANGLE_D90)
  end
end

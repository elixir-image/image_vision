defmodule ImageVision.Orientation do
  @moduledoc false

  # Every result image_vision returns describes the picture the right
  # way up, so every function that takes an image turns it upright
  # before it does anything else with it. Reading the size of an image
  # that has not been through here gives the stored size, which an EXIF
  # orientation tag of 5 to 8 swaps.

  alias Vix.Vips.Image, as: Vimage

  # The image returned has no orientation tag, so turning it upright
  # again, as `Image.thumbnail/3` would, does nothing.
  @doc false
  @spec upright(Vimage.t()) :: {:ok, Vimage.t()} | {:error, Image.Error.t()}
  def upright(%Vimage{} = image) do
    with {:ok, {upright, _flags}} <- Image.autorotate(image) do
      {:ok, upright}
    end
  end
end

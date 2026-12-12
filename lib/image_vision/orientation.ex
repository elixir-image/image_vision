defmodule ImageVision.Orientation do
  @moduledoc false

  # Every result image_vision returns describes the picture the right
  # way up, so every function that takes an image turns it upright
  # before it does anything else with it. Reading the size of an image
  # that has not been through here gives the stored size, which an EXIF
  # orientation tag of 5 to 8 swaps.
  #
  # Every result is also about one picture. An animation or a document
  # opened with `pages: :all` is one tall image with its pages stacked
  # and the height of a page in its "page-height" header. Its first page
  # is used, as it is when the file is opened without that option.

  alias Vix.Vips.Image, as: Vimage
  alias Vix.Vips.MutableImage

  # The image returned has no orientation tag, so turning it upright
  # again, as `Image.thumbnail/3` would, does nothing.
  @doc false
  @spec upright(Vimage.t()) :: {:ok, Vimage.t()} | {:error, Image.Error.t()}
  def upright(%Vimage{} = image) do
    with {:ok, page} <- first_page(image),
         {:ok, {upright, _flags}} <- Image.autorotate(page) do
      {:ok, upright}
    end
  end

  defp first_page(image) do
    case Vimage.header_value(image, "page-height") do
      {:ok, page_height} -> first_page(image, page_height)
      {:error, _no_such_header} -> {:ok, image}
    end
  end

  # The headers are removed first: `Image.crop/5` crops every page of an
  # image that has them, and they no longer describe the page.
  defp first_page(image, page_height) do
    with {:ok, plain} <- Image.mutate(image, &remove_page_headers/1) do
      if pages?(image, page_height) do
        Image.crop(plain, 0, 0, Image.width(plain), page_height)
      else
        {:ok, plain}
      end
    end
  end

  defp pages?(image, page_height) do
    height = Image.height(image)
    page_height > 0 and page_height < height and rem(height, page_height) == 0
  end

  defp remove_page_headers(mutable_image) do
    MutableImage.remove(mutable_image, "page-height")
    MutableImage.remove(mutable_image, "n-pages")
    :ok
  end
end

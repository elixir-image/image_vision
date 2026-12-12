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

  # Each page is decoded only when it is used, so a long document costs
  # no more than its first page. The pages carry none of the headers of
  # the whole image that would split them again.
  defp first_page(image) do
    case Image.extract_pages(image) do
      {:ok, [page | _rest]} -> {:ok, page}
      {:error, %Image.Error{reason: :missing_page_height}} -> {:ok, image}
      {:error, error} -> {:error, error}
    end
  end
end

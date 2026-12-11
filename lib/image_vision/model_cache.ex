defmodule ImageVision.ModelCache do
  @moduledoc """
  On-disk cache for ONNX model weights downloaded from
  [HuggingFace](https://huggingface.co).

  `Image.Segmentation` and `Image.Detection` use this cache to fetch
  their default models on first call. Files are downloaded once and
  reused for the lifetime of the cache directory.

  ## Cache directory

  The cache root is resolved in this order:

  * `Application.get_env(:image_vision, :cache_dir)` if set.

  * Otherwise, `:filename.basedir(:user_cache, "image_vision")` —
    on macOS this is `~/Library/Caches/image_vision`, on Linux it's
    `$XDG_CACHE_HOME/image_vision` (typically `~/.cache/image_vision`).

  Configure explicitly in `config/runtime.exs`:

      config :image_vision, :cache_dir, "/var/lib/image_vision/models"

  ## Layout

  Cached files are stored under `{cache_root}/{repo}/{filename}`,
  preserving the HuggingFace repository hierarchy. For example, the
  SAM 2.1 Tiny encoder lives at:

      {cache_root}/facebook/sam2.1-hiera-tiny/sam2.1_hiera_tiny.encoder.onnx

  ## Offline use

  Pre-populate the cache with the expected layout to operate fully
  offline. `cached?/2` reports whether a given file is present without
  triggering a download.

  """

  require Logger

  @hf_base_url "https://huggingface.co"

  @doc """
  Returns the local path for a HuggingFace model file, downloading it
  on cache miss.

  ### Arguments

  * `repo` is the HuggingFace repository, e.g. `"facebook/sam2.1-hiera-tiny"`.

  * `filename` is the path within the repository, e.g.
    `"sam2.1_hiera_tiny.encoder.onnx"`. Sub-directories are supported
    (`"onnx/encoder.onnx"`).

  ### Returns

  * `{:ok, path}` where `path` is the absolute local path to the file,
    or

  * `{:error, %Image.Error{reason: :cache_dir_unavailable}}` if the
    cache directory cannot be created, or

  * `{:error, %Image.Error{reason: :download_failed}}` if the download
    fails. The error's `:value` is the URL.

  ### Example

      iex> {:ok, path} = ImageVision.ModelCache.fetch("facebook/sam2.1-hiera-tiny", "config.json")
      iex> File.exists?(path)
      true

  """
  @spec fetch(String.t(), String.t()) :: {:ok, Path.t()} | {:error, Image.Error.t()}
  def fetch(repo, filename) when is_binary(repo) and is_binary(filename) do
    target = path(repo, filename)

    if File.exists?(target) do
      {:ok, target}
    else
      download(repo, filename, target)
    end
  end

  @doc """
  Returns the local path for a HuggingFace model file, downloading it
  on cache miss, or raises.

  ### Arguments

  * `repo` is the HuggingFace repository.

  * `filename` is the path within the repository.

  ### Returns

  * The absolute local path to the file.

  ### Raises

  * `Image.Error` with the reasons `fetch/2` returns.

  ### Example

      iex> path = ImageVision.ModelCache.fetch!("facebook/sam2.1-hiera-tiny", "config.json")
      iex> File.exists?(path)
      true

  """
  @spec fetch!(String.t(), String.t()) :: Path.t()
  def fetch!(repo, filename) when is_binary(repo) and is_binary(filename) do
    case fetch(repo, filename) do
      {:ok, path} -> path
      {:error, error} -> raise error
    end
  end

  @doc """
  Returns the local path that a given HuggingFace file would be cached
  at, without checking whether it exists or downloading it.

  ### Arguments

  * `repo` is the HuggingFace repository.

  * `filename` is the path within the repository.

  ### Returns

  * The absolute local path as a binary.

  ### Example

      iex> path = ImageVision.ModelCache.path("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
      iex> Path.relative_to(path, ImageVision.ModelCache.cache_root())
      "opencv/face_detection_yunet/face_detection_yunet_2023mar.onnx"

  """
  @spec path(String.t(), String.t()) :: Path.t()
  def path(repo, filename) when is_binary(repo) and is_binary(filename) do
    Path.join([cache_root(), repo, filename])
  end

  @doc """
  Returns true if the given HuggingFace file is already present in the
  local cache.

  ### Arguments

  * `repo` is the HuggingFace repository.

  * `filename` is the path within the repository.

  ### Returns

  * A boolean.

  ### Example

      iex> ImageVision.ModelCache.cached?("opencv/face_detection_yunet", "no_such_file.onnx")
      false

  """
  @spec cached?(String.t(), String.t()) :: boolean()
  def cached?(repo, filename) when is_binary(repo) and is_binary(filename) do
    repo
    |> path(filename)
    |> File.exists?()
  end

  @doc """
  Returns the absolute path to the cache root directory. The directory
  is created by `fetch/2` when a file is first downloaded.

  ### Returns

  * The absolute path as a binary.

  ### Example

      iex> root = ImageVision.ModelCache.cache_root()
      iex> Path.type(root)
      :absolute

  """
  @spec cache_root() :: Path.t()
  def cache_root do
    case Application.get_env(:image_vision, :cache_dir) do
      configured when is_binary(configured) ->
        configured

      _unset ->
        :user_cache
        |> :filename.basedir(~c"image_vision")
        |> List.to_string()
    end
  end

  # Streams a file from HuggingFace to a temporary path, then atomically
  # renames it to `target`. Two concurrent processes may both download
  # the same file on first call — the final rename remains correct.

  defp download(repo, filename, target) do
    url = "#{@hf_base_url}/#{repo}/resolve/main/#{filename}"
    tmp = "#{target}.#{:erlang.unique_integer([:positive])}.tmp"

    with :ok <- make_directory(Path.dirname(target)),
         :ok <- get(url, tmp),
         :ok <- rename(tmp, target, url) do
      Logger.info("[image_vision] cached #{repo}/#{filename} at #{target}")
      {:ok, target}
    end
  end

  defp make_directory(directory) do
    case File.mkdir_p(directory) do
      :ok ->
        :ok

      {:error, posix} ->
        {:error,
         Image.Error.exception(
           reason: :cache_dir_unavailable,
           operation: :fetch,
           path: directory,
           message: "Cannot create the model cache directory #{directory}: #{posix}"
         )}
    end
  end

  defp get(url, tmp) do
    Logger.info("[image_vision] downloading #{url}")
    result = Req.get(url, into: File.stream!(tmp), redirect: true, receive_timeout: 600_000)

    case result do
      {:ok, %Req.Response{status: status}} when status in 200..299 ->
        :ok

      {:ok, %Req.Response{status: status}} ->
        File.rm(tmp)
        download_error(url, "status #{status}")

      {:error, exception} ->
        File.rm(tmp)
        download_error(url, Exception.message(exception))
    end
  end

  defp rename(tmp, target, url) do
    case File.rename(tmp, target) do
      :ok ->
        :ok

      {:error, posix} ->
        File.rm(tmp)
        download_error(url, "cannot move the download into place: #{posix}")
    end
  end

  defp download_error(url, detail) do
    {:error,
     Image.Error.exception(
       reason: :download_failed,
       operation: :fetch,
       value: url,
       message: "HuggingFace download of #{url} failed: #{detail}"
     )}
  end
end

defmodule ImageVision.ModelCache do
  @moduledoc """
  On-disk cache for ONNX model weights downloaded from
  [HuggingFace](https://huggingface.co).

  `Image.Segmentation`, `Image.Detection`, `Image.FaceDetection` and
  `Image.Background` use this cache to fetch their default models on
  first call. Files are downloaded once and reused for the lifetime of
  the cache directory.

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

  * `{:error, %Image.Error{reason: :invalid_argument}}` if `repo` or
    `filename` is not a non-empty string, or

  * `{:error, %Image.Error{reason: :cache_dir_unavailable}}` if the
    cache directory cannot be created or written to, or

  * `{:error, %Image.Error{reason: :download_failed}}` if the download
    fails, or the `:req` application is not started. The error's
    `:value` is the URL.

  ### Example

      iex> {:ok, path} = ImageVision.ModelCache.fetch("facebook/sam2.1-hiera-tiny", "config.json")
      iex> File.exists?(path)
      true

  """
  @spec fetch(String.t(), String.t()) :: {:ok, Path.t()} | {:error, Image.Error.t()}
  def fetch(repo, filename) do
    arguments = [repo: repo, filename: filename]

    with :ok <- ImageVision.Options.validate(arguments, :fetch, repo: :string, filename: :string) do
      target = path(repo, filename)

      if File.exists?(target) do
        {:ok, target}
      else
        download(repo, filename, target)
      end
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
  def fetch!(repo, filename) do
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
         {:ok, device} <- open(tmp),
         :ok <- get(url, tmp, device),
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
        cache_error("Cannot create the model cache directory #{directory}", directory, posix)
    end
  end

  # Opening the file before the download finds a directory that cannot
  # be written to without waiting for the first bytes.
  defp open(tmp) do
    case File.open(tmp, [:write, :binary, :raw]) do
      {:ok, device} ->
        {:ok, device}

      {:error, posix} ->
        directory = Path.dirname(tmp)
        cache_error("Cannot write to the model cache directory #{directory}", directory, posix)
    end
  end

  defp get(url, tmp, device) do
    Logger.info("[image_vision] downloading #{url}")
    write = &write_chunk(&1, &2, device)

    result =
      url
      |> request(write)
      |> finish(url, tmp)

    File.close(device)

    with {:error, _error} <- result do
      File.rm(tmp)
      result
    end
  end

  # The boundary with Req, which raises or exits for a request it cannot
  # make, such as any request when its application is not started. It is
  # not checked for beforehand: Req can be configured with an adapter or
  # a connection pool that does not need it.
  defp request(url, write) do
    Req.get(url, into: write, redirect: true, receive_timeout: 600_000)
  rescue
    exception -> {:error, request_failure(Exception.message(exception))}
  catch
    :exit, reason -> {:error, request_failure(Exception.format_exit(reason))}
  end

  defp request_failure(detail) do
    if req_started?() do
      RuntimeError.exception(detail)
    else
      RuntimeError.exception(
        "the :req application is not started. Start it before downloading a model, " <>
          "for example by adding it to :extra_applications (#{detail})"
      )
    end
  end

  defp req_started? do
    Enum.any?(Application.started_applications(), &match?({:req, _, _}, &1))
  end

  # Writes to the file by offset. Each response starts at the beginning,
  # so when Req retries after a dropped connection the new response
  # overwrites the part the first one wrote.
  defp write_chunk({:data, data}, {request, %{status: status} = response}, device)
       when status in 200..299 do
    offset = Req.Response.get_private(response, :image_vision_offset, 0)

    case :file.pwrite(device, offset, data) do
      :ok ->
        offset = offset + byte_size(data)
        {:cont, {request, Req.Response.put_private(response, :image_vision_offset, offset)}}

      {:error, posix} ->
        {:halt, {request, Req.Response.put_private(response, :image_vision_error, posix)}}
    end
  end

  defp write_chunk({:data, _data}, {request, response}, _device) do
    {:cont, {request, response}}
  end

  defp finish({:ok, %Req.Response{status: status} = response}, _url, tmp)
       when status in 200..299 do
    case Req.Response.get_private(response, :image_vision_error) do
      nil -> :ok
      posix -> cache_error("Cannot write the download to #{tmp}", tmp, posix)
    end
  end

  defp finish({:ok, %Req.Response{status: status}}, url, _tmp) do
    download_error(url, "status #{status}")
  end

  defp finish({:error, exception}, url, _tmp) do
    download_error(url, Exception.message(exception))
  end

  defp cache_error(description, path, posix) do
    {:error,
     Image.Error.exception(
       reason: :cache_dir_unavailable,
       operation: :fetch,
       path: path,
       message: "#{description}: #{:file.format_error(posix)}"
     )}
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

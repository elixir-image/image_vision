defmodule ImageVision.ModelCacheTest.CannedAdapter do
  # A Req adapter that answers each request with the next of a list of
  # responses: a status, the chunks of the body, and whether the
  # connection then drops.
  use Agent

  def start_link(responses) do
    Agent.start_link(fn -> responses end, name: __MODULE__)
  end

  def run(request) do
    {status, chunks, ending} =
      Agent.get_and_update(__MODULE__, fn [next | rest] -> {next, rest} end)

    {request, response} =
      Enum.reduce(chunks, {request, Req.Response.new(status: status)}, fn chunk, acc ->
        {:cont, acc} = request.into.({:data, chunk}, acc)
        acc
      end)

    case ending do
      :ok -> {request, response}
      :closed -> {request, %Req.TransportError{reason: :closed}}
    end
  end
end

defmodule ImageVision.ModelCacheTest do
  # Not async: the tests set the :cache_dir configuration and Req's
  # default options, which are global.
  use ExUnit.Case, async: false

  alias ImageVision.ModelCache
  alias ImageVision.ModelCacheTest.CannedAdapter

  @repo "owner/model"
  @file_name "onnx/model.onnx"

  @moduletag :tmp_dir
  @moduletag :capture_log

  setup %{tmp_dir: tmp_dir} do
    cache_dir = Application.get_env(:image_vision, :cache_dir)
    req_options = Req.default_options()
    Application.put_env(:image_vision, :cache_dir, tmp_dir)

    on_exit(fn ->
      Req.default_options(req_options)

      if cache_dir do
        Application.put_env(:image_vision, :cache_dir, cache_dir)
      else
        Application.delete_env(:image_vision, :cache_dir)
      end
    end)

    :ok
  end

  describe "fetch/2" do
    test "writes the download to the cache and returns it from there afterwards" do
      respond([{200, ["first ", "second"], :ok}])

      assert {:ok, path} = ModelCache.fetch(@repo, @file_name)
      assert path == ModelCache.path(@repo, @file_name)
      assert File.read!(path) == "first second"
      assert {:ok, ^path} = ModelCache.fetch(@repo, @file_name)
    end

    test "starts the file again when the connection drops and Req retries" do
      respond([
        {200, ["first ", "part"], :closed},
        {200, ["first ", "second"], :ok}
      ])

      assert {:ok, path} = ModelCache.fetch(@repo, @file_name)
      assert File.read!(path) == "first second"
    end

    test "a failed download returns :download_failed and leaves no file", %{tmp_dir: tmp_dir} do
      respond([{404, ["not found"], :ok}])

      assert {:error, %Image.Error{reason: :download_failed}} =
               ModelCache.fetch(@repo, @file_name)

      assert files(tmp_dir) == []
    end

    test "returns :download_failed when the :req application is not started",
         %{tmp_dir: tmp_dir} do
      stop_req()

      # Connection options make Req start a connection pool of its own,
      # which fails with an exit where the shared pool raises.
      for options <- [[], [connect_options: [timeout: 1_000]]] do
        Req.default_options(options)

        assert {:error, %Image.Error{reason: :download_failed} = error} =
                 ModelCache.fetch(@repo, @file_name)

        assert error.value =~ @file_name
        assert error.message =~ "the :req application is not started"
        assert files(tmp_dir) == []
      end

      assert_raise Image.Error, fn -> ModelCache.fetch!(@repo, @file_name) end
    end

    test "does not need the :req application when Req is given another adapter" do
      stop_req()
      respond([{200, ["model"], :ok}])

      assert {:ok, path} = ModelCache.fetch(@repo, @file_name)
      assert File.read!(path) == "model"
    end

    test "a directory that cannot be written to returns :cache_dir_unavailable",
         %{tmp_dir: tmp_dir} do
      directory = Path.join([tmp_dir, @repo, "onnx"])
      File.mkdir_p!(directory)
      File.chmod!(directory, 0o555)

      assert {:error, %Image.Error{reason: :cache_dir_unavailable, path: ^directory}} =
               ModelCache.fetch(@repo, @file_name)

      assert_raise Image.Error, fn -> ModelCache.fetch!(@repo, @file_name) end
    end

    test "a cache directory that cannot be created returns :cache_dir_unavailable",
         %{tmp_dir: tmp_dir} do
      File.write!(Path.join(tmp_dir, "owner"), "a file, not a directory")

      assert {:error, %Image.Error{reason: :cache_dir_unavailable}} =
               ModelCache.fetch(@repo, @file_name)
    end

    test "a repository or file name that is not a string returns :invalid_argument" do
      for bad <- [nil, :model, "", 42, ~c"owner/model", <<255>>, "a\0b"] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 ModelCache.fetch(bad, @file_name)

        assert {:error, %Image.Error{reason: :invalid_argument, value: ^bad}} =
                 ModelCache.fetch(@repo, bad)
      end
    end
  end

  defp respond(responses) do
    start_supervised!({CannedAdapter, responses})
    Req.default_options(adapter: CannedAdapter, retry_delay: 0)
  end

  defp stop_req do
    on_exit(fn -> {:ok, _started} = Application.ensure_all_started(:req) end)
    :ok = Application.stop(:req)
  end

  defp files(directory) do
    directory
    |> Path.join("**/*")
    |> Path.wildcard(match_dot: true)
    |> Enum.filter(&File.regular?/1)
  end
end

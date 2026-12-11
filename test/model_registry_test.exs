defmodule ImageVision.ModelRegistryTest do
  # Not async: the host-owned tests stop and restart the :image_vision
  # application, which owns the registry by default.
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog

  alias ImageVision.ModelRegistry

  doctest ModelRegistry

  describe "fetch/2" do
    test "runs the loader only on the first call for a key" do
      key = {__MODULE__, make_ref()}
      parent = self()

      loader = fn ->
        send(parent, :loaded)
        {:ok, :model}
      end

      assert ModelRegistry.fetch(key, loader) == {:ok, :model}
      assert ModelRegistry.fetch(key, loader) == {:ok, :model}

      assert_received :loaded
      refute_received :loaded
    end

    test "keeps the first stored model when first calls race" do
      key = {__MODULE__, make_ref()}

      results =
        1..20
        |> Task.async_stream(fn index -> ModelRegistry.fetch(key, fn -> {:ok, index} end) end)
        |> Enum.map(fn {:ok, {:ok, model}} -> model end)

      assert [_ | _] = results
      assert results |> Enum.uniq() |> length() == 1
      assert ModelRegistry.fetch(key, fn -> {:ok, :later} end) == {:ok, hd(results)}
    end

    test "returns a loader error without storing it" do
      key = {__MODULE__, make_ref()}

      assert ModelRegistry.fetch(key, fn -> {:error, :unavailable} end) == {:error, :unavailable}
      assert ModelRegistry.fetch(key, fn -> {:ok, :model} end) == {:ok, :model}
    end
  end

  describe "when the host owns the registry" do
    setup do
      :ok = Application.stop(:image_vision)
      on_exit(fn -> {:ok, _} = Application.ensure_all_started(:image_vision) end)
    end

    test "works under the host's own supervisor" do
      start_supervised!(ModelRegistry)
      key = {__MODULE__, make_ref()}

      assert ModelRegistry.fetch(key, fn -> {:ok, :model} end) == {:ok, :model}
      assert ModelRegistry.fetch(key, fn -> {:ok, :other} end) == {:ok, :model}
    end

    test "loads on every call, with a warning, when it is not running" do
      key = {__MODULE__, make_ref()}
      parent = self()

      loader = fn ->
        send(parent, :loaded)
        {:ok, :model}
      end

      log =
        capture_log(fn ->
          assert ModelRegistry.fetch(key, loader) == {:ok, :model}
          assert ModelRegistry.fetch(key, loader) == {:ok, :model}
        end)

      assert log =~ "ImageVision.ModelRegistry is not running"
      assert_received :loaded
      assert_received :loaded
    end
  end
end

defmodule ImageVision.ModelRegistry do
  @moduledoc """
  Keeps loaded models in memory so each is loaded once per node.

  Loading a model (reading its weights, building an ONNX session,
  compiling a Bumblebee graph) takes from a fraction of a second to
  many seconds. Every task module keeps the models it has loaded here,
  keyed by module, repository and file, so only the first call pays
  that cost.

  The models live in an ETS table owned by this process. Reads go
  straight to the table and never wait on the process; a model is
  loaded in the calling process on its first use and stored with
  `:ets.insert_new/2`, so when two first calls race the first stored
  model wins and both callers get it.

  ### Supervision

  The `:image_vision` application starts the registry under its own
  supervisor, so nothing needs configuring.

  To own the process yourself, set the dependency to `runtime: false`
  so the `:image_vision` application is not started, and add the
  registry to your own supervision tree:

      # mix.exs
      {:image_vision, "~> 0.5", runtime: false}

      # application.ex
      children = [
        ImageVision.ModelRegistry
      ]

  When the registry is not running, models are loaded on every call
  and a warning is logged.

  """

  use GenServer

  require Logger

  @table __MODULE__

  @doc """
  Starts the registry and creates its ETS table.

  ### Arguments

  * `options` is a keyword list of options. None are defined; it
    exists so the registry can be listed in a supervision tree as
    `ImageVision.ModelRegistry` or `{ImageVision.ModelRegistry, []}`.

  ### Returns

  * `{:ok, pid}`, or

  * `{:error, {:already_started, pid}}` if the registry is already
    running.

  """
  @spec start_link(Keyword.t()) :: GenServer.on_start()
  def start_link(options \\ []) do
    GenServer.start_link(__MODULE__, options, name: __MODULE__)
  end

  @doc """
  Returns the model stored under `key`, loading and storing it first if
  it is not yet stored.

  ### Arguments

  * `key` is any term that identifies the model, typically
    `{module, repository, file}`.

  * `loader` is a zero-arity function that loads the model. It runs in
    the calling process, and only when `key` is not yet stored.

  ### Returns

  * The stored model, or the value `loader` returns when the model was
    not yet stored.

  ### Example

      iex> ImageVision.ModelRegistry.fetch({:doc_example, 1}, fn -> :model end)
      :model

  """
  @spec fetch(term(), (-> model)) :: model when model: term()
  def fetch(key, loader) when is_function(loader, 0) do
    if :ets.whereis(@table) == :undefined do
      Logger.warning(
        "ImageVision.ModelRegistry is not running, so models are loaded on " <>
          "every call. Start the :image_vision application or add " <>
          "ImageVision.ModelRegistry to your supervision tree."
      )

      loader.()
    else
      fetch_from_table(key, loader)
    end
  end

  defp fetch_from_table(key, loader) do
    case :ets.lookup(@table, key) do
      [{^key, model}] -> model
      [] -> store(key, loader.())
    end
  end

  defp store(key, model) do
    if :ets.insert_new(@table, {key, model}) do
      model
    else
      [{^key, stored}] = :ets.lookup(@table, key)
      stored
    end
  end

  @impl GenServer
  def init(_options) do
    table = :ets.new(@table, [:named_table, :public, :set, read_concurrency: true])
    {:ok, table}
  end
end

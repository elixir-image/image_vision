if ImageVision.bumblebee_configured?() do
  defmodule ImageVision.Serving do
    @moduledoc false

    # `Nx.Serving.batched_run/2` exits when the serving it is given is
    # running nowhere, or stops during the call, and raises when the
    # name belongs to a process that is not a serving. It offers no
    # function that returns a tagged tuple, so this module is the
    # boundary that turns those into `{:error, %Image.Error{}}`.
    #
    # Nx looks for the serving itself, on this node and then on the
    # connected ones. Checking for it first would mean repeating that
    # search, and the serving could still stop before the call.

    @type server :: atom() | {:local, atom()} | {:distributed, atom()}

    # `output_key` is the key of the output map that the caller reads.
    # A serving for another task returns a map without it.
    @doc false
    @spec run(server() | term(), Nx.Tensor.t(), atom(), atom()) ::
            {:ok, map()} | {:error, Image.Error.t()}
    def run(server, tensor, output_key, operation) when is_atom(server) do
      checked_run(server, tensor, output_key, operation)
    end

    def run({location, name} = server, tensor, output_key, operation)
        when location in [:local, :distributed] and is_atom(name) do
      checked_run(server, tensor, output_key, operation)
    end

    def run(server, _tensor, _output_key, operation) do
      ImageVision.Errors.invalid_argument(
        server,
        operation,
        "a serving name (an atom), {:local, name} or {:distributed, name} for :server"
      )
    end

    defp checked_run(server, tensor, output_key, operation) do
      with {:ok, output} <- batched_run(server, tensor, operation) do
        if is_map(output) and is_map_key(output, output_key) do
          {:ok, output}
        else
          inference_failed(
            server,
            operation,
            "its output has no #{inspect(output_key)}, so it is a serving for another task"
          )
        end
      end
    end

    # The tensor goes to a serving on another node on the backend it is
    # on. EXLA reads a tensor held by another node itself, while a copy
    # on the binary backend would have that node prepare the image in
    # Elixir, which takes minutes for a photo.
    defp batched_run(server, tensor, operation) do
      {:ok, Nx.Serving.batched_run(server, tensor)}
    rescue
      exception in [ArgumentError, RuntimeError] ->
        inference_failed(server, operation, Exception.message(exception))
    catch
      :exit, {:noproc, _call} ->
        serving_not_started(server, operation)

      :exit, {reason, _call} ->
        inference_failed(server, operation, describe(reason))

      :exit, reason ->
        inference_failed(server, operation, describe(reason))
    end

    defp describe({exception, stacktrace}) when is_exception(exception) and is_list(stacktrace) do
      Exception.message(exception)
    end

    defp describe(reason) do
      inspect(reason, limit: 5)
    end

    defp serving_not_started(server, operation) do
      {:error,
       Image.Error.exception(
         reason: :serving_not_started,
         operation: operation,
         value: server,
         message:
           "The serving #{inspect(server)} is not running#{where(server)}. Start it in your " <>
             "supervision tree or enable autostart in the :image_vision configuration"
       )}
    end

    defp where({:local, _name}) do
      " on this node"
    end

    defp where(_server) do
      " on this node or a connected one"
    end

    defp inference_failed(server, operation, detail) do
      {:error,
       Image.Error.exception(
         reason: :inference_failed,
         operation: operation,
         value: server,
         message: "The serving #{inspect(server)} failed: #{detail}"
       )}
    end
  end
end

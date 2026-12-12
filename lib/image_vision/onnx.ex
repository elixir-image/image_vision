if ImageVision.ortex_configured?() do
  defmodule ImageVision.Onnx do
    @moduledoc false

    # `Ortex.load/3` and `Ortex.run/2` raise a `RuntimeError` carrying
    # the ONNX Runtime message on any failure and offer no function that
    # returns a tagged tuple, so this module is the boundary that turns
    # those raises into `{:error, %Image.Error{}}`. `ImageVision.Serving`
    # does the same for the Bumblebee servings.

    # Ortex defines no type for its model struct.
    @type model :: %Ortex.Model{}

    @doc false
    @spec load(Path.t()) :: {:ok, model()} | {:error, Image.Error.t()}
    def load(path) do
      {:ok, Ortex.load(path)}
    rescue
      exception in RuntimeError ->
        {:error,
         Image.Error.exception(
           reason: :model_load_failed,
           operation: :load_model,
           path: path,
           message: "Cannot load the ONNX model at #{path}: #{Exception.message(exception)}"
         )}
    end

    # `shapes` lists the shape of each output the caller reads, with
    # `nil` for a dimension of any size. A model for another task
    # returns other outputs.
    @doc false
    @spec run(model(), Nx.Tensor.t() | tuple(), [tuple()]) ::
            {:ok, tuple()} | {:error, Image.Error.t()}
    def run(model, inputs, shapes) do
      with {:ok, outputs} <- run_model(model, inputs) do
        output_shapes =
          outputs
          |> Tuple.to_list()
          |> Enum.map(&Nx.shape/1)

        if shapes_match?(output_shapes, shapes) do
          {:ok, outputs}
        else
          inference_failed(
            "the model returned #{inspect(output_shapes)} where #{inspect(shapes)} was " <>
              "expected, so it is a model for another task"
          )
        end
      end
    end

    defp run_model(model, inputs) do
      {:ok, Ortex.run(model, inputs)}
    rescue
      exception in RuntimeError ->
        inference_failed(Exception.message(exception))
    end

    defp inference_failed(detail) do
      {:error,
       Image.Error.exception(
         reason: :inference_failed,
         operation: :run_model,
         message: "ONNX inference failed: #{detail}"
       )}
    end

    defp shapes_match?([], []) do
      true
    end

    defp shapes_match?([output | outputs], [expected | rest]) do
      shape_match?(Tuple.to_list(output), Tuple.to_list(expected)) and
        shapes_match?(outputs, rest)
    end

    defp shapes_match?(_outputs, _expected) do
      false
    end

    defp shape_match?([], []) do
      true
    end

    defp shape_match?([_size | sizes], [nil | rest]) do
      shape_match?(sizes, rest)
    end

    defp shape_match?([size | sizes], [size | rest]) do
      shape_match?(sizes, rest)
    end

    defp shape_match?(_sizes, _expected) do
      false
    end

    @doc false
    @spec load_cached(module(), String.t(), String.t()) ::
            {:ok, model()} | {:error, Image.Error.t()}
    def load_cached(module, repo, model_file) do
      ImageVision.ModelRegistry.fetch({module, repo, model_file}, fn ->
        with {:ok, path} <- ImageVision.ModelCache.fetch(repo, model_file) do
          load(path)
        end
      end)
    end
  end
end

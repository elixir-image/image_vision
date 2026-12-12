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

    @doc false
    @spec run(model(), Nx.Tensor.t() | tuple()) ::
            {:ok, tuple()} | {:error, Image.Error.t()}
    def run(model, inputs) do
      {:ok, Ortex.run(model, inputs)}
    rescue
      exception in RuntimeError ->
        {:error,
         Image.Error.exception(
           reason: :inference_failed,
           operation: :run_model,
           message: "ONNX inference failed: #{Exception.message(exception)}"
         )}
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

if ImageVision.bumblebee_configured?() do
  defmodule ImageVision.BumblebeeModel do
    @moduledoc false

    # Bumblebee returns `{:error, reason}` for a repository it cannot
    # reach, and raises for most of what it finds in one: a part that is
    # missing, a model of the wrong type, a file it cannot parse, or a
    # cache directory it cannot write. The exception depends on the
    # repository and it offers no function that returns a tagged tuple,
    # so this module is the boundary that turns any of them into
    # `{:error, %Image.Error{}}`. `ImageVision.Onnx` does the same for
    # the ONNX models.

    # `loader` is one of the `Bumblebee.load_*/2` functions.
    @doc false
    @spec load(function(), tuple(), Keyword.t()) ::
            {:ok, term()} | {:error, Image.Error.t()}
    def load(loader, repository, options) do
      case loader.(repository, options) do
        {:ok, loaded} -> {:ok, loaded}
        {:error, reason} -> load_error(repository, describe(reason))
      end
    rescue
      exception ->
        load_error(repository, Exception.message(exception))
    end

    # `builder` calls the `Bumblebee.Vision` function that makes a
    # serving from the loaded parts.
    @doc false
    @spec serving((-> Nx.Serving.t()), tuple()) ::
            {:ok, Nx.Serving.t()} | {:error, Image.Error.t()}
    def serving(builder, repository) do
      {:ok, builder.()}
    rescue
      exception ->
        load_error(repository, Exception.message(exception))
    end

    @doc false
    @spec load_error(tuple(), String.t()) :: {:error, Image.Error.t()}
    def load_error(repository, detail) do
      {:error,
       Image.Error.exception(
         reason: :model_load_failed,
         operation: :load_model,
         value: repository,
         message: "Cannot load the model #{inspect(repository)}: #{detail}"
       )}
    end

    defp describe(reason) when is_binary(reason) do
      reason
    end

    defp describe(reason) do
      inspect(reason)
    end
  end
end

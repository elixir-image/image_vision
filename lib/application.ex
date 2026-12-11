defmodule ImageVision.Application do
  @moduledoc false

  use Application

  @doc false
  def start(_type, _args) do
    Supervisor.start_link(
      [ImageVision.ModelRegistry | children(Code.ensure_loaded?(Bumblebee))],
      strategy: :one_for_one,
      name: ImageVision.Supervisor
    )
  end

  # `ImageVision.ModelRegistry` always runs: every task keeps its
  # loaded models there. When Bumblebee is available, the servings are
  # also wired into the supervision tree according to their
  # `autostart:` config in `:image_vision`.
  if ImageVision.bumblebee_configured?() do
    @services [
      {{Image.Classification, :classifier, []}, false},
      {{Image.Classification, :embedder, []}, false},
      {{Image.Captioning, :captioner, []}, false}
    ]

    defp children(true) do
      Enum.reduce(@services, [], &maybe_start_service/2)
    end
  end

  # When Bumblebee is not available, no children are started.
  defp children(_), do: []

  if ImageVision.bumblebee_configured?() do
    require Logger

    defp maybe_start_service({{module, function, args}, start?}, acc) do
      if autostart?(function, start?) do
        start_service(module, function, args, acc)
      else
        acc
      end
    end

    defp start_service(module, function, args, acc) do
      case apply(module, function, args) do
        {:error, reason} ->
          Logger.warning("Cannot autostart #{inspect(function)}. Error: #{inspect(reason)}")
          acc

        server ->
          [server | acc]
      end
    end
  end

  @doc false
  def autostart?(service, start?) do
    :image_vision
    |> Application.get_env(service, autostart: start?)
    |> Keyword.get(:autostart)
  end
end

defmodule ImageVision.Errors do
  @moduledoc false

  # Builds the `%Image.Error{}` values the task modules return. Every
  # error image_vision returns itself has an atom `:reason`; errors from
  # `image` pass through unchanged.

  @doc false
  @spec invalid_image(term(), atom()) :: {:error, Image.Error.t()}
  def invalid_image(value, operation) do
    {:error,
     Image.Error.exception(
       reason: :invalid_argument,
       operation: operation,
       value: value,
       message: "Expected a Vix.Vips.Image.t(), got: #{inspect(value, limit: 5)}"
     )}
  end

  @doc false
  @spec invalid_argument(term(), atom(), String.t()) :: {:error, Image.Error.t()}
  def invalid_argument(value, operation, expected) do
    {:error,
     Image.Error.exception(
       reason: :invalid_argument,
       operation: operation,
       value: value,
       message: "Expected #{expected}, got: #{inspect(value, limit: 5)}"
     )}
  end

  @doc false
  @spec unwrap!({:ok, value} | {:error, Exception.t()}) :: value when value: term()
  def unwrap!({:ok, value}) do
    value
  end

  def unwrap!({:error, exception}) do
    raise exception
  end

  @doc false
  @spec map_ok(Enumerable.t(), (term() -> {:ok, value} | {:error, error})) ::
          {:ok, [value]} | {:error, error}
        when value: term(), error: term()
  def map_ok(enumerable, fun) do
    enumerable
    |> Enum.reduce_while({:ok, []}, &map_ok_step(&1, &2, fun))
    |> reverse_ok()
  end

  defp map_ok_step(element, {:ok, acc}, fun) do
    case fun.(element) do
      {:ok, value} -> {:cont, {:ok, [value | acc]}}
      {:error, _reason} = error -> {:halt, error}
    end
  end

  defp reverse_ok({:ok, list}) do
    {:ok, Enum.reverse(list)}
  end

  defp reverse_ok(error) do
    error
  end

  @doc false
  @spec wrap_model_load({:ok, value} | {:error, term()}, term()) ::
          {:ok, value} | {:error, Image.Error.t()}
        when value: term()
  def wrap_model_load({:ok, _value} = result, _repo) do
    result
  end

  def wrap_model_load({:error, reason}, repo) do
    detail =
      if is_binary(reason) do
        reason
      else
        inspect(reason)
      end

    {:error,
     Image.Error.exception(
       reason: :model_load_failed,
       operation: :load_model,
       value: repo,
       message: "Cannot load the model #{inspect(repo)}: #{detail}"
     )}
  end
end

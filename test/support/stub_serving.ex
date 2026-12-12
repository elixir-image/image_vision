defmodule ImageVision.StubServing do
  @moduledoc false

  # A serving that returns a fixed output in the shape of a Bumblebee
  # one, without a model. It computes on the image it is given, so a
  # tensor that cannot be read on the serving's node fails.

  def child_spec(options) do
    name = Keyword.fetch!(options, :name)
    output = Keyword.get(options, :output)
    compute = Keyword.get(options, :compute, &Nx.negate/1)

    serving =
      fn defn_options -> Nx.Defn.jit(compute, defn_options) end
      |> Nx.Serving.new(compiler: Nx.Defn.Evaluator)
      |> Nx.Serving.client_preprocessing(&preprocess/1)
      |> Nx.Serving.client_postprocessing(fn {_output, _metadata}, _info -> output end)

    Supervisor.child_spec({Nx.Serving, serving: serving, name: name, batch_timeout: 10}, id: name)
  end

  # For starting servings from another node: the caller of an `:erpc`
  # goes away, so the supervisor is not left linked to it.
  def start_unlinked(children) do
    {:ok, supervisor} = Supervisor.start_link(children, strategy: :one_for_one)
    Process.unlink(supervisor)
    {:ok, supervisor}
  end

  defp preprocess(tensor) do
    sum =
      tensor
      |> Nx.sum()
      |> Nx.backend_transfer(Nx.BinaryBackend)

    {Nx.Batch.stack([sum]), :ok}
  end
end

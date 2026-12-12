defmodule ImageVision.ServingTest do
  # Starts distribution on this node, so it does not run with others.
  use ExUnit.Case, async: false

  alias ImageVision.StubServing

  @predictions %{predictions: [%{label: "stub dog", score: 0.9}]}
  @caption %{results: [%{text: "a stub dog"}]}

  setup do
    %{image: Image.new!(8, 8, color: [200, 30, 30])}
  end

  describe "a serving on this node" do
    setup do
      start_supervised!({StubServing, name: :stub_here, output: @predictions})
      :ok
    end

    test "is found by name, {:local, name} and {:distributed, name}", %{image: image} do
      for server <- [:stub_here, {:local, :stub_here}, {:distributed, :stub_here}] do
        assert Image.Classification.classify(image, server: server) == {:ok, @predictions}
        assert Image.Classification.labels(image, server: server) == {:ok, ["stub dog"]}
      end
    end

    test "for another task is :inference_failed", %{image: image} do
      assert {:error, %Image.Error{reason: :inference_failed, message: message}} =
               Image.Classification.embed(image, server: :stub_here)

      assert message =~ ":embedding"

      assert {:error, %Image.Error{reason: :inference_failed}} =
               Image.Captioning.caption(image, server: :stub_here)
    end
  end

  describe "a serving that crashes during the call" do
    @describetag :capture_log

    test "is :inference_failed", %{image: image} do
      crash = fn _tensor -> raise "out of memory" end
      start_supervised!({StubServing, name: :stub_crashing, compute: crash})

      assert {:error, %Image.Error{reason: :inference_failed, message: message}} =
               Image.Classification.classify(image, server: :stub_crashing)

      assert message =~ "out of memory"
    end
  end

  describe "a serving on another node" do
    setup do
      %{peer: start_peer!()}
    end

    test "is called by every function", %{image: image, peer: peer} do
      embedding = Nx.tensor([1.0, 2.0], backend: Nx.BinaryBackend)

      start_on_peer!(peer, [
        {StubServing, name: :stub_classifier, output: @predictions},
        {StubServing, name: :stub_embedder, output: %{embedding: embedding}},
        {StubServing, name: :stub_captioner, output: @caption}
      ])

      for location <- [&Function.identity/1, &{:distributed, &1}] do
        classifier = location.(:stub_classifier)
        assert Image.Classification.classify(image, server: classifier) == {:ok, @predictions}
        assert Image.Classification.labels(image, server: classifier) == {:ok, ["stub dog"]}

        assert Image.Classification.embed(image, server: location.(:stub_embedder)) ==
                 {:ok, embedding}

        assert Image.Captioning.caption(image, server: location.(:stub_captioner)) ==
                 {:ok, "a stub dog"}

        assert Image.Classification.classify(image,
                 server: classifier,
                 backend: Nx.BinaryBackend
               ) == {:ok, @predictions}
      end
    end

    test "is not found by {:local, name}", %{image: image, peer: peer} do
      start_on_peer!(peer, [{StubServing, name: :stub_elsewhere, output: @predictions}])

      assert {:error, %Image.Error{reason: :serving_not_started}} =
               Image.Classification.classify(image, server: {:local, :stub_elsewhere})
    end
  end

  describe "no serving" do
    test "running anywhere is :serving_not_started", %{image: image} do
      for server <- [:no_such_serving, {:local, :none_here}, {:distributed, :none_anywhere}, nil] do
        for call <- [
              &Image.Classification.classify/2,
              &Image.Classification.labels/2,
              &Image.Classification.embed/2,
              &Image.Captioning.caption/2
            ] do
          assert {:error, %Image.Error{reason: :serving_not_started, value: ^server}} =
                   call.(image, server: server)
        end
      end
    end

    test "but another process under the name is :inference_failed", %{image: image} do
      start_supervised!({Agent, fn -> Process.register(self(), :not_a_serving) end})

      assert {:error, %Image.Error{reason: :inference_failed}} =
               Image.Classification.classify(image, server: :not_a_serving)
    end

    test "given as something other than a name is :invalid_argument", %{image: image} do
      for server <- ["server", {:remote, :name}, {:local, "name"}, self()] do
        assert {:error, %Image.Error{reason: :invalid_argument, value: ^server}} =
                 Image.Classification.classify(image, server: server)
      end
    end
  end

  # A peer needs this node to be distributed, which needs epmd.
  defp start_peer! do
    unless Node.alive?() do
      {_output, 0} = System.cmd("epmd", ["-daemon"])
      unique = System.unique_integer([:positive])
      {:ok, _pid} = Node.start(:"image_vision_test_#{unique}@127.0.0.1", :longnames)
      on_exit(fn -> Node.stop() end)
    end

    code_paths = Enum.flat_map(:code.get_path(), &[~c"-pa", &1])

    {:ok, _pid, peer} =
      :peer.start_link(%{
        name: :peer.random_name(),
        host: ~c"127.0.0.1",
        args: code_paths
      })

    {:ok, _started} = :erpc.call(peer, Application, :ensure_all_started, [:exla])
    peer
  end

  # `:pg` tells this node about a serving on the peer asynchronously.
  defp start_on_peer!(peer, servings) do
    {:ok, _supervisor} = :erpc.call(peer, StubServing, :start_unlinked, [servings])

    for {_module, options} <- servings do
      wait_for_serving(options[:name], 100)
    end
  end

  defp wait_for_serving(name, 0) do
    flunk("the serving #{inspect(name)} did not appear on this node")
  end

  defp wait_for_serving(name, attempts) do
    if Enum.empty?(:pg.get_members(Nx.Serving.PG, name)) do
      Process.sleep(50)
      wait_for_serving(name, attempts - 1)
    end
  end
end

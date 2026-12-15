# Runs every Ortex-backed task in a consumer that has Ortex but not
# EXLA, as a host that only uses the ONNX models would. Run from the
# consumer built by optional_deps.sh, with the image_vision checkout as
# the first argument:
#
#     mix run path/to/ortex_without_exla.exs path/to/image_vision
#
# Exits non-zero if EXLA is loaded or any task does not return its
# expected result.

defmodule OrtexWithoutExla do
  def run([root]) do
    images = Path.join(root, "test/support/images")
    puppy = Image.open!(Path.join(images, "puppy.webp"))
    face = Image.open!(Path.join(images, "Kip_small.jpg"))

    checks = [
      {"EXLA is absent", fn -> not Code.ensure_loaded?(EXLA) end},
      {"Image.FaceDetection.detect/2",
       fn -> match?({:ok, [_ | _]}, Image.FaceDetection.detect(face)) end},
      {"Image.Detection.detect/2", fn -> detects_dog?(puppy) end},
      {"Image.Segmentation.segment/2",
       fn -> match?({:ok, %{mask: _}}, Image.Segmentation.segment(puppy)) end},
      {"Image.Segmentation.segment_panoptic/2",
       fn -> match?({:ok, [_ | _]}, Image.Segmentation.segment_panoptic(puppy)) end},
      {"Image.Background.remove/2",
       fn -> match?({:ok, %Vix.Vips.Image{}}, Image.Background.remove(puppy)) end}
    ]

    results = Enum.map(checks, &check/1)

    if Enum.all?(results) do
      System.halt(0)
    else
      System.halt(1)
    end
  end

  def run(_arguments) do
    IO.puts(:stderr, "usage: mix run ortex_without_exla.exs path/to/image_vision")
    System.halt(2)
  end

  defp check({name, function}) do
    {microseconds, passed} = :timer.tc(function)
    milliseconds = div(microseconds, 1000)

    if passed do
      IO.puts("ok     #{name} (#{milliseconds} ms)")
    else
      IO.puts("::error::failed #{name} (#{milliseconds} ms)")
    end

    passed
  end

  defp detects_dog?(image) do
    case Image.Detection.detect(image) do
      {:ok, detections} -> Enum.any?(detections, &(&1.label == "dog"))
      {:error, _error} -> false
    end
  end
end

OrtexWithoutExla.run(System.argv())

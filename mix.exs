defmodule ImageVision.MixProject do
  use Mix.Project

  @version "0.7.0"
  @app_name "image_vision"

  def project do
    [
      app: String.to_atom(@app_name),
      version: @version,
      elixir: "~> 1.17",
      deps: deps(),
      elixirc_paths: elixirc_paths(Mix.env()),
      source_url: "https://github.com/elixir-image/image_vision",
      docs: docs(),
      build_embedded: Mix.env() == :prod,
      start_permanent: Mix.env() == :prod,
      description: description(),
      package: package(),
      aliases: aliases(),
      dialyzer: [
        ignore_warnings: ".dialyzer_ignore_warnings",
        plt_add_apps: ~w(mix nx ortex bumblebee)a
      ],
      compilers: Mix.compilers()
    ]
  end

  defp description do
    """
    Simple image classification, embedding, object detection,
    segmentation, background removal, captioning, and zero-shot
    classification for the `image` library. Powered by Bumblebee and
    Ortex with strong, permissively-licensed defaults — no ML
    expertise required.
    """
  end

  def application do
    [
      mod: {ImageVision.Application, []},
      extra_applications: [:logger, :inets, :crypto]
    ]
  end

  defp deps do
    [
      # The core image-processing library.
      {:image, "~> 1.1"},

      # Used to download ONNX model weights on first call.
      {:req, "~> 0.5"},

      # --- ML deps ---
      #
      # Segmentation and detection run ONNX models via Ortex.
      {:ortex, "~> 0.1", optional: true},
      #
      # Classification and embedding use Bumblebee servings.
      {:bumblebee, "~> 0.7", optional: true},
      #
      # Nx is required for inference.
      {:nx, "~> 0.12"},
      #
      # EXLA compiles the Bumblebee models and is the fast Nx backend.
      # Optional, since building it compiles C++ for many minutes and
      # the Ortex-backed modules do not need it. Hosts add it themselves.
      {:exla, "~> 0.12", optional: true},
      #
      # ImageNet normalisation in the Ortex-backed modules
      # (Image.Segmentation, Image.Background). Bumblebee also depends
      # on it, but those modules must work without Bumblebee.
      {:nx_image, "~> 0.1"},
      #
      # EXLA 0.13.x requires `fine ~> 0.1`, which resolves to fine 0.2.0
      # and fails to compile. Ortex holds Nx below 1.0, so EXLA 1.x
      # (which supports fine 0.2) is out of reach. Required even though
      # EXLA is optional: Mix ignores an optional dependency's requirement
      # when another dependency brings it in, so only this keeps a host
      # that adds EXLA on fine 0.1. fine is C++ headers and one module, so
      # it costs other hosts nothing. Remove this cap once Ortex allows
      # Nx 1.x and the EXLA requirement moves to `~> 1.1`.
      {:fine, "~> 0.1.6", runtime: false},

      # --- Tooling ---
      {:ex_doc, "~> 0.18", only: [:release, :dev, :docs]},
      {:dialyxir, "~> 1.4", only: [:dev, :test], runtime: false},
      {:credo, "~> 1.7", only: [:dev, :test], runtime: false}
    ] ++ maybe_json_polyfill()
  end

  # json_polyfill (the EEP 68 :json module for OTP 26) is for this
  # project's own builds only; OTP 26 consumers add it themselves (see
  # README), as for Image, Color and Localize. `only:` dependencies never
  # enter the hex package, so the machine that publishes does not matter.
  # Unscoped, a project using image_vision as a path or git dependency on
  # OTP 26 fails with "Unknown dependency json_polyfill": this file is
  # read again once the polyfill is loaded, and the condition then drops it.
  defp maybe_json_polyfill do
    if Code.ensure_loaded?(:json) do
      []
    else
      [{:json_polyfill, "~> 0.2 or ~> 1.0", only: [:dev, :test]}]
    end
  end

  defp package do
    [
      maintainers: ["Kip Cole"],
      licenses: ["Apache-2.0"],
      links: links(),
      files: [
        "lib",
        "guides",
        "logo.jpg",
        "mix.exs",
        "README*",
        "CHANGELOG*",
        "LICENSE*"
      ]
    ]
  end

  def links do
    %{
      "GitHub" => "https://github.com/elixir-image/image_vision",
      "Readme" => "https://github.com/elixir-image/image_vision/blob/v#{@version}/README.md",
      "Changelog" =>
        "https://github.com/elixir-image/image_vision/blob/v#{@version}/CHANGELOG.md",
      "image" => "https://hex.pm/packages/image",
      "libvips" => "https://www.libvips.org"
    }
  end

  def docs do
    [
      source_ref: "v#{@version}",
      main: "readme",
      logo: "logo.jpg",
      extra_section: "Guides",
      extras: extras(),
      groups_for_extras: groups_for_extras(),
      groups_for_modules: groups_for_modules(),
      formatters: ["html", "markdown"],
      skip_undefined_reference_warnings_on: ["changelog", "CHANGELOG.md"]
    ]
  end

  defp groups_for_modules do
    [
      "Vision tasks": [
        Image.Classification,
        Image.Detection,
        Image.FaceDetection,
        Image.Segmentation,
        Image.Background,
        Image.Captioning,
        Image.ZeroShot
      ],
      "Model management": [
        ImageVision.ModelCache,
        ImageVision.ModelRegistry
      ]
    ]
  end

  defp groups_for_extras do
    [
      Guides: ~r"guides/.*"
    ]
  end

  defp extras do
    Enum.filter(
      [
        "README.md",
        "LICENSE.md",
        "CHANGELOG.md",
        "guides/overview.md",
        "guides/classification.md",
        "guides/segmentation.md",
        "guides/detection.md",
        "guides/face_detection.md",
        "guides/background.md",
        "guides/captioning.md",
        "guides/zero_shot.md"
      ],
      &File.exists?/1
    )
  end

  def aliases do
    []
  end

  defp elixirc_paths(:test), do: ["lib", "test"]
  defp elixirc_paths(_), do: ["lib"]
end

#!/usr/bin/env bash
# Builds image_vision as a path dependency of a generated consumer that
# declares Ortex, Bumblebee or neither, as a real consumer would. Fails
# if image_vision compiles with a warning, or without exactly the task
# modules that runtime enables.
#
# image_vision's own build has both runtimes, so it cannot see a module
# that breaks with only one of them, or a dependency that only Bumblebee
# brings in (nx_image was one). A dependency's warnings never fail its
# consumer's build, so this script checks the compile output instead.
#
# None of the consumers has EXLA, which image_vision declares optional.
# The ortex consumer also runs every Ortex-backed task (see
# ortex_without_exla.exs), so it needs the models or network access.
#
# Usage: .github/scripts/optional_deps.sh none|ortex|bumblebee
set -euo pipefail

variant="${1:?usage: optional_deps.sh none|ortex|bumblebee}"
root="$(cd "$(dirname "$0")/../.." && pwd)"

case "$variant" in
  none)
    deps=''
    expected=''
    ;;
  ortex)
    deps='{:ortex, "~> 0.1"},'
    expected='Image.Background Image.Detection Image.FaceDetection Image.Segmentation'
    ;;
  bumblebee)
    deps='{:bumblebee, "~> 0.7"},'
    expected='Image.Captioning Image.Classification Image.ZeroShot'
    ;;
  *)
    echo "unknown variant: ${variant}" >&2
    exit 2
    ;;
esac

consumer="$(mktemp -d)"
mkdir -p "${consumer}/lib"

cat > "${consumer}/mix.exs" <<EOF
defmodule Consumer.MixProject do
  use Mix.Project

  def project do
    [app: :consumer, version: "0.1.0", deps: deps()]
  end

  defp deps do
    [
      ${deps}
      {:image_vision, path: "${root}"}
    ]
  end
end
EOF

echo 'defmodule Consumer do end' > "${consumer}/lib/consumer.ex"

cd "${consumer}"
export MIX_ENV=dev

mix deps.get
mix deps.compile
mix deps.compile image_vision --force 2>&1 | tee image_vision.log

status=0

if grep -q "warning:" image_vision.log; then
  echo "::error::image_vision compiles with warnings for a consumer with ${variant}"
  status=1
fi

actual="$(
  ls _build/dev/lib/image_vision/ebin |
    sed -n 's/^Elixir\.\(Image\.[A-Za-z]*\)\.beam$/\1/p' |
    sort |
    xargs
)"

if [ "${actual}" != "${expected}" ]; then
  echo "::error::for ${variant}, expected task modules [${expected}], compiled [${actual}]"
  status=1
fi

if [ -d deps/exla ] || [ -d deps/xla ]; then
  echo "::error::a consumer with ${variant} fetched EXLA, which image_vision declares optional"
  status=1
fi

if [ "${variant}" = ortex ]; then
  mix run "${root}/.github/scripts/ortex_without_exla.exs" "${root}" || status=1
fi

exit "${status}"

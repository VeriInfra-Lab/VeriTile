#!/usr/bin/env bash
# Keep the single-config-file CLI used by the proof runners. Lake ships the
# comparator, kernel replay and exporter with the project's Lean toolchain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ "$#" -eq 1 ] || { echo "Usage: $0 <tools-directory>" >&2; exit 1; }
DEST="$(realpath -m "$1")"
cd "$ROOT"
command -v bwrap >/dev/null || { echo 'Install bubblewrap to run lake comparator.' >&2; exit 1; }
prefix=$(lean --print-prefix)
"$prefix/bin/lake" help comparator >/dev/null
test -x "$prefix/bin/leanexport"
test -x "$prefix/bin/leanchecker"
mkdir -p "$DEST/bin"
launcher=$(mktemp "$DEST/bin/.comparator.XXXXXXXX")
trap 'rm -f "$launcher"' EXIT
{
  printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail' '[[ $# == 1 ]] || exit 2'
  # Bind the logged launcher hash to the installed checker and its Lean libraries.
  (cd "$prefix" && sha256sum bin/{lake,leanchecker,leanexport} lib/lean/*shared*.so) | sed 's/^/# /'
  printf 'exec %q comparator --config "$1"\n' "$prefix/bin/lake"
} > "$launcher"
chmod 0755 "$launcher"
mv -fT "$launcher" "$DEST/bin/comparator"
printf 'Using %s. Add to PATH: %s/bin\n' "$(lean --version)" "$DEST"

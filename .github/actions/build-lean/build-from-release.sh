#!/usr/bin/env bash
set -euo pipefail

# The Lean distribution includes the cache reader used by Mathlib.
if [[ $(cat lean-toolchain) != leanprover/lean4:v4.37.1 || $(uname -sm) != 'Linux x86_64' ]]; then
  echo 'The release fallback requires Lean v4.37.1 on Linux x86-64.' >&2
  exit 1
fi

retry() {
  local delay
  for delay in 0 5 15; do
    sleep "$delay"
    if "$@"; then
      return 0
    fi
  done
  return 1
}

download_release() {
  local asset=$1 digest=$2 archive=$3
  timeout 300 gh api -H 'Accept: application/octet-stream' "$asset" >"$archive" &&
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
}

release_dir=$(mktemp -d "$RUNNER_TEMP/veritile-lean.XXXXXX")
archives=$(mktemp -d "$RUNNER_TEMP/veritile-lean-archives.XXXXXX")
trap 'rm -rf -- "$archives"' EXIT

retry download_release repos/leanprover/lean4/releases/assets/896056344 \
  dd354d8f12414de3ca9c53290c70c38f4272bd6d6c9b659da24fd3438873bea1 "$archives/lean.tar.zst"
tar --zstd -xf "$archives/lean.tar.zst" --strip-components=1 -C "$release_dir"

export PATH="$release_dir/bin:$PATH"
lean --version
"$release_dir/bin/leantar" --version
retry lake exe cache get
read -r -a build_targets <<< "$VERITILE_BUILD_ARGS"
lake build "${build_targets[@]}"
printf '%s\n' "$release_dir/bin" >> "$GITHUB_PATH"

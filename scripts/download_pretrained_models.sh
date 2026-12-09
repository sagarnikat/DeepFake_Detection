#!/usr/bin/env bash
# Download the pretrained checkpoints used by the demo.
#
# The DeepfakeBench weights are CC BY-NC 4.0 (research / non-commercial).
# The EfficientNet-B7 checkpoint is the public DFDC upstream checkpoint and is
# expected to already exist in ./weights.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DFB_DIR="$ROOT/weights/deepfakebench"
mkdir -p "$DFB_DIR"

fetch() {
  local url="$1" out="$2" sha="$3"
  if [[ -f "$out" ]]; then
    echo "[skip] $out already exists"
  else
    echo "[download] $url"
    curl -L --fail --retry 3 --progress-bar -o "$out" "$url"
  fi
  local actual
  actual="$(sha256sum "$out" | awk '{print $1}')"
  if [[ "$actual" != "$sha" ]]; then
    echo "[error] checksum mismatch for $out" >&2
    echo "  expected $sha" >&2
    echo "  actual   $actual" >&2
    exit 1
  fi
  echo "[ok] $out"
}

fetch \
  "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth" \
  "$DFB_DIR/xception_best.pth" \
  "dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47"

fetch \
  "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/ucf_best.pth" \
  "$DFB_DIR/ucf_best.pth" \
  "4afa2517feeb473024e1b73049bfa61ce446eb4da14d17c864f2e2a76b3223e5"

echo
echo "DeepfakeBench checkpoints ready in $DFB_DIR"
echo "EfficientNet-B7: expected at $ROOT/weights/model_v1 (already in the repo)."
echo "Set DFDETECT_MODELS=b7,xception,ucf to enable all three."

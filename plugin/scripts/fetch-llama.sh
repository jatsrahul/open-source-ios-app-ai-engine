#!/usr/bin/env bash
# Downloads the official llama.cpp iOS xcframework (pinned release) to where OssAi.podspec expects
# it: <plugin>/ios/Frameworks/llama.xcframework. Run it before `npx cap sync ios`.
# The Swift wrapper (ios/Sources/OssAIPlugin/LlamaEngine.swift) is written against this tag's
# llama.h, so change LLAMA_TAG and LLAMA_SHA256 together and re-run the header check (CHECKS.md).
set -euo pipefail

LLAMA_TAG="b13435"
LLAMA_SHA256="40214ecb637b019a29fb546d20417989f5a239b3fdfdb4c670238024acffdcd0"
URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-xcframework.zip"

PLUGIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$PLUGIN_DIR/ios/Frameworks"
STAMP="$DEST/llama.tag"

if [ -d "$DEST/llama.xcframework" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$LLAMA_TAG" ]; then
  echo "llama.xcframework $LLAMA_TAG already present"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fsSL --retry 3 --retry-delay 5 -o "$TMP/llama.zip" "$URL"

if command -v sha256sum >/dev/null 2>&1; then
  GOT="$(sha256sum "$TMP/llama.zip" | cut -d' ' -f1)"
else
  GOT="$(shasum -a 256 "$TMP/llama.zip" | cut -d' ' -f1)"
fi
if [ "$GOT" != "$LLAMA_SHA256" ]; then
  echo "llama.cpp $LLAMA_TAG xcframework checksum mismatch: $GOT" >&2
  exit 1
fi

if command -v unzip >/dev/null 2>&1; then
  unzip -q "$TMP/llama.zip" -d "$TMP/x"
else
  # Linux check environments without unzip (macOS always has it; Python's unzip drops symlinks,
  # which only matters for the macOS slice).
  python3 -m zipfile -e "$TMP/llama.zip" "$TMP/x"
fi
SRC="$(find "$TMP/x" -maxdepth 3 -type d -name llama.xcframework | head -1)"
if [ -z "$SRC" ]; then
  echo "llama.xcframework not found in the release zip" >&2
  exit 1
fi
mkdir -p "$DEST"
rm -rf "$DEST/llama.xcframework"
mv "$SRC" "$DEST/llama.xcframework"
echo "$LLAMA_TAG" >"$STAMP"
echo "llama.xcframework $LLAMA_TAG -> $DEST"

#!/usr/bin/env bash
# Swift checks on Linux (no Xcode): run from the repo root on a Debian 12 x86_64 machine.
#  1. plugin/scripts/fetch-llama.sh downloads the pinned xcframework (checks its SHA-256);
#  2. every llama_* / LLAMA_* name the Swift uses exists in that framework's llama.h;
#  3. swiftc -parse on every Swift file;
#  4. swiftc -typecheck of all engine files against the real llama.h (FoundationModels, Vision and
#     CryptoKit parts compile out on Linux: they are only parsed);
#  5. swiftc -typecheck of the Capacitor bridge against checks/CapacitorUIKitStubs.swift, with the
#     Objective-C attributes stripped (Linux has no Objective-C runtime).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
SRC="$ROOT/plugin/ios/Sources/OssAIPlugin"
SWIFT_URL="https://download.swift.org/swift-6.2.3-release/debian12/swift-6.2.3-RELEASE/swift-6.2.3-RELEASE-debian12.tar.gz"

bash "$ROOT/plugin/scripts/fetch-llama.sh"
H="$ROOT/plugin/ios/Frameworks/llama.xcframework/ios-arm64/llama.framework/Headers"
mkdir -p "$TMP/mod/llama"
cp "$H"/*.h "$TMP/mod/llama/"
printf 'module llama {\n  header "llama.h"\n  export *\n}\n' >"$TMP/mod/llama/module.modulemap"

echo "== llama.cpp names used by the Swift, looked up in llama.h"
missing=0
while read -r name; do
  if grep -qE "\b$name\b" "$H/llama.h"; then echo "  ok  $name"; else echo "  MISSING $name"; missing=1; fi
done < <(grep -ohE '\b(llama|LLAMA)_[A-Za-z0-9_]+' "$SRC"/*.swift | sort -u)
[ "$missing" = 0 ]

echo "== Swift toolchain"
mkdir -p "$TMP/sw"
curl -fsSL "$SWIFT_URL" | tar xz -C "$TMP/sw" --strip-components=1 --wildcards \
  '*/usr/bin/swift-frontend' '*/usr/bin/swift-driver' '*/usr/bin/swiftc' '*/usr/lib/swift/*' '*/usr/lib/clang/*' '*/usr/lib/lib*'
# Debian packages the minimal container lacks: ncurses for the driver, libc/libstdc++ headers for Clang.
curl -fsSL -o "$TMP/Packages.xz" https://deb.debian.org/debian/dists/bookworm/main/binary-amd64/Packages.xz
for p in libncurses6 libc6-dev linux-libc-dev libgcc-12-dev libstdc++-12-dev; do
  f="$(python3 -c "import lzma,sys; sys.stdout.buffer.write(lzma.open(sys.argv[1]).read())" "$TMP/Packages.xz" \
    | awk -v p="$p" '$1=="Package:"{x=($2==p)} x&&$1=="Filename:"{print $2; exit}')"
  curl -fsSL -o "$TMP/$p.deb" "https://deb.debian.org/debian/$f"
  if [ "$p" = libncurses6 ]; then
    dpkg-deb -x "$TMP/$p.deb" "$TMP/ncurses"   # a runtime library: kept aside, used via LD_LIBRARY_PATH
  else
    dpkg-deb -x "$TMP/$p.deb" /                # headers only (all under /usr)
  fi
done
export LD_LIBRARY_PATH="$TMP/ncurses/lib/x86_64-linux-gnu:$TMP/ncurses/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
SWIFTC="$TMP/sw/usr/bin/swiftc"
"$SWIFTC" --version

echo "== swiftc -parse"
for f in "$SRC"/*.swift "$ROOT"/app/ios/App/App/*.swift; do
  "$SWIFTC" -parse "$f" && echo "  parse ok  ${f#"$ROOT"/}"
done

echo "== swiftc -typecheck: engine files against llama.h"
"$SWIFTC" -typecheck -I "$TMP/mod/llama" \
  "$SRC/LlamaEngine.swift" "$SRC/SharedStore.swift" "$SRC/AppleEngine.swift" "$SRC/ModelDownloader.swift" \
  "$SRC/DeviceInfo.swift" "$SRC/TextReader.swift"
echo "  typecheck ok"

echo "== swiftc -typecheck: Capacitor bridge against stubs"
sed -e '/^import UIKit$/d' -e '/^import Capacitor$/d' -e 's/^@objc(OssAIPlugin)$//' -e 's/@objc //' \
  -e 's/#selector(releaseModel)/"releaseModel"/' "$SRC/OssAIPlugin.swift" >"$TMP/OssAIPlugin.linux.swift"
"$SWIFTC" -typecheck -I "$TMP/mod/llama" "$TMP/OssAIPlugin.linux.swift" "$ROOT/checks/CapacitorUIKitStubs.swift" \
  "$SRC/LlamaEngine.swift" "$SRC/SharedStore.swift" "$SRC/AppleEngine.swift" "$SRC/ModelDownloader.swift" \
  "$SRC/DeviceInfo.swift" "$SRC/TextReader.swift"
echo "  typecheck ok"
rm -rf "$TMP"

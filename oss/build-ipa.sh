#!/usr/bin/env bash
# Builds the unsigned AI Engine iPhone app (.ipa) for the Open Source App Store. macOS with Xcode only.
#
#   oss/build-ipa.sh            -> oss/dist/ai-engine-<version>.ipa
#
# SideStore / LiveContainer sign it on the phone with the user's own Apple ID, so no Apple
# certificate is needed here. Only the App target is built (CODE_SIGNING_ALLOWED=NO).
# On a failure only the compiler's error lines are printed (file:line: error: ...), never a log.
# Writes IPA, VERSION and SLUG to $GITHUB_ENV for the hub's "Build and publish app" workflow.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLUG="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['slug'])" "$ROOT/oss/app.json")"
VERSION="$(node -p "require(process.argv[1]).version" "$ROOT/app/package.json")"
OUT="$ROOT/oss/dist"
mkdir -p "$OUT"

# llama.cpp runtime for the shared plugin (pinned release, checksum-verified).
bash "$ROOT/plugin/scripts/fetch-llama.sh"

cd "$ROOT/app"
npm ci --no-audit --no-fund
npx vite build >"$OUT/web-build.log" 2>&1 || { grep -iE "error" "$OUT/web-build.log" | tail -40; exit 1; }

# cap sync runs pod install, which clones some pods from GitHub; a dropped connection is not a
# broken build, so it gets two more tries.
for i in 1 2 3; do
  if npx cap sync ios >"$OUT/cap-sync.log" 2>&1; then break; fi
  if [ "$i" = 3 ]; then
    grep -E "error|Error|\[!\]" "$OUT/cap-sync.log" | tail -40
    exit 1
  fi
  echo "cap sync attempt $i failed, retrying in 30s"
  sleep 30
done
echo "web build + cap sync OK"

cd "$ROOT/app/ios/App"
mkdir -p build
set +e
xcodebuild -workspace App.xcworkspace -scheme App -configuration Release \
  -destination 'generic/platform=iOS' -archivePath build/App.xcarchive \
  MARKETING_VERSION="$VERSION" CURRENT_PROJECT_VERSION="$VERSION" \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" CODE_SIGN_ENTITLEMENTS="" \
  archive >build/archive.log 2>&1
rc=$?
set -e
if [ $rc -ne 0 ] || [ ! -d build/App.xcarchive/Products/Applications/App.app ]; then
  echo "xcodebuild failed ($rc). Compiler errors:"
  grep -E "error:|\*\* ARCHIVE FAILED" build/archive.log | sed -E "s#^$ROOT/##" | sort -u | head -60
  # A linker failure only says "linker command failed": show what ld itself reported.
  if grep -q "linker command failed" build/archive.log; then
    echo "Linker messages:"
    grep -E "^ld: |^Undefined symbol|^  \"|referenced from|symbol\(s\) not found|not found for architecture|warning: Could not find|framework .* not found|library .* not found" build/archive.log \
      | sed -E "s#^$ROOT/##" | awk '!seen[$0]++' | head -60
  fi
  exit 1
fi
echo "archive OK"

STAGE="$(mktemp -d)"
mkdir -p "$STAGE/Payload"
cp -R build/App.xcarchive/Products/Applications/App.app "$STAGE/Payload/"
(cd "$STAGE" && zip -qry "$OUT/$SLUG-$VERSION.ipa" Payload)
rm -rf "$STAGE"
ls -la "$OUT/$SLUG-$VERSION.ipa"
{
  echo "IPA=$OUT/$SLUG-$VERSION.ipa"
  echo "VERSION=$VERSION"
  echo "SLUG=$SLUG"
} >>"${GITHUB_ENV:-/dev/null}"

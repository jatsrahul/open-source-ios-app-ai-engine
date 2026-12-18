#!/usr/bin/env bash
# JS checks (Node 22, any OS): install from the lockfile, unit tests (engine logic, plugin web
# fallback, models.json, the shared core's own tests), production web build, then `cap sync ios`
# (pod install is skipped off macOS) and check that the plugin is wired into the iOS project.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/app"
node --version
npm ci --no-audit --no-fund
npx vitest run
npx vite build
npx cap sync ios
grep -q "pod 'OssAi', :path => '../../../plugin'" ios/App/Podfile
python3 - <<'PY'
import json
c = json.load(open("ios/App/App/capacitor.config.json"))
assert "OssAIPlugin" in c["packageClassList"], c
assert c["appId"] == "io.github.jatsrahul.oss.aiengine" and c["appName"] == "AI Engine", c
print("cap sync: packageClassList", c["packageClassList"])
PY
grep -q "<string>ossaiengine</string>" ios/App/App/Info.plist
grep -q "<key>OSSAIManager</key>" ios/App/App/Info.plist
echo "Podfile, URL scheme and OSSAIManager flag present"

#!/usr/bin/env bash
# Runs ShellCheck on every shell script, and actionlint (which also runs ShellCheck on each `run:`
# block) on the workflow. Linux x86_64; downloads pinned releases of both tools.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
curl -fsSL -o "$TMP/sc.tar.xz" https://github.com/koalaman/shellcheck/releases/download/v0.10.0/shellcheck-v0.10.0.linux.x86_64.tar.xz
python3 -c "import lzma,tarfile,sys; tarfile.open(fileobj=lzma.open(sys.argv[1])).extractall(sys.argv[2])" "$TMP/sc.tar.xz" "$TMP"
curl -fsSL https://github.com/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz | tar xz -C "$TMP" actionlint
export PATH="$TMP/shellcheck-v0.10.0:$TMP:$PATH"
shellcheck --version | sed -n 2p
actionlint --version | head -1
fail=0
echo "== shellcheck"
cd "$ROOT"
for f in plugin/scripts/fetch-llama.sh oss/build-ipa.sh checks/*.sh; do
  if shellcheck -x "$f"; then echo "  ok  $f"; else fail=1; fi
done
echo "== actionlint (with shellcheck on run: blocks)"
if actionlint -no-color .github/workflows/train-model.yml; then echo "  ok  .github/workflows/train-model.yml"; else fail=1; fi
rm -rf "$TMP"
exit "$fail"

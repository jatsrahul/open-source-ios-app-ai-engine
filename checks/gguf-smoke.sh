#!/usr/bin/env bash
# GGUF tooling smoke (Linux x86_64 without a C compiler): convert the base model to f16 with the
# pinned llama.cpp, quantise it to Q4_K_M with that release's prebuilt llama-quantize, and run
# training/eval.py (smoke mode and a 3-example evaluation) through a small llama-simple-compatible
# wrapper around the prebuilt llama-completion. The untrained base model is expected to fail the
# JSON checks; this proves the tools and the scoring run. The workflow builds llama-simple itself.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_TAG="b13435"
W="$(mktemp -d)"
T0=$(date +%s); t() { echo "[$(( $(date +%s) - T0 ))s] $*"; }
export PYTHONWARNINGS=ignore

curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_TAG.tar.gz" | tar xz -C "$W"
L="$W/llama.cpp-$LLAMA_TAG"
echo "cmake targets the workflow builds:"
grep -h "set(TARGET llama-simple)\|set(TARGET llama-quantize)" "$L/examples/simple/CMakeLists.txt" "$L/tools/quantize/CMakeLists.txt"
python3 -m venv "$W/venv"
"$W/venv/bin/pip" install --quiet uv
"$W/venv/bin/uv" pip install --quiet --python "$W/venv/bin/python" --index-strategy unsafe-best-match \
  -r "$L/requirements/requirements-convert_hf_to_gguf.txt"
PY="$W/venv/bin/python"
BASE="$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('unsloth/functiongemma-270m-it'))" 2>/dev/null)"
t "Python stack + base model"
"$PY" "$L/convert_hf_to_gguf.py" "$BASE" --outtype f16 --outfile "$W/base-f16.gguf" >"$W/conv.out" 2>&1 || { tail -5 "$W/conv.out"; exit 1; }
rm -rf ~/.cache/huggingface
t "convert_hf_to_gguf f16"

curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz" | tar xz -C "$W"
B="$W/llama-$LLAMA_TAG"
export LD_LIBRARY_PATH="$B" LLAMA_BIN="$B"
"$B/llama-quantize" "$W/base-f16.gguf" "$W/base.Q4_K_M.gguf" Q4_K_M >"$W/q.out" 2>&1 || { tail -5 "$W/q.out"; exit 1; }
grep -E "model size|quant size" "$W/q.out"
ls -la "$W/base.Q4_K_M.gguf"
rm "$W/base-f16.gguf"
t "llama-quantize Q4_K_M"

cat >"$W/simple" <<'SH'
#!/usr/bin/env bash
# llama-simple's interface (-m MODEL -n N PROMPT) on the prebuilt llama-completion.
# -f drops one trailing newline from the file, so one extra is written.
f="$(mktemp)"; printf '%s\n' "$5" >"$f"
exec "$LLAMA_BIN/llama-completion" -m "$2" -n "$4" -f "$f" --temp 0 -no-cnv --special --no-warmup -c 2048 -t 1 2>/dev/null
SH
chmod +x "$W/simple"
cd "$ROOT/training"
python3 gen_data.py --tools Fuel=fixtures/fuel.tools.json --tools Gym=fixtures/gym.tools.json --per-app 20 --out "$W/data" >/dev/null
rc=0
python3 eval.py --smoke --gguf "$W/base.Q4_K_M.gguf" --llama-simple "$W/simple" --tools-dir "$W/data/tools" || rc=$?
echo "smoke exit code $rc (1 expected for the untrained base model)"
rc=0
python3 eval.py --gguf "$W/base.Q4_K_M.gguf" --llama-simple "$W/simple" --tools-dir "$W/data/tools" --data "$W/data/eval.jsonl" \
  --limit 3 --report "$W/r.md" --json "$W/r.json" >/dev/null || rc=$?
echo "eval exit code $rc (1 = below thresholds, expected for the base model)"
sed -n '1,12p' "$W/r.md"
t "eval.py smoke + 3-example evaluation"
rm -rf "$W"

#!/usr/bin/env bash
# End-to-end training smoke (Linux x86_64, ~4 GB RAM, Python 3.12, Node optional): the workflow's
# Python stack, data from the fixture tool lists, a few LoRA steps on the real base model, merge,
# llama.cpp convert_hf_to_gguf.py to f16, and a look inside the GGUF. Proves the pipeline runs; it
# does not train a useful model (that is the workflow's job).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_TAG="b13435"
W="$(mktemp -d)"
T0=$(date +%s); t() { echo "[$(( $(date +%s) - T0 ))s] $*"; }
export PYTHONWARNINGS=ignore

curl -fsSL "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$LLAMA_TAG.tar.gz" | tar xz -C "$W"
L="$W/llama.cpp-$LLAMA_TAG"
python3 -m venv "$W/venv"
"$W/venv/bin/pip" install --quiet uv
"$W/venv/bin/uv" pip install --quiet --python "$W/venv/bin/python" --index-strategy unsafe-best-match \
  -r "$L/requirements/requirements-convert_hf_to_gguf.txt" -r "$ROOT/training/requirements.txt"
PY="$W/venv/bin/python"
"$PY" -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"
t "Python stack installed (llama.cpp convert requirements + training/requirements.txt)"

cd "$ROOT/training"
"$PY" gen_data.py --tools Fuel=fixtures/fuel.tools.json --tools Gym=fixtures/gym.tools.json --per-app 20 --out "$W/data"
t "gen_data"
# Small machine: 1 thread and recomputed activations keep it inside 4 GB.
"$PY" train.py --data "$W/data/train.jsonl" --out "$W/work/merged" --max-steps 1 --accum 1 --limit 4 --epochs 1 \
  --threads 1 --grad-ckpt >"$W/train.out" 2>&1 || { tail -30 "$W/train.out"; exit 1; }
grep -v -i "warn" "$W/train.out" | tail -4
t "LoRA fine-tune (1 step on one 6-message session) + merge + save"
rm -rf ~/.cache/huggingface

"$PY" "$L/convert_hf_to_gguf.py" "$W/work/merged" --outtype f16 --outfile "$W/work/model-f16.gguf" >"$W/conv.out" 2>&1 \
  || { tail -20 "$W/conv.out"; exit 1; }
grep -E "Model successfully exported" "$W/conv.out"
ls -la "$W/work/model-f16.gguf"
"$PY" - "$L/gguf-py" "$W/work/model-f16.gguf" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from gguf import GGUFReader
r = GGUFReader(sys.argv[2])
def val(k):
    f = r.fields.get(k)
    return None if f is None else f.contents()
print("GGUF: arch", val("general.architecture"), "| tensors", len(r.tensors), "| bos", val("tokenizer.ggml.bos_token_id"),
      "| eos", val("tokenizer.ggml.eos_token_id"), "| chat template", bool(val("tokenizer.chat_template")))
assert val("general.architecture") == "gemma3"
PY
t "convert_hf_to_gguf f16 + GGUF metadata"
rm -rf "$W"

#!/usr/bin/env bash
# Python checks without torch: prompt parity with the JS core (needs node), data generator, scoring,
# models.json update; then a full-size data run on the fixture tool lists.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/training"
python3 --version
python3 -m unittest discover -v -s tests 2>&1 | tail -15
OUT="$(mktemp -d)"
python3 gen_data.py --tools Fuel=fixtures/fuel.tools.json --tools Gym=fixtures/gym.tools.json --out "$OUT"
python3 - "$OUT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "/stats.json"))
for app, v in s["apps"].items():
    print(app, v["examples"], "messages:", v["train_messages"], "training in", v["train_sessions"], "sessions,", v["eval"], "held out; first action:", v["first_action"])
PY
rm -rf "$OUT"

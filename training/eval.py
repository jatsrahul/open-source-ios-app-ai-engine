#!/usr/bin/env python3
"""Scores the quantised GGUF model (the exact file phones download) on the held-out examples.

    python3 eval.py --gguf dist/model.gguf --llama-simple build/bin/llama-simple \
        --data data/eval.jsonl --tools-dir data/tools --report dist/eval-report.md --json dist/eval.json

Runs llama.cpp's llama-simple (greedy, same C API the iPhone uses) on each prompt and checks:
- valid JSON: the answer is one JSON object {"reply": "...", "actions": [...]} (parse_answer + shape);
- actions: the list of tool calls (names + args, text compared case-insensitively, any order)
  equals the expected one exactly;
- action names: the same tools were called (args aside).
Exits 1 when valid JSON < --min-json or actions < --min-actions, so the workflow publishes nothing.

    python3 eval.py --smoke --gguf ... --llama-simple ... --tools-dir data/tools
prints the raw answers to 3 fixed messages and fails if any is not valid JSON.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_prompt import build_system_prompt, canonical_actions, gemma_prompt, parse_answer  # noqa: E402

MARK = "<start_of_turn>model\n"


def run_model(llama_simple, gguf, prompt_text, n_predict=200, timeout=180):
    """Answer text produced after the prompt (llama-simple echoes the prompt first)."""
    out = subprocess.run([llama_simple, "-m", gguf, "-n", str(n_predict), prompt_text],
                         capture_output=True, text=True, timeout=timeout, errors="replace")
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else f"exit {out.returncode}")
    text = out.stdout
    k = text.rfind(MARK)
    text = text[k + len(MARK):] if k >= 0 else text
    return text.replace("<end_of_turn>", "").replace("[end of text]", "").strip()


def load_tools(tools_dir):
    tools = {}
    for f in os.listdir(tools_dir):
        if f.endswith(".json"):
            with open(os.path.join(tools_dir, f), encoding="utf-8") as fh:
                tools[f[:-5]] = json.load(fh)
    return tools


def protocol_ok(parsed):
    """Valid answer = a JSON object of the protocol's shape: {"reply": str, "actions": [...]}
    (stricter than the apps, which also accept stray objects inside chatter)."""
    return parsed is not None and isinstance(parsed["raw"].get("reply"), str) and isinstance(parsed["raw"].get("actions"), list)


def score(rows, answers, tools_by_app):
    per = []
    for row, text in zip(rows, answers):
        tools = tools_by_app[row["app"]]
        want = parse_answer(row["answer"], tools)
        got = parse_answer(text, tools) if text is not None else None
        ok_json = protocol_ok(got)
        exact = ok_json and not got["errors"] and canonical_actions(got["actions"]) == canonical_actions(want["actions"])
        names = ok_json and sorted(a["name"] for a in got["actions"]) == sorted(a["name"] for a in want["actions"])
        first = want["actions"][0]["name"] if want["actions"] else "(no action)"
        per.append({"app": row["app"], "intent": first, "json": ok_json, "exact": exact, "names": names,
                    "prompt": row["prompt"], "want": row["answer"], "got": text})
    return per


def summarize(per):
    n = max(1, len(per))
    s = {"n": len(per), "valid_json": sum(p["json"] for p in per) / n, "actions": sum(p["exact"] for p in per) / n,
         "action_names": sum(p["names"] for p in per) / n, "by_app": {}, "by_intent": {}}
    for key, field in (("by_app", "app"), ("by_intent", "intent")):
        groups = defaultdict(list)
        for p in per:
            groups[p[field]].append(p)
        s[key] = {k: {"n": len(v), "valid_json": round(sum(x["json"] for x in v) / len(v), 3),
                      "actions": round(sum(x["exact"] for x in v) / len(v), 3)} for k, v in sorted(groups.items())}
    return s


def report_md(s, per, thresholds, model_name, seconds):
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"# Evaluation: {model_name}", "",
             f"Held-out examples: **{s['n']}** (never seen in training), answered by the quantised GGUF with llama.cpp, greedy.", "",
             "| Check | Result | Required |", "|---|---|---|",
             f"| Valid JSON | {pct(s['valid_json'])} | {pct(thresholds['json'])} |",
             f"| Actions exactly right (names + args) | {pct(s['actions'])} | {pct(thresholds['actions'])} |",
             f"| Right tools called | {pct(s['action_names'])} | - |", "",
             "## By app", "", "| App | n | Valid JSON | Actions |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {pct(v['valid_json'])} | {pct(v['actions'])} |" for k, v in s["by_app"].items()]
    lines += ["", "## By intent", "", "| Expected first action | n | Valid JSON | Actions |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {pct(v['valid_json'])} | {pct(v['actions'])} |" for k, v in s["by_intent"].items()]
    misses = [p for p in per if not p["exact"]][:20]
    if misses:
        lines += ["", "## Some misses", ""]
        for p in misses:
            lines += [f"- `{p['app']}` **{p['prompt']}**", f"  - expected `{p['want']}`", f"  - got `{(p['got'] or '')[:400]}`"]
    lines += ["", f"Evaluation took {seconds / 60:.1f} min."]
    return "\n".join(lines) + "\n"


SMOKE = [("Fuel", "had 2 rotis and dal for lunch"), ("Gym", "bench 60 kg x 8"), ("Fuel", "thanks!")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--llama-simple", required=True)
    ap.add_argument("--tools-dir", required=True)
    ap.add_argument("--data", default="data/eval.jsonl")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--min-json", type=float, default=0.97)
    ap.add_argument("--min-actions", type=float, default=0.85)
    ap.add_argument("--report", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--model-name", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    tools_by_app = load_tools(a.tools_dir)

    if a.smoke:
        today = dt.date.today()
        bad = 0
        for app, msg in SMOKE:
            if app not in tools_by_app:
                continue
            system = build_system_prompt(app, tools_by_app[app], today)
            t0 = time.time()
            text = run_model(a.llama_simple, a.gguf, gemma_prompt(system, msg))
            ok = protocol_ok(parse_answer(text, tools_by_app[app]))
            print(f"[{app}] {msg!r} -> {text!r} ({time.time() - t0:.1f}s, {'valid answer' if ok else 'NOT a valid answer'})", flush=True)
            bad += not ok
        if bad:
            print(f"smoke test: {bad} answer(s) were not valid JSON")
            return 1
        print("smoke test OK")
        return 0

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r["app"] in tools_by_app]
    if a.limit and len(rows) > a.limit:
        # the same share for every app, so one app can't crowd out the others
        apps = sorted({r["app"] for r in rows})
        per = {app: [r for r in rows if r["app"] == app] for app in apps}
        take = a.limit // len(apps)
        rows = [r for app in apps for r in per[app][:take]]
    t0 = time.time()
    answers = []
    for k, row in enumerate(rows):
        try:
            answers.append(run_model(a.llama_simple, a.gguf, gemma_prompt(row["system"], row["prompt"])))
        except Exception as e:  # a crash or timeout counts as a wrong answer
            print(f"example {k}: {e}", flush=True)
            answers.append(None)
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
    per = score(rows, answers, tools_by_app)
    s = summarize(per)
    thresholds = {"json": a.min_json, "actions": a.min_actions}
    s["thresholds"] = thresholds
    s["passed"] = s["valid_json"] >= a.min_json and s["actions"] >= a.min_actions
    md = report_md(s, per, thresholds, a.model_name or os.path.basename(a.gguf), time.time() - t0)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(md)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
    print(md)
    if not s["passed"]:
        print("EVAL FAILED: below the publish thresholds, nothing will be published.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

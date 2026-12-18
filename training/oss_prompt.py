"""Python port of oss-ai-core.js (CORE_VERSION 1): buildSystemPrompt, extractJson, validateAction,
parseAnswer. The system text must be byte-for-byte what the phone sends, so the fine-tuned model
sees in training exactly what it sees in the apps; tests/test_prompt_parity.py checks that against
the JS original on fixtures.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re

CORE_VERSION = 1
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def js_str(v) -> str:
    """String(v) as JavaScript would print it inside a template literal / Array.join."""
    if v is None:
        return "undefined"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, float):
        if math.isfinite(v) and v == int(v):
            return str(int(v))
        return repr(v)
    if isinstance(v, list):
        return ",".join("" if x is None else js_str(x) for x in v)
    if isinstance(v, dict):
        return "[object Object]"
    return str(v)


def js_truthy(v) -> bool:
    if isinstance(v, (list, dict)):
        return True
    if isinstance(v, float) and math.isnan(v):
        return False
    return bool(v)


def iso_date(d: dt.date) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def js_weekday(d: dt.date) -> str:
    # JS getDay(): Sunday = 0; Python weekday(): Monday = 0.
    return WEEKDAYS[(d.weekday() + 1) % 7]


def tool_line(t: dict) -> str:
    args = []
    for k, p in (t.get("params") or {}).items():
        s = f"{k}{'' if js_truthy(p.get('required')) else '?'}:{js_str(p.get('type'))}"
        if js_truthy(p.get("enum")):
            s += "(" + "|".join(js_str(e) for e in p["enum"]) + ")"
        args.append(s)
    return f"- {js_str(t.get('name'))}({', '.join(args)}): {js_str(t.get('description'))}"


def build_system_prompt(app: str, tools: list, today: dt.date, context: str | None = None,
                        memory: str | None = None) -> str:
    lines = [
        f"You are the assistant inside the {js_str(app)} app. Answer with one JSON object only:",
        '{"reply":"<one short sentence>","actions":[{"name":"<tool>","args":{...}}]}',
        f'Today is {iso_date(today)} ({js_weekday(today)}). Use YYYY-MM-DD dates. "From today" means from {iso_date(today)}; never change past days unless asked.',
        'Use only these tools; use none ("actions":[]) when the message needs no change:',
        *[tool_line(t) for t in tools],
    ]
    if memory:
        lines.append(f"Remembered: {memory}")
    if context:
        lines.append(f"Screen: {context}")
    return "\n".join(lines)


def gemma_prompt(system: str, prompt: str) -> str:
    """Chat layout from AI_CONTRACT §5 (the tokenizer adds <bos>). The answer follows, then <end_of_turn>."""
    return f"<start_of_turn>user\n{system}\n\n{prompt}<end_of_turn>\n<start_of_turn>model\n"


# ------------------------------------------------------------------ answers

def extract_json(text):
    """First balanced JSON object in a model answer (handles ```json fences and chatter)."""
    if not isinstance(text, str):
        return None
    s = re.sub(r"```(?:json)?", "", text, flags=re.I)
    start = s.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            c = s[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except ValueError:
                        break
        start = s.find("{", start + 1)
    return None


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")


def _valid_date(v: str) -> bool:
    try:
        dt.date.fromisoformat(v)
        return True
    except ValueError:
        return False


def coerce(v, p):
    t = p.get("type")
    if t == "number":
        if isinstance(v, bool):
            return None
        if isinstance(v, str):
            m = re.match(r"^\s*[-+]?(\d+\.?\d*|\.\d+)", v)
            return float(m.group(0)) if m else None
        return v if isinstance(v, (int, float)) and math.isfinite(v) else None
    if t == "integer":
        if isinstance(v, bool):
            return None
        if isinstance(v, str):
            m = re.match(r"^\s*[-+]?\d+", v)
            return int(m.group(0)) if m else None
        if isinstance(v, int):
            return v
        if isinstance(v, float) and math.isfinite(v):
            return int(v) if v == int(v) else int(math.floor(v + 0.5))
        return None
    if t == "boolean":
        if isinstance(v, bool):
            return v
        return True if v == "true" else False if v == "false" else None
    if t == "date":
        return v if isinstance(v, str) and DATE_RE.match(v) and _valid_date(v) else None
    if t == "time":
        return v.zfill(5) if isinstance(v, str) and TIME_RE.match(v) else None
    if t == "array":
        return v if isinstance(v, list) else None
    if t == "object":
        return v if isinstance(v, dict) else None
    if v is None:
        return None
    return js_str(v).strip()


def validate_action(action, tools):
    if not isinstance(action, dict) or not isinstance(action.get("name"), str):
        return {"ok": False, "error": "missing tool name"}
    tool = next((t for t in tools if t["name"] == action["name"]), None)
    if not tool:
        return {"ok": False, "error": f"unknown tool {action['name']}"}
    raw = action.get("args") if isinstance(action.get("args"), dict) else {}
    args = {}
    for k, p in (tool.get("params") or {}).items():
        if raw.get(k) is None or raw.get(k) == "":
            if js_truthy(p.get("required")):
                return {"ok": False, "error": f"{action['name']}: {k} is required"}
            continue
        v = coerce(raw[k], p)
        if v is None:
            return {"ok": False, "error": f"{action['name']}: {k} should be {p.get('type')}"}
        if p.get("enum") and v not in p["enum"]:
            return {"ok": False, "error": f"{action['name']}: {k} must be one of {', '.join(js_str(e) for e in p['enum'])}"}
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (
                (p.get("min") is not None and v < p["min"]) or (p.get("max") is not None and v > p["max"])):
            return {"ok": False, "error": f"{action['name']}: {k} out of range"}
        args[k] = v
    return {"ok": True, "action": {"name": tool["name"], "args": args}}


def parse_answer(text, tools):
    j = extract_json(text)
    if not isinstance(j, dict):
        return None
    lst = j["actions"] if isinstance(j.get("actions"), list) else ([j] if j.get("name") else [])
    actions, errors = [], []
    for a in lst:
        r = validate_action(a, tools)
        if r["ok"]:
            actions.append(r["action"])
        else:
            errors.append(r["error"])
    reply = j["reply"].strip() if isinstance(j.get("reply"), str) else ""
    return {"reply": reply, "actions": actions, "errors": errors, "raw": j}


def canonical_actions(actions) -> list:
    """Order-insensitive, type-normalised form for exact-match scoring (1 == 1.0)."""
    def norm(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return round(float(v), 4)
        if isinstance(v, str):
            return v.strip().lower()
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in sorted(v.items())}
        return v
    return sorted(json.dumps({"name": a["name"], "args": norm(a.get("args", {}))}, sort_keys=True) for a in actions)

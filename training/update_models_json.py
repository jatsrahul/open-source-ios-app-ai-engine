#!/usr/bin/env python3
"""Points models/models.json at a newly published model and makes it the recommended one.

    python3 update_models_json.py --models models/models.json --id functiongemma-oss-v1 \
        --file functiongemma-oss-v1.Q4_K_M.gguf --url https://.../functiongemma-oss-v1.Q4_K_M.gguf \
        --sha256 <hex> --size <bytes> [--eval dist/eval.json]

A new id gets a copy of the current Standard entry (name, tier, licence, RAM) with the new file.
AI Engine then shows the migration card to everyone on an older Standard model (AI_CONTRACT §6).
"""
import argparse
import datetime as dt
import json
import re
import sys


def update(doc, model_id, file, url, sha256, size, ev=None, today=None):
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("sha256 must be 64 lowercase hex characters")
    if size <= 0:
        raise ValueError("size must be positive")
    models = doc.setdefault("models", [])
    entry = next((m for m in models if m.get("id") == model_id), None)
    if entry is None:
        template = next((m for m in models if m.get("tier") == "standard"), None) or {
            "name": "Standard", "tier": "standard", "engine": "gguf", "minRamGB": 3, "license": "Gemma Terms of Use",
            "description": "FunctionGemma 270M fine-tuned for the store apps."}
        entry = {k: v for k, v in template.items() if k not in ("eval",)}
        entry["id"] = model_id
        models.insert(0, entry)
    entry.update({"file": file, "url": url, "sha256": sha256, "sizeBytes": int(size), "available": True,
                  "publishedAt": (today or dt.date.today()).isoformat()})
    entry.pop("approxSize", None)
    if ev:
        entry["eval"] = {"validJson": round(ev["valid_json"], 4), "actions": round(ev["actions"], 4), "n": ev["n"]}
    doc["schema"] = 1
    doc["recommended"] = model_id
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/models.json")
    ap.add_argument("--id", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--eval", default="")
    a = ap.parse_args(argv)
    with open(a.models, encoding="utf-8") as f:
        doc = json.load(f)
    ev = None
    if a.eval:
        with open(a.eval, encoding="utf-8") as f:
            ev = json.load(f)
    try:
        update(doc, a.id, a.file, a.url, a.sha256.lower(), a.size, ev)
    except ValueError as e:
        sys.exit(str(e))
    with open(a.models, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"models.json: recommended = {a.id} ({a.size} bytes)")


if __name__ == "__main__":
    main()

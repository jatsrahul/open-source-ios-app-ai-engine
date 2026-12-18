#!/usr/bin/env python3
"""LoRA fine-tune of FunctionGemma 270M on CPU, then merge the adapter into the weights.

    python3 train.py --data data/train.jsonl --out work/merged [--max-minutes 85]

- Base: unsloth/functiongemma-270m-it (ungated mirror of google/functiongemma-270m-it; no token).
- Text: Gemma turns exactly as the phone sends them (AI_CONTRACT §5, oss_prompt.gemma_prompt), with
  the JSON answer + <end_of_turn> as the target. Loss is on the answer tokens only.
- CPU: one session per forward pass (several messages under one system text, see gen_data.py; no
  padding), gradient accumulation, and the 262k-word output layer applied only to answer positions.
- Time-boxed: it measures its own speed after a few steps and plans the LR schedule to finish
  inside --max-minutes; it stops early rather than run over. Defaults fit a 4-vCPU runner.
Writes the merged model + tokenizer to --out and train_log.json beside it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_prompt import gemma_prompt  # noqa: E402

END = "<end_of_turn>"


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def load_rows(path, limit=0, seed=0):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def encode(tok, row, max_len):
    """Token ids of one session and the (start, length) of every answer in it.

    Turn 1 is exactly the phone's layout (gemma_prompt + answer + <end_of_turn>); later turns of the
    session follow as further Gemma turns under the same system text. Only answers carry loss.
    A plain single-turn row ({"prompt","answer"}) is a session of one."""
    turns = row["turns"] if "turns" in row else [{"prompt": row["prompt"], "answer": row["answer"]}]
    ids = tok(gemma_prompt(row["system"], turns[0]["prompt"]), add_special_tokens=True)["input_ids"]
    spans = []
    for i, t in enumerate(turns):
        mark = len(ids)
        if i > 0:
            ids = ids + tok(f"\n<start_of_turn>user\n{t['prompt']}<end_of_turn>\n<start_of_turn>model\n",
                            add_special_tokens=False)["input_ids"]
        a = tok(t["answer"] + END, add_special_tokens=False)["input_ids"]
        if len(ids) + len(a) > max_len:
            ids = ids[:mark]
            break
        spans.append((len(ids), len(a)))
        ids = ids + a
    return (ids, spans) if spans else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="unsloth/functiongemma-270m-it")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="work/merged")
    ap.add_argument("--max-minutes", type=float, default=85.0, help="training time budget (wall clock)")
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; 0 = as many as fit in the time budget")
    ap.add_argument("--epochs", type=int, default=2, help="at most this many passes over the data")
    ap.add_argument("--accum", type=int, default=2, help="sessions per optimizer step (about 6 messages each)")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout (0 saves memory and time)")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute activations: less memory, ~30%% slower")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="use only this many examples (smoke runs)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)  # default: torch's own choice, which respects CPU limits
    t_start = time.time()
    budget = a.max_minutes * 60

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    lora = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    print(f"threads {torch.get_num_threads()}, peak memory {rss_mb()} MB after loading", flush=True)
    inner = model.get_base_model()          # Gemma3ForCausalLM with LoRA layers inside
    body, head = inner.model, inner.lm_head
    softcap = getattr(inner.config, "final_logit_softcapping", None)

    rows = load_rows(a.data, a.limit, a.seed)
    n_sessions = len(rows)
    for e in range(1, a.epochs):  # later passes in a new order
        more = rows[:n_sessions]
        random.Random(a.seed + e).shuffle(more)
        rows = rows + more
    # Sanity: <start_of_turn> must be one special token, as llama.cpp parses it on the phone.
    sot = tok("<start_of_turn>", add_special_tokens=False)["input_ids"]
    if len(sot) != 1:
        raise SystemExit(f"<start_of_turn> is not a single token: {sot}")

    from torch.utils.checkpoint import checkpoint

    def head_loss(h, labels):
        logits = head(h)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits.float(), labels, reduction="sum")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    warmup = 10
    planned = a.max_steps or max(1, len(rows) // a.accum)
    log, step, seen, skipped = [], 0, 0, 0
    model.train()

    def lr_at(s):
        if s < warmup:
            return a.lr * (s + 1) / warmup
        prog = min(1.0, (s - warmup) / max(1, planned - warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    i = 0
    run_loss, run_n = 0.0, 0
    t_train = time.time()
    while step < planned and i < len(rows):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        n_in_step = 0
        while n_in_step < a.accum and i < len(rows):
            enc = encode(tok, rows[i], a.max_len)
            i += 1
            if enc is None:
                skipped += 1
                continue
            ids, spans = enc
            hidden = body(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
            # position t predicts token t+1, so an answer at [s, s+n) is predicted from [s-1, s+n-1)
            pos = torch.cat([torch.arange(s0 - 1, s0 + n - 1) for s0, n in spans])
            labels = torch.tensor([ids[s0 + j] for s0, n in spans for j in range(n)])
            h = hidden[pos]
            if a.grad_ckpt:
                # Small machines: 64 answer positions at a time, recomputed in backward, so the
                # 262k-wide logits never all sit in memory together.
                total = sum(checkpoint(head_loss, h[j:j + 64], labels[j:j + 64], use_reentrant=False)
                            for j in range(0, len(labels), 64))
            else:
                total = head_loss(h, labels)
            loss = total / len(labels)
            (loss / a.accum).backward()
            run_loss += loss.item()
            run_n += 1
            n_in_step += 1
            seen += len(spans)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        elapsed = time.time() - t_start
        if step == 3 and not a.max_steps:
            # Plan the rest from the measured speed, leaving ~8% of the budget for merge + save.
            per_step = (time.time() - t_train) / step
            fit = int((budget * 0.92 - elapsed) / per_step) + step
            planned = max(step + 1, min(planned, fit))
            print(f"speed {per_step:.1f}s/step ({(time.time() - t_train) / max(1, seen):.2f}s/message); planning "
                  f"{planned} steps = about {planned * a.accum} of {len(rows)} sessions", flush=True)
        if step % 5 == 0 or step == planned:
            entry = {"step": step, "messages": seen, "loss": round(run_loss / max(1, run_n), 4),
                     "lr": round(lr_at(step - 1), 6), "minutes": round(elapsed / 60, 1), "peak_mb": rss_mb()}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            run_loss, run_n = 0.0, 0
        if elapsed > budget * 0.95:
            print("time budget reached, stopping", flush=True)
            break

    model.eval()
    del opt, params
    merged = model.merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    merged.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    summary = {"base": a.base, "steps": step, "messages_seen": seen, "sessions_available": n_sessions, "epochs_max": a.epochs,
               "skipped_too_long": skipped, "accum": a.accum, "lr": a.lr, "rank": a.rank, "alpha": a.alpha,
               "minutes": round((time.time() - t_start) / 60, 1), "log": log}
    with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "train_log.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main()

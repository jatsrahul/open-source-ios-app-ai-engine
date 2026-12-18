"""Data generator, scoring and models.json update (no torch needed)."""
import datetime as dt
import json
import os
import random
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, TRAINING)

import eval as evaluate  # noqa: E402
import gen_data  # noqa: E402
import update_models_json  # noqa: E402
from oss_prompt import WEEKDAYS, build_system_prompt, parse_answer  # noqa: E402

FIX = os.path.join(TRAINING, "fixtures")


class GenData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp()
        gen_data.main(["--tools", f"Fuel={FIX}/fuel.tools.json", "--tools", f"Gym={FIX}/gym.tools.json",
                       "--per-app", "400", "--out", cls.out, "--seed", "3"])
        cls.rows, cls.sessions = [], []
        with open(os.path.join(cls.out, "eval.jsonl"), encoding="utf-8") as f:
            cls.rows += [dict(json.loads(line), split="eval") for line in f]
        with open(os.path.join(cls.out, "train.jsonl"), encoding="utf-8") as f:
            cls.sessions = [json.loads(line) for line in f]
        # one row per training message, with its session's system text
        cls.rows += [{"app": s["app"], "system": s["system"], "prompt": t["prompt"], "answer": t["answer"], "split": "train"}
                     for s in cls.sessions for t in s["turns"]]
        cls.tools = evaluate.load_tools(os.path.join(cls.out, "tools"))

    def test_counts_and_split(self):
        self.assertEqual(len(self.rows), 800)
        ev = [r for r in self.rows if r["split"] == "eval"]
        self.assertEqual(len(ev), 80)
        self.assertEqual({r["app"] for r in ev}, {"Fuel", "Gym"})
        self.assertTrue(all("prompt" in r and "turns" not in r for r in ev))   # eval is single-turn
        self.assertTrue(all(1 <= len(s["turns"]) <= 6 for s in self.sessions))
        self.assertGreater(sum(len(s["turns"]) == 6 for s in self.sessions), 100)
        train_keys = {(r["system"].split("\n")[2], r["prompt"]) for r in self.rows if r["split"] == "train"}
        self.assertFalse(any((r["system"].split("\n")[2], r["prompt"]) in train_keys for r in ev))

    def test_every_answer_is_valid_and_uses_the_exact_system_text(self):
        for r in self.rows:
            tools = self.tools[r["app"]]
            p = parse_answer(r["answer"], tools)
            self.assertIsNotNone(p, r)
            self.assertEqual(p["errors"], [], r)
            self.assertEqual(len(p["actions"]), len(json.loads(r["answer"])["actions"]))
            self.assertTrue(p["reply"])
            date_line = r["system"].split("\n")[2]
            today = dt.date.fromisoformat(date_line[9:19])
            lines = r["system"].split("\n")
            memory = next((x[len("Remembered: "):] for x in lines if x.startswith("Remembered: ")), None)
            context = next((x[len("Screen: "):] for x in lines if x.startswith("Screen: ")), None)
            self.assertEqual(r["system"], build_system_prompt(r["app"], tools, today, context=context, memory=memory))

    def test_variety(self):
        prompts = [r["prompt"] for r in self.rows]
        answers = [json.loads(r["answer"]) for r in self.rows]
        self.assertGreater(sum(len(a["actions"]) == 0 for a in answers), 20)          # no-action messages
        self.assertGreater(sum(len(a["actions"]) >= 2 for a in answers), 60)          # multi-action messages
        self.assertGreater(sum(any(w in p.lower().split() for w in ("kal", "aaj", "khaya", "liya", "karo", "kar", "piya"))
                               for p in prompts), 30)                                  # Hinglish
        self.assertGreater(sum("Remembered: " in r["system"] for r in self.rows), 100)  # Fuel food memory
        self.assertGreater(sum("current exercise" in r["system"] for r in self.rows), 50)  # Gym screen context
        names = {a["name"] for x in answers for a in x["actions"]}
        for t in self.tools["Fuel"] + self.tools["Gym"]:
            self.assertIn(t["name"], names, f"{t['name']} never generated")
        self.assertGreater(len(set(prompts)), 700)  # repeats are short chats ("hi") on different days

    def test_relative_dates_resolve(self):
        g = gen_data.Gen(random.Random(1))
        for _ in range(3000):
            g.today = dt.date(2026, 1, 1) + dt.timedelta(days=g.r.randint(0, 700))
            g.hinglish = g.p(0.3)
            ph, iso = g.past_day(0.0)
            d = dt.date.fromisoformat(iso)
            self.assertLessEqual(d, g.today)
            if ph in ("yesterday", "kal", "last night", "yday", "kal raat"):
                self.assertEqual((g.today - d).days, 1)
            if ph in ("today", "aaj"):
                self.assertEqual(d, g.today)
            if "day before yesterday" in ph:
                self.assertEqual((g.today - d).days, 2)
            if ph.startswith(("last ", "on ")) and ph.split()[-1].capitalize() in WEEKDAYS:
                self.assertEqual(WEEKDAYS[(d.weekday() + 1) % 7], ph.split()[-1].capitalize())
                self.assertTrue(1 <= (g.today - d).days <= 7)
            ph, iso = g.from_day(0.0)
            d = dt.date.fromisoformat(iso)
            self.assertGreaterEqual(d, g.today)
            if ph in ("from tomorrow", "starting tomorrow", "kal se"):
                self.assertEqual((d - g.today).days, 1)

    def test_numbers_in_words(self):
        g = gen_data.Gen(random.Random(2))
        said = {g.say_n(2, words=1.0) for _ in range(10)}
        self.assertEqual(said, {"two"})
        self.assertIn(g.say_n(0.5, words=1.0), ("half", "0.5"))


class SessionEncoding(unittest.TestCase):
    """train.encode: turn 1 is the phone's exact layout; only the answers are trained."""

    class CharTok:  # 1 token per character, <bos> = -1: enough to check the layout and spans
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": ([-1] if add_special_tokens else []) + [ord(c) for c in text]}

    def test_spans_cover_exactly_the_answers(self):
        import train
        from oss_prompt import gemma_prompt
        row = {"system": "SYS", "turns": [{"prompt": "p1", "answer": '{"a":1}'}, {"prompt": "p2", "answer": '{"b":2}'}]}
        ids, spans = train.encode(self.CharTok(), row, 10_000)
        text = "".join(chr(i) for i in ids[1:])
        self.assertEqual(ids[0], -1)
        self.assertTrue(text.startswith(gemma_prompt("SYS", "p1") + '{"a":1}<end_of_turn>'))
        self.assertIn('<end_of_turn>\n<start_of_turn>user\np2<end_of_turn>\n<start_of_turn>model\n{"b":2}<end_of_turn>', text)
        got = ["".join(chr(i) for i in ids[s:s + n]) for s, n in spans]
        self.assertEqual(got, ['{"a":1}<end_of_turn>', '{"b":2}<end_of_turn>'])
        # too long: later turns are dropped, never cut in half
        ids2, spans2 = train.encode(self.CharTok(), row, len(ids) - 3)
        self.assertEqual(len(spans2), 1)
        self.assertEqual(len(ids2), spans2[0][0] + spans2[0][1])
        single = train.encode(self.CharTok(), {"system": "S", "prompt": "p", "answer": "{}"}, 10_000)
        self.assertEqual(len(single[1]), 1)


class Scoring(unittest.TestCase):
    TOOLS = {"Fuel": evaluate.load_tools(FIX).get("fuel.tools")}
    ROW = {"app": "Fuel", "prompt": "2 cigs", "answer": '{"reply":"Added 2.","actions":[{"name":"log_tracker","args":{"tracker":"Cigarettes","amount":2}}]}'}

    def test_score(self):
        rows = [self.ROW] * 5
        answers = ['{"reply":"ok","actions":[{"name":"log_tracker","args":{"tracker":"cigarettes","amount":2.0}}]}',
                   '```json\n{"reply":"x","actions":[{"name":"log_tracker","args":{"tracker":"Cigarettes","amount":3}}]}\n```',
                   "I think you smoked", None, 'chatter {"date": "YYYY-MM-DD"} more chatter']
        s = evaluate.summarize(evaluate.score(rows, answers, self.TOOLS))
        self.assertEqual(s["valid_json"], 0.4)
        self.assertEqual(s["actions"], 0.2)
        self.assertEqual(s["action_names"], 0.4)
        md = evaluate.report_md(s, evaluate.score(rows, answers, self.TOOLS), {"json": 0.97, "actions": 0.85}, "m", 1)
        self.assertIn("| Valid JSON | 40.0% | 97.0% |", md)


class EvalSampling(unittest.TestCase):
    def test_limit_takes_every_app(self):
        out = tempfile.mkdtemp()
        rows = [{"app": "Fuel", "system": "s", "prompt": "x", "answer": '{"reply":"a","actions":[]}'}] * 10 + \
               [{"app": "Gym", "system": "s", "prompt": "y", "answer": '{"reply":"a","actions":[]}'}] * 10
        with open(os.path.join(out, "e.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        os.makedirs(os.path.join(out, "tools"))
        for app in ("Fuel", "Gym"):
            with open(os.path.join(out, "tools", app + ".json"), "w") as f:
                json.dump([], f)
        fake = os.path.join(out, "fake-simple")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\nprintf \'<start_of_turn>model\\n{"reply":"a","actions":[]}\'\n')
        os.chmod(fake, 0o755)
        rc = evaluate.main(["--gguf", "m", "--llama-simple", fake, "--tools-dir", os.path.join(out, "tools"),
                            "--data", os.path.join(out, "e.jsonl"), "--limit", "6", "--json", os.path.join(out, "r.json")])
        with open(os.path.join(out, "r.json")) as f:
            s = json.load(f)
        self.assertEqual(rc, 0)
        self.assertEqual({k: v["n"] for k, v in s["by_app"].items()}, {"Fuel": 3, "Gym": 3})
        self.assertEqual(s["valid_json"], 1.0)


class ModelsJson(unittest.TestCase):
    def test_update_new_id_becomes_recommended(self):
        with open(os.path.join(os.path.dirname(TRAINING), "models", "models.json"), encoding="utf-8") as f:
            doc = json.load(f)
        sha = "ab" * 32
        update_models_json.update(doc, "functiongemma-oss-v2", "functiongemma-oss-v2.Q4_K_M.gguf", "https://x/y.gguf", sha, 251_000_000,
                                  {"valid_json": 0.99, "actions": 0.91, "n": 300}, today=dt.date(2027, 1, 2))
        self.assertEqual(doc["recommended"], "functiongemma-oss-v2")
        new = doc["models"][0]
        self.assertEqual((new["sha256"], new["sizeBytes"], new["tier"], new["available"]), (sha, 251_000_000, "standard", True))
        self.assertEqual(new["eval"]["actions"], 0.91)
        self.assertEqual(sum(m["tier"] == "standard" for m in doc["models"]), 2)  # the old entry stays listed
        with self.assertRaises(ValueError):
            update_models_json.update(doc, "x", "x.gguf", "u", "nothex", 1)


if __name__ == "__main__":
    unittest.main()

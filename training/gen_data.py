#!/usr/bin/env python3
"""Builds the fine-tuning data for the Standard model from every app's tool list.

Each example is exactly what the phone sends: the system text from buildSystemPrompt() (ported
byte-for-byte in oss_prompt.py), the user's message, and the JSON answer the model must give
(AI_CONTRACT §4). Messages are varied on purpose: English and light Hinglish, relative dates
resolved against a random "today", numbers in words and digits, typos, several actions in one
message, questions that need no action, the Fuel "Remembered:" food line and the Gym "Screen:" line.

Tools the generator knows (Fuel and Gym today) get hand-written phrasings; any other tool still
gets generic examples built from its name and parameters, so a new tool never goes unseen.

    python3 gen_data.py --out data                       # tools.json from the public app repos
    python3 gen_data.py --tools Fuel=fixtures/fuel.tools.json --tools Gym=fixtures/gym.tools.json \
        --per-app 40 --out /tmp/data                     # local files (tests, smoke runs)

Writes <out>/train.jsonl (sessions: {"app","system","turns":[{"prompt","answer"},...]}: several
independent messages under one system text, so CPU training reads the long system text once per
session), <out>/eval.jsonl (single-turn {"app","system","prompt","answer"}, exactly the phone's request),
<out>/tools/<app>.json (the tool lists used, for eval.py) and <out>/stats.json. Every answer is checked with validate_action() before it is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_prompt import build_system_prompt, iso_date, validate_action  # noqa: E402

DEFAULT_SOURCES = {
    "Fuel": "https://raw.githubusercontent.com/jatsrahul/open-source-ios-app-fuel/main/oss/tools.json",
    "Gym": "https://raw.githubusercontent.com/jatsrahul/open-source-ios-app-gym/main/oss/tools.json",
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]  # Python order
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
         10: "ten", 11: "eleven", 12: "twelve", 15: "fifteen", 20: "twenty"}


def load_tools(src: str):
    if re.match(r"^https?://", src):
        with urllib.request.urlopen(src, timeout=60) as r:
            data = json.load(r)
    else:
        with open(src, encoding="utf-8") as f:
            data = json.load(f)
    app = None
    if isinstance(data, dict):
        app = data.get("app")
        data = data.get("tools", [])
    if not isinstance(data, list) or not all(isinstance(t, dict) and t.get("name") for t in data):
        raise SystemExit(f"{src}: not a tools list")
    return app, data


def num(x):
    """Target number: int when whole (JSON 2, not 2.0)."""
    return int(x) if float(x).is_integer() else round(float(x), 2)


def on_day(iso: str, today: dt.date) -> str:
    """'yesterday' or 'on 12 Dec' for replies."""
    label = day_label(dt.date.fromisoformat(iso), today)
    return label if label in ("today", "yesterday", "tomorrow") else f"on {label}"


def day_label(d: dt.date, today: dt.date) -> str:
    if d == today:
        return "today"
    if d == today - dt.timedelta(days=1):
        return "yesterday"
    if d == today + dt.timedelta(days=1):
        return "tomorrow"
    return f"{d.day} {MONTHS[d.month - 1]}"


class Gen:
    """One example at a time; `self.today` changes per example."""

    def __init__(self, rng: random.Random):
        self.r = rng
        self.today = dt.date(2026, 12, 18)
        self.hinglish = False
        self.phrases = []  # date phrases used in the current message (checked in make_example)

    # -------------------------------------------------- small helpers
    def p(self, prob):
        return self.r.random() < prob

    def pick(self, seq):
        return self.r.choice(seq)

    def say_n(self, n, words=0.25):
        """A count the way people type it: 2, two, half, one and a half."""
        if n == 0.5 and self.p(0.7):
            return "half"
        if n == 1.5 and self.p(0.5):
            return "one and a half"
        if float(n).is_integer() and int(n) in WORDS and self.p(words):
            return WORDS[int(n)]
        return str(num(n))

    # -------------------------------------------------- dates and times
    def past_day(self, none=0.55):
        """(phrase, iso | None) for a day in the past, or today."""
        phrase, iso = self._past_day(none)
        if phrase:
            self.phrases.append(phrase)
        return phrase, iso

    def from_day(self, none=0.35):
        """(phrase, iso | None) for a start date: today or later."""
        phrase, iso = self._from_day(none)
        if phrase:
            self.phrases.append(phrase)
        return phrase, iso

    def with_when(self, text, when):
        """Put the date phrase before or after the message."""
        if not when:
            return text
        return f"{when} {text}" if self.p(0.3) else f"{text} {when}"

    def _past_day(self, none):
        t = self.today
        if self.p(none):
            return "", None
        k = self.r.random()
        if k < 0.16:
            return self.pick(["today", "today", "aaj"] if self.hinglish else ["today"]), iso_date(t)
        if k < 0.42:
            d = t - dt.timedelta(days=1)
            if self.hinglish:
                return self.pick(["kal", "kal raat", "yesterday"]), iso_date(d)
            return self.pick(["yesterday", "yesterday", "last night", "yday"]), iso_date(d)
        if k < 0.52:
            return self.pick(["day before yesterday", "the day before yesterday"]), iso_date(t - dt.timedelta(days=2))
        if k < 0.64:
            n = self.r.randint(2, 6)
            return f"{self.say_n(n, 0.4)} days ago", iso_date(t - dt.timedelta(days=n))
        if k < 0.82:
            back = self.r.randint(1, 7)
            d = t - dt.timedelta(days=back)
            name = WEEKDAYS[d.weekday()]
            if back == 7:
                return f"last {name}", iso_date(d)
            return self.pick([f"on {name}", f"last {name}", f"on {name.lower()}"]), iso_date(d)
        d = t - dt.timedelta(days=self.r.randint(2, 40))
        return self.pick([f"on {d.day} {MONTHS[d.month - 1]}", f"on {MONTHS[d.month - 1]} {d.day}",
                          f"on {d.day} {MONTHS_FULL[d.month - 1]}", f"on {iso_date(d)}"]), iso_date(d)

    def _from_day(self, none):
        t = self.today
        if self.p(none):
            return "", None
        k = self.r.random()
        if k < 0.35:
            return self.pick(["from today", "starting today", "from today on"] + (["aaj se"] if self.hinglish else [])), iso_date(t)
        if k < 0.65:
            return self.pick(["from tomorrow", "starting tomorrow"] + (["kal se"] if self.hinglish else [])), iso_date(t + dt.timedelta(days=1))
        if k < 0.85:
            ahead = self.r.randint(1, 7)
            d = t + dt.timedelta(days=ahead)
            name = WEEKDAYS[d.weekday()]
            return self.pick([f"from {name}", f"starting {name}", f"from next {name}" if ahead > 1 else f"from {name}"]), iso_date(d)
        d = t + dt.timedelta(days=self.r.randint(2, 45))
        return self.pick([f"from {d.day} {MONTHS[d.month - 1]}", f"starting {MONTHS[d.month - 1]} {d.day}"]), iso_date(d)

    def clock(self):
        """(phrase, 'HH:MM') for a time of day."""
        h = self.r.randint(0, 23)
        m = self.pick([0, 0, 0, 15, 30, 30, 45, 10, 20, 40])
        hh = h % 12 or 12
        ampm = "am" if h < 12 else "pm"
        if self.hinglish and self.p(0.5):
            part = "subah" if 4 <= h < 12 else "dopahar" if 12 <= h < 16 else "shaam" if 16 <= h < 20 else "raat"
            return f"{part} {hh}{':%02d' % m if m else ''} baje", f"{h:02d}:{m:02d}"
        style = self.r.random()
        if style < 0.5:
            return f"{hh}{':%02d' % m if m else ''} {ampm}", f"{h:02d}:{m:02d}"
        if style < 0.75:
            return f"{hh}{':%02d' % m if m else ''}{ampm}", f"{h:02d}:{m:02d}"
        return f"{h:02d}:{m:02d}", f"{h:02d}:{m:02d}"

    # -------------------------------------------------- shared intents
    def log_weight(self, tool="log_weight"):
        kg = round(self.r.uniform(45, 110), 1) if self.p(0.6) else self.r.randint(45, 110)
        args = {"kg": num(kg)}
        when, d = self.past_day(0.6)
        if d:
            args["date"] = d
        text = self.with_when(self.pick([f"weight {num(kg)}", f"i weigh {num(kg)} kg", f"weighed {num(kg)}kg",
                                         f"body weight {num(kg)}", f"log weight {num(kg)} kg", f"scale says {num(kg)}"] +
                                        ([f"mera weight {num(kg)} hai", f"vajan {num(kg)} kg"] if self.hinglish else [])), when)
        return text, [{"name": tool, "args": args}], f"Logged {num(kg)} kg."

    # -------------------------------------------------- polish
    TYPO_WORDS = {"had", "have", "drank", "drink", "log", "add", "tracking", "track", "please", "yesterday",
                  "today", "workout", "protein", "calories", "water", "change", "delete", "remove", "show",
                  "start", "stop", "finish", "weight", "chart", "summary", "remember", "routine", "exercise",
                  "reps", "sets", "last", "breakfast", "dinner", "lunch", "slept", "woke", "progress", "goal"}

    def typo(self, text):
        words = text.split(" ")
        idx = [i for i, w in enumerate(words) if w.lower() in self.TYPO_WORDS]
        if not idx:
            return text
        i = self.pick(idx)
        w = words[i]
        j = self.r.randint(1, len(w) - 2) if len(w) > 3 else 1
        kind = self.r.random()
        if kind < 0.4 and len(w) > 3:
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]  # swap
        elif kind < 0.75 and len(w) > 3:
            w = w[:j] + w[j + 1:]  # drop
        else:
            w = w[:j] + w[j] + w[j:]  # double
        words[i] = w
        return " ".join(words)

    def finish(self, text):
        text = re.sub(r"\s+", " ", text).strip(" ,")
        if self.p(0.12):
            text = self.typo(text)
        k = self.r.random()
        if k < 0.6:
            text = text.lower()
        elif k < 0.9:
            text = text[:1].upper() + text[1:]
        if self.p(0.12):
            text += self.pick([".", "!", " pls", " please", " thanks"])
        return text


# ====================================================================== Fuel

FOODS = [  # (singular, plural or None when uncountable, containers, kcal range)
    ("tea", None, ["cup", "glass"], (60, 140)), ("chai", None, ["cup"], (60, 140)),
    ("coffee", None, ["cup", "mug"], (40, 150)), ("black coffee", None, ["cup"], (2, 10)),
    ("green tea", None, ["cup"], (2, 5)), ("roti", "rotis", ["piece"], (70, 120)),
    ("chapati", "chapatis", ["piece"], (70, 120)), ("paratha", "parathas", ["piece"], (180, 300)),
    ("dal", None, ["bowl", "katori"], (120, 220)), ("rice", None, ["plate", "bowl"], (150, 300)),
    ("poha", None, ["plate", "bowl"], (180, 300)), ("upma", None, ["plate", "bowl"], (180, 280)),
    ("idli", "idlis", ["piece"], (35, 60)), ("dosa", "dosas", ["piece"], (130, 220)),
    ("banana", "bananas", ["piece"], (90, 120)), ("apple", "apples", ["piece"], (70, 100)),
    ("milk", None, ["glass", "cup"], (90, 160)), ("skimmed milk", None, ["glass"], (70, 90)),
    ("curd", None, ["bowl", "katori"], (60, 120)), ("buttermilk", None, ["glass"], (35, 70)),
    ("whey shake", None, ["scoop", "shaker"], (110, 140)), ("roasted chana", None, ["bowl", "handful"], (100, 180)),
    ("peanuts", None, ["handful", "bowl"], (150, 220)), ("almonds", None, ["handful"], (80, 170)),
    ("egg", "eggs", ["piece"], (70, 80)), ("boiled egg", "boiled eggs", ["piece"], (70, 80)),
    ("omelette", "omelettes", ["piece"], (150, 250)), ("sandwich", "sandwiches", ["piece"], (200, 350)),
    ("maggi", None, ["plate", "packet"], (300, 400)), ("samosa", "samosas", ["piece"], (240, 300)),
    ("khichdi", None, ["bowl", "plate"], (200, 320)), ("rajma chawal", None, ["plate"], (350, 500)),
    ("chole", None, ["bowl"], (200, 300)), ("sprouts", None, ["bowl"], (100, 160)),
    ("protein bar", "protein bars", ["piece"], (180, 240)), ("biscuit", "biscuits", ["piece"], (30, 60)),
    ("salad", None, ["bowl", "plate"], (60, 150)), ("oats", None, ["bowl"], (150, 300)),
    ("lassi", None, ["glass"], (150, 260)), ("dhokla", "dhoklas", ["piece", "plate"], (60, 160)),
    ("thepla", "theplas", ["piece"], (100, 140)), ("khakhra", "khakhras", ["piece"], (50, 90)),
    ("poori", "pooris", ["piece"], (90, 120)), ("pav bhaji", None, ["plate"], (400, 600)),
    ("vada pav", "vada pavs", ["piece"], (250, 320)), ("pizza slice", "pizza slices", ["piece"], (250, 320)),
    ("paneer bhurji", None, ["bowl", "plate"], (250, 380)), ("chicken curry", None, ["bowl"], (250, 400)),
    ("mango", "mangoes", ["piece"], (100, 150)), ("orange", "oranges", ["piece"], (50, 80)),
    ("coconut water", None, ["glass"], (40, 60)), ("dark chocolate", None, ["piece", "square"], (50, 120)),
    ("ice cream", None, ["cup", "scoop"], (140, 260)), ("sabzi", None, ["bowl", "katori"], (90, 180)),
    ("paneer", None, ["bowl", "piece"], (200, 320)), ("soya chunks", None, ["bowl"], (150, 250)),
]
DRINKS = {"tea", "chai", "coffee", "black coffee", "green tea", "milk", "skimmed milk", "buttermilk", "whey shake",
          "lassi", "coconut water"}
SLOTS = {
    "Breakfast": ["for breakfast", "at breakfast", "in breakfast"],
    "Mid-morning": ["mid morning", "mid-morning", "as a mid-morning snack"],
    "Lunch": ["for lunch", "at lunch", "in lunch"],
    "Evening": ["in the evening", "this evening", "evening"],
    "Snack": ["as a snack", "for a snack", "snack"],
    "Pre-workout": ["pre workout", "before gym", "before my workout", "pre-workout"],
    "Post-workout": ["post workout", "after gym", "after my workout", "post-workout"],
    "Dinner": ["for dinner", "at dinner", "in dinner"],
    "Before bed": ["before bed", "before sleeping", "at bedtime"],
}
SLOTS_HI = {"Breakfast": "nashte me", "Lunch": "lunch me", "Dinner": "dinner me", "Post-workout": "gym ke baad",
            "Pre-workout": "gym se pehle", "Evening": "shaam ko", "Before bed": "sone se pehle"}

TRACKERS = [  # (target name, things people type, kind, unit, amount range, step, variants)
    ("Water", ["water", "paani"], "amount", "ml", (150, 1500), 50, []),
    ("Cigarettes", ["cigarettes", "cigarette", "cigs", "smokes"], "count", None, (1, 6), 1, ["regular", "small"]),
    ("Caffeine", ["caffeine"], "amount", "mg", (40, 300), 10, []),
    ("Nicotine gum", ["nicotine gum", "nicotine gums", "gum"], "count", None, (1, 4), 1, ["2mg", "4mg"]),
    ("Nicotine patch", ["nicotine patch", "patch"], "check", None, None, 1, []),
    ("B12", ["b12", "vitamin b12", "b12 tablet"], "check", None, None, 1, []),
    ("Probiotic", ["probiotic", "probiotics"], "check", None, None, 1, []),
    ("Vitamin C", ["vitamin c", "vit c"], "check", None, None, 1, []),
    ("Creatine", ["creatine"], "amount", "g", (3, 10), 1, []),
    ("Steps", ["steps"], "amount", "steps", (2000, 16000), 500, []),
    ("Meditation", ["meditation", "meditated"], "duration", "min", (5, 40), 5, []),
    ("Alcohol", ["drinks", "beers", "alcohol"], "count", None, (1, 4), 1, ["beer", "wine"]),
    ("Sugar", ["sugar"], "amount", "g", (5, 40), 5, []),
]
TRACKER_NEW = [  # extra names for start/stop only
    ("Screen time", "duration", "min"), ("Junk food", "count", None), ("Fruit", "count", None),
    ("Reading", "duration", "min"), ("Sweets", "count", None), ("Chewing tobacco", "count", None),
    ("Walk", "duration", "min"), ("Journal", "check", None), ("Cold shower", "check", None),
    ("Stretching", "duration", "min"), ("Vitamin D", "check", None), ("Fish oil", "check", None),
]
GOAL_TARGETS = [("kcal", ["calorie", "calories", "kcal"], (1400, 3200), 50),
                ("protein", ["protein"], (60, 200), 5), ("carbs", ["carbs", "carb"], (100, 350), 10),
                ("fat", ["fat"], (30, 100), 5), ("fibre", ["fibre", "fiber"], (20, 45), 1)]


class FuelGen(Gen):
    def memory(self):
        """Fuel's "Remembered:" line: `name (serving) 120kcal 3p; ...` (src/lib/foods.js memoryLine)."""
        items = []
        for f in self.r.sample(FOODS, self.r.randint(3, 8)):
            kcal = self.r.randint(*f[3])
            prot = self.r.choice([0, 1, 2, 3, 4, 5, 6, 8, 9, 12, 20, 24, 30, 40])
            serving = f"1 {f[2][0]}" if self.p(0.5) else ""
            items.append((f[0], serving, kcal, prot))
        return items

    @staticmethod
    def memory_line(items):
        return "; ".join(f"{n}{' (' + s + ')' if s else ''} {k}kcal {p}p" for n, s, k, p in items)

    # ---- food
    def food_item(self, mem=None):
        """(phrase, item dict). With memory, sometimes refers to a remembered food."""
        if mem and self.p(0.35):
            name = self.pick(mem)[0]
            f = next((x for x in FOODS if x[0] == name), (name, None, ["serving"], (100, 200)))
            if self.p(0.4):
                return self.pick([f"my usual {name}", f"my {name}", name]), {"name": name, "qty": 1}
        else:
            f = self.pick(FOODS)
        sing, plural, containers, kr = f
        qty = self.pick([1, 1, 1, 1, 2, 2, 3, 0.5, 1.5, 4]) if plural or self.p(0.6) else 1
        if plural:
            if qty == 1:
                ph = self.pick([f"a {sing}", f"one {sing}", sing, f"1 {sing}"])
            else:
                ph = f"{self.say_n(qty)} {plural if qty > 1 else sing}"
        else:
            cont = self.pick(containers)
            if qty == 1:
                ph = self.pick([sing, f"a {cont} of {sing}", f"1 {cont} {sing}", f"{sing}"])
            elif qty == 0.5:
                ph = self.pick([f"half {cont} {sing}", f"half a {cont} of {sing}"])
            else:
                ph = f"{self.say_n(qty)} {cont}s of {sing}" if self.p(0.6) else f"{self.say_n(qty)} {cont} {sing}"
        item = {"name": sing, "qty": num(qty)}
        if self.p(0.18):
            kcal = self.r.randint(*kr)
            item["kcal"] = kcal
            extra = f"{kcal} kcal" if self.p(0.6) else f"{kcal} calories"
            if self.p(0.6):
                prot = self.r.randint(1, 35)
                item["protein"] = prot
                extra += self.pick([f" {prot}g protein", f", {prot} g protein", f" and {prot}g protein"])
            ph = f"{ph} ({extra})" if self.p(0.4) else f"{ph} {extra}"
        return ph, item

    def log_food(self, mem=None):
        n = self.pick([1, 1, 1, 2, 2, 3])
        phrases, items = [], []
        for _ in range(n):
            ph, it = self.food_item(mem)
            if any(x["name"] == it["name"] for x in items):
                continue
            phrases.append(ph)
            items.append(it)
        if len(phrases) == 1:
            food = phrases[0]
        else:
            food = ", ".join(phrases[:-1]) + self.pick([" and ", ", ", " & "] if not self.hinglish else [" aur ", " and "]) + phrases[-1]
        args = {"items": items}
        when, d = self.past_day(0.65)
        tph = ""
        slot = None
        slot_ph = ""
        if self.p(0.35):
            slot = self.pick(list(SLOTS))
            slot_ph = SLOTS_HI[slot] if self.hinglish and slot in SLOTS_HI and self.p(0.7) else self.pick(SLOTS[slot])
            args["slot"] = slot
        if d:
            args["date"] = d
        if self.p(0.12):
            ph, t = self.clock()
            args["time"] = t
            tph = ph if ph.endswith("baje") else f"at {ph}"
        when = f"{when} {tph}".strip()
        drink = all(i["name"] in DRINKS for i in items)
        if self.hinglish:
            verb = self.pick(["piya", "pi liya"]) if drink else self.pick(["khaya", "kha liya", "liya"])
            text = self.pick([f"{slot_ph} {food} {verb} {when}", f"maine {when} {slot_ph} {food} {verb}",
                              f"{when} {food} {verb} {slot_ph}", f"{food} {slot_ph} {when}"])
        else:
            verb = self.pick(["drank", "had", "just had", "log"]) if drink else self.pick(["had", "ate", "just had", "log", "add", "I had", ""])
            text = self.pick([f"{verb} {food} {slot_ph} {when}", f"{when} {verb} {food} {slot_ph}",
                              f"{food} {slot_ph} {when}", f"{verb} {food} {when} {slot_ph}"])
        names = " and ".join(f"{num(i['qty'])} {i['name']}" if i["qty"] != 1 else i["name"] for i in items)
        reply = f"Logged {names}" + (f" for {slot.lower()}" if slot else "") + (" " + on_day(d, self.today) if d and d != iso_date(self.today) else "") + "."
        return text, [{"name": "log_food", "args": args}], reply

    # ---- trackers
    def log_tracker(self):
        name, says, kind, unit, rng_, step, variants = self.pick(TRACKERS)
        word = self.pick(says)
        args = {"tracker": name}
        if kind == "check":
            text = self.pick([f"took my {word}", f"{word} done", f"had {word}", f"took {word}"] +
                             ([f"{word} le liya", f"{word} ho gaya"] if self.hinglish else []))
            reply = f"Ticked {name}."
        else:
            lo, hi = rng_
            amount = self.r.randrange(lo, hi + 1, step) if step < hi - lo else lo
            args["amount"] = num(amount)
            if name == "Water":
                if amount % 1000 == 0 or (amount % 250 == 0 and self.p(0.3)):
                    q = amount / 1000
                    qty = self.pick([f"{num(q)} litre", f"{num(q)} l", f"{num(q)}L"]) if q != 0.5 else self.pick(["half litre", "0.5 l"])
                else:
                    qty = self.pick([f"{amount} ml", f"{amount}ml"])
                text = self.pick([f"drank {qty} water", f"water {qty}", f"{qty} of water", f"had {qty} water"] +
                                 ([f"{qty} paani piya", f"paani {qty}"] if self.hinglish else []))
            elif unit and unit not in ("steps", "min"):
                text = self.pick([f"{amount} {unit} {word}", f"{word} {amount}{unit}", f"had {amount} {unit} of {word}"])
            elif unit == "steps":
                text = self.pick([f"{amount} steps", f"walked {amount} steps", f"steps {amount}"])
            elif unit == "min":
                text = self.pick([f"{word} {amount} min", f"{amount} minutes {word}", f"did {amount} min of {word}"])
            else:
                n = self.say_n(amount, 0.35)
                v = ""
                if variants and self.p(0.35):
                    v = self.pick(variants)
                    args["variant"] = v
                text = self.pick([f"{n} {v} {word}", f"smoked {n} {v} {word}" if name == "Cigarettes" else f"had {n} {v} {word}",
                                  f"{word} {n} {v}", f"log {n} {v} {word}"] +
                                 ([f"{n} {v} {word} pi li" if name == "Cigarettes" else f"{n} {v} {word} liya"] if self.hinglish else []))
            reply = f"Added {num(amount)}{' ' + unit if unit and unit != 'steps' else ''} to {name}."
        if self.p(0.12):
            note = self.pick(["stressed at work", "after lunch", "with friends", "felt tired", "craving", "bored",
                              "at the office", "late night"])
            args["note"] = note
            text = f"{text}, {note}" if self.p(0.5) else f"{text} - note: {note}"
        when, d = self.past_day(0.7)
        if d:
            args["date"] = d
        if self.p(0.1):
            ph, t = self.clock()
            args["time"] = t
            when = f"{when} {ph if ph.endswith('baje') else 'at ' + ph}"
        # keep the target key order of the tool's params
        order = ["tracker", "amount", "variant", "note", "date", "time"]
        args = {k: args[k] for k in order if k in args}
        return f"{text} {when}", [{"name": "log_tracker", "args": args}], reply

    def tracker_def(self):
        if self.p(0.6):
            name, says, kind, unit, *_ , variants = self.pick(TRACKERS)
            return name, self.pick(says), kind, unit, variants
        name, kind, unit = self.pick(TRACKER_NEW)
        return name, name.lower(), kind, unit, []

    def start_tracker(self):
        name, word, kind, unit, variants = self.tracker_def()
        args = {"name": name, "kind": kind}
        if unit and unit != "steps":
            args["unit"] = unit
        extra = ""
        if kind in ("count", "amount", "duration") and self.p(0.3):
            goal = {"count": self.r.randint(1, 10), "amount": self.r.choice([2000, 2500, 3000, 3500, 200, 300, 5, 10000]),
                    "duration": self.r.choice([10, 15, 20, 30, 45, 60])}[kind]
            args["goal"] = goal
            extra = self.pick([f"goal {goal}", f"target {goal}", f"max {goal} a day" if kind == "count" else f"goal {goal} {unit or ''}"])
        if variants and self.p(0.3):
            args["variants"] = list(variants)
            extra += f" with {variants[0]} and {variants[1]}"
        when, d = self.from_day(0.35)
        if d:
            args["from"] = d
        lead = self.pick(["start tracking", "track", "i want to track", "begin tracking", "new tracker", "add a tracker for"])
        if self.hinglish and self.p(0.6):
            text = self.pick([f"{word} track karna hai {when} {extra}", f"{when} {word} track karo {extra}"])
        else:
            text = self.pick([f"{lead} {word} {when} {extra}", f"{when} {lead} {word} {extra}"])
        order = ["name", "kind", "unit", "goal", "variants", "from"]
        args = {k: args[k] for k in order if k in args}
        reply = f"Tracking {name}" + (f" from {day_label(dt.date.fromisoformat(d), self.today)}" if d else "") + "."
        return text, [{"name": "start_tracker", "args": args}], reply

    def stop_tracker(self):
        name, word, *_ = self.tracker_def()
        args = {"name": name}
        when, d = self.from_day(0.55)
        if d:
            args["from"] = d
        text = self.pick([f"stop tracking {word} {when}", f"stop {word} tracker {when}", f"{when} no more {word} tracking",
                          f"i quit {word}, stop the tracker {when}", f"remove the {word} tracker {when}"] +
                         ([f"{word} ka tracker band karo {when}", f"{when} {word} track mat karo"] if self.hinglish else []))
        return text, [{"name": "stop_tracker", "args": args}], f"Stopped tracking {name}."

    # ---- edits
    def edit_entry(self, mem=None):
        when, d = self.past_day(0.6)
        k = self.r.random()
        if k < 0.45:
            name, says, kind, unit, rng_, step, _ = self.pick([t for t in TRACKERS if t[2] != "check"])
            word = self.pick(says)
            amount = self.r.randrange(rng_[0], rng_[1] + 1, step) if step < rng_[1] - rng_[0] else rng_[0]
            args = {"target": name}
            if d:
                args["date"] = d
            args["amount"] = num(amount)
            u = f" {unit}" if unit and unit != "steps" and self.p(0.6) else ""
            text = self.pick([f"change the last {word} {when} to {amount}{u}", f"make {when} {word} {amount}{u}",
                              f"actually {word} was {amount}{u} {when}", f"edit {word} {when}: {amount}{u}"] +
                             ([f"{word} {amount}{u} kar do {when}"] if self.hinglish else []))
            return text, [{"name": "edit_entry", "args": args}], f"Changed {name} to {num(amount)}."
        f = self.pick([x for x in FOODS if x[1]]) if self.p(0.5) else self.pick(FOODS)
        food = f[0]
        if mem and self.p(0.3):
            food = self.pick(mem)[0]
        args = {"target": food}
        if d:
            args["date"] = d
        field = self.pick(["qty", "kcal", "protein"])
        if field == "qty":
            q = self.pick([2, 3, 4, 0.5, 1.5, 1])
            args["qty"] = num(q)
            plural = next((x[1] for x in FOODS if x[0] == food), None) or food
            text = self.with_when(self.pick([f"actually it was {self.say_n(q)} {plural if q > 1 else food} not {num(q) + 1}",
                                             f"change {food} to {self.say_n(q)}", f"make that {self.say_n(q)} {plural if q > 1 else food}"]), when)
            reply = f"Changed {food} to {num(q)}."
        elif field == "kcal":
            v = self.r.randint(*next((x[3] for x in FOODS if x[0] == food), (100, 300)))
            args["kcal"] = v
            text = self.with_when(self.pick([f"{food} was {v} kcal", f"change {food} calories to {v}", f"set {food} to {v} kcal"]), when)
            reply = f"Changed {food} to {v} kcal."
        else:
            v = self.r.randint(2, 45)
            args["protein"] = v
            text = self.with_when(self.pick([f"the {food} had {v}g protein", f"{food} protein should be {v} g", f"change {food} protein to {v}"]), when)
            reply = f"Changed {food} to {v} g protein."
        order = ["target", "date", "amount", "qty", "kcal", "protein", "note", "time"]
        args = {k: args[k] for k in order if k in args}
        return text, [{"name": "edit_entry", "args": args}], reply

    def delete_entry(self, mem=None):
        when, d = self.past_day(0.55)
        if self.p(0.5):
            name, says, *_ = self.pick(TRACKERS)
            target, word = name, self.pick(says)
        else:
            target = self.pick(FOODS)[0] if not (mem and self.p(0.3)) else self.pick(mem)[0]
            word = target
        args = {"target": target}
        if d:
            args["date"] = d
        if self.p(0.25):
            args["all"] = True
            text = self.pick([f"delete all {word} entries {when}", f"remove every {word} {when}", f"clear {word} {when}"] +
                             ([f"{when} ke saare {word} hata do"] if self.hinglish else []))
        else:
            text = self.pick([f"delete the last {word} {when}", f"remove {when} {word}", f"undo the {word} {when}",
                              f"oops delete {word} {when}", f"remove last {word} entry {when}"] +
                             ([f"{word} hata do {when}", f"{when} wala {word} delete karo"] if self.hinglish else []))
        return text, [{"name": "delete_entry", "args": args}], f"Removed {target}" + (" entries." if args.get("all") else ".")

    def remember_food(self):
        f = self.pick(FOODS)
        name = f[0] if self.p(0.75) else self.pick(["my shake", "home dal", "mom's poha", "office thali", "protein smoothie",
                                                     "overnight oats", "paneer wrap", "sprouts chaat", "masala oats"])
        kcal = self.r.randint(*f[3]) if name == f[0] else self.r.randint(150, 600)
        args = {"name": name}
        parts = [f"{kcal} kcal" if self.p(0.7) else f"{kcal} calories"]
        serving = None
        if self.p(0.35):
            serving = f"1 {self.pick(f[2])}"
            args["serving"] = serving
        args["kcal"] = kcal
        for field, words, hi in (("protein", ["protein", "g protein"], 40), ("carbs", ["carbs"], 80), ("fat", ["fat"], 30), ("fibre", ["fibre", "fiber"], 12)):
            if self.p(0.55 if field == "protein" else 0.2):
                v = self.r.randint(1, hi)
                args[field] = v
                parts.append(f"{v}g {self.pick(words).replace('g ', '')}")
        aliases = None
        if self.p(0.12):
            aliases = [self.pick(["shake", "my usual", "the usual", "breakfast bowl", "post workout shake"])]
            args["aliases"] = aliases
        nutr = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        serv = f" per {serving.split(' ', 1)[1]}" if serving else ""
        al = f" (also called {aliases[0]})" if aliases else ""
        text = self.pick([f"remember {name}{al} is {nutr}{serv}", f"save {name}{al}: {nutr}{serv}",
                          f"{name}{al} = {nutr}{serv}, remember it", f"learn this: {name}{al} {nutr}{serv}"] +
                         ([f"yaad rakhna {name}{al} me {nutr} hai{serv}"] if self.hinglish else []))
        order = ["name", "aliases", "serving", "kcal", "protein", "carbs", "fat", "fibre"]
        args = {k: args[k] for k in order if k in args}
        return text, [{"name": "remember_food", "args": args}], f"Saved {name}: {kcal} kcal."

    def log_sleep(self):
        bed_h = self.pick([22, 23, 0, 1, 2, 3, 5, 6, 7])
        dur = self.pick([5, 6, 6.5, 7, 7, 7.5, 8, 8.5, 9])
        bed_m = self.pick([0, 0, 30, 15, 45])
        bed = dt.datetime(2026, 1, 1, bed_h, bed_m)
        wake = bed + dt.timedelta(hours=dur)
        fmt = lambda t: t.strftime("%H:%M")  # noqa: E731
        def say(t):
            h = t.hour % 12 or 12
            mm = f":{t.minute:02d}" if t.minute else ""
            return self.pick([f"{h}{mm} {'am' if t.hour < 12 else 'pm'}", f"{h}{mm}{'am' if t.hour < 12 else 'pm'}", fmt(t)])
        args = {"bed": fmt(bed), "wake": fmt(wake)}
        when, d = self.past_day(0.8)
        if d:
            args["date"] = d
        text = self.with_when(self.pick([f"slept at {say(bed)} and woke up at {say(wake)}", f"sleep {say(bed)} to {say(wake)}",
                                         f"went to bed {say(bed)}, up at {say(wake)}", f"bed {say(bed)} wake {say(wake)}"] +
                                        ([f"{say(bed)} ko soya, {say(wake)} utha"] if self.hinglish else [])), when)
        return text, [{"name": "log_sleep", "args": args}], f"Logged sleep {fmt(bed)} to {fmt(wake)}."

    def log_workout(self):
        status = self.pick(["done", "done", "partial", "skipped"])
        args = {"status": status}
        typ = self.pick([None, None, "cardio", "yoga", "run", "walk", "legs", "push", "pull", "upper body", "swimming", "cycling"])
        if typ:
            args["type"] = typ
        mins = self.pick([None, None, 20, 30, 45, 60, 75, 90]) if status != "skipped" else None
        if mins:
            args["minutes"] = mins
        when, d = self.past_day(0.6)
        if d:
            args["date"] = d
        t = typ or self.pick(["workout", "gym", "training"])
        m = f" {mins} min" if mins else ""
        if status == "done":
            text = self.pick([f"{t} done{m} {when}", f"did {t}{m} {when}", f"finished {t}{m} {when}", f"completed my {t}{m} {when}"] +
                             ([f"{when} {t} ho gaya{m}", f"{t} kar liya{m} {when}"] if self.hinglish else []))
        elif status == "partial":
            text = self.pick([f"did half my {t}{m} {when}", f"partial {t}{m} {when}", f"only did some {t}{m} {when}"])
        else:
            text = self.pick([f"skipped {t} {when}", f"no {t} {when}", f"missed {t} {when}"] +
                             ([f"{when} {t} nahi gaya", f"{t} skip kiya {when}"] if self.hinglish else []))
        order = ["status", "type", "minutes", "date"]
        args = {k: args[k] for k in order if k in args}
        return text, [{"name": "log_workout", "args": args}], f"Workout marked {status}."

    def mark_day(self):
        state = self.pick(["closed", "closed", "not_logged", "open"])
        when, d = self.past_day(0.5)
        args = {"state": state}
        if d:
            args["date"] = d
        w = when or self.pick(["today", "the day", "this day"])
        if not when and w == "today":
            args["date"] = iso_date(self.today)
        text = {"closed": [f"close {w}", f"mark {w} closed", f"{w} is done, close it", f"end {w}"],
                "not_logged": [f"mark {w} as not logged", f"{w} not logged", f"i didn't log {w}"],
                "open": [f"reopen {w}", f"open {w} again", f"mark {w} open"]}[state]
        if self.hinglish and state == "closed":
            text += [f"{w} band karo", f"{w} close kar do"]
        order = ["state", "date"]
        args = {k: args[k] for k in order if k in args}
        return self.pick(text), [{"name": "mark_day", "args": args}], f"Marked {day_label(dt.date.fromisoformat(args['date']), self.today) if 'date' in args else 'the day'} {state.replace('_', ' ')}."

    def set_goal(self):
        if self.p(0.65):
            target, words, (lo, hi), step = self.pick(GOAL_TARGETS)
            value = self.r.randrange(lo, hi + 1, step)
            word = self.pick(words)
            unit = " g" if target not in ("kcal",) and self.p(0.5) else (" kcal" if target == "kcal" and self.p(0.4) else "")
            text = self.pick([f"set my {word} goal to {value}{unit}", f"{word} goal {value}{unit}", f"daily {word} target {value}{unit}",
                              f"i want {value}{unit} {word} a day"] + ([f"{word} ka goal {value}{unit} kar do"] if self.hinglish else []))
        else:
            name, says, kind, unit, rng_, step, _ = self.pick([t for t in TRACKERS if t[2] != "check"])
            target = name
            word = self.pick(says)
            if name == "Water":
                value = self.pick([2000, 2500, 3000, 3500, 4000])
                text = self.pick([f"water goal {num(value / 1000)} litres", f"set water goal to {value} ml", f"drink {value} ml water daily goal"])
            elif kind == "count":
                value = self.r.randint(1, 8)
                text = self.pick([f"max {value} {word} a day", f"limit {word} to {value} per day", f"{word} goal {value}"])
            else:
                value = self.r.randrange(rng_[0], rng_[1] + 1, step) if step < rng_[1] - rng_[0] else rng_[0]
                text = self.pick([f"{word} goal {value}", f"set {word} target {value} {unit or ''}"])
        return text, [{"name": "set_goal", "args": {"target": target, "value": num(value)}}], f"Goal set: {target} {num(value)}."

    CHART_DAYS = {7: ["this week", "last 7 days", "past week", "for a week"], 14: ["last 2 weeks", "two weeks", "last 14 days", "past fortnight"],
                  30: ["this month", "last 30 days", "past month", "for a month"], 90: ["last 3 months", "90 days", "past three months", "this quarter"]}

    def show_chart(self):
        if self.p(0.5):
            metric, word = self.pick([("protein", "protein"), ("kcal", "calories"), ("kcal", "kcal"), ("protein", "protein intake")])
        else:
            t = self.pick(TRACKERS)
            metric, word = t[0], self.pick(t[1])
        args = {"metric": metric}
        span = ""
        if self.p(0.65):
            days = self.pick(list(self.CHART_DAYS))
            args["days"] = days
            span = self.pick(self.CHART_DAYS[days])
        text = self.pick([f"show my {word} chart {span}", f"{word} graph {span}", f"how is my {word} {span}",
                          f"chart {word} {span}", f"show {word} {span}"] + ([f"{span} ka {word} dikhao"] if self.hinglish and span else []))
        return text, [{"name": "show_chart", "args": args}], f"Here is your {metric} chart."

    def show_summary(self):
        k = self.r.random()
        args = {}
        if k < 0.35:
            args["days"] = 7
            text = self.pick(["how was my week?", "weekly summary", "summarise this week", "how did i do this week"] +
                             (["mera hafta kaisa raha?", "is hafte ka summary"] if self.hinglish else []))
        elif k < 0.7:
            n = self.pick([2, 3, 4, 5, 10, 14, 30])
            args["days"] = n
            text = self.pick([f"summary of the last {self.say_n(n, 0.3)} days", f"how were the last {n} days", f"recap last {n} days"])
        else:
            text = self.pick(["how am i doing?", "give me a summary", "summary please", "how's it going overall", "recap"])
        return text, [{"name": "show_summary", "args": args}], "Here is your summary."

    INTENTS = {"log_food": 0.24, "log_tracker": 0.15, "start_tracker": 0.07, "stop_tracker": 0.04, "edit_entry": 0.06,
               "delete_entry": 0.05, "remember_food": 0.05, "log_weight": 0.05, "log_sleep": 0.04, "log_workout": 0.05,
               "mark_day": 0.04, "set_goal": 0.04, "show_chart": 0.05, "show_summary": 0.03}
    USES_MEMORY = {"log_food", "edit_entry", "delete_entry"}
    CONTEXTS = ["Today", "Today", "Food log", "Trackers", "Charts", "History", "Settings", "Day view"]
    CAN_DO = "I can log food, water and trackers, weight, sleep and workouts, and show charts."


# ====================================================================== Gym

EXERCISES = [  # (target name, ways people type it, kind)
    ("Bench Press", ["bench", "bench press", "flat bench", "bp"], "barbell"),
    ("Squat", ["squat", "squats", "back squat"], "barbell"),
    ("Deadlift", ["deadlift", "deadlifts", "dl"], "barbell"),
    ("Overhead Press", ["ohp", "overhead press", "military press"], "barbell"),
    ("Barbell Row", ["rows", "barbell row", "bb rows"], "barbell"),
    ("Romanian Deadlift", ["rdl", "rdls", "romanian deadlift"], "barbell"),
    ("Front Squat", ["front squat", "front squats"], "barbell"),
    ("Hip Thrust", ["hip thrust", "hip thrusts"], "barbell"),
    ("Pull-up", ["pull ups", "pullups", "pull-ups", "chin ups"], "bodyweight"),
    ("Dip", ["dips"], "bodyweight"),
    ("Push-up", ["push ups", "pushups"], "bodyweight"),
    ("Lat Pulldown", ["lat pulldown", "pulldowns", "lat pull down"], "machine"),
    ("Seated Cable Row", ["cable rows", "seated row", "seated cable row"], "machine"),
    ("Leg Press", ["leg press"], "machine"),
    ("Leg Curl", ["leg curls", "hamstring curls"], "machine"),
    ("Leg Extension", ["leg extensions", "leg ext"], "machine"),
    ("Tricep Pushdown", ["pushdowns", "tricep pushdown", "triceps pushdown"], "machine"),
    ("Chest Fly", ["cable fly", "pec fly", "flyes", "chest fly"], "machine"),
    ("Face Pull", ["face pulls"], "machine"),
    ("Calf Raise", ["calf raises", "calves"], "machine"),
    ("Bicep Curl", ["curls", "bicep curls", "biceps curl", "db curls"], "dumbbell"),
    ("Hammer Curl", ["hammer curls"], "dumbbell"),
    ("Lateral Raise", ["lateral raises", "side raises", "laterals"], "dumbbell"),
    ("Incline Dumbbell Press", ["incline db press", "incline dumbbell press", "incline press"], "dumbbell"),
    ("Lunge", ["lunges", "walking lunges"], "dumbbell"),
    ("Bulgarian Split Squat", ["bulgarian split squats", "bss", "split squats"], "dumbbell"),
    ("Shoulder Press", ["db shoulder press", "seated dumbbell press"], "dumbbell"),
]
ROUTINES = ["Push Day", "Pull Day", "Leg Day", "Upper A", "Upper B", "Lower A", "Full Body", "Chest and Triceps",
            "Back and Biceps", "Shoulders", "Arms", "PPL Push", "Strength A", "Strength B", "Home Workout"]
SCREENS = ["Home", "Plan", "Stats", "History", "Exercise library", "Measurements", "Coach"]


class GymGen(Gen):
    def context(self):
        """Gym's Screen line (src/lib/oss-ai-context.js): screen, workout running, current exercise, unit."""
        unit = "lb" if self.p(0.12) else "kg"
        self.unit = unit
        self.current = None
        if self.p(0.45):
            routine = self.pick(ROUTINES)
            n = self.r.randint(3, 8)
            parts = ["Workout", f'workout in progress "{routine}" with {n} exercises']
            if self.p(0.75):
                ex = self.pick(EXERCISES)
                total = self.r.randint(2, 5)
                parts.append(f"current exercise {ex[0]} ({self.r.randint(0, total)} of {total} sets done)")
                self.current = ex
            self.running = True
        else:
            parts = [self.pick(SCREENS), "no workout running"]
            self.running = False
        parts.append(f"weights in {unit}")
        return ", ".join(parts)

    def weight_for(self, ex):
        kind = ex[2]
        if kind == "bodyweight":
            return None
        lo, hi, step = {"barbell": (20, 180, 2.5), "machine": (10, 150, 5), "dumbbell": (4, 40, 2)}[kind]
        if getattr(self, "unit", "kg") == "lb":
            lo, hi, step = lo * 2, hi * 2, 5
        return num(self.r.randrange(int(lo * 2), int(hi * 2) + 1, int(step * 2)) / 2)

    def unit_word(self, args):
        """Weight unit as typed; the arg is set only when the person names it."""
        k = self.r.random()
        if k < 0.45:
            return ""
        if getattr(self, "unit", "kg") == "lb" or k > 0.93:
            args["unit"] = "lb"
            return self.pick([" lb", "lb", " lbs", " pounds"])
        args["unit"] = "kg"
        return self.pick([" kg", "kg", " kgs", " kilos"])

    def one_set(self, ex=None, word=None, w=None, reps=None, use_context=False):
        if ex is None:
            ex = self.pick(EXERCISES)
        word = word or self.pick(ex[1])
        reps = reps or self.pick([3, 5, 5, 6, 8, 8, 10, 10, 12, 15, 20])
        w = self.weight_for(ex) if w is None else w
        args = {"exercise": ex[0], "reps": reps}
        u = ""
        if w is not None:
            args["weight"] = w
            u = self.unit_word(args)
        target = "" if use_context else word
        if w is None and use_context:
            text = self.pick([f"{reps} reps", f"did {reps} reps", f"just did {reps}"])
        elif w is None:
            text = self.pick([f"{reps} {target}", f"did {reps} {target}", f"{target} {reps} reps", f"{target} x{reps}"])
        else:
            text = self.pick([f"{target} {w}{u} x {reps}", f"{target} {w}{u} x{reps}", f"{target} {w}{u} for {reps}",
                              f"{reps} reps of {target} at {w}{u}", f"{w}x{reps} {target}", f"{target} {w}{u} {reps} reps",
                              f"did {target} {w}{u} for {reps} reps"] +
                             ([f"{target} {w}{u} pe {reps} reps", f"{reps} reps kiye {target} {w}{u}"] if self.hinglish else []))
            if use_context and w is not None:
                text = self.pick([f"{reps} reps at {w}{u}", f"{w}{u} x {reps}", f"did {reps} with {w}{u}", f"{w}{u} for {reps}"])
        if self.p(0.1):
            rpe = self.pick([6, 7, 7.5, 8, 8.5, 9, 10])
            args["rpe"] = num(rpe)
            text += self.pick([f" @{num(rpe)}", f" rpe {num(rpe)}", f" at rpe {num(rpe)}"])
        return text, args

    def log_set(self):
        when, d = self.past_day(0.85)
        use_ctx = bool(getattr(self, "current", None)) and self.p(0.5)
        ex = self.current if use_ctx else self.pick(EXERCISES)
        n_sets = self.pick([1, 1, 1, 1, 2, 3, 3])
        actions = []
        if n_sets == 1:
            text, args = self.one_set(ex, use_context=use_ctx)
            actions.append(args)
        elif self.p(0.5):
            # "3 sets of 8 at 60 kg on bench": the same set repeated
            reps = self.pick([5, 8, 10, 12])
            w = self.weight_for(ex)
            args = {"exercise": ex[0], "reps": reps}
            u = ""
            if w is not None:
                args["weight"] = w
                u = self.unit_word(args)
            word = "" if use_ctx else self.pick(ex[1])
            at = f" at {w}{u}" if w is not None else ""
            text = self.pick([f"{self.say_n(n_sets, 0.4)} sets of {reps}{at} {('on ' + word) if word else ''}",
                              f"{word} {n_sets}x{reps}{at}", f"did {n_sets} sets {word} {reps} reps{at}"])
            actions = [dict(args) for _ in range(n_sets)]
        else:
            word = "" if use_ctx else self.pick(ex[1])
            parts = []
            w0 = self.weight_for(ex)
            unit_args = {}
            u = self.unit_word(unit_args) if w0 is not None else ""
            for i in range(n_sets):
                reps = self.pick([5, 6, 8, 10, 12])
                w = None if w0 is None else num(w0 + i * (2.5 if self.p(0.5) else 0))
                a = {"exercise": ex[0], "reps": reps}
                if w is not None:
                    a["weight"] = w
                    a.update(unit_args)
                    parts.append(f"{w}{u if i == 0 else ''}x{reps}")
                else:
                    parts.append(f"{reps}")
                actions.append(a)
            text = f"{word} " + ", ".join(parts)
        order = ["exercise", "reps", "weight", "unit", "rpe", "date"]
        out = []
        for a in actions:
            if d:
                a["date"] = d
            out.append({"name": "log_set", "args": {k: a[k] for k in order if k in a}})
        reply = f"Logged {len(out)} set{'s' if len(out) > 1 else ''} of {ex[0]}."
        return f"{text} {when}", out, reply

    def start_workout(self):
        args = {}
        if self.p(0.65):
            r = self.pick(ROUTINES)
            args["routine"] = r
            w = r.lower() if self.p(0.7) else r
            text = self.pick([f"start {w}", f"start my {w} workout", f"let's do {w}", f"begin {w}", f"{w} today, start it"] +
                             ([f"{w} shuru karo", f"aaj {w} karte hai"] if self.hinglish else []))
            reply = f"Started {r}."
        else:
            text = self.pick(["start a workout", "start workout", "begin training", "let's go, start an empty workout",
                              "freestyle workout", "new workout"] + (["workout shuru karo"] if self.hinglish else []))
            reply = "Started a workout."
        return text, [{"name": "start_workout", "args": args}], reply

    def add_exercise(self):
        ex = self.pick(EXERCISES)
        w = self.pick(ex[1])
        text = self.pick([f"add {w}", f"add {w} to my workout", f"next exercise {w}", f"put {w} in", f"add {w} next"] +
                         ([f"{w} add kar do"] if self.hinglish else []))
        return text, [{"name": "add_exercise_to_workout", "args": {"exercise": ex[0]}}], f"Added {ex[0]}."

    def edit_set(self):
        use_ctx = bool(getattr(self, "current", None)) and self.p(0.4)
        ex = self.current if use_ctx else self.pick(EXERCISES)
        word = "" if use_ctx else self.pick(ex[1])
        args = {"exercise": ex[0]}
        k = self.r.random()
        bits = []
        w = self.weight_for(ex)
        if w is not None and k < 0.6:
            args["weight"] = w
            u = self.unit_word(args)
            bits.append(f"{w}{u}")
        if k >= 0.4 or w is None:
            reps = self.pick([5, 6, 8, 10, 12])
            args["reps"] = reps
            bits.append(f"{reps} reps")
        which = ""
        if self.p(0.3):
            s = self.r.randint(1, 5)
            args["set"] = s
            which = self.pick([f"set {s}", f"set {self.say_n(s, 0.3)}", f"the {['', '1st', '2nd', '3rd', '4th', '5th'][s]} set"])
        when, d = self.past_day(0.85)
        if d:
            args["date"] = d
        change = " and ".join(bits)
        text = self.pick([f"change {which or 'the last set'} of {word} to {change}" if word else f"change {which or 'the last set'} to {change}",
                          f"{word} {which} was actually {change}", f"fix {which or 'last'} {word} set: {change}",
                          f"oops, {word} {which} should be {change}"])
        order = ["exercise", "weight", "reps", "unit", "set", "date"]
        return f"{text} {when}", [{"name": "edit_set", "args": {k: args[k] for k in order if k in args}}], f"Updated {ex[0]}."

    def delete_set(self):
        use_ctx = bool(getattr(self, "current", None)) and self.p(0.4)
        ex = self.current if use_ctx else self.pick(EXERCISES)
        word = "" if use_ctx else self.pick(ex[1])
        args = {"exercise": ex[0]}
        which = "the last set"
        if self.p(0.35):
            s = self.r.randint(1, 5)
            args["set"] = s
            which = self.pick([f"set {s}", f"the {['', '1st', '2nd', '3rd', '4th', '5th'][s]} set"])
        when, d = self.past_day(0.85)
        if d:
            args["date"] = d
        text = self.pick([f"delete {which} of {word}" if word else f"delete {which}", f"remove {which} {word}",
                          f"{word} {which} was a mistake, delete it"] + ([f"{word} ka {which} hata do"] if self.hinglish else []))
        return f"{text} {when}", [{"name": "delete_set", "args": args}], f"Deleted a set of {ex[0]}."

    def finish_workout(self):
        text = self.pick(["finish workout", "done, save the workout", "end workout", "finish and save", "i'm done for today",
                          "workout over", "that's it, finish"] + (["workout khatam", "ho gaya, save karo"] if self.hinglish else []))
        return text, [{"name": "finish_workout", "args": {}}], "Workout saved."

    def add_note(self):
        text_note = self.pick(["left shoulder felt tight", "use a wider grip next time", "felt strong today", "lower back a bit sore",
                               "try 2.5 kg more next week", "slept badly, low energy", "knee clicking on the way down",
                               "great pump", "rest 3 minutes between sets", "pause at the bottom"])
        args = {"text": text_note}
        if self.p(0.4):
            ex = self.pick(EXERCISES)
            args["exercise"] = ex[0]
            w = self.pick(ex[1])
            text = self.pick([f"add a note to {w}: {text_note}", f"note on {w}: {text_note}", f"{w} note - {text_note}"])
        else:
            text = self.pick([f"note: {text_note}", f"add a note: {text_note}", f"write down {text_note}", f"note {text_note}"])
        return text, [{"name": "add_note", "args": args}], "Note added."

    def create_routine(self):
        name = self.pick(ROUTINES + ["My Routine", "Morning Session", "Quick Arms", "Beginner Full Body"])
        exs = self.r.sample(EXERCISES, self.r.randint(2, 5))
        items, parts = [], []
        for ex in exs:
            sets, reps = self.pick([3, 3, 4, 5, 2]), self.pick([5, 6, 8, 10, 12, 15])
            items.append({"exercise": ex[0], "sets": sets, "reps": reps})
            w = self.pick(ex[1])
            parts.append(self.pick([f"{w} {sets}x{reps}", f"{w} {sets} sets of {reps}", f"{sets}x{reps} {w}"]))
        lst = ", ".join(parts[:-1]) + " and " + parts[-1]
        text = self.pick([f"create a routine called {name}: {lst}", f"make a new routine {name} with {lst}",
                          f"save routine {name} - {lst}", f"new routine {name}: {lst}"])
        return text, [{"name": "create_routine", "args": {"name": name, "exercises": items}}], f"Saved routine {name}."

    METRICS = {"e1rm": ["1rm", "estimated 1rm", "e1rm", "max"], "top_set": ["top set", "heaviest set", "best set"],
               "volume": ["volume", "total volume", "tonnage"]}
    PROGRESS_DAYS = {30: ["last month", "last 30 days", "this month"], 90: ["last 3 months", "90 days", "past quarter"],
                     365: ["this year", "last year", "past 12 months", "365 days"]}

    def show_progress(self):
        ex = self.pick(EXERCISES)
        w = self.pick(ex[1])
        args = {"exercise": ex[0]}
        m = d = ""
        if self.p(0.45):
            metric = self.pick(list(self.METRICS))
            args["metric"] = metric
            m = self.pick(self.METRICS[metric])
        if self.p(0.5):
            days = self.pick(list(self.PROGRESS_DAYS))
            args["days"] = days
            d = self.pick(self.PROGRESS_DAYS[days])
        text = self.pick([f"how is my {w} going {d}", f"show {w} {m} progress {d}", f"{w} {m} chart {d}",
                          f"show my {w} {m} {d}", f"progress on {w} {m} {d}"] + ([f"{w} ka progress dikhao {d}"] if self.hinglish else []))
        order = ["exercise", "metric", "days"]
        return text, [{"name": "show_progress", "args": {k: args[k] for k in order if k in args}}], f"Here is your {ex[0]} progress."

    def show_activity(self):
        k = self.r.random()
        args = {}
        if k < 0.75:
            days, ph = self.pick([(7, "this week"), (7, "last 7 days"), (14, "last 2 weeks"), (30, "this month"),
                                  (30, "last 30 days"), (90, "last 3 months"), (10, "last 10 days"), (365, "this year")])
            args["days"] = days
            text = self.pick([f"how many workouts {ph}", f"show my activity {ph}", f"how often did i train {ph}",
                              f"workout count {ph}"] + ([f"{ph} kitne workout kiye"] if self.hinglish else []))
        else:
            text = self.pick(["show my activity", "how consistent have i been", "workout streak?", "how many workouts have i done"])
        return text, [{"name": "show_activity", "args": args}], "Here is your activity."

    INTENTS = {"log_set": 0.28, "start_workout": 0.08, "add_exercise_to_workout": 0.08, "edit_set": 0.07, "delete_set": 0.05,
               "finish_workout": 0.05, "log_body_weight": 0.05, "add_note": 0.06, "create_routine": 0.06,
               "show_progress": 0.08, "show_activity": 0.05}
    CAN_DO = "I can start and finish workouts, log sets, add notes and routines, and show your progress."


# ====================================================================== shared

CHAT = [  # (message, reply) needing no action
    ("hi", "Hi! What should I log?"), ("hello", "Hello! Tell me what to log."), ("hey", "Hey! What can I do for you?"),
    ("thanks", "You're welcome."), ("thank you!", "Happy to help."), ("ok", "Okay."), ("cool", "Great."),
    ("good morning", "Good morning! What should I log?"), ("never mind", "Okay, nothing changed."),
    ("who are you?", "I'm the assistant inside this app."), ("what's the weather today?", "I can't check the weather."),
    ("tell me a joke", "I'm better at logging than jokes."), ("log it", "What should I log?"),
    ("change it", "What should I change?"), ("kya haal hai?", "Sab badhiya! Kya log karna hai?"),
    ("shukriya", "You're welcome."), ("hmm", "Tell me what to log or ask for a chart."),
    ("can you call my mom?", "I can't make calls."), ("what's 2+2?", "That's 4."),
]


def chat_example(g: Gen, can_do: str):
    if g.p(0.25):
        msg = g.pick(["what can you do?", "help", "how do i use this?", "what can i ask you?", "kya kar sakte ho?"])
        return msg, [], can_do
    msg, reply = g.pick(CHAT)
    return msg, [], reply


def generic_example(g: Gen, tool: dict):
    """Any tool the generator has no phrasings for: a plain sentence from its name and parameters."""
    words = tool["name"].split("_")
    verb, obj = words[0], " ".join(words[1:]) or "it"
    args, bits = {}, []
    for k, p in (tool.get("params") or {}).items():
        if not p.get("required") and g.p(0.6):
            continue
        t = p.get("type")
        if p.get("enum"):
            v = g.pick(p["enum"])
            bits.append(f"{k} {v}")
        elif t == "date":
            ph, v = g.past_day(0.0)
            bits.append(ph)
        elif t == "time":
            ph, v = g.clock()
            bits.append(f"at {ph}")
        elif t in ("number", "integer"):
            lo = p.get("min", 1) if p.get("min") is not None else 1
            hi = p.get("max", lo + 100) if p.get("max") is not None else lo + 100
            v = g.r.randint(int(lo), int(hi))
            bits.append(f"{k} {v}")
        elif t == "boolean":
            v = g.p(0.5)
            bits.append(f"{k} {'yes' if v else 'no'}")
        elif t == "string":
            v = g.pick(["morning", "blue", "home", "main", "daily", "test", "new"])
            bits.append(f"{k} {v}")
        else:
            continue  # arrays/objects: no generic phrasing
        args[k] = v
    if any(p.get("required") and k not in args for k, p in (tool.get("params") or {}).items()):
        return None
    text = f"{verb} {obj} " + " ".join(bits)
    return text, [{"name": tool["name"], "args": args}], f"Done: {verb} {obj}."


def new_session(g: Gen, app: str):
    """State shared by the messages of one session: today, Fuel's memory line, Gym's screen line."""
    g.today = dt.date(2026, 1, 1) + dt.timedelta(days=g.r.randint(0, 729))
    known = FuelGen if app.lower() == "fuel" else GymGen if app.lower() == "gym" else None
    memory = context = mem_items = None
    if known is FuelGen:
        if g.p(0.5):
            mem_items = g.memory()
            memory = g.memory_line(mem_items)
        if g.p(0.3):
            context = g.pick(FuelGen.CONTEXTS)
    elif known is GymGen:
        context = g.context() if g.p(0.8) else None
        if context is None:
            g.current = None
            g.unit = "kg"
    return known, memory, context, mem_items


def one_message(g: Gen, tools: list, known, mem_items):
    """One user message and its answer: (text, actions, reply), checked; or None."""
    by_name = {t["name"]: t for t in tools}
    g.hinglish = g.p(0.2)
    g.phrases = []

    def one():
        intents = {k: w for k, w in (known.INTENTS.items() if known else []) if k in by_name}
        unknown = [t for t in tools if t["name"] not in intents]
        total = sum(intents.values()) + 0.06 * len(unknown)
        x = g.r.random() * total
        for name, w in intents.items():
            x -= w
            if x <= 0:
                fn = {"add_exercise_to_workout": "add_exercise", "log_body_weight": "log_weight"}.get(name, name)
                f = getattr(g, fn)
                if name == "log_body_weight":
                    return f("log_body_weight")
                return f(mem_items) if known is FuelGen and name in FuelGen.USES_MEMORY else f()
        return generic_example(g, g.pick(unknown)) if unknown else None

    k = g.r.random()
    if k < 0.09:
        text, actions, reply = chat_example(g, known.CAN_DO if known else "I can make changes in this app for you.")
        text = g.finish(text)
    elif k < 0.21:
        a, b = one(), one()
        if not a or not b:
            return None
        joiner = g.pick([" and ", ", also ", ". ", "; ", " & "] + ([" aur ", " and "] if g.hinglish else []))
        check_dates(g, a[0] + " " + b[0])
        text = g.finish(a[0]) + joiner + g.finish(b[0])
        actions, reply = a[1] + b[1], a[2].rstrip(".") + "; " + b[2][:1].lower() + b[2][1:]
    else:
        res = one()
        if not res:
            return None
        text, actions, reply = res
        check_dates(g, text)
        text = g.finish(text)
    for act in actions:
        v = validate_action(act, tools)
        if not v["ok"]:
            raise ValueError(f"generator made an invalid action: {v['error']} in {act}")
    return text, actions, reply


def answer_json(actions, reply):
    return json.dumps({"reply": reply, "actions": actions}, ensure_ascii=False, separators=(",", ":"))


def make_example(g: Gen, app: str, tools: list):
    """A single-turn example: exactly one phone request (used for evaluation)."""
    known, memory, context, mem_items = new_session(g, app)
    m = one_message(g, tools, known, mem_items)
    if not m:
        return None
    text, actions, reply = m
    system = build_system_prompt(app, tools, g.today, context=context, memory=memory)
    return {"app": app, "system": system, "prompt": text, "answer": answer_json(actions, reply)}


def make_session(g: Gen, app: str, tools: list, turns: int):
    """Several independent messages under one system text, trained as consecutive turns: the long
    system text is processed once for all of them, which makes CPU training several times cheaper.
    The first turn is exactly the phone's single-turn layout."""
    known, memory, context, mem_items = new_session(g, app)
    out = []
    for _ in range(turns * 2):
        if len(out) == turns:
            break
        m = one_message(g, tools, known, mem_items)
        if m:
            out.append({"prompt": m[0], "answer": answer_json(m[1], m[2])})
    system = build_system_prompt(app, tools, g.today, context=context, memory=memory)
    return {"app": app, "system": system, "turns": out}


def check_dates(g, raw_text):
    """Every date in the answer must come from words in the message (no invented dates)."""
    low = raw_text.lower()
    for ph in g.phrases:
        if ph.lower() not in low:
            raise ValueError(f"date phrase {ph!r} missing from message {raw_text!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tools", action="append", default=[], metavar="APP=PATH_OR_URL",
                    help="tools.json per app (default: Fuel and Gym from their public repos)")
    ap.add_argument("--per-app", type=int, default=4000, help="messages per app (training + held-out)")
    ap.add_argument("--turns", type=int, default=6, help="messages per training session (one system text)")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    a = ap.parse_args(argv)

    sources = dict(s.split("=", 1) for s in a.tools) if a.tools else dict(DEFAULT_SOURCES)
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, "tools"), exist_ok=True)
    train, evals, stats = [], [], {"apps": {}}
    date_line = lambda system: system.split("\n", 3)[2]  # noqa: E731
    for app_key, src in sources.items():
        app_name, tools = load_tools(src)
        app = app_name or app_key
        with open(os.path.join(a.out, "tools", f"{app}.json"), "w", encoding="utf-8") as f:
            json.dump(tools, f, ensure_ascii=False, indent=1)
        g = (FuelGen if app.lower() == "fuel" else GymGen if app.lower() == "gym" else Gen)(rng)
        # Held-out set first: single-turn, exactly as the phone asks.
        n_eval = max(1, int(round(a.per_app * a.eval_frac)))
        ev, seen, tries = [], set(), 0
        while len(ev) < n_eval and tries < n_eval * 20:
            tries += 1
            ex = make_example(g, app, tools)
            if ex and (date_line(ex["system"]), ex["prompt"]) not in seen:
                seen.add((date_line(ex["system"]), ex["prompt"]))
                ev.append(ex)
        # Training sessions; a message identical to a held-out one (same day, same words) is dropped.
        n_train, sessions, count, tries = a.per_app - len(ev), [], 0, 0
        while count < n_train and tries < n_train * 5:
            tries += 1
            sess = make_session(g, app, tools, a.turns)
            sess["turns"] = [t for t in sess["turns"] if (date_line(sess["system"]), t["prompt"]) not in seen]
            sess["turns"] = sess["turns"][: n_train - count]
            if sess["turns"]:
                sessions.append(sess)
                count += len(sess["turns"])
        evals += ev
        train += sessions
        answers = [r["answer"] for r in ev] + [t["answer"] for s_ in sessions for t in s_["turns"]]
        names = Counter((json.loads(x)["actions"] or [{"name": "(none)"}])[0]["name"] for x in answers)
        stats["apps"][app] = {"source": src, "tools": len(tools), "examples": len(answers), "eval": len(ev),
                              "train_messages": count, "train_sessions": len(sessions), "first_action": dict(names.most_common())}
    rng.shuffle(train)
    rng.shuffle(evals)
    for name, rows in (("train", train), ("eval", evals)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats.update(train_sessions=len(train), train_messages=sum(len(r["turns"]) for r in train), eval=len(evals))
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "apps"}), {k: v["examples"] for k, v in stats["apps"].items()})


if __name__ == "__main__":
    main()

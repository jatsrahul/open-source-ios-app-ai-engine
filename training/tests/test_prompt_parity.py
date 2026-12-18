"""The Python system prompt must equal the JS one byte for byte (training == phone)."""
import datetime as dt
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
ROOT = os.path.dirname(TRAINING)
sys.path.insert(0, TRAINING)

import oss_prompt  # noqa: E402

CORE = os.environ.get("OSS_CORE_JS", os.path.join(ROOT, "app", "src", "lib", "oss-ai-core.js"))


class PromptParity(unittest.TestCase):
    def test_python_matches_js(self):
        cases_path = os.path.join(HERE, "prompt_cases.json")
        fixtures = os.path.join(TRAINING, "fixtures")
        js = json.loads(subprocess.run(
            ["node", os.path.join(HERE, "prompt_dump.mjs"), CORE, cases_path, fixtures],
            check=True, capture_output=True, text=True).stdout)
        with open(cases_path, encoding="utf-8") as f:
            cases = json.load(f)["cases"]
        self.assertEqual(len(js), len(cases))
        for i, c in enumerate(cases):
            tools = c["tools"]
            if isinstance(tools, str):
                with open(os.path.join(fixtures, tools), encoding="utf-8") as f:
                    tools = json.load(f)
            py = oss_prompt.build_system_prompt(c["app"], tools, dt.date(*c["date"]),
                                                context=c.get("context"), memory=c.get("memory"))
            self.assertEqual(py, js[i], f"case {i} differs")
            self.assertGreater(len(py), 200)

    def test_parse_answer_matches_core_semantics(self):
        tools = [{"name": "log_count", "description": "x", "params": {
            "tracker": {"type": "string", "required": True}, "amount": {"type": "number", "required": True, "min": 0},
            "date": {"type": "date"}}}]
        r = oss_prompt.parse_answer('Sure!\n```json\n{"reply":"ok","actions":[{"name":"log_count","args":{"tracker":"Tea","amount":"2"}},{"name":"bad"}]}\n```', tools)
        self.assertEqual(r["actions"], [{"name": "log_count", "args": {"tracker": "Tea", "amount": 2.0}}])
        self.assertEqual(len(r["errors"]), 1)
        self.assertIsNone(oss_prompt.parse_answer("nothing", tools))
        self.assertFalse(oss_prompt.validate_action({"name": "log_count", "args": {"tracker": "x", "amount": 1, "date": "2026-13-40"}}, tools)["ok"])
        self.assertEqual(oss_prompt.extract_json('{bad} then {"a":"}{"}'), {"a": "}{"})


if __name__ == "__main__":
    unittest.main()

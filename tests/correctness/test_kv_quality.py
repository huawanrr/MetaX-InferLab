"""Exercise the quality scorer without a running model or accelerator."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


MODULE = Path(__file__).resolve().parents[2] / "benchmarks/kv_cache/quality.py"
SPEC = importlib.util.spec_from_file_location("kv_quality", MODULE)
QUALITY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUALITY)


class QualityTest(unittest.TestCase):
    def test_paired_generation_and_teacher_forcing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for index, label in enumerate(("baseline", "candidate")):
                def fake_post(endpoint, route, data, timeout):
                    if route == "/tokenize":
                        return {"tokens": [9, 8] if "messages" in data else [3, 4]}
                    if "prompt_logprobs" in data:
                        self.assertEqual(data["prompt"], [9, 8, 3, 4])
                        suffix_probs = [{"3": {"logprob": -1.0 - index}}, {"4": {"logprob": -3.0 - index}}]
                        choice = {"prompt_token_ids": data["prompt"],
                                  "prompt_logprobs": [None, {"8": {"logprob": -1000}}, *suffix_probs]}
                        return {"choices": [choice], "usage": {"prompt_tokens": 4, "completion_tokens": 1}}
                    self.assertEqual(data["prompt"], [9, 8])
                    selected = [3, 4, 7] if index == 0 else [3, 5, 7]
                    # A token matches again AFTER divergence, under different histories.
                    # Its deliberately large difference must have no effect on this metric.
                    probs = [-0.25, -1.0, -1.0] if index == 0 else [-0.75, -2.0, -20.]
                    choice = {"token_ids": selected, "prompt_token_ids": data["prompt"],
                              "finish_reason": "stop", "stop_reason": 7,
                              "logprobs": {"token_logprobs": probs, "top_logprobs": [{}, {}, {}]},
                              "text": " Ab, CD. " if index == 0 else "Ab, XX"}
                    return {"choices": [choice], "usage": {"prompt_tokens": 2, "completion_tokens": 3}}
                args = SimpleNamespace(model="fixture", output_dir=root / label, timeout=30, endpoint="mock")
                with patch.object(QUALITY, "post", fake_post), patch.object(
                    QUALITY, "cases", return_value=[("one", "Question", "Ab, CD")]
                ), redirect_stdout(io.StringIO()):
                    QUALITY.run(args)
            comparison = root / "comparison.json"
            args = SimpleNamespace(baseline=root / "baseline", candidate=root / "candidate", output=comparison)
            QUALITY.compare(args)
            result = json.loads(comparison.read_text())
            self.assertEqual(result["normalized_correct"], [1, 0])
            self.assertEqual(result["paired_teacher_target_tokens"], 2)
            self.assertEqual(result["paired_teacher_nll_per_target_token"], [2., 3.])
            self.assertEqual(result["cases"][0]["identical_leading_tokens"], 1)
            self.assertEqual(result["cases"][0]["shared_prefix_mean_abs_logprob_change"], 0.5)
            target = root / "candidate/one.json"
            row = json.loads(target.read_text())
            row["prompt_ids"][-1] += 1
            target.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "mismatched prompt_ids"):
                QUALITY.compare(args)

    def test_fixed_answers(self):
        cases = {key: (prompt, answer) for key, prompt, answer in QUALITY.cases()}
        self.assertEqual(len(cases), 8)
        for label, n in (("ordered_8", 8), ("ordered_16", 16)):
            prompt, answer = cases[label]
            self.assertEqual(len(answer.split(", ")), n)
            for code in answer.split(", "):
                self.assertIn(f" | {code} | ", prompt)
        self.assertFalse(QUALITY.grade("I think it is 518.", "518")["normalized_match"])


if __name__ == "__main__":
    unittest.main()

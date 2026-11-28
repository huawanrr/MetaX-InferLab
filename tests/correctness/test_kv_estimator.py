"""Regress the hybrid-pool sizing against C500 engine metrics."""

import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/kv_estimator"))
from estimate import estimate


def model(label):
    return json.loads((ROOT / f"configs/models/gemma-4-{label}-it/config.json").read_bytes())


class CacheSizing(unittest.TestCase):
    def test_measured_capacity(self):
        for label, tp, raw in (("31B", 2, "tp2-31b"), ("31B", 4, "tp4-31b"),
                               ("26B-A4B", 4, "tp4-26b")):
            with self.subTest(model=label, tp=tp):
                prom = (ROOT / f"results/raw/kv-cache/{raw}-cache.prom").read_text()
                fields = dict(re.findall(r'(\w+)="([^"]*)"', prom))
                report = estimate(model(label), tp=tp, context=4096,
                                  block=int(fields["block_size"]), pool_blocks=int(fields["num_gpu_blocks"]))
                self.assertEqual(report["token_capacity_from_pool"], int(fields["kv_cache_size_tokens"]))
                self.assertAlmostEqual(report["max_concurrency_from_pool"], float(fields["kv_cache_max_concurrency"]))

    def test_moe_replicated_global_heads_and_window(self):
        config = model("26B-A4B")
        short = estimate(config, tp=2, context=512)["groups"]
        long = estimate(config, tp=4, context=4096)["groups"]
        self.assertEqual(short["full_attention"]["kv_heads_per_rank"], 1)
        self.assertEqual(long["full_attention"]["kv_heads_per_rank"], 1)
        self.assertEqual(short["sliding_attention"]["retained_tokens_per_sequence"], 512)
        self.assertEqual(long["sliding_attention"]["retained_tokens_per_sequence"], 1024)
        self.assertEqual(long["sliding_attention"]["admission_blocks_per_group"], 193)

    def test_context_and_batch(self):
        config = model("31B")
        single = estimate(config, tp=4, context=1501)
        two = estimate(config, tp=4, context=1501, sequences=2)
        self.assertEqual(two["payload_bytes_per_rank"], single["payload_bytes_per_rank"] * 2)
        self.assertEqual(single["groups"]["full_attention"]["tokens_per_page"], 32)
        self.assertEqual(single["groups"]["full_attention"]["admission_blocks_per_group"], 47)
        with self.assertRaises(ValueError):
            estimate(config, tp=3, context=1000)
        with self.assertRaises(ValueError):
            estimate(config, tp=4, context=262145)
        config["text_config"]["num_kv_shared_layers"] = 15
        with self.assertRaises(ValueError):
            estimate(config, tp=4, context=2048)

    def test_one_byte_kv_storage(self):
        config = model("26B-A4B")
        fp8 = estimate(config, tp=4, context=4096, kv_dtype="fp8_e4m3_per_tensor")
        self.assertEqual(fp8["payload_bytes_per_rank"], 45 * 1024**2)
        self.assertEqual(fp8["pool_bytes_per_block_per_rank"], 81920)

    def test_live_chunk_budgets(self):
        for label, inflight in (("baseline", 2048), ("small_chunk", 512),
                                ("no_prefix", 2048), ("eager", 2048)):
            with self.subTest(mode=label):
                prom = ROOT / "results/raw/kv-ablation-20261128" / label / "workload/repeated_prefix-before.prom"
                fields = dict(re.findall(r'(\w+)="([^"]*)"', prom.read_text()))
                report = estimate(model("26B-A4B"), tp=2, context=4096, inflight=inflight,
                                  block=int(fields["block_size"]), pool_blocks=int(fields["num_gpu_blocks"]))
                self.assertEqual(report["token_capacity_from_pool"], int(fields["kv_cache_size_tokens"]))


if __name__ == "__main__":
    unittest.main()

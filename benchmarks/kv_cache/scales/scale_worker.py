"""Observe one tagged calibration request and install optional static K/V scales."""
import json
from pathlib import Path
import os
import torch
from vllm.v1.worker.gpu_worker import Worker


TAG = "wikitext2-ca1bca1bca1b-99"


class ScaleWorker(Worker):
    def initialize_from_config(self, config):
        super().initialize_from_config(config)
        self.root = Path(os.environ["C500_SCALE_OUTPUT"])
        self.calibration_active = False
        values = {}
        if os.environ.get("C500_SCALE_FILE"):
            values = json.loads(Path(os.environ["C500_SCALE_FILE"]).read_bytes())["scales"]
        snapshot = {}
        for group in config.kv_cache_groups:
            for name in group.layer_names:
                layer = self.model_runner.compilation_config.static_forward_context[name]
                if values:
                    for key in ("k", "v"):
                        val = values[name][key]
                        getattr(layer, f"_{key}_scale").fill_(val)
                        setattr(layer, f"_{key}_scale_float", val)
                        getattr(layer, f"_{key}_scale_cpu").fill_(val)
                impl = layer.impl
                snapshot[name] = {"dtype": layer.kv_cache_dtype, "k_scale": layer._k_scale.item(),
                                  "v_scale": layer._v_scale.item(), "impl": type(impl).__name__}
                impl.do_kv_cache_update = self.watch(name, impl, impl.do_kv_cache_update)
        target = self.root / f"layers-rank{self.rank}.json"
        with target.open("x", encoding="utf-8") as stream:
            json.dump({"rank": self.rank, "pool_blocks": config.num_blocks, "layers": snapshot},stream,indent=2)

    def execute_model(self, scheduler_output):
        incoming = [r.req_id for r in scheduler_output.scheduled_new_reqs]
        incoming.extend(scheduler_output.scheduled_cached_reqs.req_ids)
        self.calibration_active = any(TAG in req_id for req_id in incoming)
        try:
            return super().execute_model(scheduler_output)
        finally:
            self.calibration_active = False

    def watch(self, name, impl, original):
        def update(layer, key, value, kv_cache, slot_mapping):
            result = original(layer, key, value, kv_cache, slot_mapping)
            if self.calibration_active:
                slots = slot_mapping.flatten()
                valid = slots >= 0
                row = {"layer": name, "tokens": int(valid.sum().item())}
                for label, tensor in (("k", key), ("v", value)):
                    heads = tensor[:slots.numel()][valid].float()
                    row[label + "_absmax"] = heads.abs().max().item()
                    if getattr(impl, "_is_per_token_head_quant", False):
                        store = getattr(impl, f"_{label}_scale_cache")
                        pos = slots[valid].long()
                        scales = store[pos // store.shape[1], pos % store.shape[1]].float()
                        expected = (heads.abs().amax(dim=-1) / 448).clamp_min(1e-6)
                        row[label + "_written_scales"] = scales.cpu().tolist()
                        row[label + "_scale_error_max"] = (scales - expected).abs().max().item()
                with (self.root / f"calibration-rank{self.rank}.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            return result
        return update

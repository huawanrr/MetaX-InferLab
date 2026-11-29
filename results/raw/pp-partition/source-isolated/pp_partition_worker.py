"""Record the loaded pipeline layer range and PyTorch allocation per rank."""
import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


class PartitionWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        modules = []
        for name, module in self.model_runner.model.named_modules():
            if hasattr(module, "start_layer") and hasattr(module, "end_layer"):
                modules.append({"module": name, "start": module.start_layer,
                                "end": module.end_layer})
        partition = [int(n) for n in os.environ["VLLM_PP_LAYER_PARTITION"].split(",")]
        expected = (sum(partition[:self.rank]), sum(partition[:self.rank + 1]))
        if len(modules) != 1 or (modules[0]["start"], modules[0]["end"]) != expected:
            raise ValueError(f"Rank {self.rank}: observed {modules}, expected {expected}")
        record = {"rank": self.rank, "partition": os.environ["VLLM_PP_LAYER_PARTITION"],
                  "modules": modules, "allocated_bytes": torch.cuda.memory_allocated(),
                  "reserved_bytes": torch.cuda.memory_reserved(),
                  "kv_blocks": kv_cache_config.num_blocks,
                  "kv_tensor_bytes": sum(t.size for t in kv_cache_config.kv_cache_tensors)}
        output = Path(os.environ["INFERLAB_PP_AUDIT"]) / f"rank-{self.rank}.json"
        with output.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")

"""Snapshot the actual cache allocations once, before serving either KV dtype."""
import json
import os
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker


class CacheAuditWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        runner = self.model_runner
        groups = []
        layers = {}
        for group in kv_cache_config.kv_cache_groups:
            names = group.layer_names
            groups.append({"layers": names, "spec_type": type(group.kv_cache_spec).__name__})
            for name in names:
                layer = runner.compilation_config.static_forward_context[name]
                layers[name] = {"cache_dtype": layer.kv_cache_dtype,
                                "k_scale": layer._k_scale.item(), "v_scale": layer._v_scale.item(),
                                "impl": type(layer.impl).__module__ + "." + type(layer.impl).__name__,
                                "backend_fp8_dtype": str(getattr(layer.impl, "fp8_dtype", None))}
        # Several layer views can share a storage. Count the bytes exactly once.
        storage_bytes = {}
        views = []
        for tensor in runner.kv_caches:
            storage = tensor.untyped_storage()
            key = storage.data_ptr()
            storage_bytes[key] = storage.nbytes()
            views.append({"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                          "view_bytes": tensor.numel() * tensor.element_size()})
        sample = {"rank": self.rank, "model_dtype": str(self.model_config.dtype),
                  "configured_cache_dtype": self.cache_config.cache_dtype,
                  "pool_blocks": kv_cache_config.num_blocks,
                  "planned_tensor_bytes": sum(tensor.size for tensor in kv_cache_config.kv_cache_tensors),
                  "unique_storage_bytes": sum(storage_bytes.values()), "storage_count": len(storage_bytes),
                  "groups": groups, "layers": layers, "bound_views": views}
        target = Path(os.environ["C500_KV_DTYPE_AUDIT"]) / f"rank-{self.rank}.json"
        with target.open("x", encoding="utf-8") as result:
            json.dump(sample, result, indent=2)
            result.write("\n")

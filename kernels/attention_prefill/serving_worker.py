"""Record the loaded backend once at startup. Timed calls use the vendor's Worker methods."""
import hashlib
import inspect
import json
import os
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker


class ServingWorker(Worker):
    def inferlab_quality_trace(self, action, tag=None):
        # Imported and attached only by explicit RPC after all timing requests.
        if action == "status":
            return {"rank": int(self.rank), "pid": os.getpid(),
                    "active": getattr(self, "_inferlab_quality_observer", None) is not None,
                    "source_sha256": os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"]}
        from quality_observer import control
        return control(self, action, tag)

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        from vllm_metax.v1.attention.backends import triton_attn

        source = Path(inspect.getsourcefile(triton_attn.unified_attention)).resolve()
        expected = Path(os.environ["C500_ATTENTION_OVERRIDE_DIR"], "triton_unified_attention.py").resolve()
        if source != expected:
            raise RuntimeError(f"Unexpected attention import {source}")
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if sha != os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"]:
            raise RuntimeError("Worker imported a different attention kernel")
        layers = [name for name, layer in self.model_runner.model.named_modules()
                  if isinstance(getattr(layer, "impl", None), triton_attn.TritonAttentionImpl)]
        if len(layers) != 60:
            raise RuntimeError(f"Expected 60 dense Gemma attention instances, found {len(layers)}")
        output = Path(os.environ["INFERLAB_ATTN_STARTUP_DIR"], f"rank-{self.rank}.json")
        with output.open("x", encoding="utf-8") as out:
            json.dump({"rank": self.rank, "pid": os.getpid(), "layers": layers, "source_sha256": sha,
                       "source": str(source),
                       "runtime_environment": {key: os.environ.get(key) for key in
                                               ("VLLM_SERVER_DEV_MODE", "PYTHONFAULTHANDLER")},
                       "backend_sha256": hashlib.sha256(
                           Path(triton_attn.__file__).read_bytes()).hexdigest()}, out)

"""Profile-only observer for the real MetaX unified_attention call site."""
import functools
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import sys

import torch
from vllm.v1.worker.gpu_worker import Worker


def tensor_view(tensor):
    if tensor is None:
        return None
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "stride": list(tensor.stride()),
            "storage_offset": tensor.storage_offset()}


def scalar_or_view(value):
    if isinstance(value, torch.Tensor):
        return tensor_view(value)
    return value


class PrefillProfileWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        directory = Path(os.environ["INFERLAB_ATTN_PROFILE_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        layers = {}
        calls = {}
        for name, layer in self.model_runner.model.named_modules():
            impl = getattr(layer, "impl", None)
            if type(impl).__name__ != "TritonAttentionImpl":
                continue
            forward = inspect.unwrap(type(impl).forward)
            location = sys.modules[forward.__module__]
            if location.__name__ != "vllm_metax.v1.attention.backends.triton_attn":
                continue
            if "unified_attention" not in forward.__code__.co_names:
                raise RuntimeError(f"Expected an imported unified_attention reference in {forward}")
            layers[id(layer)] = name
            calls[location] = location.unified_attention
        if len(calls) != 1 or not layers:
            raise RuntimeError(f"No unique MetaX backend call site on rank {self.rank}")
        owner, original = next(iter(calls.items()))
        if getattr(original, "_inferlab_observed", False):
            raise RuntimeError("A profile observer is already attached to the worker")
        source = Path(inspect.getsourcefile(original))
        backend_source = Path(owner.__file__)
        rank = int(self.rank)
        install = {"rank": rank, "worker_pid": os.getpid(), "attention_layers": sorted(layers.values()), "owner": owner.__name__,
                   "backend_sha256": hashlib.sha256(backend_source.read_bytes()).hexdigest(),
                   "attention_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "attention_source_filename": source.name, "hook": "module global bound by TritonAttentionImpl.forward",
                   "tensor_contents_read": False}
        with (directory / f"rank-{rank}-installed.json").open("x", encoding="utf-8") as stream:
            json.dump(install, stream, indent=2)
        stream = (directory / f"rank-{rank}-calls.jsonl").open("x", encoding="utf-8", buffering=1)
        count = itertools.count(1)
        signature = inspect.signature(original)

        @functools.wraps(original)
        def observed(*args, **kwargs):
            # This is the backend's imported alias; the invoking frame owns the
            # Attention layer. Avoid wrapping every model layer's forward method.
            layer = sys._getframe(1).f_locals.get("layer")
            name = layers.get(id(layer))
            if name is None:
                raise RuntimeError("Observed a backend call outside the registered model layers")
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            n = next(count)
            dim = values["q"].shape[-1]
            marker = f"inferlab_attn/r{rank}/n{n}/h{dim}/q{values['max_seqlen_q']}/k{values['max_seqlen_k']}"
            fields = ("max_seqlen_q", "max_seqlen_k", "softmax_scale", "window_size", "causal", "softcap",
                      "use_td", "seq_threshold_3D", "num_par_softmax_segments", "chunk_lookback",
                      "mm_prefix_clamp_sliding_window", "rswa_window")
            record = {"marker": marker, "call": n, "layer": name, "rank": rank,
                      "args": {key: scalar_or_view(values[key]) for key in fields if key in values},
                      "views": {k: tensor_view(values[k]) for k in ("q", "k", "v", "out", "block_table",
                                                                     "cu_seqlens_q", "seqused_k")},
                      "kv_quant_mode": str(values["kv_quant_mode"]),
                      "optional_tensors_present": [key for key in ("sinks", "qq_bias", "alibi_slopes",
                          "mm_prefix_range", "rswa_prefix_lens", "softmax_segm_output", "output_scale", "k_scale_cache",
                          "v_scale_cache") if values.get(key) is not None]}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            with torch.profiler.record_function(marker):
                return original(*args, **kwargs)

        observed._inferlab_observed = True
        owner.unified_attention = observed

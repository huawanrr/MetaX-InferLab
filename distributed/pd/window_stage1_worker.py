from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import re
import sys

import torch

from mooncake_events import TransferObserver
from quality_observer import _Observer, _view
from serving_worker import ServingWorker


def describe(value):
    if torch.is_tensor(value):
        return _view(value)
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    return str(value)


class KernelLaunch:
    def __init__(self, observer, name, original):
        self.observer = observer
        self.name = name
        self.original = original

    def __getitem__(self, grid):
        launch = self.original[grid]

        def capture(*args, **kwargs):
            row = self.observer.current.get()
            if row is None:
                return launch(*args, **kwargs)
            entry = {"kernel": self.name, "grid": list(grid),
                     "positional": [describe(value) for value in args],
                     "kwargs": {key: describe(value) for key, value in kwargs.items()}}
            row["launches"].append(entry)
            compiled = launch(*args, **kwargs)
            meta = compiled.metadata
            entry["compiled_hash"] = compiled.hash
            entry["compiled"] = {key: getattr(meta, key, None)
                                 for key in ("num_warps", "num_stages", "num_ctas", "shared")}
            return compiled

        return capture


class PrefillObserver(_Observer):
    def __init__(self, worker, tag):
        self.samples = set()
        self.capture_steps = tag.startswith("pdc4-")
        self.first_layer = None
        self.step = 0
        self.call_metadata = ContextVar("pd_attention_call", default=None)
        super().__init__(worker, tag)
        self.terminal = KernelLaunch(self, "kernel_unified_attention", self.original_terminal)
        self.original_reduce = self.module.reduce_segments

    def begin(self):
        result = super().begin()
        self.module.reduce_segments = KernelLaunch(self, "reduce_segments", self.original_reduce)
        return result

    def write(self, value):
        if value.get("kind") == "begin":
            scope = "q offsets and KV lengths once per recorded geometry"
            scope += " per observed forward step" if self.capture_steps else " per diagnostic request"
            value = dict(value, tensor_contents_read=True,
                         tensor_read_scope=scope)
        super().write(value)

    def _wrapper(self):
        original = super()._wrapper()

        @functools.wraps(self.original)
        def observed(*args, **kwargs):
            layer = sys._getframe(1).f_locals.get("layer")
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            ignored = {"q", "k", "v", "cu_seqlens_q", "seqused_k", "max_seqlen_q", "max_seqlen_k"}
            extra = {key: describe(value) for key, value in values.items() if key not in ignored}
            signature = (values["q"].shape, values["k"].shape[-1], values["seqused_k"].shape,
                         values["max_seqlen_q"], values["max_seqlen_k"])
            if self.capture_steps:
                layer_name = self.layers[id(layer)]
                if self.first_layer is None:
                    self.first_layer = layer_name
                if layer_name == self.first_layer:
                    self.step += 1
                signature = self.step, *signature
                extra["step"] = self.step
            if signature not in self.samples:
                self.samples.add(signature)
                extra["q_offsets"] = values["cu_seqlens_q"].cpu().tolist()
                extra["kv_lengths"] = values["seqused_k"].cpu().tolist()
            context = self.call_metadata.set(extra)
            try:
                return original(*args, **kwargs)
            finally:
                self.call_metadata.reset(context)

        return observed

    def _record(self, row):
        row["call_metadata"] = self.call_metadata.get()
        super()._record(row)

    def end(self):
        try:
            return super().end()
        finally:
            self.module.reduce_segments = self.original_reduce


class WindowStage1Worker(TransferObserver, ServingWorker):
    def initialize_from_config(self, kv_cache_config):
        self.inferlab_role = self.vllm_config.kv_transfer_config.kv_role
        root = Path(os.environ["INFERLAB_PD_RUN"])
        overlays = json.loads((root / "overlays.json").read_text())
        os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"] = overlays[self.inferlab_role]
        startup = root / "worker-evidence" / self.inferlab_role / "startup"
        startup.mkdir(parents=True, exist_ok=True)
        os.environ["INFERLAB_ATTN_STARTUP_DIR"] = str(startup)
        self._inferlab_quality_observer = None
        return super().initialize_from_config(kv_cache_config)

    def inferlab_quality_trace(self, action, tag=None):
        if action == "status":
            return super().inferlab_quality_trace(action, tag)
        if (self.inferlab_role != "kv_producer" or action not in ("begin", "end")
                or not isinstance(tag, str) or not re.fullmatch(r"[a-z0-9-]{1,70}", tag)):
            raise ValueError("Trace only an explicitly tagged request on Prefill")
        state = self._inferlab_quality_observer
        if action == "begin" and state is None:
            state = PrefillObserver(self, tag)
            result = state.begin()
            self._inferlab_quality_observer = state
            return result
        if action == "end" and state is not None and state.tag == tag:
            result = state.end()
            self._inferlab_quality_observer = None
            return result
        raise ValueError("Unexpected observer state for this tag")

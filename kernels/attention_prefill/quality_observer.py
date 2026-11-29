"""Collect quality-only host launch evidence between two worker RPCs."""
from contextvars import ContextVar
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _view(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype), "offset": tensor.storage_offset()}


class _Terminal:
    def __init__(self, observer, original):
        self.observer = observer
        self.original = original

    def __getitem__(self, grid):
        launch = self.original[grid]

        def observed(*args, **kwargs):
            row = self.observer.current.get()
            if row is None:
                return launch(*args, **kwargs)
            keys = ("BLOCK_M", "BLOCK_Q", "TILE_SIZE", "BLOCK_SIZE", "HEAD_SIZE",
                    "IS_3D", "num_stages", "num_warps", "PV_ACCUMULATE")
            entry = {"grid": list(grid), "kwargs": {key: kwargs[key] for key in keys if key in kwargs}}
            row["launches"].append(entry)
            compiled = launch(*args, **kwargs)
            entry["compiled_hash"] = compiled.hash
            meta = getattr(compiled, "metadata", None)
            entry["compiled"] = {key: getattr(meta, key, None)
                                 for key in ("num_warps", "num_stages", "num_ctas", "shared")}
            return compiled
        return observed


class _Observer:
    def __init__(self, worker, tag):
        self.rank = int(worker.rank)
        self.pid = os.getpid()
        self.tag = tag
        startup_dir = Path(os.environ["INFERLAB_ATTN_STARTUP_DIR"]).resolve()
        startup = json.loads((startup_dir / f"rank-{self.rank}.json").read_text())
        layers = {}
        owners = set()
        for name, layer in worker.model_runner.model.named_modules():
            impl = getattr(layer, "impl", None)
            if impl is None or type(impl).__name__ != "TritonAttentionImpl":
                continue
            forward = inspect.unwrap(type(impl).forward)
            owner = sys.modules[forward.__module__]
            if owner.__name__ != "vllm_metax.v1.attention.backends.triton_attn":
                continue
            if "unified_attention" not in forward.__code__.co_names or forward.__globals__ is not vars(owner):
                raise RuntimeError("Attention forward no longer calls the registered module alias")
            layers[id(layer)] = name
            owners.add(owner)
        if len(layers) != 60 or sorted(layers.values()) != sorted(startup["layers"]) or len(owners) != 1:
            raise RuntimeError("Live attention layers differ from the 60-layer startup record")
        self.layers = layers
        self.owner = owners.pop()
        self.original = self.owner.unified_attention
        self.signature = inspect.signature(self.original)
        self.source = Path(inspect.getsourcefile(self.original)).resolve()
        self.sha = _sha(self.source)
        self.module = sys.modules[self.original.__module__]
        self.original_terminal = self.module.kernel_unified_attention
        jit_function = getattr(self.original_terminal, "fn", None)
        if (self.original.__globals__ is not vars(self.module)
                or "kernel_unified_attention" not in self.original.__code__.co_names
                or jit_function is None or Path(inspect.getsourcefile(jit_function)).resolve() != self.source
                or not self.sha == startup["source_sha256"] == os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"]
                or self.source != Path(startup["source"]).resolve()
                or _sha(Path(self.owner.__file__)) != startup["backend_sha256"]
                or startup["pid"] != self.pid or startup["rank"] != self.rank):
            raise RuntimeError("Live worker or attention source differs from its startup provenance")
        self.path = startup_dir.parent / "quality-trace" / tag / f"rank-{self.rank}.jsonl"
        self.current = ContextVar("inferlab_quality_call", default=None)
        self.groups = {}
        self.sequence = 0
        self.in_flight = 0
        self.stream = None
        self.terminal = _Terminal(self, self.original_terminal)
        self.wrapper = self._wrapper()

    def info(self, action):
        return {"action": action, "tag": self.tag, "rank": self.rank, "pid": self.pid,
                "path": str(self.path), "source_sha256": self.sha}

    def write(self, value):
        self.stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")

    def begin(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x", encoding="utf-8", buffering=1)
        try:
            self.write(dict(self.info("begin"), kind="begin", layers=sorted(self.layers.values()),
                            source=str(self.source), tensor_contents_read=False))
            self.module.kernel_unified_attention = self.terminal
            self.owner.unified_attention = self.wrapper
        except BaseException:
            self.owner.unified_attention = self.original
            self.module.kernel_unified_attention = self.original_terminal
            self.stream.close()
            raise
        return self.info("begin")

    def _wrapper(self):
        @functools.wraps(self.original)
        def observed(*args, **kwargs):
            self.sequence += 1
            self.in_flight += 1
            layer = sys._getframe(1).f_locals.get("layer")
            row = {"kind": "call", "tag": self.tag, "rank": self.rank, "pid": self.pid,
                   "source_sha256": self.sha, "call": self.sequence, "layer": self.layers.get(id(layer)),
                   "max_q": None, "max_k": None, "head_dim": None, "launches": []}
            token = self.current.set(row)
            try:
                if row["layer"] is None:
                    raise RuntimeError("Attention call did not originate from a registered layer")
                bound = self.signature.bind(*args, **kwargs)
                bound.apply_defaults()
                values = bound.arguments
                if not all(isinstance(values[key], int) for key in ("max_seqlen_q", "max_seqlen_k")):
                    raise TypeError("Quality observer expects host integer sequence lengths")
                row.update(max_q=values["max_seqlen_q"], max_k=values["max_seqlen_k"],
                           head_dim=values["q"].shape[-1], q=_view(values["q"]), k=_view(values["k"]),
                           num_seqs=values["seqused_k"].shape[0])
                return self.original(*args, **kwargs)
            except BaseException as exc:
                row["error"] = {"type": type(exc).__name__, "message": str(exc)}
                raise
            finally:
                self.current.reset(token)
                try:
                    self._record(row)
                finally:
                    self.in_flight -= 1
        return observed

    def _record(self, row):
        self.write(row)
        key = row["max_q"], row["max_k"], row["head_dim"]
        group = self.groups.setdefault(key, {"calls": 0, "launches": 0, "errors": 0,
                                             "pv_true": 0, "pv_false": 0, "pv_absent": 0,
                                             "layers": set(), "compiled_hashes": set(),
                                             "compiled_num_warps": {}})
        group["calls"] += 1
        group["errors"] += int("error" in row or not row["launches"]
                               or any(not e.get("compiled_hash") for e in row["launches"]))
        if row["layer"] is not None:
            group["layers"].add(row["layer"])
        for entry in row["launches"]:
            group["launches"] += 1
            warps = entry.get("compiled", {}).get("num_warps")
            warp_key = str(warps) if type(warps) is int and warps > 0 else "unknown"
            histogram = group["compiled_num_warps"]
            histogram[warp_key] = histogram.get(warp_key, 0) + 1
            if entry["kwargs"].get("PV_ACCUMULATE", False):
                group["pv_true"] += 1
            else:
                group["pv_false"] += 1
            group["pv_absent"] += int("PV_ACCUMULATE" not in entry["kwargs"])
            if entry.get("compiled_hash"):
                group["compiled_hashes"].add(entry["compiled_hash"])

    def end(self):
        if self.in_flight:
            raise RuntimeError("Cannot end quality observation while attention calls are in flight")
        if self.owner.unified_attention is not self.wrapper or self.module.kernel_unified_attention is not self.terminal:
            raise RuntimeError("Another observer replaced an installed attention hook")
        self.owner.unified_attention = self.original
        self.module.kernel_unified_attention = self.original_terminal
        groups = []
        for (q, k, dim), group in self.groups.items():
            groups.append(dict(group, max_q=q, max_k=k, head_dim=dim, layers=sorted(group["layers"]),
                               distinct_layers=len(group["layers"]), compiled_hashes=sorted(group["compiled_hashes"])))
        result = self.info("end")
        result["summary"] = {key: sum(g[key] for g in groups) for key in ("calls", "launches", "errors")}
        result["summary"]["groups"] = groups
        try:
            self.write(dict(result, kind="end"))
        finally:
            self.stream.close()
        return result


def control(worker, action, tag=None):
    """Begin/end one serial quality sample; earlier performance work has no hook."""
    if action not in ("begin", "end") or not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", tag):
        raise ValueError("Expected begin/end and a safe, nonempty quality tag")
    state = getattr(worker, "_inferlab_quality_observer", None)
    if action == "begin":
        if state is not None:
            raise RuntimeError(f"Quality tag already active: {state.tag}")
        state = _Observer(worker, tag)
        result = state.begin()
        worker._inferlab_quality_observer = state
        return result
    if state is None or state.tag != tag:
        raise RuntimeError(f"No matching active quality tag: {tag}")
    result = state.end()
    worker._inferlab_quality_observer = None
    return result

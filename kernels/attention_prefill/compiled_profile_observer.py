"""Attach attention launch markers to an already-warm compiled worker for one profiled request."""
import functools
import os
from pathlib import Path
import re
import sys

from torch.profiler import record_function

from quality_observer import _Observer, _view


class CompiledObserver(_Observer):
    def __init__(self, worker, tag):
        super().__init__(worker, tag)
        root = Path(os.environ["INFERLAB_ATTN_STARTUP_DIR"]).resolve().parent
        self.path = root / "profile-calls" / tag / f"rank-{self.rank}.jsonl"

    def _wrapper(self):
        @functools.wraps(self.original)
        def observed(*args, **kwargs):
            self.sequence += 1
            self.in_flight += 1
            layer = sys._getframe(1).f_locals.get("layer")
            marker = f"inferlab_compiled/{self.tag}/r{self.rank}/c{self.sequence}"
            row = {"kind": "call", "tag": self.tag, "rank": self.rank, "pid": self.pid,
                   "source_sha256": self.sha, "call": self.sequence, "layer": self.layers.get(id(layer)),
                   "marker": marker, "max_q": None, "max_k": None, "head_dim": None, "launches": []}
            token = self.current.set(row)
            try:
                if row["layer"] is None:
                    raise RuntimeError("Unknown attention layer at the compiled backend alias")
                bound = self.signature.bind(*args, **kwargs)
                bound.apply_defaults()
                values = bound.arguments
                if not all(type(values[key]) is int for key in ("max_seqlen_q", "max_seqlen_k")):
                    raise ValueError("Expected host sequence lengths")
                row.update(max_q=values["max_seqlen_q"], max_k=values["max_seqlen_k"],
                           num_seqs=values["seqused_k"].shape[0], head_dim=values["q"].shape[-1],
                           views={key: _view(values[key]) for key in ("q", "k", "v", "out", "block_table")})
                row["softmax_scale"] = values["softmax_scale"]
                row["window_size"] = list(values["window_size"])
                with record_function(marker):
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


def control(worker, action, tag):
    if action not in ("begin", "end") or not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", tag):
        raise ValueError("Expected begin/end and a safe request tag")
    state = getattr(worker, "_inferlab_compiled_observer", None)
    if action == "begin":
        if state is not None or getattr(worker, "_inferlab_quality_observer", None) is not None:
            raise RuntimeError("An attention observer is already active")
        state = CompiledObserver(worker, tag)
        result = state.begin()
        worker._inferlab_compiled_observer = state
        return result
    if state is None or state.tag != tag:
        raise RuntimeError("No matching active compiled profile")
    result = state.end()
    worker._inferlab_compiled_observer = None
    return result

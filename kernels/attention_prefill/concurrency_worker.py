"""Diagnostic-only geometry sampling; normal startup and status remain uninstrumented."""
from contextvars import ContextVar
import functools
import re
import sys

from serving_worker import ServingWorker
from quality_observer import _Observer, _view


class ConcurrencyObserver(_Observer):
    def __init__(self, worker, tag):
        self.geometry_samples = {}
        self.extra_views = ContextVar("inferlab_c4_extra_views", default=None)
        super().__init__(worker, tag)

    def write(self, value):
        if value.get("kind") == "begin":
            value = dict(value, tensor_contents_read=True,
                         tensor_read_scope="cu_seqlens_q once per (num_seqs,total_q,max_q), diagnostic wave only")
        super().write(value)

    def _wrapper(self):
        original = super()._wrapper()

        @functools.wraps(self.original)
        def observed(*args, **kwargs):
            # The inherited wrapper identifies the vendor attention layer through
            # its caller's local variable. Preserve that variable across this frame.
            layer = sys._getframe(1).f_locals.get("layer")
            if layer is None:
                raise RuntimeError("Concurrency observation did not originate from an attention layer")
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            ns, total, max_q = values["seqused_k"].shape[0], values["q"].shape[0], values["max_seqlen_q"]
            key = f"s{ns}-q{total}-m{max_q}"
            extra = {"v": _view(values["v"]), "out": _view(values["out"]),
                     "geometry_sample_key": key, "query_lengths_sampled_now": key not in self.geometry_samples}
            if key not in self.geometry_samples:
                offsets = values["cu_seqlens_q"].detach().cpu().tolist()
                if (len(offsets) != ns + 1 or offsets[0] != 0 or any(type(v) is not int for v in offsets)
                        or any(a > b for a, b in zip(offsets, offsets[1:])) or offsets[-1] > total):
                    raise ValueError("Invalid diagnostic query offsets")
                lengths = [b - a for a, b in zip(offsets, offsets[1:])]
                if not lengths or max(lengths) > max_q:
                    raise ValueError("Query length sample exceeds the recorded maximum")
                self.geometry_samples[key] = {"cu_seqlens_q": offsets, "query_lengths": lengths,
                                              "num_seqs": ns, "total_q": total, "max_q": max_q}
                extra["first_geometry_sample"] = self.geometry_samples[key]
            # Same geometry can later have different per-sequence lengths. This key
            # references only its first sample; it never asserts later contents.
            token = self.extra_views.set(extra)
            try:
                return original(*args, **kwargs)
            finally:
                self.extra_views.reset(token)
        return observed

    def _record(self, row):
        extra = self.extra_views.get()
        if extra is None:
            raise RuntimeError("Missing concurrency diagnostic context")
        row.update(extra)
        super()._record(row)


class ConcurrencyWorker(ServingWorker):
    def inferlab_quality_trace(self, action, tag=None):
        if action == "status":
            return super().inferlab_quality_trace(action, tag)
        if action not in ("begin", "end") or not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", tag):
            raise ValueError("Expected begin/end and a safe observation tag")
        state = getattr(self, "_inferlab_quality_observer", None)
        if action == "begin":
            if state is not None:
                raise RuntimeError("An observer is already attached")
            state = ConcurrencyObserver(self, tag)
            result = state.begin()
            self._inferlab_quality_observer = state
            return result
        if state is None or state.tag != tag:
            raise RuntimeError("No matching observer is attached")
        result = state.end()
        self._inferlab_quality_observer = None
        return result

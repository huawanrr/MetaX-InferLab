"""Probe kernel-scoped MCPTI counters on an idle C500. Keep every API return."""
import argparse
import ctypes as c
import json
import sys
from pathlib import Path

import torch

from enumerate_counters import InitParams


class MetricValue(c.Union):
    _fields_ = [("u64", c.c_uint64), ("f64", c.c_double)]


def run(output, methods, description, metrics, prepare=None):
    rt = c.CDLL("libmcruntime.so")
    pti = c.CDLL("libmcpti.so")
    context = c.c_void_p()
    device = c.c_int()
    init = InitParams(c.sizeof(InitParams), None)
    report = {**description, "calls": [], "measurements": {}}

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    def api(name, *args):
        code = getattr(pti, name)(*args)
        msg = c.c_char_p()
        pti.mcptiGetResultString(code, c.byref(msg))
        report["calls"].append([name, code, msg.value.decode() if msg.value else None])
        save()
        return code == 0

    def attribute(fn, owner, attr, prefix=()):
        val = c.c_uint32()
        size = c.c_size_t(c.sizeof(val))
        ok = api(fn, *prefix, owner, attr, c.byref(size), c.byref(val))
        return val.value if ok else None

    def count_event(event, invoke):
        rec = {"event": event}
        if prepare:
            prepare()
        group = c.c_void_p()
        if not api("mcptiEventGroupCreate", context, c.byref(group), 0) or not group.value:
            rec["failure"] = "group creation"
            return rec
        enabled = False
        try:
            if not api("mcptiEventGroupAddEvent", group, event):
                return rec
            one = c.c_uint32(1)
            if not api("mcptiEventGroupSetAttribute", group, 1, c.c_size_t(4), c.byref(one)):
                return rec
            enabled = api("mcptiEventGroupEnable", group)
            if not enabled:
                return rec
            domain = attribute("mcptiEventGroupGetAttribute", group, 0)
            instances = attribute("mcptiEventGroupGetAttribute", group, 5)
            if domain is None or not instances:
                return rec
            total = attribute("mcptiDeviceGetEventDomainAttribute", domain, 3, (device,))
            rec.update(domain=domain, profiled_instances=instances, total_instances=total)
            if not total or not api("mcptiEventGroupResetAllEvents", group):
                return rec
            invoke()
            torch.cuda.synchronize()
            values = (c.c_uint64 * instances)()
            size = c.c_size_t(c.sizeof(values))
            if api("mcptiEventGroupReadEvent", group, 0, event, c.byref(size), values):
                rec["values"] = list(values[:size.value // 8])
                if len(rec["values"]) == instances and max(rec["values"]) < 2**64 - 2:
                    rec["normalized"] = sum(rec["values"]) * total // instances
            return rec
        finally:
            if enabled:
                api("mcptiEventGroupDisable", group)
            api("mcptiEventGroupDestroy", group)

    report["driver"] = {"ctx_get": rt.mcCtxGetCurrent(c.byref(context)), "context": bool(context),
                        "device_get": rt.mcDeviceGet(c.byref(device), 0)}
    if not context or not api("mcptiProfilerInitialize", c.byref(init)):
        save()
        return
    try:
        mode = api("mcptiSetEventCollectionMode", context, 1)
        report["kernel_mode"] = mode
        for name, invoke in methods.items():
            rows = report["measurements"][name] = {}
            for metric in metrics:
                start = len(report["calls"])
                rec = rows[metric] = {"events": [], "call_start": start}
                idx = c.c_uint()
                count = c.c_uint()
                if not api("mcptiMetricGetIdFromName", device, metric.encode(), c.byref(idx)):
                    continue
                if not api("mcptiMetricGetNumEvents", idx, c.byref(count)) or not count.value:
                    continue
                ids = (c.c_uint * count.value)()
                size = c.c_size_t(c.sizeof(ids))
                if not api("mcptiMetricEnumEvents", idx, c.byref(size), ids):
                    continue
                rec.update(metric_id=idx.value, required_event_ids=list(ids))
                if not mode:
                    continue
                rec["events"] = [count_event(i, invoke) for i in ids]
                if not all("normalized" in x for x in rec["events"]):
                    continue
                kind = attribute("mcptiMetricGetAttribute", idx, 4)
                evaluation = attribute("mcptiMetricGetAttribute", idx, 5)
                rec.update(kind=kind, evaluation=evaluation)
                if evaluation is None or not evaluation & 2:
                    continue
                values = (c.c_uint64 * len(ids))(*(r["normalized"] for r in rec["events"]))
                val = MetricValue()
                if api("mcptiMetricGetValue", device, idx, c.c_size_t(c.sizeof(ids)), ids,
                       c.c_size_t(c.sizeof(values)), values, c.c_uint64(0), c.byref(val)):
                    rec["value"] = val.f64 if kind in (0, 2) else val.u64
    finally:
        api("mcptiProfilerDeInitialize", c.byref(init))
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--kernels", type=Path, default=Path("kernels"))
    parser.add_argument("--tilelang", action="store_true")
    parser.add_argument("--stream-control", action="store_true",
                        help="Measure read/write events for known-size one-pass pointwise kernels")
    args = parser.parse_args()
    sys.path.insert(0, str(args.kernels.resolve()))
    torch.set_num_threads(2)
    torch.manual_seed(20261128)
    metrics = ["dram_read_bytes", "dram_write_bytes"]
    prepare = None
    if args.stream_control:
        sizes = (32, 128, 256)
        source = torch.arange(256 * 2**18, device="cuda", dtype=torch.float32)
        destination = torch.empty_like(source)
        scratch = torch.zeros(512 * 2**18, device="cuda", dtype=torch.float32)

        def prepare():
            scratch.add_(1)
            torch.cuda.synchronize()

        cases = {}
        for mib in sizes:
            count = mib * 2**18
            x, y = source[:count], destination[:count]
            cases[f"stream_{mib}_MiB"] = lambda x=x, y=y: torch.add(x, 1, out=y)
        description = {"dtype": "float32", "buffer_sizes_MiB": sizes, "scratch_MiB": 512,
                       "operator": "torch.add(source, 1, out=destination)", "device": torch.cuda.get_device_name()}
    else:
        from benchmark import rms_case
        cases, _, _, _ = rms_case(8192, args.tilelang)
        description = {"shape": [8192, 2816], "dtype": "bfloat16"}
        metrics.extend(("stall_memory_dependency", "stall_exec_dependency", "stall_pipe_busy"))
    for invoke in cases.values():
        invoke()
    torch.cuda.synchronize()
    run(args.output, cases, description, metrics, prepare)

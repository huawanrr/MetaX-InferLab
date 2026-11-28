"""Read MCPTI capabilities without starting a counter session or launching kernels."""
import argparse
import ctypes as ct
import json
from pathlib import Path


class InitParams(ct.Structure):
    _fields_ = [("size", ct.c_size_t), ("reserved", ct.c_void_p)]


def inventory():
    rt = ct.CDLL("libmcruntime.so")
    pti = ct.CDLL("libmcpti.so")
    device = ct.c_int()
    report = {"runtime_init": rt.mcInit(0), "device_get": rt.mcDeviceGet(ct.byref(device), 0)}
    if report["runtime_init"] or report["device_get"]:
        return report

    def status(code):
        value = ct.c_char_p()
        rc = pti.mcptiGetResultString(code, ct.byref(value))
        return {"code": code, "name": value.value.decode() if not rc and value.value else None}

    def ids(size_fn, enum_fn, owner):
        count = ct.c_uint32()
        rc = size_fn(owner, ct.byref(count))
        entry = {"count_api": status(rc), "count": count.value if rc == 0 else None}
        if rc or not count.value:
            return entry, []
        values = (ct.c_uint32 * count.value)()
        size = ct.c_size_t(ct.sizeof(values))
        rc = enum_fn(owner, ct.byref(size), values)
        entry["enumerate_api"] = status(rc)
        return entry, list(values[:size.value // ct.sizeof(ct.c_uint32)]) if not rc else []

    def names(attr_fn, indices):
        result = []
        for i in indices:
            buffer = ct.create_string_buffer(1024)
            size = ct.c_size_t(len(buffer))
            rc = attr_fn(i, 0, ct.byref(size), buffer)
            result.append({"id": i, "name": buffer.value.decode(errors="replace") if rc == 0 else None,
                           "status": status(rc)})
        return result

    version = ct.c_uint32()
    code = pti.mcptiGetVersion(ct.byref(version))
    report["version"] = {"api": status(code), "value": version.value if not code else None}
    options = InitParams(ct.sizeof(InitParams), None)
    init = pti.mcptiProfilerInitialize(ct.byref(options))
    report["profiler_initialize"] = status(init)
    dom, domains = ids(pti.mcptiDeviceGetNumEventDomains, pti.mcptiDeviceEnumEventDomains, device)
    for d in domains:
        entry, event_ids = ids(pti.mcptiEventDomainGetNumEvents, pti.mcptiEventDomainEnumEvents, d)
        entry["events"] = names(pti.mcptiEventGetAttribute, event_ids)
        dom[str(d)] = entry
    report["domains"] = dom
    metrics, indices = ids(pti.mcptiDeviceGetNumMetrics, pti.mcptiDeviceEnumMetrics, device)
    metrics["metrics"] = names(pti.mcptiMetricGetAttribute, indices)
    report["metrics"] = metrics
    if not init:
        report["profiler_deinitialize"] = status(pti.mcptiProfilerDeInitialize(ct.byref(options)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(inventory(), indent=2) + "\n")

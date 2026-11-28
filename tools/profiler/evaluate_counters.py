"""Apply the installed MCPTI metric evaluator to saved per-instance hardware events."""
import argparse
import ctypes as c
import json
from pathlib import Path


class MetricValue(c.Union):
    _fields_ = [("u64", c.c_uint64), ("f64", c.c_double)]


def evaluate(raw):
    runtime = c.CDLL("libmcruntime.so")
    if runtime.mcInit(0):
        raise RuntimeError("mcInit failed")
    pti = c.CDLL("libmcpti.so")

    def value(row, counts):
        ids = (c.c_uint * len(counts))(*row["required_event_ids"])
        values = (c.c_uint64 * len(counts))(*counts)
        result = MetricValue()
        rc = pti.mcptiMetricGetValue(0, row["metric_id"], c.c_size_t(c.sizeof(ids)), ids,
                                     c.c_size_t(c.sizeof(values)), values, c.c_uint64(0),
                                     c.byref(result))
        if rc:
            raise RuntimeError(f"mcptiMetricGetValue returned {rc}")
        return result.f64 if row["kind"] in (0, 2) else result.u64

    out = {"duration_arg_ns": 0, "device": 0, "per_instance": {}, "synthetic_input_controls": {}}
    for method, rows in raw["measurements"].items():
        results = out["per_instance"][method] = {}
        for name, row in rows.items():
            if row.get("evaluation") != 1 or not all("values" in r for r in row["events"]):
                continue
            columns = [r["values"] for r in row["events"]]
            instances = [value(row, counts) for counts in zip(*columns, strict=True)]
            rec = results[name] = {"values": instances}
            if name in {"dram_read_bytes", "dram_write_bytes"}:
                rec["sum"] = sum(instances)
            if name not in out["synthetic_input_controls"]:
                out["synthetic_input_controls"][name] = {
                    str(n): value(row, [n] * len(columns)) for n in (0, 100)
                }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(json.loads(args.input.read_text())), indent=2) + "\n")

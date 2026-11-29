"""Take a read-only, live TP2 placement snapshot. Use a new output file for each snapshot."""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


COMPAT_SHA = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_status(directory):
    fields = dict(line.split(":", 1) for line in (directory / "status").read_text().splitlines() if ":" in line)
    return {key: fields[key].strip() for key in
            ("Name", "State", "Pid", "Tgid", "NSpid", "Cpus_allowed_list", "Mems_allowed_list")}


def task_stat(directory):
    # proc_pid_stat(5) fields 22 and 39. Field 2 can itself contain spaces or parentheses.
    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    return {"start_ticks": int(fields[19]), "last_cpu": int(fields[36])}


def numa_residency(lines):
    pages = Counter()
    sizes = defaultdict(Counter)
    policies = Counter()
    mappings = 0
    for line in lines:
        words = line.split()
        if not words:
            continue
        mappings += 1
        policies[words[1]] += 1
        size = next((w.split("=", 1)[1] for w in words if w.startswith("kernelpagesize_kB=")), "unreported")
        for word in words:
            match = re.fullmatch(r"N(\d+)=(\d+)", word)
            if match:
                node, count = match[1], int(match[2])
                pages[node] += count
                sizes[size][node] += count
    if not mappings or not pages:
        raise ValueError("No process memory residency in /proc/PID/numa_maps")
    return {"mappings": mappings, "mapping_policy_counts": dict(policies),
            "resident_pages_by_node": dict(pages), "pages_by_kernelpagesize_kB_and_node": dict(sizes)}


def parse_processes(raw):
    header = re.search(r"^\|\s*GPU\s+PID\s+Process Name\s+GPU Memory\s*\|", raw, re.M)
    if not header or "End of Log" not in raw:
        raise ValueError("Missing mx-smi 2.3.4 process table")
    rows = []
    for line in raw[header.end():].splitlines():
        if not re.match(r"^\|\s*\d", line):
            continue
        match = re.fullmatch(r"\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|\s*", line)
        if not match:
            raise ValueError(f"Unrecognized mx-smi process row: {line}")
        rows.append({"gpu": int(match[1]), "pid": int(match[2]), "process_name": match[3],
                     "gpu_memory_mib": int(match[4])})
    return rows


def parse_pci_table(raw):
    # The second column identifies the physical GPU. Board number is a separate field.
    pattern = (r"^\|\s*\d+\s+[^|]+\|\s*(\d+)\s+[^|]*\|\s*"
               r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s*\|")
    rows = re.findall(pattern, raw, re.M)
    if not rows or len({int(g) for g, _ in rows}) != len(rows) or len({b.lower() for _, b in rows}) != len(rows):
        raise ValueError("Missing or ambiguous mx-smi GPU ordinal to PCI mapping")
    return {int(g): b.lower() for g, b in rows}


def link_types(raw, devices):
    header, = [s for s in raw.splitlines() if "Node Affinity" in s and "CPU Affinity" in s]
    ids = [int(n) for n in re.findall(r"\bGPU(\d+)\b", header)]
    links = {}
    for source, dest in (devices, devices[::-1]):
        line, = [s for s in raw.splitlines() if re.match(fr"^GPU{source}\s", s)]
        links[f"{source}->{dest}"] = line.split()[1 + ids.index(dest)]
    return links


def smi(report, key, *options):
    argv = ["mx-smi", *options]
    row = {"argv": argv, "utc": utc()}
    report["commands"][key] = row
    p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=20)
    row.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    if p.returncode:
        raise RuntimeError(f"{argv} exited {p.returncode}")
    return p.stdout


def startup_records(root, expected_sha):
    folders = [p for p in (root / "provenance", root / "startup") if list(p.glob("rank-*.json"))]
    if len(folders) != 1:
        raise ValueError("Expected exactly one rank provenance directory under the run directory")
    paths = sorted(folders[0].glob("rank-*.json"))
    if [p.name for p in paths] != ["rank-0.json", "rank-1.json"]:
        raise ValueError("Expected exactly two worker startup files")
    rows = [json.loads(p.read_bytes()) for p in paths]
    if [r["rank"] for r in rows] != [0, 1] or len({r["pid"] for r in rows}) != 2:
        raise ValueError("Worker rank or PID mismatch")
    if any(len(r["layers"]) != 60 or len(set(r["layers"])) != 60 for r in rows) or set(rows[0]["layers"]) != set(rows[1]["layers"]):
        raise ValueError("Expected the same 60 Gemma Attention layers on both TP ranks")
    source = Path(rows[0]["source"])
    if (any(r["source_sha256"] != expected_sha or Path(r["source"]) != source for r in rows)
            or hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha
            or rows[0]["backend_sha256"] != rows[1]["backend_sha256"]):
        raise ValueError("Startup attention source or backend mismatch")
    return list(zip(paths, rows))


def placement(record, startup_file, device, process_rows, pci, server_pid):
    pid = record["pid"]
    if type(pid) is not int or pid <= 1:
        raise ValueError("Invalid worker PID")
    proc = Path("/proc", str(pid))
    identity = task_stat(proc)
    status = read_status(proc)
    session = os.getsid(pid)
    if status["State"].startswith("Z") or int(status["Pid"]) != pid or int(status["Tgid"]) != pid:
        raise ValueError(f"PID {pid} is not a live process leader")
    if server_pid is not None and session != server_pid:
        raise ValueError(f"PID {pid} does not belong to the recorded server session")
    # Prefer direct command-PID evidence; NSpid is retained for diagnosing namespace mismatches.
    selected = [r for r in process_rows if r["pid"] == pid]
    if len(selected) != 1 or selected[0]["gpu"] != device or selected[0]["gpu_memory_mib"] <= 0:
        raise ValueError(f"Worker PID {pid} must appear once on physical GPU {device}; observed {selected}")
    threads, vanished = [], []
    for task in sorted((proc / "task").iterdir(), key=lambda p: int(p.name)):
        try:
            thread = read_status(task)
            thread.update(task_stat(task))
        except FileNotFoundError:
            vanished.append(int(task.name))
            continue
        if int(thread["Tgid"]) != pid or int(thread["Pid"]) != int(task.name):
            raise ValueError("Worker thread identity changed during snapshot")
        threads.append(thread)
    if not any(int(t["Pid"]) == pid for t in threads):
        raise ValueError("Main thread disappeared during snapshot")
    raw_maps = (proc / "numa_maps").read_bytes()
    residency = numa_residency(raw_maps.decode(errors="replace").splitlines())
    residency["raw_gzip_base64"] = base64.b64encode(gzip.compress(raw_maps, mtime=0)).decode("ascii")
    residency["raw_sha256"] = hashlib.sha256(raw_maps).hexdigest()
    if task_stat(proc)["start_ticks"] != identity["start_ticks"]:
        raise ValueError("Worker PID was recycled during snapshot")
    return {"rank": record["rank"], "pid": pid, "linux_session": session, **identity,
            "startup_record": str(startup_file), "startup_sha256": hashlib.sha256(startup_file.read_bytes()).hexdigest(),
            "attention_source": record["source"], "source_sha256": record["source_sha256"],
            "backend_sha256": record["backend_sha256"], "layer_count": 60, "physical_gpu": device,
            "gpu_process": selected[0], "pci": pci, "status": status, "threads": threads,
            "vanished_tids_during_snapshot": vanished, "numa_maps": residency}


def collect(args, report):
    process_raw = smi(report, "processes", "--show-process")
    device_raw = smi(report, "devices")
    topology_raw = smi(report, "topology", "topo", "-m")
    process_rows = parse_processes(process_raw)
    report["process_rows"] = process_rows
    pci_table = parse_pci_table(device_raw)
    report["gpu_to_pci"] = pci_table
    report["selected_links"] = link_types(topology_raw, args.devices)
    report["observer_status"] = read_status(Path("/proc/self"))
    observer = report["observer_status"]
    report["placement_policy"] = {"observer_sets_affinity": False, "expected_inherited_cpu_list": "0-127",
                                  "expected_inherited_mem_list": "0-1",
                                  "observer_has_expected_lists": (observer["Cpus_allowed_list"], observer["Mems_allowed_list"])
                                  == ("0-127", "0-1"),
                                  "last_cpu_source": "/proc/PID/task/TID/stat field 39 at observation time",
                                  "resident_pages_scope": "Per process; shared host pages may occur in both ranks."}
    pidfile = args.run_dir / "server/server.pid"
    server_pid = int(pidfile.read_text()) if pidfile.is_file() else None
    report["server_pid"] = server_pid
    for (path, row), device in zip(startup_records(args.run_dir, args.expected_sha), args.devices, strict=True):
        bdf = pci_table[device]
        sysfs = Path("/sys/bus/pci/devices", bdf)
        pci = {k: (sysfs / k).read_text().strip() for k in ("vendor", "device", "numa_node", "local_cpulist")}
        pci.update(bdf=bdf, sysfs=str(sysfs))
        report["workers"].append(placement(row, path, device, process_rows, pci, server_pid))
    pids = {w["pid"] for w in report["workers"]}
    report["other_processes_on_selected_gpus"] = [r for r in process_rows if r["gpu"] in args.devices and r["pid"] not in pids]
    report["affinity_differences"] = [
        {"rank": w["rank"], "tid": int(t["Pid"]), "cpu_list": t["Cpus_allowed_list"],
         "mem_list": t["Mems_allowed_list"]} for w in report["workers"] for t in w["threads"]
        if (t["Cpus_allowed_list"], t["Mems_allowed_list"]) != ("0-127", "0-1")
    ]
    if report["other_processes_on_selected_gpus"]:
        raise ValueError("An additional process is using an experimental GPU; see the archived process rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--devices", required=True, help="Physical ordinals in rank order, e.g. 0,2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-sha", choices=(COMPAT_SHA,), default=COMPAT_SHA)
    args = parser.parse_args()
    if not re.fullmatch(r"\d+,\d+", args.devices):
        parser.error("--devices must give two distinct physical GPU ordinals")
    args.devices = list(map(int, args.devices.split(",")))
    if args.devices[0] == args.devices[1]:
        parser.error("--devices must give two distinct physical GPU ordinals")
    report = {"ok": False, "started_utc": utc(), "requested_devices_in_rank_order": args.devices,
              "expected_attention_sha256": args.expected_sha, "commands": {}, "workers": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        try:
            collect(args, report)
            report["ok"] = True
        except Exception as exc:
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            report["finished_utc"] = utc()
            json.dump(report, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()

"""Capture device and package facts without exporting host identifiers or credentials."""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def command(*args):
    if not shutil.which(args[0]):
        return {"available": False}
    result = subprocess.run(args, text=True, capture_output=True, timeout=30)
    return {"exit": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def package(name):
    try:
        d = md.distribution(name)
    except md.PackageNotFoundError:
        return None
    result = {"version": d.version}
    direct = json.loads(d.read_text("direct_url.json") or "{}")
    if "vcs_info" in direct:
        result["commit"] = direct["vcs_info"].get("commit_id")
    return result


def textfile(p):
    return p.read_text().strip() if p.is_file() else None


def main():
    devices = []
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        devices.append({"index": i, "model": prop.name, "memory_bytes": prop.total_memory,
                        "peer_access": [torch.cuda.can_device_access_peer(i, j) if i != j else None
                                        for j in range(torch.cuda.device_count())]})
    pci = []
    s = command("mx-smi")
    bus_addresses = re.findall(r"\b[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d\b", s.get("stdout", ""))
    for address in dict.fromkeys(bus_addresses):
        p = Path("/sys/bus/pci/devices") / address
        pci.append({"bdf": address, "vendor": textfile(p/"vendor"), "device": textfile(p/"device"),
                    "numa_node": textfile(p/"numa_node"), "local_cpus": textfile(p/"local_cpulist")})
    capacities = [int(x) for x in re.findall(r"\d+\s*/\s*(\d+)\s*MiB", s.get("stdout", ""))]
    for device, capacity in zip(devices, capacities):
        device["mx_smi_total_mib"] = capacity
    versions = {}
    for key, pattern in {"driver": r"(?:Driver|KMD) Version\s*:\s*([\w.]+)",
                         "maca":r"MACA Version\s*:\s*([\w.]+)",
                         "mx-smi":r"mx-smi\s+version\s*:\s*([\w.]+)"}.items():
        m = re.search(pattern,s.get("stdout",""),re.I)
        versions[key] = m[1] if m else None
    cpu = command("lscpu").get("stdout", "")
    cpu = {k.strip(): v.strip() for line in cpu.splitlines() if ":" in line
           for k, v in [line.split(":",1)] if k.strip() in {"Architecture","CPU(s)","Model name","Socket(s)","NUMA node(s)"}}
    primary = Path(md.distribution("vllm").locate_file("vllm"))
    sources = ["v1/core/kv_cache_manager.py","v1/core/kv_cache_utils.py","model_executor/models/gemma4.py",
               "v1/attention/ops/triton_unified_attention.py"]
    version_names = ("torch","vllm","vllm-metax","transformers","mcoplib","triton","tilelang","nixl",
                     "deep-ep","mooncake-transfer-engine","oneflow")
    print(json.dumps({"collected_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                      "os": platform.freedesktop_os_release().get("PRETTY_NAME"),"cpu":cpu,
                      "runtime":versions,"sdk_path": os.path.realpath("/opt/maca"),
                      "gpu":devices,"pci":pci,"topology":command("mx-smi","topo","-m"),
                      "numa_cpus":{p.name:textfile(p/"cpulist") for p in sorted(Path("/sys/devices/system/node").glob("node[0-9]*"))},
                      "numactl_available":bool(shutil.which("numactl")), "lspci_available":bool(shutil.which("lspci")),
                      "infiniband_dev": Path("/dev/infiniband").exists(),
                      "mccl_libraries":[p.name for p in sorted(Path("/opt/maca/lib").glob("libmccl.so*"))],
                      "packages":{name: package(name) for name in version_names},
                      "source_sha256":{s:hashlib.sha256((primary/s).read_bytes()).hexdigest() for s in sources if (primary/s).is_file()},
                      "image_digest":None},indent=2))


if __name__ == "__main__":
    main()

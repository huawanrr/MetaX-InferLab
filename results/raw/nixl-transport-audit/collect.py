"""Read local logs and enumerate UCX components. No GPU contexts or transfer requests."""
import argparse
import ast
import ctypes as ct
import hashlib
import importlib.metadata as metadata
import json
import os
import queue
import re
import subprocess
import sysconfig
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, check=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enum_components(wheel):
    uct = ct.CDLL(str(next(wheel.glob("libuct-*.so*"))))
    ucp = ct.CDLL(str(next(wheel.glob("libucp-*.so*"))))
    ucp.ucp_get_version_string.restype = ct.c_char_p

    class Attr(ct.Structure):
        # Only UCT_COMPONENT_ATTR_FIELD_NAME is requested (mask=1).
        _fields_ = [("mask", ct.c_uint64), ("name", ct.c_char * 16), ("reserved", ct.c_byte * 128)]

    components = ct.POINTER(ct.c_void_p)()
    n = ct.c_uint()
    rc = uct.uct_query_components(ct.byref(components), ct.byref(n))
    result = {"ucp_version": ucp.ucp_get_version_string().decode(), "query_rc": rc, "components": []}
    if not rc:
        for i in range(n.value):
            attr = Attr(mask=1)
            rc = uct.uct_component_query(ct.c_void_p(components[i]), ct.byref(attr))
            result["components"].append({"name": attr.name.decode(), "rc": rc})
        uct.uct_release_component_list(components)
    maps = Path("/proc/self/maps").read_text().splitlines()
    result["loaded_uct_modules"] = sorted({Path(x.split()[-1]).name for x in maps if "/ucx/libuct_" in x})
    return result


def error_path(source):
    cls = next(n for n in ast.parse(source.read_text()).body if getattr(n, "name", "") == "NixlBaseConnectorWorker")
    method = next(n for n in cls.body if getattr(n, "name", "") == "_handle_failed_transfer")
    module = ast.Module(body=[method], type_ignores=[])
    ns = {}
    exec(compile(module, str(source), "exec"), ns)
    controls = []
    for hma, groups in ((False, [[10, 11]]), (True, [[10, 11], [20, 21]])):
        released, failures = [], []
        w = NS(_recving_metadata={"probe": NS(local_block_ids=groups)}, _is_hma_required=hma,
               _failed_recv_reqs=queue.Queue(), _invalid_block_ids=queue.Queue(),
               nixl_wrapper=NS(release_xfer_handle=released.append),
               xfer_stats=NS(record_failed_transfer=lambda: failures.append(1)))
        ns["_handle_failed_transfer"](w, "probe", 7)
        controls.append(dict(hybrid=hma, invalid_groups=[sorted(g) for g in w._invalid_block_ids.queue],
                             failed_request=list(w._failed_recv_reqs.queue), release_calls=released,
                             failed_counter_calls=len(failures)))
    return {"method_lines": [method.lineno, method.end_lineno], "mock_dependencies": True, "cases": controls}


def main(run):
    site = Path(sysconfig.get_paths()["purelib"])
    lib = site / "nixl.libs"
    connector = site / "vllm/distributed/kv_transfer/kv_connector/v1/nixl"
    vllm = site / "vllm"
    names = ["distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py",
             "distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py",
             "distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py",
             "config/kv_transfer.py", "v1/core/sched/scheduler.py"]
    plugin = site / ".nixl.mesonpy.libs/plugins/libplugin_UCX.so"
    binaries = [plugin, next(lib.glob("libucp-*.so*")), next(lib.glob("libuct-*.so*")),
                lib/"ucx/libuct_maca.so", lib/"ucx/libuct_ib.so"]
    versions = ("nixl", "vllm", "vllm-metax")
    stacks = (run/"prefill/stderr.log").read_text(errors="replace")
    rx = r'File "/workspace/communication/ucx/(.*?)", line (\d+), in (\w+)'
    decoded = Counter(re.findall(rx, stacks))
    decode = (run/"decode/stdout.log").read_text(errors="replace")
    producer = (run/"prefill/stdout.log").read_text(errors="replace")
    queue_error = re.compile(r"\(Worker_TP(\d+) .*?nixlRemoteDisconnectError: NIXL_ERR_REMOTE_DISCONNECT")
    devs = command("ibv_devinfo", "-l")
    status = dict(versions={p: metadata.version(p) for p in versions}, probe_gpu_visibility=os.environ["CUDA_VISIBLE_DEVICES"],
                  distribution="packaged UCX from site-packages/nixl.libs", components=enum_components(lib),
                  device_nodes_directory=Path("/dev/infiniband").is_dir(),
                  sysfs_hca_names=sorted(p.name for p in Path("/sys/class/infiniband").glob("*")),
                  ibv_devinfo_l={"rc": devs.returncode, "output": (devs.stdout+devs.stderr).strip()},
                  sdk_ucx_version_output=command("/opt/maca/ucx/bin/ucx_info", "-v").stdout.splitlines(),
                  source_sha256={n: digest(vllm/n) for n in names}, binaries={},
                  historical_logs={"prefill_stderr_sha256": digest(run/"prefill/stderr.log"),
                      "prefill_stdout_sha256": digest(run/"prefill/stdout.log"),
                      "decode_stdout_sha256": digest(run/"decode/stdout.log"),
                      "signal_11_invalid_permissions": stacks.count("Segmentation fault: invalid permissions"),
                      "ucx_frames": [dict(path=p, line=int(n), function=f, appearances=c)
                                     for (p,n,f),c in decoded.items()],
                      "prefill_registration_ranks": re.findall(r"\(Worker_TP(\d+) .*?Registering KV_Caches.*?use_host_buffer: False",producer),
                      "decode_logged_failure_policy": sorted(set(re.findall(r"kv_load_failure_policy='(\w+)'", decode))),
                      "consumer_peer_disconnect_ranks": queue_error.findall(decode)},
                  isolated_error_path=error_path(connector/"base_worker.py"))
    for f in binaries:
        elf = command("readelf", "-d", str(f)).stdout
        deps = command("ldd", str(f)).stdout
        status["binaries"][f.name] = {"sha256": digest(f), "needed": re.findall(r"\(NEEDED\).*?\[(.*?)\]", elf),
                                      "missing_dependencies": [s.strip() for s in deps.splitlines() if "not found" in s]}
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("failed_run", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Use CUDA_VISIBLE_DEVICES='' for this CPU-only collection")
    print(json.dumps(main(args.failed_run), indent=2))

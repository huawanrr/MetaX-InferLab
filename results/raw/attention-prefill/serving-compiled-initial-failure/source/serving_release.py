"""Stop the identified arm and observe the port and C500 process table within one deadline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

STOP = Path(__file__).resolve().parents[2] / "scripts/vllm_process.py"


def release(directory, port, timeout=35):
    if not 0 < timeout <= 35:
        raise ValueError("Release deadline must be in (0, 35] seconds")
    started = time.monotonic()
    deadline = started + timeout
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "port": port,
               "gpu_ordinals": [0, 1, 2, 3], "timeout_s": timeout, "samples": []}

    def command(argv, command_timeout):
        try:
            out = subprocess.run(argv, capture_output=True, timeout=command_timeout)
            return {"returncode": out.returncode, "stdout": out.stdout.decode(errors="replace"),
                    "stderr": out.stderr.decode(errors="replace")}
        except subprocess.TimeoutExpired as error:
            return {"timeout": True, "stdout": (error.stdout or b"").decode(errors="replace"),
                    "stderr": (error.stderr or b"").decode(errors="replace")}
        except OSError as error:
            return {"error": str(error)}

    # The existing pidfd implementation verifies recorded process identity.
    # Reserve time for one final read even if the stop helper hangs.
    stop = command([sys.executable, str(STOP), "stop", str(directory / "server")], max(timeout-1, timeout/2))
    receipt["stop"] = stop
    released = False
    while time.monotonic() < deadline:
        sample = {}
        # Use the same reuse/bind/listen contract as start_vllm.sh. A port with
        # a live listener or a conflicting bind must stay unavailable.
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
            sample["port_available"] = True
        except OSError as error:
            sample.update(port_available=False, port_error=str(error))
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            receipt["samples"].append(sample)
            break
        snapshot = command(["mx-smi", "--show-process"], min(3., remaining))
        sample["mx_smi"] = snapshot
        sample["no_gpu_processes"] = snapshot.get("returncode") == 0 and any(
            line.strip(" |\t\r").lower() == "no process found" for line in snapshot.get("stdout", "").splitlines())
        sample["elapsed_s"] = time.monotonic()-started
        receipt["samples"].append(sample)
        if sample["port_available"] and sample["no_gpu_processes"]:
            released = True
            break
        time.sleep(min(1., max(0., deadline-time.monotonic())))
    receipt.update(released=released, elapsed_s=time.monotonic()-started,
                   finished_utc=datetime.now(timezone.utc).isoformat(),
                   ok=stop.get("returncode") == 0 and released)
    path = directory / "release.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt["ok"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    raise SystemExit(0 if release(args.directory, args.port) else 1)

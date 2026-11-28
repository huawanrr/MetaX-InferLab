"""Launch a local vLLM server and stop only the process owned by that run."""

import argparse
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys


def proc_identity(pid):
    # comm is parenthesised and may itself contain spaces or parentheses.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": pid,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "start_ticks": int(fields[19]),  # /proc/PID/stat field 22
    }


def launch(run):
    with (run / "stdout.log").open("wb") as stdout, (run / "stderr.log").open("wb") as stderr:
        server = subprocess.Popen(["bash", str(run / "command.sh")], stdin=subprocess.DEVNULL,
                                  stdout=stdout, stderr=stderr, start_new_session=True)
    try:
        pending_identity = run / "server-identity.pending"
        pending_identity.write_text(json.dumps(proc_identity(server.pid)) + "\n")
        pending_identity.replace(run / "server-identity.json")
        # Publish the PID last so a normal caller always sees a complete identity.
        pending_pid = run / "server.pid.pending"
        pending_pid.write_text(f"{server.pid}\n")
        pending_pid.replace(run / "server.pid")
    except BaseException:
        # This is still our own unreaped direct child; PID reuse is impossible.
        server.terminate()
        server.wait(timeout=30)
        raise
    print(server.pid)


def legacy_owner(run, pid):
    # Earlier launchers used setsid + exec and redirected both streams to the
    # run directory. Check the actual open files, even for duplicate model names.
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    serving = any(os.path.basename(arg) == b"vllm" and next_arg == b"serve"
                  for arg, next_arg in zip(argv, argv[1:]))
    return serving and all(os.path.samefile(f"/proc/{pid}/fd/{fd}", run / name)
                           for fd, name in ((1, "stdout.log"), (2, "stderr.log")))


def stop(run):
    if not all((hasattr(os, "pidfd_open"), hasattr(signal, "pidfd_send_signal"))):
        # The vendor Conda Python can omit Linux pidfd bindings at build time.
        # Use the distro interpreter for this stdlib-only operation.
        system_python = Path("/usr/bin/python3")
        if not os.access(system_python, os.X_OK) or system_python.samefile(sys.executable):
            raise RuntimeError("Stopping the server requires Python with Linux pidfd bindings")
        os.execv(system_python, [str(system_python), str(Path(__file__).resolve()), "stop", str(run)])
    pid = int((run / "server.pid").read_text())
    if pid < 2:
        raise RuntimeError(f"Invalid server PID in {run}")
    try:
        handle = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        poll = select.poll()
        poll.register(handle, select.POLLIN)
        if poll.poll(0):
            return
        marker = run / "server-identity.json"
        try:
            same_server = (json.loads(marker.read_text()) == proc_identity(pid)
                           if marker.exists() else legacy_owner(run, pid))
            owns_group = os.getpgid(pid) == pid
        except (FileNotFoundError, ProcessLookupError):
            if poll.poll(0):
                return
            raise
        if not (same_server and owns_group):
            raise RuntimeError(f"PID {pid} is not the recorded server for {run}")
        # pidfd remains bound to this process if the numeric PID is recycled.
        try:
            signal.pidfd_send_signal(handle, signal.SIGTERM)
        except ProcessLookupError:
            return
        if not poll.poll(30_000):
            raise RuntimeError(f"vLLM did not exit after TERM: PID {pid}")
    finally:
        os.close(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "stop"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    (launch if args.action == "launch" else stop)(args.run.resolve())

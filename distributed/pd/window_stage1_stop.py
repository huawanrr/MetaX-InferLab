import argparse
import json
import os
from pathlib import Path
import select
import signal
import socket
import sys
import time


def stop_proxy(run, proc_identity):
    pid_path = run / "proxy.pid"
    if not pid_path.exists():
        return
    pid = int(pid_path.read_text())
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if poll.poll(0):
            return
        identity = json.loads((run / "proxy-identity.json").read_text())
        group = os.getpgid(pid) == pid
        owned_log = os.path.samefile(f"/proc/{pid}/fd/1", run / "proxy.log")
        if not (identity == proc_identity(pid) and group and owned_log):
            raise RuntimeError("Refusing to stop a different proxy process")
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not poll.poll(30_000):
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            if not poll.poll(5_000):
                raise RuntimeError("Owned proxy is still alive")
    finally:
        os.close(fd)


def listening(ports):
    result = []
    for p in ports:
        with socket.socket() as client:
            client.settimeout(0.3)
            if client.connect_ex(("127.0.0.1", p)) == 0:
                result.append(p)
    return result


def main():
    parser = argparse.ArgumentParser(description="Stop the verified processes of one PD window run")
    parser.add_argument("run", type=Path)
    parser.add_argument("scripts", type=Path)
    parser.add_argument("ports", nargs="+", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.scripts))
    from vllm_process import proc_identity, stop

    errors = []
    for name in ("proxy", "prefill", "decode"):
        try:
            if name == "proxy":
                stop_proxy(args.run, proc_identity)
            elif (args.run / name / "server.pid").exists():
                stop(args.run / name)
        except Exception as error:
            errors.append(f"{name}: {type(error).__name__}: {error}")
    deadline = time.monotonic() + 35
    while True:
        active = listening(args.ports)
        if not active or time.monotonic() >= deadline:
            break
        time.sleep(1)
    (args.run / "port-release.json").write_text(json.dumps(
        {"ports": args.ports, "still_listening": active, "cleanup_errors": errors}) + "\n")
    return int(bool(active or errors))


if __name__ == "__main__":
    raise SystemExit(main())

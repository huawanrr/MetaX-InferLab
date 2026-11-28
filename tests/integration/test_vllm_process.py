"""Linux-only lifecycle regression. Uses mock CLI binaries and opens no GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open"), "requires Linux pidfds")
class LocalServerLifecycle(unittest.TestCase):
    def test_custom_model_and_legacy_ownership(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fakebin = root / "bin"
            fakebin.mkdir()
            for name, body in {
                "mx-smi": "#!/bin/sh\nexit 0\n",
                "python3": '#!/bin/sh\ncase "$2" in "import importlib.metadata as m;"*) exit 0;; esac\n'
                           + f'exec "{sys.executable}" "$@"\n',
                "vllm": f"#!{sys.executable}\nimport time\nprint('ready', flush=True)\ntime.sleep(40)\n",
            }.items():
                path = fakebin / name
                path.write_text(body)
                path.chmod(0o755)
            env = dict(os.environ, PATH=f"{fakebin}:{os.environ['PATH']}")

            def command(name, *args, check=True):
                return subprocess.run(["bash", SCRIPTS / name, *args], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, timeout=10, check=check)

            for mode in ("identity", "legacy"):
                with self.subTest(mode=mode):
                    run = root / mode
                    command("start_vllm.sh", run, "0", "0", root / "weights elsewhere", "test", "1")
                    marker = run / "server-identity.json"
                    identity = json.loads(marker.read_text())
                    try:
                        deadline = time.monotonic() + 3
                        while "ready" not in (run / "stdout.log").read_text() and time.monotonic() < deadline:
                            time.sleep(0.02)
                        self.assertIn("ready", (run / "stdout.log").read_text())
                        if mode == "identity":
                            marker.write_text(json.dumps(dict(identity, start_ticks=identity["start_ticks"] + 1)))
                            rejected = command("stop_vllm.sh", run, check=False)
                            self.assertNotEqual(rejected.returncode, 0)
                            self.assertIn("not the recorded server", rejected.stderr)
                            marker.write_text(json.dumps(identity))
                        else:
                            marker.unlink()
                            other = root / "another-run"
                            other.mkdir()
                            for name in ("stdout.log", "stderr.log"):
                                (other / name).touch()
                            (other / "server.pid").write_text(str(identity["pid"]))
                            rejected = command("stop_vllm.sh", other, check=False)
                            self.assertNotEqual(rejected.returncode, 0)
                            self.assertIn("not the recorded server", rejected.stderr)
                        # Both rejected stops leave the original detached process alive.
                        os.kill(identity["pid"], 0)
                    finally:
                        if mode == "identity":
                            marker.write_text(json.dumps(identity))
                        command("stop_vllm.sh", run)
                    command("stop_vllm.sh", run)  # a second stop is harmless


if __name__ == "__main__":
    unittest.main()

"""Exercise the serving A/B client over local HTTP without a model or accelerator."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import tempfile
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from serving_compare import compare, fixture, ids_hash, INPUTS, MODEL, run, SOURCES, wave
from serving_release import release


def check_release(root):
    empty = b"|    no process found    |\n"
    with socket.socket() as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen()
        calls = []

        def fake(argv, **kwargs):
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, empty if argv[0] == "mx-smi" else b"", b"")

        busy = root / "release-foreign-port"
        busy.mkdir()
        with patch("serving_release.subprocess.run", side_effect=fake):
            assert not release(busy, port, timeout=.2)
        failed = json.loads((busy / "release.json").read_bytes())
        assert not failed["samples"][-1]["port_available"] and failed["samples"][-1]["no_gpu_processes"]
        assert failed["elapsed_s"] < .8 and all(argv[0] == "mx-smi" for argv in calls[1:])
        # The listener still accepts connections after the failed release.
        with socket.create_connection(("127.0.0.1", port), timeout=.2):
            conn, _ = listener.accept()
            conn.close()
    ok = root / "release-after-delay"
    ok.mkdir()
    results = [subprocess.CompletedProcess([], 0, data, b"") for data in
               (b"", b"| worker 123 |\n", empty)]
    with patch("serving_release.subprocess.run", side_effect=results):
        assert release(ok, port, timeout=2.5)
    receipt = json.loads((ok / "release.json").read_bytes())
    assert [sample["no_gpu_processes"] for sample in receipt["samples"]] == [False, True]
    assert receipt["samples"][-1]["port_available"] and receipt["ok"]


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply(json.dumps({"data": [{"id": MODEL, "max_model_len": 33280}]}).encode())
        elif self.path == "/metrics":
            lines = ['vllm:cache_config_info{enable_prefix_caching="True"} 1']
            lines.extend(f'vllm:prompt_tokens_by_source_total{{source="{k}"}} {v}'
                         for k, v in self.server.counters.items())
            self.reply("\n".join(lines).encode(), "text/plain")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.reply(b'{"tokens":[11,22,33,55]}')
            return
        mode = self.server.mode
        if mode == "http":
            self.reply(b'{"error":"mock serving error"}', status=500)
            return
        assert self.path == "/v1/completions" and req["return_token_ids"] and req["stream"]
        n = len(req["prompt"])
        self.server.counters["local_compute"] += n-int(mode == "hit")
        self.server.counters["local_cache_hit"] += int(mode == "hit")
        tokens = list(range(128))
        if mode == "divergent" and n == 8192:
            tokens[17] = 500
        choices = []
        # Also test a server that drops the first prompt echo on chunked prefill.
        width = 1 if n == 8192 else 64
        for i in range(0, 128, width):
            ids = tokens[i:i+width]
            choice = {"text": str(ids), "index": 0, "token_ids": ids,
                      "finish_reason": "length" if i+width == 128 else None}
            if i == 0 and n == 8192:
                choice["prompt_token_ids"] = req["prompt"]
            choices.append({"id": "cmpl-test", "choices": [choice]})
        choices.append({"id": "cmpl-test", "choices": [], "usage": {"prompt_tokens": n, "completion_tokens": 128}})
        events = [b"data: "+json.dumps(item).encode()+b"\n\n" for item in choices]
        if mode != "truncated":
            events.append(b"data: [DONE]\n\n")
        self.reply(b"".join(events), "text/event-stream")


def main():
    vocab = [11, 22, 33, 55]
    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            out = Path(tmp)
            args = SimpleNamespace(base=f"http://127.0.0.1:{server.server_port}", timeout=3)
            for folder, arm, mode, reference in (
                ("baseline", "baseline", "normal", "compat_tile16"),
                ("tile32", "tile32", "divergent", "compat_tile16"),
                ("blockm32", "blockm32", "divergent", "compat_tile16"),
                ("blockm32_q2048", "blockm32_q2048", "divergent", "compat_tile16"),
                ("pv-control", "baseline", "normal", "blockm32_q2048"),
                ("pvacc_q2048", "pvacc_q2048", "divergent", "blockm32_q2048"),
                ("warps8_q2048", "warps8_q2048", "divergent", "blockm32_q2048"),
            ):
                server.counters = dict.fromkeys(SOURCES, 0)
                server.mode = mode
                args.arm, args.out, args.baseline_variant = arm, out / folder, reference
                run(args)
            for candidate in ("tile32", "blockm32", "blockm32_q2048", "pvacc_q2048", "warps8_q2048"):
                control_folder = "pv-control" if candidate in ("pvacc_q2048", "warps8_q2048") else "baseline"
                reference = "blockm32_q2048" if candidate in ("pvacc_q2048", "warps8_q2048") else "compat_tile16"
                paired = SimpleNamespace(baseline=out/control_folder, candidate=out/candidate,
                                         output=out/f"compare-{candidate}.json")
                assert compare(paired) == 0
                report = json.loads(paired.output.read_bytes())
                assert report["candidate_variant"] == candidate
                assert report["baseline_variant"] == reference
                assert not report["all_outputs_exact"] and report["formal_pairs"] == 6
                assert len(report["pairs"]) == 8
                for pair in report["pairs"]:
                    n, repeat = pair["inputs"], pair["repeat"]
                    assert pair["prompt_ids_sha256"] == ids_hash(fixture(vocab, n, repeat))
                    assert pair["first_different_index"] == (17 if n == INPUTS[0] else None)
                    assert (pair["tpot_ms"]["baseline"] is not None) == (n == 8192)
                    assert candidate in pair["wall_ms"] and f"{candidate}_minus_baseline" in pair["wall_ms"]
            for candidate in ("pvacc_q2048", "warps8_q2048"):
                try:
                    compare(SimpleNamespace(baseline=out/"baseline", candidate=out/candidate,
                                            output=out/f"wrong-{candidate}-control.json"))
                except ValueError as error:
                    assert "baseline variant" in str(error)
                else:
                    raise AssertionError(f"{candidate} was incorrectly compared against the M16 control")
            for mode in ("truncated", "hit", "http"):
                args.out = out/mode
                args.out.mkdir()
                server.mode = mode
                try:
                    wave(args, vocab, 8192, 0)
                except RuntimeError:
                    rec = args.out/"i8192-r0"
                    assert json.loads((rec/"result.json").read_bytes())["errors"]
                    assert all((rec/s).is_file() for s in ("before.prom.gz", "after.prom.gz", "response.sse.gz"))
                    if mode == "http":
                        assert (rec/"http-error.bin").read_bytes() == b'{"error":"mock serving error"}'
                else:
                    raise AssertionError(f"Accepted failure mode {mode}")
            check_release(out)
        finally:
            server.shutdown()
            thread.join()
    print("PASS: 56 complete streams, 40 raw-SSE pair replays, two wrong M16 controls rejected, 3 retained failure cases, 2 release scenarios")


if __name__ == "__main__":
    main()

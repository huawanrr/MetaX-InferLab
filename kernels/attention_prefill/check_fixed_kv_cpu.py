"""Exercise the fixed-KV capture and replay against a local CPU-only HTTP fixture."""
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_fixed_kv as check

BUDGET = 38654705664


def raw(blocks=58982, budget=BUDGET):
    return (f'vllm:cache_config_info{{block_size="16",cache_dtype="auto",engine="0",kv_cache_memory_bytes="{budget}",'
            f'num_gpu_blocks="{blocks}"}} 1.0\n'
            f'vllm:num_preemptions_total{{engine="0",model_name="{check.MODEL}"}} 0.0\n').encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            data = json.dumps({"data": [{"id": check.MODEL}]}).encode()
        elif self.path == "/metrics":
            data = self.server.metrics
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def reject(fn, detail):
    try:
        fn()
    except ValueError as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"Accepted bad evidence: {detail}")


def main():
    with TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        root = Path(temp)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        args = SimpleNamespace(bytes=BUDGET, base=f"http://127.0.0.1:{server.server_port}")
        try:
            paths = [root / arm / phase for arm in ("control", "window") for phase in ("before", "after")]
            server.metrics = raw()
            for path in paths:
                args.out = path
                check.snapshot(args)
                assert gzip.decompress((path / "metrics.prom.gz").read_bytes()) == raw()
            pair = SimpleNamespace(bytes=BUDGET, snapshots=paths, out=root / "pair.json")
            check.compare(pair)
            assert json.loads(pair.out.read_bytes())["num_gpu_blocks"] == 58982
            server.metrics = raw(58981)
            args.out = root / "other-blocks"
            check.snapshot(args)
            pair.snapshots = [paths[0], args.out]
            pair.out = root / "bad.json"
            reject(lambda: check.compare(pair), "Different KV pool geometry")
            server.metrics = raw(budget="None")
            args.out = root / "automatic"
            reject(lambda: check.snapshot(args), "Expected 38654705664")
            assert (args.out / "error.json").exists() and (args.out / "metrics.prom.gz").exists()
            model = (paths[0] / "models.json").read_bytes()
            for bad, why in [(raw().replace(b" 0.0\n", b" 1.0\n"), "zero-preemption"),
                             (raw().replace(b'num_gpu_blocks="58982"', b'num_gpu_blocks="0"'), "positive GPU block"),
                             (raw().replace(check.MODEL.encode(), b"other-model"), "identity"),
                             (raw() + raw(), "one engine 0"), (raw().replace(b'engine="0"', b'engine="1"'), "one engine 0")]:
                reject(lambda: check.inspect(model, bad, BUDGET), why)
            reject(lambda: check.inspect(model.replace(check.MODEL.encode(), b"other"), raw(), BUDGET), "one served model")
            pair.snapshots = paths
            (paths[-1] / "metrics.prom.gz").write_bytes(gzip.compress(raw(58990)))
            reject(lambda: check.compare(pair), "Replay differs from snapshot")
            print("Four successful snapshots, cross-arm replay, automatic/unequal pools, zero blocks, preemptions, "
                  "wrong model/engine, duplicates and raw evidence tampering checked.")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()

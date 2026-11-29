"""Exercise the long quality client against an isolated CPU HTTP fixture."""
from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_quality as q


def synthetic_samples():
    docs = []
    for sample, (lo, hi, size, digest) in q.ARTICLES.items():
        ids = [50 + (sample + j) % 131 for j in range(q.LENGTH)]
        docs.append({"sample": sample, "article_rows": [lo, hi], "article_tokens": size, "article_sha256": digest,
                     "offset": (size - q.LENGTH) // 2, "input_ids": ids, "input_sha256": q.CORPUS["tokens_sha"](ids)})
    return {"source": q.CORPUS["URL"], "revision": q.CORPUS["REVISION"], "parquet_sha256": q.CORPUS["PARQUET_SHA"],
            "tokenizer_sha256": q.TOKENIZER_SHA, "special_tokens_added": False, "tokenizers_version": "mock", "documents": docs}


def group(arm, key, targeted):
    layers = [f"global-{i}" for i in range(10)] if targeted else ["decode"]
    n = len(layers)
    enabled = targeted and arm == q.CANDIDATE
    return {"max_q": 2048 if targeted else 1, "max_k": key, "head_dim": 512, "calls": n, "launches": n,
            "errors": 0, "distinct_layers": n, "layers": layers, "compiled_hashes": ["fixture-compiled-hash"],
            "pv_true": n if enabled else 0, "pv_false": 0 if enabled else n, "pv_absent": n if arm == q.CONTROL else 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        assert self.path == "/metrics"
        labels = 'engine="0",model_name="gemma-4-31B-it"'
        lines = [f'vllm:cache_config_info{{{labels},enable_prefix_caching="True"}} 1']
        lines += [f'vllm:prompt_tokens_by_source_total{{{labels},source="{k}"}} {n}' for k,n in self.server.metrics.items()]
        self.reply("\n".join(lines).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        if self.path == "/collective_rpc":
            assert body["timeout"] == 30 and body["method"] == "inferlab_quality_trace"
            kw = body["kwargs"]
            action, tag = kw["action"], kw["tag"]
            server.events.append((action, tag))
            if action == "begin":
                assert server.active is None
                server.active = tag
            else:
                assert server.active == tag
                server.active = None
            results = [{"rank": i, "pid": 200+i, "tag": tag, "action": action, "path": f"/fixture/{tag}-{i}.jsonl",
                        "source_sha256": q.ARM_SHA[server.arm]} for i in range(4)]
            if action == "begin" and server.fault == "begin-rank":
                results[-1]["source_sha256"] = "wrong-source"
            if action == "end":
                for row in results:
                    groups = [group(server.arm, 2048, True), group(server.arm, 4096, True), group(server.arm, 4097, False)]
                    row["summary"] = {"calls": 21, "launches": 21, "errors": 0, "groups": groups}
                if server.fault == "inactive":
                    g = results[2]["summary"]["groups"][1]
                    g.update(pv_true=0, pv_false=10)
            self.reply(q.encoded({"results": results}))
            return
        assert self.path == "/v1/completions" and body["request_id"] == server.active
        server.events.append(("completion", server.active))
        if server.fault == "http":
            self.reply(b'{"error":"fixture"}', 503)
            return
        ids = body["prompt"]
        lp = [None] + [{str(t): {"logprob": -(i + 1) / 8192.0}} for i,t in enumerate(ids[1:], 1)]
        candidate = server.arm == q.CANDIDATE
        if candidate:
            # Test half-open bounds. Only positions 1920, 2047, 3968 and 4095 belong to the sample.
            for pos in (1919,1920,2047,2048,3967,3968,4095):
                lp[pos][str(ids[pos])]["logprob"] -= .25
        if server.fault == "missing":
            lp[1920] = {}
        elif server.fault == "nan":
            lp[3968][str(ids[3968])]["logprob"] = float("nan")
        out = list(range(q.OUTPUT))
        if candidate:
            out[17] = 999
        choice = {"index": 0, "prompt_token_ids": ids, "prompt_logprobs": lp, "finish_reason": "length", "token_ids": out}
        if server.fault == "short":
            choice["token_ids"].pop()
        value = {"id": "cmpl-" + server.active, "model": q.MODEL, "choices": [choice],
                 "usage": {"prompt_tokens": q.LENGTH, "completion_tokens": q.OUTPUT, "total_tokens": q.LENGTH+q.OUTPUT}}
        hit = int(server.fault == "hit")
        server.metrics["local_compute"] += q.LENGTH - hit
        server.metrics["local_cache_hit"] += hit
        self.reply(json.dumps(value).encode())


@contextmanager
def mock_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        server.metrics = dict.fromkeys(q.EXPECTED_METRICS, 0)
        server.events = []
        server.active = None
        server.fault = None
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def must_reject(action):
    try:
        action()
    except (ValueError, KeyError):
        return
    raise AssertionError("Invalid evidence was accepted")


def main():
    with TemporaryDirectory() as temp, mock_server() as server:
        root = Path(temp)
        samples = synthetic_samples()
        q.save(root/"samples.json", samples)
        args = SimpleNamespace(samples=root/"samples.json", base_url=f"http://127.0.0.1:{server.server_port}", timeout=5)
        for arm in (q.CONTROL, q.CANDIDATE):
            server.arm = args.arm = arm
            args.output_dir = root/arm
            q.run(args)
        pair = SimpleNamespace(baseline=root/q.CONTROL, candidate=root/q.CANDIDATE, output=root/"paired.json")
        q.compare(pair)
        result = json.loads(pair.output.read_bytes())
        assert len(server.events) == 24 and server.active is None
        for i in range(0,24,3):
            events = server.events[i:i+3]
            assert [e[0] for e in events] == ["begin", "completion", "end"] and len({e[1] for e in events}) == 1
        assert result["summary"]["positions"] == 1024 and result["summary"]["mean_delta_nll"] == 16*.25/1024
        assert all(b["positions"] == 512 and b["absolute_delta_nll"]["max"] == .25 for b in result["block_summaries"])
        for doc in result["documents"]:
            assert doc["matching_prefix_length"] == doc["first_different_index"] == 17
            assert len(doc["per_token"]) == 256 and len(doc["greedy_ids"][q.CANDIDATE]) == 64
            assert [r["position"] for r in doc["per_token"] if r["candidate_minus_baseline_nll"]] == [1920,2047,3968,4095]
        pair.output = root/"invalid.json"
        observed = pair.candidate/"doc-0"
        receipt = observed/"end/http-timing.json"
        saved = receipt.read_bytes()
        receipt.write_text('{"start_mono_ns":1,"end_mono_ns":2}')
        must_reject(lambda:q.compare(pair))
        receipt.write_bytes(saved)
        source = observed/"request.http.gz"
        saved = source.read_bytes()
        raw = gzip.decompress(saved)
        source.write_bytes(gzip.compress(raw.replace(b'"temperature":0',b'"temperature":1')))
        must_reject(lambda:q.compare(pair))
        source.write_bytes(saved)
        req, _ = q.read_exchange(pair.candidate/"doc-5")
        own, _ = q.read_exchange(observed)
        source.write_bytes(gzip.compress(raw.replace(own["cache_salt"].encode(),req["cache_salt"].encode())))
        must_reject(lambda:q.compare(pair))
        source.write_bytes(saved)
        assert not pair.output.exists()
        for fault in ("http","missing","nan","short","hit","inactive","begin-rank"):
            server.fault = fault
            args.output_dir = root/fault
            must_reject(lambda:q.run(args))
            folder = args.output_dir/"doc-0"
            assert (folder/"error.json").is_file() and (folder/"end/response.http.gz").is_file()
            assert (folder/"response.http.gz").is_file() == (fault != "begin-rank")
            assert server.active is None and server.events[-1][0] == "end"
        print("8 paired HTTP completions, 16 four-rank RPCs, 1024 gold positions, 3 replay corruptions and 7 failure/cleanup cases passed.")


if __name__ == "__main__":
    main()

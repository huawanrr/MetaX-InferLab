"""Run the window-specific client against two CPU HTTP endpoints with four worker trace files per request."""
import gzip
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_long_quality as common
import window_quality as w

WINDOW_OPTIONS = {
    w.CONTROL: {},
    "window_warps8_q2048": {"num_warps": 8},
    "window_warps2_q2048": {"num_warps": 2},
    "window_stage1_q2048": {"num_stages": 1},
    "window_stage2_q2048": {"num_stages": 2},
}


def make_trace(path, tag, rank, arm):
    layers = [f"example.layers.{i}" for i in range(60)]
    base = {"tag": tag, "rank": rank, "pid": 100 + rank, "source_sha256": w.SOURCES[arm]}
    begin = {**base, "path": path.as_posix(), "action": "begin"}
    rows = [{**begin, "kind": "begin", "layers": layers}]
    groups = {}
    for nk in w.CHUNKS:
        for idx, layer in enumerate(layers):
            window = idx % 6 != 5
            dim, page, heads = (256,16,4) if window else (512,32,1)
            options = WINDOW_OPTIONS[arm] if window else {"num_warps": 8, "num_stages": 1}
            warps = options.get("num_warps", 4)
            stages = options.get("num_stages", 3)
            kw = dict(BLOCK_M=16 if window else 32, BLOCK_Q=8 if window else 4, TILE_SIZE=32 if window else 16,
                      BLOCK_SIZE=page, HEAD_SIZE=dim, IS_3D=False)
            kw.update(options)
            digest = w.sha256(w.packed([dim, warps, stages]).encode()).hexdigest()
            meta = {"num_warps": warps, "num_stages": stages, "num_ctas": 1, "shared": 8192*warps}
            launch = {"grid": [257,4] if window else [513,1], "kwargs":kw, "compiled":meta, "compiled_hash":digest}
            rows.append({**base, "kind":"call", "call":len(rows), "layer":layer, "num_seqs":1, "head_dim":dim,
                         "max_q":2048, "max_k":nk, "q":{"dtype":"torch.bfloat16","shape":[2048,8,dim],"stride":[8*dim,dim,1],"offset":0},
                         "k":{"dtype":"torch.bfloat16","shape":[58982,page,heads,dim],
                              "stride":[32768,2048,512,1] if window else [32768,1024,1024,1],"offset":0},
                         "launches":[launch]})
            group = groups.setdefault((nk,dim), {"max_q":2048,"max_k":nk,"head_dim":dim,"layers":[],"compiled_hashes":[digest],
                                                "errors":0,"pv_true":0,"compiled_num_warps":{str(warps):0}})
            group["layers"].append(layer)
            group["compiled_num_warps"][str(warps)] += 1
    for g in groups.values():
        g["layers"].sort()
        for field in ("calls","launches","distinct_layers","pv_false","pv_absent"):
            g[field] = len(g["layers"])
    end = {**begin, "action":"end", "summary":{"errors":0, "calls":120,"launches":120,"groups":list(groups.values())}}
    rows.append({**end, "kind":"end"})
    return begin, end, rows


class Mock(common.Mock):
    def do_POST(self):
        if self.path != "/collective_rpc":
            return super().do_POST()
        s = self.server
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tag, action = req["kwargs"]["tag"], req["kwargs"]["action"]
        assert req == w.q.rpc_body(action, tag)
        s.events.append((action,tag))
        if action == "begin":
            assert s.active is None
            s.active = tag
            s.receipts = []
            for rank in range(4):
                path = s.trace_root / tag / f"rank-{rank}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                begin, end, rows = make_trace(path,tag,rank,s.arm)
                path.write_bytes(b"\n".join(map(w.q.encoded,rows))+b"\n")
                s.receipts.append((begin,end))
        else:
            assert s.active == tag
            s.active = None
        self.reply(w.q.encoded({"results":[r[0 if action=="begin" else 1] for r in s.receipts]}))


def reject(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(message)


def main():
    with TemporaryDirectory() as t, ThreadingHTTPServer(("127.0.0.1",0),Mock) as srv:
        root = Path(t)
        srv.metrics = dict.fromkeys(w.q.EXPECTED_METRICS,0)
        srv.trace_root = root/"host"/"quality-trace"
        srv.events, srv.active, srv.fault = [], None, None
        thread = Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            samples = root/"samples.json"
            w.q.save(samples,common.synthetic_samples())
            for arm in w.SOURCES:
                srv.arm = arm
                w.run(SimpleNamespace(base_url=f"http://127.0.0.1:{srv.server_port}",samples=samples,arm=arm,output_dir=root/arm,timeout=15))
            assert WINDOW_OPTIONS.keys() == w.SOURCES.keys()
            for name in w.VARIANTS:
                args = SimpleNamespace(baseline=root/w.CONTROL, candidate=root/name, candidate_name=name,
                                       output=root/(name+".json"))
                w.compare(args)
                s = json.loads(args.output.read_bytes())
                assert s["summary"]["positions"] == 1024 and s["summary"]["mean_delta_nll"] == 0 and s["gate"]["passed"]
                assert s["candidate"] == name and set(s["source_sha256"]) == {name, w.CONTROL}
                for d in s["documents"]:
                    assert d["first_different_index"] is None and len(d["workers"][name]) == 4
                    for worker in d["workers"][name]:
                        for group in worker["groups"]:
                            stages = WINDOW_OPTIONS[name].get("num_stages",3) if group["head_dim"] == 256 else 1
                            assert group["compiled_num_stages_from_launches"] == {str(stages): group["launches"]}
            assert [n for n,_ in srv.events] == ["begin","completion","end"] * (4 * len(w.SOURCES))
            name = "window_stage1_q2048"
            args = SimpleNamespace(baseline=root/w.CONTROL, candidate=root/name, candidate_name=name, output=root/"fault.json")
            # Re-read a saved trace, independent of the mock server's source paths.
            f=args.candidate/"doc-0/rank-1.jsonl.gz"
            raw=gzip.decompress(f.read_bytes())
            for field,value,detail in [("num_warps",8,"Wrong target"),("num_stages",2,"Wrong target")]:
                rows=list(map(json.loads,raw.splitlines()))
                rows[1]["launches"][0]["compiled"][field]=value
                f.write_bytes(gzip.compress(b"\n".join(map(w.q.encoded,rows))))
                reject(lambda:w.compare(args),detail)
            rows=list(map(json.loads,raw.splitlines()))
            del rows[1]["launches"][0]["kwargs"]["num_stages"]
            f.write_bytes(gzip.compress(b"\n".join(map(w.q.encoded,rows))))
            reject(lambda:w.compare(args),"Wrong target")
            # A global layer remains at eight warps in both arms. A change in otherwise-valid
            # fallback resource metadata must also fail the paired comparison.
            rows=list(map(json.loads,raw.splitlines()))
            next(r for r in rows if r.get("head_dim")==512)["launches"][0]["compiled"]["shared"]+=128
            f.write_bytes(gzip.compress(b"\n".join(map(w.q.encoded,rows))))
            reject(lambda:w.compare(args),"Non-target dispatch")
            f.write_bytes(gzip.compress(raw))
            wrong = SimpleNamespace(baseline=args.candidate,candidate=args.candidate,output=root/"wrong-control.json")
            reject(lambda:w.compare(wrong),"Expected fresh global-W8 control")
            wrong = SimpleNamespace(**{**vars(args), "candidate_name": "window_stage2_q2048"})
            reject(lambda:w.compare(wrong),"selected variant")
            folder = args.candidate/"doc-0"
            _, response = w.q.read_exchange(folder)
            choice = response["choices"][0]
            pos = w.q.BLOCKS[0][0]
            choice["prompt_logprobs"][pos][str(choice["prompt_token_ids"][pos])]["logprob"] -= .25
            choice["token_ids"][-1] += 1
            body = w.q.encoded(response)
            wire = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
            (folder/"response.http.gz").write_bytes(gzip.compress(wire))
            reject(lambda:w.compare(args),"Exact long-quality gate failed")
            failed = json.loads(args.output.read_bytes())
            assert failed["gate"] == {"passed": False, "gold_positions": 1024, "different_gold_nll": 1,
                                      "greedy_documents": 4, "different_greedy_documents": 1}
            assert failed["documents"][0]["first_different_index"] == w.q.OUTPUT-1
            assert len(failed["documents"][0]["per_token"]) == 256
            print("20 HTTP completions, 40 four-rank RPCs, 80 JSONLs and 9600 launches across five arms; "
                  "four exact 1024-position comparisons passed. Wrong warp, stage, explicit kwarg, fallback, "
                  "control and selected variant rejected. Changed NLL/greedy retained before rejection.")
        finally:
            srv.shutdown()
            thread.join()


if __name__=="__main__":
    main()

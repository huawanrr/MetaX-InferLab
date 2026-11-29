"""CPU-only replay of quality RPC boundaries, exception logging and launch forwarding."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_observer import _sha, control


def module(name, path, code):
    path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def rejects(fn, exception):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"Expected {exception.__name__}")


def main():
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        source = module("quality_dummy_kernel", base / "kernel.py", """
from types import SimpleNamespace
seen = []
def kernel_unified_attention():
    pass
class Terminal:
    fn = staticmethod(kernel_unified_attention)
    def __getitem__(self, grid):
        def launch(*args, **kw):
            seen.append((grid, kw))
            if kw["output_ptr"] == "fail":
                raise ArithmeticError("original failure")
            compiled = SimpleNamespace(hash="hash-real-launch")
            if kw["output_ptr"] != "no-metadata":
                meta = SimpleNamespace(num_stages=1)
                if kw["output_ptr"] != "missing-warps":
                    meta.num_warps = {"eight": 8, "invalid": True}.get(kw["output_ptr"], 4)
                compiled.metadata = meta
            return compiled
        return launch
kernel_unified_attention = Terminal()
def unified_attention(q, k, max_seqlen_q, max_seqlen_k, seqused_k, out, pv):
    opts = {"PV_ACCUMULATE": True} if pv else {}
    result = kernel_unified_attention[(513,1)](query_ptr=q, output_ptr=out, BLOCK_M=32, BLOCK_Q=4, TILE_SIZE=16,
                                                num_warps=4, **opts)
    assert result.hash == "hash-real-launch"
    return out
""")
        backend = module("vllm_metax.v1.attention.backends.triton_attn", base / "backend.py", """
from quality_dummy_kernel import unified_attention
class TritonAttentionImpl:
    def forward(self, layer, **kwargs):
        return unified_attention(**kwargs)
""")
        layers = [(f"test.layers.{n}.attention", SimpleNamespace(impl=backend.TritonAttentionImpl())) for n in range(60)]
        worker = SimpleNamespace(rank=0, model_runner=SimpleNamespace(model=SimpleNamespace(named_modules=lambda:layers)))
        origin = backend.unified_attention
        terminal = source.kernel_unified_attention
        startup = base/"provenance"
        startup.mkdir()
        sha = _sha(Path(source.__file__))
        (startup/"rank-0.json").write_text(json.dumps(dict(rank=0,pid=os.getpid(),source_sha256=sha,
            source=source.__file__,backend_sha256=_sha(Path(backend.__file__)),layers=[name for name,_ in layers])))
        def view(shape):
            return SimpleNamespace(shape=shape,stride=lambda:tuple(range(len(shape))),dtype="bf16",storage_offset=lambda:0)
        q, k, output = view((2048,8,512)), view((100,32,1,512)), object()
        call = dict(q=q,k=k,max_seqlen_q=2048,max_seqlen_k=2048,seqused_k=view((1,)),out=output,pv=True)
        layer = layers[0][1]
        with patch.dict(os.environ, {"INFERLAB_ATTN_STARTUP_DIR":str(startup),"INFERLAB_EXPECTED_ATTENTION_SHA256":sha}):
            assert layer.impl.forward(layer,**call) is output
            assert backend.unified_attention is origin and source.kernel_unified_attention is terminal
            assert not (base/"quality-trace").exists()
            rejects(lambda: control(worker,"begin","../bad"), ValueError)
            start = control(worker,"begin","doc-a")
            rejects(lambda: control(worker,"begin","doc-b"), RuntimeError)
            rejects(lambda: control(worker,"end","doc-b"), RuntimeError)
            for _, layer in layers[::6]:
                for end_k in (2048,4096):
                    assert layer.impl.forward(layer,**dict(call,max_seqlen_k=end_k)) is output
            result = control(worker,"end","doc-a")
            assert backend.unified_attention is origin and source.kernel_unified_attention is terminal
            assert result["summary"]["calls"] == result["summary"]["launches"] == 20
            assert all(g["distinct_layers"] == g["pv_true"] == 10 for g in result["summary"]["groups"])
            assert all(g["compiled_num_warps"] == {"4": 10} for g in result["summary"]["groups"])
            assert all(kw["query_ptr"] is q and kw["output_ptr"] is output for _,kw in source.seen)
            assert Path(start["path"]) == base/"quality-trace"/"doc-a"/"rank-0.jsonl"
            rejects(lambda: control(worker,"begin","doc-a"), FileExistsError)
            control(worker,"begin","doc-b")
            assert layer.impl.forward(layer,**dict(call,pv=False)) is output
            rejects(lambda: layer.impl.forward(layer,**dict(call,pv=False,out="fail")), ArithmeticError)
            end = control(worker,"end","doc-b")
            assert end["summary"]["errors"] == 1 and end["summary"]["calls"] == 2
            group = end["summary"]["groups"][0]
            assert group["pv_absent"] == group["pv_false"] == 2
            assert group["compiled_num_warps"] == {"4": 1, "unknown": 1}
            rows = [json.loads(s) for s in Path(end["path"]).read_text().splitlines()]
            assert [r["kind"] for r in rows] == ["begin","call","call","end"]
            assert rows[2]["error"]["message"] == "original failure" and all(r["tag"]=="doc-b" for r in rows)
            assert backend.unified_attention is origin and source.kernel_unified_attention is terminal
            control(worker,"begin","doc-warps")
            for label in ("eight", "missing-warps", "no-metadata", "invalid"):
                assert layer.impl.forward(layer,**dict(call,pv=False,out=label)) == label
            warp_end = control(worker,"end","doc-warps")
            warp_group = warp_end["summary"]["groups"][0]
            assert warp_group["compiled_num_warps"] == {"8": 1, "unknown": 3}
            assert sum(warp_group["compiled_num_warps"].values()) == warp_group["launches"] == 4
            assert warp_group["errors"] == 0
            warp_rows = [json.loads(s) for s in Path(warp_end["path"]).read_text().splitlines()]
            assert warp_rows[1]["launches"][0]["kwargs"]["num_warps"] == 4
            assert warp_rows[1]["launches"][0]["compiled"]["num_warps"] == 8
            assert warp_rows[-1]["summary"] == warp_end["summary"]
            (startup/"rank-0.json").write_text((startup/"rank-0.json").read_text().replace(sha,"wrong"))
            rejects(lambda: control(worker,"begin","wrong-sha"), RuntimeError)
        print("Late attach, tagged launches, forwarding, provenance, restore, exception archive and compiled warp histograms passed")


if __name__ == "__main__":
    main()

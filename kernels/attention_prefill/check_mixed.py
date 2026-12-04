"""Replay actual frozen wrappers; only the observed mixed-window stage may change."""
import argparse
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_warps import FIXTURES, arithmetic_ast
from check_window import cases as historical_cases
from mixed_prepare import CANDIDATE, MODULE, verify


def cases(helpers):
    for name, state, _ in historical_cases(helpers):
        yield "historical/" + name, state, False
    tensor = helpers["Tensor"]

    def window(queries, lengths=None, **changes):
        lengths = lengths or [8193] * len(queries)
        state = helpers["make"](queries, lengths)
        shape = (sum(queries), 8, 256)
        state.update(q=tensor(shape), out=tensor(shape),
                     k=tensor((58982, 16, 4, 256), strides=(32768, 2048, 512, 1)),
                     v=tensor((58982, 16, 4, 256), strides=(32768, 2048, 512, 1)), window_size=(1023, 0))
        state.update(changes)
        return state

    for n in (2, 3, 4):
        for lane in range(n):
            queries = [1] * n
            queries[lane] = 2049 - n
            yield f"mixed/n{n}-prefill{lane}", window(queries), True
    for queries in ([2047], [2048], [2048, 1], [1024, 1024], [2044, 1, 1, 1, 1],
                    [1, 4, 2043], [1, 1, 11, 2035], [1, 1, 1, 22], [1, 1, 1, 1],
                    [2046, 2], [2044, 1, 1, 1], [512, 512, 512, 512]):
        yield "mixed/fallback-" + "-".join(map(str, queries)), window(queries), False
    q = [1, 1, 1, 2045]
    for key, value in {
        "q": tensor((2048, 8, 256), "f16"),
        "out": tensor((2048, 8, 256), "f16"),
        "k": tensor((58982, 16, 4, 256), "f16", strides=(32768, 2048, 512, 1)),
        "v": tensor((58982, 16, 4, 256), "f16", strides=(32768, 2048, 512, 1)),
        "kv_quant_mode": helpers["Quant"].FP8,
        "use_td": True, "softcap": 3., "softmax_scale": .5, "causal": False,
        "window_size": (1022, 0), "mm_prefix_range": tensor((4, 2, 2)),
        "qq_bias": tensor((8, 8)), "sinks": tensor((8,)), "alibi_slopes": tensor((8,)),
        "chunk_lookback": 2, "output_scale": 1.,
    }.items():
        yield "mixed/fallback-" + key, window(q, **{key: value}), False
    yield "mixed/fallback-q-stride", window(q, q=tensor((2048, 8, 256), strides=(4096, 256, 1))), False
    yield "mixed/fallback-out-stride", window(q, out=tensor((2048, 8, 256), strides=(4096, 256, 1))), False
    for key in ("k", "v"):
        yield "mixed/fallback-" + key + "-stride", window(q, **{
            key: tensor((58982, 16, 4, 256), strides=(32768, 1024, 512, 1))}), False
    yield "mixed/fallback-per-seq-causal", window(q, causal=tensor((4,))), False
    yield "mixed/fallback-rswa", window(q, rswa_prefix_lens=tensor((4,)), rswa_window=128), False
    yield "mixed/list-window", window(q, window_size=[1023, 0]), True


def audit(directory):
    manifest = verify(directory)
    control, candidate = (directory / arm / MODULE for arm in ("baseline", CANDIDATE))
    old, functions = arithmetic_ast(control)
    if old != arithmetic_ast(candidate)[0]:
        raise ValueError("A declaration outside the host launch wrapper changed")
    helpers = runpy.run_path(str(FIXTURES))
    left, _ = helpers["wrapper"](control)
    right, _ = helpers["wrapper"](candidate)
    rows = []
    for name, state, target in cases(helpers):
        a, b = left(state), right(state)
        if not a or len(a) != len(b) or target and len(a) != 1:
            raise ValueError(f"Unexpected terminal count in {name}")
        for (op, grid, original), (new_op, new_grid, new) in zip(a, b, strict=True):
            expected = dict(original)
            if (op, grid) != (new_op, new_grid):
                raise ValueError(f"Kernel or grid changed in {name}")
            if target:
                n = state["seqused_k"].shape[0]
                if (op != "kernel_unified_attention" or "num_stages" in original or "num_warps" in original
                        or (original["HEAD_SIZE"], original["BLOCK_M"], original["BLOCK_Q"],
                            original["TILE_SIZE"], original["SLIDING_WINDOW"], original["IS_3D"]) != (256, 16, 8, 32, 1024, False)
                        or list(grid) != [256 + n, 4]):
                    raise ValueError(f"Wrong mixed control launch in {name}")
                expected["num_stages"] = 1
            if expected.keys() != new.keys():
                raise ValueError(f"Terminal keyword set changed in {name}")
            for key, value in expected.items():
                equal = new[key] is value if isinstance(value, helpers["Tensor"]) else type(value) is type(new[key]) and value == new[key]
                if not equal:
                    raise ValueError(f"Unexpected {key} change in {name}")
        rows.append({"case": name, "mixed_target": target, "launches": len(a), "grid": list(a[0][1]),
                     "control_stages_kwarg": a[0][2].get("num_stages"),
                     "candidate_stages_kwarg": b[0][2].get("num_stages")})
    if not any(not row["mixed_target"] and row["control_stages_kwarg"] == row["candidate_stages_kwarg"] == 1 for row in rows):
        raise ValueError("No unchanged accepted stage1 path was exercised")
    return {"source_sha256": manifest["modules"], "unchanged_function_ast_sha256": functions,
            "cases": len(rows), "target_cases": sum(row["mixed_target"] for row in rows), "rows": rows,
            "scope": "Real wrapper CPU metadata replay, including identity of every terminal tensor; no GPU compilation or numerical claim."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.modules)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"{result['cases']} CPU wrapper cases; {result['target_cases']} mixed targets")

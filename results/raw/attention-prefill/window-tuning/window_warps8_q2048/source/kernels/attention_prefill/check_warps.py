"""Replay 38 CPU dispatch fixtures through the frozen narrow M32 and eight-warp wrappers."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import MODULE, verify_modules


CANDIDATE = "warps8_q2048"
CONTROL = "blockm32_q2048"
FIXTURES = HERE.parents[1] / "results/raw/attention-prefill/micro-blockm32-q2048/independent-cpu/compare_wrappers.py"


def arithmetic_ast(path):
    module = ast.parse(path.read_bytes())
    wrappers = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "unified_attention"]
    if len(wrappers) != 1:
        raise ValueError(f"Expected one unified_attention wrapper in {path}")
    module.body.remove(wrappers[0])
    functions = {n.name: hashlib.sha256(ast.dump(n).encode()).hexdigest()
                 for n in module.body if isinstance(n, ast.FunctionDef)}
    if not {"kernel_unified_attention", "reduce_segments"} <= functions.keys():
        raise ValueError(f"Missing attention or reduction kernel in {path}")
    return ast.dump(module), functions


def audit(modules, output=None):
    manifest = verify_modules(modules, CANDIDATE)
    if manifest["baseline_variant"] != CONTROL:
        raise ValueError(f"Expected {CONTROL} as the comparison control")
    left = modules / "baseline" / MODULE
    right = modules / CANDIDATE / MODULE
    old_ast, functions = arithmetic_ast(left)
    if old_ast != arithmetic_ast(right)[0]:
        raise ValueError("A module declaration outside the launch wrapper changed")
    helpers = runpy.run_path(str(FIXTURES))
    control, _ = helpers["wrapper"](left)
    candidate, _ = helpers["wrapper"](right)
    tensor = helpers["Tensor"]
    rows = []
    for case, inputs, _, target in helpers["inputs"]():
        original = control(inputs)
        proposed = candidate(inputs)
        if not original or (target and len(original) != 1):
            raise ValueError(f"{case}: unexpected control launch count")
        launches = []
        for (op, grid, old), (new_op, new_grid, new) in zip(original, proposed, strict=True):
            if (op, grid) != (new_op, new_grid):
                raise ValueError(f"{case}: kernel or grid changed")
            expected = dict(old)
            if target:
                if (op != "kernel_unified_attention" or old["IS_3D"] or "num_warps" in old
                        or (old["BLOCK_M"], old["BLOCK_Q"], old["TILE_SIZE"], old["num_stages"]) != (32, 4, 16, 1)):
                    raise ValueError(f"{case}: wrong reference launch for the eight-warp change")
                expected["num_warps"] = 8
            if expected.keys() != new.keys():
                raise ValueError(f"{case}: launch keyword set changed unexpectedly for {op}")
            pointer_names = []
            for key, value in expected.items():
                if isinstance(value, tensor):
                    if new[key] is not value:
                        raise ValueError(f"{case}: tensor identity changed for {op}.{key}")
                    pointer_names.append(key)
                elif type(value) is not type(new[key]) or value != new[key]:
                    raise ValueError(f"{case}: unexpected value or type for {op}.{key}")
            launches.append({"kernel": op, "grid": list(grid), "keyword_count": len(new),
                             "unchanged_tensor_arguments": sorted(pointer_names),
                             "control_num_warps_kwarg": old.get("num_warps"),
                             "candidate_num_warps_kwarg": new.get("num_warps")})
        rows.append({"case": case, "target": target, "launches": launches})
    if len(rows) != 38 or sum(row["target"] for row in rows) != 7:
        raise ValueError("Expected the 38 fixed fixtures and seven target dispatches")
    report = {"scope": "Real Python wrappers on CPU with shared shape/stride tensor placeholders and "
                       "intercepted terminal launches. Compiled warp counts, numerical equality and timings require GPU records.",
              "control": CONTROL, "candidate": CANDIDATE, "source_sha256": manifest["modules"],
              "module_ast_sha256_excluding_wrapper": hashlib.sha256(old_ast.encode()).hexdigest(),
              "unchanged_function_ast_sha256": functions, "cases": len(rows), "targets": 7, "fallbacks": 31, "rows": rows}
    encoded = json.dumps(report, indent=2) + "\n"
    if output is None:
        sys.stdout.write(encoded)
    else:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Write to a new JSON file. Defaults to stdout.")
    args = parser.parse_args()
    audit(args.modules, args.output)


if __name__ == "__main__":
    main()

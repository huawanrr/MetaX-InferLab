"""Reproduce the previously recorded CPU dispatch and observer checks on frozen vLLM source."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[3] / "kernels/attention_prefill"
FIXTURES = HERE.parent / "micro-blockm32-q2048/independent-cpu/compare_wrappers.py"
MODULE = "triton_unified_attention.py"
COMPAT = "940912ee3e65cdd6efd72b327e8be7ffc397eb6bf0db3e8bb78d82d8703d0fb6"
HASHES = {
    "tile32": "adba04553c166f57b2750574070fdd4c1f47ce3e0a3a2ddc1499e3fd11890b01",
    "blockm32": "d3a617a9e8f695bf4c8f8722748088788929ada4548e8c67a7a3f939791b53bd",
    "blockm32_q2048": "5890064c5a1c425598c9ff813cb18cc5a5d17579bb27e87076cc5c4fcc6070cf",
    "pvacc_q2048": "591e23ce7516a3f4a64bd1520d41f894256eeed359f418e57008aa0745274189",
}


def generate(scratch, stock):
    receipts = {}
    for selection in ("default", *HASHES):
        directory = scratch / selection
        command = [sys.executable, "-P", str(TOOLS / "prepare.py"), "--output", str(directory)]
        if stock is not None:
            command.extend(["--stock", str(stock)])
        if selection != "default":
            command.extend(["--candidate", selection])
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        name = "tile32" if selection == "default" else selection
        assert manifest["candidate"] == name
        files = {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob(MODULE)}
        control = HASHES["blockm32_q2048"] if name == "pvacc_q2048" else COMPAT
        assert files == manifest["modules"] == {"baseline": control, name: HASHES[name]}
        receipts[selection] = files
    return receipts


def check_tampering(scratch, original):
    verify = runpy.run_path(str(TOOLS / "prepare.py"))["verify_modules"]
    verify(original, "pvacc_q2048")
    errors = {}
    for label in ("swapped_control", "wrong_module"):
        copy = scratch / label
        shutil.copytree(original, copy)
        if label == "swapped_control":
            path = copy / "manifest.json"
            manifest = json.loads(path.read_bytes())
            manifest["baseline_variant"] = "compat_tile16"
            path.write_bytes(json.dumps(manifest).encode())
        else:
            path = copy / "pvacc_q2048" / MODULE
            path.write_bytes(path.read_bytes() + b"\n")
        try:
            verify(copy, "pvacc_q2048")
        except ValueError as error:
            errors[label] = str(error)
        else:
            raise AssertionError(f"Verification accepted {label}")
    return errors


def compare_dispatch(directory, fixture, receipts):
    control, _ = fixture["wrapper"](directory / "baseline" / MODULE)
    candidate, _ = fixture["wrapper"](directory / "pvacc_q2048" / MODULE)
    rows = []
    for name, kwargs, _, active in fixture["inputs"]():
        first, second = control(kwargs), candidate(kwargs)
        assert second[0][2].pop("PV_ACCUMULATE") is active and first == second, name
        rows.append({"case": name, "pv_accumulate": active, "grid": first[0][1]})
    return {"generated_modules": receipts, "control_dir_name": "baseline",
            "full_wrapper_only_difference": "new PV_ACCUMULATE kwarg, old launch grids, inputs, pointer identities and other kwargs identical",
            "cpu_cases": rows}


class NoDeviceKernel:
    def __getitem__(self, grid):
        return lambda **kwargs: SimpleNamespace(metadata=SimpleNamespace(), hash=None, n_regs=None, n_spills=None)


def function_scope(path, names, environment):
    nodes = [n for n in ast.parse(path.read_bytes()).body if getattr(n, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), environment)
    return environment


def observed_module(path, fixture):
    environment = function_scope(path, {"_is_gemma3_attention", "_get_tile_size", "unified_attention"}, {
        "torch": SimpleNamespace(Tensor=fixture["Tensor"], bfloat16="bf16"),
        "KVQuantMode": fixture["Quant"], "is_batch_invariant": False,
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "current_platform": SimpleNamespace(is_device_capability_family=lambda _: False, fp8_dtype=lambda: "fp8"),
    })
    module = SimpleNamespace(kernel_unified_attention=NoDeviceKernel(), reduce_segments=NoDeviceKernel())

    def call(**kwargs):
        environment.update(kernel_unified_attention=module.kernel_unified_attention, reduce_segments=module.reduce_segments)
        return environment["unified_attention"](**kwargs)

    module.unified_attention = call
    return module


def compare_observer(directory, fixture):
    tensor = fixture["Tensor"]
    tensor.storage_offset = lambda value: getattr(value, "offset0", 0)
    standin = SimpleNamespace(is_tensor=lambda value: isinstance(value, tensor), cuda=SimpleNamespace(synchronize=lambda: None))
    inspect = function_scope(TOOLS / "benchmark.py", {"LaunchObserver", "inspect_launch"}, {"torch": standin})["inspect_launch"]
    modules = [observed_module(directory / arm / MODULE, fixture) for arm in ("baseline", "pvacc_q2048")]
    rows = []
    for name, inputs, _, active in fixture["inputs"]():
        results = []
        for module in modules:
            kw = inputs.copy()
            for field in ("out", "v"):
                original = inputs[field]
                kw[field] = tensor(original.shape, original.dtype, original.strides)
            kw["v"].offset0 = inputs["v"].shape[-1]
            kw["v_descale"] = kw["k_descale"]
            launches = []
            inspect(module, kw, launches, True)
            results.append(launches)
        for index, (first, second) in enumerate(zip(*results, strict=True)):
            old, new = first["full_launch"], dict(second["full_launch"])
            if index == 0:
                assert new.pop("PV_ACCUMULATE") is active and "PV_ACCUMULATE" not in old, name
                assert old["value_cache_ptr"]["offset"] == inputs["v"].shape[-1]
                assert old["output_ptr"] != old["query_ptr"]
            assert old == new and first["grid"] == second["grid"] and first["kernel"] == second["kernel"], name
        rows.append({"case": name, "active": active, "launches": len(results[0]),
                     "k_scale": results[0][0]["full_launch"]["k_scale"]})
    return {"scope": "CPU executes real Python launch observer, simulated tensors/terminal device calls, no GPU or compiler", "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new result directory")
    parser.add_argument("--stock", type=Path, help="frozen vLLM source, defaults to the locally installed module")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = runpy.run_path(str(FIXTURES))
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        scratch = Path(temp)
        receipts = generate(scratch, args.stock)
        directory = scratch / "pvacc_q2048"
        reports = {"audit.json": compare_dispatch(directory, fixture, receipts),
                   "integrated-observer.json": compare_observer(directory, fixture),
                   "tamper.json": check_tampering(scratch, directory)}
    for name, report in reports.items():
        data = (json.dumps(report, indent=2) + "\n").encode()
        (args.output / name).write_bytes(data)
        assert json.loads(data) == json.loads((HERE / name).read_bytes()), name
    print("Verified five generator selections, 38 full-wrapper comparisons, 38 observer comparisons and two manifest integrity failures.")


if __name__ == "__main__":
    main()

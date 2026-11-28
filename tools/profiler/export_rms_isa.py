"""Regenerate device ISA for a saved TileLang RMSNorm source without a GPU launch."""
import argparse
import hashlib
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path


def export(source, destination):
    sdk = Path(os.environ.get("MACA_PATH", "/opt/maca"))
    compiler = sdk / "mxgpu_llvm/bin/mxcc"
    objcopy = sdk / "mxgpu_llvm/bin/llvm-objcopy"
    tilelang = Path(importlib.util.find_spec("tilelang").origin).parent / "src"
    with tempfile.TemporaryDirectory() as scratch:
        def run(*argv):
            subprocess.run(argv, cwd=scratch, check=True)

        run(compiler, "-x", "maca", "-w", "-std=c++17", "-D__FAST_HALF_CVT__",
            "--offload-arch=xcore1000", "-I", sdk / "include", "-I", tilelang,
            "-device-bin", "-resource-usage", source.resolve(), "-o", "kernel.bin")
        run(objcopy, "--dump-section", ".llvmbc=kernel.bc", "--dump-section",
            ".llvmcmd=kernel.args", "--dump-section", ".text=original.text", "kernel.bin")
        paths = Path(scratch)
        original = paths.joinpath("kernel.args").read_bytes().decode().strip("\x00").split("\x00")
        args = []
        it = iter(original)
        for arg in it:
            if arg in {"-dumpdir", "-mlink-builtin-bitcode"}:
                next(it)
            elif arg != "-emit-obj" and not arg.startswith("-fembed-bitcode"):
                args.append(arg)
        run(compiler, *args, "-S", "-x", "ir", "kernel.bc", "-o", "kernel.s")
        run(compiler, *args, "-emit-obj", "-x", "ir", "kernel.bc", "-o", "rebuilt.o")
        run(objcopy, "--dump-section", ".text=regenerated.text", "rebuilt.o")
        text = paths.joinpath("original.text").read_bytes()
        if paths.joinpath("regenerated.text").read_bytes() != text:
            raise RuntimeError("Embedded IR did not reproduce the original device machine code")
        asm = paths.joinpath("kernel.s").read_text().split("rms_rows_kernel:", 1)[1]
        destination.write_text("rms_rows_kernel:" + asm.split("; -- End function", 1)[0])
        print("standalone .text sha256", hashlib.sha256(text).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)

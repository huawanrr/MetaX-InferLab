"""Opt-in startup hook for the four independent single-GPU Dense replicas.

The standard vLLM loader still reads and verifies each model. A Linux flock
around its weight-loading method limits the number reading a 58 GiB checkpoint
in this container to one. The inference path is never wrapped.
"""

import fcntl
import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time


RUN = Path(__file__).resolve().parent
TARGET = "vllm.model_executor.model_loader.default_loader"


def record(stage, torch):
    memory = Path("/sys/fs/cgroup/memory.stat").read_text().splitlines()
    counts = {k: int(v) for k, v in (line.split() for line in memory)
              if k in ("anon", "file", "unevictable", "kernel")}
    event = {"unix_ns": time.time_ns(), "pid": os.getpid(),
             "device": torch.cuda.current_device(), "stage": stage,
             "cgroup_current_bytes": int(Path("/sys/fs/cgroup/memory.current").read_text()),
             "cgroup_memory_stat_bytes": counts}
    with (RUN / f"load-gpu{event['device']}.jsonl").open("a") as out:
        out.write(json.dumps(event) + "\n")


def install(module):
    import torch
    original = module.DefaultModelLoader.load_weights

    @functools.wraps(original)
    def load_one_at_a_time(loader, model, model_config):
        record("waiting", torch)
        with (RUN / "weight-load.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            record("entered", torch)
            result = original(loader, model, model_config)
            torch.cuda.synchronize()
            record("completed", torch)
            return result

    module.DefaultModelLoader.load_weights = load_one_at_a_time


class LoaderHook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        execute = spec.loader.exec_module

        def execute_and_install(module):
            execute(module)
            install(module)

        spec.loader.exec_module = execute_and_install
        return spec


sys.meta_path.insert(0, LoaderHook())

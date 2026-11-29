"""Exercise selected installed vLLM method bodies as CPU-only state transitions."""
import argparse
import ast
import asyncio
import hashlib
import json
import logging
from pathlib import Path
import queue
from types import SimpleNamespace as Box
from unittest.mock import Mock

V1 = "distributed/kv_transfer/kv_connector/v1/"
MOON = V1 + "mooncake/mooncake_connector.py"
BASE = V1 + "base.py"
NIXL = V1 + "nixl/base_worker.py"
SCHED = "v1/core/sched/scheduler.py"


def replay(root):
    hashes, methods = {}, {}
    state = Box(WAITING_FOR_REMOTE_KVS="waiting_remote", WAITING="waiting", PREEMPTED="preempted")
    logger = Mock(spec=logging.Logger)

    def read(path):
        raw = (root / path).read_bytes()
        hashes[path] = hashlib.sha256(raw).hexdigest()
        return raw

    def method(path, owner, name):
        tree = ast.parse(read(path))
        cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == owner)
        node = next(n for n in cls.body if getattr(n, "name", None) == name)
        methods[f"{owner}.{name}"] = [node.lineno, node.end_lineno]
        # Compile exactly the installed method, postponing vendor type annotations.
        future = ast.parse("from __future__ import annotations").body[0]
        ns = dict(logger=logger, RequestStatus=state, queue=queue, KVConnectorOutput=Box)
        exec(compile(ast.Module(body=[future, node], type_ignores=[]), path, "exec"), ns)
        return ns[name]

    result = method(MOON, "MooncakeConnectorWorker", "process_pulling_result")
    drain = method(MOON, "MooncakeConnectorWorker", "fetch_finished_recving_reqs")
    base_errors = method(BASE, "KVConnectorBase_V1", "get_block_ids_with_load_errors")
    moonclass = next(c for c in ast.parse(read(MOON)).body if getattr(c, "name", None) == "MooncakeConnector")
    assert "get_block_ids_with_load_errors" not in {getattr(n, "name", None) for n in moonclass.body}
    output = {"inherited_invalid_block_ids": sorted(base_errors(Box())), "moon_responses": {}}
    for tag, responses in {"ok_1_of_1": ["ok"], "error_1_of_1": ["error"],
                           "ok_then_error_2_parts": ["ok", "error"],
                           "ok_then_ok_2_parts": ["ok", "ok"]}.items():
        worker = Box(finished_recving_reqs=set(), xfer_stats=Mock())
        pull = Box(d_req_id="r", pull_tasks_count=len(responses))
        for kind in responses:
            result(worker, Box(ok_reqs=["r"] if kind == "ok" else None,
                               err_reqs=["r"] if kind == "error" else None, err_msg="mock timeout"), {"r": pull})
        done = asyncio.run(drain(worker))
        output["moon_responses"][tag] = {"pending_parts": pull.pull_tasks_count, "finished_recv": sorted(done),
                                         "failed_recv_counter_calls": worker.xfer_stats.record_failed_recv.call_count}
        assert bool(done) == ("error" not in responses)

    mark = method(NIXL, "NixlBaseConnectorWorker", "_handle_failed_transfer")
    invalid = method(NIXL, "NixlBaseConnectorWorker", "get_block_ids_with_load_errors")
    output["nixl_failed_transfer"] = {}
    for hybrid in (False, True):
        worker = Box(_recving_metadata={"r": Box(local_block_ids=[[10, 11], [20]])},
                     _is_hma_required=hybrid, _invalid_block_ids=queue.Queue(),
                     _failed_recv_reqs=queue.Queue(), xfer_stats=Mock())
        mark(worker, "r", None)
        block_ids = sorted(invalid(worker))
        failed = worker._failed_recv_reqs.get_nowait()
        output["nixl_failed_transfer"][str(hybrid)] = {"failed_request_queue": failed,
                                                       "invalid_blocks": block_ids}
        assert failed == "r" and block_ids == ([] if hybrid else [10, 11]) and not invalid(worker)

    aggregate = method("distributed/kv_transfer/kv_connector/utils.py", "KVOutputAggregator", "aggregate")
    output["tp2_aggregation"] = {}
    for done_count, invalid_blocks in ((0, set()), (1, set()), (2, set()), (1, {11})):
        aggregator = Box(_expected_finished_count=2, _recv_remaining_count={}, _send_remaining_count={})
        inputs = []
        for rank in range(2):
            kv = Box(expected_finished_count=0, finished_sending=None,
                     finished_recving={"r"} if rank < done_count else None,
                     kv_connector_stats=None, kv_connector_worker_meta=None, kv_cache_events=None,
                     invalid_block_ids=invalid_blocks if rank == 0 else set())
            inputs.append(Box(kv_connector_output=kv))
        combined = aggregate(aggregator, inputs).kv_connector_output
        terminal = sorted(combined.finished_recving or ())
        assert terminal == (["r"] if done_count == 2 else []) and combined.invalid_block_ids == invalid_blocks
        output["tp2_aggregation"][f"{done_count}_terminal_{len(invalid_blocks)}_invalid"] = {
            "finished_recv": terminal, "invalid_blocks": sorted(combined.invalid_block_ids)}

    promote = method(SCHED, "Scheduler", "_try_promote_blocked_waiting_request")
    update = method(SCHED, "Scheduler", "_update_waiting_for_remote_kv")
    output["scheduler"] = {}
    for label, done, failed in (("no_signal", False, False), ("only_marked_failed", False, True),
                                ("only_marked_finished", True, False), ("invalid_and_finished", True, True)):
        cache = Mock()
        req = Box(request_id="r", status=state.WAITING_FOR_REMOTE_KVS, num_preemptions=0,
                  num_tokens=32, num_computed_tokens=0 if failed else 32)
        sched = Box(connector=Box(), finished_recving_kv_req_ids={"r"} if done else set(),
                    failed_recving_kv_req_ids={"r"} if failed else set(), kv_cache_manager=cache)
        sched._update_waiting_for_remote_kv = lambda r: update(sched, r)
        promoted = promote(sched, req)
        output["scheduler"][label] = {"promoted": promoted, "status": req.status,
              "computed_after": req.num_computed_tokens, "cache_blocks_calls": cache.cache_blocks.call_count,
              "free_calls": cache.free.call_count}
        assert promoted == done and cache.cache_blocks.call_count == int(done and not failed)

    invalidate = method(SCHED, "Scheduler", "_update_requests_with_invalid_blocks")
    output["scheduler_invalid_block_lookup"] = {}
    for groups in (([10, 11],), ([10, 11], [20, 21])):
        cache = Mock()
        cache.get_block_ids.return_value = groups
        req = Box(request_id="r", num_computed_tokens=32, num_cached_tokens=0)
        try:
            affected, _, _ = invalidate(Box(kv_cache_manager=cache, block_size=16),
                                        [req], {11}, {}, evict_blocks=False)
            assert affected == {"r"} and req.num_computed_tokens == 16 and len(groups) == 1
            observation = {"affected": sorted(affected), "computed_after": req.num_computed_tokens}
        except ValueError as error:
            assert len(groups) == 2 and "too many values to unpack" in str(error)
            observation = {"error": f"{type(error).__name__}: {error}"}
        output["scheduler_invalid_block_lookup"][str(len(groups))] = observation
    for f in ("config/kv_transfer.py", "v1/worker/kv_connector_model_runner_mixin.py",
              "v1/worker/gpu/kv_connector.py", "v1/outputs.py", "distributed/kv_transfer/kv_connector/utils.py",
              V1+"nixl/connector.py", "v1/engine/core.py"):
        read(f)
    return {"execution": "CPU, installed AST method bodies with mocked state and queues; no vLLM import",
            "source_sha256": hashes, "inspected_method_lines": methods, "observations": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = replay(args.vllm_package)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")

"""Observe the installed Mooncake worker's successful transfer and error counters."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.stats import MooncakeKVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import MooncakeConnectorWorker
from vllm.v1.worker.gpu_worker import Worker


class TransferObserver(Worker):
    def initialize_from_config(self, kv_cache_config):
        cfg = self.vllm_config.kv_transfer_config
        if cfg and cfg.kv_connector == "MooncakeConnector":
            rank = int(self.rank)
            role = cfg.kv_role
            directory = Path(os.environ["INFERLAB_MOONCAKE_EVENTS"])
            path = directory / f"{role}-rank{rank}.jsonl"
            path.touch(exist_ok=False)

            def record(kind, **values):
                fields = {"clock_ns": time.monotonic_ns(), "kind": kind, "rank": rank,
                          "role": role, **values}
                # The transfer engine can use multiple sender threads.
                with path.open("ab", buffering=0) as stream:
                    stream.write((json.dumps(fields) + "\n").encode("ascii"))

            cls = MooncakeKVConnectorStats
            original_transfer = cls.record_transfer
            batch = threading.local()
            batch_requests = {}
            lock = threading.Lock()
            connector = MooncakeConnectorWorker
            prepare = connector._build_transfer_params
            send = connector._send_blocks

            async def build_params(worker, ready_reqs, meta, local_regions, remote_regions):
                prepared = await prepare(worker, ready_reqs, meta, local_regions, remote_regions)
                src_ptrs, _, _, errors, _ = prepared
                if src_ptrs:
                    # A successful native write can represent several ready requests.
                    hashes = sorted(hashlib.sha256(s.transfer_id.encode()).hexdigest()
                                    for rid, s in ready_reqs if rid not in errors and any(meta.req_blocks[rid][1]))
                    with lock:
                        batch_requests[id(src_ptrs)] = hashes
                return prepared

            def send_blocks(worker, remote_session, src_ptrs, dst_ptrs, lengths):
                with lock:
                    batch.requests = batch_requests.pop(id(src_ptrs))
                try:
                    return send(worker, remote_session, src_ptrs, dst_ptrs, lengths)
                finally:
                    del batch.requests

            connector._build_transfer_params = build_params
            connector._send_blocks = send_blocks

            def transfer(stats, duration_s, total_bytes, num_descs):
                original_transfer(stats, duration_s, total_bytes, num_descs)
                record("transfer", duration_s=float(duration_s), bytes=int(total_bytes),
                       descriptors=int(num_descs), request_hashes=batch.requests)

            cls.record_transfer = transfer

            def observe_error(name):
                original = getattr(cls, name)

                def wrapped(stats):
                    original(stats)
                    record(name)
                setattr(cls, name, wrapped)

            for name in ("record_failed_transfer", "record_failed_recv", "record_kv_expired_req"):
                observe_error(name)
        return super().initialize_from_config(kv_cache_config)

"""Observe completed synchronous vLLM requests without changing allocation decisions."""
import json
import os
from collections import defaultdict
from pathlib import Path
from vllm.v1.core.sched.scheduler import Scheduler


class ObservedScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_path = Path(os.environ["INFERLAB_SCHEDULE_EVENTS"])
        self.scheduled_work = defaultdict(lambda: {"scheduled": 0, "frontier": 0, "repeated": 0,
                                                   "evictions": [], "replayed_ranges": []})

    def _update_after_schedule(self, scheduler_output):
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            start = self.requests[rid].num_computed_tokens
            end = start + count
            record = self.scheduled_work[rid]
            repeat = max(0, min(end, record["frontier"]) - start)
            if repeat:
                record["replayed_ranges"].append([start, start + repeat])
            record["repeated"] += repeat
            record["scheduled"] += count
            record["frontier"] = max(record["frontier"], end)
        return super()._update_after_schedule(scheduler_output)

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        self.scheduled_work[request.request_id]["evictions"].append(
            {"computed_before_free": request.num_computed_tokens, "generated": request.num_output_tokens}
        )
        return super()._preempt_request(request, timestamp, drop_stale_output)

    def _free_request(self, request, delay_free_blocks=False):
        row = self.scheduled_work.pop(request.request_id, {})
        row.update(id=request.request_id, prompt=request.num_prompt_tokens, generated=request.num_output_tokens,
                   preemptions=request.num_preemptions, status=str(request.status))
        with self.audit_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return super()._free_request(request, delay_free_blocks)

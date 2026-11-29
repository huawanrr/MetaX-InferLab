"""Record query ranges for tagged WikiText requests in synchronous vLLM V1."""
import json
import os
import re
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler


class CorpusScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.corpus_trace = Path(os.environ["INFERLAB_CORPUS_TRACE"])
        self.corpus_trace.touch(exist_ok=False)

    def _update_after_schedule(self, scheduler_output):
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            tagged = re.search(r"wikitext2-[0-9a-f]{12}-[0-9]{2}", rid)
            if tagged:
                req = self.requests[rid]
                start = req.num_computed_tokens
                event = {"request": tagged.group(), "start": start, "end": start + count,
                         "prompt_tokens": req.num_prompt_tokens,
                         "preemptions": req.num_preemptions}
                with self.corpus_trace.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
        return super()._update_after_schedule(scheduler_output)

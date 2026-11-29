"""Profile-only RPC extension for the compiled TP4 service."""
import os

from serving_worker import ServingWorker


class CompiledProfileWorker(ServingWorker):
    def inferlab_profile_trace(self, action, tag=None):
        if action == "status":
            return {"action": "status", "rank": int(self.rank), "pid": os.getpid(),
                    "active": getattr(self, "_inferlab_compiled_observer", None) is not None,
                    "source_sha256": os.environ["INFERLAB_EXPECTED_ATTENTION_SHA256"]}
        from compiled_profile_observer import control
        return control(self, action, tag)

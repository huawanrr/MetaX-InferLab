"""Select the isolated C500 attention module when this directory is on PYTHONPATH."""
import importlib.abc
import importlib.util
import sys
from pathlib import Path

MODULE = "vllm.v1.attention.ops.triton_unified_attention"
PATCHED = Path(__file__).with_name("triton_unified_attention.py")

class AttentionFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == MODULE:
            if not PATCHED.is_file():
                raise ImportError(f"Missing C500 attention override: {PATCHED}")
            return importlib.util.spec_from_file_location(fullname, PATCHED)
        return None

sys.meta_path.insert(0, AttentionFinder())

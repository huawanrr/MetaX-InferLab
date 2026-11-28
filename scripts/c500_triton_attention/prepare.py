"""Create a local copy with smaller 512-wide BF16 Triton launch parameters."""
import hashlib
from pathlib import Path

import vllm

module = Path(vllm.__file__).parent / "v1/attention/ops/triton_unified_attention.py"
source = module.read_bytes()
text = source.decode()
old = '    launch_kwargs: dict[str, int] = {}\n'
new = (
    '    # C500: keep the 512-wide BF16 attention tiles within 64 KiB.\n'
    '    if head_size == 512 and q.element_size() == 2:\n'
    '        tile_size = min(tile_size, 16)\n'
    '        launch_num_stages = 1\n'
    + old
)
if text.count(old) != 1:
    raise RuntimeError(f"Unexpected attention source in {module}")
target = Path(__file__).with_name(module.name)
updated = text.replace(old, new)
compile(updated, str(target), "exec")
pending = target.with_suffix(".tmp")
pending.write_text(updated)
pending.replace(target)
print(f"Original SHA-256 {hashlib.sha256(source).hexdigest()}")
print(f"Prepared {target}")

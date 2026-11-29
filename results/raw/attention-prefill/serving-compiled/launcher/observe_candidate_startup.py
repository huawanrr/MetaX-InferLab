"""Observe only workers identified by this experiment's startup receipts."""
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
out = Path(sys.argv[2])
deadline = time.monotonic() + 1000
last = None
last_saved = 0.0
with out.open('x') as stream:
    while time.monotonic() < deadline:
        workers = []
        for receipt in sorted((root / 'blockm32_q2048/provenance').glob('rank-*.json')):
            try:
                row = json.loads(receipt.read_bytes())
                pid = row['pid']
                p = Path(f'/proc/{pid}/stat')
                if p.exists():
                    fields = p.read_text().split(') ', 1)[1].split()
                    workers.append({'rank': row['rank'], 'pid': pid, 'state': fields[0],
                                    'ppid': int(fields[1]), 'start_ticks': int(fields[19]),
                                    'rss_pages': int(fields[21]), 'exit_code': int(fields[49])})
                else:
                    workers.append({'rank': row['rank'], 'pid': pid, 'state': 'missing'})
            except (OSError, ValueError, KeyError):
                pass
        log = root / 'blockm32_q2048/server/stdout.log'
        error_seen = log.exists() and 'died unexpectedly' in log.read_text(errors='replace')
        ready = (root / 'blockm32_q2048/ready.utc').exists()
        status = root / 'status'
        marker = ([(w['pid'], w['state']) for w in workers], error_seen, ready, status.exists())
        now = time.monotonic()
        if marker != last or now - last_saved >= 1:
            mem = {}
            for name in ('memory.current', 'memory.peak', 'memory.events'):
                p = Path('/sys/fs/cgroup') / name
                if p.exists():
                    mem[name] = p.read_text().strip()
            stream.write(json.dumps({'utc': time.strftime('%FT%TZ', time.gmtime()),
                                     'monotonic_s': now, 'workers': workers,
                                     'worker_died_log': error_seen, 'ready': ready,
                                     'run_status': status.read_text().strip() if status.exists() else None,
                                     'cgroup': mem}) + '\n')
            stream.flush()
            last, last_saved = marker, now
        if ready or status.exists():
            break
        time.sleep(.1)

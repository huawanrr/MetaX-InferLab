"""Warm the accepted W8 service before attaching a diagnostic-only launch observer."""
import argparse
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serving_compare as serving

# This is a dedicated process for two-token diagnostics, not the service benchmark.
serving.OUTPUT = 2
SHA = 'd3e60b5b8fdf9002e5ed6f9cdf08950b5253c5a0ae5083f7174af5a8a2e2063b'


def rpc(base, out, action, tag=None):
    body = {'method': 'inferlab_profile_trace', 'kwargs': {'action': action}, 'timeout': 120}
    if tag is not None:
        body['kwargs']['tag'] = tag
    serving.save(out / f'rpc-{action}-request.json', body)
    with serving.post(base + '/collective_rpc', body, 130) as response:
        raw = response.read()
    (out / f'rpc-{action}-response.bin').write_bytes(raw)
    value = json.loads(raw)
    serving.save(out / f'rpc-{action}-response.json', value)
    rows = value['results']
    if (len(rows) != 4 or {r['rank'] for r in rows} != {0, 1, 2, 3}
            or len({r['pid'] for r in rows}) != 4 or any(r['source_sha256'] != SHA for r in rows)
            or any(r['action'] != action or (action != 'status' and r['tag'] != tag) for r in rows)):
        raise ValueError('Incomplete four-rank W8 provenance')
    if action == 'status' and any(r['active'] for r in rows):
        raise ValueError('A profile observer was already attached before warmup')
    return rows


def request(base, root, phase, prompt):
    out = root / phase
    out.mkdir()
    body = {'model': serving.MODEL, 'prompt': prompt, 'max_tokens': 2, 'ignore_eos': True,
            'temperature': 0, 'seed': 9126, 'add_special_tokens': False, 'stream': True,
            'return_token_ids': True, 'stream_options': {'include_usage': True}, 'cache_salt': uuid4().hex}
    row = {'phase': phase, 'cache_salt': body['cache_salt'], 'prompt_ids_sha256': serving.ids_hash(prompt),
           'scope': 'Instrumented diagnostic; excluded from performance A/B', 'errors': []}
    before = serving.metrics(base, out / 'before.prom.gz')
    try:
        serving.stream(base, out, body, row, 600)
        deadline = time.monotonic() + 20
        while True:
            after = serving.metrics(base, out / 'after.prom.gz')
            delta = {s: after[s] - before[s] for s in serving.SOURCES}
            if sum(delta.values()) >= len(prompt) or time.monotonic() >= deadline:
                break
            time.sleep(.3)
        row['prompt_source_deltas'] = delta
        if delta != dict(zip(serving.SOURCES, (8192, 0, 0))):
            raise ValueError(f'Unexpected prompt sources: {delta}')
    except Exception as error:
        row['errors'].append(f'{type(error).__name__}: {error}')
        raise
    finally:
        serving.save(out / 'result.json', row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.base = args.base.rstrip('/')
    args.out.mkdir(exist_ok=False)
    with urlopen(args.base + '/v1/models', timeout=20) as response:
        models = json.load(response)
    serving.save(args.out / 'models.json', models)
    if not any(m['id'] == serving.MODEL and m['max_model_len'] >= 8194 for m in models['data']):
        raise ValueError('Missing model or insufficient context')
    with serving.post(args.base + '/tokenize', {'model': serving.MODEL, 'prompt': serving.CORPUS,
                                               'add_special_tokens': False}, 30) as response:
        vocab = json.load(response)['tokens']
    if not vocab or any(type(t) is not int or t < 0 for t in vocab):
        raise ValueError('Invalid token vocabulary')
    prompt = random.Random(9126).choices(vocab, k=8192)
    serving.save(args.out / 'prompt.json', prompt)
    initial = rpc(args.base, args.out, 'status')
    warmup = request(args.base, args.out, 'warmup', prompt)
    tag = 'w8-compiled-8k'
    attempted_attach = profiling = False
    primary_error = None
    cleanup_errors = []
    try:
        attempted_attach = True
        begin = rpc(args.base, args.out, 'begin', tag)
        if {(r['rank'], r['pid']) for r in begin} != {(r['rank'], r['pid']) for r in initial}:
            raise ValueError('Workers changed after warmup')
        # Mark the request before dispatch so cleanup also attempts a stop on a partial failure.
        profiling = True
        with serving.post(args.base + '/start_profile', {}, 120) as response:
            response.read()
        profiled = request(args.base, args.out, 'profile', prompt)
        comparison = {
            'same_input': warmup['prompt_ids_sha256'] == profiled['prompt_ids_sha256'],
            'different_salts': warmup['cache_salt'] != profiled['cache_salt'],
            'same_output_ids': warmup['token_ids'] == profiled['token_ids'],
            'same_text': warmup['text'] == profiled['text']}
        serving.save(args.out / 'output-comparison.json', comparison)
        if not all(comparison.values()):
            raise ValueError('Warmup and profiled request failed input/output isolation checks')
    except Exception as error:
        primary_error = error
        serving.save(args.out / 'failure.json', {'error': f'{type(error).__name__}: {error}'})
    finally:
        if attempted_attach:
            try:
                ended = rpc(args.base, args.out, 'end', tag)
                if {(r['rank'], r['pid']) for r in ended} != {(r['rank'], r['pid']) for r in initial}:
                    raise ValueError('Workers changed before observer cleanup')
            except Exception as error:
                cleanup_errors.append(f'Observer end: {type(error).__name__}: {error}')
        if profiling:
            try:
                with serving.post(args.base + '/stop_profile', {}, 180) as response:
                    response.read()
            except Exception as error:
                cleanup_errors.append(f'Profiler stop: {type(error).__name__}: {error}')
        serving.save(args.out / 'cleanup.json', {'attempted_attach': attempted_attach,
                     'attempted_profile': profiling, 'errors': cleanup_errors})
    if primary_error is not None:
        raise primary_error
    if cleanup_errors:
        raise RuntimeError(' / '.join(cleanup_errors))


if __name__ == '__main__':
    main()

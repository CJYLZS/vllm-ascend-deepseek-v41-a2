#!/usr/bin/env python3
"""Measure isolated rc2 serving windows; never count SSE chunks as tokens.

wall_ms_per_engine_output includes prefill and drain, not pure decode latency.
ITL is per request per engine output (possibly multiple speculative tokens).
A_spec = 1 + accepted draft tokens / draft events, from engine counters.
"""
import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request

FILLER = ('The following is a maintenance log for a distributed storage cluster. '
          'Each line records a shard id, a checksum, and a short human note. ')
M_STEPS = 'vllm:iteration_tokens_total_count'
M_GEN = 'vllm:generation_tokens_total'
M_ITL_SUM = 'vllm:inter_token_latency_seconds_sum'
M_ITL_CNT = 'vllm:inter_token_latency_seconds_count'
M_DRAFTS = 'vllm:spec_decode_num_drafts_total'
M_ACCEPT = 'vllm:spec_decode_num_accepted_tokens_total'
WANT = {M_STEPS, M_GEN, M_ITL_SUM, M_ITL_CNT, M_DRAFTS, M_ACCEPT,
        'vllm:prompt_tokens_total'}


def post(port, path, payload):
    req = urllib.request.Request(f'http://127.0.0.1:{port}{path}',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=1800)


def metrics(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=30) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        key, val = line.rsplit(' ', 1)
        key = key.split('{', 1)[0]
        if key in WANT:
            out[key] = out.get(key, 0.) + float(val)
    return out


def tokenize(port, model, text):
    with post(port, '/tokenize', {'model': model, 'prompt': text}) as r:
        return json.load(r)['count']


def build_prompt(port, model, target):
    body = FILLER * max(1, target // 20)
    while tokenize(port, model, body) < target:
        body *= 2
    lo, hi = 0, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokenize(port, model, body[:mid]) <= target:
            lo = mid
        else:
            hi = mid - 1
    return body[:lo]


def one_request(port, model, prompt, out_tokens, ignore_eos=True):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
               'max_tokens': out_tokens, 'temperature': 0, 'ignore_eos': ignore_eos,
               'stream': True, 'stream_options': {'include_usage': True}}
    start = time.perf_counter()
    first = last = None
    chunks = 0
    usage = None
    output_text = []
    with post(port, '/v1/chat/completions', payload) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            obj = json.loads(body)
            if obj.get('error'):
                raise RuntimeError(obj['error'])
            if obj.get('usage'):
                usage = obj['usage']
            for choice in obj.get('choices', []):
                delta = choice.get('delta') or {}
                if any(delta.get(k) for k in ('content', 'reasoning', 'reasoning_content')):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
                    output_text.extend(delta[k] for k in ('content', 'reasoning', 'reasoning_content') if delta.get(k))
    if (not usage or not 0 < usage.get('completion_tokens', 0) <= out_tokens
            or (ignore_eos and usage['completion_tokens'] != out_tokens)):
        raise RuntimeError(f'Incomplete request: expected={out_tokens}, usage={usage}')
    return {'ttft': first - start if first else None, 'chunks': chunks,
            'usage': usage, 'decode_seconds': last - first if first else None,
            'output_text': ''.join(output_text)}


def run_point(port, model, prompt, out_tokens, conc, reps, ignore_eos=True):
    rows = []
    for rep in range(reps):
        m0 = metrics(port)
        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futures = [pool.submit(one_request, port, model, prompt, out_tokens, ignore_eos=ignore_eos)
                       for _ in range(conc)]
            outs = [f.result() for f in futures]
        wall = time.perf_counter() - start
        m1 = metrics(port)
        delta = {k: m1.get(k, 0.) - m0.get(k, 0.) for k in WANT}
        gen = sum(r['usage']['completion_tokens'] for r in outs)
        if gen != delta[M_GEN]:
            raise RuntimeError(f'Usage/metrics mismatch: {gen} vs {delta[M_GEN]}')
        steps = delta[M_STEPS]
        if steps <= 0:
            raise RuntimeError('No engine output observations')
        drafts = delta[M_DRAFTS]
        a_spec = 1 + delta[M_ACCEPT] / drafts if drafts else None
        itl_ms = delta[M_ITL_SUM] * 1000 / delta[M_ITL_CNT] if delta[M_ITL_CNT] else None
        row = {'conc': conc, 'rep': rep, 'wall': wall, 'steps': steps,
               'gen': gen, 'gen_metric': delta[M_GEN], 'A_spec': a_spec,
               'tokens_per_engine_output': gen / steps,
               'wall_ms_per_engine_output': wall * 1000 / steps,
               'agg_tok_s': gen / wall, 'per_stream_tok_s': gen / wall / conc,
               'itl_ms': itl_ms, 'ttft': statistics.median(r['ttft'] for r in outs),
               'metric_delta': delta, 'requests': outs}
        rows.append(row)
        print(f'[bench] c={conc} rep={rep} end2end={gen/wall/conc:.2f} tok/s/stream '
              f'aggregate={gen/wall:.2f} ITL/output={itl_ms:.2f}ms '
              f'A_spec={a_spec} TTFT={row["ttft"]:.3f}s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--model', default='DeepSeek-V4.1-Flash')
    ap.add_argument('--prompt-tokens', type=int, default=8192)
    ap.add_argument('--out-tokens', type=int, default=256)
    ap.add_argument('--conc', default='1,4,8')
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--json-out')
    ap.add_argument('--natural-eos', action='store_true')
    ap.add_argument('--task', default='', help='Append a real instruction after the filler')
    args = ap.parse_args()
    if args.quick:
        args.prompt_tokens, args.out_tokens, args.reps, args.conc = 128, 32, 1, '1'
    with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/v1/models', timeout=30) as response:
        served = json.load(response)['data']
    if args.model not in {entry['id'] for entry in served}:
        raise RuntimeError(f'Unexpected service identity: {served}')
    prompt = build_prompt(args.port, args.model, args.prompt_tokens)
    if args.task:
        prompt += '\n\nTask: ' + args.task
    print(f'[bench] raw prompt={tokenize(args.port,args.model,prompt)}, '
          f'out={args.out_tokens}; warmup=32 tokens; prefix cache warmed', flush=True)
    one_request(args.port, args.model, prompt, 32)
    rows = []
    for c in map(int, args.conc.split(',')):
        # First use of each batch bucket may compile kernels or populate caches.
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            list(pool.map(lambda _: one_request(args.port, args.model, prompt, 32), range(c)))
        rows += run_point(args.port, args.model, prompt, args.out_tokens, c, args.reps,
                          ignore_eos=not args.natural_eos)
        if args.json_out:
            with open(args.json_out, 'w') as f:
                json.dump(rows, f, indent=2)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""4-node 2P2D repo-aligned benchmark matching bench/bench.py & README methodology.

- Exact same FILLER prompt, /tokenize calibration (via a Prefill backend), temperature=0, ignore_eos=True.
- Aggregates Prometheus /metrics counters across all Decode backends (e.g. D1 + D2).
- Reports per-step ITL (ms), A_spec, normalized TPS_stream/TPS_agg (A=3/4/5), real tok/s, and median TTFT.
"""
import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request

FILLER = (
    'The following is a maintenance log for a distributed storage cluster. '
    'Each line records a shard id, a checksum, and a short human note. '
)
M_STEPS = 'vllm:iteration_tokens_total_count'
M_GEN = 'vllm:generation_tokens_total'
M_ITL_SUM = 'vllm:inter_token_latency_seconds_sum'
M_ITL_CNT = 'vllm:inter_token_latency_seconds_count'
M_DRAFTS = 'vllm:spec_decode_num_drafts_total'
M_ACCEPT = 'vllm:spec_decode_num_accepted_tokens_total'
WANT = {M_STEPS, M_GEN, M_ITL_SUM, M_ITL_CNT, M_DRAFTS, M_ACCEPT, 'vllm:prompt_tokens_total'}


def post_url(base_url, path, payload, timeout=1800):
    req = urllib.request.Request(
        f'{base_url}{path}',
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def scrape_metrics(decoder_urls):
    out = {k: 0.0 for k in WANT}
    for url in decoder_urls:
        with urllib.request.urlopen(f'{url}/metrics', timeout=30) as r:
            text = r.read().decode()
        for line in text.splitlines():
            if not line or line.startswith('#'):
                continue
            key, val = line.rsplit(' ', 1)
            key = key.split('{', 1)[0]
            if key in WANT:
                out[key] += float(val)
    return out


def tokenize(tok_url, model, text):
    with post_url(tok_url, '/tokenize', {'model': model, 'prompt': text}, timeout=120) as r:
        return json.load(r)['count']


def build_prompt(tok_url, model, target):
    body = FILLER * max(1, target // 20)
    while tokenize(tok_url, model, body) < target:
        body *= 2
    lo, hi = 0, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokenize(tok_url, model, body[:mid]) <= target:
            lo = mid
        else:
            hi = mid - 1
    return body[:lo]


def one_request(proxy_url, model, prompt, out_tokens, ignore_eos=True):
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': out_tokens,
        'temperature': 0,
        'ignore_eos': ignore_eos,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    start = time.perf_counter()
    first = last = None
    usage = None
    with post_url(proxy_url, '/v1/chat/completions', payload) as resp:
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
    if not usage or usage.get('completion_tokens', 0) <= 0:
        raise RuntimeError(f'Incomplete request: usage={usage}')
    return {
        'ttft': (first - start) if first else None,
        'usage': usage,
        'decode_s': (last - first) if (first and last) else None,
    }


def run_decode_matrix(proxy_url, tok_url, decoder_urls, model, prompt_tokens, out_tokens, concs, reps):
    prompt = build_prompt(tok_url, model, prompt_tokens)
    actual_ptok = tokenize(tok_url, model, prompt)
    print(f'\n=== DECODE {prompt_tokens} -> {out_tokens} (calibrated={actual_ptok}, reps={reps}) ===', flush=True)
    for _ in range(2):
        one_request(proxy_url, model, prompt, 16, ignore_eos=True)
    summary = []
    for c in concs:
        itls, ttfts, aspecs, aggs = [], [], [], []
        for rep in range(reps):
            m0 = scrape_metrics(decoder_urls)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
                outs = [
                    f.result()
                    for f in [pool.submit(one_request, proxy_url, model, prompt, out_tokens) for _ in range(c)]
                ]
            wall = time.perf_counter() - t0
            m1 = scrape_metrics(decoder_urls)
            delta = {k: m1[k] - m0[k] for k in WANT}
            gen = sum(r['usage']['completion_tokens'] for r in outs)
            itl_ms = (delta[M_ITL_SUM] * 1000.0 / delta[M_ITL_CNT]) if delta[M_ITL_CNT] > 0 else 0.0
            a_spec = (1.0 + delta[M_ACCEPT] / delta[M_DRAFTS]) if delta[M_DRAFTS] > 0 else 1.0
            ttft_med = statistics.median(r['ttft'] for r in outs if r['ttft'] is not None)
            itls.append(itl_ms)
            ttfts.append(ttft_med)
            aspecs.append(a_spec)
            aggs.append(gen / wall)
            print(
                f'  c={c:2d} rep={rep} ITL_step={itl_ms:6.2f}ms A_spec={a_spec:.3f} '
                f'TTFT={ttft_med:.3f}s real_stream={gen/wall/c:6.1f} real_agg={gen/wall:7.1f} wall={wall:.2f}s',
                flush=True,
            )
        itl_m = statistics.median(itls)
        ttft_m = statistics.median(ttfts)
        aspec_m = statistics.median(aspecs)
        s3, s4, s5 = (1000.0 * a / itl_m for a in (3, 4, 5))
        summary.append((c, itl_m, aspec_m, s3, s4, s5, c * s3, c * s4, c * s5, ttft_m, statistics.median(aggs)))
    print(f'--- MEDIAN SUMMARY ({prompt_tokens} -> {out_tokens}) ---', flush=True)
    for c, itl_m, aspec_m, s3, s4, s5, a3, a4, a5, ttft_m, ragg in summary:
        print(
            f'  C={c:2d} | ITL={itl_m:5.2f}ms | A_spec={aspec_m:.2f} | '
            f'stream(3/4/5)={s3:5.1f}/{s4:5.1f}/{s5:5.1f} | '
            f'agg(3/4/5)={a3:6.0f}/{a4:6.0f}/{a5:6.0f} | TTFT={ttft_m:.3f}s | real_agg={ragg:.0f}',
            flush=True,
        )


def run_cold_prefill(proxy_url, tok_url, model):
    print('\n=== COLD PREFILL (cached=0, out=1, matching 7K/27K/109K) ===', flush=True)
    for idx, (target, multi_c) in enumerate([(6866, 16), (27262, 8), (109065, 4)]):
        base = build_prompt(tok_url, model, target - 16)
        p1 = f'UNIQUE_COLD_SINGLE_{idx}_{time.time_ns()}: ' + base
        t0 = time.perf_counter()
        r1 = one_request(proxy_url, model, p1, 1, ignore_eos=True)
        e2e = time.perf_counter() - t0
        ptok = r1['usage']['prompt_tokens']
        cached = (r1['usage'].get('prompt_tokens_details') or {}).get('cached_tokens', 0)
        print(f'  ~{target//1000}K c= 1 ptok={ptok} cached={cached} TTFT={e2e:.3f}s tps={ptok/e2e:.1f}', flush=True)
        prompts = [f'UNIQUE_COLD_MULTI_{idx}_{j}_{time.time_ns()}: ' + base for j in range(multi_c)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=multi_c) as pool:
            outs = [f.result() for f in [pool.submit(one_request, proxy_url, model, pm, 1, True) for pm in prompts]]
        wall = time.perf_counter() - t0
        tot_ptok = sum(r['usage']['prompt_tokens'] for r in outs)
        tot_cached = sum((r['usage'].get('prompt_tokens_details') or {}).get('cached_tokens', 0) for r in outs)
        print(
            f'  ~{target//1000}K c={multi_c:2d} tot_ptok={tot_ptok} cached={tot_cached} wall={wall:.3f}s agg_tps={tot_ptok/wall:.1f}',
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--proxy-url', default='http://127.0.0.1:8000')
    ap.add_argument('--tok-url', default='http://127.0.0.1:8101')
    ap.add_argument('--decoder-urls', default='http://10.0.0.13:8201,http://10.0.0.14:8202')
    ap.add_argument('--model', default='DeepSeek-V4.1-Flash')
    ap.add_argument('--prompts', default='8192,131072,262144')
    ap.add_argument('--out-tokens', type=int, default=1024)
    ap.add_argument('--conc', default='1,4,8,16,32')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--skip-cold-prefill', action='store_true')
    args = ap.parse_args()
    decoders = [u.strip() for u in args.decoder_urls.split(',') if u.strip()]
    concs = [int(x) for x in args.conc.split(',')]
    for pt in [int(x) for x in args.prompts.split(',')]:
        run_decode_matrix(args.proxy_url, args.tok_url, decoders, args.model, pt, args.out_tokens, concs, args.reps)
    if not args.skip_cold_prefill:
        run_cold_prefill(args.proxy_url, args.tok_url, args.model)
    print('\n=== REPO_ALIGNED_BENCH_DONE ===', flush=True)


if __name__ == '__main__':
    main()

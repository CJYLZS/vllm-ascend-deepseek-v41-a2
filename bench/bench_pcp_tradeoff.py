#!/usr/bin/env python3
"""Targeted benchmark for Prefill PCP / scheduling trade-offs and HoL reproduction.

Reproduces the observed production traffic pattern on Ascend A2/A3 PD clusters:
  - High prefix-cache hit multi-turn sessions (8K / 128K / 256K / 655K tokens,
    appending 256-1024 delta tokens per turn).
  - Interleaved giant cold Prefill "elephants" (256K-655K uncached tokens) that
    trigger FCFS Head-of-Line (HoL) blocking on Prefill nodes.

Supports 3 suites (--suites cold,hol,mix):
  1. cold: Isolated cold Prefill throughput & single-stream / concurrent TTFT.
  2. hol:  Direct HoL reproduction — compares cache-hit victim TTFT before and
           during concurrent giant cold Prefill(s).
  3. mix:  Timed mixed workload (multi-turn cache-hit stream + periodic cold
           elephants) with segmented hit/cold TTFT percentiles.

Pure Python stdlib (no third-party dependencies). Works against either a single
Prefill endpoint or a full PD Proxy.
"""

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request
import uuid

FILLER = (
    'The following is a maintenance log for a distributed storage cluster. '
    'Each line records a shard id, a checksum, and a short human note. '
)

P_METRICS = {
    'vllm:time_to_first_token_seconds_sum',
    'vllm:time_to_first_token_seconds_count',
    'vllm:request_queue_time_seconds_sum',
    'vllm:request_queue_time_seconds_count',
    'vllm:request_prefill_time_seconds_sum',
    'vllm:request_prefill_time_seconds_count',
    'vllm:prefix_cache_hits_total',
    'vllm:prefix_cache_queries_total',
    'vllm:external_prefix_cache_hits_total',
    'vllm:external_prefix_cache_queries_total',
}


def pct(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def post_url(base_url, path, payload, headers=None, timeout=1800):
    hdrs = {'Content-Type': 'application/json'}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        f'{base_url.rstrip("/")}{path}',
        data=json.dumps(payload).encode('utf-8'),
        headers=hdrs,
    )
    return urllib.request.urlopen(req, timeout=timeout)


def scrape_p_metrics(prefill_urls):
    out = {k: 0.0 for k in P_METRICS}
    if not prefill_urls:
        return out
    for url in prefill_urls:
        try:
            with urllib.request.urlopen(f'{url.rstrip("/")}/metrics', timeout=10) as r:
                text = r.read().decode('utf-8', errors='replace')
        except Exception as exc:
            print(f'[warn] failed to scrape {url}/metrics: {exc}', file=sys.stderr, flush=True)
            continue
        for line in text.splitlines():
            if not line or line.startswith('#'):
                continue
            parts = line.rsplit(' ', 1)
            if len(parts) != 2:
                continue
            key = parts[0].split('{', 1)[0]
            if key in out:
                try:
                    out[key] += float(parts[1])
                except ValueError:
                    pass
    return out


def diff_metrics(m0, m1):
    d = {k: max(0.0, m1[k] - m0[k]) for k in P_METRICS}
    ttft_sum = d['vllm:time_to_first_token_seconds_sum']
    q_sum = d['vllm:request_queue_time_seconds_sum']
    p_sum = d['vllm:request_prefill_time_seconds_sum']
    cnt = d['vllm:time_to_first_token_seconds_count']
    pc_q = d['vllm:prefix_cache_queries_total']
    pc_h = d['vllm:prefix_cache_hits_total']
    ext_q = d['vllm:external_prefix_cache_queries_total']
    ext_h = d['vllm:external_prefix_cache_hits_total']
    return {
        'reqs': int(round(cnt)),
        'ttft_sum_s': round(ttft_sum, 3),
        'queue_sum_s': round(q_sum, 3),
        'prefill_sum_s': round(p_sum, 3),
        'queue_share_pct': round(100.0 * q_sum / ttft_sum, 1) if ttft_sum > 0 else 0.0,
        'prefill_share_pct': round(100.0 * p_sum / ttft_sum, 1) if ttft_sum > 0 else 0.0,
        'hbm_hit_pct': round(100.0 * pc_h / pc_q, 1) if pc_q > 0 else 0.0,
        'ext_hit_pct': round(100.0 * ext_h / ext_q, 1) if ext_q > 0 else 0.0,
    }


def tokenize_count(tok_url, model, text):
    with post_url(tok_url, '/tokenize', {'model': model, 'prompt': text}, timeout=180) as r:
        return int(json.load(r)['count'])


class FastPromptBuilder:
    """Calibrates a 1024-token unit once so 655K-token prompts build in <1s."""

    def __init__(self, tok_url, model):
        self.tok_url = tok_url
        self.model = model
        self.unit_tokens = 1024
        self.unit_text = self._calibrate_unit(self.unit_tokens)
        self.chars_per_tok = len(self.unit_text) / self.unit_tokens

    def _calibrate_unit(self, target):
        body = FILLER * max(1, target // 20)
        while tokenize_count(self.tok_url, self.model, body) < target:
            body *= 2
        lo, hi = 0, len(body)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if tokenize_count(self.tok_url, self.model, body[:mid]) <= target:
                lo = mid
            else:
                hi = mid - 1
        return body[:lo]

    def make_prompt(self, target_tokens, salt=None):
        prefix = f'[session={salt or uuid.uuid4().hex}] '
        prefix_toks = max(8, int(len(prefix) / max(self.chars_per_tok, 1.0)))
        remain = max(16, target_tokens - prefix_toks)
        full_units = remain // self.unit_tokens
        rem_toks = remain % self.unit_tokens
        rem_chars = int(rem_toks * self.chars_per_tok)
        return prefix + (self.unit_text * full_units) + self.unit_text[:rem_chars]


def send_chat_request(
    url,
    model,
    prompt,
    out_tokens=1,
    session_id=None,
    ignore_eos=True,
    stream=True,
    timeout=1800,
):
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': out_tokens,
        'temperature': 0,
        'ignore_eos': ignore_eos,
        'stream': stream,
    }
    if stream:
        payload['stream_options'] = {'include_usage': True}
    if session_id:
        payload['user'] = session_id
    headers = {'X-Session-Id': session_id} if session_id else None

    t0 = time.perf_counter()
    first = last = None
    usage = None
    if stream:
        with post_url(url, '/v1/chat/completions', payload, headers=headers, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode('utf-8', errors='replace').strip()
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
        t_end = time.perf_counter()
        if first is None:
            first = t_end
    else:
        with post_url(url, '/v1/chat/completions', payload, headers=headers, timeout=timeout) as resp:
            obj = json.load(resp)
            if obj.get('error'):
                raise RuntimeError(obj['error'])
            usage = obj.get('usage')
        t_end = time.perf_counter()
        first = last = t_end

    usage = usage or {}
    ptok = int(usage.get('prompt_tokens') or 0)
    details = usage.get('prompt_tokens_details') or {}
    cached = int(details.get('cached_tokens') or 0)
    ctok = int(usage.get('completion_tokens') or 0)
    return {
        't_start': t0,
        'ttft_s': first - t0,
        'total_s': t_end - t0,
        'prompt_tokens': ptok,
        'cached_tokens': cached,
        'completion_tokens': ctok,
        'hit_ratio': (cached / ptok) if ptok > 0 else 0.0,
    }


def run_suite_cold(args, builder):
    print('\n' + '=' * 72, flush=True)
    print('SUITE 1: COLD PREFILL THROUGHPUT & TTFT (cached=0)', flush=True)
    print('=' * 72, flush=True)
    results = []
    for length in args.cold_lengths:
        for conc in args.cold_concs:
            prompts = [builder.make_prompt(length, salt=f'cold-{length}-{conc}-{i}-{uuid.uuid4().hex[:8]}')
                       for i in range(conc)]
            m0 = scrape_p_metrics(args.prefill_urls)
            wall0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(
                        send_chat_request,
                        args.url,
                        args.model,
                        p,
                        out_tokens=args.cold_out_tokens,
                        session_id=f'cold-{uuid.uuid4().hex[:10]}',
                        stream=True,
                    )
                    for p in prompts
                ]
                res = [f.result() for f in futs]
            wall = time.perf_counter() - wall0
            m1 = scrape_p_metrics(args.prefill_urls)
            md = diff_metrics(m0, m1)

            ttfts = [r['ttft_s'] for r in res]
            total_ptok = sum(r['prompt_tokens'] for r in res)
            total_cached = sum(r['cached_tokens'] for r in res)
            agg_tps = total_ptok / wall if wall > 0 else 0.0
            stream_tps = statistics.median([r['prompt_tokens'] / r['ttft_s'] for r in res if r['ttft_s'] > 0])
            row = {
                'target_tokens': length,
                'actual_tokens': int(statistics.median([r['prompt_tokens'] for r in res])),
                'conc': conc,
                'ttft_med_s': round(statistics.median(ttfts), 3),
                'ttft_max_s': round(max(ttfts), 3),
                'stream_tps': round(stream_tps, 1),
                'agg_tps': round(agg_tps, 1),
                'cached_tokens': total_cached,
                'wall_s': round(wall, 3),
                'p_metrics': md,
            }
            results.append(row)
            print(
                f'  len={row["actual_tokens"]:>7d} c={conc:<2d} | '
                f'TTFT med={row["ttft_med_s"]:>6.2f}s max={row["ttft_max_s"]:>6.2f}s | '
                f'stream={row["stream_tps"]:>7.0f} tok/s agg={row["agg_tps"]:>7.0f} tok/s | '
                f'cached={total_cached} | P_queue={md["queue_share_pct"]:>4.1f}%',
                flush=True,
            )
    return results


def run_suite_hol(args, builder):
    print('\n' + '=' * 72, flush=True)
    print(
        f'SUITE 2: HEAD-OF-LINE BLOCKING REPRO '
        f'(elephants={args.elephants}x{args.elephant_tokens}, victims={args.victim_lengths})',
        flush=True,
    )
    print('=' * 72, flush=True)

    # 1. Warm up victim prefix sessions (distinct sessions pinned via X-Session-Id/user).
    victims = []
    for idx, vlen in enumerate(args.victim_lengths):
        sid = f'hol-victim-{idx}-{uuid.uuid4().hex[:8]}'
        base_prompt = builder.make_prompt(vlen, salt=sid)
        warm = send_chat_request(
            args.url, args.model, base_prompt, out_tokens=args.victim_out_tokens, session_id=sid
        )
        victims.append({'sid': sid, 'target_len': vlen, 'base_prompt': base_prompt})
        print(
            f'  [warmup] victim#{idx} len={warm["prompt_tokens"]} '
            f'ttft={warm["ttft_s"]:.2f}s cached={warm["cached_tokens"]}',
            flush=True,
        )

    delta_tail = builder.make_prompt(args.victim_delta_tokens, salt='delta-base')

    # 2. Clean baseline: measure victim cache-hit TTFT with NO elephant running.
    base_res = []
    for idx, v in enumerate(victims):
        p = v['base_prompt'] + f'\n[turn=baseline-{idx}] ' + delta_tail
        r = send_chat_request(
            args.url, args.model, p, out_tokens=args.victim_out_tokens, session_id=v['sid']
        )
        base_res.append(r)
    base_ttfts = [r['ttft_s'] for r in base_res]
    base_hits = [r['hit_ratio'] * 100.0 for r in base_res]
    print(
        f'  [clean cache-hit baseline] n={len(base_res)} | '
        f'TTFT p50={pct(base_ttfts, 50):.2f}s p95={pct(base_ttfts, 95):.2f}s max={max(base_ttfts):.2f}s | '
        f'hit_rate={statistics.mean(base_hits):.1f}%',
        flush=True,
    )

    # 3. HoL stress: fire giant cold elephant(s), stagger, then fire victim waves.
    elephant_prompts = [
        builder.make_prompt(args.elephant_tokens, salt=f'elephant-{i}-{uuid.uuid4().hex[:8]}')
        for i in range(args.elephants)
    ]
    # If --same-session-hol is set, share victim[0]'s session_id with elephant[0]
    # so --enable-prefill-affinity guarantees they land on the exact same P node.
    elephant_sids = [
        victims[0]['sid'] if (args.same_session_hol and i == 0 and victims) else f'elephant-sid-{i}-{uuid.uuid4().hex[:8]}'
        for i in range(args.elephants)
    ]

    m0 = scrape_p_metrics(args.prefill_urls)
    ele_results = []
    vic_results = []
    total_workers = args.elephants + len(victims) * args.victim_waves
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, total_workers)) as ex:
        ele_futs = [
            ex.submit(
                send_chat_request,
                args.url,
                args.model,
                ep,
                out_tokens=args.cold_out_tokens,
                session_id=esid,
            )
            for ep, esid in zip(elephant_prompts, elephant_sids)
        ]
        time.sleep(args.hol_stagger_s)

        vic_futs = []
        for wave in range(args.victim_waves):
            for idx, v in enumerate(victims):
                p = v['base_prompt'] + f'\n[turn=hol-w{wave}-v{idx}-{uuid.uuid4().hex[:6]}] ' + delta_tail
                vic_futs.append((
                    v['target_len'],
                    ex.submit(
                        send_chat_request,
                        args.url,
                        args.model,
                        p,
                        out_tokens=args.victim_out_tokens,
                        session_id=v['sid'],
                    ),
                ))
            if wave + 1 < args.victim_waves:
                time.sleep(args.victim_wave_interval_s)

        for vlen, f in vic_futs:
            r = f.result()
            r['target_len'] = vlen
            vic_results.append(r)
        for f in ele_futs:
            ele_results.append(f.result())

    m1 = scrape_p_metrics(args.prefill_urls)
    md = diff_metrics(m0, m1)

    ele_ttfts = [r['ttft_s'] for r in ele_results]
    vic_ttfts = [r['ttft_s'] for r in vic_results]
    vic_hits = [r['hit_ratio'] * 100.0 for r in vic_results]
    print(
        f'  [elephants] n={len(ele_results)} len={ele_results[0]["prompt_tokens"]} | '
        f'TTFT p50={pct(ele_ttfts, 50):.2f}s max={max(ele_ttfts):.2f}s | '
        f'cached={sum(r["cached_tokens"] for r in ele_results)}',
        flush=True,
    )
    print(
        f'  [victims under HoL] n={len(vic_results)} | '
        f'TTFT min={min(vic_ttfts):.2f}s p50={pct(vic_ttfts, 50):.2f}s '
        f'p95={pct(vic_ttfts, 95):.2f}s max={max(vic_ttfts):.2f}s | '
        f'hit_rate={statistics.mean(vic_hits):.1f}% | '
        f'P_queue={md["queue_share_pct"]:.1f}% ({md["queue_sum_s"]:.1f}s)',
        flush=True,
    )
    for r in vic_results:
        print(
            f'    victim len={r["prompt_tokens"]:>7d} cached={r["cached_tokens"]:>7d} '
            f'({r["hit_ratio"]*100:>5.1f}%) TTFT={r["ttft_s"]:>6.2f}s total={r["total_s"]:>6.2f}s',
            flush=True,
        )

    return {
        'baseline_victim_ttft': {
            'p50_s': round(pct(base_ttfts, 50), 3),
            'p95_s': round(pct(base_ttfts, 95), 3),
            'max_s': round(max(base_ttfts), 3),
            'avg_hit_pct': round(statistics.mean(base_hits), 1),
        },
        'elephants': {
            'count': len(ele_results),
            'tokens': ele_results[0]['prompt_tokens'] if ele_results else 0,
            'p50_s': round(pct(ele_ttfts, 50), 3),
            'max_s': round(max(ele_ttfts), 3),
        },
        'hol_victim_ttft': {
            'count': len(vic_results),
            'min_s': round(min(vic_ttfts), 3),
            'p50_s': round(pct(vic_ttfts, 50), 3),
            'p95_s': round(pct(vic_ttfts, 95), 3),
            'max_s': round(max(vic_ttfts), 3),
            'avg_hit_pct': round(statistics.mean(vic_hits), 1),
        },
        'p_metrics': md,
    }


def run_suite_mix(args, builder):
    print('\n' + '=' * 72, flush=True)
    print(
        f'SUITE 3: MIXED PRODUCTION-LIKE WORKLOAD '
        f'(duration={args.mix_duration_s}s, hit_workers={args.mix_hit_workers}, '
        f'elephant_every={args.mix_elephant_interval_s}s x {args.elephant_tokens})',
        flush=True,
    )
    print('=' * 72, flush=True)

    # Pre-warm a pool of multi-turn sessions matching observed P1/P2 lengths.
    pool_lens = [8192, 65536, 131072, 262144, args.mix_long_session_tokens]
    sessions = []
    for idx, slen in enumerate(pool_lens):
        sid = f'mix-sess-{idx}-{uuid.uuid4().hex[:8]}'
        base = builder.make_prompt(slen, salt=sid)
        w = send_chat_request(args.url, args.model, base, out_tokens=args.victim_out_tokens, session_id=sid)
        sessions.append({'sid': sid, 'len': slen, 'base': base, 'turn': 0, 'lock': threading.Lock()})
        print(f'  [warmup] mix_sess#{idx} len={w["prompt_tokens"]} ttft={w["ttft_s"]:.2f}s', flush=True)

    delta_tail = builder.make_prompt(args.victim_delta_tokens, salt='mix-delta')
    stop_at = time.perf_counter() + args.mix_duration_s
    hit_records = []
    cold_records = []
    errors = []
    rec_lock = threading.Lock()

    def hit_worker(wid):
        rng = random.Random(1000 + wid)
        while time.perf_counter() < stop_at:
            s = rng.choice(sessions)
            with s['lock']:
                s['turn'] += 1
                t_idx = s['turn']
            prompt = s['base'] + f'\n[w{wid}-t{t_idx}-{uuid.uuid4().hex[:6]}] ' + delta_tail
            try:
                r = send_chat_request(
                    args.url, args.model, prompt, out_tokens=args.victim_out_tokens, session_id=s['sid']
                )
                with rec_lock:
                    hit_records.append(r)
            except Exception as exc:
                with rec_lock:
                    errors.append(f'hit_w{wid}: {exc}')
            time.sleep(args.mix_hit_think_s)

    def elephant_worker():
        idx = 0
        while time.perf_counter() < stop_at:
            ep = builder.make_prompt(args.elephant_tokens, salt=f'mix-ele-{idx}-{uuid.uuid4().hex[:8]}')
            esid = f'mix-ele-sid-{idx}-{uuid.uuid4().hex[:8]}'
            idx += 1
            try:
                r = send_chat_request(
                    args.url, args.model, ep, out_tokens=args.cold_out_tokens, session_id=esid
                )
                with rec_lock:
                    cold_records.append(r)
            except Exception as exc:
                with rec_lock:
                    errors.append(f'ele#{idx}: {exc}')
            sleep_left = min(args.mix_elephant_interval_s, max(0.0, stop_at - time.perf_counter()))
            if sleep_left > 0:
                time.sleep(sleep_left)

    m0 = scrape_p_metrics(args.prefill_urls)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.mix_hit_workers + 1) as ex:
        futs = [ex.submit(hit_worker, i) for i in range(args.mix_hit_workers)]
        futs.append(ex.submit(elephant_worker))
        for f in futs:
            f.result()
    wall = time.perf_counter() - t0
    m1 = scrape_p_metrics(args.prefill_urls)
    md = diff_metrics(m0, m1)

    h_ttfts = [r['ttft_s'] for r in hit_records]
    c_ttfts = [r['ttft_s'] for r in cold_records]
    h_hits = [r['hit_ratio'] * 100.0 for r in hit_records]
    print(
        f'  [mix done in {wall:.1f}s] hit_reqs={len(hit_records)} cold_elephants={len(cold_records)} errors={len(errors)}',
        flush=True,
    )
    if h_ttfts:
        print(
            f'  [cache-hit stream] TTFT p50={pct(h_ttfts, 50):.2f}s p90={pct(h_ttfts, 90):.2f}s '
            f'p95={pct(h_ttfts, 95):.2f}s max={max(h_ttfts):.2f}s | avg_hit={statistics.mean(h_hits):.1f}%',
            flush=True,
        )
    if c_ttfts:
        print(
            f'  [cold elephants]   TTFT p50={pct(c_ttfts, 50):.2f}s max={max(c_ttfts):.2f}s',
            flush=True,
        )
    print(
        f'  [P metrics] reqs={md["reqs"]} queue_share={md["queue_share_pct"]:.1f}% '
        f'({md["queue_sum_s"]:.1f}s) prefill_share={md["prefill_share_pct"]:.1f}% '
        f'hbm_hit={md["hbm_hit_pct"]:.1f}% ext_hit={md["ext_hit_pct"]:.1f}%',
        flush=True,
    )
    return {
        'wall_s': round(wall, 2),
        'hit_reqs': len(hit_records),
        'cold_elephants': len(cold_records),
        'errors': errors[:10],
        'hit_ttft': {
            'p50_s': round(pct(h_ttfts, 50), 3),
            'p90_s': round(pct(h_ttfts, 90), 3),
            'p95_s': round(pct(h_ttfts, 95), 3),
            'max_s': round(max(h_ttfts), 3) if h_ttfts else 0.0,
            'avg_hit_pct': round(statistics.mean(h_hits), 1) if h_hits else 0.0,
        },
        'cold_ttft': {
            'p50_s': round(pct(c_ttfts, 50), 3),
            'max_s': round(max(c_ttfts), 3) if c_ttfts else 0.0,
        },
        'p_metrics': md,
    }


def parse_int_list(s):
    return [int(x.strip()) for x in s.split(',') if x.strip()]


def main():
    ap = argparse.ArgumentParser(description='Benchmark PCP / Prefill scheduling trade-offs and HoL blocking')
    ap.add_argument('--url', required=True, help='Target OpenAI endpoint (Proxy or single P node), e.g. http://127.0.0.1:8000')
    ap.add_argument('--tok-url', default=None, help='Endpoint serving /tokenize (defaults to first --prefill-urls or --url)')
    ap.add_argument('--prefill-urls', default='', help='Comma-separated Prefill backend URLs for /metrics scraping')
    ap.add_argument('--model', default='DeepSeek-V4.1-Flash')
    ap.add_argument('--label', default='run', help='Label for this topology/config (e.g. tp8, tp8-lpt2048, dp2-pcp4)')
    ap.add_argument('--suites', default='cold,hol', help='Comma-separated suites to run: cold,hol,mix')

    # Suite 1: cold prefill
    ap.add_argument('--cold-lengths', default='131072,262144,524288', help='Cold prompt lengths (tokens)')
    ap.add_argument('--cold-concs', default='1,2', help='Cold prefill concurrencies')
    ap.add_argument('--cold-out-tokens', type=int, default=1)

    # Suite 2: HoL repro
    ap.add_argument('--elephants', type=int, default=1, help='Concurrent giant cold prefills in HoL suite')
    ap.add_argument('--elephant-tokens', type=int, default=393216, help='Cold elephant prompt length (e.g. 393216 or 655360)')
    ap.add_argument('--victim-lengths', default='8192,131072,262144,655360', help='Cache-hit victim prompt lengths')
    ap.add_argument('--victim-delta-tokens', type=int, default=512, help='Uncached delta tokens appended to victim turns')
    ap.add_argument('--victim-out-tokens', type=int, default=16, help='Output tokens for victim turns')
    ap.add_argument('--victim-waves', type=int, default=2, help='Number of victim request waves during elephant')
    ap.add_argument('--victim-wave-interval-s', type=float, default=2.0)
    ap.add_argument('--hol-stagger-s', type=float, default=1.0, help='Delay after launching elephant before firing victims')
    ap.add_argument('--same-session-hol', action='store_true',
                    help='Pin elephant#0 to victim#0 X-Session-Id to guarantee same-P collision under prefill affinity')

    # Suite 3: mixed workload
    ap.add_argument('--mix-duration-s', type=int, default=90)
    ap.add_argument('--mix-hit-workers', type=int, default=6)
    ap.add_argument('--mix-hit-think-s', type=float, default=0.5)
    ap.add_argument('--mix-elephant-interval-s', type=float, default=25.0)
    ap.add_argument('--mix-long-session-tokens', type=int, default=655360)

    ap.add_argument('--out-json', default='', help='Optional path to save structured JSON report')
    args = ap.parse_args()

    args.prefill_urls = [u.strip() for u in args.prefill_urls.split(',') if u.strip()]
    args.tok_url = args.tok_url or (args.prefill_urls[0] if args.prefill_urls else args.url)
    args.cold_lengths = parse_int_list(args.cold_lengths)
    args.cold_concs = parse_int_list(args.cold_concs)
    args.victim_lengths = parse_int_list(args.victim_lengths)
    suites = [s.strip().lower() for s in args.suites.split(',') if s.strip()]

    print(f'[bench] label={args.label} url={args.url} tok_url={args.tok_url} suites={suites}', flush=True)
    builder = FastPromptBuilder(args.tok_url, args.model)
    print(f'[bench] calibrated 1024-tok unit ({len(builder.unit_text)} chars, {builder.chars_per_tok:.2f} chars/tok)', flush=True)

    report = {
        'label': args.label,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'url': args.url,
        'prefill_urls': args.prefill_urls,
        'suites': {},
    }
    if 'cold' in suites:
        report['suites']['cold'] = run_suite_cold(args, builder)
    if 'hol' in suites:
        report['suites']['hol'] = run_suite_hol(args, builder)
    if 'mix' in suites:
        report['suites']['mix'] = run_suite_mix(args, builder)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f'\n[bench] saved report -> {args.out_json}', flush=True)


if __name__ == '__main__':
    main()

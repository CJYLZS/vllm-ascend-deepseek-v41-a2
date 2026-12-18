#!/usr/bin/env python3
"""Benchmark mixed P/D workloads on 106.2:
Workload 1: 128K c=10 warm decode + 4 injected residual prefills (res=128, 512, 1024, 2048).
Workload 2: 128K c=10 warm decode + 1 injected cold 128K prefill (cached_tokens == 0).
"""
import argparse
import concurrent.futures
import json
import pathlib
import statistics
import threading
import time
import urllib.request
import uuid


BASE_FILLER = (
    "The following is a maintenance log for a distributed storage cluster. "
    "Each line records a shard id, a checksum, and a short human note. "
)
ALT_FILLER = (
    "System telemetry snapshot: node alpha reported nominal thermal margin, "
    "packet drop counter zero, NVMe queue depth steady across slots. "
)


def post_json(port, path, payload, timeout=1800):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize(port, model, text):
    with post_json(port, "/tokenize", {"model": model, "prompt": text}) as r:
        return json.load(r)["count"]


def build_tokens_text(port, model, prefix_seed, filler, target_tokens):
    unit = filler
    # Coarse grow
    body = prefix_seed + "\n"
    n_rep = max(1, target_tokens // 24)
    body = body + (unit * n_rep)
    while tokenize(port, model, body) < target_tokens:
        n_rep *= 2
        body = prefix_seed + "\n" + (unit * n_rep)
    # Binary search on character slice
    lo, hi = len(prefix_seed) + 1, len(body)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokenize(port, model, body[:mid]) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    return body[:lo]


def run_stream(port, model, prompt, max_tokens, ready_evt=None, collect_chunks=True):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    t_first = None
    t_prev = None
    chunk_times = []  # list of (t_chunk, itl_ms)
    usage = None
    with post_json(port, "/v1/chat/completions", payload) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        t_prev = now
                        if ready_evt is not None:
                            ready_evt.set()
                    else:
                        if collect_chunks:
                            chunk_times.append((now, (now - t_prev) * 1000.0))
                        t_prev = now
    t_end = time.perf_counter()
    if not usage or usage.get("completion_tokens", 0) < 1:
        raise RuntimeError(f"Incomplete stream response: {usage}")
    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_s": (t_first - t_start) if t_first else None,
        "wall_s": t_end - t_start,
        "usage": usage,
        "chunks": chunk_times,
    }


def summarize_itl(itls_ms):
    if not itls_ms:
        return {"count": 0}
    s = sorted(itls_ms)
    n = len(s)
    gt150 = sum(1 for x in s if x > 150.0)
    return {
        "count": n,
        "mean_ms": round(statistics.mean(s), 2),
        "p50_ms": round(s[n // 2], 2),
        "p95_ms": round(s[min(n - 1, int(n * 0.95))], 2),
        "p99_ms": round(s[min(n - 1, int(n * 0.99))], 2),
        "max_ms": round(s[-1], 2),
        "gt_150ms_count": gt150,
        "gt_150ms_pct": round(gt150 / n * 100.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--prompt-tokens", type=int, default=131000)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    out_path = pathlib.Path(args.json_out)
    run_uid = uuid.uuid4().hex[:10]
    print(f"[bench] run_uid={run_uid}, building ~{args.prompt_tokens}-token shared prefix...", flush=True)
    shared_prefix = build_tokens_text(
        args.port, args.model, f"WARM_RUN_{run_uid}_BASE", BASE_FILLER, args.prompt_tokens
    )
    # Build cold unique ~128K prompt too
    cold_prompt = build_tokens_text(
        args.port, args.model, f"COLD_RUN_{run_uid}_UNIQ", ALT_FILLER, args.prompt_tokens
    )

    # Warm up shared prefix
    warm_res = run_stream(args.port, args.model, shared_prefix, max_tokens=8, collect_chunks=False)
    print(f"[bench] warmup done: ttft={warm_res['ttft_s']:.3f}s, usage={warm_res['usage']}", flush=True)

    # Pre-build residual tail prompts (unique per res size)
    res_sizes = [128, 512, 1024, 2048]
    res_prompts = {}
    base_tok = tokenize(args.port, args.model, shared_prefix)
    for rsz in res_sizes:
        # Append unique marker + filler until total tokens == base_tok + rsz
        seed = f"\nRES_TAIL_{run_uid}_{rsz}_"
        tail_body = seed
        rep = max(1, rsz // 20)
        tail_body = seed + (ALT_FILLER * rep)
        while tokenize(args.port, args.model, shared_prefix + tail_body) < base_tok + rsz:
            rep *= 2
            tail_body = seed + (ALT_FILLER * rep)
        lo, hi = len(seed), len(tail_body)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if tokenize(args.port, args.model, shared_prefix + tail_body[:mid]) <= base_tok + rsz:
                lo = mid
            else:
                hi = mid - 1
        res_prompts[rsz] = shared_prefix + tail_body[:lo]

    # ---------------- Workload 1: 128K c=10 decode + 4 injected residual prefills ----------------
    print("[bench] Starting Workload 1 (c=10 decode + res=128/512/1024/2048)...", flush=True)
    w1_ready = [threading.Event() for _ in range(args.concurrency)]
    w1_res_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency + 2) as pool:
        dec_futs = [
            pool.submit(
                run_stream,
                args.port,
                args.model,
                shared_prefix + f"\n[decode_stream_w1_{i}_{run_uid}]",
                2048,
                w1_ready[i],
                True,
            )
            for i in range(args.concurrency)
        ]
        for evt in w1_ready:
            assert evt.wait(timeout=300), "Timeout waiting for W1 decode stream first token"
        time.sleep(1.5)
        w1_window_start = time.perf_counter()

        for rsz in res_sizes:
            r_out = run_stream(args.port, args.model, res_prompts[rsz], max_tokens=32, collect_chunks=False)
            pt = r_out["usage"]["prompt_tokens"]
            ct = (r_out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            rec = {
                "res_target": rsz,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "miss_tokens": pt - ct,
                "ttft_ms": round(r_out["ttft_s"] * 1000.0, 2),
                "wall_ms": round(r_out["wall_s"] * 1000.0, 2),
            }
            w1_res_results.append(rec)
            print(f"  [W1 res={rsz}] ttft={rec['ttft_ms']} ms (miss={rec['miss_tokens']}, cached={ct})", flush=True)
            time.sleep(2.5)

        w1_window_end = time.perf_counter()
        dec_results = [f.result() for f in dec_futs]

    # Collect decode ITLs within steady concurrent decode window (all 10 alive)
    first_done_w1 = min(r["t_end"] for r in dec_results)
    last_first_w1 = max(r["t_first"] for r in dec_results)
    w1_itls_all = [itl for r in dec_results for (t, itl) in r["chunks"] if last_first_w1 <= t <= first_done_w1]
    w1_itls_inject = [itl for r in dec_results for (t, itl) in r["chunks"] if w1_window_start <= t <= w1_window_end]
    w1_tok_rates = [
        r["usage"]["completion_tokens"] / (r["t_end"] - r["t_first"])
        for r in dec_results
    ]
    w1_cached_pcts = [
        ((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0) / r["usage"]["prompt_tokens"]) * 100.0
        for r in dec_results
    ]
    w1_summary = {
        "decode_cached_pct_min": round(min(w1_cached_pcts), 2),
        "decode_tok_s_per_req_mean": round(statistics.mean(w1_tok_rates), 2),
        "decode_itl_steady": summarize_itl(w1_itls_all),
        "decode_itl_during_injects": summarize_itl(w1_itls_inject),
        "residual_prefills": w1_res_results,
    }
    print(f"[W1 summary] tok/s/req={w1_summary['decode_tok_s_per_req_mean']}, itl_inject={w1_summary['decode_itl_during_injects']}", flush=True)

    # Brief pause before Workload 2
    time.sleep(2.0)

    # ---------------- Workload 2: 128K c=10 decode + 1 cold 128K prefill ----------------
    print("[bench] Starting Workload 2 (c=10 decode + 1 cold 128K prefill)...", flush=True)
    w2_ready = [threading.Event() for _ in range(args.concurrency)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency + 2) as pool:
        dec_futs = [
            pool.submit(
                run_stream,
                args.port,
                args.model,
                shared_prefix + f"\n[decode_stream_w2_{i}_{run_uid}]",
                2560,
                w2_ready[i],
                True,
            )
            for i in range(args.concurrency)
        ]
        for evt in w2_ready:
            assert evt.wait(timeout=300), "Timeout waiting for W2 decode stream first token"
        time.sleep(2.0)
        t_cold_start = time.perf_counter()
        cold_out = run_stream(args.port, args.model, cold_prompt, max_tokens=16, collect_chunks=False)
        t_cold_ttft = cold_out["t_first"]
        dec_results_2 = [f.result() for f in dec_futs]

    first_done_w2 = min(r["t_end"] for r in dec_results_2)
    last_first_w2 = max(r["t_first"] for r in dec_results_2)
    overlap_end = min(t_cold_ttft, first_done_w2)
    during_itls = [itl for r in dec_results_2 for (t, itl) in r["chunks"] if t_cold_start <= t <= overlap_end]
    outside_itls = [
        itl for r in dec_results_2 for (t, itl) in r["chunks"]
        if last_first_w2 <= t <= first_done_w2 and not (t_cold_start <= t <= t_cold_ttft)
    ]

    # Estimate tok/s/req inside vs outside cold prefill via chunk count * approx or completion_tokens ratio
    during_dur = max(0.001, overlap_end - t_cold_start)
    outside_dur = max(0.001, (first_done_w2 - last_first_w2) - max(0.0, overlap_end - max(t_cold_start, last_first_w2)))
    # Per-request exact token rate across whole stream + chunk-weighted split (mean tokens/chunk = tot_gen/tot_chunks)
    w2_rates_total = []
    w2_rates_during = []
    w2_rates_outside = []
    for r in dec_results_2:
        tot_tok = r["usage"]["completion_tokens"]
        tot_chunks = max(1, len(r["chunks"]) + 1)
        tok_per_chunk = tot_tok / tot_chunks
        w2_rates_total.append(tot_tok / (r["t_end"] - r["t_first"]))
        c_dur = sum(1 for (t, _) in r["chunks"] if t_cold_start <= t <= overlap_end)
        c_out = sum(1 for (t, _) in r["chunks"] if last_first_w2 <= t <= first_done_w2 and not (t_cold_start <= t <= t_cold_ttft))
        w2_rates_during.append((c_dur * tok_per_chunk) / during_dur)
        w2_rates_outside.append((c_out * tok_per_chunk) / outside_dur)

    cold_pt = cold_out["usage"]["prompt_tokens"]
    cold_ct = (cold_out["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    w2_summary = {
        "cold_prompt_tokens": cold_pt,
        "cold_cached_tokens": cold_ct,
        "cold_ttft_s": round(cold_out["ttft_s"], 3),
        "cold_wall_s": round(cold_out["wall_s"], 3),
        "cold_window_covered_all_decode": (t_cold_ttft <= first_done_w2),
        "decode_during_cold_prefill": {
            **summarize_itl(during_itls),
            "approx_tok_s_per_req": round(statistics.mean(w2_rates_during), 2),
        },
        "decode_outside_cold_prefill": {
            **summarize_itl(outside_itls),
            "approx_tok_s_per_req": round(statistics.mean(w2_rates_outside), 2),
        },
        "decode_whole_stream_tok_s_per_req": round(statistics.mean(w2_rates_total), 2),
    }
    print(f"[W2 summary] cold_ttft={w2_summary['cold_ttft_s']}s (cached={cold_ct}), during_itl={w2_summary['decode_during_cold_prefill']}, outside_itl={w2_summary['decode_outside_cold_prefill']}", flush=True)

    final = {
        "run_uid": run_uid,
        "warmup": warm_res["usage"],
        "workload_1": w1_summary,
        "workload_2": w2_summary,
    }
    out_path.write_text(json.dumps(final, indent=2))
    print(f"[bench] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

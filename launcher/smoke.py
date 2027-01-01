"""Smoke test & offline diagnostic bundle collector for generic nPmD deployment (Python 3.7+)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from typing import List, Mapping, Optional, Sequence, Tuple

from .cluster import ClusterConfig, ClusterConfigError, load_cluster_config

_SECRET_LINE_RE = re.compile(r"(TOKEN|KEY|SECRET|PASSWORD)=.*", re.IGNORECASE)
_DIAG_CTR_RE = re.compile(r"^dsv41-(p[0-9]+|d[0-9]+|pd-proxy|pd-mmc-meta|standalone)$")
_AUDIT_CTR_RE = re.compile(r"^dsv41-(p[0-9]+|d[0-9]+)$")
_DIAG_KW_RE = re.compile(
    r"KV cache transfer|Registered Mooncake|adxl engine|ERROR|507015|OOM|timeout|does not cover|Target metadata",
    re.IGNORECASE,
)
_ERR_HIT_RE = re.compile(r"507015|aicore exception|OOM|out of memory|RuntimeError")


def sanitize_env_text(text: str) -> str:
    return "\n".join(_SECRET_LINE_RE.sub(r"\1=<REDACTED>", ln) for ln in text.splitlines()) + "\n"


def default_smoke_concurrency(cfg: ClusterConfig, caller_env: Mapping[str, str]) -> int:
    raw = caller_env.get("SMOKE_CONCURRENCY", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    total = cfg.p_count + cfg.d_count
    return total if total > 4 else 4


def _write_cmd_output(cmd: Sequence[str], out_path: str) -> None:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        content = proc.stdout
    except OSError as exc:
        content = str(exc) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)


def collect_diag_bundle(cfg: ClusterConfig, out_root: str = "/tmp") -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    host = socket.gethostname().split(".")[0]
    bundle_name = "dsv41-pd-diag-%s-%s" % (host, ts)
    tar_path = os.path.join(out_root, "%s.tar.gz" % bundle_name)

    print("[diag] Collecting diagnostics (%s) into %s ..." % (cfg.topology, tar_path))
    work_dir = tempfile.mkdtemp(prefix="dsv41-diag-")
    out_dir = os.path.join(work_dir, bundle_name)
    os.makedirs(out_dir, exist_ok=True)

    try:
        with open(cfg.env_file, "r", encoding="utf-8") as fh:
            sanitized = sanitize_env_text(fh.read())
        with open(os.path.join(out_dir, "cluster.env.sanitized"), "w", encoding="utf-8") as fh:
            fh.write(sanitized)

        _write_cmd_output(
            ["docker", "ps", "-a", "--format", "table {{.Names}}\t{{.Status}}\t{{.Image}}"],
            os.path.join(out_dir, "docker_ps.txt"),
        )
        _write_cmd_output(["npu-smi", "info"], os.path.join(out_dir, "npu_smi.txt"))
        _write_cmd_output(["ip", "-4", "addr"], os.path.join(out_dir, "ip_addr.txt"))
        _write_cmd_output(["ss", "-ltnp"], os.path.join(out_dir, "ss_ports.txt"))

        if shutil.which("hccn_tool"):
            lines: List[str] = []
            for i in range(8):
                lines.append("=== NPU%d ===" % i)
                for flag in ("-ip", "-link", "-pfc"):
                    proc = subprocess.run(
                        ["hccn_tool", "-i", str(i), flag, "-g"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        universal_newlines=True,
                    )
                    lines.append(proc.stdout.rstrip())
            with open(os.path.join(out_dir, "hccn_summary.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

        if shutil.which("docker"):
            ps = subprocess.run(
                ["docker", "ps", "-a", "--format", "{{.Names}}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            )
            diag_ctrs = [
                ln.strip()
                for ln in ps.stdout.splitlines()
                if _DIAG_CTR_RE.match(ln.strip())
                or (cfg.kv_meta_name and ln.strip() == cfg.kv_meta_name)
            ]
            for cname in diag_ctrs:
                _write_cmd_output(
                    ["docker", "logs", "--tail", "500", cname],
                    os.path.join(out_dir, "%s.tail.log" % cname),
                )
                full_logs = subprocess.run(
                    ["docker", "logs", cname],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                ).stdout
                kw_lines = [ln for ln in full_logs.splitlines() if _DIAG_KW_RE.search(ln)][-150:]
                with open(os.path.join(out_dir, "%s.keywords.log" % cname), "w", encoding="utf-8") as fh:
                    fh.write("\n".join(kw_lines) + ("\n" if kw_lines else ""))

        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(out_dir, arcname=bundle_name)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    size_kb = os.path.getsize(tar_path) / 1024.0
    print("[diag] DONE: %s (%.1f KiB)" % (tar_path, size_kb))
    return tar_path


def _http_health(ip: str, port: int, timeout: float = 5.0) -> int:
    url = "http://%s:%d/health" % (ip, port)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError):
        return 0


def _req_once(
    url: str,
    model: str,
    prompt: str,
    stream: bool = False,
    max_tokens: int = 24,
) -> Tuple[int, bool, float, str]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": stream,
        }
    ).encode("utf-8")
    t0 = time.time()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        dt = round(time.time() - t0, 2)
        if stream:
            ok = (resp.status == 200) and ("[DONE]" in raw)
            return int(resp.status), ok, dt, "stream_bytes=%d" % len(raw)
        data = json.loads(raw)
        msg = data["choices"][0]["message"]
        txt = (msg.get("content") or msg.get("reasoning") or "")[:60]
        ok = (resp.status == 200) and bool(txt)
        comp_toks = data.get("usage", {}).get("completion_tokens", 0)
        return int(resp.status), ok, dt, "tok=%s out=%r" % (comp_toks, txt)


def run_smoke(cfg: ClusterConfig, caller_env: Mapping[str, str]) -> int:
    total = cfg.p_count + cfg.d_count
    print("=== 1. Backend /health checks (%s: %d P + %d D) ===" % (cfg.topology, cfg.p_count, cfg.d_count))
    all_up = True
    for node in list(cfg.prefill_nodes) + list(cfg.decode_nodes):
        code = _http_health(node.ip, node.port)
        print("  %s (%s:%d/health) -> HTTP %03d" % (node.engine_id.upper(), node.ip, node.port, code))
        if code != 200:
            all_up = False
    if not all_up:
        print("WARN: not all %d backends returned HTTP 200; continuing to test Proxy anyway." % total)

    conc = default_smoke_concurrency(cfg, caller_env)
    url = "http://%s:%d/v1/chat/completions" % (cfg.proxy_ip, cfg.proxy_port)
    print("=== 2. End-to-end inference via Proxy (%s:%d, conc=%d) ===" % (cfg.proxy_ip, cfg.proxy_port, conc))
    r1 = _req_once(url, cfg.served_name, "请计算 123 + 456 等于多少？直接给出答案。", stream=False)
    print("  [1/3] non-stream:", r1)
    if not r1[1]:
        print("FAIL: non-stream smoke request failed: %s" % (r1,), file=sys.stderr)
        return 1
    r2 = _req_once(url, cfg.served_name, "Explain KV cache disaggregation briefly.", stream=True)
    print("  [2/3] stream:    ", r2)
    if not r2[1]:
        print("FAIL: stream smoke request failed: %s" % (r2,), file=sys.stderr)
        return 1
    print("  [3/3] %d-concurrent:" % conc)
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [
            pool.submit(
                _req_once,
                url,
                cfg.served_name,
                "PD smoke test #%d: list three colors in Chinese." % i,
                (i % 2 == 1),
                20,
            )
            for i in range(conc)
        ]
        ok_cnt = 0
        for i, fut in enumerate(futs):
            res = fut.result()
            print("    req=%d: %s" % (i, res))
            if res[1]:
                ok_cnt += 1
        if ok_cnt != conc:
            print("FAIL: concurrent passed %d/%d" % (ok_cnt, conc), file=sys.stderr)
            return 1
    print("SMOKE_PASS=ALL")

    print("=== 3. Local container log audit (KV transfer & errors) ===")
    if shutil.which("docker"):
        ps = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        )
        for cname in [ln.strip() for ln in ps.stdout.splitlines() if _AUDIT_CTR_RE.match(ln.strip())]:
            logs = subprocess.run(
                ["docker", "logs", cname],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
            ).stdout
            tx = sum(1 for ln in logs.splitlines() if "KV cache transfer" in ln)
            errs = sum(1 for ln in logs.splitlines() if _ERR_HIT_RE.search(ln))
            print("  %s: kv_transfer_logs=%d error_hits=%d" % (cname, tx, errs))
    return 0


def main(
    argv: Sequence[str],
    repo_root: Optional[str] = None,
    caller_env: Optional[Mapping[str, str]] = None,
) -> int:
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_map = dict(caller_env) if caller_env is not None else dict(os.environ)
    default_env = env_map.get("CLUSTER_ENV") or os.path.join(root, "pd", "cluster.env")

    parser = argparse.ArgumentParser(
        prog="pd/03_smoke_and_diag.sh",
        description="Smoke test & diagnostic collector for generic nPmD deployment.",
    )
    parser.add_argument("--env", dest="env_file", default=default_env)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args(list(argv))

    try:
        cfg = load_cluster_config(args.env_file, caller_env=env_map)
    except (FileNotFoundError, ClusterConfigError, ValueError) as exc:
        print("FATAL: %s" % exc, file=sys.stderr)
        return 2

    if args.collect:
        collect_diag_bundle(cfg)
        return 0
    return run_smoke(cfg, env_map)

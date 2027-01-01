"""Pre-flight checker for generic nPmD Ascend A2 deployment (Python 3.7+)."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
from typing import List, Mapping, Optional, Sequence, Tuple

from .cluster import (
    ClusterConfig,
    ClusterConfigError,
    get_nic_ipv4_addrs,
    load_cluster_config,
    match_local_roles,
)


def validate_kv_ports(cfg: ClusterConfig) -> List[int]:
    """Return KV ports that violate the ADXL reserved dynamic range [20000, 28000)."""
    bad: List[int] = []
    for node in list(cfg.prefill_nodes) + list(cfg.decode_nodes):
        if 20000 <= node.kv_port < 28000:
            bad.append(node.kv_port)
    return bad


def collect_cluster_ports(cfg: ClusterConfig) -> List[int]:
    """Return deduplicated sorted list of all configured HTTP & KV ports."""
    ports = {cfg.proxy_port}
    for node in list(cfg.prefill_nodes) + list(cfg.decode_nodes):
        ports.add(node.port)
        ports.add(node.kv_port)
    return sorted(ports)


def parse_ss_listening_ports(ss_output: str) -> List[int]:
    ports = set()
    for line in ss_output.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        local_addr = parts[3]
        port_str = local_addr.rsplit(":", 1)[-1]
        if port_str.isdigit():
            ports.add(int(port_str))
    return sorted(ports)


def run_preflight(
    cfg: ClusterConfig,
    peer_npu_ip: str = "",
    skip_model: bool = False,
) -> Tuple[int, int, int]:
    pass_cnt = 0
    warn_cnt = 0
    fail_cnt = 0

    def ok(msg: str) -> None:
        nonlocal pass_cnt
        print("[PASS] %s" % msg)
        pass_cnt += 1

    def warn(msg: str) -> None:
        nonlocal warn_cnt
        print("[WARN] %s" % msg)
        warn_cnt += 1

    def fail(msg: str) -> None:
        nonlocal fail_cnt
        print("[FAIL] %s" % msg)
        fail_cnt += 1

    host = socket.gethostname().split(".")[0]
    print("=== DeepSeek V4.1-Flash PD Pre-flight (%s, topology=%s) ===" % (host, cfg.topology))
    print("ENV=%s" % cfg.env_file)

    # 1. Docker & image
    if not cfg.image:
        fail("IMAGE is not set in %s" % cfg.env_file)
    elif shutil.which("docker"):
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", cfg.image],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        if proc.returncode == 0:
            img_id = proc.stdout.strip()[:19]
            ok("Docker image present: %s (%s)" % (cfg.image, img_id))
        else:
            fail("Docker image not found locally: %s" % cfg.image)
    else:
        fail("docker command not found")

    # 2. Ascend driver & 8x NPU health
    if shutil.which("npu-smi"):
        proc = subprocess.run(
            ["npu-smi", "info"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
        )
        npu_out = proc.stdout
        npu_lines = [ln for ln in npu_out.splitlines() if re.match(r"^\| [0-7] +910B", ln)]
        if len(npu_lines) == 8:
            ok("Detected 8x 910B NPUs")
        else:
            warn("Detected %d 910B NPUs (expected 8)" % len(npu_lines))

        bad_lines = [
            ln
            for ln in npu_out.splitlines()
            if re.match(r"^\| [0-7] ", ln) and "| OK " not in ln
        ]
        if bad_lines:
            warn("Non-OK NPU health detected: %s" % " ".join(bad_lines))
        else:
            ok("All NPU health states are OK")

        busy = False
        for ln in npu_out.splitlines():
            if "65536" in ln:
                m = re.search(r"(\d+)\s*/\s*65536", ln)
                if m and int(m.group(1)) > 6000:
                    busy = True
        if busy:
            warn("One or more NPUs currently hold >6000 MiB HBM (existing workload?)")
        else:
            ok("All NPUs appear idle (<6000 MiB HBM used)")
    else:
        fail("npu-smi not found")

    # 3. Model directory
    if not skip_model:
        if not cfg.model:
            fail("MODEL is not set in %s" % cfg.env_file)
        else:
            cfg_json = os.path.join(cfg.model, "config.json")
            tok_json = os.path.join(cfg.model, "tokenizer.json")
            if os.path.isfile(cfg_json) and os.path.isfile(tok_json):
                ok("Model directory looks valid: %s" % cfg.model)
            else:
                fail("Model config.json or tokenizer.json missing under: %s" % cfg.model)

    # 4. Local NIC & IP sanity
    try:
        nic_ips = get_nic_ipv4_addrs(cfg.nic_name)
        ok("NIC %s present with IP(s): %s" % (cfg.nic_name, " ".join(nic_ips)))
        matched = match_local_roles(cfg, nic_ips)
        if matched:
            desc = " ".join("%s(%s)" % (n.engine_id, n.ip) for n in matched)
            ok("Local NIC IP matches cluster.env role(s): %s" % desc)
        else:
            all_ips = " ".join(n.ip for n in list(cfg.prefill_nodes) + list(cfg.decode_nodes))
            warn("None of P_IPS/D_IPS (%s) found on %s" % (all_ips, cfg.nic_name))
    except ClusterConfigError:
        fail("Network interface NIC_NAME=%s not found" % cfg.nic_name)

    # 5. HCCN NPU optical link, IP & PFC status
    if shutil.which("hccn_tool"):
        down_cnt = 0
        pfc_warn = 0
        for i in range(8):
            ip_out = subprocess.run(
                ["hccn_tool", "-i", str(i), "-ip", "-g"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            ).stdout
            m_ip = re.search(r"ipaddr:[0-9.]+", ip_out)
            hip = m_ip.group(0) if m_ip else "ipaddr:NONE"

            lnk = subprocess.run(
                ["hccn_tool", "-i", str(i), "-link", "-g"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            ).stdout.strip().replace(" ", "") or "UNKNOWN"

            pfc = " ".join(
                subprocess.run(
                    ["hccn_tool", "-i", str(i), "-pfc", "-g"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    universal_newlines=True,
                ).stdout.split()
            ) or "UNKNOWN"

            if "up" not in lnk.lower():
                down_cnt += 1
            if not re.search(r"enable|1", pfc, re.IGNORECASE):
                pfc_warn += 1
            print("  NPU%d: %s link=%s pfc=%s" % (i, hip, lnk, pfc))

        if down_cnt == 0:
            ok("All 8 NPU optical links are UP")
        else:
            fail("%d NPU optical link(s) are NOT UP" % down_cnt)
        if pfc_warn == 0:
            ok("All 8 NPU ports report PFC status")
        else:
            warn(
                "%d NPU port(s) may not have PFC enabled (verify RoCE lossless config on switch)"
                % pfc_warn
            )
        if peer_npu_ip:
            ping_out = subprocess.run(
                ["hccn_tool", "-i", "0", "-ping", "-g", "address", peer_npu_ip],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
            ).stdout
            if re.search(r"0(\.0+)?% packet loss", ping_out, re.IGNORECASE):
                ok("hccn_tool ping NPU0 -> %s succeeded (0%% loss)" % peer_npu_ip)
            else:
                tail = " ".join(ping_out.splitlines()[-2:])
                fail("hccn_tool ping NPU0 -> %s failed: %s" % (peer_npu_ip, tail))
    else:
        warn("hccn_tool not found; skipping NPU optical/RoCE checks")

    # 6. KV port range & local TCP port conflicts
    bad_kv = validate_kv_ports(cfg)
    for kvp in bad_kv:
        fail("KV port %d falls inside ADXL dynamic range [20000, 28000)" % kvp)
    if not bad_kv:
        p_kv = " ".join(str(n.kv_port) for n in cfg.prefill_nodes)
        d_kv = " ".join(str(n.kv_port) for n in cfg.decode_nodes)
        ok("Configured KV ports are outside [20000, 28000): P=(%s) D=(%s)" % (p_kv, d_kv))

    if shutil.which("ss"):
        ss_out = subprocess.run(
            ["ss", "-ltnH"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
        ).stdout
        used = set(parse_ss_listening_ports(ss_out))
        for p in collect_cluster_ports(cfg):
            if p in used:
                warn("TCP port %d is already listening on this host" % p)
        ok("Checked local TCP port conflicts")

    print("=== Summary: PASS=%d WARN=%d FAIL=%d ===" % (pass_cnt, warn_cnt, fail_cnt))
    print("Tip: to measure RoCE bandwidth between two nodes, run:")
    print("  Node A: hccn_tool -i 0 -roce_test ib_write_bw -s 1048576 -n 2000 -tcp")
    print("  Node B: hccn_tool -i 0 -roce_test ib_write_bw -s 1048576 -n 2000 -tcp address <NodeA_NPU0_IP>")
    print("  Both:   hccn_tool -i 0 -roce_test reset")
    return pass_cnt, warn_cnt, fail_cnt


def main(
    argv: Sequence[str],
    repo_root: Optional[str] = None,
    caller_env: Optional[Mapping[str, str]] = None,
) -> int:
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_map = dict(caller_env) if caller_env is not None else dict(os.environ)
    default_env = env_map.get("CLUSTER_ENV") or os.path.join(root, "pd", "cluster.env")

    parser = argparse.ArgumentParser(
        prog="pd/01_preflight.sh",
        description="Pre-flight check for generic nPmD deployment on Ascend A2.",
    )
    parser.add_argument("--env", dest="env_file", default=default_env)
    parser.add_argument("--peer-npu-ip", dest="peer_npu_ip", default="")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args(list(argv))

    try:
        cfg = load_cluster_config(args.env_file, caller_env=env_map)
    except (FileNotFoundError, ClusterConfigError, ValueError) as exc:
        print("FAIL: %s" % exc, file=sys.stderr)
        return 2

    _, _, fail_cnt = run_preflight(cfg, peer_npu_ip=args.peer_npu_ip, skip_model=args.skip_model)
    return 0 if fail_cnt == 0 else 1

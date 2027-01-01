"""Unit tests for pure-stdlib Python 3.7+ launcher package."""
from __future__ import annotations

import ast
import os
import tempfile
import unittest

from launcher.cluster import (
    ClusterConfigError,
    detect_local_role,
    load_cluster_config,
)
from launcher.env_parser import EnvParseError, parse_env_text
from launcher.pd_cli import (
    _parse_max_hbm_mib,
    build_decode_invocation,
    build_prefill_invocation,
    build_prepare_invocation,
    build_proxy_docker_cmd,
    build_standalone_invocation,
    filter_pd_containers,
)
from launcher.preflight import (
    collect_cluster_ports,
    parse_ss_listening_ports,
    validate_kv_ports,
)
from launcher.smoke import default_smoke_concurrency, sanitize_env_text

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LAUNCHER_DIR = os.path.join(REPO_ROOT, "launcher")


class TestPython37Compat(unittest.TestCase):
    """Static AST gate ensuring launcher/*.py stays strictly Python 3.7+ compatible."""

    def test_no_py38_plus_syntax_or_methods(self) -> None:
        forbidden_attrs = {"removeprefix", "removesuffix"}
        py_files = [
            os.path.join(LAUNCHER_DIR, fn)
            for fn in sorted(os.listdir(LAUNCHER_DIR))
            if fn.endswith(".py")
        ]
        self.assertGreaterEqual(len(py_files), 6)

        for path in py_files:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
            tree = ast.parse(source, filename=path)
            for node in ast.walk(tree):
                cls_name = type(node).__name__
                # 3.8+ NamedExpr (:=), 3.10+ Match, 3.11+ TryStar
                self.assertNotIn(
                    cls_name,
                    ("NamedExpr", "Match", "TryStar"),
                    msg="%s uses Python 3.8+ syntax node %s" % (path, cls_name),
                )
                if isinstance(node, ast.arguments):
                    posonly = getattr(node, "posonlyargs", [])
                    self.assertEqual(
                        len(posonly), 0, msg="%s uses positional-only args (3.8+)" % path
                    )
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        forbidden_attrs,
                        msg="%s uses Python 3.9+ str.%s" % (path, node.attr),
                    )


class TestEnvParser(unittest.TestCase):
    def test_scalars_arrays_comments_and_interpolation(self) -> None:
        text = """
        # leading comment
        export IMAGE="mock/img:v1"   # inline comment
        SINGLE='keep # literal $IMAGE'
        DOUBLE="prefix/${IMAGE}/suffix"
        FALLBACK="${UNSET_VAR:-default_val}"
        NESTED_FB="${UNSET_VAR:-$IMAGE}"
        P_IPS=(
          "10.0.0.11"  # p1
          "10.0.0.12"
        )
        D_IPS=("10.0.0.13" "10.0.0.14")
        EMPTY=""
        """
        scalars, arrays = parse_env_text(text)
        self.assertEqual(scalars["IMAGE"], "mock/img:v1")
        self.assertEqual(scalars["SINGLE"], "keep # literal $IMAGE")
        self.assertEqual(scalars["DOUBLE"], "prefix/mock/img:v1/suffix")
        self.assertEqual(scalars["FALLBACK"], "default_val")
        self.assertEqual(scalars["NESTED_FB"], "mock/img:v1")
        self.assertEqual(scalars["EMPTY"], "")
        self.assertEqual(arrays["P_IPS"], ["10.0.0.11", "10.0.0.12"])
        self.assertEqual(arrays["D_IPS"], ["10.0.0.13", "10.0.0.14"])

    def test_unterminated_array_raises(self) -> None:
        with self.assertRaises(EnvParseError):
            parse_env_text('P_IPS=(\n  "10.0.0.11"\n')

    def test_invalid_line_raises(self) -> None:
        with self.assertRaises(EnvParseError):
            parse_env_text("not a valid assignment\n")


class TestClusterConfig(unittest.TestCase):
    def _write_env(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".env")
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        return path

    def test_repo_cluster_env_example_loads_cleanly(self) -> None:
        example = os.path.join(REPO_ROOT, "pd", "cluster.env.example")
        cfg = load_cluster_config(example, caller_env={})
        self.assertEqual(cfg.topology, "2P2D")
        self.assertEqual([n.port for n in cfg.prefill_nodes], [8101, 8102])
        self.assertEqual([n.port for n in cfg.decode_nodes], [8201, 8202])
        self.assertEqual([n.kv_port for n in cfg.prefill_nodes], [30001, 30002])
        self.assertEqual([n.kv_port for n in cfg.decode_nodes], [31001, 31002])
        self.assertEqual(cfg.proxy_workers, 4)
        self.assertTrue(cfg.proxy_prefill_affinity)

    def test_legacy_2p2d_backward_compatibility(self) -> None:
        path = self._write_env(
            """
            IMAGE="mock/img:v1"
            MODEL="/models/v41"
            P1_IP="10.0.0.11"
            P2_IP="10.0.0.12"
            D1_IP="10.0.0.13"
            D2_IP="10.0.0.14"
            P1_PORT="8101"
            P2_PORT="8102"
            D1_PORT="8201"
            D2_PORT="8202"
            P1_KV_PORT="30001"
            P2_KV_PORT="30002"
            D1_KV_PORT="30101"
            D2_KV_PORT="30102"
            NIC_NAME="bond0"
            """
        )
        cfg = load_cluster_config(path, caller_env={})
        self.assertEqual(cfg.topology, "2P2D")
        self.assertEqual(cfg.get_decode(2).kv_port, 30102)
        self.assertEqual(cfg.kv_meta_host, "10.0.0.11")
        with self.assertRaises(ClusterConfigError):
            cfg.get_prefill(3)
        with self.assertRaises(ClusterConfigError):
            cfg.get_decode(3)

    def test_3p5d_and_caller_overrides(self) -> None:
        path = self._write_env(
            """
            IMAGE="mock/img:v1"
            MODEL="/models/v41"
            P_IPS=("10.1.0.11" "10.1.0.12" "10.1.0.13")
            D_IPS=("10.1.0.21" "10.1.0.22" "10.1.0.23" "10.1.0.24" "10.1.0.25")
            NIC_NAME="bond0"
            PROXY_WORKERS="1"
            PROXY_PREFILL_AFFINITY="1"
            """
        )
        cfg = load_cluster_config(
            path,
            caller_env={
                "PROXY_WORKERS": "8",
                "PROXY_PREFILL_AFFINITY": "0",
                "PD_NIC": "eth2",
            },
        )
        self.assertEqual(cfg.topology, "3P5D")
        self.assertEqual(cfg.proxy_workers, 8)
        self.assertFalse(cfg.proxy_prefill_affinity)
        self.assertEqual(cfg.nic_name, "eth2")
        self.assertEqual(cfg.get_prefill(3).port, 8103)
        self.assertEqual(cfg.get_prefill(3).kv_port, 30003)
        self.assertEqual(cfg.get_decode(5).port, 8205)
        self.assertEqual(cfg.get_decode(5).kv_port, 31005)
        self.assertEqual(detect_local_role(cfg, nic_ips=["10.1.0.13"]), "p3")
        self.assertEqual(detect_local_role(cfg, nic_ips=["10.1.0.25"]), "d5")

        with self.assertRaises(ClusterConfigError):
            detect_local_role(cfg, nic_ips=["192.168.1.99"])
        with self.assertRaises(ClusterConfigError):
            detect_local_role(cfg, nic_ips=["10.1.0.11", "10.1.0.21"])

    def test_whitespace_string_and_explicit_port_override_and_mismatch(self) -> None:
        path = self._write_env(
            """
            P_IPS="10.2.0.1"
            D_IPS="10.2.0.2"
            P_PORTS=(9001)
            D_PORTS=(9002)
            """
        )
        cfg = load_cluster_config(path, caller_env={})
        self.assertEqual(cfg.topology, "1P1D")
        self.assertEqual(cfg.get_prefill(1).port, 9001)
        self.assertEqual(cfg.get_decode(1).port, 9002)

        bad_path = self._write_env(
            """
            P_IPS=("10.2.0.1" "10.2.0.2")
            D_IPS=("10.2.0.3")
            P_PORTS=(9001)
            """
        )
        with self.assertRaises(ClusterConfigError):
            load_cluster_config(bad_path, caller_env={})

    def test_caller_port_ip_override_and_duplicate_endpoint_guard(self) -> None:
        path = self._write_env(
            """
            IMAGE="mock/img:v1"
            P_IPS=("10.0.0.1" "10.0.0.2")
            D_IPS=("10.0.0.3")
            """
        )
        cfg = load_cluster_config(
            path,
            caller_env={"P1_PORT": "9101", "D1_KV_PORT": "32001", "P_IPS": "10.9.0.1 10.9.0.2"},
        )
        self.assertEqual(cfg.get_prefill(1).ip, "10.9.0.1")
        self.assertEqual(cfg.get_prefill(1).port, 9101)
        self.assertEqual(cfg.get_decode(1).kv_port, 32001)

        dup_path = self._write_env(
            """
            P_IPS=("10.0.0.1")
            D_IPS=("10.0.0.1")
            P_PORTS=(8101)
            D_PORTS=(8101)
            """
        )
        with self.assertRaises(ClusterConfigError):
            load_cluster_config(dup_path, caller_env={})


class TestPdCliInvocations(unittest.TestCase):
    def _make_3p5d_cfg(self):
        fd, path = tempfile.mkstemp(suffix=".env")
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(
                """
                IMAGE="mock/img:v1"
                MODEL="/models/v41"
                P_IPS=("10.1.0.11" "10.1.0.12" "10.1.0.13")
                D_IPS=("10.1.0.21" "10.1.0.22" "10.1.0.23" "10.1.0.24" "10.1.0.25")
                NIC_NAME="bond0"
                P_TP="4"
                P_PCP="2"
                P_BAT="8192"
                P_LONG_PREFILL_THRESHOLD="4096"
                D_TP="8"
                P_KV_OFFLOAD="1"
                KV_META_HOST="10.1.0.11"
                PROXY_WORKERS="4"
                PROXY_PREFILL_AFFINITY="0"
                RUNTIME_ROOT="/data/rt"
                """
            )
        return load_cluster_config(path, caller_env={})

    def test_prefill_invocation_p1_and_p3(self) -> None:
        cfg = self._make_3p5d_cfg()
        cmd1, env1 = build_prefill_invocation("/repo", cfg, 1, {}, [])
        self.assertEqual(
            cmd1,
            [
                "bash",
                os.path.join("/repo", "start-server.sh"),
                "--prefill-context-parallel-size",
                "2",
                "--long-prefill-token-threshold",
                "4096",
            ],
        )
        self.assertEqual(env1["NAME"], "dsv41-p1")
        self.assertEqual(env1["PORT"], "8101")
        self.assertEqual(env1["PD_KV_PORT"], "30001")
        self.assertEqual(env1["KV_START_META"], "1")
        self.assertEqual(env1["KV_LOCAL_RANKS"], "8")
        self.assertEqual(env1["PD_PREFILL_TP"], "4")
        self.assertEqual(env1["PD_DECODE_TP"], "8")
        self.assertEqual(env1["VLLM_ASCEND_V41_TP_SHARD_QLI"], "0")

        _, env3 = build_prefill_invocation("/repo", cfg, 3, {}, [])
        self.assertEqual(env3["NAME"], "dsv41-p3")
        self.assertEqual(env3["PORT"], "8103")
        self.assertEqual(env3["PD_KV_PORT"], "30003")
        self.assertEqual(env3["KV_START_META"], "0")

    def test_decode_invocation_d5(self) -> None:
        cfg = self._make_3p5d_cfg()
        cmd5, env5 = build_decode_invocation("/repo", cfg, 5, {}, ["--extra"])
        self.assertEqual(cmd5, ["bash", os.path.join("/repo", "start-server.sh"), "--extra"])
        self.assertEqual(env5["NAME"], "dsv41-d5")
        self.assertEqual(env5["PORT"], "8205")
        self.assertEqual(env5["PD_KV_PORT"], "31005")
        self.assertEqual(env5["PD_PREFILL_TP"], "4")
        self.assertEqual(env5["PD_DECODE_TP"], "8")
        self.assertEqual(env5["STATIC_KERNEL"], "1")
        self.assertEqual(env5["NUM_GPU_BLOCKS_OVERRIDE"], "60000")

    def test_proxy_prepare_standalone_and_container_filter(self) -> None:
        cfg = self._make_3p5d_cfg()
        proxy_cmd = build_proxy_docker_cmd(cfg, ["--custom"])
        self.assertIn("--prefiller-hosts", proxy_cmd)
        p_idx = proxy_cmd.index("--prefiller-hosts")
        self.assertEqual(proxy_cmd[p_idx + 1 : p_idx + 4], ["10.1.0.11", "10.1.0.12", "10.1.0.13"])
        d_idx = proxy_cmd.index("--decoder-ports")
        self.assertEqual(proxy_cmd[d_idx + 1 : d_idx + 6], ["8201", "8202", "8203", "8204", "8205"])
        self.assertNotIn("--enable-prefill-affinity", proxy_cmd)
        self.assertEqual(proxy_cmd[-3:], ["--workers", "4", "--custom"])

        _, prep_env = build_prepare_invocation("/repo", cfg, {}, [])
        self.assertEqual(prep_env["PREPARE_ONLY"], "1")
        self.assertEqual(prep_env["PD_ROLE"], "none")

        _, sa_env = build_standalone_invocation("/repo", cfg, {}, [])
        self.assertEqual(sa_env["NAME"], "dsv41-standalone")
        self.assertEqual(sa_env["PORT"], "8000")

        names = ["dsv41-p3", "dsv41-d5", "dsv41-pd-proxy", "dsv41-pd-mmc-meta", "gpustack-worker"]
        self.assertEqual(filter_pd_containers(names), ["dsv41-p3", "dsv41-d5", "dsv41-pd-proxy"])
        self.assertEqual(
            filter_pd_containers(names, include_meta=True),
            ["dsv41-p3", "dsv41-d5", "dsv41-pd-proxy", "dsv41-pd-mmc-meta"],
        )

    def test_cluster_env_preserves_qli_ranks_static_kernel_and_empty_image_guard(self) -> None:
        fd, path = tempfile.mkstemp(suffix=".env")
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(
                """
                P_IPS=("10.0.0.1")
                D_IPS=("10.0.0.2")
                P_TP="2"
                P_PCP="4"
                VLLM_ASCEND_V41_TP_SHARD_QLI="1"
                KV_LOCAL_RANKS="4"
                STATIC_KERNEL="0"
                """
            )
        cfg = load_cluster_config(path, caller_env={})
        _, p_env = build_prefill_invocation("/repo", cfg, 1, {}, [])
        self.assertEqual(p_env["VLLM_ASCEND_V41_TP_SHARD_QLI"], "1")
        self.assertEqual(p_env["KV_LOCAL_RANKS"], "4")
        _, sa_env = build_standalone_invocation("/repo", cfg, {}, [])
        self.assertEqual(sa_env["STATIC_KERNEL"], "0")
        with self.assertRaises(ClusterConfigError):
            build_proxy_docker_cmd(cfg, [])

    def test_parse_max_hbm(self) -> None:
        sample = "| 0 910B4 | OK | 0 / 65536 |\n| 1 910B4 | OK | 62970 / 65536 |\n"
        self.assertEqual(_parse_max_hbm_mib(sample), 62970)


class TestPreflightAndSmokeHelpers(unittest.TestCase):
    def test_kv_port_validation_and_ss_parsing(self) -> None:
        fd, path = tempfile.mkstemp(suffix=".env")
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(
                """
                P_IPS=("10.0.0.1" "10.0.0.2")
                D_IPS=("10.0.0.3")
                P_KV_PORTS=(25000 30002)
                D_KV_PORTS=(31001)
                """
            )
        cfg = load_cluster_config(path, caller_env={})
        self.assertEqual(validate_kv_ports(cfg), [25000])
        self.assertEqual(collect_cluster_ports(cfg), [8000, 8101, 8102, 8201, 25000, 30002, 31001])

        ss_out = "LISTEN 0 128 0.0.0.0:8000 0.0.0.0:*\nLISTEN 0 128 [::]:8101 [::]:*\n"
        self.assertEqual(parse_ss_listening_ports(ss_out), [8000, 8101])

    def test_sanitize_and_smoke_concurrency(self) -> None:
        sanitized = sanitize_env_text('API_TOKEN=abc123\nMODEL="/data/m"\nDB_PASSWORD=xyz\n')
        self.assertIn("API_TOKEN=<REDACTED>", sanitized)
        self.assertIn("DB_PASSWORD=<REDACTED>", sanitized)
        self.assertIn('MODEL="/data/m"', sanitized)

        example = os.path.join(REPO_ROOT, "pd", "cluster.env.example")
        cfg = load_cluster_config(example, caller_env={})
        self.assertEqual(default_smoke_concurrency(cfg, {}), 4)
        self.assertEqual(default_smoke_concurrency(cfg, {"SMOKE_CONCURRENCY": "12"}), 12)


if __name__ == "__main__":
    unittest.main()

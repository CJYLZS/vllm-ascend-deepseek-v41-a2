"""Unit tests for launcher.core.base_config + kv_offload (Phase B1 parity)."""
from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest

from launcher.core.base_config import (
    BaseConfig,
    load_base_config,
    parse_base_conf_text,
    probe_jemalloc,
    probe_pgo_dest,
    tree_dir_name,
)
from launcher.core.docker_spec import VolumeMount, render_docker_run
from launcher.core.kv_offload import (
    KV_TRANSFER_CONFIG_JSON,
    KvOffloadError,
    build_kv_offload_plan,
    ensure_kv_offload_runtime,
    setup_kv_offload,
    verify_kv_tree_fix,
)

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


class RecordingRunner(object):
    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler

    def __call__(self, argv):
        self.calls.append(list(argv))
        if self.handler is not None:
            return self.handler(list(argv))
        return (0, "", "")


class TestPython37CompatB1(unittest.TestCase):
    def test_base_config_and_kv_offload_py37(self) -> None:
        targets = [
            os.path.join(REPO_ROOT, "launcher", "core", "base_config.py"),
            os.path.join(REPO_ROOT, "launcher", "core", "kv_offload.py"),
        ]
        forbidden = {"removeprefix", "removesuffix"}
        for path in targets:
            self.assertTrue(os.path.isfile(path), path)
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
            for line in source.splitlines():
                if line.startswith(("import ", "from ")):
                    self.assertNotIn("Protocol", line)
            try:
                tree = ast.parse(source, filename=path, feature_version=(3, 7))
            except (TypeError, ValueError):
                tree = ast.parse(source, filename=path)
            for node in ast.walk(tree):
                self.assertNotIn(
                    type(node).__name__, ("NamedExpr", "Match", "TryStar"),
                    msg="%s uses 3.8+ syntax %s" % (path, type(node).__name__),
                )
                if isinstance(node, ast.arguments):
                    self.assertEqual(len(getattr(node, "posonlyargs", [])), 0)
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden)


class TestBaseConfigParsing(unittest.TestCase):
    def test_real_repo_base_conf(self) -> None:
        cfg = load_base_config(REPO_ROOT)
        self.assertEqual(cfg.base_image, "quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1")
        self.assertTrue(cfg.base_image_id.startswith("sha256:"))
        self.assertEqual(cfg.base_upstream_commit, "4ec488863")
        self.assertEqual(cfg.base_vllm_commit, "4cc0dd4")
        self.assertEqual(cfg.base_cann, "9.3.0.P253")
        self.assertEqual(cfg.base_python_ver, "3.12.13")
        self.assertEqual(cfg.base_tree_dir, "tree-v0350")
        self.assertEqual(cfg.base_tree, os.path.join(REPO_ROOT, "tree-v0350"))
        self.assertEqual(
            cfg.base_pgo_so,
            os.path.join(REPO_ROOT, "pgo/optim/pgo/libpython3.12.so.1.0"),
        )
        self.assertEqual(cfg.base_pgo_dest_hint, "/usr/local/python3.12.13/lib/libpython3.12.so.1.0")
        self.assertEqual(cfg.base_pgo_artifact_pyver, "3.12.13")
        self.assertEqual(cfg.base_mrv1_supported, "0")
        self.assertEqual(cfg.base_o_proj_2d_gate, "0")
        self.assertEqual(cfg.base_py_ver_eff, "3.12.13")
        self.assertEqual(tree_dir_name(cfg), "tree-v0350")

    def test_quoting_rules_and_comments(self) -> None:
        text = "\n".join([
            "# full-line comment",
            "BASE_PYTHON_VER='3.12.16'   # rc2 was 3.12.13",
            'BASE_CANN="9.3 # not a comment"',
            "BASE_IMAGE=quay/img:v1   # trailing comment",
            "BASE_VLLM_COMMIT=abc#notcomment",
            "BASE_TREE_DIR=  tree-x  ",
            "BASE_IMAGE_ID = 'sha:1' # spaced key",
            "no-equals line here",
            "BASE_TRITON_ASCEND=3.6.0 # comment",
            "",
        ])
        values = parse_base_conf_text(text)
        self.assertEqual(values["base_python_ver"], "3.12.16")
        self.assertEqual(values["base_cann"], "9.3 # not a comment")
        self.assertEqual(values["base_image"], "quay/img:v1")
        self.assertEqual(values["base_vllm_commit"], "abc#notcomment")
        self.assertEqual(values["base_tree_dir"], "tree-x")
        self.assertEqual(values["base_image_id"], "sha:1")
        self.assertEqual(values["base_triton_ascend"], "3.6.0")

    def test_unknown_keys_ignored_and_last_wins(self) -> None:
        text = "\n".join([
            "EVIL=$(rm -rf /)",
            "UNKNOWN_KEY=whatever",
            "BASE_IMAGE='first:1'",
            "BASE_IMAGE='second:2'",
            "BASE_IMAGE_ID=sha:abc",
        ])
        values = parse_base_conf_text(text)
        self.assertEqual(set(values.keys()), {"base_image", "base_image_id"})
        self.assertEqual(values["base_image"], "second:2")

    def test_missing_conf_returns_empty_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_base_config(tmp)
            self.assertEqual(cfg.base_image, "")
            self.assertEqual(cfg.base_tree, "")
            self.assertEqual(cfg.base_pgo_so, "")
            self.assertEqual(cfg.repo_root, tmp)
            self.assertEqual(cfg.base_py_ver_eff, "3.12.13")
            self.assertEqual(tree_dir_name(cfg), "tree")
            cfg2 = load_base_config(tmp, conf_path=os.path.join(tmp, "absent.conf"))
            self.assertEqual(cfg2.base_python_ver, "")
            self.assertEqual(cfg2.base_py_ver_eff, "3.12.13")

    def test_custom_conf_path_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "custom.conf")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("BASE_IMAGE='img:9'\nBASE_PYTHON_VER=3.11.9\n")
            cfg = load_base_config(tmp, conf_path=path)
            self.assertEqual(cfg.base_image, "img:9")
            self.assertEqual(cfg.base_py_ver_eff, "3.11.9")


class TestProbePgoDest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_base_config(REPO_ROOT)

    def test_override_wins_without_runner(self) -> None:
        runner = RecordingRunner()
        dest, warning = probe_pgo_dest(
            "img:1", self.cfg, override_pgo_dest="/opt/libpython.so", runner=runner
        )
        self.assertEqual(dest, "/opt/libpython.so")
        self.assertIsNone(warning)
        self.assertEqual(runner.calls, [])

    def test_docker_probe_success(self) -> None:
        runner = RecordingRunner(
            handler=lambda argv: (0, "noise\n/usr/local/python3.12.16/lib/libpython3.12.so.1.0\n", "")
        )
        dest, warning = probe_pgo_dest("img:1", self.cfg, runner=runner)
        self.assertEqual(dest, "/usr/local/python3.12.16/lib/libpython3.12.so.1.0")
        self.assertIsNone(warning)
        argv = runner.calls[0]
        self.assertEqual(argv[:5], ["docker", "run", "--rm", "--entrypoint", "python3"])
        self.assertEqual(argv[5], "img:1")
        self.assertIn("sysconfig", argv[7])

    def test_probe_failure_falls_back_to_hint_with_warning(self) -> None:
        runner = RecordingRunner(handler=lambda argv: (1, "junk output", ""))
        dest, warning = probe_pgo_dest("img:1", self.cfg, runner=runner)
        self.assertEqual(dest, self.cfg.base_pgo_dest_hint)
        self.assertIsNotNone(warning)
        self.assertIn("could not probe", warning)
        self.assertIn(self.cfg.base_pgo_dest_hint, warning)
        # DRY_RUN suppresses the warning (shell parity).
        dest2, warning2 = probe_pgo_dest("img:1", self.cfg, runner=runner, dry_run=True)
        self.assertEqual(dest2, dest)
        self.assertIsNone(warning2)

    def test_probe_failure_derived_path_without_hint(self) -> None:
        bare = BaseConfig(base_python_ver="3.12.16", base_py_ver_eff="3.12.16")

        def boom(argv):
            raise OSError("docker binary missing")

        dest, warning = probe_pgo_dest("img:1", bare, runner=boom)
        self.assertEqual(dest, "/usr/local/python3.12.16/lib/libpython3.12.so.1.0")
        self.assertIsNotNone(warning)

    def test_empty_image_skips_probe(self) -> None:
        runner = RecordingRunner()
        dest, warning = probe_pgo_dest("", self.cfg, runner=runner)
        self.assertEqual(runner.calls, [])
        self.assertEqual(dest, self.cfg.base_pgo_dest_hint)

    def test_probe_jemalloc(self) -> None:
        runner = RecordingRunner()
        # Explicit empty env = disabled, no probe.
        self.assertEqual(probe_jemalloc("img:1", {"JEMALLOC": ""}, runner=runner), ("", None))
        self.assertEqual(
            probe_jemalloc("img:1", {"JEMALLOC": "/opt/libjemalloc.so.2"}, runner=runner),
            ("/opt/libjemalloc.so.2", None),
        )
        self.assertEqual(runner.calls, [])
        ok_runner = RecordingRunner(
            handler=lambda argv: (0, "out\n/usr/lib64/libjemalloc.so.2\n", "")
        )
        self.assertEqual(
            probe_jemalloc("img:1", {}, runner=ok_runner),
            ("/usr/lib64/libjemalloc.so.2", None),
        )
        fail_runner = RecordingRunner(handler=lambda argv: (0, "nothing", ""))
        path, warning = probe_jemalloc("img:1", {}, runner=fail_runner)
        self.assertEqual(path, "")
        self.assertIn("jemalloc not found", warning)
        path2, warning2 = probe_jemalloc("img:1", {}, runner=fail_runner, dry_run=True)
        self.assertEqual((path2, warning2), ("", None))


def enabled_env(conf_dir, **overrides):
    env = {
        "KV_OFFLOAD": "1",
        "IMAGE": "img:1",
        "KV_CONF_DIR": conf_dir,
        "NAME": "svc",
        "TP": "8",
        "PORT": "8000",
    }
    env.update(overrides)
    return env


def build_plan(env, **kwargs):
    kwargs.setdefault("command_exists", lambda name: True)
    kwargs.setdefault("hugepages_dir_exists", False)
    kwargs.setdefault("meminfo_text", "")
    return build_kv_offload_plan(env, REPO_ROOT, **kwargs)


class TestKvOffloadPlan(unittest.TestCase):
    def test_disabled_plan_is_noop(self) -> None:
        for env in ({}, {"KV_OFFLOAD": "0"}):
            plan = build_kv_offload_plan(env, REPO_ROOT)
            self.assertFalse(plan.enabled)
            self.assertIsNone(plan.meta_container_spec)
            self.assertIsNone(plan.mmc_local_conf_content)
            self.assertEqual(plan.extra_mounts, ())
            self.assertEqual(plan.extra_env, ())
            self.assertIsNone(plan.kv_transfer_config_json)
            self.assertEqual(plan.warnings, ())
        runner = RecordingRunner()
        plan = build_kv_offload_plan({}, REPO_ROOT)
        self.assertEqual(ensure_kv_offload_runtime(plan, runner=runner), 0)
        self.assertEqual(runner.calls, [])

    def test_invalid_offload_value(self) -> None:
        with self.assertRaises(KvOffloadError) as cm:
            build_kv_offload_plan({"KV_OFFLOAD": "2"}, REPO_ROOT)
        self.assertEqual(cm.exception.exit_code, 2)
        self.assertIn("KV_OFFLOAD=2", str(cm.exception))

    def test_enabled_defaults_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            self.assertTrue(plan.enabled)
            self.assertEqual(plan.meta_name, "svc-mmc-meta")
            self.assertEqual((plan.meta_port, plan.store_port, plan.metrics_port), (5100, 6100, 8100))
            self.assertEqual(plan.meta_host, "127.0.0.1")
            self.assertTrue(plan.start_meta)
            self.assertEqual(
                plan.mmc_local_conf_content,
                "ock.mmc.meta_service_url = tcp://127.0.0.1:5100\n"
                "ock.mmc.local_service.config_store_url = tcp://127.0.0.1:6100\n"
                "ock.mmc.log_level = info\n"
                "ock.mmc.local_service.world_size = 256\n"
                "ock.mmc.local_service.protocol = host_shm\n"
                "ock.mmc.local_service.dram.size = 16GB\n",
            )
            self.assertEqual(
                plan.mmc_meta_conf_content,
                "ock.mmc.meta_service_url = tcp://127.0.0.1:5100\n"
                "ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:6100\n"
                "ock.mmc.meta_service.metrics_url = http://127.0.0.1:8100\n"
                "ock.mmc.log_level = info\n",
            )
            self.assertEqual(plan.mmc_local_conf_path, os.path.join(tmp, "mmc-local.conf"))
            self.assertEqual(plan.mmc_meta_conf_path, os.path.join(tmp, "mmc-meta.conf"))
            self.assertEqual(plan.kv_transfer_config_json, KV_TRANSFER_CONFIG_JSON)
            parsed = json.loads(plan.kv_transfer_config_json)
            self.assertEqual(parsed["kv_connector"], "AscendStoreConnector")
            self.assertEqual(parsed["kv_role"], "kv_both")
            self.assertEqual(
                plan.extra_env,
                (("MMC_LOCAL_CONFIG_PATH", "/workspace/kvconf/mmc-local.conf"),
                 ("PYTHONHASHSEED", "0")),
            )
            self.assertEqual(
                plan.extra_mounts,
                (VolumeMount(tmp, "/workspace/kvconf", "ro"),),
            )
            spec = plan.meta_container_spec
            self.assertIsNotNone(spec)
            self.assertEqual(spec.name, "svc-mmc-meta")
            self.assertEqual(spec.image, "img:1")
            self.assertEqual(spec.entrypoint, "bash")
            self.assertEqual(
                spec.command,
                ("-c", 'exec python -c "from memcache_hybrid import MetaService; MetaService.main()"'),
            )
            self.assertEqual(spec.env, (("MMC_META_CONFIG_PATH", "/workspace/kvconf/mmc-meta.conf"),))
            self.assertEqual(spec.network, "host")
            self.assertTrue(spec.detach)
            argv = render_docker_run(spec)
            self.assertIn("--restart", argv)
            self.assertIn("seccomp=unconfined", argv)
            joined = " ".join(plan.warnings)
            self.assertIn("kv_offload=1 protocol=host_shm dram=16GB/rank (machine 128.0GB, 8 rank)", joined)
            self.assertIn("hugepages=off (/dev/hugepages missing, fallback /dev/shm)", joined)
            self.assertIn("meta=svc-mmc-meta (127.0.0.1:5100/:6100/:8100, start_meta=1)", joined)
            # Pure builder writes nothing.
            self.assertFalse(os.path.exists(plan.mmc_local_conf_path))

    def test_enabled_custom_knobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = enabled_env(
                tmp, KV_META_HOST="10.0.0.9", KV_META_PORT="5200",
                KV_STORE_PORT="6200", KV_METRICS_PORT="8200",
                KV_META_NAME="custom-meta", KV_DRAM_GB="1.5",
                KV_WORLD_SIZE="64", KV_PROTOCOL="device_rdma",
                KV_CONF_IN_CT="/ct/kv", KV_LOCAL_RANKS="4",
            )
            plan = build_plan(env)
            self.assertEqual(plan.meta_name, "custom-meta")
            self.assertIn("tcp://10.0.0.9:5200", plan.mmc_local_conf_content)
            self.assertIn("world_size = 64", plan.mmc_local_conf_content)
            self.assertIn("dram.size = 1.5GB", plan.mmc_local_conf_content)
            self.assertIn("http://10.0.0.9:8200", plan.mmc_meta_conf_content)
            self.assertEqual(plan.extra_mounts[0].container_path, "/ct/kv")
            self.assertEqual(
                plan.extra_env[0], ("MMC_LOCAL_CONFIG_PATH", "/ct/kv/mmc-local.conf")
            )
            joined = " ".join(plan.warnings)
            self.assertIn("machine 6.0GB, 4 rank", joined)  # 1.5GB x KV_LOCAL_RANKS=4

    def test_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                ({"IMAGE": ""}, 1, "IMAGE"),
                ({"KV_CONF_DIR": ""}, 2, "KV_CONF_DIR is not set"),
                ({"KV_CONF_DIR": "relative/kv"}, 2, "absolute"),
                ({"KV_DRAM_GB": "abc"}, 2, "KV_DRAM_GB"),
                ({"KV_WORLD_SIZE": "x"}, 2, "KV_WORLD_SIZE"),
                ({"KV_META_PORT": "abc"}, 2, "KV port"),
                ({"KV_METRICS_PORT": "8000"}, 2, "collides"),
                ({"KV_PROTOCOL": "bogus"}, 2, "KV_PROTOCOL"),
                ({"KV_HUGEPAGES": "bogus"}, 2, "KV_HUGEPAGES"),
            ]
            for overrides, code, needle in cases:
                env = enabled_env(tmp)
                env.update(overrides)
                with self.assertRaises(KvOffloadError) as cm:
                    build_plan(env)
                self.assertEqual(cm.exception.exit_code, code, overrides)
                self.assertIn(needle, str(cm.exception))
            # Missing docker/curl commands -> exit 1.
            with self.assertRaises(KvOffloadError) as cm:
                build_kv_offload_plan(
                    enabled_env(tmp), REPO_ROOT,
                    command_exists=lambda name: name != "curl",
                    hugepages_dir_exists=False, meminfo_text="",
                )
            self.assertEqual(cm.exception.exit_code, 1)
            self.assertIn("curl", str(cm.exception))

    def test_hugepages_modes_and_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # host_rdma warning.
            plan = build_plan(enabled_env(tmp, KV_PROTOCOL="host_rdma"))
            self.assertTrue(any("host_rdma" in w for w in plan.warnings))
            # KV_HUGEPAGES=1 without /dev/hugepages -> fatal 2.
            with self.assertRaises(KvOffloadError) as cm:
                build_plan(enabled_env(tmp, KV_HUGEPAGES="1"))
            self.assertEqual(cm.exception.exit_code, 2)
            # auto + exists -> mount present, plenty free -> no low warning.
            big = "HugePages_Free: 100000\nHugepagesize: 2048\n"
            plan2 = build_plan(
                enabled_env(tmp), hugepages_dir_exists=True, meminfo_text=big
            )
            self.assertIn(
                VolumeMount("/dev/hugepages", "/dev/hugepages", ""),
                plan2.extra_mounts,
            )
            joined2 = " ".join(plan2.warnings)
            self.assertIn("mounted (free=", joined2)
            self.assertNotIn("below the whole-machine", joined2)
            # auto + exists but tiny free -> low-hugepage warning.
            tiny = "HugePages_Free: 100\nHugepagesize: 2048\n"
            plan3 = build_plan(
                enabled_env(tmp), hugepages_dir_exists=True, meminfo_text=tiny
            )
            self.assertTrue(
                any("below the whole-machine" in w for w in plan3.warnings)
            )
            # mode 0 -> never mounts even when dir exists.
            plan4 = build_plan(
                enabled_env(tmp, KV_HUGEPAGES="0"),
                hugepages_dir_exists=True, meminfo_text=big,
            )
            self.assertNotIn(
                VolumeMount("/dev/hugepages", "/dev/hugepages", ""),
                plan4.extra_mounts,
            )
            self.assertIn("hugepages=off ", " ".join(plan4.warnings))

    def test_pd_roles_and_start_meta_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Prefill-style caller (NAME=p1) with local meta.
            p_env = enabled_env(tmp, NAME="dsv41-p1")
            p_plan = build_plan(p_env)
            self.assertEqual(p_plan.meta_name, "dsv41-p1-mmc-meta")
            self.assertIsNotNone(p_plan.meta_container_spec)
            # Decode-style caller connecting to a remote meta.
            d_env = enabled_env(
                tmp, NAME="dsv41-d1", KV_START_META="0", KV_META_HOST="10.0.0.11"
            )
            d_plan = build_plan(d_env)
            self.assertFalse(d_plan.start_meta)
            self.assertIsNone(d_plan.meta_container_spec)
            self.assertEqual(d_plan.meta_host, "10.0.0.11")
            # Remote ensure: reachable -> 0 (confs written, no docker calls).
            runner = RecordingRunner()
            rc = ensure_kv_offload_runtime(
                d_plan, runner=runner, http_get=lambda url: True
            )
            self.assertEqual(rc, 0)
            self.assertEqual(runner.calls, [])
            self.assertTrue(os.path.isfile(d_plan.mmc_local_conf_path))
            # Unreachable remote -> 6.
            rc2 = ensure_kv_offload_runtime(
                d_plan, runner=runner, http_get=lambda url: False
            )
            self.assertEqual(rc2, 6)


class TestKvOffloadEnsure(unittest.TestCase):
    def _handler(self, argv, running=False, ss_output=""):
        if argv[:2] == ["docker", "inspect"] and "{{.State.Running}}" in argv:
            return (0, "true\n" if running else "false\n", "")
        if argv[:2] == ["docker", "inspect"] and any("Config.Env" in a for a in argv):
            return (0, "MMC_META_CONFIG_PATH=/workspace/kvconf/mmc-meta.conf\n", "")
        if argv[:2] == ["docker", "exec"]:
            return (0, "ock.mmc.meta_service_url = tcp://127.0.0.1:5100\n"
                       "ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:6100\n"
                       "ock.mmc.meta_service.metrics_url = http://127.0.0.1:8100\n", "")
        if argv == ["ss", "-ltn"]:
            return (0, ss_output, "")
        return (0, "", "")

    def test_dry_run_zero_calls_zero_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            runner = RecordingRunner()
            rc = ensure_kv_offload_runtime(plan, dry_run=True, runner=runner)
            self.assertEqual(rc, 0)
            self.assertEqual(runner.calls, [])
            self.assertFalse(os.path.exists(plan.mmc_local_conf_path))
            # setup_kv_offload dry parity.
            rc2 = setup_kv_offload(
                enabled_env(tmp), REPO_ROOT, dry_run=True, runner=runner,
                command_exists=lambda n: True,
                hugepages_dir_exists=False, meminfo_text="",
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(runner.calls, [])

    def test_start_new_meta_writes_confs_and_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            runner = RecordingRunner(handler=lambda a: self._handler(a))
            sleeps = []
            rc = ensure_kv_offload_runtime(
                plan, runner=runner, http_get=lambda url: True,
                sleep=lambda s: sleeps.append(s),
            )
            self.assertEqual(rc, 0)
            with open(plan.mmc_local_conf_path, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), plan.mmc_local_conf_content)
            with open(plan.mmc_meta_conf_path, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), plan.mmc_meta_conf_content)
            self.assertIn(["docker", "rm", "-f", "svc-mmc-meta"], runner.calls)
            run_argv = [c for c in runner.calls if c[:2] == ["docker", "run"]][0]
            self.assertEqual(run_argv, render_docker_run(plan.meta_container_spec))

    def test_start_meta_metrics_timeout_returns_6(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            runner = RecordingRunner(handler=lambda a: self._handler(a))
            sleeps = []
            rc = ensure_kv_offload_runtime(
                plan, runner=runner, http_get=lambda url: False,
                sleep=lambda s: sleeps.append(s),
            )
            self.assertEqual(rc, 6)
            self.assertEqual(len(sleeps), 59)  # 60 attempts, sleep between

    def test_occupied_port_blocks_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            busy = "LISTEN 0.0.0.0:5100 0.0.0.0:*\n"
            runner = RecordingRunner(handler=lambda a: self._handler(a, ss_output=busy))
            rc = ensure_kv_offload_runtime(plan, runner=runner, http_get=lambda u: True)
            self.assertEqual(rc, 6)
            self.assertFalse(any(c[:2] == ["docker", "run"] for c in runner.calls))

    def test_reuse_running_meta_matching_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(enabled_env(tmp))
            runner = RecordingRunner(handler=lambda a: self._handler(a, running=True))
            rc = ensure_kv_offload_runtime(plan, runner=runner, http_get=lambda u: False)
            self.assertEqual(rc, 0)  # reused; http never consulted
            self.assertFalse(any(c[:2] == ["docker", "run"] for c in runner.calls))

            def mismatch(argv):
                if argv[:2] == ["docker", "exec"]:
                    return (0, "ock.mmc.meta_service_url = tcp://127.0.0.1:5200\n", "")
                return self._handler(argv, running=True)

            runner2 = RecordingRunner(handler=mismatch)
            rc2 = ensure_kv_offload_runtime(plan, runner=runner2, http_get=lambda u: True)
            self.assertEqual(rc2, 6)


class TestKvTreeFix(unittest.TestCase):
    def _make_tree(self, root, with_marker):
        rel = ("vllm_ascend/distributed/kv_transfer/kv_pool/"
               "ascend_store/pool_scheduler.py")
        path = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        body = "x = 1\n"
        if with_marker:
            body += "s._preempted_req_ids.discard(request.req_id)\n"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        return path

    def test_tree_fix_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Disabled -> no-op even with no tree.
            self.assertIsNone(verify_kv_tree_fix("", {}))
            self.assertIsNone(verify_kv_tree_fix("", {"KV_OFFLOAD": "0"}))
            # Fixed tree -> None.
            self._make_tree(tmp, with_marker=True)
            self.assertIsNone(verify_kv_tree_fix(tmp, {"KV_OFFLOAD": "1"}))
            # Missing file -> exit 8.
            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            with self.assertRaises(KvOffloadError) as cm:
                verify_kv_tree_fix(empty, {"KV_OFFLOAD": "1"})
            self.assertEqual(cm.exception.exit_code, 8)
            self.assertIn("pool_scheduler.py", str(cm.exception))
            # Empty tree root (stock tree) -> exit 8.
            with self.assertRaises(KvOffloadError) as cm2:
                verify_kv_tree_fix("", {"KV_OFFLOAD": "1"})
            self.assertEqual(cm2.exception.exit_code, 8)
            # Unfixed file + escape hatch -> warning string.
            self._make_tree(tmp, with_marker=False)
            warning = verify_kv_tree_fix(
                tmp, {"KV_OFFLOAD": "1", "KV_ALLOW_UNFIXED_TREE": "1"}
            )
            self.assertIsNotNone(warning)
            self.assertIn("KV_ALLOW_UNFIXED_TREE=1", warning)
            # Unfixed file without hatch -> exit 8.
            with self.assertRaises(KvOffloadError):
                verify_kv_tree_fix(tmp, {"KV_OFFLOAD": "1"})


if __name__ == "__main__":
    unittest.main()

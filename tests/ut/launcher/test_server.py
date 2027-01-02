"""Golden-parity unit tests for launcher.server (Phase B2).

Covers the A2 server migration of start-server.sh: standalone TP8,
PD prefill/decode (Mooncake), KV offload standalone + MultiConnector,
PREPARE_ONLY, DRY_RUN zero-call execution, pd_cli integration, and
execute-time guards with a fake runner.  No test touches docker, the
NPUs, or the repo tree (all filesystem state lives in a temp dir).
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
import shutil
import tempfile
import unittest

from launcher import server as server_mod
from launcher.cluster import load_cluster_config
from launcher.core.docker_spec import VolumeMount, render_docker_run
from launcher.core.kv_offload import KV_TRANSFER_CONFIG_JSON, KvOffloadError
from launcher.pd_cli import build_decode_invocation, build_prefill_invocation
from launcher.server import (
    ServerError,
    build_server_plan,
    execute_server_plan,
    prepare_a2_tree,
)

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

COMPILATION_JSON = (
    '{"cudagraph_mode":"FULL_AND_PIECEWISE",'
    '"prefill_cudagraph_capture_token_sizes":[16,32,64,128,144,192,256,512],'
    '"decode_cudagraph_capture_request_sizes":'
    '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,28,32]}'
)


def flag_value(args, flag):
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def env_dict(spec):
    return dict(spec.env)


class FakeRunner(object):
    """Recording runner with canned docker/git/ss probe answers."""

    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler

    def __call__(self, argv):
        argv = list(argv)
        self.calls.append(argv)
        if self.handler is not None:
            handled = self.handler(argv)
            if handled is not None:
                return handled
        return self._default(argv)

    def _default(self, argv):
        if argv[:3] == ["docker", "image", "inspect"]:
            return (0, "sha256:fakeimageid\n", "")
        if argv[:2] == ["docker", "ps"]:
            return (0, "", "")
        if argv[:2] == ["docker", "inspect"]:
            return (0, "[]", "")
        if argv[:1] == ["ss"]:
            return (0, "", "")
        if argv[:1] == ["git"]:
            return (0, "", "")
        return (0, "", "")

    def find(self, *prefix):
        return [c for c in self.calls if list(prefix) == c[:len(prefix)]]


def probe_runner(pgo_dest="/usr/local/python3.12/lib/libpython3.12.so.1.0",
                 jemalloc="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2"):
    """Runner answering the PGO/jemalloc one-shot probes."""
    def handler(argv):
        if "python3" in argv and "--entrypoint" in argv:
            return (0, pgo_dest + "\n", "") if pgo_dest else (0, "junk\n", "")
        if "libjemalloc" in " ".join(argv):
            return (0, jemalloc, "") if jemalloc else (0, "", "")
        return None
    return FakeRunner(handler)


class ServerTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            fh.write("{}")
        self.pgo = os.path.join(self.tmp, "libpython3.12.so.1.0")
        with open(self.pgo, "wb") as fh:
            fh.write(b"fake-so")

    def base_env(self, **over):
        env = {
            "MODEL": self.model,
            "PGO_SO": self.pgo,
            "JEMALLOC": "/usr/lib/libjemalloc.so.2",
            "LOG_DIR": os.path.join(self.tmp, "logs"),
            "SRC_DIR": os.path.join(self.tmp, "tree"),
        }
        env.update(over)
        return env

    def plan(self, over=None, extra=(), runner=None, dry=False,
             command_exists=None, meminfo_text=None):
        return build_server_plan(
            REPO_ROOT, self.base_env(**(over or {})), list(extra),
            runner=runner, command_exists=command_exists,
            meminfo_text=meminfo_text, dry_run=dry)

    def kv_plan(self, over=None, extra=()):
        merged = {"KV_OFFLOAD": "1", "IMAGE": "img:test",
                  "KV_CONF_DIR": os.path.join(self.tmp, "kvconf")}
        merged.update(over or {})
        return build_server_plan(
            REPO_ROOT, self.base_env(**merged), list(extra),
            command_exists=lambda name: True, meminfo_text="")

    def make_tree(self, plan):
        """Create a fake patched tree matching the plan's fingerprint."""
        src = plan.env["SRC_DIR"]
        va = os.path.join(src, "vllm-ascend")
        os.makedirs(os.path.join(va, "vllm_ascend"), exist_ok=True)
        os.makedirs(os.path.join(src, "vllm", "vllm"), exist_ok=True)
        for rel in ("vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so",
                    "vllm_ascend/libvllm_ascend_kernels.so"):
            with open(os.path.join(va, rel), "wb") as fh:
                fh.write(b"so")
        with open(os.path.join(src, "vllm", "vllm", "vllm-rs"), "wb") as fh:
            fh.write(b"rs")
        gates = re.findall(r"VLLM_ASCEND_[A-Z0-9_]+=1",
                           plan.env.get("PASSTHRU_ENVS_STR", ""))
        with open(os.path.join(va, "vllm_ascend", "envs.py"), "w") as fh:
            for gate in gates:
                fh.write('"%s" = 1\n' % gate[:-2])
        runner = FakeRunner()
        want = server_mod.series_fingerprint(
            REPO_ROOT, plan.env, plan.env["IMAGE"], runner=runner)
        state = server_mod.tree_state_fingerprint(src, runner=runner)
        with open(os.path.join(src, ".patches-applied"), "w") as fh:
            fh.write("%s\n%s\nsha256:fakeimageid\n" % (want, state))
        return src


class TestPython37CompatServer(unittest.TestCase):
    def test_server_py37(self):
        path = os.path.join(REPO_ROOT, "launcher", "server.py")
        with open(path, "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source, filename=path, feature_version=(3, 7))
        for node in ast.walk(tree):
            self.assertNotIn(type(node).__name__,
                             ("NamedExpr", "Match", "TryStar"))
            if isinstance(node, ast.arguments):
                self.assertEqual(len(getattr(node, "posonlyargs", [])), 0)
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, ("removeprefix", "removesuffix"))
        for line in source.splitlines():
            if line.startswith(("import ", "from ")):
                self.assertNotIn("Protocol", line)


class TestStandalonePlan(ServerTestBase):
    def test_default_tp8_launch(self):
        plan = self.plan()
        spec = plan.container_spec
        self.assertEqual(plan.pd_role, "none")
        self.assertIsNone(plan.kv_transfer_config)
        self.assertFalse(plan.prepare_only)
        self.assertEqual(spec.name, "dsv41")
        self.assertEqual(spec.entrypoint, "vllm")
        self.assertFalse(spec.detach)
        self.assertTrue(spec.remove)
        self.assertTrue(spec.privileged)
        self.assertEqual(spec.shm_size, "512g")
        self.assertEqual(spec.network, "host")
        self.assertEqual(spec.ipc, "")
        self.assertEqual(spec.extra_docker_args, ("-w", "/workspace"))
        self.assertEqual(
            list(spec.devices),
            ["/dev/davinci%d" % i for i in range(8)]
            + ["/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"])
        self.assertEqual(spec.command[0], "serve")
        self.assertEqual(spec.command[1], self.model)
        self.assertEqual(list(spec.command[2:]), list(plan.vllm_args))

        env = env_dict(spec)
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "0,1,2,3,4,5,6,7")
        self.assertEqual(env["PYTHONPYCACHEPREFIX"], "/workspace/run/pycache")
        self.assertEqual(env["TRITON_ASCEND_ARCH"], "Ascend910B1")
        self.assertEqual(env["TASK_QUEUE_ENABLE"], "1")
        self.assertEqual(env["LOCAL_WORLD_SIZE"], "8")
        self.assertEqual(env["VLLM_ASCEND_STATIC_KERNEL_JOBS"], "96")
        self.assertEqual(env["VLLM_ASCEND_V41_COMPACT_KV_SLOTS"], "1")
        self.assertEqual(env["LD_PRELOAD"], "/usr/lib/libjemalloc.so.2")
        self.assertEqual(env["HCCL_OP_EXPANSION_MODE"], "AIV")
        self.assertEqual(env["VLLM_USE_BREAKABLE_CUDAGRAPH"], "1")
        self.assertEqual(env["VLLM_ASCEND_V41_LONG_KV_QUANT"], "none")
        self.assertEqual(
            env["ASCEND_CUSTOM_OPP_PATH"],
            "/workspace/custom_opp_int8kv/vendors/custom_transformer:"
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/"
            "vendors/custom_transformer")
        self.assertNotIn("MMC_LOCAL_CONFIG_PATH", env)

        mounts = list(spec.mounts)
        for host, cont in (
                ("/usr/local/dcmi", "/usr/local/dcmi"),
                ("/usr/local/Ascend/driver/lib64", "/usr/local/Ascend/driver/lib64"),
                ("/usr/local/Ascend/driver/version.info",
                 "/usr/local/Ascend/driver/version.info"),
                ("/usr/local/Ascend/driver/tools/hccn_tool",
                 "/usr/local/Ascend/driver/tools/hccn_tool"),
                ("/usr/local/bin/npu-smi", "/usr/local/bin/npu-smi"),
                ("/etc/ascend_install.info", "/etc/ascend_install.info"),
                ("/etc/hccn.conf", "/etc/hccn.conf")):
            self.assertIn(VolumeMount(host, cont, "ro"), mounts)
        self.assertIn(VolumeMount("/tmp", "/tmp", ""), mounts)
        self.assertIn(VolumeMount(self.model, self.model, "ro"), mounts)
        self.assertIn(VolumeMount(
            self.pgo, "/usr/local/python3.12.13/lib/libpython3.12.so.1.0", "ro"),
            mounts)
        dsts = [m.container_path for m in mounts]
        self.assertIn("/vllm-workspace/vllm-ascend", dsts)
        self.assertIn("/vllm-workspace/vllm", dsts)
        self.assertIn("/workspace/custom_opp_int8kv", dsts)
        self.assertIn("/workspace/a2_decode_kernels", dsts)

        args = plan.vllm_args
        self.assertEqual(flag_value(args, "--served-model-name"),
                         "DeepSeek-V4.1-Flash")
        self.assertEqual(flag_value(args, "--port"), "8000")
        self.assertEqual(flag_value(args, "--tensor-parallel-size"), "8")
        self.assertIn("--enable-expert-parallel", args)
        self.assertEqual(flag_value(args, "--max-model-len"), "1048576")
        self.assertEqual(flag_value(args, "--max-num-batched-tokens"), "4096")
        self.assertEqual(flag_value(args, "--max-num-seqs"), "32")
        self.assertEqual(flag_value(args, "--gpu-memory-utilization"), "0.94")
        self.assertEqual(flag_value(args, "--block-size"), "128")
        self.assertEqual(flag_value(args, "--renderer-num-workers"), "8")
        self.assertEqual(flag_value(args, "--tokenizer-mode"), "deepseek_v41")
        self.assertEqual(flag_value(args, "--reasoning-parser"), "deepseek_v41")
        self.assertEqual(flag_value(args, "--tool-call-parser"), "deepseek_v41")
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertIn("--trust-remote-code", args)
        self.assertEqual(flag_value(args, "--quantization"), "ascend")
        self.assertEqual(flag_value(args, "--safetensors-load-strategy"), "lazy")
        self.assertEqual(flag_value(args, "--compilation-config"), COMPILATION_JSON)
        self.assertEqual(
            flag_value(args, "--additional-config"),
            '{"enable_cpu_binding":true,"ascend_compilation_config":'
            '{"enable_npugraph_ex":false,"enable_static_kernel":true,'
            '"enable_super_kernel":false},'
            '"multistream_overlap_shared_expert":true}')
        self.assertEqual(
            flag_value(args, "--speculative-config"),
            '{"method":"dspark","num_speculative_tokens":5,'
            '"enforce_eager":false}')
        self.assertEqual(flag_value(args, "--model-loader-extra-config"),
                         '{"enable_multithread_load":true,"num_threads":128}')
        self.assertIn("--enable-prompt-tokens-details", args)
        self.assertEqual(flag_value(args, "--mm-encoder-tp-mode"), "data")
        self.assertEqual(flag_value(args, "--encoder-cache-size"), "32768")
        self.assertNotIn("--kv-transfer-config", args)
        self.assertEqual(flag_value(args, "--kv-cache-dtype"), "int8_swa_bf16")
        self.assertEqual(flag_value(args, "--num-gpu-blocks-override"), "68000")
        self.assertEqual(plan.env["IMAGE"],
                         "quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1")

    def test_env_overrides_and_extra_args(self):
        plan = self.plan({"PORT": "9000", "BAT": "8192", "GPU_UTIL": "0.90"},
                         extra=["--max-model-len", "131072"])
        self.assertEqual(flag_value(plan.vllm_args, "--port"), "9000")
        self.assertEqual(flag_value(plan.vllm_args, "--max-num-batched-tokens"),
                         "8192")
        self.assertEqual(flag_value(plan.vllm_args, "--gpu-memory-utilization"),
                         "0.90")
        self.assertEqual(plan.vllm_args[-2:], ("--max-model-len", "131072"))

    def test_pgo_default_missing_warns_and_skips(self):
        env = self.base_env()
        del env["PGO_SO"]
        plan = build_server_plan(REPO_ROOT, env)
        self.assertTrue(any("skipping PGO" in w for w in plan.warnings))
        self.assertFalse(any(m.host_path.endswith(".so.1.0")
                             for m in plan.container_spec.mounts))

    def test_pgo_explicit_missing_fatal(self):
        missing = os.path.join(self.tmp, "nope.so")
        with self.assertRaises(ServerError) as ctx:
            self.plan({"PGO_SO": missing})
        self.assertEqual(ctx.exception.exit_code, 1)

    def test_pgo_zero_disables(self):
        plan = self.plan({"PGO": "0"})
        self.assertFalse(any(m.host_path == self.pgo
                             for m in plan.container_spec.mounts))

    def test_pgo_probe_success_and_failure(self):
        runner = probe_runner(pgo_dest="/custom/libpython3.12.so.1.0")
        plan = self.plan({"IMAGE": "img:test"}, runner=runner)
        self.assertIn(VolumeMount(self.pgo, "/custom/libpython3.12.so.1.0", "ro"),
                      list(plan.container_spec.mounts))

        runner2 = probe_runner(pgo_dest="")
        plan2 = self.plan({"IMAGE": "img:test"}, runner=runner2)
        self.assertIn(VolumeMount(
            self.pgo, "/usr/local/python3.12.13/lib/libpython3.12.so.1.0", "ro"),
            list(plan2.container_spec.mounts))
        self.assertTrue(any("could not probe" in w for w in plan2.warnings))

    def test_jemalloc_probe(self):
        env = self.base_env()
        del env["JEMALLOC"]
        runner = probe_runner()
        plan = build_server_plan(REPO_ROOT, env, runner=runner)
        self.assertEqual(env_dict(plan.container_spec)["LD_PRELOAD"],
                         "/usr/lib/aarch64-linux-gnu/libjemalloc.so.2")

        runner2 = probe_runner(jemalloc="")
        plan2 = build_server_plan(REPO_ROOT, env, runner=runner2)
        self.assertNotIn("LD_PRELOAD", env_dict(plan2.container_spec))
        self.assertTrue(any("jemalloc not found" in w for w in plan2.warnings))

    def test_validation_matrix(self):
        cases = [
            ({"DEVICE": "a3"}, 2, "start-pd-a3"),
            ({"DEVICE": "bogus"}, 2, "DEVICE"),
            ({"PD_ROLE": "bogus"}, 2, "PD_ROLE"),
            ({"STATIC_KERNEL": "bogus"}, 2, "STATIC_KERNEL"),
            ({"SUPER_KERNEL": "bogus"}, 2, "SUPER_KERNEL"),
            ({"MULTISTREAM_SHARED_EXPERT": "bogus"}, 2, "MULTISTREAM"),
            ({"VLLM_1214_PATCH": "2"}, 2, "VLLM_1214_PATCH"),
            ({"MM_ENCODER_TP_MODE": "bogus"}, 2, "MM_ENCODER_TP_MODE"),
            ({"ENCODER_CACHE_TOKENS": "-1"}, 2, "ENCODER_CACHE_TOKENS"),
            ({"VLLM_ASCEND_V41_LONG_KV_QUANT": "bogus"}, 2, "LONG_KV_QUANT"),
            ({"INT8_LONG_KV": "2"}, 2, "INT8_LONG_KV"),
            ({"A2_ASCENDC_KERNELS": "2"}, 2, "A2_ASCENDC_KERNELS"),
            ({"NUM_GPU_BLOCKS_OVERRIDE": "abc"}, 2, "NUM_GPU_BLOCKS_OVERRIDE"),
            ({"PREPARE_ONLY": "2"}, 2, "PREPARE_ONLY"),
        ]
        for over, code, needle in cases:
            with self.assertRaises(ServerError) as ctx:
                self.plan(over)
            self.assertEqual(ctx.exception.exit_code, code, over)
            self.assertIn(needle, str(ctx.exception))

    def test_model_and_image_requirements(self):
        with self.assertRaises(ServerError) as ctx:
            self.plan({"MODEL": os.path.join(self.tmp, "missing")})
        self.assertEqual(ctx.exception.exit_code, 1)
        self.assertIn("config.json", str(ctx.exception))

        env = self.base_env()
        del env["MODEL"]
        with self.assertRaises(ServerError) as ctx:
            build_server_plan(REPO_ROOT, env)
        self.assertEqual(ctx.exception.exit_code, 2)

        empty_repo = os.path.join(self.tmp, "empty")
        os.makedirs(empty_repo)
        with self.assertRaises(ServerError) as ctx:
            build_server_plan(empty_repo, {"MODEL": self.model})
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("IMAGE", str(ctx.exception))

    def test_blocks_auto_and_static_bool_forms(self):
        plan = self.plan({"NUM_GPU_BLOCKS_OVERRIDE": "auto",
                          "STATIC_KERNEL": "True", "SUPER_KERNEL": "1"})
        self.assertNotIn("--num-gpu-blocks-override", plan.vllm_args)
        self.assertIn('"enable_static_kernel":true',
                      flag_value(plan.vllm_args, "--additional-config"))
        self.assertIn('"enable_super_kernel":true',
                      flag_value(plan.vllm_args, "--additional-config"))


class TestPDPlans(ServerTestBase):
    def test_prefill_mooncake_eager(self):
        plan = self.plan(
            {"PD_ROLE": "prefill", "TP": "2", "STATIC_KERNEL": "0",
             "VLLM_ASCEND_V41_TP_SHARD_QLI": "0",
             "PD_PREFILL_TP": "2", "PD_DECODE_TP": "8",
             "PD_ENGINE_ID": "dsv41-p1"},
            extra=["--prefill-context-parallel-size", "4",
                   "--long-prefill-token-threshold", "8192"])
        self.assertEqual(plan.kv_transfer_config, {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": "30001",
            "engine_id": "dsv41-p1",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 2},
                "decode": {"dp_size": 1, "tp_size": 8},
            },
        })
        args = plan.vllm_args
        self.assertIn("--enforce-eager", args)
        self.assertNotIn("--compilation-config", args)
        self.assertIn('"enforce_eager":true',
                      flag_value(args, "--speculative-config"))
        self.assertIn('"enable_static_kernel":false',
                      flag_value(args, "--additional-config"))
        self.assertEqual(args[-4:], ("--prefill-context-parallel-size", "4",
                                     "--long-prefill-token-threshold", "8192"))
        env = env_dict(plan.container_spec)
        self.assertEqual(env["MC_TRANSFER_TIMEOUT"], "120000")
        self.assertEqual(env["VLLM_MOONCAKE_CONNECTOR_TIMEOUT"], "1800")
        self.assertEqual(env["VLLM_ASCEND_V41_TP_SHARD_QLI"], "0")
        self.assertEqual(env["LOCAL_WORLD_SIZE"], "2")

    def test_prefill_defaults_pull_and_nic(self):
        plan = self.plan(
            {"PD_ROLE": "prefill", "PD_PULL_TRANSFER_MODE": "batch",
             "PD_LOCAL_IP": "10.0.0.11", "PD_NIC": "bond0"},
            command_exists=None)
        extra = plan.kv_transfer_config["kv_connector_extra_config"]
        self.assertEqual(extra["pull_transfer_mode"], "batch")
        env = env_dict(plan.container_spec)
        self.assertEqual(env["HCCL_IF_IP"], "10.0.0.11")
        self.assertEqual(env["GLOO_SOCKET_IFNAME"], "bond0")
        self.assertEqual(env["TP_SOCKET_IFNAME"], "bond0")
        self.assertEqual(env["HCCL_SOCKET_IFNAME"], "bond0")
        with self.assertRaises(ServerError) as ctx:
            self.plan({"PD_ROLE": "prefill", "PD_PULL_TRANSFER_MODE": "bogus"})
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_prefill_kv_port_validation(self):
        for bad in ("abc", "21000", "27999"):
            with self.assertRaises(ServerError) as ctx:
                self.plan({"PD_ROLE": "prefill", "PD_KV_PORT": bad})
            self.assertEqual(ctx.exception.exit_code, 2, bad)
        plan = self.plan({"PD_ROLE": "prefill", "PD_KV_PORT": "28000"})
        self.assertEqual(plan.kv_transfer_config["kv_port"], "28000")

    def test_decode_mooncake_acl_graph(self):
        plan = self.plan(
            {"PD_ROLE": "decode", "TP": "8", "STATIC_KERNEL": "1",
             "NUM_GPU_BLOCKS_OVERRIDE": "60000", "PD_ENGINE_ID": "dsv41-d1"})
        self.assertEqual(plan.pd_role, "decode")
        self.assertEqual(plan.kv_transfer_config["kv_role"], "kv_consumer")
        self.assertEqual(plan.kv_transfer_config["kv_port"], "30101")
        self.assertEqual(plan.kv_transfer_config["engine_id"], "dsv41-d1")
        args = plan.vllm_args
        self.assertNotIn("--enforce-eager", args)
        self.assertEqual(flag_value(args, "--compilation-config"), COMPILATION_JSON)
        self.assertIn('"enforce_eager":false',
                      flag_value(args, "--speculative-config"))
        self.assertIn('"enable_static_kernel":true',
                      flag_value(args, "--additional-config"))
        self.assertEqual(flag_value(args, "--num-gpu-blocks-override"), "60000")
        env = env_dict(plan.container_spec)
        self.assertEqual(env["VLLM_ASCEND_STATIC_KERNEL_JOBS"], "96")
        dsts = [m.container_path for m in plan.container_spec.mounts]
        self.assertIn("/workspace/static_kernel_compile_outputs", dsts)


class TestKvOffloadPlans(ServerTestBase):
    def test_standalone_ascend_store(self):
        plan = self.kv_plan()
        self.assertTrue(plan.kv_plan.enabled)
        self.assertEqual(plan.kv_transfer_config, {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"backend": "memcache"},
        })
        self.assertEqual(
            flag_value(plan.vllm_args, "--kv-transfer-config"),
            KV_TRANSFER_CONFIG_JSON)
        env = env_dict(plan.container_spec)
        self.assertEqual(env["MMC_LOCAL_CONFIG_PATH"],
                         "/workspace/kvconf/mmc-local.conf")
        self.assertEqual(env["PYTHONHASHSEED"], "0")
        conf_dir = os.path.join(self.tmp, "kvconf")
        self.assertIn(VolumeMount(conf_dir, "/workspace/kvconf", "ro"),
                      list(plan.container_spec.mounts))
        self.assertEqual(
            plan.kv_plan.mmc_local_conf_content,
            "ock.mmc.meta_service_url = tcp://127.0.0.1:5100\n"
            "ock.mmc.local_service.config_store_url = tcp://127.0.0.1:6100\n"
            "ock.mmc.log_level = info\n"
            "ock.mmc.local_service.world_size = 256\n"
            "ock.mmc.local_service.protocol = host_shm\n"
            "ock.mmc.local_service.dram.size = 16GB\n")
        meta = plan.kv_plan.meta_container_spec
        self.assertEqual(meta.name, "dsv41-mmc-meta")
        self.assertEqual(meta.entrypoint, "bash")
        self.assertEqual(
            meta.command,
            ("-c", 'exec python -c "from memcache_hybrid import MetaService; '
                   'MetaService.main()"'))
        self.assertEqual(dict(meta.env)["MMC_META_CONFIG_PATH"],
                         "/workspace/kvconf/mmc-meta.conf")

    def test_pd_prefill_multiconnector(self):
        plan = self.kv_plan(
            {"PD_ROLE": "prefill", "TP": "2", "PD_PREFILL_TP": "2",
             "PD_DECODE_TP": "8", "PD_ENGINE_ID": "dsv41-p1",
             "PD_KV_LOOKUP_RPC_PORT": "0", "KV_PROTOCOL": "device_rdma"})
        kt = plan.kv_transfer_config
        self.assertEqual(kt["kv_connector"], "MultiConnector")
        self.assertEqual(kt["kv_role"], "kv_producer")
        self.assertNotIn("kv_port", kt)  # port lives on the Mooncake connector
        self.assertEqual(kt["engine_id"], "dsv41-p1")
        self.assertEqual(
            kt["kv_connector_extra_config"]["connectors"][0]["kv_port"],
            "30001")
        connectors = kt["kv_connector_extra_config"]["connectors"]
        self.assertEqual(connectors[0]["kv_connector"], "MooncakeConnectorV2")
        self.assertEqual(connectors[0]["kv_connector_extra_config"],
                         {"prefill": {"dp_size": 1, "tp_size": 2},
                          "decode": {"dp_size": 1, "tp_size": 8}})
        self.assertEqual(connectors[1], {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {
                "backend": "memcache", "lookup_rpc_port": "0",
                "use_layerwise": False},
        })
        raw_json = flag_value(plan.vllm_args, "--kv-transfer-config")
        self.assertEqual(json.loads(raw_json), kt)
        self.assertEqual(list(plan.vllm_args).count("--kv-transfer-config"), 1)
        self.assertEqual(env_dict(plan.container_spec)["HCCL_INTRA_ROCE_ENABLE"],
                         "1")

    def test_pd_decode_multiconnector(self):
        plan = self.kv_plan(
            {"PD_ROLE": "decode", "PD_KV_LOOKUP_RPC_PORT": "1",
             "PD_SAVE_DECODE_CACHE": "0"})
        connectors = (plan.kv_transfer_config["kv_connector_extra_config"]
                      ["connectors"])
        self.assertEqual(connectors[1]["kv_connector_extra_config"], {
            "backend": "memcache", "lookup_rpc_port": "1",
            "save_decode_cache": False, "use_layerwise": False})
        self.assertNotIn("HCCL_INTRA_ROCE_ENABLE",
                         env_dict(plan.container_spec))
        with self.assertRaises(ServerError) as ctx:
            self.kv_plan({"PD_ROLE": "decode", "PD_SAVE_DECODE_CACHE": "bogus"})
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_kv_invalid_protocol(self):
        with self.assertRaises(KvOffloadError) as ctx:
            self.kv_plan({"KV_PROTOCOL": "bogus"})
        self.assertEqual(ctx.exception.exit_code, 2)


class TestExecute(ServerTestBase):
    def test_dry_run_prints_and_zero_calls(self):
        plan = self.plan()
        runner = FakeRunner()
        out = io.StringIO()
        rc = execute_server_plan(plan, dry_run=True, runner=runner, out=out)
        self.assertEqual(rc, 0)
        self.assertEqual(runner.calls, [])
        text = out.getvalue()
        self.assertTrue(text.startswith("DRY_RUN: docker run"))
        self.assertIn("--entrypoint vllm", text)
        self.assertIn(self.model, text)

    def test_main_dry_run(self):
        env = self.base_env(DRY_RUN="1")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = server_mod.main([], env=env, repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        self.assertTrue(out.getvalue().startswith("DRY_RUN: docker run"))

    def test_main_missing_model_returns_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = server_mod.main([], env={}, repo_root=REPO_ROOT)
        self.assertEqual(rc, 2)
        self.assertIn("MODEL", err.getvalue())

    def _tree_plan(self, **over):
        merged = {"PREPARE_ONLY": "1", "INT8_LONG_KV": "0",
                  "A2_ASCENDC_KERNELS": "0", "NUM_GPU_BLOCKS_OVERRIDE": "",
                  "IMAGE": "img:test"}
        merged.update(over)
        plan = build_server_plan(REPO_ROOT, self.base_env(**merged))
        self.make_tree(plan)
        return plan

    def test_prepare_only_execute(self):
        plan = self._tree_plan()
        self.assertTrue(plan.prepare_only)
        self.assertIsNotNone(plan.container_spec)
        runner = FakeRunner()
        out, err = io.StringIO(), io.StringIO()
        rc = execute_server_plan(plan, runner=runner, out=out, err=err)
        self.assertEqual(rc, 0, err.getvalue())
        self.assertIn("PREPARE_ONLY=1 complete", out.getvalue())
        self.assertFalse(any(c[:2] == ["docker", "run"] for c in runner.calls))
        self.assertFalse(os.path.exists(
            os.path.join(plan.env["LOG_DIR"], "server.pid")))

    def test_prepare_skip_prepare_warns(self):
        plan = self._tree_plan(SKIP_PREPARE="1")
        marker = os.path.join(plan.env["SRC_DIR"], ".patches-applied")
        with open(marker) as fh:
            lines = fh.read().splitlines()
        lines[1] = "tampered"
        with open(marker, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        out, err = io.StringIO(), io.StringIO()
        rc = execute_server_plan(plan, runner=FakeRunner(), out=out, err=err)
        self.assertEqual(rc, 0)
        self.assertIn("SKIP_PREPARE=1", err.getvalue())

    def test_prepare_only_direct_helper_noop_dry(self):
        plan = self._tree_plan()
        self.assertEqual(prepare_a2_tree(plan, dry_run=True), 0)

    def test_normal_execute_fake_runner(self):
        plan = self._tree_plan(PREPARE_ONLY="0")
        runner = FakeRunner()
        out, err = io.StringIO(), io.StringIO()
        rc = execute_server_plan(plan, runner=runner, out=out, err=err)
        self.assertEqual(rc, 0, err.getvalue())
        launches = [c for c in runner.calls
                    if c[:2] == ["docker", "run"] and "serve" in c]
        self.assertEqual(len(launches), 1)
        self.assertIn("--name", launches[0])
        logs = os.listdir(os.path.join(plan.env["LOG_DIR"], "logs"))
        server_logs = [n for n in logs if n.startswith("server-")]
        self.assertEqual(len(server_logs), 1)
        with open(os.path.join(plan.env["LOG_DIR"], "logs",
                               server_logs[0])) as fh:
            header = fh.read()
        self.assertIn("bat=4096", header)
        self.assertIn("kv_offload=0", header)
        self.assertTrue(os.path.isfile(
            os.path.join(plan.env["LOG_DIR"], "server.pid")))

    def test_same_name_running_force_and_block(self):
        def handler(argv):
            if argv[:3] == ["docker", "ps", "-q"]:
                return (0, "abc123\n", "")
            if argv[:2] == ["docker", "ps"]:
                return (0, argv and "dsv41\n" or "", "")
            return None

        plan = self._tree_plan(PREPARE_ONLY="0")
        runner = FakeRunner(handler)
        rc = execute_server_plan(plan, runner=runner,
                                 out=io.StringIO(), err=io.StringIO())
        self.assertEqual(rc, 1)
        self.assertFalse(any(c[:2] == ["docker", "run"] and "serve" in c
                             for c in runner.calls))

        plan2 = self._tree_plan(PREPARE_ONLY="0", FORCE="1")
        runner2 = FakeRunner(handler)
        rc2 = execute_server_plan(plan2, runner=runner2,
                                  out=io.StringIO(), err=io.StringIO())
        self.assertEqual(rc2, 0)
        self.assertTrue(any(c[:2] == ["docker", "stop"] for c in runner2.calls))
        self.assertTrue(any(c[:3] == ["docker", "rm", "-f"]
                            for c in runner2.calls))

    def test_foreign_container_and_port_guards(self):
        def foreign_handler(argv):
            if argv[:2] == ["docker", "ps"] and "-q" not in argv:
                return (0, "other8gpu\n", "")
            if argv[:2] == ["docker", "inspect"]:
                return (0, "/dev/davinci0", "")
            return None

        plan = self._tree_plan(PREPARE_ONLY="0")
        rc = execute_server_plan(plan, runner=FakeRunner(foreign_handler),
                                 out=io.StringIO(), err=io.StringIO())
        self.assertEqual(rc, 2)

        def port_handler(argv):
            if argv[:1] == ["ss"]:
                return (0, "LISTEN 0 4096 *:8000 *:* \n", "")
            return None

        plan2 = self._tree_plan(PREPARE_ONLY="0")
        rc2 = execute_server_plan(plan2, runner=FakeRunner(port_handler),
                                  out=io.StringIO(), err=io.StringIO())
        self.assertEqual(rc2, 2)


class TestPdCliIntegration(ServerTestBase):
    def _cfg(self):
        path = os.path.join(REPO_ROOT, "pd", "cluster.env.example")
        return load_cluster_config(path, caller_env={})

    def _caller(self):
        return {"MODEL": self.model, "LOG_DIR": os.path.join(self.tmp, "logs"),
                "SRC_DIR": os.path.join(self.tmp, "tree"),
                "CACHE_DIR": os.path.join(self.tmp, "cache"), "PGO": "0"}

    def test_prefill_invocation_feeds_server_plan(self):
        cfg = self._cfg()
        cmd, child_env = build_prefill_invocation(
            REPO_ROOT, cfg, 1, self._caller(), [])
        node = cfg.get_prefill(1)
        plan = build_server_plan(REPO_ROOT, child_env, cmd[2:],
                                 command_exists=lambda name: True,
                                 meminfo_text="")
        self.assertEqual(plan.pd_role, "prefill")
        self.assertEqual(plan.env["PORT"], str(node.port))
        self.assertEqual(plan.env["PD_KV_PORT"], str(node.kv_port))
        self.assertEqual(plan.env["TP"], "2")
        self.assertEqual(plan.env["PD_ENGINE_ID"], node.engine_id)
        self.assertEqual(plan.kv_transfer_config["kv_role"], "kv_producer")
        self.assertEqual(
            plan.kv_transfer_config["kv_connector_extra_config"]
            ["pull_transfer_mode"], "batch")
        self.assertEqual(
            flag_value(plan.vllm_args, "--prefill-context-parallel-size"), "4")
        self.assertEqual(
            flag_value(plan.vllm_args, "--long-prefill-token-threshold"), "8192")
        self.assertIn("--enforce-eager", plan.vllm_args)
        env = env_dict(plan.container_spec)
        self.assertEqual(env["VLLM_ASCEND_V41_TP_SHARD_QLI"], "0")
        self.assertEqual(env["HCCL_IF_IP"], node.ip)

    def test_decode_invocation_feeds_server_plan(self):
        cfg = self._cfg()
        cmd, child_env = build_decode_invocation(
            REPO_ROOT, cfg, 1, self._caller(), [])
        node = cfg.get_decode(1)
        plan = build_server_plan(REPO_ROOT, child_env, cmd[2:],
                                 command_exists=lambda name: True,
                                 meminfo_text="")
        self.assertEqual(plan.pd_role, "decode")
        self.assertEqual(plan.env["PORT"], str(node.port))
        self.assertEqual(plan.env["PD_KV_PORT"], str(node.kv_port))
        self.assertEqual(plan.env["TP"], "8")
        self.assertEqual(plan.kv_transfer_config["kv_role"], "kv_consumer")
        self.assertEqual(flag_value(plan.vllm_args, "--num-gpu-blocks-override"),
                         "60000")
        self.assertEqual(flag_value(plan.vllm_args, "--compilation-config"),
                         COMPILATION_JSON)
        self.assertIn('"enable_static_kernel":true',
                      flag_value(plan.vllm_args, "--additional-config"))


class TestWrapperFile(unittest.TestCase):
    def test_start_server_sh_is_thin_wrapper(self):
        path = os.path.join(REPO_ROOT, "start-server.sh")
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertLessEqual(len(text.splitlines()), 20)
        self.assertIn("exec python3 -m launcher server", text)
        self.assertIn('PYTHONPATH="$HERE', text)

    def test_launcher_main_routes_server(self):
        from launcher import __main__ as launcher_main
        from unittest import mock
        err = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            with contextlib.redirect_stderr(err):
                rc = launcher_main.main(["server"])
        self.assertEqual(rc, 2)
        self.assertIn("MODEL", err.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Golden-parity unit tests for the A3 Python migration (Phase A2)."""
from __future__ import annotations

import ast
import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import launcher.a3_pd as a3
from launcher import __main__ as launcher_main
from launcher.core.docker_spec import render_docker_run
from launcher.core.soc import SOC_REGISTRY
from launcher.core.topology import ClusterPlan, InstanceSpec, KvEndpoint, ParallelConfig
from launcher.profiles.deepseek_v41 import (
    DeepSeekV41Adapter,
    build_decode_script,
    build_opp_path,
    build_prefill_script,
    kv_transfer_config,
)
from launcher.profiles.presets import PRESETS, resolve_preset

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
EXAMPLE_ENV = os.path.join(REPO_ROOT, "pd", "cluster.a3.env.example")
SOC9362 = SOC_REGISTRY["910c_9362_16die_64g"]
SOC9392 = SOC_REGISTRY["910c_9392_16die_64g"]
ADAPTER = DeepSeekV41Adapter()

P_PURE_JSON = (
    '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer",'
    '"kv_port":"30000","engine_id":"0"}'
)
P_MULTI_JSON = (
    '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":"30000",'
    '"engine_id":"0","kv_connector_extra_config":{"connectors":['
    '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000"},'
    '{"kv_connector":"AscendStoreConnector","kv_role":"kv_producer",'
    '"kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0",'
    '"use_layerwise":true}}]}}'
)
D_PURE_JSON = (
    '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer",'
    '"kv_port":"30100","engine_id":"1"}'
)
D_MULTI_JSON = (
    '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":"30100",'
    '"engine_id":"1","kv_connector_extra_config":{"connectors":['
    '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100"},'
    '{"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer",'
    '"kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"0",'
    '"use_layerwise":false}}]}}'
)
ADDL_DECODE_JSON = (
    '{"ascend_compilation_config": {"enable_npugraph_ex": false, '
    '"enable_static_kernel": true}, "enable_cpu_binding": true, '
    '"weight_nz_mode": 2, "recompute_scheduler_enable": true, '
    '"enable_fused_mc2": 0, "enable_shared_expert_dp": false, '
    '"multistream_overlap_shared_expert": true, '
    '"multistream_dsv4_dsa_overlap": false, '
    '"multistream_engram_overlap": false}'
)


def load_env(caller=None):
    return a3.load_a3_env(EXAMPLE_ENV, caller_env=caller or {})


def plan_for(topology, caller=None, soc=None):
    merged = {"A3_TOPOLOGY": topology}
    if caller:
        merged.update(caller)
    env = a3.resolve_defaults(load_env(merged))
    use_soc = soc or SOC9362
    return env, use_soc, a3.build_cluster_plan(env, use_soc)


def by_role(plan, role):
    return tuple(i for i in plan.instances if i.role == role)


def flag_value(args, flag):
    return args[args.index(flag) + 1]


class TestPython37CompatA2(unittest.TestCase):
    def test_profiles_and_a3_pd_py37_compatible(self) -> None:
        targets = [
            os.path.join(REPO_ROOT, "launcher", "a3_pd.py"),
            os.path.join(REPO_ROOT, "launcher", "profiles", "__init__.py"),
            os.path.join(REPO_ROOT, "launcher", "profiles", "base.py"),
            os.path.join(REPO_ROOT, "launcher", "profiles", "deepseek_v41.py"),
            os.path.join(REPO_ROOT, "launcher", "profiles", "presets.py"),
        ]
        for path in targets:
            self.assertTrue(os.path.isfile(path), path)
        forbidden_attrs = {"removeprefix", "removesuffix"}
        for path in targets:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
            import_lines = [
                ln for ln in source.splitlines()
                if ln.startswith(("import ", "from "))
            ]
            for ln in import_lines:
                self.assertNotIn("Protocol", ln)
            try:
                tree = ast.parse(source, filename=path, feature_version=(3, 7))
            except (TypeError, ValueError):
                tree = ast.parse(source, filename=path)
            for node in ast.walk(tree):
                cls_name = type(node).__name__
                self.assertNotIn(
                    cls_name, ("NamedExpr", "Match", "TryStar"),
                    msg="%s uses Python 3.8+ syntax node %s" % (path, cls_name),
                )
                if isinstance(node, ast.arguments):
                    self.assertEqual(
                        len(getattr(node, "posonlyargs", [])), 0,
                        msg="%s uses positional-only args (3.8+)" % path,
                    )
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr, forbidden_attrs,
                        msg="%s uses Python 3.9+ str.%s" % (path, node.attr),
                    )


class TestPresetsAndAdapterBase(unittest.TestCase):
    def test_resolve_preset_arch_fallback_and_exact_precedence(self) -> None:
        preset = resolve_preset(SOC9392, "single_node_1p1d", "prefill")
        self.assertEqual((preset.dp, preset.tp, preset.pcp), (1, 4, 2))
        self.assertEqual(preset.long_prefill_threshold, "4096")
        custom = PRESETS[("a3", "dp2_tp8_ep16", "decode")]
        with mock.patch.dict(
            PRESETS, {("910c_9392_16die_64g", "dp2_tp8_ep16", "decode"): custom}
        ):
            resolved = resolve_preset(SOC9392, "dp2_tp8_ep16", "decode")
        self.assertIs(resolved, custom)
        with self.assertRaises(ValueError):
            resolve_preset(SOC9362, "nope", "decode")

    def test_build_opp_path_ordering(self) -> None:
        self.assertEqual(
            build_opp_path(False, {}),
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer",
        )
        env = {"CUSTOM_OPP_QLI_V2": "/opt/qli", "CUSTOM_OPP_INT8KV": "/opt/int8"}
        self.assertEqual(
            build_opp_path(True, env),
            "/workspace/custom_opp_qli_v2/vendors/custom_transformer:"
            "/workspace/custom_opp_int8kv/vendors/custom_transformer:"
            "/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer",
        )
        self.assertNotIn("qli", build_opp_path(False, env))

    def test_kv_transfer_config_literals(self) -> None:
        self.assertEqual(kv_transfer_config("prefill", 30000, "0", False), P_PURE_JSON)
        self.assertEqual(kv_transfer_config("prefill", 30000, "0", True), P_MULTI_JSON)
        self.assertEqual(kv_transfer_config("decode", 30100, "1", False), D_PURE_JSON)
        self.assertEqual(kv_transfer_config("decode", 30100, "1", True), D_MULTI_JSON)

    def test_base_stack_and_adapter_validation(self) -> None:
        env = load_env()
        stack = ADAPTER.resolve_base_stack(SOC9362, env)
        self.assertEqual(stack.image, env["IMAGE"])
        self.assertEqual(stack.src_dir, env["SRC_DIR"])
        self.assertEqual(stack.series_file, "series.a3.conf")
        _e, _s, plan = plan_for("dp2_tp8_ep16")
        no_kv = InstanceSpec(
            name="x", role="prefill", host_ip="10.0.0.11", container_name="x",
            devices=tuple(range(8)), ports=(7100,),
            parallel=ParallelConfig(dp=1, tp=8), kv=None,
        )
        with self.assertRaises(ValueError):
            ADAPTER.validate(no_kv, SOC9362, env)
        with self.assertRaises(ValueError):
            ADAPTER.validate(plan.instances[0], SOC9362, {"IMAGE": "i"})
        extra_env = ADAPTER.build_extra_env(plan.instances[0], SOC9362, env)
        self.assertEqual(extra_env["HCCL_OP_EXPANSION_MODE"], "AIV")
        self.assertEqual(extra_env["DSV41_OPT_MHC"], "0")
        self.assertTrue(extra_env["ASCEND_CUSTOM_OPP_PATH"].endswith("custom_transformer"))


class TestA3Plans(unittest.TestCase):
    def test_example_env_all_topologies_plan_cleanly(self) -> None:
        for topo in ("dp2_tp8_ep16", "2x_tp8_ep8", "single_node_1p1d"):
            _env, _soc, plan = plan_for(topo)
            self.assertEqual(plan.topology_name, topo)
            self.assertIsNotNone(plan.proxy)

    def test_dp2_plan_exact(self) -> None:
        _env, _soc, plan = plan_for("dp2_tp8_ep16")
        (prefill,) = by_role(plan, "prefill")
        (decode,) = by_role(plan, "decode")
        self.assertEqual(prefill.devices, tuple(range(16)))
        self.assertEqual(prefill.ports, (7100, 7101, 7102, 7103))
        self.assertEqual(
            (prefill.parallel.dp, prefill.parallel.tp, prefill.parallel.pcp), (4, 1, 4)
        )
        self.assertEqual((prefill.kv.kv_port, prefill.kv.engine_id), (30000, "0"))
        self.assertEqual(prefill.container_name, "dsv41-a3-p")
        self.assertEqual(decode.devices, tuple(range(16)))
        self.assertEqual(decode.ports, (7100, 7101))
        self.assertEqual(
            (decode.parallel.dp, decode.parallel.tp, decode.parallel.pcp), (2, 8, 1)
        )
        self.assertEqual((decode.kv.kv_port, decode.kv.engine_id), (30100, "1"))
        self.assertEqual(decode.container_name, "dsv41-a3-d")
        self.assertEqual(
            plan.proxy.prefill_endpoints,
            ("10.0.0.11:7100", "10.0.0.11:7101", "10.0.0.11:7102", "10.0.0.11:7103"),
        )
        self.assertEqual(
            plan.proxy.decode_endpoints, ("10.0.0.12:7100", "10.0.0.12:7101")
        )
        self.assertEqual((plan.proxy.port, plan.proxy.workers), (8000, 4))

    def test_2x_plan_exact(self) -> None:
        _env, _soc, plan = plan_for("2x_tp8_ep8")
        d0, d1 = by_role(plan, "decode")
        self.assertEqual((d0.devices, d0.ports, d0.kv.kv_port, d0.kv.engine_id),
                         (tuple(range(8)), (7100,), 30100, "1"))
        self.assertEqual((d1.devices, d1.ports, d1.kv.kv_port, d1.kv.engine_id),
                         (tuple(range(8, 16)), (7101,), 30101, "2"))
        self.assertEqual(d0.container_name, d1.container_name)
        self.assertEqual((d0.parallel.dp, d0.parallel.tp), (1, 8))
        self.assertFalse(d0.kv.kv_offload)

    def test_single_node_plan_and_port_shift(self) -> None:
        # Single-node deployments set P_IP=D_IP (per cluster.a3.env.example notes).
        env, _soc, plan = plan_for("single_node_1p1d", {"D_IP": "10.0.0.11"})
        self.assertEqual(env["D_PORT_BASE"], "7102")  # auto-shifted from equal bases
        (prefill,) = by_role(plan, "prefill")
        (decode,) = by_role(plan, "decode")
        self.assertEqual((prefill.devices, prefill.ports), (tuple(range(8)), (7100,)))
        self.assertEqual(
            (prefill.parallel.dp, prefill.parallel.tp, prefill.parallel.pcp), (1, 4, 2)
        )
        self.assertEqual((decode.devices, decode.ports), (tuple(range(8, 16)), (7102,)))
        self.assertEqual(prefill.host_ip, decode.host_ip)
        self.assertEqual(plan.proxy.decode_endpoints, ("10.0.0.11:7102",))
        # Explicit distinct D base: no shift.
        env2, _s2, plan2 = plan_for("single_node_1p1d", {"D_PORT_BASE": "7200"})
        self.assertEqual(env2["D_PORT_BASE"], "7200")
        self.assertEqual(by_role(plan2, "decode")[0].ports, (7200,))

    def test_caller_overrides_topology_and_soc(self) -> None:
        env = a3.resolve_defaults(load_env({"A3_TOPOLOGY": "2x_tp8_ep8"}))
        self.assertEqual(env["A3_TOPOLOGY"], "2x_tp8_ep8")
        plan = a3.build_cluster_plan(load_env({"SOC_ID": "910c_9392_16die_64g"}), None)
        self.assertEqual(plan.soc.soc_id, "910c_9392_16die_64g")
        self.assertEqual(plan.topology_name, "dp2_tp8_ep16")


class TestA3SpecsAndScripts(unittest.TestCase):
    def test_prefill_spec_dp2_mounts_devices_command(self) -> None:
        env, soc, plan = plan_for("dp2_tp8_ep16")
        spec = a3.build_prefill_spec(env, soc, plan)
        self.assertEqual(spec.name, "dsv41-a3-p")
        self.assertTrue(spec.privileged)
        self.assertEqual((spec.network, spec.ipc), ("host", "host"))
        self.assertTrue(spec.detach)
        self.assertEqual(len(spec.devices), 19)
        self.assertEqual(spec.devices[0], "/dev/davinci0")
        self.assertEqual(spec.devices[-1], "/dev/hisi_hdc")
        self.assertEqual(spec.command, ("bash", env["RUNTIME_ROOT"] + "/run_prefill_a3.sh"))
        mounts = [(m.host_path, m.container_path, m.mode) for m in spec.mounts]
        self.assertEqual(mounts[0], ("/usr/local/dcmi", "/usr/local/dcmi", ""))
        self.assertIn(("/usr/local/bin/npu-smi", "/usr/local/bin/npu-smi", ""), mounts)
        model = env["MODEL"]
        self.assertIn((model, model, "ro"), mounts)
        self.assertIn((env["RUNTIME_ROOT"], env["RUNTIME_ROOT"], "rw"), mounts)
        src = env["SRC_DIR"]
        self.assertIn((src + "/vllm", "/vllm-workspace/vllm", "ro"), mounts)
        self.assertIn((src + "/vllm-ascend", "/vllm-workspace/vllm-ascend", "ro"), mounts)
        self.assertEqual(spec.env, ())  # exports live in the inner script (shell parity)

    def test_decode_spec_kernels_mount_conditional(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kernels = os.path.join(tmp, "kernels")
            os.makedirs(kernels)
            env, soc, plan = plan_for("dp2_tp8_ep16", {"A3_KERNELS_DIR": kernels})
            spec = a3.build_decode_spec(env, soc, plan)
            self.assertIn((kernels, kernels, "ro"),
                          [(m.host_path, m.container_path, m.mode) for m in spec.mounts])
            self.assertEqual(spec.command, ("bash", env["RUNTIME_ROOT"] + "/run_decode_a3.sh"))
            env2, soc2, plan2 = plan_for(
                "dp2_tp8_ep16", {"A3_KERNELS_DIR": os.path.join(tmp, "absent")}
            )
            spec2 = a3.build_decode_spec(env2, soc2, plan2)
            self.assertNotIn(
                os.path.join(tmp, "absent"),
                [m.host_path for m in spec2.mounts],
            )

    def test_custom_opp_mounts_prefill_vs_decode(self) -> None:
        caller = {"CUSTOM_OPP_INT8KV": "/opt/int8", "CUSTOM_OPP_QLI_V2": "/opt/qli"}
        env, soc, plan = plan_for("dp2_tp8_ep16", caller)
        p_spec = a3.build_prefill_spec(env, soc, plan)
        d_spec = a3.build_decode_spec(env, soc, plan)
        p_mounts = [(m.host_path, m.container_path) for m in p_spec.mounts]
        d_mounts = [(m.host_path, m.container_path) for m in d_spec.mounts]
        self.assertIn(("/opt/int8", "/workspace/custom_opp_int8kv"), p_mounts)
        self.assertNotIn(("/opt/qli", "/workspace/custom_opp_qli_v2"), p_mounts)
        self.assertIn(("/opt/qli", "/workspace/custom_opp_qli_v2"), d_mounts)
        (prefill,) = by_role(plan, "prefill")
        p_script = build_prefill_script(prefill, soc, env, ADAPTER)
        self.assertNotIn("custom_opp_qli_v2", p_script)
        (decode,) = by_role(plan, "decode")
        d_script = build_decode_script((decode,), soc, env, ADAPTER)
        self.assertLess(d_script.index("custom_opp_qli_v2"), d_script.index("custom_opp_int8kv"))
        self.assertLess(
            d_script.index("custom_opp_int8kv"),
            d_script.index("_cann_ops_custom"),
        )

    def test_kv_offload_multi_connector_and_mount(self) -> None:
        caller = {"P_KV_OFFLOAD": "1", "D_KV_OFFLOAD": "1"}
        env, soc, plan = plan_for("dp2_tp8_ep16", caller)
        (prefill,) = by_role(plan, "prefill")
        (decode,) = by_role(plan, "decode")
        self.assertTrue(prefill.kv.kv_offload)
        self.assertTrue(decode.kv.kv_offload)
        p_script = build_prefill_script(prefill, soc, env, ADAPTER)
        self.assertIn(P_MULTI_JSON, p_script)
        self.assertIn("export MMC_LOCAL_CONFIG_PATH=/data/config/mmc-local.conf", p_script)
        self.assertIn("memcache_hybrid/lib", p_script)
        d_script = build_decode_script((decode,), soc, env, ADAPTER)
        self.assertIn(D_MULTI_JSON, d_script)
        p_spec = a3.build_prefill_spec(env, soc, plan)
        self.assertIn(("/data/config", "/data/config", "ro"),
                      [(m.host_path, m.container_path, m.mode) for m in p_spec.mounts])
        # Pure (offload off) defaults.
        env2, soc2, plan2 = plan_for("dp2_tp8_ep16")
        p2 = build_prefill_script(by_role(plan2, "prefill")[0], soc2, env2, ADAPTER)
        d2 = build_decode_script(by_role(plan2, "decode"), soc2, env2, ADAPTER)
        self.assertIn(P_PURE_JSON, p2)
        self.assertIn(D_PURE_JSON, d2)
        self.assertNotIn("MultiConnector", p2)

    def test_mmc_startup_script_wrap(self) -> None:
        caller = {
            "P_KV_OFFLOAD": "1",
            "MMC_STARTUP_SCRIPT": "/opt/mmc/start.sh",
        }
        env, soc, plan = plan_for("dp2_tp8_ep16", caller)
        spec = a3.build_prefill_spec(env, soc, plan)
        self.assertEqual(spec.command[0], "bash")
        self.assertEqual(spec.command[1], "-c")
        self.assertIn("sh '/opt/mmc/start.sh' > /dev/null 2>&1 & exec bash '", spec.command[2])
        self.assertIn(("/opt/mmc", "/opt/mmc", "ro"),
                      [(m.host_path, m.container_path, m.mode) for m in spec.mounts])

    def test_prefill16_serve_args_rank2(self) -> None:
        env, soc, plan = plan_for("dp2_tp8_ep16")
        (prefill,) = by_role(plan, "prefill")
        args = ADAPTER.build_rank_args(prefill, soc, env, rank=2)
        self.assertEqual(args[:2], ["vllm", "serve"])
        self.assertEqual(flag_value(args, "--port"), "7102")
        self.assertEqual(flag_value(args, "--data-parallel-size"), "4")
        self.assertEqual(flag_value(args, "--data-parallel-rank"), "2")
        self.assertEqual(flag_value(args, "--data-parallel-rpc-port"), "12321")
        self.assertEqual(flag_value(args, "--tensor-parallel-size"), "1")
        self.assertEqual(flag_value(args, "--prefill-context-parallel-size"), "4")
        self.assertEqual(flag_value(args, "--gpu-memory-utilization"), env["P_GPU_UTIL"])
        self.assertEqual(flag_value(args, "--max-num-batched-tokens"), "16384")
        self.assertEqual(
            flag_value(args, "--engram-config"),
            '{"cpu_offload": true, "dp_shared_memory": true}',
        )
        self.assertIn('"enable_fused_mc2": 3', flag_value(args, "--additional-config"))
        self.assertNotIn("--long-prefill-token-threshold", args)
        self.assertNotIn("--async-scheduling", args)
        script = build_prefill_script(prefill, soc, env, ADAPTER)
        self.assertIn("export DSV41_OPT_MHC=0", script)
        self.assertIn("export DSV41_OPT_EP8_FORCE_ALLGATHER=0", script)
        self.assertIn("sleep 3", script)
        self.assertIn("wait", script)

    def test_prefill8_single_serve_args(self) -> None:
        env, soc, plan = plan_for("single_node_1p1d")
        (prefill,) = by_role(plan, "prefill")
        args = ADAPTER.build_vllm_args(prefill, soc, env)
        self.assertEqual(flag_value(args, "--tensor-parallel-size"), "4")
        self.assertEqual(flag_value(args, "--prefill-context-parallel-size"), "2")
        self.assertEqual(flag_value(args, "--port"), "7100")
        # Example env sets P_MAX_NUM_BATCHED_TOKENS/P_GPU_UTIL: env wins (shell parity).
        self.assertEqual(
            flag_value(args, "--max-num-batched-tokens"),
            env["P_MAX_NUM_BATCHED_TOKENS"],
        )
        self.assertEqual(flag_value(args, "--long-prefill-token-threshold"), "4096")
        self.assertEqual(
            flag_value(args, "--gpu-memory-utilization"), env["P_GPU_UTIL"]
        )
        # Without those env keys the single-node preset defaults apply.
        env2 = dict(env)
        del env2["P_MAX_NUM_BATCHED_TOKENS"]
        del env2["P_GPU_UTIL"]
        args2 = ADAPTER.build_vllm_args(prefill, soc, env2)
        self.assertEqual(flag_value(args2, "--max-num-batched-tokens"), "8192")
        self.assertEqual(flag_value(args2, "--gpu-memory-utilization"), "0.91")
        addl = flag_value(args, "--additional-config")
        self.assertIn('"enable_fused_mc2": 3', addl)
        self.assertIn('"enable_shared_expert_dp": true', addl)
        self.assertEqual(flag_value(args, "--engram-config"), '{"cpu_offload": true}')
        script = build_prefill_script(prefill, soc, env, ADAPTER)
        self.assertIn("exec vllm serve", script)

    def test_decode_dp2_serve_args_and_toggles(self) -> None:
        env, soc, plan = plan_for("dp2_tp8_ep16")
        (decode,) = by_role(plan, "decode")
        args = ADAPTER.build_rank_args(decode, soc, env, rank=1)
        self.assertEqual(flag_value(args, "--port"), "7101")
        self.assertEqual(flag_value(args, "--data-parallel-size"), "2")
        self.assertEqual(flag_value(args, "--data-parallel-rank"), "1")
        self.assertEqual(flag_value(args, "--tensor-parallel-size"), "8")
        self.assertIn("--async-scheduling", args)
        self.assertIn("--no-enable-prefix-caching", args)
        self.assertIn("--no-swa-bounded-replay", args)
        self.assertGreater(
            args.index("--speculative-config"), args.index("--quantization")
        )
        self.assertEqual(flag_value(args, "--additional-config"), ADDL_DECODE_JSON)
        self.assertEqual(
            flag_value(args, "--compilation-config"),
            '{"cudagraph_mode": "FULL_DECODE_ONLY", '
            '"cudagraph_capture_sizes": [6, 12, 24, 48, 96, 192]}',
        )
        self.assertEqual(flag_value(args, "--gpu-memory-utilization"), "0.95")
        script = build_decode_script((decode,), soc, env, ADAPTER)
        self.assertIn("export DSV41_OPT_MHC_FUSE_DQ=0", script)
        self.assertIn("export DSV41_OPT_MOE_W4A8_A3_MAX_M=384", script)
        self.assertIn("dsv41_a3_ep16_markers.log", script)
        self.assertIn("export VLLM_ASCEND_V41_TRITON_SLOT_MAPPING=1", script)
        # Env toggle override flows through.
        env2, soc2, plan2 = plan_for("dp2_tp8_ep16", {"DSV41_OPT_MHC": "0"})
        script2 = build_decode_script(by_role(plan2, "decode"), soc2, env2, ADAPTER)
        self.assertIn("export DSV41_OPT_MHC=0", script2)

    def test_decode_ep8_serve_args_and_script(self) -> None:
        env, soc, plan = plan_for("2x_tp8_ep8")
        d0, d1 = by_role(plan, "decode")
        args1 = ADAPTER.build_vllm_args(d1, soc, env)
        self.assertNotIn("--data-parallel-size", args1)
        self.assertEqual(flag_value(args1, "--port"), "7101")
        self.assertEqual(flag_value(args1, "--tensor-parallel-size"), "8")
        self.assertIn('"engine_id":"2"', flag_value(args1, "--kv-transfer-config"))
        self.assertIn('"kv_port":"30101"', flag_value(args1, "--kv-transfer-config"))
        script = build_decode_script((d0, d1), soc, env, ADAPTER)
        self.assertIn("export DSV41_OPT_MHC_FUSE_DQ=1", script)
        self.assertIn("export DSV41_OPT_EP8_FORCE_ALLGATHER=1", script)
        self.assertIn("export DSV41_OPT_EP8_SO=", script)
        self.assertIn("export DSV41_OPT_MOE_W4A8_A3=0", script)
        self.assertIn("dsv41_a3_ep8_markers.log", script)
        self.assertIn("sleep 5", script)
        self.assertIn('DEVS="8,9,10,11,12,13,14,15"', script)
        self.assertIn('ENG_ID="2"', script)
        # Single-node EP8 script: baked topology + one instance.
        env_s, soc_s, plan_s = plan_for("single_node_1p1d")
        script_s = build_decode_script(by_role(plan_s, "decode"), soc_s, env_s, ADAPTER)
        self.assertIn('if [ "single_node_1p1d" = "single_node_1p1d" ]', script_s)
        self.assertIn("for inst in 0;", script_s)

    def test_proxy_spec_all_topologies(self) -> None:
        env, soc, plan = plan_for("dp2_tp8_ep16")
        spec = a3.build_proxy_spec(env, soc, plan, extra_args=("--extra", "x"))
        self.assertEqual(spec.entrypoint, "python3")
        self.assertEqual(spec.ipc, "")
        self.assertFalse(spec.privileged)
        self.assertEqual(spec.command[0], a3.PROXY_SCRIPT_PATH if hasattr(a3, "PROXY_SCRIPT_PATH") else spec.command[0])
        idx = spec.command.index("--prefiller-hosts")
        self.assertEqual(
            spec.command[idx:idx + 5],
            ("--prefiller-hosts", "10.0.0.11", "10.0.0.11", "10.0.0.11", "10.0.0.11"),
        )
        tail = spec.command[-2:]
        self.assertEqual(tail, ("--extra", "x"))
        argv = render_docker_run(spec)
        self.assertIn("--security-opt", argv)
        self.assertIn("seccomp=unconfined", argv)
        self.assertIn("--restart", argv)
        self.assertEqual(
            [(m.host_path, m.container_path, m.mode) for m in spec.mounts][0],
            (env["RUNTIME_ROOT"] + "/dsv41-a3-proxy", "/workspace/logs", "rw"),
        )
        env_s, soc_s, plan_s = plan_for("single_node_1p1d")
        spec_s = a3.build_proxy_spec(env_s, soc_s, plan_s)
        self.assertEqual(
            spec_s.command[spec_s.command.index("--decoder-ports") + 1], "7102"
        )
        self.assertEqual(
            spec_s.command[spec_s.command.index("--prefiller-ports") + 1], "7100"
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


def _idle_smi():
    lines = []
    for die in range(2):
        lines.append("| %d Ascend910 | OK | 158.9 40 0 / 0 |" % die)
        lines.append("| %d 0 | 0000:9D:00.0 | 0 0 / 0 100/ 65536 |" % die)
    return "\n".join(lines)


class TestA3Main(unittest.TestCase):
    def test_no_args_and_missing_env_and_unknown_action(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = a3.main([], repo_root=REPO_ROOT, caller_env={})
        self.assertEqual(rc, 2)
        self.assertIn("Usage:", err.getvalue())

        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            rc2 = a3.main(
                ["p"], repo_root=REPO_ROOT,
                caller_env={"CLUSTER_ENV": "/nonexistent/cluster.a3.env"},
                runner=RecordingRunner(),
            )
        self.assertEqual(rc2, 2)
        self.assertIn("FATAL: missing", err2.getvalue())

        err3 = io.StringIO()
        with contextlib.redirect_stderr(err3):
            rc3 = a3.main(
                ["bogus"], repo_root=REPO_ROOT,
                caller_env={"CLUSTER_ENV": EXAMPLE_ENV},
                runner=RecordingRunner(),
            )
        self.assertEqual(rc3, 2)
        self.assertIn("unknown action 'bogus'", err3.getvalue())

        err4 = io.StringIO()
        with contextlib.redirect_stderr(err4):
            rc4 = a3.main(
                ["p"], repo_root=REPO_ROOT,
                caller_env={"CLUSTER_ENV": EXAMPLE_ENV, "A3_TOPOLOGY": "bogus"},
                runner=RecordingRunner(),
            )
        self.assertEqual(rc4, 2)
        self.assertIn("unknown A3_TOPOLOGY", err4.getvalue())

    def test_dry_run_prints_and_never_calls_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime_root = os.path.join(tmp, "runtime")
            runner = RecordingRunner()
            out = io.StringIO()
            caller = {
                "CLUSTER_ENV": EXAMPLE_ENV,
                "DRY_RUN": "1",
                "RUNTIME_ROOT": runtime_root,
            }
            with contextlib.redirect_stdout(out):
                rc = a3.main(["p"], repo_root=REPO_ROOT, caller_env=caller, runner=runner)
            self.assertEqual(rc, 0)
            self.assertEqual(runner.calls, [])
            text = out.getvalue()
            self.assertTrue(text.startswith("DRY_RUN: docker run"), text[:120])
            self.assertIn("--name dsv41-a3-p", text)
            self.assertFalse(os.path.exists(os.path.join(runtime_root, "run_prefill_a3.sh")))

    def test_prefill_non_dry_writes_script_and_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime_root = os.path.join(tmp, "runtime")
            caller = {
                "CLUSTER_ENV": EXAMPLE_ENV,
                "RUNTIME_ROOT": runtime_root,
            }
            runner = RecordingRunner()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = a3.main(
                    ["prefill"], repo_root=REPO_ROOT, caller_env=caller, runner=runner
                )
            self.assertEqual(rc, 0)
            script_path = os.path.join(runtime_root, "run_prefill_a3.sh")
            self.assertTrue(os.path.isfile(script_path))
            with open(script_path, "r", encoding="utf-8") as fh:
                content = fh.read()
            self.assertIn(P_PURE_JSON, content)
            self.assertEqual(runner.calls[0], ["docker", "rm", "-f", "dsv41-a3-p"])
            self.assertEqual(runner.calls[1][:3], ["docker", "run", "-d"])
            self.assertIn("Prefill started", out.getvalue())

    def test_prepare_delegates_and_build_kernels_dry(self) -> None:
        # Phase C: prepare routes through launcher.prepare (pure Python),
        # not `bash scripts/prepare-a3-tree.sh`.  DRY_RUN makes zero
        # runner calls and zero filesystem mutations (kernels dir is
        # only created on a real build now, unlike the shell era).
        with tempfile.TemporaryDirectory() as tmp:
            kernels = os.path.join(tmp, "kernels_out")
            runner = RecordingRunner()
            out = io.StringIO()
            caller = {
                "CLUSTER_ENV": EXAMPLE_ENV,
                "BUILD_KERNELS": "1",
                "DRY_RUN": "1",
                "A3_KERNELS_DIR": kernels,
                "SRC_DIR": os.path.join(tmp, "tree"),
            }
            with contextlib.redirect_stdout(out):
                rc = a3.main(
                    ["prepare", "--force"], repo_root=REPO_ROOT,
                    caller_env=caller, runner=runner,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(runner.calls, [])  # DRY_RUN: zero runner calls
            text = out.getvalue()
            self.assertIn("Building all 8 A3 Decode AscendC kernels", text)
            self.assertIn("DRY_RUN: docker run", text)
            self.assertIn("/workspace/kernels_src/build.sh", text)
            self.assertIn("--entrypoint tar", text)
            self.assertFalse(os.path.exists(kernels))
            self.assertFalse(os.path.exists(caller["SRC_DIR"]))

        with tempfile.TemporaryDirectory() as tmp:
            failing = RecordingRunner(handler=lambda argv: (1, "", "boom"))
            err = io.StringIO()
            with contextlib.redirect_stdout(err):
                rc2 = a3.main(
                    ["prepare"], repo_root=REPO_ROOT,
                    caller_env={
                        "CLUSTER_ENV": EXAMPLE_ENV,
                        "SRC_DIR": os.path.join(tmp, "tree"),
                    },
                    runner=failing,
                )
            self.assertEqual(rc2, 1)
            self.assertGreaterEqual(len(failing.calls), 1)
            self.assertNotEqual(failing.calls[0][0], "bash")

    def test_status_and_stop_with_fake_runner(self) -> None:
        def handler(argv):
            if argv[:2] == ["docker", "ps"] and "table" in argv[-1]:
                return (0, "NAMES\ndsv41-a3-p Up\nother Up\n", "")
            if argv[:2] == ["docker", "ps"]:
                return (0, "dsv41-a3-p\ndsv41-a3-proxy\n", "")
            if argv[:2] == ["docker", "rm"]:
                return (0, "", "")
            if argv == ["npu-smi", "info"]:
                return (0, _idle_smi(), "")
            return (0, "", "")

        runner = RecordingRunner(handler=handler)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = a3.main(
                ["status"], repo_root=REPO_ROOT,
                caller_env={"CLUSTER_ENV": EXAMPLE_ENV}, runner=runner,
            )
        self.assertEqual(rc, 0)
        self.assertIn("dsv41-a3-p", out.getvalue())
        self.assertNotIn("other Up", out.getvalue())

        runner2 = RecordingRunner(handler=handler)
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc2 = a3.main(
                ["stop"], repo_root=REPO_ROOT,
                caller_env={"CLUSTER_ENV": EXAMPLE_ENV}, runner=runner2,
                sleep=lambda s: None,
            )
        self.assertEqual(rc2, 0)
        rm_calls = [c for c in runner2.calls if c[:2] == ["docker", "rm"]]
        self.assertEqual(
            rm_calls,
            [["docker", "rm", "-f", "dsv41-a3-p"], ["docker", "rm", "-f", "dsv41-a3-proxy"]],
        )
        self.assertIn("drained cleanly", out2.getvalue())

    def test_launcher_main_routes_a3_subcommand(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = launcher_main.main(["a3"])
        self.assertEqual(rc, 2)
        self.assertIn("Usage:", err.getvalue())


if __name__ == "__main__":
    unittest.main()

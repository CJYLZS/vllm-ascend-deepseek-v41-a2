"""Unit tests for launcher.core foundation (pure stdlib, Python 3.7+)."""
from __future__ import annotations

import ast
import os
import subprocess
import unittest
from unittest import mock

import launcher.core as core
from launcher.core import runtime as core_runtime
from launcher.core.docker_spec import (
    ContainerSpec,
    VolumeMount,
    build_davinci_devices,
    format_shell_command,
    render_docker_run,
)
from launcher.core.soc import (
    SOC_REGISTRY,
    detect_soc,
    lookup_soc_profile,
    parse_npu_smi_board,
    parse_npu_smi_info,
)
from launcher.core.topology import (
    ClusterPlan,
    InstanceSpec,
    KvEndpoint,
    ParallelConfig,
    ProxySpec,
    TopologyError,
    validate_cluster_plan,
)

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
CORE_DIR = os.path.join(REPO_ROOT, "launcher", "core")


def _a3_info_text(used_mb=60494, capacity_mb=65536, dies=16):
    lines = [
        "+-------------------+---------------+--------------------------------------------------+",
        "| NPU  Chip         | Health        | Power(W)  Temp(C)   Hugepages-Usage(page)          |",
        "+-------------------+---------------+--------------------------------------------------+",
    ]
    for die in range(dies):
        lines.append(
            "| %d     Ascend910           | OK            | 158.9                40                      0    / 0                |"
            % die
        )
        lines.append(
            "| %d     %d                   | 0000:9D:00.0  | 0                    0    / 0                %d/ %d            |"
            % (die, die, used_mb, capacity_mb)
        )
    lines.append(
        "+-------------------+---------------+--------------------------------------------------+"
    )
    return "\n".join(lines) + "\n"


def _a2_info_text(chip="910B3", used_mb=1234, capacity_mb=65536, chips=8):
    lines = [
        "+-------------------+---------------+--------------------------------------------------+",
        "| NPU  Chip         | Health        | Power(W)  Temp(C)   Hugepages-Usage(page)          |",
        "+-------------------+---------------+--------------------------------------------------+",
    ]
    for npu in range(chips):
        lines.append(
            "| %d     %s           | OK            | 158.9                40                      0    / 0                |"
            % (npu, chip)
        )
        lines.append(
            "| %d     0                   | 0000:9D:00.0  | 0                    0    / 0                %d/ %d            |"
            % (npu, used_mb, capacity_mb)
        )
    lines.append(
        "+-------------------+---------------+--------------------------------------------------+"
    )
    return "\n".join(lines) + "\n"


A3_INFO = _a3_info_text()
A3_BOARD_COLON = """\
NPU Name                    : 9362
Chip Name                   : Ascend910
Chip Version                : V2
Board ID                    : 0x00001234
PCIe Bus Info               : 0000:9D:00.0
"""
A3_BOARD_TABLE_9392 = """\
+-------------------+---------------+
| NPU Name          | 9392          |
| Chip Name         | Ascend910     |
| Chip Version      | V2            |
| Board ID          | 0x00005678    |
+-------------------+---------------+
"""
A2_B3_INFO = _a2_info_text(chip="910B3", used_mb=1234, capacity_mb=65536)
A2_B4_32_INFO = _a2_info_text(chip="910B4", used_mb=2345, capacity_mb=32768)
A2_B4_64_INFO = _a2_info_text(chip="910B4", used_mb=2345, capacity_mb=65536)


class TestPython37CompatCore(unittest.TestCase):
    def test_core_files_py37_compatible(self) -> None:
        py_files = [
            os.path.join(CORE_DIR, fn)
            for fn in sorted(os.listdir(CORE_DIR))
            if fn.endswith(".py")
        ]
        self.assertGreaterEqual(len(py_files), 5)
        for expected in ("__init__.py", "soc.py", "topology.py", "docker_spec.py", "runtime.py"):
            self.assertIn(os.path.join(CORE_DIR, expected), py_files)

        forbidden_attrs = {"removeprefix", "removesuffix"}
        for path in py_files:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
            try:
                tree = ast.parse(source, filename=path, feature_version=(3, 7))
            except (TypeError, ValueError):
                tree = ast.parse(source, filename=path)
            for node in ast.walk(tree):
                cls_name = type(node).__name__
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


class TestSocRegistryAndParsing(unittest.TestCase):
    def test_registry_contains_required_profiles(self) -> None:
        for soc_id in (
            "910b2_64g",
            "910b3_64g",
            "910b4_32g",
            "910b4_64g",
            "910c_9362_16die_64g",
            "910c_9392_16die_64g",
        ):
            self.assertIn(soc_id, SOC_REGISTRY)
        a3 = SOC_REGISTRY["910c_9362_16die_64g"]
        self.assertEqual(a3.arch_family, "a3")
        self.assertEqual(a3.npu_name, "9362")
        self.assertEqual(a3.dies_per_node, 16)
        self.assertEqual(a3.hbm_gb_per_die, 64)
        self.assertTrue(a3.supports_mc2)
        self.assertTrue(a3.supports_pcp)
        b4_32 = SOC_REGISTRY["910b4_32g"]
        self.assertEqual(b4_32.arch_family, "a2")
        self.assertEqual(b4_32.npu_name, "910B4")
        self.assertEqual(b4_32.dies_per_node, 8)
        self.assertEqual(b4_32.hbm_gb_per_die, 32)
        for profile in SOC_REGISTRY.values():
            mounts = dict(profile.default_driver_mounts)
            self.assertIn("/usr/local/dcmi", mounts)
            self.assertIn("/usr/local/bin/npu-smi", mounts)
            self.assertIn(("HCCL_OP_EXPANSION_MODE", "AIV"), profile.default_hccl_env)

    def test_soc_profile_is_frozen(self) -> None:
        profile = SOC_REGISTRY["910b3_64g"]
        with self.assertRaises(AttributeError):
            profile.dies_per_node = 99

    def test_parse_a3_info(self) -> None:
        info = parse_npu_smi_info(A3_INFO)
        self.assertEqual(info.die_count, 16)
        self.assertEqual(info.hbm_capacity_mb, (65536,) * 16)
        self.assertEqual(info.hbm_used_mb, (60494,) * 16)
        self.assertEqual(info.chip_names, ("Ascend910",))
        self.assertEqual(info.max_hbm_used_mb, 60494)

    def test_parse_a2_info_variants(self) -> None:
        b3 = parse_npu_smi_info(A2_B3_INFO)
        self.assertEqual(b3.die_count, 8)
        self.assertEqual(b3.hbm_capacity_mb, (65536,) * 8)
        self.assertEqual(b3.chip_names, ("910B3",))
        self.assertEqual(b3.max_hbm_used_mb, 1234)
        b4 = parse_npu_smi_info(A2_B4_32_INFO)
        self.assertEqual(b4.die_count, 8)
        self.assertEqual(b4.hbm_capacity_mb, (32768,) * 8)
        self.assertEqual(b4.chip_names, ("910B4",))
        self.assertEqual(b4.max_hbm_used_mb, 2345)
        empty = parse_npu_smi_info("")
        self.assertEqual(empty.die_count, 0)
        self.assertEqual(empty.max_hbm_used_mb, 0)
        self.assertEqual(empty.chip_names, ())

    def test_parse_board_colon_and_table_forms(self) -> None:
        board = parse_npu_smi_board(A3_BOARD_COLON)
        self.assertEqual(board.npu_name, "9362")
        self.assertEqual(board.chip_name, "Ascend910")
        self.assertEqual(board.chip_version, "V2")
        self.assertEqual(board.board_id, "0x00001234")
        table = parse_npu_smi_board(A3_BOARD_TABLE_9392)
        self.assertEqual(table.npu_name, "9392")
        self.assertEqual(table.chip_name, "Ascend910")
        self.assertEqual(table.chip_version, "V2")
        self.assertEqual(table.board_id, "0x00005678")
        missing = parse_npu_smi_board("nothing relevant here\n")
        self.assertEqual(missing.npu_name, "")
        self.assertEqual(missing.chip_name, "")

    def test_lookup_override_and_aliases(self) -> None:
        self.assertEqual(lookup_soc_profile("910c_9362_16die_64g").soc_id, "910c_9362_16die_64g")
        self.assertEqual(lookup_soc_profile("a3").soc_id, "910c_9362_16die_64g")
        self.assertEqual(lookup_soc_profile("9362").soc_id, "910c_9362_16die_64g")
        self.assertEqual(lookup_soc_profile("9392").soc_id, "910c_9392_16die_64g")
        self.assertEqual(lookup_soc_profile("910C").soc_id, "910c_9362_16die_64g")
        self.assertEqual(lookup_soc_profile("a2").soc_id, "910b3_64g")
        self.assertEqual(lookup_soc_profile("910B3").soc_id, "910b3_64g")
        self.assertEqual(lookup_soc_profile("910b3").soc_id, "910b3_64g")
        self.assertEqual(lookup_soc_profile("910b4").soc_id, "910b4_32g")
        self.assertEqual(lookup_soc_profile(" 910B4-64G ").soc_id, "910b4_64g")

    def test_unknown_soc_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as cm:
            lookup_soc_profile("920x_ultra")
        self.assertIn("unknown soc_id", str(cm.exception))
        with self.assertRaises(ValueError):
            detect_soc(override_soc_id="a5")

    def test_detect_from_texts(self) -> None:
        self.assertEqual(
            detect_soc(smi_info_text=A3_INFO, board_text=A3_BOARD_COLON).soc_id,
            "910c_9362_16die_64g",
        )
        self.assertEqual(
            detect_soc(smi_info_text=A3_INFO, board_text=A3_BOARD_TABLE_9392).soc_id,
            "910c_9392_16die_64g",
        )
        self.assertEqual(detect_soc(smi_info_text=A2_B3_INFO).soc_id, "910b3_64g")
        self.assertEqual(detect_soc(smi_info_text=A2_B4_32_INFO).soc_id, "910b4_32g")
        self.assertEqual(detect_soc(smi_info_text=A2_B4_64_INFO).soc_id, "910b4_64g")

    def test_detect_override_wins_over_texts(self) -> None:
        profile = detect_soc(
            override_soc_id="910b4_64g", smi_info_text=A2_B4_32_INFO, board_text=A3_BOARD_COLON
        )
        self.assertEqual(profile.soc_id, "910b4_64g")

    def test_detect_ambiguous_a3_info_only_raises(self) -> None:
        with self.assertRaises(ValueError) as cm:
            detect_soc(smi_info_text=A3_INFO)
        self.assertIn("ambiguous", str(cm.exception))

    def test_detect_empty_texts_raises(self) -> None:
        with self.assertRaises(ValueError):
            detect_soc(smi_info_text="", board_text="")

    def test_detect_falls_back_to_runtime_queries(self) -> None:
        with mock.patch.object(
            core_runtime, "query_npu_smi_info", return_value=A3_INFO
        ) as mock_info, mock.patch.object(
            core_runtime, "query_npu_smi_board", return_value=A3_BOARD_COLON
        ) as mock_board:
            profile = detect_soc()
        self.assertEqual(profile.soc_id, "910c_9362_16die_64g")
        mock_info.assert_called_once_with()
        mock_board.assert_called_once_with()

    def test_core_package_reexports(self) -> None:
        self.assertIs(core.SOC_REGISTRY, SOC_REGISTRY)
        self.assertIs(core.detect_soc, detect_soc)
        self.assertIn("validate_cluster_plan", core.__all__)


def _inst(name, role, host_ip, devices, ports, parallel, kv=None, container_name=None):
    return InstanceSpec(
        name=name,
        role=role,
        host_ip=host_ip,
        container_name=container_name or name,
        devices=tuple(devices),
        ports=tuple(ports),
        parallel=parallel,
        kv=kv,
    )


def _a2_plan(p_count, d_count):
    instances = []
    for i in range(p_count):
        instances.append(
            _inst(
                "p%d" % (i + 1),
                "prefill",
                "10.0.1.%d" % (11 + i),
                range(8),
                [8101 + i],
                ParallelConfig(dp=1, tp=2, pcp=4, ep=True),
                kv=KvEndpoint(kv_port=30001 + i, engine_id="p%d" % (i + 1)),
            )
        )
    for j in range(d_count):
        instances.append(
            _inst(
                "d%d" % (j + 1),
                "decode",
                "10.0.1.%d" % (21 + j),
                range(8),
                [8201 + j],
                ParallelConfig(dp=1, tp=8, pcp=1, ep=True),
                kv=KvEndpoint(kv_port=31001 + j, engine_id="d%d" % (j + 1)),
            )
        )
    proxy = ProxySpec(
        host_ip="10.0.1.11",
        container_name="proxy",
        port=8000,
        workers=4,
        prefill_endpoints=tuple("10.0.1.%d:%d" % (11 + i, 8101 + i) for i in range(p_count)),
        decode_endpoints=tuple("10.0.1.%d:%d" % (21 + j, 8201 + j) for j in range(d_count)),
        prefill_affinity=True,
    )
    return ClusterPlan(
        soc=SOC_REGISTRY["910b3_64g"],
        topology_name="%dP%dD" % (p_count, d_count),
        instances=tuple(instances),
        proxy=proxy,
    )


def _a3_prefill(host_ip="10.0.0.11"):
    return _inst(
        "a3-p",
        "prefill",
        host_ip,
        range(16),
        [7100, 7101, 7102, 7103],
        ParallelConfig(dp=4, tp=1, pcp=4, ep=True),
        kv=KvEndpoint(kv_port=30000, engine_id="0"),
    )


class TestTopologyValidPlans(unittest.TestCase):
    def test_world_size_property(self) -> None:
        self.assertEqual(ParallelConfig(dp=2, tp=8).world_size, 16)
        self.assertEqual(ParallelConfig(dp=4, tp=1, pcp=4).world_size, 16)
        self.assertEqual(ParallelConfig(dp=1, tp=2, pcp=4).world_size, 8)

    def test_a2_2p2d_and_3p5d_valid(self) -> None:
        for p_count, d_count in ((2, 2), (3, 5)):
            plan = _a2_plan(p_count, d_count)
            validate_cluster_plan(plan)  # must not raise
            self.assertEqual(len(plan.instances), p_count + d_count)

    def test_a3_dp2_tp8_ep16_valid(self) -> None:
        decode = _inst(
            "a3-d",
            "decode",
            "10.0.0.12",
            range(16),
            [7100, 7101],
            ParallelConfig(dp=2, tp=8, pcp=1, ep=True),
            kv=KvEndpoint(kv_port=30100, engine_id="0"),
        )
        proxy = ProxySpec(
            host_ip="10.0.0.11",
            container_name="a3-proxy",
            port=8000,
            workers=4,
            prefill_endpoints=tuple("10.0.0.11:%d" % p for p in (7100, 7101, 7102, 7103)),
            decode_endpoints=("10.0.0.12:7100", "10.0.0.12:7101"),
        )
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"],
            topology_name="dp2_tp8_ep16",
            instances=(_a3_prefill(), decode),
            proxy=proxy,
        )
        validate_cluster_plan(plan)

    def test_a3_2x_tp8_ep8_valid(self) -> None:
        d1 = _inst(
            "a3-d0", "decode", "10.0.0.12", range(0, 8), [7100],
            ParallelConfig(dp=1, tp=8), kv=KvEndpoint(kv_port=30100, engine_id="0"),
        )
        d2 = _inst(
            "a3-d1", "decode", "10.0.0.12", range(8, 16), [7101],
            ParallelConfig(dp=1, tp=8), kv=KvEndpoint(kv_port=30101, engine_id="1"),
        )
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"],
            topology_name="2x_tp8_ep8",
            instances=(_a3_prefill(), d1, d2),
            proxy=None,
        )
        validate_cluster_plan(plan)

    def test_a3_single_node_1p1d_valid(self) -> None:
        prefill = _inst(
            "a3-p", "prefill", "10.0.0.11", range(0, 8), [7100],
            ParallelConfig(dp=1, tp=4, pcp=2, ep=True),
            kv=KvEndpoint(kv_port=30000, engine_id="0"),
        )
        decode = _inst(
            "a3-d", "decode", "10.0.0.11", range(8, 16), [7102],
            ParallelConfig(dp=1, tp=8), kv=KvEndpoint(kv_port=30100, engine_id="0"),
        )
        proxy = ProxySpec(
            host_ip="10.0.0.11",
            container_name="a3-proxy",
            port=8000,
            workers=4,
            prefill_endpoints=("10.0.0.11:7100",),
            decode_endpoints=("10.0.0.11:7102",),
        )
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9392_16die_64g"],
            topology_name="single_node_1p1d",
            instances=(prefill, decode),
            proxy=proxy,
        )
        validate_cluster_plan(plan)

    def test_standalone_valid_and_kv_boundaries(self) -> None:
        solo = _inst(
            "solo", "standalone", "10.0.9.1", range(8), [8000],
            ParallelConfig(dp=1, tp=8), kv=None,
        )
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910b4_32g"], topology_name="standalone",
            instances=(solo,), proxy=None,
        )
        validate_cluster_plan(plan)
        for ok_port in (19999, 28000, 30000):
            plan.instances[0].kv  # frozen; build a fresh plan instead
            inst = _inst(
                "solo", "standalone", "10.0.9.1", range(8), [8000],
                ParallelConfig(dp=1, tp=8),
                kv=KvEndpoint(kv_port=ok_port, engine_id="0"),
            )
            validate_cluster_plan(
                ClusterPlan(
                    soc=SOC_REGISTRY["910b4_32g"], topology_name="standalone",
                    instances=(inst,), proxy=None,
                )
            )


class TestTopologyErrors(unittest.TestCase):
    def _expect_error(self, plan, needle):
        with self.assertRaises(TopologyError) as cm:
            validate_cluster_plan(plan)
        self.assertIn(needle, str(cm.exception))

    def test_device_overlap_same_host(self) -> None:
        a = _inst("pa", "prefill", "10.0.0.11", range(0, 8), [7100], ParallelConfig(dp=1, tp=8))
        b = _inst("da", "decode", "10.0.0.11", range(4, 12), [7102], ParallelConfig(dp=1, tp=8))
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"], topology_name="bad",
            instances=(a, b), proxy=None,
        )
        self._expect_error(plan, "disjoint dies")

    def test_device_overlap_same_container_still_rejected(self) -> None:
        a = _inst(
            "pa", "prefill", "10.0.0.11", range(0, 8), [7100],
            ParallelConfig(dp=1, tp=8), container_name="shared-box",
        )
        b = _inst(
            "da", "decode", "10.0.0.11", range(0, 8), [7102],
            ParallelConfig(dp=1, tp=8), container_name="shared-box",
        )
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"], topology_name="bad",
            instances=(a, b), proxy=None,
        )
        self._expect_error(plan, "disjoint dies")

    def test_port_collision_service_and_proxy_and_kv(self) -> None:
        a = _inst("pa", "prefill", "10.0.0.11", range(0, 8), [7100], ParallelConfig(dp=1, tp=8))
        b = _inst("da", "decode", "10.0.0.11", range(8, 16), [7100], ParallelConfig(dp=1, tp=8))
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"], topology_name="bad",
            instances=(a, b), proxy=None,
        )
        self._expect_error(plan, "port 7100")

        c = _inst("solo", "standalone", "10.0.0.11", range(8), [8000], ParallelConfig(dp=1, tp=8))
        proxy = ProxySpec(
            host_ip="10.0.0.11", container_name="px", port=8000, workers=1,
            prefill_endpoints=(), decode_endpoints=(),
        )
        plan2 = ClusterPlan(
            soc=SOC_REGISTRY["910b3_64g"], topology_name="bad2",
            instances=(c,), proxy=proxy,
        )
        self._expect_error(plan2, "proxy port 8000")

        d = _inst(
            "pa", "prefill", "10.0.0.11", range(0, 8), [7100],
            ParallelConfig(dp=1, tp=8), kv=KvEndpoint(kv_port=7102, engine_id="0"),
        )
        e = _inst("da", "decode", "10.0.0.11", range(8, 16), [7102], ParallelConfig(dp=1, tp=8))
        plan3 = ClusterPlan(
            soc=SOC_REGISTRY["910c_9362_16die_64g"], topology_name="bad3",
            instances=(d, e), proxy=None,
        )
        self._expect_error(plan3, "port 7102")

    def test_die_out_of_bounds(self) -> None:
        a = _inst("pa", "prefill", "10.0.0.11", [0, 1, 2, 3, 4, 5, 6, 8], [7100], ParallelConfig(dp=1, tp=8))
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910b3_64g"], topology_name="bad",
            instances=(a,), proxy=None,
        )
        self._expect_error(plan, "outside SoC")
        b = _inst("pa", "prefill", "10.0.0.11", list(range(15)) + [16], [7100], ParallelConfig(dp=1, tp=8, pcp=2))
        plan2 = ClusterPlan(
            soc=SOC_REGISTRY["910c_9392_16die_64g"], topology_name="bad2",
            instances=(b,), proxy=None,
        )
        self._expect_error(plan2, "outside SoC")

    def test_world_size_exceeds_devices(self) -> None:
        a = _inst("pa", "prefill", "10.0.0.11", range(4), [7100], ParallelConfig(dp=1, tp=8))
        plan = ClusterPlan(
            soc=SOC_REGISTRY["910b3_64g"], topology_name="bad",
            instances=(a,), proxy=None,
        )
        self._expect_error(plan, "world_size 8")

    def test_kv_port_in_adxl_range(self) -> None:
        for bad_port in (20000, 24000, 27999):
            inst = _inst(
                "pa", "prefill", "10.0.0.11", range(8), [7100],
                ParallelConfig(dp=1, tp=8),
                kv=KvEndpoint(kv_port=bad_port, engine_id="0"),
            )
            plan = ClusterPlan(
                soc=SOC_REGISTRY["910b3_64g"], topology_name="bad",
                instances=(inst,), proxy=None,
            )
            self._expect_error(plan, "ADXL")

    def test_invalid_role_duplicate_die_and_empty_plan(self) -> None:
        bad_role = _inst("x", "router", "10.0.0.11", range(8), [7100], ParallelConfig(dp=1, tp=8))
        self._expect_error(
            ClusterPlan(soc=SOC_REGISTRY["910b3_64g"], topology_name="bad",
                        instances=(bad_role,), proxy=None),
            "role",
        )
        dup = _inst("x", "standalone", "10.0.0.11", [0, 1, 2, 3, 4, 5, 6, 6], [7100], ParallelConfig(dp=1, tp=8))
        self._expect_error(
            ClusterPlan(soc=SOC_REGISTRY["910b3_64g"], topology_name="bad",
                        instances=(dup,), proxy=None),
            "duplicate devices",
        )
        self._expect_error(
            ClusterPlan(soc=SOC_REGISTRY["910b3_64g"], topology_name="empty",
                        instances=(), proxy=None),
            "no instances",
        )


class TestDockerSpec(unittest.TestCase):
    def test_build_davinci_devices(self) -> None:
        self.assertEqual(
            build_davinci_devices((0, 1, 2)),
            (
                "/dev/davinci0",
                "/dev/davinci1",
                "/dev/davinci2",
                "/dev/davinci_manager",
                "/dev/devmm_svm",
                "/dev/hisi_hdc",
            ),
        )
        self.assertEqual(
            build_davinci_devices(()),
            ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc"),
        )
        self.assertEqual(build_davinci_devices([8])[0], "/dev/davinci8")

    def test_render_docker_run_full_spec_exact(self) -> None:
        spec = ContainerSpec(
            name="svc",
            image="img:1",
            command=("serve", "--port", "8000"),
            entrypoint="python3",
            devices=build_davinci_devices((0, 1)),
            mounts=(
                VolumeMount("/host/a", "/cont/a", "ro"),
                VolumeMount("/host/b", "/cont/b"),
            ),
            env=(("K", "V"), ("X", "y z")),
            network="host",
            ipc="host",
            privileged=True,
            shm_size="512g",
            ulimits=("nofile=1048576:1048576",),
            cap_add=("SYS_ADMIN",),
            detach=True,
            remove=False,
            extra_docker_args=("--restart", "unless-stopped"),
        )
        self.assertEqual(
            render_docker_run(spec),
            [
                "docker", "run", "-d",
                "--name", "svc",
                "--network", "host",
                "--ipc", "host",
                "--privileged",
                "--shm-size", "512g",
                "--ulimit", "nofile=1048576:1048576",
                "--cap-add", "SYS_ADMIN",
                "--device", "/dev/davinci0",
                "--device", "/dev/davinci1",
                "--device", "/dev/davinci_manager",
                "--device", "/dev/devmm_svm",
                "--device", "/dev/hisi_hdc",
                "-v", "/host/a:/cont/a:ro",
                "-v", "/host/b:/cont/b",
                "-e", "K=V",
                "-e", "X=y z",
                "--restart", "unless-stopped",
                "--entrypoint", "python3",
                "img:1",
                "serve", "--port", "8000",
            ],
        )

    def test_render_docker_run_defaults_and_remove(self) -> None:
        spec = ContainerSpec(name="mini", image="img:2", command=("bash", "-c", "true"))
        self.assertEqual(
            render_docker_run(spec),
            [
                "docker", "run", "-d", "--name", "mini",
                "--network", "host", "--ipc", "host", "img:2", "bash", "-c", "true",
            ],
        )
        spec2 = ContainerSpec(
            name="mini", image="img:2", command=(), detach=False, remove=True,
            network="", ipc="",
        )
        argv = render_docker_run(spec2)
        self.assertEqual(argv, ["docker", "run", "--rm", "--name", "mini", "img:2"])

    def test_format_shell_command(self) -> None:
        self.assertEqual(
            format_shell_command(["docker", "run", "--name", "a b"]),
            "docker run --name 'a b'",
        )
        self.assertEqual(format_shell_command(["echo", "$HOME"]), "echo '$HOME'")
        self.assertEqual(format_shell_command([]), "")


class FakeRunner(object):
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, argv):
        self.calls.append(list(argv))
        if len(self.results) > 1:
            return self.results.pop(0)
        return self.results[0]


class TestRuntime(unittest.TestCase):
    def test_run_command_normalizes_tuple_and_completed(self) -> None:
        runner = FakeRunner([(3, "out", "err")])
        result = core_runtime.run_command(["echo", "hi"], runner=runner)
        self.assertEqual(result.returncode, 3)
        self.assertEqual(result.stdout, "out")
        self.assertEqual(result.stderr, "err")
        self.assertEqual(result.argv, ("echo", "hi"))
        self.assertEqual(runner.calls, [["echo", "hi"]])

        completed = subprocess.CompletedProcess(
            args=["true"], returncode=0, stdout="ok", stderr=""
        )
        result2 = core_runtime.run_command(["true"], runner=lambda argv: completed)
        self.assertEqual(result2.stdout, "ok")
        self.assertEqual(result2.returncode, 0)

    def test_docker_rm_force_never_raises(self) -> None:
        runner = FakeRunner([(1, "", "No such container")])
        result = core_runtime.docker_rm_force("ghost", runner=runner)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(runner.calls, [["docker", "rm", "-f", "ghost"]])

    def test_docker_run_spec_and_dry_run(self) -> None:
        spec = ContainerSpec(name="svc", image="img:1", command=("serve",))
        runner = FakeRunner([(0, "started", "")])
        result = core_runtime.docker_run(spec, runner=runner)
        self.assertEqual(runner.calls, [render_docker_run(spec)])
        self.assertEqual(result.stdout, "started")

        dry_runner = FakeRunner([(0, "should-not-run", "")])
        dry = core_runtime.docker_run(spec, runner=dry_runner, dry_run=True)
        self.assertEqual(dry_runner.calls, [])
        self.assertEqual(dry.returncode, 0)
        self.assertEqual(dry.stdout, format_shell_command(render_docker_run(spec)))

        raw_runner = FakeRunner([(0, "", "")])
        core_runtime.docker_run(["docker", "run", "img:1"], runner=raw_runner)
        self.assertEqual(raw_runner.calls, [["docker", "run", "img:1"]])

    def test_docker_ps_matching_filter_and_error(self) -> None:
        runner = FakeRunner([(0, "dsv41-p1\ndsv41-d1\nother\n", "")])
        self.assertEqual(
            core_runtime.docker_ps_matching("dsv41-", runner=runner),
            ["dsv41-p1", "dsv41-d1"],
        )
        self.assertEqual(
            runner.calls[0], ["docker", "ps", "-a", "--format", "{{.Names}}"]
        )
        failing = FakeRunner([(1, "", "docker daemon gone")])
        with self.assertRaises(RuntimeError):
            core_runtime.docker_ps_matching(runner=failing)

    def test_query_npu_smi_argv_and_errors(self) -> None:
        runner = FakeRunner([(0, A3_INFO, "")])
        self.assertEqual(core_runtime.query_npu_smi_info(runner=runner), A3_INFO)
        self.assertEqual(runner.calls, [["npu-smi", "info"]])
        board_runner = FakeRunner([(0, A3_BOARD_COLON, "")])
        self.assertEqual(
            core_runtime.query_npu_smi_board(runner=board_runner), A3_BOARD_COLON
        )
        self.assertEqual(
            board_runner.calls, [["npu-smi", "info", "-t", "board", "-i", "0", "-c", "0"]]
        )
        fb_runner = FakeRunner([(215, "", ""), (0, A3_BOARD_COLON, "")])
        self.assertEqual(
            core_runtime.query_npu_smi_board(runner=fb_runner), A3_BOARD_COLON
        )
        self.assertEqual(
            fb_runner.calls,
            [
                ["npu-smi", "info", "-t", "board", "-i", "0", "-c", "0"],
                ["npu-smi", "info", "-t", "board"],
            ],
        )
        failing = FakeRunner([(127, "", "npu-smi: not found")])
        with self.assertRaises(RuntimeError):
            core_runtime.query_npu_smi_info(runner=failing)

    def test_wait_hbm_drain_success_and_timeout(self) -> None:
        busy = _a3_info_text(used_mb=20000)
        idle = _a3_info_text(used_mb=100)
        sleeps = []
        runner = FakeRunner([(0, busy, ""), (0, idle, "")])
        drained = core_runtime.wait_hbm_drain(
            threshold_mb=5000, max_attempts=5, interval_s=2.0,
            runner=runner, sleep=lambda s: sleeps.append(s),
        )
        self.assertTrue(drained)
        self.assertEqual(sleeps, [2.0])
        self.assertEqual(len(runner.calls), 2)

        sleeps2 = []
        busy_runner = FakeRunner([(0, busy, "")])
        drained2 = core_runtime.wait_hbm_drain(
            threshold_mb=5000, max_attempts=3, interval_s=0.5,
            runner=busy_runner, sleep=lambda s: sleeps2.append(s),
        )
        self.assertFalse(drained2)
        self.assertEqual(sleeps2, [0.5, 0.5])

    def test_wait_http_ready_eventual_and_timeout(self) -> None:
        answers = iter([False, False, True])
        sleeps = []
        ready = core_runtime.wait_http_ready(
            "http://127.0.0.1:8000/health", timeout_s=10.0, interval_s=2.0,
            opener=lambda url: next(answers), sleep=lambda s: sleeps.append(s),
        )
        self.assertTrue(ready)
        self.assertEqual(sleeps, [2.0, 2.0])

        def always_down(url):
            raise OSError("connection refused")

        ready2 = core_runtime.wait_http_ready(
            "http://127.0.0.1:8000/health", timeout_s=6.0, interval_s=2.0,
            opener=always_down, sleep=lambda s: None,
        )
        self.assertFalse(ready2)
        with self.assertRaises(ValueError):
            core_runtime.wait_http_ready(
                "http://127.0.0.1:8000/health", interval_s=0,
                opener=lambda url: True, sleep=lambda s: None,
            )


if __name__ == "__main__":
    unittest.main()

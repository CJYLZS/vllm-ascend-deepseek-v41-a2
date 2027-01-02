"""Unit tests for launcher.prepare (Phase C unified tree preparation)."""
from __future__ import annotations

import ast
import contextlib
import io
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import launcher.prepare as prep
from launcher import __main__ as launcher_main
from launcher import server as server_mod

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)


class RecordingRunner(object):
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
            return (0, "sha256:fakeid\n", "")
        return (0, "", "")

    def find_git_apply(self):
        return [c for c in self.calls if "apply" in c]


class PrepareTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src = os.path.join(self.tmp, "tree-a3")
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            fh.write("{}")

    def a3_env(self, **over):
        env = {"IMAGE": "img:test", "SRC_DIR": self.src}
        env.update(over)
        return env

    def a3_plan(self, **over):
        return prep.build_a3_prepare_plan(REPO_ROOT, self.a3_env(**over))


class TestPython37CompatPrepare(unittest.TestCase):
    def test_prepare_py37(self):
        path = os.path.join(REPO_ROOT, "launcher", "prepare.py")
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


class TestSeriesParsing(PrepareTestBase):
    def test_real_series_conf_a2(self):
        va, vllm = prep.parse_series_file(os.path.join(REPO_ROOT, "series.conf"))
        self.assertEqual(len(va), 20)
        self.assertEqual(vllm, ())
        self.assertEqual(va[0], "0001-envs-gates.patch")
        self.assertEqual(va[-1], "0022-v41-wo-a-3d-nz-storage.patch")
        self.assertNotIn("0011-v41-long-kv-int8.patch", va)  # commented out
        self.assertIn("0013-v41-int8-long-kv-pr23515.patch", va)
        self.assertTrue(all(n.endswith(".patch") for n in va))

    def test_real_series_a3_conf(self):
        va, vllm = prep.parse_series_file(
            os.path.join(REPO_ROOT, "series.a3.conf"))
        self.assertEqual(len(va), 22)
        self.assertEqual(vllm, ())
        self.assertEqual(va[0], "0001-envs-gates.patch")
        self.assertEqual(va[-1], "0029-v41-pcp-decoder-tail-skip-pr28815.patch")
        for excluded in ("0006-tp-shard-qli.patch",
                         "0017-v41-a2-ascendc-decode-kernels.patch",
                         "0019-v41-a2-async-device-metadata.patch"):
            self.assertNotIn(excluded, va)
        self.assertIn("0025-v41-a3-ascendc-decode-kernels.patch", va)

    def test_synthetic_comments_crlf_and_prefixes(self):
        path = os.path.join(self.tmp, "series.test.conf")
        with open(path, "wb") as fh:
            fh.write(
                b"# header comment\r\n"
                b"\r\n"
                b"0001-a.patch  # inline comment\r\n"
                b"vllm-ascend/0002-b.patch\r\n"
                b"vllm/custom-v.patch\r\n"
                b"vllm:other-v.patch   \r\n"
                b"  0003-c.patch\t\r\n"
            )
        va, vllm = prep.parse_series_file(path)
        self.assertEqual(va, ("0001-a.patch", "0002-b.patch", "0003-c.patch"))
        self.assertEqual(vllm, ("custom-v.patch", "other-v.patch"))

    def test_missing_series_file(self):
        with self.assertRaises(prep.PrepareError) as ctx:
            prep.parse_series_file(os.path.join(self.tmp, "nope.conf"))
        self.assertEqual(ctx.exception.exit_code, 1)


class TestBuildA3Plan(PrepareTestBase):
    def test_defaults(self):
        plan = prep.build_a3_prepare_plan(REPO_ROOT, {})
        self.assertEqual(plan.target, "a3")
        self.assertEqual(plan.image,
                         "quay.nju.edu.cn/ascend/vllm-ascend:v0.35.0rc1")
        self.assertEqual(plan.src_dir,
                         os.path.join(REPO_ROOT, "tree-v0350-a3"))
        self.assertEqual(plan.series_file,
                         os.path.join(REPO_ROOT, "series.a3.conf"))
        self.assertEqual(len(plan.vllm_ascend_patches), 22)
        self.assertEqual(
            plan.vllm_patches,
            ("vllm.patch", "vllm-fast-greedy-argmax.patch",
             "vllm-ttft-cpu-opt.patch"))
        self.assertFalse(plan.build_kernels)
        self.assertFalse(plan.force)
        self.assertFalse(plan.dry_run)
        self.assertEqual(plan.kernels_dir,
                         os.path.join(plan.src_dir, "a3_decode_kernels"))

    def test_overrides(self):
        series = os.path.join(self.tmp, "custom.conf")
        with open(series, "w") as fh:
            fh.write("0001-x.patch\n0002-y.patch\n")
        kernels = os.path.join(self.tmp, "kout")
        plan = self.a3_plan(
            SERIES_FILE=series, FORCE="1", BUILD_KERNELS="1",
            A3_KERNELS_DIR=kernels, DRY_RUN="1",
            VLLM_TTFT_CPU_OPT_PATCH="0")
        self.assertEqual(plan.image, "img:test")
        self.assertEqual(plan.src_dir, self.src)
        self.assertEqual(plan.series_file, series)
        self.assertEqual(plan.vllm_ascend_patches,
                         ("0001-x.patch", "0002-y.patch"))
        self.assertEqual(
            plan.vllm_patches,
            ("vllm.patch", "vllm-fast-greedy-argmax.patch"))
        self.assertTrue(plan.force)
        self.assertTrue(plan.build_kernels)
        self.assertTrue(plan.dry_run)
        self.assertEqual(plan.kernels_dir, kernels)

    def test_validation(self):
        with self.assertRaises(prep.PrepareError) as ctx:
            self.a3_plan(FORCE="2")
        self.assertEqual(ctx.exception.exit_code, 2)
        with self.assertRaises(prep.PrepareError) as ctx:
            self.a3_plan(VLLM_TTFT_CPU_OPT_PATCH="yes")
        self.assertEqual(ctx.exception.exit_code, 2)
        empty_repo = os.path.join(self.tmp, "empty")
        os.makedirs(empty_repo)
        with self.assertRaises(prep.PrepareError) as ctx:
            prep.build_a3_prepare_plan(empty_repo, {"SRC_DIR": self.src})
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("IMAGE", str(ctx.exception))

    def test_a2_plan_description(self):
        plan = prep.build_a2_prepare_plan(REPO_ROOT, {})
        self.assertEqual(plan.target, "a2")
        self.assertEqual(len(plan.vllm_ascend_patches), 21)  # 20 + 1001 append
        self.assertEqual(plan.vllm_ascend_patches[-1],
                         "1001-mm-encoder-data-parallel.patch")
        self.assertEqual(plan.vllm_patches,
                         ("vllm.patch", "vllm-ttft-cpu-opt.patch"))
        plan2 = prep.build_a2_prepare_plan(
            REPO_ROOT, {"MM_ENCODER_PARALLEL": "0",
                        "VLLM_TTFT_CPU_OPT_PATCH": "0"})
        self.assertEqual(len(plan2.vllm_ascend_patches), 20)
        self.assertEqual(plan2.vllm_patches, ("vllm.patch",))


class TestExecuteA3(PrepareTestBase):
    def test_dry_run_zero_calls_zero_mutations(self):
        plan = self.a3_plan(DRY_RUN="1", BUILD_KERNELS="1")
        runner = RecordingRunner()
        out = io.StringIO()
        rc = prep.execute_a3_prepare(plan, runner=runner, out=out)
        self.assertEqual(rc, 0)
        self.assertEqual(runner.calls, [])
        self.assertFalse(os.path.exists(self.src))
        text = out.getvalue()
        self.assertIn("DRY_RUN=1", text)
        self.assertIn("--entrypoint tar", text)
        self.assertIn("0001-envs-gates.patch", text)
        self.assertIn("vllm.patch", text)
        self.assertIn("Building all 8 A3 Decode AscendC kernels", text)
        self.assertIn("/workspace/kernels_src/build.sh", text)

    def test_mocked_full_build_and_cache_hit(self):
        plan = self.a3_plan(FORCE="1", BUILD_KERNELS="1")
        runner = RecordingRunner()
        out, err = io.StringIO(), io.StringIO()
        rc = prep.execute_a3_prepare(plan, runner=runner, out=out, err=err)
        self.assertEqual(rc, 0, err.getvalue())

        tar_calls = [c for c in runner.calls
                     if c[:3] == ["docker", "run", "--rm"]
                     and "--entrypoint" in c and "tar" in c]
        self.assertEqual(len(tar_calls), 1)
        joined = " ".join(tar_calls[0])
        for excl in ("vllm-ascend/csrc/build", "vllm/rust/target"):
            self.assertIn(excl, joined)
        self.assertEqual(tar_calls[0][-2:], ["vllm-ascend", "vllm"])
        host_tar = [c for c in runner.calls if c[:1] == ["tar"]]
        self.assertEqual(len(host_tar), 1)

        applies = runner.find_git_apply()
        va_applies = [c for c in applies
                      if c[2].endswith("vllm-ascend")]
        vllm_applies = [c for c in applies if c[2].endswith(os.sep + "vllm")]
        self.assertEqual(len(va_applies), 22)
        self.assertEqual(
            [os.path.basename(c[4]) for c in va_applies],
            list(plan.vllm_ascend_patches))
        self.assertEqual(
            [os.path.basename(c[4]) for c in vllm_applies],
            ["vllm.patch", "vllm-fast-greedy-argmax.patch",
             "vllm-ttft-cpu-opt.patch"])

        marker = os.path.join(self.src, ".patches-applied")
        with open(marker) as fh:
            lines = fh.read().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[1], "target=a3")
        self.assertEqual(lines[2], "sha256:fakeid")
        self.assertRegex(lines[0], r"^[0-9a-f]{32}$")
        self.assertIn("vllm-ascend=22 patches, vllm=3 patches", out.getvalue())

        kernel_calls = [c for c in runner.calls
                        if "A2_ONLY=mhc_a3" in " ".join(c)]
        self.assertEqual(len(kernel_calls), 1)
        self.assertIn("/workspace/kernels_src/build.sh", kernel_calls[0])
        self.assertTrue(os.path.isdir(plan.kernels_dir))

        # Second run without FORCE hits the fingerprint cache: no
        # extraction and no patch application.
        runner2 = RecordingRunner()
        out2 = io.StringIO()
        plan2 = prep.build_a3_prepare_plan(REPO_ROOT, self.a3_env(BUILD_KERNELS="1"))
        rc2 = prep.execute_a3_prepare(plan2, runner=runner2, out=out2)
        self.assertEqual(rc2, 0)
        self.assertIn("fingerprint cache hit", out2.getvalue())
        self.assertEqual(runner2.find_git_apply(), [])
        self.assertFalse(any(c[:1] == ["tar"] for c in runner2.calls))

    def test_no_kernel_build_by_default(self):
        plan = self.a3_plan()
        runner = RecordingRunner()
        rc = prep.execute_a3_prepare(plan, runner=runner, out=io.StringIO())
        self.assertEqual(rc, 0)
        self.assertFalse(any("A2_ONLY" in " ".join(c) for c in runner.calls))

    def test_git_apply_failure_returns_1(self):
        def handler(argv):
            if "apply" in argv:
                return (1, "", "conflict")
            return None
        plan = self.a3_plan()
        rc = prep.execute_a3_prepare(
            plan, runner=RecordingRunner(handler), out=io.StringIO(),
            err=io.StringIO())
        self.assertEqual(rc, 1)

    def test_shallow_and_relative_src_rejected(self):
        for bad in ("/tmp", "/data", "relative/tree"):
            plan = prep.PreparePlan(
                target="a3", image="img:test", src_dir=bad,
                series_file=os.path.join(REPO_ROOT, "series.a3.conf"),
                repo_root=REPO_ROOT)
            runner = RecordingRunner()
            rc = prep.execute_a3_prepare(plan, runner=runner, out=io.StringIO(),
                                         err=io.StringIO())
            self.assertEqual(rc, 2, bad)
            self.assertEqual(runner.calls, [])


class TestPrepareTreeAndCli(PrepareTestBase):
    def _a2_env(self, **over):
        env = {"MODEL": self.model, "IMAGE": "img:test",
               "SRC_DIR": os.path.join(self.tmp, "tree"),
               "LOG_DIR": os.path.join(self.tmp, "logs"),
               "INT8_LONG_KV": "0", "A2_ASCENDC_KERNELS": "0",
               "NUM_GPU_BLOCKS_OVERRIDE": "", "PGO": "0", "JEMALLOC": ""}
        env.update(over)
        return env

    def _make_a2_tree(self, env):
        plan = server_mod.build_server_plan(REPO_ROOT, dict(env, PREPARE_ONLY="1"))
        src = plan.env["SRC_DIR"]
        va = os.path.join(src, "vllm-ascend")
        os.makedirs(os.path.join(va, "vllm_ascend"))
        os.makedirs(os.path.join(src, "vllm", "vllm"))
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
        runner = RecordingRunner()
        want = server_mod.series_fingerprint(
            REPO_ROOT, plan.env, plan.env["IMAGE"], runner=runner)
        state = server_mod.tree_state_fingerprint(src, runner=runner)
        with open(os.path.join(src, ".patches-applied"), "w") as fh:
            fh.write("%s\n%s\nsha256:fakeid\n" % (want, state))
        return plan

    def test_prepare_tree_a3_dry(self):
        out = io.StringIO()
        rc = prep.prepare_tree("a3", REPO_ROOT, self.a3_env(), runner=RecordingRunner(),
                               dry_run=True, out=out)
        self.assertEqual(rc, 0)
        self.assertIn("DRY_RUN=1", out.getvalue())

    def test_prepare_tree_a2_delegates_to_server(self):
        env = self._a2_env()
        self._make_a2_tree(env)
        out, err = io.StringIO(), io.StringIO()
        rc = prep.prepare_tree("a2", REPO_ROOT, env, runner=RecordingRunner(),
                               out=out, err=err)
        self.assertEqual(rc, 0, err.getvalue())
        self.assertIn("PREPARE_ONLY=1 complete", out.getvalue())

    def test_prepare_tree_unknown_target(self):
        err = io.StringIO()
        rc = prep.prepare_tree("bogus", REPO_ROOT, {}, err=err)
        self.assertEqual(rc, 2)
        self.assertIn("bogus", err.getvalue())

    def test_cli_a3_dry(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = prep.main(["a3"], env=self.a3_env(DRY_RUN="1"),
                           repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        self.assertIn("DRY_RUN=1", out.getvalue())

    def test_cli_default_a3_and_target_flag(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = prep.main([], env=self.a3_env(DRY_RUN="1"),
                           repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc2 = prep.main(["--target=a3", "--force"],
                            env=self.a3_env(DRY_RUN="1"), repo_root=REPO_ROOT)
        self.assertEqual(rc2, 0)
        self.assertIn("FORCE=1", out2.getvalue())

    def test_cli_a2_dry(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = prep.main(["a2"], env=self._a2_env(DRY_RUN="1"),
                           repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        self.assertIn("DRY_RUN", out.getvalue())

    def test_cli_soc_detection(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = prep.main([], env=self._a2_env(DRY_RUN="1", SOC_ID="910b3"),
                           repo_root=REPO_ROOT)
        self.assertEqual(rc, 0)
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc2 = prep.main([], env=self.a3_env(DRY_RUN="1", SOC_ID="910c"),
                            repo_root=REPO_ROOT)
        self.assertEqual(rc2, 0)

    def test_cli_unknown_arg(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = prep.main(["a3", "--bogus"], env=self.a3_env(),
                           repo_root=REPO_ROOT)
        self.assertEqual(rc, 2)
        self.assertIn("--bogus", err.getvalue())

    def test_launcher_main_routes_prepare(self):
        env = self.a3_env(DRY_RUN="1")
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True):
            with contextlib.redirect_stdout(out):
                rc = launcher_main.main(["prepare", "a3"])
        self.assertEqual(rc, 0)
        self.assertIn("DRY_RUN=1", out.getvalue())


class TestWrapperFile(unittest.TestCase):
    def test_prepare_a3_tree_sh_is_thin_wrapper(self):
        path = os.path.join(REPO_ROOT, "scripts", "prepare-a3-tree.sh")
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertLessEqual(len(text.splitlines()), 15)
        self.assertIn("exec python3 -m launcher prepare a3", text)
        self.assertIn('PYTHONPATH="$ROOT', text)


if __name__ == "__main__":
    unittest.main()

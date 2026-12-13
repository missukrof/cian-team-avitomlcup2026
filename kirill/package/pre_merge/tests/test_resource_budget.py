"""Synthetic cgroup files only; no server, waiting or model optimization."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from avito_repro.training import resources as r


class ResourceBudgetTests(TestCase):
    def fixture(self, root, membership):
        proc, cg = root / "proc", root / "cgroup"
        (proc / "self").mkdir(parents=True)
        (proc / "self/cgroup").write_text(membership)
        cg.mkdir()
        return proc, cg

    def test_v1_host_capacity_does_not_override_container_limit(self):
        with TemporaryDirectory() as tmp:
            proc, cg = self.fixture(Path(tmp), "2:cpu,cpuacct:/\n3:memory:/\n")
            for name in ["cpu", "cpuacct", "memory"]:
                (cg / name).mkdir()
            (cg / "cpu/cpu.cfs_quota_us").write_text("1200000")
            (cg / "cpu/cpu.cfs_period_us").write_text("100000")
            (cg / "cpuacct/cpuacct.usage").write_text("5000000000")
            (cg / "memory/memory.limit_in_bytes").write_text(str(127 * r.GIB))
            (cg / "memory/memory.usage_in_bytes").write_text(str(122 * r.GIB))
            info = r.limits(cg, proc)
            self.assertEqual(r.cpu_seconds(info), 5)
            report = r.assess(info, 12, 28, 2, 8)
            self.assertEqual(report["effective_cpu_capacity"], 12)
            self.assertEqual(report["memory_headroom_bytes"], 5 * r.GIB)
            self.assertEqual(len(report["blockers"]), 2)

    def test_v2_parent_quota_and_memory_limit_apply(self):
        with TemporaryDirectory() as tmp:
            proc, cg = self.fixture(Path(tmp), "0::/job\n")
            (cg / "cgroup.controllers").write_text("cpu memory")
            (cg / "job").mkdir()
            (cg / "cpu.max").write_text("400000 100000")
            (cg / "cpu.stat").write_text("usage_usec 9000000\n")
            (cg / "memory.max").write_text(str(16 * r.GIB))
            (cg / "memory.current").write_text(str(10 * r.GIB))
            (cg / "job/cpu.max").write_text("max 100000")
            (cg / "job/memory.max").write_text("max")
            (cg / "job/memory.current").write_text(str(r.GIB))
            info = r.limits(cg, proc)
            self.assertEqual(info["cpu_quota_cores"], 4)
            self.assertEqual(r.cpu_seconds(info), 9)
            self.assertEqual(info["memory_headroom_bytes"], 6 * r.GIB)

    def test_unknown_usage_is_not_treated_as_idle(self):
        report = r.assess(
            {"cpu_quota_cores": 12, "memory_headroom_bytes": 20 * r.GIB}, None, 28, 2, 8
        )
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIsNone(report["sampled_spare_cpu_cores"])

    def test_idle_budget_is_not_a_resource_reservation(self):
        report = r.assess(
            {"cpu_quota_cores": 12, "memory_headroom_bytes": 20 * r.GIB}, 3, 28, 2, 8
        )
        self.assertEqual(report["status"], "BUDGET_CHECK_PASSED_NOT_RESERVED")
        self.assertEqual(report["blockers"], [])

    def test_smoke_guard_refuses_busy_container_before_model_import(self):
        from avito_repro.training import smoke

        with (
            mock.patch.object(smoke.sys, "platform", "linux"),
            mock.patch.object(smoke, "refuse_active_claude_launchers"),
            mock.patch.object(r, "inspect_budget", return_value={"blockers": ["busy"]}),
            mock.patch.object(smoke, "seed_all") as seed,
        ):
            with self.assertRaisesRegex(RuntimeError, "not started"):
                smoke.check_root(Path("work/codex_research_20261109/test"))
            seed.assert_not_called()

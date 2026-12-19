"""Filesystem and CLI checks. No datasets, model imports or training jobs."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from experiments import collect_results, run_one, run_queue, verify_run, workspace


class BatchPortability(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "results 测试"
        self.data = self.base / "data cache"
        self.job = workspace.scenarios()[0]
        self.folder = self.root / "runs" / self.job["id"]
        self.history = self.folder / "fl_history" / "complete_history_r0-r9.pkl"

    def test_preview_from_other_directory(self):
        cmd = [sys.executable, "-B", "-S", str(workspace.HERE / "run_queue.py"), "--dry-run",
               "--output-dir", self.root.name, "--data-dir", str(self.data), "--workers", "0"]
        plan = subprocess.check_output(cmd, cwd=self.base, encoding="utf-8")
        self.assertIn(str(self.root), plan)
        self.assertIn(str(self.data), plan)
        self.assertIn("Workers: 0", plan)
        self.assertEqual([s.split()[0] for s in plan.splitlines() if s.startswith("E")],
                         [job["id"] for job in workspace.scenarios()])
        self.assertEqual(list(self.base.iterdir()), [])

    def test_reference_defaults(self):
        parser = argparse.ArgumentParser()
        workspace.add_paths(parser)
        args = parser.parse_args([])
        self.assertEqual(args.workers, 8)
        self.assertEqual(workspace.resolve_paths(args),
                         (workspace.CODE / "outputs", workspace.CODE / "data"))

    def test_device_selection_only_needs_cuda_availability(self):
        for available, expected in ((False, "cpu"), (True, "cuda")):
            torch = Mock()
            torch.cuda.is_available.return_value = available
            torch.device.side_effect = lambda name: name
            with (self.subTest(available=available),
                  patch.dict(sys.modules, {"torch": torch}),
                  patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()),
                  patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO())):
                self.assertEqual(run_one.configure_runtime(), expected)
                torch.cuda.device_count.assert_not_called()
                torch.cuda.get_device_name.assert_not_called()
                torch.set_num_threads.assert_called_once_with(6)
                torch.set_num_interop_threads.assert_called_once_with(2)

    def test_lock_and_history_boundary(self):
        with workspace.queue_lock(self.base):
            with self.assertRaises(RuntimeError):
                with workspace.queue_lock(self.base):
                    self.fail("A second writer acquired the same lock")
        with workspace.queue_lock(self.base):
            self.assertEqual(run_queue.history_path(self.root, self.folder), self.history)
            with self.assertRaises(ValueError):
                run_queue.history_path(self.root, self.base / "E1-01")

    def fake_process(self, cmd, *, cwd, stdout, env, **kwargs):
        self.assertEqual(cwd, self.folder)
        self.assertEqual(cmd[cmd.index("--scenario") + 1], self.job["id"])
        self.assertEqual(cmd[cmd.index("--output-dir") + 1], str(self.root))
        self.assertEqual(cmd[cmd.index("--data-dir") + 1], str(self.data))
        self.assertEqual(cmd[cmd.index("--workers") + 1], "8")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
        if os.name == "nt":
            self.assertNotIn("pass_fds", kwargs)
        self.history.parent.mkdir()
        self.history.write_bytes(b"fixture")
        self.assertEqual(run_queue.read(cwd / "requested.json"), self.job)
        run_queue.write_json(cwd / "parameters.json", dict(self.job["config"], num_workers=8))
        run_queue.write_json(cwd / "environment.json", {"partition_signature": "fixture"})
        run_queue.write_json(cwd / "fedrecover.json", {"budget": {"example": 1}})
        for name in ("runtime.json", "train_metrics.json"):
            run_queue.write_json(cwd / name, {})
        for name in ("results.xlsx", "partitions.npz", *self.report["models"].values()):
            (cwd / name).write_bytes(b"fixture")
        stdout.write("测试\nALL_STAGES_FINISHED\n".encode())

    def simulate(self, failure=None):
        self.report = {
            "metrics": {method: {"ACC": 1, "BSR": 0} for method in collect_results.METHODS},
            "models": {method: method + ".pth" for method in collect_results.METHODS},
        }
        with (patch.object(subprocess, "run", side_effect=self.fake_process) as worker,
              patch.object(verify_run, "verify", return_value=self.report, side_effect=failure),
              patch.object(sys, "path", sys.path.copy()), redirect_stdout(io.StringIO())):
            run_queue.run(self.root, self.data, 8, [self.job])
        return worker.call_count

    def test_resume_and_collect_without_hardware_monitor(self):
        self.assertEqual(self.simulate(), 1)
        self.assertFalse(self.history.exists())
        self.assertEqual(self.simulate(), 0)
        with redirect_stdout(io.StringIO()):
            collect_results.collect(self.root)
        with ZipFile(self.root / "seed42_results.zip") as archive:
            self.assertIsNone(archive.testzip())
            self.assertIn("queue.log", archive.namelist())
            self.assertNotIn("hardware.csv", archive.namelist())
            self.assertIn("code/experiments/workspace.py", archive.namelist())
            self.assertEqual(json.loads(archive.read("runs/E1-01/requested.json")), self.job)
        self.assertFalse(any(self.folder.glob("*.part")))

    def test_failed_verification_keeps_history(self):
        with self.assertRaisesRegex(ValueError, "simulated failure"):
            self.simulate(ValueError("simulated failure"))
        self.assertEqual(self.history.read_bytes(), b"fixture")
        self.assertFalse((self.folder / "complete.json").exists())
        self.assertEqual(run_queue.read(self.root / "progress.json")["state"], "failed")

    def test_worker_count_cannot_change_in_a_started_queue(self):
        self.simulate()
        with (patch.object(run_queue, "run_worker") as worker,
              patch.object(sys, "path", sys.path.copy()), self.assertRaisesRegex(ValueError, "Worker count")):
            run_queue.run(self.root, self.data, 0, [self.job])
        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()

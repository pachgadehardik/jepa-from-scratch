"""An interrupted and continued run must end exactly where an uninterrupted one does.

    python -m unittest discover -s tests
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic mode needs it before CUDA starts
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMALL = ["optim.epochs=4", "optim.warmup_epochs=1", "eval.every=1", "eval.max_batches=2", "num_workers=2",
         "model.dim=32", "model.depth=2", "model.heads=2", "model.pred_dim=16", "model.pred_depth=1", "model.pred_heads=2",
         "optim.batch_size=1000", "amp=false"]


class Interrupted(Exception):
    pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("RESOURCE_MESH_CHECKPOINT", None)

    def train(self, name, *settings, resume=None, replan=False):
        arguments = ["--config", str(ROOT / "configs/shapes_cpu.yaml")]
        if resume:
            arguments += ["--resume", str(self.root / resume)] + ["--replan"] * replan
        train.main(arguments + ["--set", *SMALL, f"out_dir={self.root / name}", *settings])

    def results(self, name):
        log = [json.loads(line) for line in (self.root / name / "log.jsonl").read_text().splitlines()]
        for record in log:
            del record["minutes"]
        return log, torch.load(self.root / name / "ckpt.pt", map_location="cpu", weights_only=True)

    def interrupt_after(self, epoch):
        real = train.save_state

        def save(folder, **state):
            real(folder, **state)
            if state["epoch"] == epoch:
                raise Interrupted
        return mock.patch.object(train, "save_state", side_effect=save)

    def check_same_result(self, device):
        self.train("whole", f"device={device}", resume="whole-state")
        with self.interrupt_after(2), self.assertRaises(Interrupted):
            self.train("first", f"device={device}", resume="state")
        self.train("second", f"device={device}", resume="state")  # another output folder, as on another computer
        (log, networks), (whole_log, whole) = self.results("second"), self.results("whole")
        self.assertEqual([record["epoch"] for record in log], [0, 1, 2, 3, 4])
        self.assertEqual(log, whole_log)
        for part in ("encoder", "target_encoder", "predictor"):
            for name, value in whole[part].items():
                self.assertTrue(torch.equal(networks[part][name], value), f"{part}.{name} differs")

    def test_same_result_on_the_cpu(self):
        self.check_same_result("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
    def test_same_result_on_the_gpu(self):
        # Any two ordinary GPU runs differ in their last digits. Deterministic mode takes that away, so what is
        # left to differ would be something the saved state lacks.
        torch.use_deterministic_algorithms(True)
        self.addCleanup(torch.use_deterministic_algorithms, False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        self.addCleanup(torch.backends.cuda.enable_mem_efficient_sdp, True)
        self.check_same_result("cuda")

    def test_a_finished_run_only_brings_its_results_back(self):
        self.train("first", "optim.epochs=1", resume="state")
        self.train("second", "optim.epochs=1", resume="state")
        self.assertEqual(self.results("first")[0], self.results("second")[0])
        self.assertFalse((self.root / "state" / "state.pt.tmp").exists())

    def test_another_runs_state_is_refused(self):
        self.train("first", "optim.epochs=1", resume="state")
        with self.assertRaises(SystemExit):
            self.train("second", "optim.epochs=1", "optim.lr=5e-4", resume="state")

    def test_a_run_can_continue_with_a_shorter_plan(self):
        with self.interrupt_after(2), self.assertRaises(Interrupted):
            self.train("first", resume="state")
        with self.assertRaises(SystemExit):  # only when asked to
            self.train("second", "optim.epochs=3", resume="state")
        with self.interrupt_after(2), mock.patch.object(train, "cosine", wraps=train.cosine) as cosine:
            self.train("second", "optim.epochs=3", resume="state", replan=True)
        steps_per_epoch = 8
        self.assertEqual({call.args[3] for call in cosine.call_args_list}, {2 * steps_per_epoch, 3 * steps_per_epoch})
        self.assertEqual([record["epoch"] for record in self.results("second")[0]], [0, 1, 2, 3])
        change = [{"after_epoch": 2, "from_epochs": 4, "to_epochs": 3}]
        self.assertEqual(json.loads((self.root / "second" / "replanned.json").read_text()), change)
        # From then on it is a run of that length: it continues without being asked, and keeps the record.
        self.train("third", "optim.epochs=3", resume="state")
        self.assertEqual(json.loads((self.root / "third" / "replanned.json").read_text()), change)

    def test_a_plan_shorter_than_what_is_done_is_refused(self):
        with self.interrupt_after(2), self.assertRaises(Interrupted):
            self.train("first", resume="state")
        with self.assertRaises(SystemExit):
            self.train("second", "optim.epochs=1", resume="state", replan=True)

    def test_overrides_read_numbers_as_numbers(self):
        self.assertEqual([train.parse_value(text) for text in ("5e-4", "1.0e-3", "3", "false", "runs/quick", "[1, 2]")],
                         [5e-4, 1e-3, 3, False, "runs/quick", [1, 2]])

    def test_without_resume_nothing_extra_is_written(self):
        self.train("plain", "optim.epochs=1")
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["plain"])
        self.assertEqual(sorted(path.name for path in (self.root / "plain").iterdir()), ["ckpt.pt", "config.yaml", "log.jsonl"])


if __name__ == "__main__":
    unittest.main()

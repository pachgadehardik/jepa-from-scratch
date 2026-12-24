"""The scripts a newcomer runs first must work, without downloading anything."""
import contextlib
import io
import tempfile
import unittest
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import demo  # noqa: E402
import plot  # noqa: E402
import train  # noqa: E402


class MadeUpImages:
    """Stands in for CIFAR-10: every image is one flat colour, a different one for each class."""

    def __init__(self, root, train, download=False):
        self.targets = [i % 10 for i in range(200 if train else 20)]
        self.data = np.stack([np.full((32, 32, 3), 25 * kind, np.uint8) for kind in self.targets])


class DemoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        config = train.load_config(ROOT / "configs/cifar10_vit_tiny.yaml", ["model.depth=1", "model.pred_depth=1"])
        encoder, _ = train.build_models(config)
        torch.save({"target_encoder": encoder.state_dict(), "config": config}, self.root / "ckpt.pt")

    def demo(self, *arguments):
        printed, picture = io.StringIO(), self.root / "demo.png"
        with mock.patch.object(demo.datasets, "CIFAR10", MadeUpImages), contextlib.redirect_stdout(printed):
            demo.main(["--ckpt", str(self.root / "ckpt.pt"), "--out", str(picture), *arguments])
        self.assertGreater(picture.stat().st_size, 1000)
        return [line.split("looks like") for line in printed.getvalue().splitlines() if "looks like" in line]

    def test_the_same_pictures_come_back_first(self):
        found = self.demo()
        self.assertEqual([name.strip() for name, _ in found], demo.CLASSES)
        for name, near in found:
            self.assertEqual({kind.strip() for kind in near.split(",")}, {name.strip()})

    def test_your_own_photo(self):
        photo = self.root / "photo.png"
        Image.new("RGB", (640, 400), (200, 200, 200)).save(photo)  # the colour of class 8, a ship
        [(name, near)] = self.demo("--image", str(photo))
        self.assertEqual(name.strip(), "photo.png")
        self.assertEqual({kind.strip() for kind in near.split(",")}, {"ship"})

    def test_plot_compares_two_runs(self):
        picture = self.root / "curves.png"
        with contextlib.redirect_stdout(io.StringIO()):
            plot.main([str(ROOT / "results/shapes_ema_log.jsonl"), str(ROOT / "results/shapes_collapse_log.jsonl"),
                       "--names", "healthy", "collapsed", "--out", str(picture)])
        self.assertGreater(picture.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()

"""On a Mac's GPU the model must compute what it does on the CPU, gradients included."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa.masks import sample_masks  # noqa: E402
from jepa.vit import Predictor, ViTEncoder  # noqa: E402


@unittest.skipUnless(torch.backends.mps.is_available(), "needs a Mac's GPU")
class MacGpuTests(unittest.TestCase):
    def test_same_loss_and_gradients_as_the_cpu(self):
        torch.manual_seed(0)
        encoder = ViTEncoder(32, 4, 3, 48, 2, 3)
        predictor = Predictor(encoder.grid, 48, 24, 2, 3)
        images = torch.randn(8, 3, 32, 32)
        context, targets = sample_masks(8, encoder.grid, 4, (0.15, 0.2), (0.75, 1.5), (0.85, 1.0), 10)
        targets = torch.cat(targets)
        parameters = [*encoder.named_parameters(), *predictor.named_parameters()]

        def run(device):
            encoder.to(device), predictor.to(device)
            for _, value in parameters:
                value.grad = None
            kept = context.to(device)
            loss = predictor(encoder(images.to(device), kept).repeat(4, 1, 1), kept.repeat(4, 1), targets.to(device)).pow(2).mean()
            loss.backward()
            return loss.item(), [value.grad.cpu().clone() for _, value in parameters]

        (loss, gradients), (expected_loss, expected) = run("mps"), run("cpu")
        self.assertAlmostEqual(loss, expected_loss, places=5)
        for (name, _), got, want in zip(parameters, gradients, expected):
            self.assertLess((got - want).norm().item(), 1e-4 * want.norm().item() + 1e-9, name)


if __name__ == "__main__":
    unittest.main()

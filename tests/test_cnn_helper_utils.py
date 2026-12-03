"""Tests for the CNN notebook's CIFAR-100 helpers."""

import importlib.util
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import helper_utils


class FakeCIFAR100:
    class_to_idx = {"fox": 3, "orchid": 8, "skunk": 9}
    targets = [8, 3, 9, 3]

    def __init__(self, root, train, download, transform):
        self.train = train
        self.transform = transform

    def __getitem__(self, index):
        return self.transform(np.zeros((2, 2, 3))), self.targets[index]


class CNNHelperTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_subsets_remap_labels_and_keep_split_transforms(self):
        datasets = types.ModuleType("torchvision.datasets")
        datasets.CIFAR100 = FakeCIFAR100
        torchvision = types.ModuleType("torchvision")
        torchvision.datasets = datasets
        with patch.dict(sys.modules, {"torchvision": torchvision, "torchvision.datasets": datasets}):
            train, val = helper_utils.load_cifar100_subset(
                ["fox", "orchid"], lambda image: image + 1, lambda image: image + 2
            )
            with self.assertRaisesRegex(ValueError, "Unknown"):
                helper_utils.load_cifar100_subset(["missing"], lambda x: x, lambda x: x)

        self.assertEqual(train.classes, ["fox", "orchid"])
        self.assertEqual(len(train), 3)
        self.assertEqual([train[i][1] for i in range(len(train))], [1, 0, 0])
        self.assertEqual([val[i][1] for i in range(len(val))], [1, 0, 0])
        self.assertEqual(train[0][0][0, 0, 0], 1)
        self.assertEqual(val[0][0][0, 0, 0], 2)

    def test_images_and_metrics_plots(self):
        dataset = helper_utils._ClassSubset(FakeCIFAR100("", True, True, lambda x: x), ["fox"])
        with patch.object(plt, "show"):
            helper_utils.visualise_images(dataset, grid=(1, 3))
        axes = plt.gcf().axes
        self.assertEqual([ax.get_title() for ax in axes], ["fox", "fox", ""])

        with patch.object(plt, "show"):
            helper_utils.plot_training_metrics([[2, 1], [3, 2], [40, 80]])
        loss, accuracy = plt.gcf().axes
        self.assertEqual(list(loss.lines[1].get_ydata()), [3, 2])
        self.assertEqual(list(accuracy.lines[0].get_ydata()), [40, 80])
        with self.assertRaises(ValueError):
            helper_utils.plot_training_metrics([[1], [], [10]])

    def test_import_from_notebook_directory(self):
        src = Path(__file__).resolve().parents[1] / "src"
        subprocess.run([sys.executable, "-c", "import helper_utils"], cwd=src, check=True)

    def test_predictions_restore_mode_and_show_labels(self):
        state = {"no_grad": False}

        @contextmanager
        def no_grad():
            state["no_grad"] = True
            try:
                yield
            finally:
                state["no_grad"] = False

        class Images(list):
            def to(self, device):
                return self

        class Predictions:
            def argmax(self, dim):
                return self

            def cpu(self):
                return [1, 0]

        class Model:
            training = True

            def eval(self):
                self.training = False

            def train(self, mode):
                self.training = mode

            def __call__(self, images):
                if self.training or not state["no_grad"]:
                    raise AssertionError("Expected evaluation mode without gradients")
                return Predictions()

        class Loader:
            dataset = types.SimpleNamespace(classes=["fox", "orchid"])

            def __iter__(self):
                yield Images([np.zeros((2, 2, 3))] * 2), [1, 1]

        model = Model()
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(no_grad=no_grad)}):
            with patch.object(plt, "show"):
                helper_utils.visualise_predictions(model, Loader(), "cpu", grid=(1, 2))
        self.assertTrue(model.training)
        self.assertEqual(plt.gcf().axes[0].get_title(), "Pred: orchid\nTrue: orchid")
        self.assertEqual(plt.gcf().axes[1].get_title(), "Pred: fox\nTrue: orchid")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_predictions_restore_model_mode_and_show_class_names(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        class Dataset(TensorDataset):
            classes = ["fox", "orchid"]

        class Model(torch.nn.Module):
            def forward(self, images):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Expected evaluation mode without gradients")
                return torch.tensor([[0.0, 1.0]] * len(images))

        dataset = Dataset(torch.zeros(2, 3, 2, 2), torch.tensor([1, 0]))
        model = Model()
        with patch.object(plt, "show"):
            helper_utils.visualise_predictions(model, DataLoader(dataset, batch_size=2), "cpu", grid=(1, 2))
        self.assertTrue(model.training)
        self.assertEqual(plt.gcf().axes[0].get_title(), "Pred: orchid\nTrue: orchid")
        self.assertEqual(plt.gcf().axes[1].get_title(), "Pred: orchid\nTrue: fox")


if __name__ == "__main__":
    unittest.main()

"""CIFAR-100 data and plotting helpers for the CNN notebook."""

import matplotlib.pyplot as plt
import numpy as np


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class _ClassSubset:
    def __init__(self, dataset, classes):
        self.dataset = dataset
        self.classes = list(classes)
        class_indices = [dataset.class_to_idx[name] for name in self.classes]
        self._label_map = {original: new for new, original in enumerate(class_indices)}
        self.indices = [
            index for index, target in enumerate(dataset.targets)
            if target in self._label_map
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, target = self.dataset[self.indices[index]]
        return image, self._label_map[target]


def load_cifar100_subset(target_classes, train_transform, val_transform):
    """Download CIFAR-100 and return remapped train and test subsets."""
    from torchvision.datasets import CIFAR100

    classes = list(target_classes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Provide at least one unique target class.")

    train = CIFAR100(root="data", train=True, download=True, transform=train_transform)
    unknown = [name for name in classes if name not in train.class_to_idx]
    if unknown:
        raise ValueError(f"Unknown CIFAR-100 classes: {', '.join(unknown)}")
    val = CIFAR100(root="data", train=False, download=True, transform=val_transform)
    return _ClassSubset(train, classes), _ClassSubset(val, classes)


def _grid_axes(grid):
    rows, cols = grid
    if not isinstance(rows, int) or not isinstance(cols, int) or rows < 1 or cols < 1:
        raise ValueError("Grid dimensions must be positive integers.")
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    return fig, axes.flat


def _display_pixels(image):
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
        image = np.transpose(image, (1, 2, 0))
        image = image * np.array(CIFAR100_STD) + np.array(CIFAR100_MEAN)
        return np.clip(image, 0, 1)
    return np.asarray(image)


def visualise_images(dataset, grid=(3, 3)):
    """Display random images from a normalized CIFAR-100 subset."""
    if len(dataset) == 0:
        raise ValueError("The dataset is empty.")
    fig, axes = _grid_axes(grid)
    indices = np.random.permutation(len(dataset))[:len(axes)]
    for ax, index in zip(axes, indices):
        image, label = dataset[index]
        ax.imshow(_display_pixels(image))
        ax.set_title(dataset.classes[int(label)])
    fig.tight_layout()
    plt.show()


def plot_training_metrics(metrics):
    """Plot training loss, validation loss, and validation accuracy."""
    train_loss, val_loss, val_accuracy = metrics
    if not len(train_loss) or len(train_loss) != len(val_loss) or len(train_loss) != len(val_accuracy):
        raise ValueError("Metrics must contain equally sized, nonempty epoch lists.")
    epochs = range(1, len(train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="Training")
    axes[0].plot(epochs, val_loss, label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(epochs, val_accuracy)
    axes[1].set(title="Validation Accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def visualise_predictions(model, data_loader, device, grid=(3, 3)):
    """Display predictions from the first validation batch."""
    import torch

    try:
        images, labels = next(iter(data_loader))
    except StopIteration as exc:
        raise ValueError("The data loader is empty.") from exc
    if len(images) == 0:
        raise ValueError("The data batch is empty.")

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            predictions = model(images.to(device)).argmax(dim=1).cpu()
    finally:
        model.train(was_training)

    fig, axes = _grid_axes(grid)
    for ax, image, label, prediction in zip(axes, images, labels, predictions):
        label, prediction = int(label), int(prediction)
        ax.imshow(_display_pixels(image))
        ax.set_title(
            f"Pred: {data_loader.dataset.classes[prediction]}\n"
            f"True: {data_loader.dataset.classes[label]}",
            color="green" if prediction == label else "red",
        )
    fig.tight_layout()
    plt.show()

"""torchvision MNIST; fixed stratified holdout and exact C4 rotations."""
import torch
from torch.utils.data import Subset
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Pad, ToTensor


def transform():
    # Same 28 -> 29 padding as the upstream tutorial. Rotate AFTER padding.
    return Compose([Pad((0, 0, 1, 1), fill=0), ToTensor()])


def stratified_indices(labels, count, seed):
    if not 0 < count <= len(labels):
        raise ValueError(f"Requested {count} examples from {len(labels)}")
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for label in range(10):
        available = torch.where(labels == label)[0]
        amount = count // 10 + int(label < count % 10)
        if amount > len(available):
            raise ValueError(f"Insufficient samples of class {label}")
        chosen.append(available[torch.randperm(len(available), generator=generator)[:amount]])
    indices = torch.cat(chosen)
    return indices[torch.randperm(len(indices), generator=generator)]


def training_data(root, config, download=False):
    dataset = MNIST(root, train=True, transform=transform(), download=download)
    validation = stratified_indices(dataset.targets, config["validation_size"], config["split_seed"])
    mask = torch.ones(len(dataset), dtype=torch.bool)
    mask[validation] = False
    training = mask.nonzero().flatten()
    if config["train_limit"] is not None:
        training = training[stratified_indices(dataset.targets[training], config["train_limit"], config["split_seed"] + 1)]
    if config["validation_limit"] is not None:
        validation = validation[stratified_indices(dataset.targets[validation], config["validation_limit"], config["split_seed"] + 2)]
    return Subset(dataset, training.tolist()), Subset(dataset, validation.tolist()), {
        "train": training.tolist(), "validation": validation.tolist(),
    }


def test_data(root, download=False):
    return MNIST(root, train=False, transform=transform(), download=download)


def augment_c4(images, generator):
    """CPU RNG stream independent of model initialization and target device."""
    turns = torch.randint(4, (len(images),), generator=generator)
    result = images.clone()
    for turn in range(1, 4):
        selected = turns == turn
        result[selected] = torch.rot90(images[selected], turn, (-2, -1))
    return result

"""MNIST/Fashion-MNIST with fixed holdouts and exact square-grid symmetries."""
import torch
from torch.utils.data import Subset
from torchvision.datasets import FashionMNIST, MNIST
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


def image_dataset(root, train, download=False, dataset="mnist"):
    sources = {"mnist": MNIST, "fashion_mnist": FashionMNIST}
    if dataset not in sources:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return sources[dataset](root, train=train, transform=transform(), download=download)


def training_data(root, config, download=False):
    dataset = image_dataset(root, True, download, config.get("dataset", "mnist"))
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


def test_data(root, download=False, dataset="mnist"):
    return image_dataset(root, False, download, dataset)


def augment_c4(images, generator):
    """CPU RNG stream independent of model initialization and target device."""
    turns = torch.randint(4, (len(images),), generator=generator)
    result = images.clone()
    for turn in range(1, 4):
        selected = turns == turn
        result[selected] = torch.rot90(images[selected], turn, (-2, -1))
    return result


def transform_d4(images, element):
    """Apply the exact grid action matching ESCNN D4 element ordering."""
    if not 0 <= element < 8:
        raise ValueError("D4 elements are indexed from 0 to 7")
    if element >= 4:
        images = torch.flip(images, dims=(-1,))
    return torch.rot90(images, element % 4, (-2, -1))


def augment_d4(images, generator):
    """Uniform exact augmentation over four rotations and four reflections."""
    elements = torch.randint(8, (len(images),), generator=generator)
    result = images.clone()
    for element in range(1, 8):
        selected = elements == element
        result[selected] = transform_d4(images[selected], element)
    return result


def augmentation_for_group(group):
    group = group.upper()
    if group == "C4":
        return augment_c4
    if group == "D4":
        return augment_d4
    raise ValueError(f"Unsupported planar symmetry group: {group}")

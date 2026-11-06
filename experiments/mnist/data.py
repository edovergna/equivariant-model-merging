"""Planar image datasets with fixed holdouts and exact square-grid symmetries."""
import torch
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10, FashionMNIST, MNIST
from torchvision.transforms import Compose, Normalize, Pad, RandomCrop, RandomHorizontalFlip, ToTensor


def resize_cifar_tensor(image):
    # Evaluate centred interpolation weights in FP64, then return FP32. This
    # avoids FP32 coordinate-rounding differences between quarter-turn orders.
    return torch.nn.functional.interpolate(image[None].double(), size=(33, 33),
        mode="bilinear", align_corners=False, antialias=True)[0].float()


def transform(dataset="mnist", augment=False):
    if dataset == "cifar10":
        # Normalization from the pinned e2cnn CIFAR loader. A centred bilinear
        # resize commutes with quarter turns, unlike one-sided 32 -> 33 padding.
        # Odd 33 -> 17 -> 9 grids preserve the stride-two sampling lattice.
        operations = [RandomCrop(32, padding=4), RandomHorizontalFlip()] if augment else []
        return Compose(operations + [ToTensor(), resize_cifar_tensor, Normalize(
            [125.3 / 255, 123.0 / 255, 113.9 / 255],
            [63.0 / 255, 62.1 / 255, 66.7 / 255])])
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


def image_dataset(root, train, download=False, dataset="mnist", augment=False):
    sources = {"mnist": MNIST, "fashion_mnist": FashionMNIST, "cifar10": CIFAR10}
    if dataset not in sources:
        raise ValueError(f"Unsupported dataset: {dataset}")
    result = sources[dataset](root, train=train, transform=transform(dataset, augment), download=download)
    if dataset == "cifar10":
        result.targets = torch.as_tensor(result.targets, dtype=torch.long)
    return result


def training_data(root, config, download=False, augment=False):
    dataset = image_dataset(root, True, download, config.get("dataset", "mnist"))
    validation = stratified_indices(dataset.targets, config["validation_size"], config["split_seed"])
    mask = torch.ones(len(dataset), dtype=torch.bool)
    mask[validation] = False
    training = mask.nonzero().flatten()
    if config["train_limit"] is not None:
        training = training[stratified_indices(dataset.targets[training], config["train_limit"], config["split_seed"] + 1)]
    if config["validation_limit"] is not None:
        validation = validation[stratified_indices(dataset.targets[validation], config["validation_limit"], config["split_seed"] + 2)]
    augmented = (image_dataset(root, True, False, "cifar10", augment=True)
                 if augment and config.get("dataset") == "cifar10" else dataset)
    return Subset(augmented, training.tolist()), Subset(dataset, validation.tolist()), {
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

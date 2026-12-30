import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from vit.config import Config

def create_transforms(config: Config) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Creates the image transformations.

    Only the training images are augmented. The augmentation runs on the
    original 32x32 images, before resizing them.

    Args:
        config (Config): Settings of the experiment.
    Returns:
        Tuple of (train_transform, eval_transform).
    """
    augmentation = [
        transforms.RandomCrop(size=32, padding=4),
        transforms.RandomHorizontalFlip()
    ]
    if config.data.rand_augment:
        augmentation.append(transforms.RandAugment())

    preprocessing = [
        transforms.Resize(size=(config.model.image_size, config.model.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.data.mean, std=config.data.std)
    ]

    return transforms.Compose(augmentation + preprocessing), transforms.Compose(preprocessing)

def create_dataloaders(config: Config) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """
    Downloads CIFAR-10 if needed and creates the dataloaders.

    The validation set is split from the training images. The split depends only
    on config.seed, so it is the same in every run.

    Args:
        config (Config): Settings of the experiment.
    Returns:
        Tuple of (train_dataloader, val_dataloader, test_dataloader, class_labels).
    """
    train_transform, eval_transform = create_transforms(config)
    data_dir = config.data.data_dir

    # Same training images twice, because validation must not be augmented
    augmented_data = datasets.CIFAR10(data_dir, train=True, transform=train_transform, download=True)
    clean_data = datasets.CIFAR10(data_dir, train=True, transform=eval_transform)
    test_data = datasets.CIFAR10(data_dir, train=False, transform=eval_transform)

    train_split, val_split = random_split(
        range(len(augmented_data)),
        lengths=[len(augmented_data) - config.data.val_size, config.data.val_size],
        generator=torch.Generator().manual_seed(config.seed)
    )
    train_data = Subset(augmented_data, train_split.indices)
    val_data = Subset(clean_data, val_split.indices)

    loader_settings = {
        "batch_size": config.data.batch_size,
        "num_workers": config.data.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.data.num_workers > 0
    }
    train_dataloader = DataLoader(train_data, shuffle=True, **loader_settings)
    val_dataloader = DataLoader(val_data, **loader_settings)
    test_dataloader = DataLoader(test_data, **loader_settings)

    return train_dataloader, val_dataloader, test_dataloader, augmented_data.classes

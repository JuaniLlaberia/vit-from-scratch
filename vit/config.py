import os
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class ModelConfig:
    """
    ViT architecture. The defaults are ViT-Base/16 at 224x224.

    Args:
        image_size (int): Height and width the images are resized to. Defaults to 224.
        patch_size (int): Height and width of each patch. Defaults to 16.
        in_channels (int): Number of channels of the images. Defaults to 3.
        num_classes (int): Number of classes to predict. Defaults to 10.
        embedding_dim (int): Size of each token embedding. Defaults to 768.
        num_layers (int): Number of transformer blocks. Defaults to 12.
        num_heads (int): Number of attention heads per block. Defaults to 12.
        mlp_size (int): Hidden size of the MLP blocks. Defaults to 3072.
        msa_dropout (float): Dropout applied to the attention weights. Defaults to 0.0.
        mlp_dropout (float): Dropout applied inside the MLP blocks. Defaults to 0.1.
    """
    image_size: int = 224
    patch_size: int = 16
    in_channels: int = 3
    num_classes: int = 10
    embedding_dim: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_size: int = 3072
    msa_dropout: float = 0.0
    mlp_dropout: float = 0.1

    def __post_init__(self):
        """
        Checks that the sizes are compatible with each other.

        Raises:
            ValueError: If image_size is not divisible by patch_size, or embedding_dim by num_heads.
        """
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})"
            )
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
            )

    @property
    def number_of_patches(self) -> int:
        """
        Computes how many patches each image is split into.

        Returns:
            int with the number of patches, without counting the class token.
        """
        return (self.image_size // self.patch_size) ** 2

@dataclass
class DataConfig:
    """
    CIFAR-10 loading.

    Args:
        data_dir (str): Directory where the dataset is stored. Defaults to "data".
        val_size (int): Number of training images held out for validation. Defaults to 5000.
        batch_size (int): Number of examples per batch. Defaults to 128.
        num_workers (int): Number of workers used to load the data. Defaults to the number of CPUs.
        rand_augment (bool): Whether to apply RandAugment to the training images. Defaults to True.
        mean (tuple[float, float, float]): Mean of each channel. Defaults to the CIFAR-10 values.
        std (tuple[float, float, float]): Standard deviation of each channel. Defaults to the CIFAR-10 values.
    """
    data_dir: str = "data"
    val_size: int = 5_000
    batch_size: int = 128  # the paper uses 4096
    num_workers: int = field(default_factory=lambda: os.cpu_count() or 0)
    rand_augment: bool = True
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

@dataclass
class TrainConfig:
    """
    Optimization and checkpoints.

    Args:
        epochs (int): Number of passes over the training data. Defaults to 10.
        warmup_epochs (int): Epochs in which the learning rate grows from 0. Defaults to 1.
        learning_rate (float): Highest learning rate, reached after the warmup. Defaults to 3e-3.
        betas (tuple[float, float]): Beta coefficients of AdamW. Defaults to (0.9, 0.999).
        weight_decay (float): Weight decay of the optimizer. Defaults to 0.3.
        max_grad_norm (float): Gradients are clipped to this norm. Defaults to 1.0.
        mixed_precision (bool): Whether to use bfloat16 where the GPU supports it. Defaults to True.
        checkpoint_every (int): Epochs between the checkpoints used to resume training. Defaults to 10.
    """
    epochs: int = 10
    warmup_epochs: int = 1
    learning_rate: float = 3e-3
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.3
    max_grad_norm: float = 1.0
    mixed_precision: bool = True
    checkpoint_every: int = 10

@dataclass
class Config:
    """
    Groups every setting of an experiment.

    Args:
        model (ModelConfig): Architecture settings.
        data (DataConfig): Data loading settings.
        train (TrainConfig): Training settings.
        name (str): Name of the experiment, used for its folders. Defaults to "default".
        pretrained (bool): Whether to start from the ImageNet weights of ViT-Base/16. Defaults to False.
        output_dir (str): Directory where checkpoints and results are saved. Defaults to ".".
        seed (int): Random seed of the experiment. Defaults to 42.
    """
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    name: str = "default"
    pretrained: bool = False
    output_dir: str = "."
    seed: int = 42

    @property
    def checkpoint_dir(self) -> Path:
        """
        Builds the directory for the checkpoints of the experiment.

        Returns:
            pathlib.Path to the directory.
        """
        return Path(self.output_dir) / "checkpoints" / self.name

    @property
    def results_dir(self) -> Path:
        """
        Builds the directory for the results of the experiment.

        Returns:
            pathlib.Path to the directory.
        """
        return Path(self.output_dir) / "results" / self.name

import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from vit.config import Config, ModelConfig
from vit.model import ViT

def set_seeds(seed: int = 42):
    """
    Sets the random seeds for torch operations.

    Args:
        seed (int): Random seed to set. Defaults to 42.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def get_device() -> torch.device:
    """
    Picks the best available device: CUDA, then Apple's MPS, then CPU.

    Returns:
        torch.device to run on.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def get_autocast(device: torch.device, mixed_precision: bool) -> torch.autocast:
    """
    Creates the mixed precision context for the forward pass.

    Args:
        device (torch.device): Device the model runs on.
        mixed_precision (bool): Whether to use bfloat16. Ignored if the device does not support it.
    Returns:
        torch.autocast context manager.
    """
    enabled = (
        mixed_precision
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)

def save_checkpoint(path: str | Path,
                    model: nn.Module,
                    config: Config,
                    epoch: int,
                    val_acc: float,
                    training_state: dict | None = None):
    """
    Saves the weights together with the settings that produced them.

    Args:
        path (str | Path): File to save the checkpoint to.
        model (nn.Module): Model to save.
        config (Config): Settings of the experiment.
        epoch (int): Epoch the checkpoint belongs to.
        val_acc (float): Validation accuracy at that epoch.
        training_state (dict | None): What is needed to resume training. Defaults to None.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to another file first, so an interruption cannot leave a broken checkpoint
    temporary_path = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "config": asdict(config),
        "epoch": epoch,
        "val_acc": val_acc,
        "training_state": training_state
    }, temporary_path)
    os.replace(temporary_path, path)

def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[ViT, dict]:
    """
    Rebuilds the model from a checkpoint.

    Args:
        path (str | Path): File to load the checkpoint from.
        device (torch.device | str): Device to load the model on. Defaults to "cpu".
    Returns:
        Tuple of (model, checkpoint), where checkpoint is the saved dictionary.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ViT(ModelConfig(**checkpoint["config"]["model"])).to(device)
    model.load_state_dict(checkpoint["model"])

    return model, checkpoint

def check_same_settings(saved_config: dict, config: Config):
    """
    Checks that a checkpoint was created with the current settings.

    Settings that do not affect the result, such as folders and workers, are ignored.

    Args:
        saved_config (dict): Settings stored in the checkpoint.
        config (Config): Current settings of the experiment.

    Raises:
        ValueError: If any setting is different.
    """
    ignored = {"output_dir", "data_dir", "num_workers", "checkpoint_every"}

    def flatten(settings: dict) -> dict:
        """
        Puts the settings of every section in one dictionary.

        Args:
            settings (dict): Config as a dictionary.
        Returns:
            Dictionary with keys such as "train.epochs".
        """
        flat = {}
        for key, value in settings.items():
            section = value.items() if isinstance(value, dict) else [(None, value)]
            for name, setting in section:
                if (name or key) not in ignored:
                    flat[f"{key}.{name}" if name else key] = setting
        return flat

    saved, current = flatten(saved_config), flatten(asdict(config))
    changed = sorted(k for k in saved.keys() | current.keys() if saved.get(k) != current.get(k))
    if changed:
        raise ValueError(
            f"{config.checkpoint_dir} was trained with different settings ({', '.join(changed)}). "
            "Delete that folder to start again, or give the experiment a new name."
        )

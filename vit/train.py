import math
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from vit.config import Config, TrainConfig
from vit.utils import check_same_settings, get_autocast, save_checkpoint, set_seeds

def get_optimizer(parameters, config: TrainConfig) -> torch.optim.Optimizer:
    """
    Creates the AdamW optimizer.

    Args:
        parameters (Iterable[nn.Parameter]): Model parameters to optimize.
        config (TrainConfig): Training settings.
    Returns:
        torch.optim.Optimizer that updates the given parameters.
    """
    return torch.optim.AdamW(
        params=parameters,
        lr=config.learning_rate,
        betas=config.betas,
        weight_decay=config.weight_decay
    )

def get_scheduler(optimizer: torch.optim.Optimizer,
                  config: TrainConfig,
                  steps_per_epoch: int) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Creates a scheduler with a linear warmup followed by a cosine decay to 0.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer whose learning rate is scheduled.
        config (TrainConfig): Training settings.
        steps_per_epoch (int): Number of batches per epoch.
    Returns:
        torch.optim.lr_scheduler.LambdaLR that must be updated after every batch.
    """
    warmup_steps = config.warmup_epochs * steps_per_epoch
    total_steps = config.epochs * steps_per_epoch

    def learning_rate_factor(step: int) -> float:
        """
        Computes the fraction of the learning rate to use.

        Args:
            step (int): Number of batches already trained.
        Returns:
            float between 0 and 1.
        """
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)

def train_one_epoch(model: nn.Module,
                    data_loader: DataLoader,
                    loss_fn: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LRScheduler,
                    config: TrainConfig,
                    device: torch.device) -> tuple[float, float]:
    """
    Trains the model for one epoch.

    Args:
        model (nn.Module): Model to train.
        data_loader (DataLoader): Batches of images and labels.
        loss_fn (nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer that updates the model.
        scheduler (torch.optim.lr_scheduler.LRScheduler): Scheduler updated after every batch.
        config (TrainConfig): Training settings.
        device (torch.device): Device to run on.
    Returns:
        Tuple of (mean loss, accuracy) over the epoch.
    """
    model.train()
    total_loss, correct, seen = 0.0, 0, 0

    for X, y in data_loader:
        X, y = X.to(device), y.to(device)

        with get_autocast(device, config.mixed_precision):
            logits = model(X)
            loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
        scheduler.step()

        # Weight by batch size because the last batch can be smaller
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(y)

    return total_loss / seen, correct / seen

@torch.no_grad()
def evaluate(model: nn.Module,
             data_loader: DataLoader,
             loss_fn: nn.Module,
             device: torch.device,
             mixed_precision: bool = False) -> tuple[float, float]:
    """
    Evaluates the model without updating it.

    Args:
        model (nn.Module): Model to evaluate.
        data_loader (DataLoader): Batches of images and labels.
        loss_fn (nn.Module): Loss function.
        device (torch.device): Device to run on.
        mixed_precision (bool): Whether to use bfloat16 where the GPU supports it. Defaults to False.
    Returns:
        Tuple of (mean loss, accuracy) over all the examples.
    """
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0

    for X, y in data_loader:
        X, y = X.to(device), y.to(device)
        with get_autocast(device, mixed_precision):
            logits = model(X)
            loss = loss_fn(logits, y)

        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += len(y)

    return total_loss / seen, correct / seen

def train_model(model: nn.Module,
                train_dataloader: DataLoader,
                val_dataloader: DataLoader,
                config: Config,
                device: torch.device) -> dict[str, list[float]]:
    """
    Trains the model, continuing from the last checkpoint if there is one.

    Two checkpoints are kept in config.checkpoint_dir: best.pt has the weights with the
    highest validation accuracy, and last.pt has what is needed to resume training.

    Args:
        model (nn.Module): Model to train.
        train_dataloader (DataLoader): Training batches.
        val_dataloader (DataLoader): Validation batches.
        config (Config): Settings of the experiment.
        device (torch.device): Device to run on.
    Returns:
        Dictionary with train_loss, train_acc, val_loss, val_acc, learning_rate
        and epoch_seconds per epoch.
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model.parameters(), config.train)
    scheduler = get_scheduler(optimizer, config.train, len(train_dataloader))

    results = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "learning_rate": [], "epoch_seconds": []}
    first_epoch, best_val_acc = 1, -1.0
    best_path, last_path = config.checkpoint_dir / "best.pt", config.checkpoint_dir / "last.pt"

    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        check_same_settings(checkpoint["config"], config)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["training_state"]["optimizer"])
        scheduler.load_state_dict(checkpoint["training_state"]["scheduler"])
        results = checkpoint["training_state"]["results"]
        first_epoch = checkpoint["epoch"] + 1
        best_val_acc = torch.load(best_path, map_location="cpu", weights_only=True)["val_acc"]
        print(f"Loaded {last_path}, {checkpoint['epoch']}/{config.train.epochs} epochs already trained")

    for epoch in range(first_epoch, config.train.epochs + 1):
        # One seed per epoch, so a resumed run shuffles like an uninterrupted one
        set_seeds(config.seed + epoch)
        start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, train_dataloader, loss_fn, optimizer, scheduler, config.train, device
        )
        val_loss, val_acc = evaluate(model, val_dataloader, loss_fn, device, config.train.mixed_precision)
        seconds = time.perf_counter() - start

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)
        results["learning_rate"].append(optimizer.param_groups[0]["lr"])
        results["epoch_seconds"].append(seconds)
        print(f"Epoch {epoch}/{config.train.epochs} | "
              f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f}, acc {val_acc:.4f} | "
              f"{seconds:.1f}s, about {seconds * (config.train.epochs - epoch) / 60:.0f} min left")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(best_path, model, config, epoch, val_acc)

        if epoch % config.train.checkpoint_every == 0 or epoch == config.train.epochs:
            save_checkpoint(last_path, model, config, epoch, val_acc, training_state={
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "results": results
            })

    return results

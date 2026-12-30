import json
from dataclasses import asdict

import torch
from torch import nn
from torch.utils.data import DataLoader

from vit.config import Config
from vit.data import create_dataloaders
from vit.model import ViT
from vit.pretrained import load_pretrained_weights
from vit.train import train_model
from vit.utils import get_autocast, load_checkpoint, set_seeds

@torch.no_grad()
def predict(model: nn.Module,
            data_loader: DataLoader,
            device: torch.device,
            mixed_precision: bool = False) -> dict[str, list]:
    """
    Predicts the class of every image, in the order of the dataloader.

    Args:
        model (nn.Module): Model to use.
        data_loader (DataLoader): Batches of images and labels, without shuffling.
        device (torch.device): Device to run on.
        mixed_precision (bool): Whether to use bfloat16 where the GPU supports it. Defaults to False.
    Returns:
        Dictionary with the label, the prediction and the confidence of each image.
    """
    model.eval()
    predictions = {"label": [], "prediction": [], "confidence": []}

    for X, y in data_loader:
        with get_autocast(device, mixed_precision):
            logits = model(X.to(device))
        confidence, prediction = logits.float().softmax(dim=1).max(dim=1)

        predictions["label"].extend(y.tolist())
        predictions["prediction"].extend(prediction.tolist())
        predictions["confidence"].extend(round(c, 4) for c in confidence.tolist())

    return predictions

def run_experiment(config: Config, device: torch.device) -> dict[str, dict]:
    """
    Trains a model, tests its best checkpoint and saves the results.

    If the experiment was interrupted, it continues from the last checkpoint.
    The test set is only used at the end, on the checkpoint with the best
    validation accuracy.

    Args:
        config (Config): Settings of the experiment.
        device (torch.device): Device to run on.
    Returns:
        Dictionary with the metrics, the history and the test predictions.
    """
    set_seeds(config.seed)
    train_dataloader, val_dataloader, test_dataloader, class_labels = create_dataloaders(config)

    model = ViT(config.model)
    if config.pretrained:
        load_pretrained_weights(model)

    history = train_model(model, train_dataloader, val_dataloader, config, device)

    best_model, checkpoint = load_checkpoint(config.checkpoint_dir / "best.pt", device)
    predictions = predict(best_model, test_dataloader, device, config.train.mixed_precision)
    correct = sum(l == p for l, p in zip(predictions["label"], predictions["prediction"]))

    metrics = {
        "name": config.name,
        "parameters": sum(p.numel() for p in best_model.parameters()),
        "val_acc": checkpoint["val_acc"],
        "test_acc": correct / len(predictions["label"]),
        "best_epoch": checkpoint["epoch"],
        "epochs": config.train.epochs,
        "training_seconds": sum(history["epoch_seconds"]),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "class_labels": class_labels,
        "config": asdict(config)
    }
    results = {"metrics": metrics, "history": history, "predictions": predictions}

    config.results_dir.mkdir(parents=True, exist_ok=True)
    for name, content in results.items():
        indent = 2 if name == "metrics" else None
        (config.results_dir / f"{name}.json").write_text(json.dumps(content, indent=indent))

    print(f"{config.name} | val acc {metrics['val_acc']:.4f} | test acc {metrics['test_acc']:.4f}")
    return results

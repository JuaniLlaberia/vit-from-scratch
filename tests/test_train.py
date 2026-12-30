from functools import partial

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import VisionTransformer

import vit.train
from configs.experiment_1_small import config as experiment_1
from configs.experiment_2_bigger import config as experiment_2
from configs.experiment_3_pretrained import config as experiment_3
from vit.config import Config, ModelConfig, TrainConfig
from vit.model import ViT
from vit.pretrained import convert_torchvision_weights
from vit.train import get_optimizer, get_scheduler, train_model
from vit.utils import load_checkpoint, set_seeds

CPU = torch.device("cpu")

def make_config(output_dir, **train_settings) -> Config:
    """
    Creates the settings of a tiny experiment.

    Args:
        output_dir (pathlib.Path): Directory for the checkpoints.
        train_settings: Values that replace the default training settings.
    Returns:
        Config of the experiment.
    """
    settings = {"epochs": 4, "warmup_epochs": 1, "learning_rate": 1e-3, "checkpoint_every": 2}
    return Config(
        model=ModelConfig(image_size=8, patch_size=4, embedding_dim=16, num_layers=1, num_heads=2, mlp_size=32),
        train=TrainConfig(**(settings | train_settings)),
        output_dir=str(output_dir)
    )

def run(config: Config) -> tuple[ViT, dict]:
    """
    Trains a tiny model on random images.

    Args:
        config (Config): Settings of the experiment.
    Returns:
        Tuple of (model, results).
    """
    set_seeds(0)
    data = TensorDataset(torch.randn(48, 3, 8, 8), torch.randint(0, 10, (48,)))
    model = ViT(config.model)
    results = train_model(model, DataLoader(data, 16, shuffle=True), DataLoader(data, 16), config, CPU)

    return model, results

def test_scheduler_warms_up_and_decays():
    """
    Checks that the learning rate reaches its maximum after the warmup and ends near 0.
    """
    config = TrainConfig(epochs=10, warmup_epochs=2, learning_rate=1.0)
    optimizer = get_optimizer([nn.Parameter(torch.zeros(1))], config)
    scheduler = get_scheduler(optimizer, config, steps_per_epoch=5)

    rates = []
    for _ in range(50):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert rates[0] == pytest.approx(0.1)
    assert rates[9] == pytest.approx(1.0)
    assert rates[10:] == sorted(rates[10:], reverse=True)
    assert rates[-1] < 0.01

def test_resumed_training_matches_uninterrupted(tmp_path, monkeypatch):
    """
    Checks that stopping and resuming gives the same model as training without stops.

    Args:
        tmp_path (pathlib.Path): Temporary directory.
        monkeypatch (pytest.MonkeyPatch): Used to interrupt the training.
    """
    expected_model, expected_results = run(make_config(tmp_path / "uninterrupted"))

    evaluate, calls = vit.train.evaluate, []

    def interrupted_evaluate(*args):
        """
        Stops the training in the third epoch.

        Args:
            args: Arguments of evaluate.
        Returns:
            Output of evaluate.
        """
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return evaluate(*args)

    config = make_config(tmp_path / "interrupted")
    monkeypatch.setattr(vit.train, "evaluate", interrupted_evaluate)
    with pytest.raises(KeyboardInterrupt):
        run(config)
    monkeypatch.setattr(vit.train, "evaluate", evaluate)
    model, results = run(config)

    assert results["train_loss"] == expected_results["train_loss"]
    assert results["val_acc"] == expected_results["val_acc"]
    for name, weight in expected_model.state_dict().items():
        assert torch.equal(weight, model.state_dict()[name])

def test_best_checkpoint_is_the_best_epoch(tmp_path):
    """
    Checks that best.pt belongs to the epoch with the highest validation accuracy.

    Args:
        tmp_path (pathlib.Path): Temporary directory.
    """
    config = make_config(tmp_path)
    _, results = run(config)
    _, checkpoint = load_checkpoint(config.checkpoint_dir / "best.pt")

    assert checkpoint["val_acc"] == max(results["val_acc"])
    assert results["val_acc"][checkpoint["epoch"] - 1] == checkpoint["val_acc"]

def test_changed_settings_are_not_resumed(tmp_path):
    """
    Checks that an old checkpoint is not reused after changing the settings.

    Args:
        tmp_path (pathlib.Path): Temporary directory.
    """
    run(make_config(tmp_path))
    with pytest.raises(ValueError, match="train.learning_rate"):
        run(make_config(tmp_path, learning_rate=5e-4))

def test_torchvision_weights_give_the_same_output():
    """
    Checks our ViT against torchvision's, using the same weights in both.
    """
    torch.manual_seed(0)
    reference = VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=4, hidden_dim=64, mlp_dim=128,
        num_classes=10, norm_layer=partial(nn.LayerNorm, eps=1e-5)
    ).eval()
    nn.init.normal_(reference.heads.head.weight)

    model = ViT(ModelConfig(image_size=32, patch_size=8, embedding_dim=64,
                            num_layers=2, num_heads=4, mlp_size=128)).eval()
    model.load_state_dict(convert_torchvision_weights(reference.state_dict()))

    images = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(model(images), reference(images), atol=1e-4, rtol=1e-4)

def test_experiments_have_the_expected_size():
    """
    Checks the parameter count and the name of every experiment.
    """
    sizes = {}
    for config in (experiment_1, experiment_2, experiment_3):
        with torch.device("meta"):
            sizes[config.name] = sum(p.numel() for p in ViT(config.model).parameters())

    assert sizes == {
        "experiment_1_small": 2_693_578,
        "experiment_2_bigger": 21_342_346,
        "experiment_3_pretrained": 85_806_346
    }

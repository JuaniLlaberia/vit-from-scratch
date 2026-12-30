import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
from torch.utils.data import Dataset

def load_results(results_dir: str | Path) -> list[dict[str, dict]]:
    """
    Loads the saved results of every finished experiment.

    Args:
        results_dir (str | Path): Directory with one folder per experiment.
    Returns:
        List with the metrics, history and predictions of each experiment, sorted by name.
    """
    return [
        {name: json.loads((path.parent / f"{name}.json").read_text())
         for name in ("metrics", "history", "predictions")}
        for path in sorted(Path(results_dir).glob("*/metrics.json"))
    ]

def results_table(results: list[dict[str, dict]]) -> str:
    """
    Creates a Markdown table that compares the experiments.

    Args:
        results (list[dict[str, dict]]): Output of load_results.
    Returns:
        str with the table.
    """
    lines = [
        "| Experiment | Parameters | Val accuracy | Test accuracy | Best epoch | Training time | Device |",
        "|---|---|---|---|---|---|---|"
    ]
    for result in results:
        m = result["metrics"]
        lines.append(
            f"| {m['name']} | {m['parameters'] / 1e6:.1f}M | {m['val_acc']:.2%} | {m['test_acc']:.2%} "
            f"| {m['best_epoch']}/{m['epochs']} | {m['training_seconds'] / 60:.0f} min | {m['device']} |"
        )

    return "\n".join(lines)

def plot_loss_curves(results: dict[str, list[float]], title: str = ""):
    """
    Plots training curves of a results dictionary.

    Args:
        results (dict[str, list[float]]): Dictionary returned by train_model.
        title (str): Title of the figure. Defaults to "".
    """
    epochs = range(1, len(results["train_loss"]) + 1)

    plt.figure(figsize=(15, 7))
    plt.suptitle(title)

    plt.subplot(1, 2, 1)
    plt.plot(epochs, results["train_loss"], label="train_loss")
    plt.plot(epochs, results["val_loss"], label="val_loss")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, results["train_acc"], label="train_accuracy")
    plt.plot(epochs, results["val_acc"], label="val_accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.legend()
    plt.show()

def plot_examples(result: dict[str, dict],
                  test_data: Dataset,
                  num_correct: int = 2,
                  num_wrong: int = 1,
                  seed: int = 42):
    """
    Plots random test images that the model classified correctly and incorrectly.

    Args:
        result (dict[str, dict]): Results of one experiment.
        test_data (Dataset): CIFAR-10 test set without transforms.
        num_correct (int): Number of correct examples. Defaults to 2.
        num_wrong (int): Number of wrong examples. Defaults to 1.
        seed (int): Random seed used to pick the images. Defaults to 42.
    """
    labels = result["metrics"]["class_labels"]
    predictions = result["predictions"]

    correct, wrong = [], []
    for i, (label, prediction) in enumerate(zip(predictions["label"], predictions["prediction"])):
        (correct if label == prediction else wrong).append(i)

    rng = random.Random(seed)
    chosen = (rng.sample(correct, min(num_correct, len(correct)))
              + rng.sample(wrong, min(num_wrong, len(wrong))))

    fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 5), squeeze=False, layout="constrained")
    fig.suptitle(result["metrics"]["name"])
    for ax, i in zip(axes[0], chosen):
        label, prediction = predictions["label"][i], predictions["prediction"][i]
        ax.imshow(test_data[i][0])
        ax.set_title(f"{'Correct' if label == prediction else 'Wrong'}\n"
                     f"true: {labels[label]}\n"
                     f"predicted: {labels[prediction]} ({predictions['confidence'][i]:.0%})")
        ax.axis("off")
    plt.show()

# ViT from scratch

This project implements the original Vision Transformer
([An Image is Worth 16x16 Words](https://arxiv.org/pdf/2010.11929)) in PyTorch and studies how it
performs on a small dataset, CIFAR-10.

A ViT treats an image like a sentence. It cuts the image into patches, turns each patch into an
embedding, adds a class token and position embeddings, and passes the sequence through a stack of
transformer blocks. The final class token is used to predict the class. The patch embedding, encoder
blocks and classification head are written here, using PyTorch's `nn.MultiheadAttention` for the
attention operation.

Unlike CNNs, ViTs have few built-in assumptions about images, so they usually need a lot of data to
learn well. Three experiments explore this: a small ViT trained from scratch, a bigger one trained with
the same recipe, and a ViT-Base/16 that starts from ImageNet weights. Together they show how much model
size and pre-training matter when there are only 45,000 training images.

`vit.ipynb` explains the model step by step and runs the experiments. `results.ipynb` compares them, with
training curves and example predictions.

## Experiments

| | Model | Input | Training |
|---|---|---|---|
| **1. Small** | 192 dim, 6 layers, 3 heads (2.7M) | 32px, patch 4 | From scratch, 200 epochs |
| **2. Bigger** | 384 dim, 12 layers, 6 heads (21M) | 32px, patch 4 | From scratch, 200 epochs |
| **3. Pre-trained** | ViT-Base/16 (86M) | 224px, patch 16 | Fine-tuned from ImageNet-1k, 8 epochs |

CIFAR-10 is split into 45,000 training, 5,000 validation and 10,000 test images. The test set is used
once per experiment, on the checkpoint with the best validation accuracy.

## Results

The experiments have not been run yet.

## Differences from the paper

- **Optimizer:** the paper reports Adam with weight decay. We use `AdamW`. PyTorch's `Adam` adds the
  weight decay to the gradient, and at the 0.3 the paper reports for ViT-B/16 on ImageNet it drowns out
  the learning signal. `AdamW` applies it to the weights in a separate step. In a small test (a tiny ViT
  memorizing 256 random images for 60 epochs), `Adam` stayed at 12% accuracy and `AdamW` reached 100%.
- **Hyperparameters:** the paper uses a batch size of 4096 and a learning rate of 3e-3 on ImageNet. We use
  smaller values, set in `configs/`, because CIFAR-10 is much smaller.
- **Augmentation:** random crop and horizontal flip in every experiment, plus RandAugment when training
  from scratch.

## Setup

Requires Python 3.10 or newer.

```bash
pip install torch torchvision matplotlib pytest jupyter
python -m pytest
```

Run the tests and the notebooks from the repository root so that `import vit` works.

## Running the experiments in Google Colab

1. Set `REPO_URL` in the first code cell of `vit.ipynb` to the address of this repository.
2. Open `vit.ipynb` in Colab, select a GPU and run section 0.
3. Run the quick check in section 4. It trains every experiment for one epoch, to find problems and
   estimate the time before the full runs.
4. Run the experiments. Checkpoints and results are saved in Google Drive, in `MyDrive/vit-from-scratch`.
   If Colab disconnects, run section 0 and the experiment again, and it continues from the last checkpoint.
5. Unzip the downloaded `results.zip` inside `results/` and open `results.ipynb`.

To add an experiment, copy a file in `configs/`, change its `name` and settings, and pass it to
`run_experiment`.

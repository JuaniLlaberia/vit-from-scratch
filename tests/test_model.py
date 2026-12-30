import pytest
import torch
import torch.nn.functional as F

from vit.config import ModelConfig
from vit.model import MLPBlock, MSABlock, PatchAndPositionEmbedding, TransformerBlock, ViT

@pytest.fixture
def small_config():
    """
    Creates a small architecture that runs fast.

    Returns:
        ModelConfig for 32x32 images.
    """
    return ModelConfig(image_size=32, patch_size=4, embedding_dim=64,
                       num_layers=2, num_heads=4, mlp_size=128)

def test_patch_embedding_shape():
    """
    Checks that the output has one token per patch plus the class token.
    """
    embed = PatchAndPositionEmbedding(in_channels=3, output_channels=64, kernel_size=4,
                                      stride=4, number_of_patches=64)
    assert embed(torch.randn(2, 3, 32, 32)).shape == (2, 65, 64)

@pytest.mark.parametrize("block", [
    MSABlock(embedding_dim=64, num_heads=4),
    MLPBlock(embedding_dim=64, mlp_size=128),
    TransformerBlock(embedding_dim=64, num_heads=4, mlp_size=128),
])
def test_blocks_keep_shape(block):
    """
    Checks that each block returns the same shape it receives.

    Args:
        block (nn.Module): Block to test.
    """
    x = torch.randn(2, 65, 64)
    assert block(x).shape == x.shape

@pytest.mark.parametrize("image_size, patch_size", [(32, 4), (64, 8), (224, 16)])
def test_vit_output_shape(image_size, patch_size):
    """
    Checks that the model returns one logit per class for different image and patch sizes.

    Args:
        image_size (int): Height and width of the images.
        patch_size (int): Height and width of each patch.
    """
    config = ModelConfig(image_size=image_size, patch_size=patch_size, embedding_dim=64,
                         num_layers=2, num_heads=4, mlp_size=128)
    images = torch.randn(2, 3, image_size, image_size)
    assert ViT(config)(images).shape == (2, 10)

def test_vit_base_parameter_count():
    """
    Checks the parameter count against the published size of ViT-B/16.
    """
    # Published size of ViT-B/16 at 224x224 with the 1000 ImageNet classes
    with torch.device("meta"):
        model = ViT(ModelConfig(num_classes=1000))
    assert sum(p.numel() for p in model.parameters()) == 86_567_656

def test_attention_matches_pytorch():
    """
    Checks MSABlock against the same steps done with PyTorch's scaled_dot_product_attention.
    """
    torch.manual_seed(0)
    batch, tokens, dim, heads = 2, 65, 64, 4
    block = MSABlock(embedding_dim=dim, num_heads=heads).eval()
    x = torch.randn(batch, tokens, dim)

    qkv = F.linear(block.ln(x), block.msa.in_proj_weight, block.msa.in_proj_bias)
    q, k, v = (t.reshape(batch, tokens, heads, dim // heads).transpose(1, 2)
               for t in qkv.chunk(3, dim=-1))
    attention = F.scaled_dot_product_attention(q, k, v)
    expected = x + block.msa.out_proj(attention.transpose(1, 2).reshape(batch, tokens, dim))

    torch.testing.assert_close(block(x), expected, atol=1e-5, rtol=1e-5)

def test_every_parameter_gets_a_gradient(small_config):
    """
    Checks that every parameter takes part in the forward pass.

    Args:
        small_config (ModelConfig): Small architecture to test.
    """
    model = ViT(small_config)
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []

def test_invalid_sizes_are_rejected():
    """
    Checks that incompatible sizes raise a ValueError.
    """
    with pytest.raises(ValueError):
        ModelConfig(image_size=32, patch_size=5)
    with pytest.raises(ValueError):
        ModelConfig(embedding_dim=100, num_heads=12)

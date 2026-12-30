import torch
from torchvision.models import ViT_B_16_Weights, vit_b_16

from vit.model import ViT

def convert_torchvision_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Renames the weights of a torchvision ViT to the layer names of our ViT.

    Args:
        weights (dict[str, torch.Tensor]): State dict of a torchvision VisionTransformer.
    Returns:
        Dictionary with the same weights, ready to load in our ViT.
    """
    replacements = {
        "class_token": "patch_embedding_block.class_token",
        "conv_proj.": "patch_embedding_block.patch.",
        "encoder.pos_embedding": "patch_embedding_block.position_embeddings",
        "encoder.layers.encoder_layer_": "transformer_blocks.",
        ".ln_1.": ".msa.ln.",
        ".self_attention.": ".msa.msa.",
        ".ln_2.": ".mlp.ln.",
        ".mlp.0.": ".mlp.fc1.",
        ".mlp.3.": ".mlp.fc2.",
        "encoder.ln.": "mlp_head.0.",
        "heads.head.": "mlp_head.1."
    }

    converted = {}
    for name, weight in weights.items():
        for old, new in replacements.items():
            name = name.replace(old, new)
        converted[name] = weight

    return converted

def load_pretrained_weights(model: ViT) -> ViT:
    """
    Loads the ImageNet-1k weights of ViT-Base/16 into the model.

    The classification layer keeps its random initialization because
    the number of classes is different.

    Args:
        model (ViT): ViT-Base/16 for 224x224 images.
    Returns:
        ViT, the same model with the pre-trained weights.
    """
    # Load them in torchvision's model first, because the file uses older layer names
    reference = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    weights = convert_torchvision_weights(reference.state_dict())
    weights["mlp_head.1.weight"] = model.mlp_head[1].weight.detach()
    weights["mlp_head.1.bias"] = model.mlp_head[1].bias.detach()
    model.load_state_dict(weights)

    return model

import torch
from torch import nn

from vit.config import ModelConfig

class PatchAndPositionEmbedding(nn.Module):
    """
    Splits an image into patches, projects them, prepends the class token
    and adds the position embeddings.

    (batch, in_channels, H, W) -> (batch, number_of_patches + 1, output_channels)
    """
    def __init__(self, in_channels: int, output_channels: int, kernel_size: int, stride: int, number_of_patches: int):
        """
        Creates the patch projection, the class token and the position embeddings.

        Args:
            in_channels (int): Number of channels of the images.
            output_channels (int): Size of each patch embedding.
            kernel_size (int): Height and width of each patch.
            stride (int): Step between patches. Equal to kernel_size so patches do not overlap.
            number_of_patches (int): Number of patches per image, without the class token.
        """
        super().__init__()

        self.patch = nn.Conv2d(
            in_channels=in_channels,
            out_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride
        )
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)
        self.class_token = nn.Parameter(
            data=torch.randn(1, 1, output_channels),
            requires_grad=True
        )
        self.position_embeddings = nn.Parameter(
            data=torch.randn(1, number_of_patches + 1, output_channels),
            requires_grad=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Turns a batch of images into a sequence of embeddings.

        Args:
            x (torch.Tensor): Images of shape (batch, in_channels, H, W).
        Returns:
            torch.Tensor of shape (batch, number_of_patches + 1, output_channels).
        """
        batch_size = x.shape[0]

        x = self.flatten(self.patch(x)).permute(0, 2, 1)
        class_token = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat((class_token, x), dim=1)
        x = x + self.position_embeddings

        return x

class MSABlock(nn.Module):
    """
    Multi-head self-attention with LayerNorm before it and a residual connection.
    """
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.0):
        """
        Creates the LayerNorm and the attention layer.

        Args:
            embedding_dim (int): Size of each token embedding.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout applied to the attention weights. Defaults to 0.0.
        """
        super().__init__()

        self.msa = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.ln = nn.LayerNorm(normalized_shape=embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies LayerNorm, self-attention and the residual connection.

        Args:
            x (torch.Tensor): Token embeddings of shape (batch, tokens, embedding_dim).
        Returns:
            torch.Tensor with the same shape as the input.
        """
        normalized_x = self.ln(x)
        attn_output, _ = self.msa(query=normalized_x, key=normalized_x, value=normalized_x)

        return attn_output + x

class MLPBlock(nn.Module):
    """
    Two-layer MLP with LayerNorm before it and a residual connection.
    """
    def __init__(self, embedding_dim: int, mlp_size: int, dropout: float = 0.1):
        """
        Creates the LayerNorm, the two linear layers, the activation and the dropout.

        Args:
            embedding_dim (int): Size of each token embedding.
            mlp_size (int): Hidden size of the MLP.
            dropout (float): Dropout applied after each linear layer. Defaults to 0.1.
        """
        super().__init__()

        self.ln = nn.LayerNorm(normalized_shape=embedding_dim)
        self.fc1 = nn.Linear(in_features=embedding_dim, out_features=mlp_size)
        self.fc2 = nn.Linear(in_features=mlp_size, out_features=embedding_dim)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies LayerNorm, the MLP and the residual connection.

        Args:
            x (torch.Tensor): Token embeddings of shape (batch, tokens, embedding_dim).
        Returns:
            torch.Tensor with the same shape as the input.
        """
        normalized_x = self.ln(x)
        x_mlp = self.dropout(self.gelu(self.fc1(normalized_x)))
        x_mlp = self.dropout(self.fc2(x_mlp))

        return x_mlp + x

class TransformerBlock(nn.Module):
    """
    One encoder block: attention followed by the MLP.
    """
    def __init__(self, embedding_dim: int, num_heads: int, mlp_size: int, msa_dropout: float = 0.0, mlp_dropout: float = 0.1):
        """
        Creates the attention block and the MLP block.

        Args:
            embedding_dim (int): Size of each token embedding.
            num_heads (int): Number of attention heads.
            mlp_size (int): Hidden size of the MLP.
            msa_dropout (float): Dropout applied to the attention weights. Defaults to 0.0.
            mlp_dropout (float): Dropout applied inside the MLP. Defaults to 0.1.
        """
        super().__init__()

        self.msa = MSABlock(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=msa_dropout,
        )
        self.mlp = MLPBlock(
            embedding_dim=embedding_dim,
            mlp_size=mlp_size,
            dropout=mlp_dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the attention block followed by the MLP block.

        Args:
            x (torch.Tensor): Token embeddings of shape (batch, tokens, embedding_dim).
        Returns:
            torch.Tensor with the same shape as the input.
        """
        return self.mlp(self.msa(x))

class ViT(nn.Module):
    """
    Vanilla Vision Transformer.

    (batch, in_channels, image_size, image_size) -> (batch, num_classes) logits
    """
    def __init__(self, config: ModelConfig):
        """
        Creates the embedding block, the transformer blocks and the classification head.

        Args:
            config (ModelConfig): Architecture settings.
        """
        super().__init__()

        self.patch_embedding_block = PatchAndPositionEmbedding(
            in_channels=config.in_channels,
            output_channels=config.embedding_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            number_of_patches=config.number_of_patches
        )
        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                mlp_size=config.mlp_size,
                msa_dropout=config.msa_dropout,
                mlp_dropout=config.mlp_dropout
            ) for _ in range(config.num_layers)
        ])
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(normalized_shape=config.embedding_dim),
            nn.Linear(in_features=config.embedding_dim, out_features=config.num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classifies a batch of images.

        Args:
            x (torch.Tensor): Images of shape (batch, in_channels, image_size, image_size).
        Returns:
            torch.Tensor with the logits, of shape (batch, num_classes).
        """
        x = self.patch_embedding_block(x)
        x = self.transformer_blocks(x)

        # Classify from the class token only
        return self.mlp_head(x[:, 0])
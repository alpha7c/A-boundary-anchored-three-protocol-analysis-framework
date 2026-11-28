"""
Vision Transformer Tiny (ViT-Ti) for Permuted MNIST.

Adapted from google-research/vision_transformer (JAX/Flax) to PyTorch,
matching the interface expected by lop/algos/bp.py and online_expr.py:
  - forward(x): [B, 784] -> [B, num_classes]
  - predict(x): -> (logits, activations_list)
  - embed(x):   -> [B, hidden_size]
  - self.layers: nn.ModuleList of linear-type layers
  - self.layers_to_log: indices for weight magnitude tracking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbedding(nn.Module):
    """Split image into patches and embed them.
    
    For MNIST 28x28 with patch_size=7: produces 4x4=16 patches.
    """

    def __init__(self, img_size=28, patch_size=7, in_channels=1, hidden_size=192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: [B, 1, 28, 28]
        x = self.proj(x)          # [B, hidden_size, 4, 4]
        x = x.flatten(2)          # [B, hidden_size, 16]
        x = x.transpose(1, 2)    # [B, 16, hidden_size]
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head dot-product attention."""

    def __init__(self, hidden_size=192, num_heads=3, attn_dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, N, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # [B, N, C]
        x = self.out_proj(x)
        return x


class MlpBlock(nn.Module):
    """Transformer MLP / feed-forward block with GELU activation."""

    def __init__(self, hidden_size=192, mlp_dim=768, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class EncoderBlock(nn.Module):
    """Single Transformer encoder block: LN -> MHSA -> Residual -> LN -> MLP -> Residual."""

    def __init__(self, hidden_size=192, num_heads=3, mlp_dim=768,
                 dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads, attn_dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = MlpBlock(hidden_size, mlp_dim, dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        # Self-attention with residual
        x = x + self.dropout1(self.attn(self.norm1(x)))
        # MLP with residual
        x = x + self.dropout2(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    """Vision Transformer Tiny adapted for Permuted MNIST.

    Architecture (matching ViT-Ti/16 config from google-research):
        Input [B, 784] -> reshape [B, 1, 28, 28]
        -> PatchEmbed(patch_size=7) -> [B, 16, 192]
        -> Prepend CLS token -> [B, 17, 192]
        -> Add positional embedding -> [B, 17, 192]
        -> 12x EncoderBlock -> [B, 17, 192]
        -> Final LayerNorm -> [B, 17, 192]
        -> Extract CLS -> [B, 192]
        -> Classification head -> [B, num_classes]

    Args:
        input_size: Flattened input dimension (default 784 for MNIST).
        num_classes: Number of output classes.
        img_size: Spatial size of the image (default 28).
        in_channels: Number of input channels (default 1).
        patch_size: Size of each patch (default 7, divides 28 evenly).
        hidden_size: Transformer hidden dimension.
        num_layers: Number of encoder blocks.
        num_heads: Number of attention heads.
        mlp_dim: MLP intermediate dimension.
        dropout: Dropout rate.
        attn_dropout: Attention dropout rate.
    """

    def __init__(self, input_size=784, num_classes=10, img_size=28,
                 in_channels=1, patch_size=7, hidden_size=192,
                 num_layers=12, num_heads=3, mlp_dim=768,
                 dropout=0.0, attn_dropout=0.0):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.img_size = img_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, hidden_size)
        num_patches = self.patch_embed.num_patches  # 16 for 28/7

        # CLS token and position embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, hidden_size))
        self.pos_dropout = nn.Dropout(dropout)

        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            EncoderBlock(hidden_size, num_heads, mlp_dim, dropout, attn_dropout)
            for _ in range(num_layers)
        ])

        # Final normalization
        self.norm = nn.LayerNorm(hidden_size)

        # Classification head (zero-init like original)
        self.head = nn.Linear(hidden_size, num_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Initialize CLS and position embeddings
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)

        # === Interface compatibility with DeepFFNN / Backprop ===
        # Expose a flat ModuleList of linear-type layers for weight logging & perturb
        self.layers = nn.ModuleList()
        self.layers.append(self.patch_embed.proj)       # Conv2d (has .weight, .bias)
        for block in self.blocks:
            self.layers.append(block.attn.qkv)          # Linear
            self.layers.append(block.attn.out_proj)     # Linear
            self.layers.append(block.mlp.fc1)           # Linear
            self.layers.append(block.mlp.fc2)           # Linear
        self.layers.append(self.head)                   # Linear

        # layers_to_log: indices of MLP fc1 in each block (analogous to hidden layers)
        # Layout: [patch_proj, qkv0, out0, fc1_0, fc2_0, qkv1, out1, fc1_1, fc2_1, ..., head]
        # fc1 of block i is at index: 1 + i*4 + 2
        self.layers_to_log = [1 + i * 4 + 2 for i in range(num_layers)]

    def _reshape_input(self, x):
        """Reshape flattened input to spatial: [B, 784] -> [B, 1, 28, 28]."""
        B = x.shape[0]
        return x.reshape(B, 1, self.img_size, self.img_size)

    def _encode(self, x):
        """Run patch embed + transformer, return full sequence and per-layer CLS activations."""
        x = self._reshape_input(x)

        # Patch embedding
        x = self.patch_embed(x)  # [B, 16, 192]

        # Prepend CLS token
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, 192]
        x = torch.cat([cls_tokens, x], dim=1)           # [B, 17, 192]

        # Add position embedding
        x = x + self.pos_embed
        x = self.pos_dropout(x)

        # Transformer encoder blocks, collect CLS activations
        activations = []
        for block in self.blocks:
            x = block(x)
            activations.append(x[:, 0].clone())  # CLS token: [B, 192]

        # Final norm
        x = self.norm(x)
        return x, activations

    def forward(self, x):
        """Standard forward: [B, 784] -> [B, num_classes]."""
        x, _ = self._encode(x)
        cls_out = x[:, 0]       # [B, 192]
        logits = self.head(cls_out)  # [B, num_classes]
        return logits

    def predict(self, x):
        """Compatible with Backprop.learn(): returns (logits, activations_list).
        
        activations_list contains num_layers tensors of shape [B, hidden_size],
        one per encoder block (CLS token representation after each block).
        """
        x, activations = self._encode(x)
        cls_out = x[:, 0]
        logits = self.head(cls_out)
        return logits, activations

    def embed(self, x):
        """Return penultimate features (CLS after encoder, before head): [B, hidden_size]."""
        x, _ = self._encode(x)
        return x[:, 0]

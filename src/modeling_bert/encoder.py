
import torch.nn as nn
from .layers import TransformerEncoderLayer

class TransformerEncoder(nn.Module):
    """Stack of N TransformerEncoderLayers."""
    def __init__(self, num_layers=4, d_model=256, num_heads=4, d_ff=1024, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])

    def forward(self, x, attn_mask=None):
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return x

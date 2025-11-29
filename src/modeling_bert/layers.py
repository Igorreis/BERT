
import math, torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    """
    Standard multi-head self-attention.
    Shapes:
      x: (B, T, C)
      returns: (B, T, C)
    """
    def __init__(self, d_model=256, num_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        B, T, C = x.shape
        # Linear projections and head split
        q = self.w_q(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)  # (B,h,T,d_k)
        k = self.w_k(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B,h,T,T)
        if attn_mask is not None:
            # attn_mask: (B,1,1,T) where 1=keep, 0=mask out
            scores = scores.masked_fill(attn_mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v  # (B,h,T,d_k)

        # Concat heads and project back
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.w_o(out)
        return out

class PositionwiseFFN(nn.Module):
    """Two-layer MLP applied independently to each position."""
    def __init__(self, d_model=256, d_ff=1024, dropout=0.1, activation="gelu"):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x) if self.activation == "gelu" else F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class TransformerEncoderLayer(nn.Module):
    """Self-attention + FFN with residual connections and LayerNorm (post-norm)."""
    def __init__(self, d_model=256, num_heads=4, d_ff=1024, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        x = self.ln1(x + self.dropout1(self.self_attn(x, attn_mask=attn_mask)))
        x = self.ln2(x + self.dropout2(self.ffn(x)))
        return x

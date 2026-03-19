import torch.nn as nn

from .add_norm import AddAndNorm
from .ffn import PositionWiseFFN
from .multi_head_attention import MultiHeadAttention


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.atencao = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, d_ff)
        self.add_norm1 = AddAndNorm(d_model)
        self.add_norm2 = AddAndNorm(d_model)

    def forward(self, x, mask=None):
        sub = self.atencao(x, mask=mask)
        x = self.add_norm1(x, sub)
        sub2 = self.ffn(x)
        x = self.add_norm2(x, sub2)
        return x

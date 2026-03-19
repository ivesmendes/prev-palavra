import torch.nn as nn

from .add_norm import AddAndNorm
from .ffn import PositionWiseFFN
from .multi_head_attention import MultiHeadAttention


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionWiseFFN(d_model, d_ff)
        self.an1 = AddAndNorm(d_model)
        self.an2 = AddAndNorm(d_model)
        self.an3 = AddAndNorm(d_model)

    def forward(self, y, Z, mascara_causal):
        s1 = self.self_attn(y, mask=mascara_causal)
        y = self.an1(y, s1)
        s2 = self.cross_attn(y, kv=Z)
        y = self.an2(y, s2)
        s3 = self.ffn(y)
        y = self.an3(y, s3)
        return y

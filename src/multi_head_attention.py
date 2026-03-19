import torch
import torch.nn as nn

from .attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model precisa ser divisivel por num_heads")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

    def _separa_cabecas(self, x):
        b, s, _ = x.shape
        x = x.view(b, s, self.num_heads, self.d_k).transpose(1, 2)
        return x

    def _junta_cabecas(self, x):
        b, h, s, dk = x.shape
        x = x.transpose(1, 2).contiguous().view(b, s, self.d_model)
        return x

    def forward(self, x, mask=None, kv=None):
        if kv is None:
            fonte_k = fonte_v = x
        else:
            fonte_k = fonte_v = kv

        Q = self._separa_cabecas(self.Wq(x))
        K = self._separa_cabecas(self.Wk(fonte_k))
        V = self._separa_cabecas(self.Wv(fonte_v))

        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)

        saida = scaled_dot_product_attention(Q, K, V, mask=mask)
        saida = self._junta_cabecas(saida)
        return self.Wo(saida)

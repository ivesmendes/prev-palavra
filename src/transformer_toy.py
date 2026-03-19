import torch
import torch.nn as nn

from .decoder_block import DecoderBlock
from .encoder_block import EncoderBlock
from .positional_encoding import PositionalEncoding


class TransformerToy(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        d_ff=256,
        num_camadas=2,
        max_len=128,
        pad_idx=0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.emb_src = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.emb_tgt = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_src = PositionalEncoding(d_model, max_len)
        self.pos_tgt = PositionalEncoding(d_model, max_len)

        self.encoder_blocos = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_camadas)]
        )
        self.decoder_blocos = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_camadas)]
        )
        self.proj_final = nn.Linear(d_model, vocab_size)

    def encode(self, ids_src):
        x = self.emb_src(ids_src) * (self.d_model ** 0.5)
        x = self.pos_src(x)
        for bloco in self.encoder_blocos:
            x = bloco(x, mask=None)
        return x

    def decode_passo(self, ids_tgt, Z, mascara_causal):
        y = self.emb_tgt(ids_tgt) * (self.d_model ** 0.5)
        y = self.pos_tgt(y)
        for bloco in self.decoder_blocos:
            y = bloco(y, Z, mascara_causal)
        logits = self.proj_final(y)
        return logits

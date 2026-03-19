import math

import torch


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)

    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(mask == False, float("-inf"))
        else:
            scores = scores + mask

    probs = torch.softmax(scores, dim=-1)

    output = torch.matmul(probs, V)

    return output


if __name__ == "__main__":
    batch = 1
    seq = 4
    d_k = 8

    q = torch.randn(batch, seq, d_k)
    k = torch.randn(batch, seq, d_k)
    v = torch.randn(batch, seq, d_k)

    out = scaled_dot_product_attention(q, k, v)
    print("shape saida:", out.shape)

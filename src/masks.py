import torch


def mascara_causal(tamanho_seq, device=None):
    m = torch.tril(torch.ones(tamanho_seq, tamanho_seq, dtype=torch.bool, device=device))
    return m

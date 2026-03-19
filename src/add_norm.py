import torch.nn as nn


class AddAndNorm(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, sublayer_out):
        return self.norm(x + sublayer_out)


if __name__ == "__main__":
    import torch

    d = 64
    add_norm = AddAndNorm(d)
    x = torch.randn(1, 5, d)
    fake_sublayer = torch.randn(1, 5, d)
    out = add_norm(x, fake_sublayer)
    print("ok, shape:", out.shape)

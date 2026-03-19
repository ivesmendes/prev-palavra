import torch
import torch.nn as nn


class PositionWiseFFN(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    ffn = PositionWiseFFN(d_model=512, d_ff=2048)
    x = torch.randn(2, 10, 512)
    y = ffn(x)
    print("entrada:", x.shape, "saida:", y.shape)

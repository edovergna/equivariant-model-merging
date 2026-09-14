import torch as torch
import torch.nn as nn
import torch.nn.functional as F


class CircularConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=8):
        super().__init__()
        self.k = kernel_size
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size, bias=False
        )

    def forward(self, x):
        left = (self.k - 1) // 2
        right = self.k - 1 - left
        return self.conv(F.pad(x, (left, right), mode="circular"))


class EquivariantModel(nn.Module):
    def __init__(self, in_channels=1, out_channels=8, hidden_channels=1):
        super().__init__()
        self.conv1 = CircularConv1d(in_channels, hidden_channels)
        self.activation = nn.Tanh()
        self.conv2 = CircularConv1d(hidden_channels, out_channels)

    def forward(self, x):
        x = self.conv1(x)
        x = self.activation(x)
        x = self.conv2(x)
        return x


class NonEquivariantModel(nn.Module):
    def __init__(self, signal_length=8, hidden_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(signal_length, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, signal_length, bias=False),
        )

    def forward(self, x):
        x = x.squeeze(1)
        x = self.net(x)
        return x.unsqueeze(1)
import torch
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
    def __init__(self, in_channels=1, out_channels=1, hidden_channels=8):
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


def project_circulant_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Orthogonally project square matrices onto the circulant subspace."""
    if matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("The last two dimensions must form a square matrix")
    size = matrix.shape[-1]
    return torch.stack(
        [
            torch.roll(matrix, shifts=(shift, shift), dims=(-2, -1))
            for shift in range(size)
        ]
    ).mean(dim=0)


def project_shared_tensors(
    incoming: torch.Tensor,
    outgoing: torch.Tensor,
    signal_length: int = 8,
):
    """Project the two shared-architecture weights blockwise to C_n maps."""
    hidden_dim = incoming.shape[0]
    if incoming.shape[1] != signal_length:
        raise ValueError("Incoming weight has the wrong signal dimension")
    if outgoing.shape != (signal_length, hidden_dim):
        raise ValueError("Outgoing weight is incompatible with incoming weight")
    if hidden_dim % signal_length:
        raise ValueError("hidden_dim must be a multiple of signal_length")

    num_blocks = hidden_dim // signal_length
    incoming_blocks = incoming.reshape(num_blocks, signal_length, signal_length)
    outgoing_blocks = (
        outgoing.reshape(signal_length, num_blocks, signal_length)
        .permute(1, 0, 2)
        .contiguous()
    )
    projected_incoming = project_circulant_matrix(incoming_blocks).reshape_as(incoming)
    projected_outgoing = (
        project_circulant_matrix(outgoing_blocks)
        .permute(1, 0, 2)
        .contiguous()
        .reshape_as(outgoing)
    )
    return projected_incoming, projected_outgoing


def project_shared_state_dict(state_dict, signal_length: int = 8):
    """Return a projected copy of a shared-architecture state dictionary."""
    projected = {name: value.clone() for name, value in state_dict.items()}
    incoming, outgoing = project_shared_tensors(
        projected["net.0.weight"],
        projected["net.2.weight"],
        signal_length=signal_length,
    )
    projected["net.0.weight"] = incoming
    projected["net.2.weight"] = outgoing
    return projected


class SharedAmbientModel(nn.Module):
    """Dense ambient architecture with an optional hard C_n restriction.

    Both variants store identical full matrix tensors. The hard-equivariant
    variant projects each regular-representation block to a circulant matrix.
    """

    def __init__(self, signal_length=8, hidden_dim=8, equivariant=False):
        super().__init__()
        if hidden_dim % signal_length:
            raise ValueError("hidden_dim must be a multiple of signal_length")
        self.signal_length = signal_length
        self.hidden_dim = hidden_dim
        self.equivariant = equivariant
        self.net = nn.Sequential(
            nn.Linear(signal_length, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, signal_length, bias=False),
        )
        if self.equivariant:
            self.project_parameters()

    @property
    def effective_num_parameters(self):
        if self.equivariant:
            return 2 * self.hidden_dim
        return 2 * self.signal_length * self.hidden_dim

    @torch.no_grad()
    def project_parameters(self):
        if not self.equivariant:
            return
        incoming, outgoing = project_shared_tensors(
            self.net[0].weight,
            self.net[2].weight,
            signal_length=self.signal_length,
        )
        self.net[0].weight.copy_(incoming)
        self.net[2].weight.copy_(outgoing)

    @torch.no_grad()
    def project_gradients(self):
        if not self.equivariant:
            return
        incoming_gradient = self.net[0].weight.grad
        outgoing_gradient = self.net[2].weight.grad
        if incoming_gradient is None or outgoing_gradient is None:
            return
        incoming, outgoing = project_shared_tensors(
            incoming_gradient,
            outgoing_gradient,
            signal_length=self.signal_length,
        )
        incoming_gradient.copy_(incoming)
        outgoing_gradient.copy_(outgoing)

    def forward(self, x):
        x = x.squeeze(1)
        x = self.net(x)
        return x.unsqueeze(1)

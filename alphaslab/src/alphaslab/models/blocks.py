import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    """Apply orthogonal weight initialization with zero bias (CleanRL / PPO standard)."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


def _valid_groups(num_channels: int, requested: int) -> int:
    """Largest divisor of `num_channels` <= `requested` so GroupNorm never fails."""
    g = min(requested, num_channels)
    while g > 1 and num_channels % g != 0:
        g -= 1
    return g


class FiLMConvBlock(nn.Module):
    """Two 3x3 conv layers with GroupNorm, SiLU, residual skip, and FiLM conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        g = _valid_groups(out_channels, norm_groups)
        self.conv1 = ortho_init(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        self.norm1 = nn.GroupNorm(g, out_channels)
        self.film = ortho_init(nn.Linear(cond_dim, 2 * out_channels), gain=1.0)
        self.conv2 = ortho_init(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.norm2 = nn.GroupNorm(g, out_channels)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else ortho_init(nn.Conv2d(in_channels, out_channels, kernel_size=1), gain=1.0)
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.norm1(self.conv1(x))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = F.silu(h)
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class DownBlock(nn.Module):
    """Stride-2 spatial downsampling followed by a FiLMConvBlock."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.downsample = ortho_init(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)
        )
        self.block = FiLMConvBlock(in_channels, out_channels, cond_dim, norm_groups)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        return self.block(self.downsample(x), cond)


class UpBlock(nn.Module):
    """Bilinear upsampling to match skip resolution, concatenation, and FiLMConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        cond_dim: int,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.block = FiLMConvBlock(in_channels + skip_channels, out_channels, cond_dim, norm_groups)

    def forward(self, x: Tensor, skip: Tensor, cond: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1), cond)

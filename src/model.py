"""Small U-Net for 32x32 CIFAR-10 diffusion."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, model_dim: int):
        super().__init__()
        self.sinusoidal = SinusoidalPositionEmbedding(model_dim)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4),
            nn.SiLU(),
            nn.Linear(model_dim * 4, model_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(t))


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, ch: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H * W).transpose(1, 2)
        h, _ = self.attn(h, h, h)
        return x + h.transpose(1, 2).view(B, C, H, W)


class UNet(nn.Module):
    """Small U-Net for 32x32 three-channel images."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        channel_mults: tuple = (1, 2, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        time_dim = base_channels
        self.time_emb = TimeEmbedding(time_dim)

        chs = [base_channels * m for m in channel_mults]  # [64, 128, 256]

        # Encoder
        self.init_conv = nn.Conv2d(in_channels, chs[0], 3, padding=1)

        self.down1 = ResBlock(chs[0], chs[0], time_dim, dropout)
        self.down2 = ResBlock(chs[0], chs[1], time_dim, dropout)
        self.pool1 = nn.Conv2d(chs[1], chs[1], 3, stride=2, padding=1)  # 32->16

        self.down3 = ResBlock(chs[1], chs[1], time_dim, dropout)
        self.down4 = ResBlock(chs[1], chs[2], time_dim, dropout)
        self.pool2 = nn.Conv2d(chs[2], chs[2], 3, stride=2, padding=1)  # 16->8

        # Bottleneck
        self.mid1 = ResBlock(chs[2], chs[2], time_dim, dropout)
        self.mid_attn = AttentionBlock(chs[2])
        self.mid2 = ResBlock(chs[2], chs[2], time_dim, dropout)

        # Decoder
        self.up1 = nn.ConvTranspose2d(chs[2], chs[2], 4, stride=2, padding=1)  # 8->16
        self.up2 = ResBlock(chs[2] + chs[2], chs[1], time_dim, dropout)
        self.up3 = ResBlock(chs[1], chs[1], time_dim, dropout)

        self.up4 = nn.ConvTranspose2d(chs[1], chs[1], 4, stride=2, padding=1)  # 16->32
        self.up5 = ResBlock(chs[1] + chs[1], chs[0], time_dim, dropout)
        self.up6 = ResBlock(chs[0], chs[0], time_dim, dropout)

        self.out_norm = nn.GroupNorm(min(8, chs[0]), chs[0])
        self.out_conv = nn.Conv2d(chs[0], in_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)

        h0 = self.init_conv(x)          # (B, 64, 32, 32)

        h1 = self.down1(h0, t_emb)      # (B, 64, 32, 32)
        h2 = self.down2(h1, t_emb)      # (B, 128, 32, 32)
        h3 = self.pool1(h2)             # (B, 128, 16, 16)

        h4 = self.down3(h3, t_emb)      # (B, 128, 16, 16)
        h5 = self.down4(h4, t_emb)      # (B, 256, 16, 16)
        h6 = self.pool2(h5)             # (B, 256, 8, 8)

        # Bottleneck
        h = self.mid1(h6, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        # Decoder
        h = self.up1(h)                          # (B, 256, 16, 16)
        h = self.up2(torch.cat([h, h5], dim=1), t_emb)  # skip from h5
        h = self.up3(h, t_emb)

        h = self.up4(h)                          # (B, 128, 32, 32)
        h = self.up5(torch.cat([h, h2], dim=1), t_emb)  # skip from h2
        h = self.up6(h, t_emb)

        return self.out_conv(F.silu(self.out_norm(h)))

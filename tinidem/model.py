"""TiniDEM network: a light multi-resolution EDSR (0.24 M parameters).

The elevation branch works on the three DSMs (plus one availability flag each) at 30 m, is
upsampled bilinearly to 7.5 m and fused with features of the imagery (plus one availability flag
per product). The output is a residual added to bicubic upsampling of the mean DSM.
"""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Conv-ReLU-Conv with scaled residual connection (EDSR, no batch normalisation)."""

    def __init__(self, channels: int, res_scale: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.res_scale = res_scale

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) * self.res_scale + x


class Upsampler(nn.Module):
    def __init__(self, scale_factor: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False)

    def forward(self, x):
        return self.upsample(x)


class MultiResEDSR(nn.Module):
    def __init__(self, dem_channels, imagery_channels, scale_factor=4, feature_channels=32,
                 num_blocks=8, num_fusion_blocks=2, res_scale=0.1):
        super().__init__()
        self.scale_factor = scale_factor
        self.head = nn.Conv2d(dem_channels, feature_channels, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(feature_channels, res_scale) for _ in range(num_blocks)])
        self.body_conv = nn.Conv2d(feature_channels, feature_channels, 3, padding=1)
        self.upsampler = Upsampler(scale_factor)
        self.imagery_head = nn.Sequential(
            nn.Conv2d(imagery_channels, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.fusion_head = nn.Conv2d(feature_channels + 32, feature_channels, 3, padding=1)
        self.fusion_body = nn.Sequential(*[ResidualBlock(feature_channels, res_scale)
                                           for _ in range(num_fusion_blocks)])
        self.fusion_conv = nn.Conv2d(feature_channels, feature_channels, 3, padding=1)
        self.tail = nn.Conv2d(feature_channels, 1, 3, padding=1)

    def forward(self, dem, imagery):
        head = self.head(dem)
        body = self.body_conv(self.body(head)) + head
        fused = self.fusion_head(torch.cat([self.upsampler(body), self.imagery_head(imagery)], dim=1))
        fused = self.fusion_conv(self.fusion_body(fused)) + fused
        return self.tail(fused)


class TiniDEM(nn.Module):
    """Wrapper with the parameter names of the released checkpoints (model.*)."""

    def __init__(self, dem_channels: int, imagery_channels: int, scale_factor: int = 4):
        super().__init__()
        self.model = MultiResEDSR(dem_channels, imagery_channels, scale_factor)

    def forward(self, dem, imagery):
        return self.model(dem, imagery)


def load_model(path, device="cpu"):
    """Load a released checkpoint: returns (model in eval mode, config dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    n_dem = 2 * len(cfg["dem_sources"])  # one elevation and one availability plane per DSM
    n_img = sum(cfg["imagery_channel_counts"][s] for s in cfg["imagery_sources"]) + len(cfg["imagery_sources"])
    scale = int(round(cfg["input_resolution_m"] / cfg["output_resolution_m"]))
    model = TiniDEM(n_dem, n_img, scale)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), cfg

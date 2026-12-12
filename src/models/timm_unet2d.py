"""U-Net decoder with a pretrained timm feature encoder."""
import torch
from torch import nn
import torch.nn.functional as F
import timm


class TimmUNet2D(nn.Module):
    def __init__(self, backbone="efficientnet_b4", pretrained=True, out_channels=1,
                 decoder_channels=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained,
                                         features_only=True, in_chans=3)
        channels = self.encoder.feature_info.channels()
        if len(channels) < 3:
            raise ValueError(f"Backbone {backbone} exposes too few feature levels: {channels}")
        channels = channels[-len(decoder_channels):]
        self.projections = nn.ModuleList()
        self.blocks = nn.ModuleList()
        in_ch = channels[-1]
        for skip_ch, out_ch in zip(reversed(channels[:-1]), decoder_channels):
            self.projections.append(nn.Conv2d(in_ch, out_ch, 1))
            self.blocks.append(nn.Sequential(
                nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch), nn.GELU(),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch), nn.GELU()))
            in_ch = out_ch
        self.head = nn.Conv2d(in_ch, out_channels, 1)

    def forward(self, x):
        input_size = x.shape[-2:]
        features = self.encoder(x)
        selected = features[-len(self.projections)-1:]
        y = selected[-1]
        for proj, block, skip in zip(self.projections, self.blocks, reversed(selected[:-1])):
            y = F.interpolate(proj(y), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat((y, skip), dim=1))
        y = F.interpolate(y, size=input_size, mode="bilinear", align_corners=False)
        return self.head(y)

"""ViT-B localization and channel-attention Transformer reconstruction modules."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )


class DinoSyndromeLocalizer(nn.Module):
    """DINOv2 ViT-B/14 RGB branch fused multiscale with a full-resolution syndrome branch."""

    def __init__(self, pretrained_path=None, load_pretrained=False, grad_checkpointing=False):
        super().__init__()
        import timm
        from timm.layers import set_fused_attn
        from timm.models.vision_transformer import checkpoint_filter_fn

        set_fused_attn(False)
        name = "vit_base_patch14_dinov2.lvd142m"
        self.backbone = timm.create_model(
            name, pretrained=False, num_classes=0, dynamic_img_size=True
        )
        if load_pretrained:
            if pretrained_path is None:
                raise ValueError(
                    "Provide --dinov2_pretrained pointing to dinov2_vitb14_pretrain.pth when initializing ViT-B from scratch"
                )
            asset = Path(pretrained_path)
            raw = torch.load(asset, map_location="cpu", weights_only=True)
            converted = checkpoint_filter_fn(raw, self.backbone)
            self.backbone.load_state_dict(converted, strict=True)
            del raw, converted
        self.backbone.set_input_size(img_size=(266, 266))
        self.backbone.set_grad_checkpointing(grad_checkpointing)

        dim = self.backbone.embed_dim
        self.intermediate_indices = [2, 5, 8, 11]
        self.syndrome = nn.ModuleList(
            [ConvBlock(6, 32), ConvBlock(32, 64, 2), ConvBlock(64, 96, 2), ConvBlock(96, 128, 2)]
        )
        self.rgb_projections = nn.ModuleList(nn.Conv2d(dim, 64, 1) for _ in range(4))
        self.fusions = nn.ModuleList(
            [
                ConvBlock(32 + 64 + 64, 64),
                ConvBlock(64 + 64 + 64, 64),
                ConvBlock(96 + 64 + 64, 64),
                ConvBlock(128 + 64, 64),
            ]
        )
        self.head = nn.Conv2d(64, 1, 1)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @staticmethod
    def align_feature(feature, target_hw, image_hw, padded_hw):
        ih, iw = image_hw
        feature = F.interpolate(feature, size=padded_hw, mode="bilinear", align_corners=False)
        feature = feature[:, :, :ih, :iw]
        return F.interpolate(feature, size=target_hw, mode="bilinear", align_corners=False)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 9:
            raise ValueError("Expected Bx9xHxW [RGB, |syndrome backprojection|, square]")
        height, width = inputs.shape[-2:]
        if (height, width) != (256, 256):
            raise ValueError("Phase 2 ViT-B localizer expects fixed 256x256 inputs")
        rgb = (inputs[:, :3] - self.rgb_mean) / self.rgb_std
        ph, pw = (-height) % 14, (-width) % 14
        rgb = F.pad(rgb, (0, pw, 0, ph), mode="replicate")
        feats = self.backbone.forward_intermediates(
            rgb,
            indices=self.intermediate_indices,
            norm=True,
            output_fmt="NCHW",
            intermediates_only=True,
        )
        syndrome = inputs[:, 3:]
        local = []
        for block in self.syndrome:
            syndrome = block(syndrome)
            local.append(syndrome)
        fused = None
        for i in reversed(range(4)):
            rgb_feature = self.rgb_projections[i](feats[i])
            rgb_feature = self.align_feature(
                rgb_feature, local[i].shape[-2:], (height, width), (height + ph, width + pw)
            )
            parts = [local[i], rgb_feature]
            if fused is not None:
                parts.append(
                    F.interpolate(
                        fused, size=local[i].shape[-2:], mode="bilinear", align_corners=False
                    )
                )
            fused = self.fusions[i](torch.cat(parts, 1))
        return self.head(fused)


class ChannelBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.c = c
        self.norm1 = nn.LayerNorm(c)
        self.norm2 = nn.LayerNorm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.depth = nn.Conv2d(3 * c, 3 * c, 3, padding=1, groups=3 * c)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Conv2d(c, c, 1)
        self.ff1 = nn.Conv2d(c, 4 * c, 1)
        self.ffdepth = nn.Conv2d(4 * c, 4 * c, 3, padding=1, groups=4 * c)
        self.ff2 = nn.Conv2d(2 * c, c, 1)

    def norm(self, x, layer):
        return layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.depth(self.qkv(self.norm(x, self.norm1))).chunk(3, dim=1)
        q, k, v = [z.reshape(b, self.heads, c // self.heads, h * w) for z in (q, k, v)]
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        x = x + self.proj((attn @ v).reshape(b, c, h, w))
        a, b = self.ffdepth(self.ff1(self.norm(x, self.norm2))).chunk(2, dim=1)
        return x + self.ff2(F.gelu(a) * b)


class ReconstructionTransformer(nn.Module):
    """Compact channel-attention Transformer used by the two-stage Phase 3 RNet."""

    def __init__(self, input_nc, output_function):
        super().__init__()
        self.stem = nn.Conv2d(input_nc, 32, 3, padding=1)
        self.enc1 = nn.Sequential(ChannelBlock(32), ChannelBlock(32))
        self.down1 = nn.Conv2d(32, 64, 4, 2, 1)
        self.enc2 = nn.Sequential(ChannelBlock(64), ChannelBlock(64))
        self.down2 = nn.Conv2d(64, 128, 4, 2, 1)
        self.enc3 = nn.Sequential(ChannelBlock(128), ChannelBlock(128))
        self.down3 = nn.Conv2d(128, 256, 4, 2, 1)
        self.mid = nn.Sequential(*[ChannelBlock(256, 8) for _ in range(3)])
        self.up3 = nn.Conv2d(256 + 128, 128, 1)
        self.dec3 = ChannelBlock(128)
        self.up2 = nn.Conv2d(128 + 64, 64, 1)
        self.dec2 = ChannelBlock(64)
        self.up1 = nn.Conv2d(64 + 32, 32, 1)
        self.dec1 = ChannelBlock(32)
        self.head = nn.Conv2d(32, 3, 3, padding=1)
        self.activation = output_function()

    def up(self, x, skip, proj, block):
        return block(
            proj(
                torch.cat(
                    [
                        F.interpolate(
                            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ],
                    1,
                )
            )
        )

    def forward(self, x):
        a = self.enc1(self.stem(x))
        b = self.enc2(self.down1(a))
        c = self.enc3(self.down2(b))
        d = self.mid(self.down3(c))
        d = self.up(d, c, self.up3, self.dec3)
        d = self.up(d, b, self.up2, self.dec2)
        d = self.up(d, a, self.up1, self.dec1)
        return self.activation(self.head(d))

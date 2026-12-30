"""CNN and DINOv2 ViT-B/14 localizers, syndrome branch, and two-stage channel-attention reconstruction modules."""

from embedding import UnetGenerator
import torch
import torch.nn.functional as F
from torch import nn


class LNet(nn.Module):
    def __init__(self, input_nc=9, output_nc=1):
        super().__init__()
        # Direct concatenation of I_atk (3) + |f_syn| (3) + |f_syn|^2 (3) = 9 channels.
        # Uses Identity output_function to emit raw logits.
        self.backbone = UnetGenerator(
            input_nc=input_nc, output_nc=output_nc, num_downs=5, output_function=nn.Identity
        )

    def forward(self, concat_input):
        return self.backbone(concat_input)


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
    def __init__(self):
        super().__init__()
        import timm
        from timm.layers import set_fused_attn

        set_fused_attn(False)
        name = "vit_base_patch14_dinov2.lvd142m"
        self.backbone = timm.create_model(
            name, pretrained=False, num_classes=0, dynamic_img_size=True
        )
        self.backbone.set_input_size(img_size=(266, 266))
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
        # Undo padding in image coordinates before multiscale fusion.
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


def back_project_syndrome(syndrome, H_net):
    if isinstance(H_net, nn.DataParallel):
        H_module = H_net.module
    else:
        H_module = H_net
    if hasattr(H_module, "get_weight"):
        weight = H_module.get_weight()
    elif hasattr(H_module, "linear"):
        weight = H_module.linear.weight.view(8, 3, 2, 2)
    elif hasattr(H_module, "conv"):
        weight = H_module.conv.weight
    else:
        raise AttributeError("Cannot find weight in H_Network")
    return F.conv_transpose2d(syndrome, weight, stride=2, padding=0)


def reconstruct(images_atk, mask, syndrome_target, H, RNet1, RNet2, residual_scale=0.1):
    """Two-stage realization of Eq. (7); pixels outside mask are exactly preserved.

    H is frozen, but its operations stay in the autograd graph so that the
    algebraic loss and refinement feature can train both RNet stages.
    """
    images_masked = images_atk * (1.0 - mask)
    hallucinated = RNet1(torch.cat((images_masked, mask), dim=1))
    coarse = images_masked + hallucinated * mask
    hint = back_project_syndrome(H(coarse) - syndrome_target, H)
    delta = residual_scale * RNet2(torch.cat((coarse, hint), dim=1))
    replacement = (coarse + delta).clamp(0.0, 1.0)
    # Clamp only the synthesized region so authentic background pixels stay untouched.
    reconstructed = images_atk * (1.0 - mask) + replacement * mask
    return reconstructed, coarse, hint

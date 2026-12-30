"""Watermark embedding and ownership modules shared by both model families."""

import functools

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrizations


def _output_activation(output_function):
    """Honor the requested output contract; Identity returns raw logits.

    Activations have no parameters, so this preserves existing checkpoint keys.
    """
    if output_function is None:
        return nn.Identity()
    if isinstance(output_function, nn.Module):
        return output_function
    activation = output_function()
    if not isinstance(activation, nn.Module):
        raise TypeError("output_function must construct an nn.Module")
    return activation


class UnetGenerator(nn.Module):
    def __init__(
        self,
        input_nc,
        output_nc,
        num_downs,
        ngf=64,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
        output_function=nn.Sigmoid,
        requires_grad=True,
    ):
        super().__init__()
        # construct unet structure
        unet_block = UnetSkipConnectionBlock(
            ngf * 8, ngf * 8, input_nc=None, submodule=None, norm_layer=norm_layer, innermost=True
        )
        for i in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(
                ngf * 8,
                ngf * 8,
                input_nc=None,
                submodule=unet_block,
                norm_layer=norm_layer,
                use_dropout=use_dropout,
            )
        unet_block = UnetSkipConnectionBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            output_nc,
            ngf,
            input_nc=input_nc,
            submodule=unet_block,
            outermost=True,
            norm_layer=norm_layer,
            output_function=output_function,
        )

        self.model = unet_block

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, input):

        # x = self.model(input)
        # x_n = gaussian_noise(x.data, 0, 0.1)

        # return x_n
        return self.model(input)


class UnetSkipConnectionBlock(nn.Module):
    def __init__(
        self,
        outer_nc,
        inner_nc,
        input_nc=None,
        submodule=None,
        outermost=False,
        innermost=False,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
        output_function=nn.Sigmoid,
    ):
        super().__init__()
        self.outermost = outermost
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        # if norm_layer == 'nn.BatchNorm2d':
        #     use_bias = norm_layer.func == nn.InstanceNorm2d
        #     norm_layer =
        # else:
        #     use_bias = norm_layer == nn.InstanceNorm2d

        if input_nc is None:
            input_nc = outer_nc
        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, _output_activation(output_function)]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(
                inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]

            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            return torch.cat([x, self.model(x)], 1)


class H_Network(nn.Module):
    def __init__(self):
        super().__init__()
        # Use Linear to guarantee 2D orthogonality constraints are applied correctly
        # Input: 3 channels * 2x2 kernel = 12 features
        # Output: 8 features
        # Bias=False ensures purely linear mapping
        self.linear = nn.Linear(12, 8, bias=False)

        # Apply orthogonal constraint on (8, 12) matrix
        # This ensures rows are orthogonal: W W^T = I
        parametrizations.orthogonal(self.linear, "weight")

    def forward(self, x):
        # x: [B, 3, H, W]
        # Reshape linear weight (8, 12) to conv kernel (8, 3, 2, 2)
        # 12 = 3 * 2 * 2 (In * K * K)
        w = self.linear.weight.view(8, 3, 2, 2)

        # Use functional conv2d with the orthogonal weight
        return F.conv2d(x, w, stride=2, padding=0)

    def get_weight(self):
        """Helper to get the reshaped 4D weight tensor"""
        return self.linear.weight.view(8, 3, 2, 2)


class G_Network(nn.Module):
    def __init__(self, message_length=128):
        super().__init__()
        self.fc = nn.Linear(message_length, 128 * 4 * 4)

        def make_block(in_c, out_c):
            return nn.ModuleDict(
                {
                    "main": nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1),
                    "shortcut_conv": nn.Conv2d(in_c, out_c, kernel_size=1),
                }
            )

        self.block1 = make_block(128, 64)
        self.block2 = make_block(64, 32)
        self.block3 = make_block(32, 16)
        self.block4 = make_block(16, 16)
        self.block5 = make_block(16, 16)
        # Output 8 channels to match H_Network
        self.final_proj = nn.Conv2d(16, 8, kernel_size=3, padding=1)

    def forward(self, m):
        x = self.fc(m)
        x = x.view(-1, 128, 4, 4)

        def run_block(x, block):
            main = block["main"](x)
            shortcut = F.interpolate(x, scale_factor=2)
            shortcut = block["shortcut_conv"](shortcut)
            return F.relu(main + shortcut)

        x = run_block(x, self.block1)
        x = run_block(x, self.block2)
        x = run_block(x, self.block3)
        x = run_block(x, self.block4)
        x = run_block(x, self.block5)
        # 去掉GNet 的激活函数，直接返回线性映射结果
        x = self.final_proj(x) * 0.1
        return x


class MLP_Network(nn.Module):
    """
    Refactored MLP to generate spatial watermark features.
    Uses Transpose Convolutions instead of FC reshape.
    Input: Message m [B, 128]
    Output: Feature Map [B, 1, 256, 256]
    """

    def __init__(self, message_length=128):
        super().__init__()
        # Initial projection: 128 -> 128*4*4
        self.fc = nn.Linear(message_length, 128 * 4 * 4)

        # Upsampling blocks: 4x4 -> 256x256 (6 upsamples)
        self.deconv = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(128, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # 64x64 -> 128x128
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            # 128x128 -> 256x256
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            # No activation at the end to allow full range, or Tanh/Sigmoid if needed.
            # Usually raw features are better for concatenation.
        )

    def forward(self, m):
        x = self.fc(m)
        x = x.view(-1, 128, 4, 4)
        x = self.deconv(x)
        return x


class Decoder(nn.Module):
    """
    Enhanced Decoder with Residual Blocks for better feature extraction.
    Structure: Conv -> ResBlocks -> GlobalPool -> Linear
    """

    def __init__(self, message_length=128):
        super().__init__()

        def make_res_block(channels):
            return nn.Sequential(
                nn.Conv2d(channels, channels, 3, 1, 1),
                nn.BatchNorm2d(channels),
                nn.ReLU(True),
                nn.Conv2d(channels, channels, 3, 1, 1),
                nn.BatchNorm2d(channels),
            )

        class ResBlock(nn.Module):
            def __init__(self, channels):
                super(ResBlock, self).__init__()
                self.block = make_res_block(channels)
                self.relu = nn.ReLU(True)

            def forward(self, x):
                return self.relu(x + self.block(x))

        self.net = nn.Sequential(
            # Input: 3x256x256
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # Downsample 1: 64x128x128
            nn.Conv2d(64, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # ResBlocks
            ResBlock(64),
            ResBlock(64),
            # Downsample 2: 128x64x64
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # ResBlocks
            ResBlock(128),
            ResBlock(128),
            # Downsample 3: 256x32x32
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # ResBlocks
            ResBlock(256),
            ResBlock(256),
            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.linear = nn.Linear(256, message_length)

    def forward(self, x):
        feat = self.net(x)
        feat = feat.view(feat.size(0), -1)
        out = self.linear(feat)
        return out

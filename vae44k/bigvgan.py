# Copyright (c) 2024 NVIDIA CORPORATION. Licensed under the MIT license.
# Adapted from https://github.com/jik876/hifi-gan and ComfyUI PR #16825.
import torch
import torch.nn as nn

from comfy.ldm.mmaudio.vae.activations import Snake, SnakeBeta
from comfy.ldm.mmaudio.vae.alias_free_torch import Activation1d
from comfy.ops import disable_weight_init as ops


class AMPBlock(nn.Module):
    def __init__(self, channels, kernel, dilations, activation, resblock):
        super().__init__()
        convs = nn.ModuleList(
            ops.Conv1d(
                channels, channels, kernel, dilation=d, padding=(kernel - 1) * d // 2
            )
            for d in dilations
        )
        self.paired = resblock == "1"
        if self.paired:
            self.convs1 = convs
            self.convs2 = nn.ModuleList(
                ops.Conv1d(channels, channels, kernel, padding=kernel // 2)
                for _ in dilations
            )
        elif resblock == "2":
            self.convs = convs
        else:
            raise ValueError(f"Unknown BigVGAN resblock {resblock}")
        count = len(dilations) * (2 if self.paired else 1)
        self.activations = nn.ModuleList(activation(channels) for _ in range(count))

    def forward(self, x):
        if self.paired:
            for i, (conv1, conv2) in enumerate(zip(self.convs1, self.convs2)):
                h = conv1(self.activations[2 * i](x))
                x = x + conv2(self.activations[2 * i + 1](h))
        else:
            for conv, act in zip(self.convs, self.activations):
                x = x + conv(act(x))
        return x


class BigVGAN(nn.Module):
    """The K6 vocoder has configurable dilation lists, final bias and clipping."""

    def __init__(self, config):
        super().__init__()
        snake = {"snake": Snake, "snakebeta": SnakeBeta}[config["activation"]]

        def activation(channels):
            return Activation1d(
                snake(channels, alpha_logscale=config["snake_logscale"])
            )

        channels = config["upsample_initial_channel"]
        self.conv_pre = ops.Conv1d(config["num_mels"], channels, 7, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        self.num_kernels = len(config["resblock_kernel_sizes"])
        for rate, kernel in zip(
            config["upsample_rates"], config["upsample_kernel_sizes"], strict=True
        ):
            self.ups.append(
                nn.ModuleList(
                    [
                        ops.ConvTranspose1d(
                            channels,
                            channels // 2,
                            kernel,
                            rate,
                            padding=(kernel - rate) // 2,
                        )
                    ]
                )
            )
            channels //= 2
            for size, dilations in zip(
                config["resblock_kernel_sizes"],
                config["resblock_dilation_sizes"],
                strict=True,
            ):
                self.resblocks.append(
                    AMPBlock(channels, size, dilations, activation, config["resblock"])
                )

        self.activation_post = activation(channels)
        self.conv_post = ops.Conv1d(
            channels, 1, 7, padding=3, bias=config.get("use_bias_at_final", True)
        )
        self.use_tanh_at_final = config.get("use_tanh_at_final", True)

    def forward(self, x):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up[0](x)
            first = i * self.num_kernels
            y = self.resblocks[first](x)
            for j in range(1, self.num_kernels):
                y += self.resblocks[first + j](x)
            x = y / self.num_kernels
        x = self.conv_post(self.activation_post(x))
        return torch.tanh(x) if self.use_tanh_at_final else x.clamp(-1, 1)

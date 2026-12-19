"""KVAE-3D 2.0 t4s16, the causal video VAE of Kandinsky 6 VideoSR, as a native VAE.

Frames stream through in segments of one frame and then four, so the convolutions
carry the causal state between segments in a dict created by each call.
"""

import json
import math

import torch
import torch.nn.functional as F
from torch import nn

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.storage
import comfy.utils
import folder_paths
from comfy.ldm.wan.vae import RMS_norm
from comfy_api.latest import io

ops = comfy.ops.disable_weight_init


class CausalConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1, 1), **kw):
        super().__init__()
        self.prefix = kernel_size[0] - 1
        self.carry = kernel_size[0] - stride[0]
        self.conv = ops.Conv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=(0, kernel_size[1] // 2, kernel_size[2] // 2),
            **kw,
        )

    def forward(self, x, cache):
        past = cache.get(self)
        if past is None:
            past = x[:, :, :1].expand(-1, -1, self.prefix, -1, -1)
        x = torch.cat([past, x], dim=2)
        cache[self] = x[:, :, x.shape[2] - self.carry :].clone()
        return self.conv(x)


class SpatialNorm3D(nn.Module):
    def __init__(self, channels, z_channels, **kw):
        super().__init__()
        self.norm_layer = RMS_norm(channels, images=False)
        self.conv_y = ops.Conv3d(z_channels, channels, 1, **kw)
        self.conv_b = ops.Conv3d(z_channels, channels, 1, **kw)

    def forward(self, x, z):
        size = (z.shape[2], *x.shape[3:])
        x = self.norm_layer(x)
        x.mul_(F.interpolate(self.conv_y(z), size=size, mode="nearest"))
        return x.add_(F.interpolate(self.conv_b(z), size=size, mode="nearest"))


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, norm, **kw):
        super().__init__()
        self.norm1 = norm(in_channels)
        self.conv1 = CausalConv3d(in_channels, out_channels, (3, 3, 3), **kw)
        self.norm2 = norm(out_channels)
        self.conv2 = CausalConv3d(out_channels, out_channels, (3, 3, 3), **kw)
        self.nin_shortcut = (
            ops.Conv3d(in_channels, out_channels, 1, **kw)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, cache, *z):
        h = self.conv1(F.silu(self.norm1(x, *z), inplace=True), cache)
        h = self.conv2(F.silu(self.norm2(h, *z), inplace=True), cache)
        return self.nin_shortcut(x) + h


class Downsample(nn.Module):
    def __init__(self, channels, temporal, **kw):
        super().__init__()
        out = channels * 2
        self.spatial_conv = ops.Conv3d(
            channels, out, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), **kw
        )
        self.temporal_conv = nn.ModuleList(
            [
                CausalConv3d(out, out, (2, 1, 1), **kw),
                CausalConv3d(out, out, (2, 1, 1), stride=(2, 1, 1), **kw),
            ]
            if temporal
            else []
        )
        self.linear = ops.Conv3d(out, out, 1, **kw)

    def forward(self, x, cache):
        b, c, t, h, w = x.shape
        pooled = x.reshape(b, c, t, h // 2, 2, w // 2, 2).mean(-1)
        x = self.spatial_conv(x) + pooled.movedim(4, 2).flatten(1, 2)
        if self.temporal_conv:
            pooled = x if t == 1 else (x[:, :, ::2] + x[:, :, 1::2]) / 2
            for conv in self.temporal_conv:
                x = conv(x, cache)
            x = x + pooled
        return self.linear(x)


class Upsample(nn.Module):
    def __init__(self, channels, temporal, **kw):
        super().__init__()
        self.temporal_conv = (
            CausalConv3d(channels, channels, (3, 1, 1), **kw) if temporal else None
        )
        self.spatial_conv = ops.Conv3d(
            channels, channels, (1, 3, 3), padding=(0, 1, 1), **kw
        )
        self.linear = ops.Conv3d(channels, channels, 1, **kw)

    def forward(self, x, cache):
        if self.temporal_conv is not None:
            # the first latent yields a single frame, the others four
            if self.temporal_conv in cache:
                x = x.repeat_interleave(2, dim=2)
            x = x + self.temporal_conv(x, cache)
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.linear(x + self.spatial_conv(x))


class Encoder(nn.Module):
    def __init__(
        self, ch, ch_mult, num_res_blocks, in_channels, z_channels, time_levels, **kw
    ):
        super().__init__()
        widths = [round(ch * mult) for mult in ch_mult]

        def norm(channels):
            return RMS_norm(channels, images=False)

        self.conv_in = CausalConv3d(in_channels, widths[0], (3, 3, 3), **kw)
        self.down = nn.ModuleList()
        width = widths[0]
        for i, out in enumerate(widths):
            level = nn.Module()
            level.block = nn.ModuleList(
                ResnetBlock3D(width if j == 0 else out, out, norm, **kw)
                for j in range(num_res_blocks)
            )
            width = out
            if i < len(widths) - 1:
                level.downsample = Downsample(width, i in time_levels, **kw)
                width *= 2
            self.down.append(level)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(width, width, norm, **kw)
        self.mid.block_2 = ResnetBlock3D(width, width, norm, **kw)
        self.norm_out = norm(width)
        self.conv_out = CausalConv3d(width, 2 * z_channels, (3, 3, 3), **kw)

    def forward(self, x, cache):
        x = self.conv_in(x, cache)
        for level in self.down:
            for block in level.block:
                x = block(x, cache)
            if hasattr(level, "downsample"):
                x = level.downsample(x, cache)
        x = self.mid.block_2(self.mid.block_1(x, cache), cache)
        return self.conv_out(F.silu(self.norm_out(x)), cache)


class Decoder(nn.Module):
    def __init__(
        self, ch, ch_mult, num_res_blocks, out_channels, z_channels, time_levels, **kw
    ):
        super().__init__()
        widths = [round(ch * mult) for mult in ch_mult]

        def norm(channels):
            return SpatialNorm3D(channels, z_channels, **kw)

        width = widths[-1]
        self.conv_in = CausalConv3d(z_channels, width, (3, 3, 3), **kw)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(width, width, norm, **kw)
        self.mid.block_2 = ResnetBlock3D(width, width, norm, **kw)
        self.up = nn.ModuleList()
        for i, out in reversed(list(enumerate(widths))):
            level = nn.Module()
            level.block = nn.ModuleList(
                ResnetBlock3D(width if j == 0 else out, out, norm, **kw)
                for j in range(num_res_blocks + 1)
            )
            width = out
            if i > 0:
                level.upsample = Upsample(width, i in time_levels, **kw)
            self.up.insert(0, level)
        self.norm_out = norm(width)
        self.conv_out = CausalConv3d(width, out_channels, (3, 3, 3), **kw)

    def forward(self, z, cache):
        x = self.conv_in(z, cache)
        x = self.mid.block_2(self.mid.block_1(x, cache, z), cache, z)
        for level in reversed(self.up):
            for block in level.block:
                x = block(x, cache, z)
            if hasattr(level, "upsample"):
                x = level.upsample(x, cache)
        return self.conv_out(F.silu(self.norm_out(x, z)), cache)


class KVAE(nn.Module):
    comfy_has_chunked_io = True

    def __init__(self, config, **kw):
        super().__init__()
        self.scaling_factor = config["scaling_factor"]
        start = config["temporal_compress_start_level"]
        stages = round(math.log2(config["temporal_compress_times"]))
        last = len(config["decoder_ch_mult"]) - start
        self.encoder = Encoder(
            config["ch"],
            config["ch_mult"],
            config["num_res_blocks"],
            config["in_channels"],
            config["z_channels"],
            range(start, start + stages),
            **kw,
        )
        self.decoder = Decoder(
            config["decoder_ch"],
            config["decoder_ch_mult"],
            config["num_res_blocks"],
            config["out_channels"],
            config["z_channels"],
            range(last - stages, last),
            **kw,
        )

    def encode(self, x, device=None):
        cache, out = {}, []
        for start in (0, *range(1, x.shape[2], 4)):
            mm.throw_exception_if_processing_interrupted()
            frames = x[:, :, start : start + (4 if start else 1)]
            frames = frames.to(x.device if device is None else device)
            if start and frames.shape[2] < 4:
                last = frames[:, :, -1:].expand(-1, -1, 4 - frames.shape[2], -1, -1)
                frames = torch.cat([frames, last], dim=2)
            out.append(self.encoder(frames, cache).chunk(2, dim=1)[0])
        return torch.cat(out, dim=2) * self.scaling_factor

    def decode_output_shape(self, shape):
        b, _, t, h, w = shape
        return (b, 3, 4 * t - 3, 16 * h, 16 * w)

    def decode(self, z, output_buffer=None):
        if output_buffer is None:
            output_buffer = torch.empty(
                self.decode_output_shape(z.shape),
                device=mm.intermediate_device(),
                dtype=z.dtype,
            )
        cache, start = {}, 0
        for latent in (z / self.scaling_factor).split(1, dim=2):
            mm.throw_exception_if_processing_interrupted()
            frames = self.decoder(latent, cache)
            output_buffer[:, :, start : start + frames.shape[2]] = frames
            start += frames.shape[2]
        return output_buffer


# Released KVAE-3D 2.0 t4s16 settings, used when a file embeds none.
RELEASED_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,
    "z_channels": 64,
    "ch": 128,
    "ch_mult": [0.125, 1, 2, 4, 8],
    "decoder_ch": 256,
    "decoder_ch_mult": [0.0625, 1, 2, 4, 8],
    "num_res_blocks": 2,
    "temporal_compress_times": 4,
    "temporal_compress_start_level": 1,
    "scaling_factor": 0.910344004631042,
}


def load_kvae(sd, metadata):
    if "decoder.norm_out.norm_layer.gamma" not in sd:
        raise ValueError("Select a Kandinsky VideoSR VAE.")
    config = RELEASED_CONFIG
    if metadata and "kandinsky_sr.kvae" in metadata:
        config = json.loads(metadata["kandinsky_sr.kvae"])
    vae = comfy.sd.VAE(no_init=True)
    vae.latent_channels = config["z_channels"]
    vae.latent_dim = 3
    vae.output_channels = 3
    vae.working_dtypes = [torch.bfloat16, torch.float32]
    vae.upscale_ratio = (lambda a: max(0, a * 4 - 3), 16, 16)
    vae.upscale_index_formula = (4, 16, 16)
    vae.downscale_ratio = (lambda a: max(0, math.ceil((a + 3) / 4)), 16, 16)
    vae.downscale_index_formula = (4, 16, 16)
    vae.process_input = lambda image: image * (255 / 128) - 1.0
    vae.process_output = lambda image: image.add_(1.0).mul_(128 / 255).clamp_(0.0, 1.0)
    vae.crop_input = True
    vae.handles_tiling = vae.disable_offload = vae.not_video = False
    vae.size = vae.pad_channel_value = vae.extra_1d_channel = vae.format_encoded = None
    vae.audio_sample_rate = 44100
    vae.memory_used_encode = lambda shape, dtype: (
        2**29 + shape[3] * shape[4] * 1565 * mm.dtype_size(dtype)
    )
    vae.memory_used_decode = lambda shape, dtype: (
        2**29
        + 256
        * shape[3]
        * shape[4]
        * (2700 + 990 * min(5, 4 * shape[2] - 3))
        * mm.dtype_size(dtype)
    )
    vae.device = mm.vae_device()
    vae.vae_dtype = mm.vae_dtype(vae.device, vae.working_dtypes)
    vae.output_device = mm.intermediate_device()
    model = KVAE(config, dtype=vae.vae_dtype).to(vae.vae_dtype)
    mm.archive_model_dtypes(model)
    # attribute access on purpose: main.py rebinds CoreModelPatcher after the imports
    vae.patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=vae.device,
        offload_device=mm.vae_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    model.load_state_dict(sd, strict=True, assign=vae.patcher.is_dynamic())
    if not vae.patcher.is_dynamic():
        model.to(vae.vae_dtype)
    model.current_patcher = vae.patcher
    vae.first_stage_model = model.eval()
    return vae


class VJumpKungKandinsky6VideoSRVAELoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6VideoSRVAELoader",
            display_name="VJUMPKUNG Kandinsky 6 Load VideoSR VAE",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input(
                    "vae_name", options=folder_paths.get_filename_list("vae")
                )
            ],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae_name):
        path = folder_paths.get_full_path_or_raise("vae", vae_name)
        sd, metadata = comfy.utils.load_torch_file(
            path, safe_load=True, return_metadata=True
        )
        return io.NodeOutput(load_kvae(sd, metadata))

"""KVAE-3D-2.0 t4s16: the causal video VAE of Kandinsky 6.0 VSR (64 latent channels, 16x spatial, 4x temporal).

Ported from the reference's cached model (kandinskylab/kandinsky-video-sr,
src/kandinsky_sr/core/components/video_kvae/). Clips are encoded and decoded in temporal segments; the causal state of
each segment lives in a dict created by the top-level call and passed down, keyed by module. The reference encodes in
plain bf16 and decodes under bf16 autocast, which keeps the decoder's norms and residual stream in float32 while its
convolutions run in bf16: the decoder below does the same explicitly.
"""

import json
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils

log = logging.getLogger("KandinskySR")
ops = comfy.ops.disable_weight_init


def _conv(conv, x, cache):
    # exact path: the module's own conv call with its weights cast once per decode/encode call and kept in the call's
    # cache; under dynamic VRAM a staged weight can be evicted by the activations and streamed again every segment
    held = cache.setdefault("w", {})
    if conv not in held:
        weight, bias, stream = comfy.ops.cast_bias_weight(conv, x, offloadable=True)
        # a resident parameter is held as it is; a cast or a staged (evictable) weight is copied
        held[conv] = (
            weight if weight is conv.weight else weight.clone(),
            bias if bias is None or bias is conv.bias else bias.clone(),
        )
        comfy.ops.uncast_bias_weight(conv, weight, bias, stream)
    return conv._conv_forward(x, *held[conv])


class CausalConv3d(nn.Module):
    # zero spatial padding, causal temporal padding seeded with copies of the first frame; segment state in `cache`
    def __init__(
        self, chan_in, chan_out, kernel_size, stride=(1, 1, 1), dtype=None, device=None
    ):
        super().__init__()
        kernel_size = (
            (kernel_size,) * 3 if isinstance(kernel_size, int) else kernel_size
        )
        self.time_kernel = kernel_size[0]
        self.time_pad = kernel_size[0] - 1
        self.spatial_pad = kernel_size[1] // 2
        self.t_stride = stride[0]
        self.dtype = dtype
        self.conv = ops.Conv3d(
            chan_in, chan_out, kernel_size, stride=stride, dtype=dtype, device=device
        )

    def forward(self, x, cache):
        t_out = (x.shape[2] + 1) // 2 if self.t_stride == 2 else x.shape[2]
        out = torch.empty(
            (x.shape[0], self.conv.out_channels, t_out, *x.shape[3:]),
            dtype=x.dtype,
            device=x.device,
        )
        p = self.spatial_pad
        if p:
            x = F.pad(x, (p, p, p, p, 0, 0))
        padding = cache.get(self)
        if padding is None:
            padding = x[:, :, :1].expand(-1, -1, self.time_pad, -1, -1)
        # the frames that read the padding go through their own conv call, as in the reference
        offset_out = math.ceil(padding.shape[2] / self.t_stride)
        offset_in = offset_out * self.t_stride - padding.shape[2]
        if offset_out > 0:
            head = torch.cat(
                [padding, x[:, :, : offset_in + self.time_kernel - self.t_stride]],
                dim=2,
            )
            out[:, :, :offset_out] = _conv(self.conv, head.to(self.dtype), cache)
        if offset_out < t_out:
            out[:, :, offset_out:] = _conv(
                self.conv, x[:, :, offset_in:].to(self.dtype), cache
            )
        pad_offset = (
            offset_in
            + self.t_stride
            * math.trunc((x.shape[2] - offset_in - self.time_kernel) / self.t_stride)
            + self.t_stride
        )
        if pad_offset < 0:
            cache[self] = torch.cat([padding[:, :, pad_offset:], x], dim=2)
        else:
            cache[self] = x[:, :, pad_offset:].clone()
        return out


class RMSNorm(nn.Module):
    def __init__(self, channels, dtype=None, device=None):
        super().__init__()
        self.scale = channels**0.5
        self.gamma = nn.Parameter(
            torch.empty((channels, 1, 1, 1), dtype=dtype, device=device)
        )

    def forward(self, x):
        return (
            F.normalize(x, dim=1) * self.scale * comfy.ops.cast_to_input(self.gamma, x)
        )


class SpatialNorm3D(nn.Module):
    # RMSNorm modulated by the latent: norm(f) * conv_y(zq) + conv_b(zq), zq resized to f by nearest
    def __init__(self, f_channels, zq_channels, dtype=None, device=None):
        super().__init__()
        self.norm_layer = RMSNorm(f_channels, dtype=dtype, device=device)
        self.conv_y = ops.Conv3d(
            zq_channels, f_channels, kernel_size=1, dtype=dtype, device=device
        )
        self.conv_b = ops.Conv3d(
            zq_channels, f_channels, kernel_size=1, dtype=dtype, device=device
        )

    def forward(self, f, zq, first, cache):
        if first:
            # the first frame stands alone, the others resize as one block
            zq_first = F.interpolate(
                zq[:, :, :1], size=(1, *f.shape[-2:]), mode="nearest"
            )
            if zq.shape[2] > 1:
                zq_rest = F.interpolate(
                    zq[:, :, 1:], size=(f.shape[2] - 1, *f.shape[-2:]), mode="nearest"
                )
                zq = torch.cat([zq_first, zq_rest], dim=2)
            else:
                zq = zq_first
        else:
            zq = F.interpolate(zq, size=f.shape[-3:], mode="nearest")
        norm_f = self.norm_layer(f)
        norm_f.mul_(_conv(self.conv_y, zq, cache))
        norm_f.add_(_conv(self.conv_b, zq, cache))
        return norm_f


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, zq_ch=None, dtype=None, device=None):
        super().__init__()
        self.dtype = dtype
        if zq_ch is None:
            self.norm1 = RMSNorm(in_channels, dtype=dtype, device=device)
            self.norm2 = RMSNorm(out_channels, dtype=dtype, device=device)
        else:
            self.norm1 = SpatialNorm3D(in_channels, zq_ch, dtype=dtype, device=device)
            self.norm2 = SpatialNorm3D(out_channels, zq_ch, dtype=dtype, device=device)
        self.conv1 = CausalConv3d(
            in_channels, out_channels, 3, dtype=dtype, device=device
        )
        self.conv2 = CausalConv3d(
            out_channels, out_channels, 3, dtype=dtype, device=device
        )
        if in_channels != out_channels:
            self.nin_shortcut = ops.Conv3d(
                in_channels, out_channels, kernel_size=1, dtype=dtype, device=device
            )
        else:
            self.nin_shortcut = None

    def forward(self, x, cache, zq=None, first=False):
        h = self.norm1(x) if zq is None else self.norm1(x, zq, first, cache)
        h = self.conv1(F.silu(h, inplace=True), cache)
        h = self.norm2(h) if zq is None else self.norm2(h, zq, first, cache)
        h = self.conv2(F.silu(h, inplace=True), cache)
        if self.nin_shortcut is not None:
            x = _conv(self.nin_shortcut, x.to(self.dtype), cache)
        return x + h


class Downsample(nn.Module):
    # pixel-unshuffle mean + stride-2 conv; on temporal levels also first-frame-kept average + two causal convs
    def __init__(self, in_channels, compress_time, dtype=None, device=None):
        super().__init__()
        out_channels = in_channels * 2
        self.compress_time = compress_time
        self.spatial_conv = ops.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(1, 3, 3),
            stride=(1, 2, 2),
            padding=(0, 1, 1),
            dtype=dtype,
            device=device,
        )
        if compress_time:
            self.temporal_conv = nn.Sequential(
                CausalConv3d(
                    out_channels, out_channels, (2, 1, 1), dtype=dtype, device=device
                ),
                CausalConv3d(
                    out_channels,
                    out_channels,
                    (2, 1, 1),
                    stride=(2, 1, 1),
                    dtype=dtype,
                    device=device,
                ),
            )
        self.linear = ops.Conv3d(
            out_channels, out_channels, kernel_size=1, dtype=dtype, device=device
        )

    def forward(self, x, cache, first):
        b, c, t, h, w = x.shape
        pxs = (
            x.reshape(b, c, t, h // 2, 2, w // 2, 2)
            .mean(dim=-1)
            .permute(0, 1, 4, 2, 3, 5)
            .reshape(b, c * 2, t, h // 2, w // 2)
        )
        x = self.spatial_conv(x) + pxs
        if self.compress_time:
            b, c, t, h, w = x.shape
            frames = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, c, t)
            if first:
                interp = (
                    torch.cat(
                        [frames[..., :1], F.avg_pool1d(frames[..., 1:], 2, 2)], dim=-1
                    )
                    if t > 1
                    else frames[..., :1]
                )
            else:
                interp = F.avg_pool1d(frames, 2, 2)
            interp = interp.reshape(b, h, w, c, -1).permute(0, 3, 4, 1, 2)
            x = self.temporal_conv[1](self.temporal_conv[0](x, cache), cache) + interp
        return self.linear(x)


class Upsample(nn.Module):
    # optional temporal x2 (frame repeat + causal conv residual), then nearest x2 + conv residual, then a 1x1 conv
    def __init__(self, channels, compress_time, dtype=None, device=None):
        super().__init__()
        self.dtype = dtype
        self.compress_time = compress_time
        self.spatial_conv = ops.Conv3d(
            channels,
            channels,
            kernel_size=(1, 3, 3),
            padding=(0, 1, 1),
            dtype=dtype,
            device=device,
        )
        if compress_time:
            self.temporal_conv = CausalConv3d(
                channels, channels, (3, 1, 1), dtype=dtype, device=device
            )
        self.linear = ops.Conv3d(
            channels, channels, kernel_size=1, dtype=dtype, device=device
        )

    def forward(self, x, cache, first):
        if self.compress_time:
            x = x.repeat_interleave(2, dim=2)
            if first:
                x = x[:, :, 1:]
            x = self.temporal_conv(x, cache) + x
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        x.add_(_conv(self.spatial_conv, x.to(self.dtype), cache))
        return _conv(self.linear, x.to(self.dtype), cache).to(x.dtype)


def _blocks(n, block_in, block_out, **kwargs):
    return nn.ModuleList(
        [
            ResnetBlock3D(block_in if i == 0 else block_out, block_out, **kwargs)
            for i in range(n)
        ]
    )


class Encoder3D(nn.Module):
    def __init__(
        self,
        ch,
        ch_mult,
        num_res_blocks,
        in_channels,
        z_channels,
        temporal_compress_times,
        temporal_compress_start_level,
        dtype=None,
        device=None,
    ):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        time_levels = range(
            temporal_compress_start_level,
            int(math.log2(temporal_compress_times)) + temporal_compress_start_level,
        )
        self.conv_in = CausalConv3d(in_channels, round(ch * ch_mult[0]), 3, **kw)
        self.down = nn.ModuleList()
        block_in = round(ch * ch_mult[0])
        for i, mult in enumerate(ch_mult):
            down = nn.Module()
            down.block = _blocks(num_res_blocks, block_in, round(ch * mult), **kw)
            block_in = round(ch * mult)
            if i != len(ch_mult) - 1:
                down.downsample = Downsample(block_in, i in time_levels, **kw)
                block_in *= 2
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(block_in, block_in, **kw)
        self.mid.block_2 = ResnetBlock3D(block_in, block_in, **kw)
        self.norm_out = RMSNorm(block_in, dtype=dtype, device=device)
        self.conv_out = CausalConv3d(block_in, 2 * z_channels, 3, **kw)

    def forward(self, x, cache, first):
        h = self.conv_in(x, cache)
        for down in self.down:
            for block in down.block:
                h = block(h, cache)
            if hasattr(down, "downsample"):
                h = down.downsample(h, cache, first)
        h = self.mid.block_2(self.mid.block_1(h, cache), cache)
        h = self.norm_out(h)
        return self.conv_out(h * torch.sigmoid(h), cache)


class Decoder3D(nn.Module):
    def __init__(
        self,
        ch,
        ch_mult,
        num_res_blocks,
        out_ch,
        z_channels,
        temporal_compress_times,
        temporal_compress_start_level,
        dtype=None,
        device=None,
    ):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        levels = len(ch_mult)
        time_levels = range(
            levels
            - int(math.log2(temporal_compress_times))
            - temporal_compress_start_level,
            levels - temporal_compress_start_level,
        )
        block_in = round(ch * ch_mult[-1])
        self.conv_in = CausalConv3d(z_channels, block_in, 3, **kw)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock3D(block_in, block_in, zq_ch=z_channels, **kw)
        self.mid.block_2 = ResnetBlock3D(block_in, block_in, zq_ch=z_channels, **kw)
        up = []
        for i in reversed(range(levels)):
            level = nn.Module()
            level.block = _blocks(
                num_res_blocks + 1,
                block_in,
                round(ch * ch_mult[i]),
                zq_ch=z_channels,
                **kw,
            )
            block_in = round(ch * ch_mult[i])
            if i != 0:
                level.upsample = Upsample(block_in, i in time_levels, **kw)
            up.insert(0, level)
        self.up = nn.ModuleList(up)
        self.norm_out = SpatialNorm3D(block_in, z_channels, **kw)
        self.conv_out = CausalConv3d(block_in, out_ch, 3, **kw)

    def forward(self, z, cache, first):
        # float32 from here on, the reference's autocast region: convolutions round their inputs to bf16
        h = self.conv_in(z, cache).float()
        h = self.mid.block_1(h, cache, z, first)
        h = self.mid.block_2(h, cache, z, first)
        for level in reversed(self.up):
            for block in level.block:
                h = block(h, cache, z, first)
            if hasattr(level, "upsample"):
                h = level.upsample(h, cache, first)
        h = self.norm_out(h, z, first, cache)
        return self.conv_out(h * torch.sigmoid(h), cache)


class KVAEModel(nn.Module):
    def __init__(self, config, dtype=None, device=None):
        super().__init__()
        c = config
        self.dtype = dtype
        self.temporal_compress = c["temporal_compress_times"]
        self.encoder = Encoder3D(
            c["ch"],
            c["ch_mult"],
            c["num_res_blocks"],
            c["in_channels"],
            c["z_channels"],
            c["temporal_compress_times"],
            c["temporal_compress_start_level"],
            dtype=dtype,
            device=device,
        )
        self.decoder = Decoder3D(
            c["decoder_ch"],
            c["decoder_ch_mult"],
            c["num_res_blocks"],
            c["out_channels"],
            c["z_channels"],
            c["temporal_compress_times"],
            c["temporal_compress_start_level"],
            dtype=dtype,
            device=device,
        )

    def encode_segments(self, chunks):
        # posterior means of consecutive segments of one clip, the causal state carried between them
        cache = {}
        for i, x in enumerate(chunks):
            moments = self.encoder(x, cache, i == 0)
            yield moments[:, : moments.shape[1] // 2]

    def decode_segments(self, z, seg):
        # latent segments of 1 + seg, seg, ... frames (cached_model.py:216-227 with seg = 16 // 4); the causal cache
        # makes any segment length exact, shorter ones only cost less memory
        t = z.shape[2]
        if t == 1:
            sizes = [1]
        else:
            sizes = [seg] * ((t - 1) // seg)
            if (t - 1) % seg:
                sizes.append((t - 1) % seg)
            sizes[0] += 1
        cache = {}
        for i, chunk in enumerate(torch.split(z, sizes, dim=2)):
            yield self.decoder(chunk, cache, i == 0)


def encode_sizes(frames, seg_len=16):
    # 1 + seg_len, seg_len, ..., and a shorter last segment (cached_model.py:184-190)
    sizes = [seg_len + 1]
    left = frames - (seg_len + 1)
    while left > 0:
        sizes.append(seg_len)
        left -= seg_len
    sizes[-1] += left
    return sizes


def to_uint8(x):
    # vae_io.py:111,128: (x + 1) * 128 / 255, clamped, * 255, truncated
    return (((x + 1) * 128 / 255.0).clamp(0.0, 1.0) * 255.0).to(torch.uint8)


class KVAE:
    """The pipeline's handle: a ModelPatcher around KVAEModel plus the latent scaling factor."""

    def __init__(self, patcher, config):
        self.patcher = patcher
        self.scaling_factor = config["scaling_factor"]
        self.dtype = patcher.model.dtype

    def encode_memory(self, video_shape):
        """Bytes encode_video needs beside the weights for a [T, 3, H, W] clip (its shortest segments; it takes the
        reference's 17-frame segments when more is free)."""
        return encode_memory(video_shape[2], video_shape[3], 4)

    def decode_memory(self, latent_shape):
        return decode_memory(*latent_shape[1:3])

    def encode_video(self, video_u8):
        """[T, 3, H, W] uint8 (any device) -> raw latent [T', 64, h, w] float32 on the card (sr_pipeline.py:364-377).
        Compute only, like every method here: the caller loads the patcher first (load_models_gpu with encode_memory),
        from its main thread.

        Segments of 17, 16, ... frames as the reference, or 9, 8, ... / 5, 4, ... when those do not fit the free
        memory (exact math, other cuDNN algorithms); each segment is moved and normalised on its own, x / 128 - 1.
        """
        t, _, h, w = video_u8.shape
        device = self.patcher.load_device
        free = comfy.model_management.get_free_memory(device)
        seg_len = next((s for s in (16, 8) if encode_memory(h, w, s) < free), 4)
        pixels = video_u8.permute(1, 0, 2, 3).unsqueeze(0)
        chunks = (
            (c.to(device).float() / 128 - 1.0).to(self.dtype)
            for c in torch.split(pixels, encode_sizes(t, seg_len), dim=2)
        )
        with comfy.model_management.cuda_device_context(device):
            return (
                torch.cat(list(self.patcher.model.encode_segments(chunks)), dim=2)[0]
                .permute(1, 0, 2, 3)
                .float()
            )

    def decode_tile(self, latent):
        device = self.patcher.load_device
        z = (
            (latent.to(device) / self.scaling_factor)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(self.dtype)
        )
        return torch.cat(
            [to_uint8(x[0]) for x in self.patcher.model.decode_segments(z, 1)], dim=1
        )


# activation peaks measured on an RTX 3090 at 256x384 to 768x512 output, plus 0.5 GB margin
# plus the copy of the weights each call holds (_conv): 0.55 GB encoder, 2.75 GB decoder
def encode_memory(h, w, seg_len):
    return 2**29 + int(0.55 * 2**30) + h * w * (850 + 455 * (seg_len + 1))


def decode_memory(h, w):
    # 1 + 4 frames per segment (the first), latent h x w
    return 2**29 + int(2.75 * 2**30) + 256 * h * w * (10800 + 3950 * 5)


def load_kvae(path):
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    if not metadata or "kandinsky_sr.kvae" not in metadata:
        raise ValueError(
            "Expected a Kandinsky VideoSR kvae with embedded configuration."
        )
    config = json.loads(metadata["kandinsky_sr.kvae"])
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.vae_offload_device()
    dtype = comfy.model_management.vae_dtype(
        load_device, [torch.bfloat16, torch.float32]
    )
    model = KVAEModel(config, dtype=dtype, device=offload_device)
    comfy.model_management.archive_model_dtypes(model)
    # attribute access on purpose: main.py rebinds CoreModelPatcher to the dynamic patcher after imports
    patcher = comfy.model_patcher.CoreModelPatcher(
        model, load_device=load_device, offload_device=offload_device
    )
    model.load_state_dict(sd, strict=True, assign=patcher.is_dynamic())
    log.info("Kandinsky SR: KVAE loaded (%s, %s)", path, dtype)
    return KVAE(patcher, config)

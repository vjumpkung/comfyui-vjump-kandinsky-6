"""Kandinsky 6 VideoSR 2.0 transformer on ComfyUI's native Kandinsky 5 blocks."""

import json

import torch
from torch import nn

import comfy.latent_formats
import comfy.model_base
import comfy.model_prefetch
import comfy.ops
import comfy.supported_models
import comfy.utils
from comfy.ldm.kandinsky5.model import (
    FeedForward,
    Kandinsky5,
    Modulation,
    SelfAttention,
    TimeEmbeddings,
    apply_gate_sum,
    apply_scale_shift_norm,
    get_shift_scale_gate,
)

from ..detection import to_native_state_dict


class VideoSRLatent(comfy.latent_formats.LatentFormat):
    latent_channels = 64
    latent_dimensions = 3
    scale_factor = 1.0
    spacial_downscale_ratio = 16
    temporal_downscale_ratio = 4


class VideoSRBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, settings):
        super().__init__()
        operations = settings["operations"]
        fp32 = dict(settings, dtype=torch.float32)
        self.visual_modulation = Modulation(
            time_dim, model_dim, 6, operation_settings=fp32
        )
        self.self_attention_norm = operations.LayerNorm(
            model_dim, elementwise_affine=False
        )
        self.self_attention = SelfAttention(
            model_dim, head_dim, operation_settings=settings
        )
        self.feed_forward_norm = operations.LayerNorm(
            model_dim, elementwise_affine=False
        )
        self.feed_forward = FeedForward(model_dim, ff_dim, operation_settings=settings)

    def forward(self, x, time, freqs, dtype, transformer_options):
        attn, ff = self.visual_modulation(time).chunk(2, dim=-1)
        shift, scale, gate = get_shift_scale_gate(attn)
        out = apply_scale_shift_norm(self.self_attention_norm, x, scale, shift)
        out = self.self_attention(
            out.to(dtype), freqs, transformer_options=transformer_options
        )
        x = apply_gate_sum(x, out, gate)
        shift, scale, gate = get_shift_scale_gate(ff)
        out = apply_scale_shift_norm(self.feed_forward_norm, x, scale, shift)
        return apply_gate_sum(x, self.feed_forward(out.to(dtype)), gate)


class VideoSRTransformer(Kandinsky5):
    def __init__(
        self,
        in_visual_dim=64,
        n_grid=10,
        time_dim=512,
        model_dim=1792,
        ff_dim=7168,
        num_visual_blocks=32,
        axes_dims=(16, 24, 24),
        rope_scale_factor=(1.0, 2.0, 2.0),
        dtype=None,
        device=None,
        operations=None,
        **kwargs,
    ):
        super().__init__(
            in_visual_dim=in_visual_dim,
            out_visual_dim=in_visual_dim * n_grid,
            visual_embed_dim=2 * in_visual_dim + 1,
            patch_size=(1, 1, 1),
            num_text_blocks=0,
            num_visual_blocks=0,
            time_dim=time_dim,
            model_dim=model_dim,
            ff_dim=ff_dim,
            axes_dims=axes_dims,
            rope_scale_factor=rope_scale_factor,
            dtype=dtype,
            device=device,
            operations=operations,
        )
        del self.text_embeddings, self.pooled_text_embeddings
        settings = dict(operations=operations, device=device, dtype=dtype)
        fp32 = dict(settings, dtype=torch.float32)
        self.n_grid = n_grid
        self.time_embeddings = TimeEmbeddings(
            model_dim, time_dim, operation_settings=fp32
        )
        # replaces the pooled text embedding of the text model
        self.pooled_bias = nn.Parameter(
            torch.empty(time_dim, device=device, dtype=torch.float32)
        )
        self.out_layer.modulation = Modulation(
            time_dim, model_dim, 2, operation_settings=fp32
        )
        head_dim = sum(axes_dims)
        self.visual_transformer_blocks.extend(
            VideoSRBlock(model_dim, time_dim, ff_dim, head_dim, settings)
            for _ in range(num_visual_blocks)
        )

    def _forward(
        self,
        x,
        timestep,
        context=None,
        y=None,
        time_dim_replace=None,
        transformer_options={},
        collapse_grids=True,
        **kwargs,
    ):
        dtype, (b, c, t, h, w) = x.dtype, x.shape
        freqs = self.rope_encode_3d(
            t,
            h,
            w,
            device=x.device,
            dtype=torch.float32,
            transformer_options=transformer_options,
        )
        time = self.time_embeddings(timestep, torch.float32)
        time = time + comfy.ops.cast_to_input(self.pooled_bias, time)
        # the conditioning and mask channels are zero: the input is the latent alone
        x = torch.cat([x, x.new_zeros(b, c + 1, t, h, w)], dim=1)
        # keep the residual stream in float32
        hidden = self.visual_embeddings(x).flatten(1, 3).float()
        blocks = self.visual_transformer_blocks
        transformer_options.update(total_blocks=len(blocks), block_type="double")
        queue = comfy.model_prefetch.make_prefetch_queue(
            list(blocks), x.device, transformer_options
        )
        for index, block in enumerate(blocks):
            transformer_options["block_index"] = index
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, block, dtype)
            hidden = block(hidden, time, freqs, dtype, transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None)
        shift, scale = self.out_layer.modulation(time).unsqueeze(1).chunk(2, dim=-1)
        hidden = apply_scale_shift_norm(self.out_layer.norm, hidden, scale, shift)
        out = self.out_layer.out_layer(hidden.to(dtype))
        out = out.view(b, t, h, w, -1).movedim(-1, 1)
        # channel g * c + k is grid point g of latent channel k
        return out.unflatten(1, (self.n_grid, c)).mean(1) if collapse_grids else out


class VideoSRModel(comfy.model_base.KandinskyImageSR):
    def __init__(self, config, device=None):
        comfy.model_base.BaseModel.__init__(
            self,
            config,
            comfy.model_base.ModelType.FLOW_NOISY_LATENT,
            device=device,
            unet_model=VideoSRTransformer,
        )
        self.piflow = config.piflow

    def memory_required(self, input_shape, cond_shapes={}):
        # one tile plus the clip state
        t, h, w = input_shape[2:]
        return (
            2 * 2**30 + min(t, 31) * min(h * w, 32 * 48) * 53 * 1024 + t * h * w * 1024
        )


class VideoSRConfig(comfy.supported_models.Kandinsky5):
    unet_config = {"image_model": "kandinsky6_vsr"}
    latent_format = VideoSRLatent

    def get_model(self, state_dict, prefix="", device=None):
        return VideoSRModel(self, device=device)

    def process_unet_state_dict(self, state_dict):
        return comfy.utils.state_dict_prefix_replace(
            to_native_state_dict(state_dict),
            {"visual_blocks.": "visual_transformer_blocks."},
        )


# Released VideoSR 2.0 settings, used for any key a checkpoint does not embed.
RELEASED_SETTINGS = {
    "architecture": {
        "in_visual_dim": 64,
        "time_dim": 512,
        "model_dim": 1792,
        "ff_dim": 7168,
        "num_visual_blocks": 32,
        "axes_dims": [16, 24, 24],
        "n_grid": 10,
    },
    "rope_scale": [1.0, 2.0, 2.0],
    "sr": {"lq_noise_scale": 0.7, "lq_noise_type": "ddpm"},
    "sampler": {
        "type": "piflow",
        "nfe": 2,
        "shift": 5.0,
        "num_policy_substeps": 128,
        "final_step_size_scale": 0.5,
        "eps": 1e-6,
    },
}


def detect_video_sr(sd, metadata):
    if "pooled_bias" not in sd:
        return None
    metadata = metadata or {}
    architecture, rope_scale, sr, sampler = (
        json.loads(metadata[key]) if key in metadata else value
        for key, value in RELEASED_SETTINGS.items()
    )
    if sampler["type"] != "piflow":
        raise ValueError(f"VideoSR sampler {sampler['type']!r} is not supported.")
    if sr["lq_noise_type"] != "ddpm":
        raise ValueError(
            f"VideoSR noise type {sr['lq_noise_type']!r} is not supported."
        )
    config = VideoSRConfig(
        {
            "image_model": "kandinsky6_vsr",
            **architecture,
            "rope_scale_factor": rope_scale,
        }
    )
    config.sampling_settings.update(
        shift=sampler["shift"], noise_scale=sr["lq_noise_scale"]
    )
    config.piflow = sampler
    return config

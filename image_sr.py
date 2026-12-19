"""Kandinsky ImageSR 2.0 Flash support for ComfyUI's native diffusion loader."""

import torch
from torch import nn

import comfy.model_base
import comfy.model_prefetch
import comfy.ops
import comfy.supported_models
from comfy.ldm.kandinsky5.model import FeedForward, Kandinsky5
from comfy.quant_ops import ck


class NeighborhoodAttention(nn.Module):
    def __init__(self, dim, inner, operations, device, dtype):
        super().__init__()
        self.qkv = operations.Linear(dim, 3 * inner, device=device, dtype=dtype)
        self.query_norm = operations.RMSNorm(128, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(128, device=device, dtype=dtype)
        self.out_layer = operations.Linear(inner, dim, device=device, dtype=dtype)

    def forward(self, x, freqs, height, width):
        q, k, v = self.qkv(x).view(*x.shape[:2], 3, -1, 128).unbind(2)
        with (
            self.query_norm.cast_weight(q) as (qs, _),
            self.key_norm.cast_weight(k) as (ks, _),
        ):
            q, k = ck.rms_rope(q, k, freqs, qs, ks, torch.finfo(torch.float32).eps)
        # Flash shifts the whole neighborhood inward at the edges.
        window = min(31, height, width)
        if window % 2 == 0:
            window -= 1
        grid = (height, width)
        attn = ck.na2d(
            q.unflatten(1, grid), k.unflatten(1, grid), v.unflatten(1, grid), window
        )
        return self.out_layer(attn.flatten(1, 2).flatten(2))


class FlashBlock(nn.Module):
    def __init__(self, dim, inner, ff_dim, steps, operations, device, dtype):
        super().__init__()
        self.visual_modulation_table = nn.Parameter(
            torch.empty(steps, 6 * dim, device=device, dtype=dtype)
        )
        self.xattn_bias_table = nn.Parameter(
            torch.empty(steps, dim, device=device, dtype=torch.float32)
        )
        self.self_attention = NeighborhoodAttention(
            dim, inner, operations, device, dtype
        )
        self.feed_forward = FeedForward(
            dim, ff_dim, dict(operations=operations, device=device, dtype=dtype)
        )

    def forward(self, x, weights, freqs, height, width, dtype):
        modulation = weights @ comfy.ops.cast_to_input(
            self.visual_modulation_table, weights
        )
        shift, scale, gate, ff_shift, ff_scale, ff_gate = modulation.unsqueeze(1).chunk(
            6, dim=-1
        )
        bias = weights @ comfy.ops.cast_to_input(self.xattn_bias_table, weights)
        hidden = ck.adaln(x, scale, shift, 1e-5).to(dtype)
        x = torch.addcmul(x, self.self_attention(hidden, freqs, height, width), gate)
        x.add_(bias.unsqueeze(1))
        hidden = ck.adaln(x, ff_scale, ff_shift, 1e-5).to(dtype)
        return torch.addcmul(x, self.feed_forward(hidden), ff_gate)


class FlashTransformer(Kandinsky5):
    def __init__(self, flash_layout, operations, device, dtype, **kwargs):
        # Reuse the native embeddings and output head without allocating dense blocks.
        kwargs["num_visual_blocks"] = 0
        super().__init__(operations=operations, device=device, dtype=dtype, **kwargs)
        dim = self.model_dim
        self.bridge = operations.Linear(
            dim, dim, bias=False, device=device, dtype=dtype
        )
        self.bridge_bias = nn.Parameter(
            torch.empty(dim, device=device, dtype=torch.float32)
        )
        self.visual_transformer_blocks.extend(
            FlashBlock(
                dim, inner, ff, len(self.baked_timesteps), operations, device, dtype
            )
            for inner, ff in flash_layout
        )

    def forward_orig(
        self, x, timestep, context, y, freqs, freqs_text, transformer_options, **kwargs
    ):
        weights = self.baked_timestep_weights(timestep)
        time = weights @ comfy.ops.cast_to_input(self.time_embed_table, weights)
        tokens = self.visual_embeddings(x)
        shape = tokens.shape
        # Keep the residual stream in float32 across all 47 blocks.
        hidden = tokens.flatten(1, -2).float()
        del tokens
        blocks = self.visual_transformer_blocks
        transformer_options.update(total_blocks=len(blocks), block_type="double")
        queue = comfy.model_prefetch.make_prefetch_queue(
            list(blocks), x.device, transformer_options
        )
        for index, block in enumerate(blocks):
            transformer_options["block_index"] = index
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, block, x.dtype)
            if index == 35:
                hidden = (
                    hidden
                    + self.bridge(hidden.to(x.dtype))
                    + comfy.ops.cast_to_input(self.bridge_bias, hidden)
                )
            hidden = block(hidden, weights, freqs, shape[2], shape[3], x.dtype)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None)
        return self.out_layer(hidden.view(shape).to(x.dtype), time.to(x.dtype))


class FlashModel(comfy.model_base.KandinskyImageSR):
    def __init__(self, config, device):
        comfy.model_base.BaseModel.__init__(
            self,
            config,
            comfy.model_base.ModelType.FLOW_NOISY_LATENT,
            device=device,
            unet_model=FlashTransformer,
        )


class FlashConfig(comfy.supported_models.KandinskyImageSR):
    unet_config = dict(
        comfy.supported_models.KandinskyImageSR.unet_config, num_visual_blocks=47
    )
    required_keys = (
        "{}bridge.weight",
        "{}bridge_bias",
        "{}visual_transformer_blocks.0.self_attention.qkv.weight",
    )

    def get_model(self, state_dict, prefix="", device=None):
        layout = []
        for i in range(self.unet_config["num_visual_blocks"]):
            block = f"{prefix}visual_transformer_blocks.{i}."
            qkv = state_dict.get(block + "self_attention.qkv.weight")
            ff = state_dict.get(block + "feed_forward.in_layer.weight")
            if qkv is None or ff is None or qkv.shape[0] % (3 * 128):
                raise ValueError(f"Invalid ImageSR Flash projections in block {i}")
            layout.append((qkv.shape[0] // 3, ff.shape[0]))
        self.unet_config["flash_layout"] = layout
        return FlashModel(self, device)


def register_flash():
    models = comfy.supported_models.models
    if FlashConfig not in models:
        models.insert(
            models.index(comfy.supported_models.KandinskyImageSR), FlashConfig
        )

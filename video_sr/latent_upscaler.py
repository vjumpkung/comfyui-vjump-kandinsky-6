"""Latent upscaler of Kandinsky 6 VideoSR: a 3D conv net that enlarges a KVAE latent 2x or 4x."""

import json

import torch
import torch.nn.functional as F
from torch import nn

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .kvae import SpatialNorm3D
from .sampling import even_overlap, tile_count

ops = comfy.ops.disable_weight_init


class ReplicateConv3d(ops.Conv3d):
    """Replicates the edge frames in time and zero pads in space."""

    def __init__(self, in_channels, out_channels, kernel_size, **kw):
        pad = kernel_size // 2
        super().__init__(
            in_channels, out_channels, kernel_size, padding=(0, pad, pad), **kw
        )

    def forward(self, x):
        pad = self.kernel_size[0] // 2
        if pad:
            x = F.pad(x, (0, 0, 0, 0, pad, pad), mode="replicate")
        return super().forward(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, z_channels, **kw):
        super().__init__()
        self.norm1 = SpatialNorm3D(in_channels, z_channels, **kw)
        self.conv1 = ReplicateConv3d(in_channels, out_channels, 3, **kw)
        self.norm2 = SpatialNorm3D(out_channels, z_channels, **kw)
        self.conv2 = ReplicateConv3d(out_channels, out_channels, 3, **kw)
        self.shortcut = (
            ReplicateConv3d(in_channels, out_channels, 1, **kw)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, z):
        h = self.conv1(F.silu(self.norm1(x, z)))
        return self.shortcut(x) + self.conv2(F.silu(self.norm2(h, z)))


class PXSUpsample(nn.Module):
    def __init__(self, channels, resize, **kw):
        super().__init__()
        self.resize = resize
        self.spatial_conv = ops.Conv3d(
            channels, channels, (1, 3, 3), padding=(0, 1, 1), **kw
        )
        self.linear = ops.Conv3d(channels, channels, 1, **kw)

    def forward(self, x):
        if self.resize:
            x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.linear(x + self.spatial_conv(x))


class LatentUpscaler(nn.Module):
    def __init__(self, config, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.dtype = dtype
        self.scale = config["scale"]
        z = config["in_channels"]
        w1, w2, w3 = config["stage_channels"]

        def blocks(count, in_channels, out_channels):
            return nn.ModuleList(
                ResidualBlock(
                    in_channels if i == 0 else out_channels, out_channels, z, **kw
                )
                for i in range(count)
            )

        self.input_proj = nn.ModuleList([ReplicateConv3d(z, w1, 3, **kw)])
        self.pre_blocks = blocks(config["num_pre_blocks"], w1, w1)
        self.upsample_1 = PXSUpsample(w1, self.scale == 4, **kw)
        self.mid_blocks = blocks(config["num_mid_blocks"], w1, w2)
        self.upsample_2 = PXSUpsample(w2, True, **kw)
        self.post_blocks = blocks(config["num_post_blocks"], w2, w3)
        self.output_proj = nn.Module()
        self.output_proj.norm = SpatialNorm3D(w3, z, **kw)
        self.output_proj.conv = ReplicateConv3d(w3, z, 3, **kw)

    def get_dtype(self):
        return self.dtype

    def memory_required(self, input_shape):
        t, h, w = input_shape[2:]
        return 2**29 + 14000 * t * h * w * self.scale**2

    def forward(self, z):
        x = self.input_proj[0](z)
        for block in self.pre_blocks:
            x = block(x, z)
        x = self.upsample_1(x)
        for block in self.mid_blocks:
            x = block(x, z)
        x = self.upsample_2(x)
        for block in self.post_blocks:
            x = block(x, z)
        return self.output_proj.conv(F.silu(self.output_proj.norm(x, z)))


# Released VideoSR 2.0 settings, used when a file embeds none. The scale and the
# pre-block count depend on the file layout.
RELEASED_CONFIG = {
    "in_channels": 64,
    "stage_channels": [2048, 1024, 512],
    "num_mid_blocks": 3,
    "num_post_blocks": 3,
}
RELEASED_LAYOUTS = {
    "x2": {"scale": 2, "num_pre_blocks": 2},
    "x4": {"scale": 4, "num_pre_blocks": 5},
}
# The x2 branch of the upstream latent upscaler keeps its own key names.
X2_BRANCH_KEYS = {
    "mid_input_proj.": "input_proj.",
    "x2_branch.adapter.": "pre_blocks.",
    "x2_branch.finisher.": "upsample_1.",
    "x2_branch.mid_blocks.": "mid_blocks.",
    "x2_branch.upsample.": "upsample_2.",
    "x2_branch.blocks.": "post_blocks.",
    "x2_branch.output_proj.": "output_proj.",
}


def load_latent_upscaler(sd, metadata):
    layout = "x2" if "x2_branch.output_proj.conv.weight" in sd else "x4"
    comfy.utils.state_dict_prefix_replace(sd, X2_BRANCH_KEYS)
    if "output_proj.norm.norm.gamma" not in sd:
        raise ValueError("Select a Kandinsky VideoSR latent upscaler.")
    if metadata and "kandinsky_sr.latent_upscaler" in metadata:
        config = json.loads(metadata["kandinsky_sr.latent_upscaler"])
    else:
        config = {**RELEASED_CONFIG, **RELEASED_LAYOUTS[layout]}
    sd = {k.replace(".norm.gamma", ".norm_layer.gamma"): v for k, v in sd.items()}
    dtype = mm.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float32])
    model = LatentUpscaler(config, dtype=dtype).to(dtype)
    mm.archive_model_dtypes(model)
    # attribute access on purpose: main.py rebinds CoreModelPatcher after the imports
    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    model.load_state_dict(sd, strict=True, assign=patcher.is_dynamic())
    if not patcher.is_dynamic():
        model.to(dtype)
    return patcher


class VJumpKungKandinsky6LatentUpscaleModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6LatentUpscaleModelLoader",
            display_name="VJUMPKUNG Kandinsky 6 Load Latent Upscale Model",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("latent_upscale_models"),
                    tooltip="Use the x2 weights for 2x or 2.25x, and the x4 weights for 4x.",
                )
            ],
            outputs=[io.LatentUpscaleModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        path = folder_paths.get_full_path_or_raise("latent_upscale_models", model_name)
        sd, metadata = comfy.utils.load_torch_file(
            path, safe_load=True, return_metadata=True
        )
        return io.NodeOutput(load_latent_upscaler(sd, metadata))


class VJumpKungKandinsky6LatentUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6LatentUpscale",
            display_name="VJUMPKUNG Kandinsky 6 Latent Upscale",
            category="VJUMPKUNG/Kandinsky 6",
            description="Enlarges a VideoSR VAE latent by the scale of the upscale model, in overlapping tiles.",
            inputs=[
                io.LatentUpscaleModel.Input("model"),
                io.Latent.Input("samples"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, samples):
        video = samples["samples"]
        scale = model.model.scale
        tile = (31, 64 // scale, 64 // scale)
        overlap = [
            even_overlap(length, size, shared)
            for length, size, shared in zip(
                video.shape[2:], tile, (8, 16 // scale, 16 // scale)
            )
        ]
        tile_shape = (1, video.shape[1], *map(min, video.shape[2:], tile))
        mm.load_models_gpu(
            [model], memory_required=model.model.memory_required(tile_shape)
        )

        def step(part):
            mm.throw_exception_if_processing_interrupted()
            return model.model(part.to(model.load_device, model.model_dtype()))

        upscaled = comfy.utils.tiled_scale_multidim(
            video,
            step,
            tile=tile,
            overlap=overlap,
            upscale_amount=(1, scale, scale),
            out_channels=video.shape[1],
            output_device=mm.intermediate_device(),
            pbar=comfy.utils.ProgressBar(
                video.shape[0] * tile_count(video.shape[2:], tile, overlap)
            ),
        )
        out = samples.copy()
        out["samples"] = upscaled.to(video.dtype)
        out.pop("noise_mask", None)
        return io.NodeOutput(out)

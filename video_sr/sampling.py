"""Tiled pi-Flow sampling for Kandinsky 6 VideoSR."""

import math

import torch
from tqdm.auto import tqdm

import comfy.model_management
import comfy.samplers
import comfy.utils
from comfy_api.latest import io

from ..piflow import DXPolicy, policy_rollout_fm, shift_timesteps
from .model import VideoSRModel


def even_overlap(length, tile, overlap):
    """Raise the overlap so the fewest tiles cover the axis without a sliver at the end."""
    if length <= tile:
        return 0
    if overlap >= tile:
        raise ValueError("Tile overlap must be smaller than the tile.")
    extra = math.ceil((length - tile) / (tile - overlap))
    return tile - math.ceil((length - tile) / extra)


def tile_count(shape, tile, overlap):
    count = 1
    for length, size, shared in zip(shape, tile, overlap):
        if length > size:
            count *= len(range(0, length - shared, size - shared))
    return count


def tile_size(h, w):
    return min(
        ((32, 32), (32, 48), (48, 32)), key=lambda hw: abs(hw[1] / hw[0] - w / h)
    )


def piflow_sigmas(nfe, final_step_size_scale, shift):
    segment = 1 / (nfe - 1 + final_step_size_scale)
    return torch.FloatTensor(
        [shift_timesteps(1 - i * segment, shift) for i in range(nfe)] + [0.0]
    )


def sample_video_sr(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    window=31,
    overlap=3,
    tile_overlap=0.2,
):
    if len(sigmas) <= 1:
        return x
    # KSamplerX0Inpaint -> CFGGuider -> BaseModel
    base = model.inner_model.inner_model
    dit, settings, shift = base.diffusion_model, base.piflow, base.piflow["shift"]
    options = extra_args["model_options"].get("transformer_options", {}).copy()
    options["prefetch_dynamic_vbars"] = (
        base.current_patcher is not None and base.current_patcher.is_dynamic()
    )
    tile = (window, *tile_size(*x.shape[-2:]))
    overlaps = [
        even_overlap(length, size, shared)
        for length, size, shared in zip(
            x.shape[2:],
            tile,
            (
                overlap,
                math.ceil(tile[1] * tile_overlap),
                math.ceil(tile[2] * tile_overlap),
            ),
        )
    ]
    raws = sigmas / (shift + (1 - shift) * sigmas)
    steps = len(sigmas) - 1
    total = steps * x.shape[0] * tile_count(x.shape[2:], tile, overlaps)
    pbar = comfy.utils.ProgressBar(total)
    with tqdm(total=total, desc="VideoSR tiles", disable=disable) as bar:
        for i in range(steps):
            sigma = sigmas[i : i + 1]
            raw, raw_next = raws[i : i + 1], raws[i + 1 : i + 2]
            substeps = max(
                round(float(raw - raw_next) * settings["num_policy_substeps"]), 1
            )

            def step(part):
                comfy.model_management.throw_exception_if_processing_interrupted()
                out = dit(
                    part.to(base.get_dtype_inference()),
                    base.model_sampling.timestep(sigma).float(),
                    transformer_options={**options, "sigmas": sigma},
                    collapse_grids=False,
                )
                policy = DXPolicy(
                    out.float().unflatten(1, (dit.n_grid, -1)),
                    part,
                    sigma,
                    raw - raw_next,
                    shift=shift,
                    eps=settings["eps"],
                )
                part, _ = policy_rollout_fm(
                    part, sigma, raw, raw_next, substeps, policy
                )
                # wait for the queued GPU work, or the bar runs a tile ahead
                comfy.model_management.synchronize()
                bar.update(1)
                return part

            previous = x
            x = comfy.utils.tiled_scale_multidim(
                x,
                step,
                tile=tile,
                overlap=overlaps,
                upscale_amount=1,
                out_channels=x.shape[1],
                output_device=x.device,
                pbar=pbar,
            )
            if callback is not None:
                denoised = previous + (x - previous) * sigma / (sigma - sigmas[i + 1])
                callback(
                    {
                        "x": x,
                        "i": i,
                        "sigma": sigmas[i],
                        "sigma_hat": sigmas[i],
                        "denoised": denoised,
                    }
                )
    return x


class VJumpKungKandinsky6VideoSRSampling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6VideoSRSampling",
            display_name="VJUMPKUNG Kandinsky 6 VideoSR Sampling",
            category="VJUMPKUNG/Kandinsky 6",
            description="Sampler and sigmas for a Kandinsky 6 VideoSR model. The latent is denoised in overlapping tiles.",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input(
                    "window_frames",
                    default=121,
                    min=17,
                    max=361,
                    step=4,
                    tooltip="Frames denoised at once. Windows longer than 121 need more VRAM than the estimate reserves.",
                ),
                io.Int.Input(
                    "overlap_frames",
                    default=9,
                    min=0,
                    max=360,
                    tooltip="Frames shared by neighboring windows. Kept below the window.",
                ),
                io.Float.Input(
                    "tile_overlap",
                    default=0.2,
                    min=0.0,
                    max=0.75,
                    step=0.05,
                    tooltip="Minimum spatial overlap as a fraction of each tile.",
                ),
            ],
            outputs=[io.Sampler.Output(), io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, window_frames, overlap_frames, tile_overlap):
        if not isinstance(model.model, VideoSRModel):
            raise ValueError("Connect a Kandinsky 6 VideoSR diffusion model.")
        window = (window_frames - 1) // 4 + 1
        overlap = min(
            (overlap_frames - 1) // 4 + 1 if overlap_frames else 0, window - 1
        )
        settings = model.model.piflow
        sampler = comfy.samplers.KSAMPLER(
            sample_video_sr,
            {"window": window, "overlap": overlap, "tile_overlap": tile_overlap},
        )
        sigmas = piflow_sigmas(
            settings["nfe"], settings["final_step_size_scale"], settings["shift"]
        )
        return io.NodeOutput(sampler, sigmas)

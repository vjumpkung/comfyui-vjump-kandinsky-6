"""VideoSR inference with overlapping temporal windows."""

import math
from itertools import islice
from pathlib import Path
from uuid import uuid4

import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl, io

from . import pipeline
from .kvae import load_kvae
from .latent_upscaler import load_latent_upscaler
from .loader import load_dit
from .video_io import read_video, write_video


def _files(folder, prefix):
    return [
        name
        for name in folder_paths.get_filename_list(folder)
        if Path(name).name.startswith(prefix) and name.endswith(".safetensors")
    ]


class VJumpKungKandinsky6VideoSRLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6VideoSRLoader",
            display_name="VJUMPKUNG Load Kandinsky VideoSR",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input(
                    "dit", options=_files("diffusion_models", "kandinsky6_vsr")
                ),
                io.Combo.Input("kvae", options=_files("vae", "kandinsky_kvae")),
                io.Combo.Input(
                    "upscaler",
                    options=_files(
                        "latent_upscale_models", "kandinsky6_sr_latent_upscaler"
                    ),
                    tooltip="Choose the x2 weights for 2x or 2.25x, or the x4 weights for 4x.",
                ),
            ],
            outputs=[io.Custom("VJUMP_K6_VSR").Output(display_name="models")],
        )

    @classmethod
    def execute(cls, dit, kvae, upscaler):
        models = (
            load_dit(folder_paths.get_full_path_or_raise("diffusion_models", dit)),
            load_kvae(folder_paths.get_full_path_or_raise("vae", kvae)),
            load_latent_upscaler(
                folder_paths.get_full_path_or_raise("latent_upscale_models", upscaler)
            ),
        )
        return io.NodeOutput(models)


def _windows(frames, window, overlap):
    """One-frame lookahead distinguishes the last full window from an interior one."""
    buffer = []
    start = 0
    while True:
        buffer.extend(islice(frames, window + 1 - len(buffer)))
        if not buffer:
            raise ValueError("VideoSR received an empty video.")
        last = len(buffer) <= window
        length = min(len(buffer), window)
        padded = buffer[:length] + [buffer[length - 1]] * (
            pipeline.aligned_length(length) - length
        )
        yield start, torch.stack(padded).movedim(-1, 1), length, last
        if last:
            break
        del padded
        del buffer[: window - overlap]
        start += window - overlap


def _sample(models, frames, total, scale, seed, window, overlap, tile_overlap):
    if not 0 <= overlap < window:
        raise ValueError("overlap_frames must be smaller than window_frames.")
    count = 1 + max(0, math.ceil((total - window) / (window - overlap)))
    progress = None
    held = None
    for start, video, length, last in _windows(frames, window, overlap):
        plan = pipeline.Plan(video.shape[0], *video.shape[-2:], scale, tile_overlap)
        if progress is None:
            progress = comfy.utils.ProgressBar(
                count * len(plan.tiles) * (models[0].sampler["nfe"] + 1)
            )
        first_frame = None if start == 0 and last else start // 4
        keep = length if last else length - overlap
        position = 0
        tail = None
        for chunk in pipeline.upscale(models, video, plan, seed, first_frame, progress):
            if position >= length:
                break
            chunk = chunk[: length - position].cpu()
            if held is not None and position < overlap:
                end = min(position + len(chunk), overlap)
                weight = torch.arange(position + 1, end + 1) / (overlap + 1)
                head = chunk[: end - position]
                head.copy_(
                    held[position:end]
                    .float()
                    .lerp_(head.float(), weight[:, None, None, None])
                    .round_()
                )
            split = max(0, keep - position)
            if split:
                yield chunk[:split]
            if split < len(chunk):
                if tail is None:
                    tail = chunk.new_empty((overlap, *chunk.shape[1:]))
                offset = position + split - keep
                tail[offset : offset + len(chunk) - split].copy_(chunk[split:])
            position += len(chunk)
        held = tail


class VJumpKungKandinsky6VideoSRSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6VideoSRSampler",
            display_name="VJUMPKUNG Kandinsky VideoSR Sampler",
            category="VJUMPKUNG/Kandinsky 6",
            description="Upscale a video in overlapping windows, preserving its frame count, frame rate and audio.",
            inputs=[
                io.Custom("VJUMP_K6_VSR").Input("models"),
                io.Video.Input("video"),
                io.Combo.Input("scale", options=["2x", "2.25x", "4x"]),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                ),
                io.Int.Input(
                    "window_frames",
                    default=121,
                    min=17,
                    max=361,
                    step=8,
                    tooltip="Reduce to lower peak memory. Windows are padded internally to 1 + 8k frames.",
                ),
                io.Int.Input(
                    "overlap_frames",
                    default=9,
                    min=0,
                    max=360,
                    tooltip="Frames shared and cross-faded at each join. Must be smaller than the window.",
                ),
                io.Float.Input(
                    "tile_overlap",
                    default=0.2,
                    min=0.0,
                    max=0.9,
                    step=0.05,
                    tooltip="Minimum spatial overlap as a fraction of each tile.",
                ),
            ],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(
        cls, models, video, scale, seed, window_frames, overlap_frames, tile_overlap
    ):
        factor = {"2x": 2.0, "2.25x": 2.25, "4x": 4.0}[scale]
        if models[2].scale != int(factor):
            raise ValueError(
                f"Select the x{int(factor)} latent upscaler for {scale} VideoSR."
            )
        folder = Path(folder_paths.get_temp_directory()) / "kandinsky_vsr"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid4().hex}.mp4"
        with (
            mm.cuda_device_context(models[0].patcher.load_device),
            read_video(video) as source,
        ):
            frames, count, fps, audio = source
            chunks = _sample(
                models,
                frames,
                count,
                factor,
                seed,
                window_frames,
                overlap_frames,
                tile_overlap,
            )
            write_video(path, chunks, fps, audio)
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)))


NODE_CLASSES = [VJumpKungKandinsky6VideoSRLoader, VJumpKungKandinsky6VideoSRSampler]

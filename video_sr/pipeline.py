"""Spatial tiling, latent upscaling, pi-Flow denoising and KVAE decoding for one VideoSR window."""

import math

import torch
import torch.nn.functional as F

import comfy.model_management

from .sampler import degraded_start, sample_piflow

BASES = (
    (512, 512),
    (512, 768),
    (768, 512),
)  # (H, W) of the trained visual size 512 (constants.py:39)
STRIDE = 16  # KVAE spatial factor
SCALES = {
    2.0: (2, 1.0),
    4.0: (4, 1.0),
    2.25: (2, 1.125),
}  # total -> (tiling scale, pixel pre-upscale)
CHUNK = 8  # output frames blended at a time


def aligned_length(frames):
    """1 + 8k frames, the reference's clip length (video_io.py:152); clips are padded up to it."""
    return 1 + 8 * math.ceil((frames - 1) / 8)


def base_resolution(h, w):
    ratio = w / h
    return min(BASES, key=lambda hw: abs(hw[1] / hw[0] - ratio))


def axis_positions(length, tile, overlap):
    """Fewest tiles with an even overlap of at least `overlap`, at multiples of the stride (tile_grid.py:25)."""
    if tile >= length:
        return (0,)
    unit = STRIDE if length % STRIDE == 0 and tile % STRIDE == 0 else 1
    span = (length - tile) // unit
    stride = max(1, math.floor(tile * (1.0 - overlap) / unit))
    count = math.ceil(span / stride) + 1
    return tuple(round(i * span / (count - 1)) * unit for i in range(count))


def tile_size(h, w, scale):
    bh, bw = base_resolution(h, w)
    return bh // scale, bw // scale


def padded_size(h, w, scale):
    """The source size the latent path needs: on the stride and at least one tile (source_padding.py:77)."""
    ceil = lambda v: -(-v // STRIDE) * STRIDE  # noqa: E731
    target = (ceil(h), ceil(w))
    for _ in range(3):
        th, tw = tile_size(*target, scale)
        candidate = (max(target[0], ceil(th)), max(target[1], ceil(tw)))
        if candidate == target:
            break
        target = candidate
    return target


def pad(video, h, w):
    """Bottom/right strip mirroring the source, or repeating its edge when the strip is not shorter than the source
    (source_padding.py:115). video: (T, 3, H, W) uint8."""
    bottom, right = h - video.shape[-2], w - video.shape[-1]
    if not bottom and not right:
        return video
    mode = (
        "reflect"
        if bottom < video.shape[-2] and right < video.shape[-1]
        else "replicate"
    )
    return F.pad(video.float(), (0, right, 0, bottom), mode=mode).to(torch.uint8)


def pre_upscale(video, factor):
    """x1.125 of the 2.25 route (upscale_utils.py:34): bilinear on the CPU, sizes rounded to the stride."""
    h, w = video.shape[-2:]
    size = (
        max(STRIDE, round(h * factor / STRIDE) * STRIDE),
        max(STRIDE, round(w * factor / STRIDE) * STRIDE),
    )
    return (
        F.interpolate(video.float(), size=size, mode="bilinear", align_corners=False)
        .round_()
        .clamp_(0, 255)
        .to(torch.uint8)
    )


def hann(h, w):
    """2D Hann window without zero ends (tiling_utils.py:179), built on the CPU as the reference does."""
    return torch.hann_window(h + 2)[1:-1, None] * torch.hann_window(w + 2)[None, 1:-1]


class Plan:
    """Sizes and grid of one run."""

    def __init__(self, frames, height, width, scale, overlap):
        if scale not in SCALES:
            raise ValueError(f"scale must be one of {sorted(SCALES)}, got {scale}")
        self.frames, self.scale = frames, scale
        self.tiling, self.pre = SCALES[scale]
        if self.pre != 1.0:
            height = max(STRIDE, round(height * self.pre / STRIDE) * STRIDE)
            width = max(STRIDE, round(width * self.pre / STRIDE) * STRIDE)
        self.height, self.width = height, width  # source after any pre-upscale
        self.padded = padded_size(height, width, self.tiling)
        self.tile = tile_size(*self.padded, self.tiling)
        self.tops = axis_positions(self.padded[0], self.tile[0], overlap)
        self.lefts = axis_positions(self.padded[1], self.tile[1], overlap)
        self.out_size = (height * self.tiling, width * self.tiling)

    @property
    def tiles(self):
        return [(top, left) for top in self.tops for left in self.lefts]


def upscale(models, video, plan, seed, first_frame, progress):
    dit, kvae, upscaler = models
    device = dit.patcher.load_device
    if plan.pre != 1.0:
        video = pre_upscale(video, plan.pre)
    video = pad(video, *plan.padded)
    comfy.model_management.load_models_gpu(
        [kvae.patcher], memory_required=kvae.encode_memory(video.shape)
    )
    latent = kvae.encode_video(video)
    del video
    th, tw = plan.tile[0] // STRIDE, plan.tile[1] // STRIDE
    options = dict(prefetch_dynamic_vbars=dit.patcher.is_dynamic())
    tokens = (latent.shape[0], th * upscaler.scale, tw * upscaler.scale)
    memory = upscaler.memory((*latent.shape[:2], th, tw)) + dit_memory(tokens)
    comfy.model_management.load_models_gpu(
        [upscaler.patcher, dit.patcher], memory_required=memory
    )
    denoised = []
    for index, (top, left) in enumerate(plan.tiles):
        comfy.model_management.throw_exception_if_processing_interrupted()
        y, x = top // STRIDE, left // STRIDE
        tile = upscaler.upscale_tile(
            latent[:, :, y : y + th, x : x + tw], kvae.scaling_factor
        )
        start = degraded_start(
            tile,
            seed + index,
            dit.sr["lq_noise_scale"],
            dit.sr["lq_noise_type"],
            first_frame=first_frame,
        )
        denoised.append(
            sample_piflow(
                dit.patcher.model,
                start,
                dit.sampler,
                dit.dtype,
                options,
                callback=lambda: progress.update(1),
            ).cpu()
        )
        del start, tile
    del latent

    memory = kvae.decode_memory(denoised[0].shape)
    comfy.model_management.load_models_gpu([kvae.patcher], memory_required=memory)
    h, w = plan.tile[0] * plan.tiling, plan.tile[1] * plan.tiling
    on_card = (
        len(plan.tiles) * 3 * plan.frames * h * w
        < comfy.model_management.get_free_memory(device) - memory
    )
    decoded = []
    for tile in denoised:
        comfy.model_management.throw_exception_if_processing_interrupted()
        result = kvae.decode_tile(tile)
        decoded.append(result if on_card else result.cpu())
        del result
        progress.update(1)
    del denoised
    yield from stitch(decoded, plan, device)


def stitch(decoded, plan, device):
    """Hann blend of the decoded tiles (tiling_utils.py:198) a few frames at a time, the same per-pixel arithmetic as
    the reference's whole-clip stitch (tile x window summed in tile order, divided by the summed windows, clamped,
    truncated to uint8; then the padding cropped), except that it divides by the true summed window where the
    reference clamps it at 1e-6 and darkens the frame's corners."""
    s = plan.tiling
    th, tw = decoded[0].shape[-2:]
    window = hann(th, tw).to(device)
    height, width = plan.padded[0] * s, plan.padded[1] * s
    weight = torch.zeros(height, width, device=device)
    for top, left in plan.tiles:
        weight[top * s : top * s + th, left * s : left * s + tw] += window
    out_h, out_w = plan.out_size
    for first in range(0, plan.frames, CHUNK):
        comfy.model_management.throw_exception_if_processing_interrupted()
        last = min(plan.frames, first + CHUNK)
        acc = torch.zeros(3, last - first, height, width, device=device)
        for (top, left), tile in zip(plan.tiles, decoded):
            acc[:, :, top * s : top * s + th, left * s : left * s + tw] += (
                tile[:, first:last].to(device).float() * window
            )
        frames = (acc / weight).clamp(0, 255).to(torch.uint8)[:, :, :out_h, :out_w]
        yield frames.permute(1, 2, 3, 0).contiguous()


def dit_memory(shape):
    """Activation estimate from ComfyUI-KandinskySR for two pi-Flow steps."""
    return 2 * 2**30 + math.prod(shape[:3]) * 53 * 1024

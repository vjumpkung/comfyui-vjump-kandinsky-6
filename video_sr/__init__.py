"""Kandinsky 6 VideoSR 2.0 on ComfyUI's native MODEL, VAE and latent types."""

from .kvae import VJumpKungKandinsky6VideoSRVAELoader
from .latent_upscaler import (
    VJumpKungKandinsky6LatentUpscale,
    VJumpKungKandinsky6LatentUpscaleModelLoader,
)
from .sampling import VJumpKungKandinsky6VideoSRSampling

NODE_CLASSES = [
    VJumpKungKandinsky6VideoSRVAELoader,
    VJumpKungKandinsky6LatentUpscaleModelLoader,
    VJumpKungKandinsky6LatentUpscale,
    VJumpKungKandinsky6VideoSRSampling,
]

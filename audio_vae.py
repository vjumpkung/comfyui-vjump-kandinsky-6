"""Kandinsky 6 audio VAE adapted from ComfyUI PR #16825."""

import copy
import json
import math

import torch
import torch.nn as nn

import comfy.model_management as mm
import comfy.model_patcher
import comfy.sd
import comfy.storage
import comfy.utils
from comfy.ldm.mmaudio.vae.autoencoder import MelConverter
from comfy.ldm.mmaudio.vae.vae import VAE_44k

from .core_contract import AUDIO_DEFAULTS, LATENT_DEFAULTS
from .vae44k.bigvgan import BigVGAN

# The original K6 audio VAE mirrored by WAS omits the BigVGAN v2 44 kHz config.
_BIGVGAN_44K = {
    "num_mels": 128,
    "upsample_initial_channel": 1536,
    "upsample_rates": [8, 4, 2, 2, 2, 2],
    "upsample_kernel_sizes": [16, 8, 4, 4, 4, 4],
    "resblock": "1",
    "resblock_kernel_sizes": [3, 7, 11],
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    "activation": "snakebeta",
    "snake_logscale": True,
    "use_bias_at_final": False,
    "use_tanh_at_final": False,
}


class Kandinsky6AudioVAE(nn.Module):
    comfy_decode_estimate_is_reliable = True

    def __init__(
        self,
        bigvgan_config,
        with_encoder=False,
        scaling_factor=AUDIO_DEFAULTS["scaling_factor"],
    ):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.vae = VAE_44k()
        if with_encoder:
            self.mel_converter = MelConverter(
                sampling_rate=44100,
                n_fft=2048,
                num_mels=128,
                hop_size=512,
                win_size=2048,
                fmin=0,
                fmax=22050,
                norm_fn=torch.log,
            )
        else:
            del self.vae.encoder
        self.vocoder = BigVGAN(bigvgan_config)

    def decode(self, samples):
        mel = self.vae.decode(samples.transpose(1, 2) / self.scaling_factor)
        return self.vocoder(mel)

    def encode(self, samples):
        mel = self.mel_converter(samples.mean(dim=1))
        return self.vae.encode(mel).mode().transpose(1, 2) * self.scaling_factor


class _AudioVAE(comfy.sd.VAE):
    def __init__(self, sd, config, scaling_factor):
        super().__init__(no_init=True)
        self.with_encoder = (
            "vae.encoder.conv_in.weight" in sd and "mel_converter.mel_basis" in sd
        )
        self.first_stage_model = Kandinsky6AudioVAE(
            config, self.with_encoder, scaling_factor
        ).eval()
        self.first_stage_model.load_state_dict(sd)
        self.device = mm.vae_device()
        self.output_device = mm.intermediate_device()
        self.working_dtypes = [torch.float32]
        self.vae_dtype = torch.float32
        self.disable_offload = True
        mm.archive_model_dtypes(self.first_stage_model)
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.first_stage_model,
            load_device=self.device,
            offload_device=mm.vae_offload_device(),
            fast_disk=comfy.storage.state_dict_fast_disk(sd),
        )
        self.first_stage_model.current_patcher = self.patcher
        self.size = None
        self.latent_channels = LATENT_DEFAULTS["audio_channels"]
        self.latent_dim = 1
        self.output_channels = 1
        self.audio_sample_rate = LATENT_DEFAULTS["audio_sample_rate"]
        self.downscale_ratio = LATENT_DEFAULTS["audio_downsample_factor"]
        self.upscale_ratio = 2 * math.prod(config["upsample_rates"])
        self.extra_1d_channel = self.format_encoded = self.pad_channel_value = None
        self.downscale_index_formula = self.upscale_index_formula = None
        self.crop_input = self.handles_tiling = self.not_video = False
        self.process_input = self.process_output = lambda audio: audio

    def clone(self):
        # The base implementation always creates a plain VAE, losing the time-axis tiler.
        clone = copy.copy(self)
        clone.patcher = self.patcher.clone()
        clone.first_stage_model.current_patcher = clone.patcher
        return clone

    def vae_encode_crop_pixels(self, pixels):
        # Keep stereo channels until the mel converter's mono mixdown.
        if pixels.shape[1] < self.downscale_ratio:
            return torch.nn.functional.pad(
                pixels, (0, 0, 0, self.downscale_ratio - pixels.shape[1])
            )
        return pixels

    def memory_used_encode(self, shape, dtype):
        if not self.with_encoder:
            raise RuntimeError(
                "This Kandinsky 6 audio VAE cannot encode audio. Load the version with an encoder."
            )
        return shape[0] * 135_000_000 * mm.dtype_size(dtype)

    def memory_used_decode(self, shape, dtype):
        # BigVGAN peak measured upstream, in elements per latent frame plus fixed overhead.
        return (shape[0] * 40_000_000 * shape[1] + 380_000_000) * mm.dtype_size(dtype)

    def _tile_bounded_shape(self, shape, tile_x, tile_y, tile_t):
        return (1, min(shape[1], tile_x or 256, 256), shape[2])

    # Comfy's 1D routes pop tile_y even when the caller omitted it.
    def decode_tiled(
        self,
        samples,
        tile_x=None,
        tile_y=None,
        overlap=None,
        tile_t=None,
        overlap_t=None,
    ):
        return super().decode_tiled(samples, tile_x, 1, overlap)

    def encode_tiled(
        self,
        pixel_samples,
        tile_x=None,
        tile_y=None,
        overlap=None,
        tile_t=None,
        overlap_t=None,
    ):
        return super().encode_tiled(pixel_samples, tile_x, 1, overlap)

    def decode_tiled_1d(self, samples, tile_x=256, overlap=None):
        # K6 latents are [B,T,40], but Comfy's 1D tiler always slices the final axis.
        tile = min(samples.shape[1], tile_x or 256, 256)
        budget = self.patcher.get_free_memory(self.device)
        while (
            tile > 2
            and self.memory_used_decode((1, tile, self.latent_channels), self.vae_dtype)
            > budget
        ):
            tile //= 2
        overlap = tile // 4 if overlap is None else min(overlap, tile // 4)

        def decode(chunk):
            latent = chunk.transpose(1, 2).to(device=self.device, dtype=self.vae_dtype)
            return self.first_stage_model.decode(latent).to(
                dtype=self.vae_output_dtype()
            )

        return comfy.utils.tiled_scale_multidim(
            samples.transpose(1, 2),
            decode,
            tile=(tile,),
            overlap=overlap,
            upscale_amount=self.upscale_ratio,
            out_channels=self.output_channels,
            output_device=self.output_device,
        )

    def encode_tiled_1d(self, samples, tile_x=256 * 2048, overlap=64 * 2048):
        ratio = self.downscale_ratio
        tile = max(1, tile_x // ratio) * ratio
        overlap = min(overlap // ratio * ratio, tile - ratio)
        # The encoder floors the duration. A final partial tile cannot produce a latent.
        if overlap == 0 and 0 < samples.shape[-1] % tile < ratio:
            samples = samples[..., : samples.shape[-1] // ratio * ratio]

        def encode(chunk):
            waveform = chunk.to(device=self.device, dtype=self.vae_dtype)
            return (
                self.first_stage_model.encode(waveform)
                .transpose(1, 2)
                .to(dtype=self.vae_output_dtype())
            )

        return comfy.utils.tiled_scale_multidim(
            samples,
            encode,
            tile=(tile,),
            overlap=overlap,
            upscale_amount=lambda length: length // ratio,
            out_channels=self.latent_channels,
            output_device=self.output_device,
        ).transpose(1, 2)


def load_audio_vae(sd, metadata, scaling_factor=AUDIO_DEFAULTS["scaling_factor"]):
    if metadata and metadata.get("kandinsky6_audio_vae"):
        if "bigvgan_config" not in metadata:
            raise ValueError(
                "Kandinsky 6 audio VAE metadata is missing bigvgan_config."
            )
        config = json.loads(metadata["bigvgan_config"])
    elif (
        "vae.encoder.conv_in.weight" in sd
        and "vae.decoder.conv_out.weight" in sd
        and "mel_converter.mel_basis" in sd
        and sd["mel_converter.mel_basis"].shape == (128, 1025)
        and "vocoder.conv_pre.weight" in sd
        and sd["vocoder.conv_pre.weight"].shape == (1536, 128, 7)
        and "vocoder.ups.5.0.weight" in sd
        and "vocoder.activation_post.act.beta" in sd
    ):
        config = _BIGVGAN_44K
    else:
        raise ValueError(
            "Select a Kandinsky 6 audio VAE containing MMAudio and BigVGAN weights."
        )
    return _AudioVAE(sd, config, scaling_factor)

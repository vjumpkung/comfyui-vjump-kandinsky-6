import asyncio
import importlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]

import comfy.memory_management
import comfy.model_patcher
import comfy.ops
import comfy.sample
import comfy.utils
import folder_paths
from comfy.quant_ops import QuantizedTensor

extension = importlib.import_module(ROOT.name)
loaders = importlib.import_module(f"{ROOT.name}.loaders")
sr_model = importlib.import_module(f"{ROOT.name}.video_sr.model")
sr_kvae = importlib.import_module(f"{ROOT.name}.video_sr.kvae")
sr_upscaler = importlib.import_module(f"{ROOT.name}.video_sr.latent_upscaler")
sr_sampling = importlib.import_module(f"{ROOT.name}.video_sr.sampling")

ARCHITECTURE = {
    "in_visual_dim": 8,
    "time_dim": 16,
    "model_dim": 32,
    "ff_dim": 64,
    "num_visual_blocks": 2,
    "axes_dims": [4, 6, 6],
    "n_grid": 3,
}
PIFLOW = {
    "type": "piflow",
    "nfe": 2,
    "n_grid": 3,
    "shift": 5.0,
    "num_policy_substeps": 8,
    "final_step_size_scale": 0.5,
    "eps": 1e-6,
}
METADATA = {
    "architecture": json.dumps(ARCHITECTURE),
    "rope_scale": json.dumps([1.0, 2.0, 2.0]),
    "sr": json.dumps({"lq_noise_scale": 0.7, "lq_noise_type": "ddpm"}),
    "sampler": json.dumps(PIFLOW),
}
KVAE_CONFIG = {
    "in_channels": 3,
    "out_channels": 3,
    "z_channels": 8,
    "ch": 16,
    "ch_mult": [0.5, 1, 2, 2, 4],
    "decoder_ch": 16,
    "decoder_ch_mult": [0.25, 1, 2, 2, 4],
    "num_res_blocks": 2,
    "temporal_compress_times": 4,
    "temporal_compress_start_level": 1,
    "scaling_factor": 0.910344004631042,
}
UPSCALER_CONFIG = {
    "scale": 2,
    "in_channels": 8,
    "stage_channels": [32, 16, 8],
    "num_pre_blocks": 2,
    "num_mid_blocks": 2,
    "num_post_blocks": 1,
}
RELEASED_SETTINGS = {
    "architecture": ARCHITECTURE,
    "rope_scale": [1.0, 2.0, 2.0],
    "sr": {"lq_noise_scale": 0.7, "lq_noise_type": "ddpm"},
    "sampler": PIFLOW,
}
RELEASED_LAYOUTS = {
    "x2": {"scale": 2, "num_pre_blocks": 2},
    "x4": {"scale": 4, "num_pre_blocks": 3},
}
# Upstream names of the x2 branch of the latent upscaler, as (plain, upstream).
X2_BRANCH_NAMES = (
    ("input_proj.", "mid_input_proj."),
    ("pre_blocks.", "x2_branch.adapter."),
    ("upsample_1.", "x2_branch.finisher."),
    ("mid_blocks.", "x2_branch.mid_blocks."),
    ("upsample_2.", "x2_branch.upsample."),
    ("post_blocks.", "x2_branch.blocks."),
    ("output_proj.", "x2_branch.output_proj."),
)
QUANT_ARCHITECTURE = {**ARCHITECTURE, "model_dim": 256, "ff_dim": 512}
QUANT_LAYERS = (
    ".to_query.weight",
    ".to_key.weight",
    ".to_value.weight",
    ".net.0.proj.weight",
    ".net.2.weight",
)
QUANT_FORMATS = {
    "int8_tensorwise": (
        "TensorWiseINT8Layout",
        {"per_channel": True, "convrot": True, "convrot_groupsize": 256},
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    ),
    "w6a8_int8": (
        "AsymW4A8Int8Layout",
        {"bits": 6, "group_size": 32, "convrot_groupsize": 256},
        {"format": "w6a8_int8", "group_size": 32, "convrot_groupsize": 256},
    ),
    "asym_w4a8_int8": (
        "AsymW4A8Int8Layout",
        {"bits": 4, "group_size": 16, "convrot_groupsize": 256},
        {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256},
    ),
}
DIFFUSERS_NAMES = (
    (".feed_forward.in_layer.", ".feed_forward.net.0.proj."),
    (".feed_forward.out_layer.", ".feed_forward.net.2."),
    ("time_embeddings.in_layer.", "time_embeddings.timestep_embedder.linear_1."),
    ("time_embeddings.out_layer.", "time_embeddings.timestep_embedder.linear_2."),
)


def randomize(model):
    for param in model.parameters():
        param.data.normal_(std=0.1)
    return model


def tiny_patcher(architecture=ARCHITECTURE):
    torch.manual_seed(0)
    metadata = {**METADATA, "architecture": json.dumps(architecture)}
    config = sr_model.detect_video_sr({"pooled_bias": torch.empty(1)}, metadata)
    config.set_inference_dtype(torch.float32, None)
    config.custom_operations = comfy.ops.disable_weight_init
    with patch.object(comfy.memory_management, "aimdo_enabled", False):
        model = config.get_model({}, device=torch.device("cpu"))
    randomize(model)
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def diffusers_checkpoint(patcher):
    sd = {}
    for key, value in patcher.model.diffusion_model.state_dict().items():
        for native, diffusers in DIFFUSERS_NAMES:
            key = key.replace(native, diffusers)
        sd[key] = value.clone()
    return sd


class PointwiseDiT:
    n_grid = 3

    def __call__(self, x, timestep, transformer_options=None, collapse_grids=True):
        return x.repeat(1, self.n_grid, 1, 1, 1) * 0.3 + 0.1


def pointwise_model():
    base = SimpleNamespace(
        diffusion_model=PointwiseDiT(),
        piflow=PIFLOW,
        current_patcher=None,
        get_dtype_inference=lambda: torch.float32,
        model_sampling=SimpleNamespace(timestep=lambda sigma: sigma * 1000),
    )
    return SimpleNamespace(inner_model=SimpleNamespace(inner_model=base))


class TestSampling(unittest.TestCase):
    def test_sigmas(self):
        sigmas = sr_sampling.piflow_sigmas(2, 0.5, 5.0)
        torch.testing.assert_close(sigmas, torch.tensor([1.0, 5 / 7, 0.0]))

    def test_even_overlap_covers_axis(self):
        for length in (1, 31, 32, 33, 40, 70, 121, 400):
            for tile, overlap in [(31, 8), (32, 7), (48, 10), (32, 0), (3, 2)]:
                with self.subTest(length=length, tile=tile, overlap=overlap):
                    shared = sr_sampling.even_overlap(length, tile, overlap)
                    if length <= tile:
                        self.assertEqual(shared, 0)
                        continue
                    self.assertGreaterEqual(shared, overlap)
                    starts = range(0, length - shared, tile - shared)
                    self.assertGreaterEqual(starts[-1] + tile, length)
                    self.assertLess(starts[-1], length - shared)
        with self.assertRaisesRegex(ValueError, "smaller than the tile"):
            sr_sampling.even_overlap(100, 32, 32)

    def test_tile_size_follows_aspect(self):
        for shape, expected in [
            ((32, 32), (32, 32)),
            ((64, 64), (32, 32)),
            ((32, 48), (32, 48)),
            ((48, 32), (48, 32)),
            ((90, 160), (32, 48)),
        ]:
            self.assertEqual(sr_sampling.tile_size(*shape), expected, shape)

    def test_node_converts_frames_to_latents(self):
        patcher = tiny_patcher()
        node = sr_sampling.VJumpKungKandinsky6VideoSRSampling
        for args, expected in [
            ((121, 9, 0.2), {"window": 31, "overlap": 3, "tile_overlap": 0.2}),
            ((17, 0, 0.5), {"window": 5, "overlap": 0, "tile_overlap": 0.5}),
            ((17, 360, 0.0), {"window": 5, "overlap": 4, "tile_overlap": 0.0}),
        ]:
            with self.subTest(args=args):
                sampler, sigmas = node.execute(patcher, *args)
                self.assertIs(sampler.sampler_function, sr_sampling.sample_video_sr)
                self.assertEqual(sampler.extra_options, expected)
                self.assertEqual(len(sigmas), PIFLOW["nfe"] + 1)

    def test_node_rejects_other_models(self):
        with self.assertRaisesRegex(ValueError, "VideoSR diffusion model"):
            sr_sampling.VJumpKungKandinsky6VideoSRSampling.execute(
                SimpleNamespace(model=object()), 121, 9, 0.2
            )

    def test_tiles_match_a_single_pass(self):
        sigmas = sr_sampling.piflow_sigmas(2, 0.5, 5.0)
        x = torch.randn(1, 8, 9, 40, 70)
        calls = []
        kwargs = {"window": 3, "overlap": 1, "tile_overlap": 0.2}

        def run(**extra):
            return sr_sampling.sample_video_sr(
                pointwise_model(),
                x.clone(),
                sigmas,
                extra_args={"model_options": {}},
                callback=lambda info: calls.append(info),
                **kwargs,
                **extra,
            )

        tiled = run()
        self.assertEqual([info["i"] for info in calls], [0, 1])
        self.assertEqual(calls[-1]["x"].shape, x.shape)
        self.assertEqual(calls[-1]["denoised"].shape, x.shape)
        with patch.object(comfy.utils, "tiled_scale_multidim", lambda x, f, **kw: f(x)):
            single = run()
        torch.testing.assert_close(tiled, single, atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.allclose(tiled, x))

    def test_console_bar_counts_every_tile(self):
        with patch.object(sr_sampling, "tqdm") as bar:
            sr_sampling.sample_video_sr(
                pointwise_model(),
                torch.randn(1, 8, 5, 40, 40),
                sr_sampling.piflow_sigmas(2, 0.5, 5.0),
                extra_args={"model_options": {}},
                disable=True,
                window=3,
                overlap=1,
            )
        # 2 steps of 2 windows, 2 rows and 2 columns
        self.assertEqual(bar.call_args.kwargs["total"], 16)
        self.assertTrue(bar.call_args.kwargs["disable"])
        self.assertEqual(bar.return_value.__enter__().update.call_count, 16)

    def test_single_sigma_returns_input(self):
        x = torch.randn(1, 8, 1, 4, 4)
        out = sr_sampling.sample_video_sr(None, x, torch.tensor([0.0]))
        self.assertIs(out, x)

    def test_ksampler_path_with_tiles(self):
        patcher = tiny_patcher()
        sampler, sigmas = sr_sampling.VJumpKungKandinsky6VideoSRSampling.execute(
            patcher, 9, 5, 0.2
        )
        latent = torch.randn(1, 8, 5, 40, 40)
        noise = torch.randn_like(latent)
        cond = [[None, {}]]
        steps = []
        out = comfy.sample.sample_custom(
            patcher,
            noise,
            1.0,
            sampler,
            sigmas,
            cond,
            cond,
            latent,
            callback=lambda i, *args: steps.append(i),
            disable_pbar=True,
            seed=1,
        )
        self.assertEqual(out.shape, latent.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(steps, [0, 1])
        self.assertFalse(torch.allclose(out, latent))


class TestKVAE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = randomize(sr_kvae.KVAE(KVAE_CONFIG)).eval()

    def single_pass(self, x):
        encoder, cache = self.model.encoder, {}
        out = [encoder(x[:, :, :1], cache)]
        rest = x[:, :, 1:]
        pad = -rest.shape[2] % 4
        if pad:
            rest = torch.cat([rest, rest[:, :, -1:].expand(-1, -1, pad, -1, -1)], 2)
        if rest.shape[2]:
            out.append(encoder(rest, cache))
        z = torch.cat([part.chunk(2, dim=1)[0] for part in out], dim=2)
        return z * self.model.scaling_factor

    def test_encode_streams_like_one_pass(self):
        for frames in (1, 5, 6, 7, 9):
            with self.subTest(frames=frames):
                x = torch.randn(1, 3, frames, 32, 48)
                z = self.model.encode(x)
                self.assertEqual(z.shape, (1, 8, (frames + 2) // 4 + 1, 2, 3))
                torch.testing.assert_close(z, self.single_pass(x))

    def test_short_tail_repeats_the_last_frame(self):
        for frames in (6, 7, 8):
            with self.subTest(frames=frames):
                x = torch.randn(1, 3, frames, 32, 32)
                tail = x[:, :, -1:].expand(-1, -1, 9 - frames, -1, -1)
                padded = torch.cat([x, tail], 2)
                torch.testing.assert_close(
                    self.model.encode(x), self.model.encode(padded)
                )

    def test_decode_is_causal(self):
        z = torch.randn(1, 8, 3, 2, 3)
        frames = self.model.decode(z)
        self.assertEqual(frames.shape, self.model.decode_output_shape(z.shape))
        self.assertEqual(frames.shape, (1, 3, 9, 32, 48))
        torch.testing.assert_close(self.model.decode(z[:, :, :2]), frames[:, :, :5])
        buffer = torch.empty_like(frames)
        self.assertIs(self.model.decode(z, output_buffer=buffer), buffer)
        torch.testing.assert_close(buffer, frames)

    def wrap(self):
        metadata = {"kandinsky_sr.kvae": json.dumps(KVAE_CONFIG)}
        return sr_kvae.load_kvae(self.model.state_dict(), metadata)

    def test_native_vae_interface(self):
        vae = self.wrap()
        self.assertEqual(
            (vae.temporal_compression_decode(), vae.spacial_compression_decode()),
            (4, 16),
        )
        pixels = torch.rand(5, 64, 64, 3)
        latent = vae.encode(pixels)
        self.assertEqual(latent.shape, (1, 8, 2, 4, 4))
        frames = vae.decode(latent)
        self.assertEqual(frames.shape, (1, 5, 64, 64, 3))
        self.assertTrue(frames.min() >= 0 and frames.max() <= 1)
        with torch.inference_mode():
            tiled = vae.decode_tiled(
                latent, tile_x=2, tile_y=2, overlap=1, tile_t=2, overlap_t=1
            )
            encoded = vae.encode_tiled(
                pixels, tile_x=32, tile_y=32, overlap=16, tile_t=5, overlap_t=1
            )
        self.assertEqual(tiled.shape, frames.shape)
        self.assertEqual(encoded.shape, latent.shape)
        clone = vae.clone()
        self.assertIs(clone.first_stage_model, vae.first_stage_model)
        self.assertEqual(clone.decode(latent).shape, frames.shape)

    def test_embedded_config_wins_over_the_released_one(self):
        state = self.model.state_dict()
        with patch.object(sr_kvae, "RELEASED_CONFIG", KVAE_CONFIG):
            vae = sr_kvae.load_kvae(state, None)
            self.assertEqual(
                vae.first_stage_model.scaling_factor, KVAE_CONFIG["scaling_factor"]
            )
            embedded = {**KVAE_CONFIG, "scaling_factor": 0.5}
            vae = sr_kvae.load_kvae(state, {"kandinsky_sr.kvae": json.dumps(embedded)})
            self.assertEqual(vae.first_stage_model.scaling_factor, 0.5)

    def test_other_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Select a Kandinsky VideoSR VAE"):
            sr_kvae.load_kvae({"decoder.conv_in.conv.weight": torch.zeros(1)}, None)

    def test_released_config_has_the_published_layout(self):
        with torch.device("meta"):
            model = sr_kvae.KVAE(sr_kvae.RELEASED_CONFIG)
        self.assertEqual(len(model.state_dict()), 378)


class TestLatentUpscaler(unittest.TestCase):
    def load(self, scale):
        config = {**UPSCALER_CONFIG, "scale": scale}
        torch.manual_seed(0)
        model = randomize(sr_upscaler.LatentUpscaler(config, dtype=torch.float32))
        # Checkpoints name the norm weights ".norm.gamma" and the module ".norm_layer".
        sd = {
            key.replace(".norm_layer.gamma", ".norm.gamma"): value
            for key, value in model.state_dict().items()
        }
        self.assertTrue(any(".norm.gamma" in key for key in sd))
        metadata = {"kandinsky_sr.latent_upscaler": json.dumps(config)}
        return sr_upscaler.load_latent_upscaler(sd, metadata)

    def test_scales_the_latent(self):
        for scale in (2, 4):
            with self.subTest(scale=scale):
                patcher = self.load(scale)
                samples = {
                    "samples": torch.randn(1, 8, 5, 36, 40),
                    "noise_mask": torch.ones(1, 1, 5, 36, 40),
                    "batch_index": [0],
                }
                (out,) = sr_upscaler.VJumpKungKandinsky6LatentUpscale.execute(
                    patcher, samples
                )
                self.assertEqual(
                    out["samples"].shape, (1, 8, 5, 36 * scale, 40 * scale)
                )
                self.assertEqual(out["samples"].dtype, torch.float32)
                self.assertTrue(torch.isfinite(out["samples"]).all())
                self.assertNotIn("noise_mask", out)
                self.assertEqual(out["batch_index"], [0])
                self.assertIn("noise_mask", samples)

    def test_single_tile_matches_the_model(self):
        patcher = self.load(2)
        z = torch.randn(1, 8, 5, 20, 24)
        (out,) = sr_upscaler.VJumpKungKandinsky6LatentUpscale.execute(
            patcher, {"samples": z}
        )
        torch.testing.assert_close(
            out["samples"].float(), self.forward(patcher, z), atol=2e-2, rtol=2e-2
        )

    def forward(self, patcher, z):
        patcher.patch_model(device_to=patcher.load_device)
        with torch.inference_mode():
            z = z.to(patcher.load_device, patcher.model_dtype())
            return patcher.model(z).cpu().float()

    def upstream_sd(self, scale, num_pre_blocks, upstream_names):
        config = {**UPSCALER_CONFIG, "scale": scale, "num_pre_blocks": num_pre_blocks}
        torch.manual_seed(0)
        model = randomize(sr_upscaler.LatentUpscaler(config, dtype=torch.float32))
        sd = {}
        for key, value in model.state_dict().items():
            key = key.replace(".norm_layer.gamma", ".norm.gamma")
            for plain, upstream in X2_BRANCH_NAMES if upstream_names else ():
                if key.startswith(plain):
                    key = upstream + key[len(plain) :]
                    break
            sd[key] = value
        return sd, config

    def test_released_layouts_without_metadata(self):
        released = {
            k: v
            for k, v in UPSCALER_CONFIG.items()
            if k not in ("scale", "num_pre_blocks")
        }
        z = torch.randn(1, 8, 3, 8, 8)
        with (
            patch.object(sr_upscaler, "RELEASED_CONFIG", released),
            patch.object(sr_upscaler, "RELEASED_LAYOUTS", RELEASED_LAYOUTS),
        ):
            for name, layout in RELEASED_LAYOUTS.items():
                with self.subTest(layout=name):
                    sd, config = self.upstream_sd(**layout, upstream_names=name == "x2")
                    self.assertEqual("mid_input_proj.0.weight" in sd, name == "x2")
                    patcher = sr_upscaler.load_latent_upscaler(sd, None)
                    self.assertEqual(patcher.model.scale, layout["scale"])
                    self.assertEqual(
                        len(patcher.model.pre_blocks), layout["num_pre_blocks"]
                    )
                    plain, _ = self.upstream_sd(**layout, upstream_names=False)
                    metadata = {"kandinsky_sr.latent_upscaler": json.dumps(config)}
                    expected = sr_upscaler.load_latent_upscaler(plain, metadata)
                    torch.testing.assert_close(
                        self.forward(patcher, z), self.forward(expected, z)
                    )

    def test_other_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Select a Kandinsky VideoSR latent"):
            sr_upscaler.load_latent_upscaler(
                {"input_proj.0.weight": torch.zeros(1)}, None
            )

    def test_released_configs_have_the_published_layout(self):
        for layout, keys in [("x2", 133), ("x4", 175)]:
            with self.subTest(layout=layout), torch.device("meta"):
                config = {
                    **sr_upscaler.RELEASED_CONFIG,
                    **sr_upscaler.RELEASED_LAYOUTS[layout],
                }
                model = sr_upscaler.LatentUpscaler(config, dtype=torch.bfloat16)
                self.assertEqual(len(model.state_dict()), keys)


class TestLoader(unittest.TestCase):
    def write(self, directory, tensors, metadata=None):
        path = Path(directory) / "model.safetensors"
        save_file(tensors, str(path), metadata=metadata)
        return str(path)

    def test_loads_a_diffusers_checkpoint(self):
        source = tiny_patcher()
        sd = diffusers_checkpoint(source)
        self.assertIn("time_embeddings.timestep_embedder.linear_1.weight", sd)
        self.assertIn("visual_transformer_blocks.0.feed_forward.net.0.proj.weight", sd)
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, sd, METADATA)
            with self.assertNoLogs(level="WARNING"):
                patcher = loaders.load_model(path, disable_dynamic=True)
        model = patcher.model
        self.assertIsInstance(model, sr_model.VideoSRModel)
        self.assertEqual(model.piflow, PIFLOW)
        self.assertEqual(model.model_config.sampling_settings["shift"], 5.0)
        self.assertEqual(model.model_config.sampling_settings["noise_scale"], 0.7)
        loaded = model.diffusion_model.state_dict()
        for key, value in source.model.diffusion_model.state_dict().items():
            torch.testing.assert_close(
                loaded[key].float(), value.float(), atol=1e-2, rtol=1e-2, msg=key
            )

    def test_released_settings_fill_in_missing_metadata(self):
        sd = diffusers_checkpoint(tiny_patcher())
        released = {"format": "pt", "quantized_format": "int8 convrot"}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(sr_model, "RELEASED_SETTINGS", RELEASED_SETTINGS),
        ):
            path = self.write(directory, sd, released)
            with self.assertNoLogs(level="WARNING"):
                model = loaders.load_model(path, disable_dynamic=True).model
            self.assertEqual(model.piflow, PIFLOW)
            self.assertEqual(model.model_config.sampling_settings["shift"], 5.0)
            self.assertEqual(model.model_config.sampling_settings["noise_scale"], 0.7)
            partial = {
                "sr": json.dumps({"lq_noise_scale": 0.5, "lq_noise_type": "ddpm"}),
                "sampler": json.dumps({**PIFLOW, "shift": 3.0}),
            }
            path = self.write(directory, sd, partial)
            model = loaders.load_model(path, disable_dynamic=True).model
            self.assertEqual(model.piflow["shift"], 3.0)
            self.assertEqual(model.model_config.sampling_settings["shift"], 3.0)
            self.assertEqual(model.model_config.sampling_settings["noise_scale"], 0.5)
            self.assertEqual(model.piflow["nfe"], PIFLOW["nfe"])

    def test_released_settings_have_the_published_layout(self):
        config = sr_model.detect_video_sr({"pooled_bias": torch.empty(1)}, None)
        self.assertEqual(
            config.piflow,
            {
                "type": "piflow",
                "nfe": 2,
                "shift": 5.0,
                "num_policy_substeps": 128,
                "final_step_size_scale": 0.5,
                "eps": 1e-6,
            },
        )
        self.assertEqual(config.sampling_settings["shift"], 5.0)
        self.assertEqual(config.sampling_settings["noise_scale"], 0.7)
        self.assertEqual(config.unet_config["rope_scale_factor"], [1.0, 2.0, 2.0])
        self.assertEqual(config.unet_config["n_grid"], 10)
        config.set_inference_dtype(torch.bfloat16, None)
        model = config.get_model({}, device=torch.device("meta"))
        self.assertEqual(len(model.diffusion_model.state_dict()), 459)
        self.assertEqual(
            len(config.process_unet_state_dict(model.diffusion_model.state_dict())), 459
        )

    def test_rejects_unsupported_settings(self):
        sd = {"pooled_bias": torch.zeros(1)}
        for key, value, message in [
            ("sampler", {**PIFLOW, "type": "euler"}, "sampler 'euler'"),
            ("sr", {"lq_noise_scale": 0.7, "lq_noise_type": "gauss"}, "'gauss'"),
        ]:
            with self.subTest(key=key):
                metadata = {**METADATA, key: json.dumps(value)}
                with self.assertRaisesRegex(ValueError, message):
                    sr_model.detect_video_sr(sd, metadata)

    def test_other_checkpoints_are_not_claimed(self):
        self.assertIsNone(sr_model.detect_video_sr({"x": torch.zeros(1)}, METADATA))
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, {"x": torch.zeros(1)})
            with self.assertRaisesRegex(ValueError, "video\\+audio or VideoSR"):
                loaders.load_model(path, disable_dynamic=True)


class TestQuantizedLoader(unittest.TestCase):
    def test_quantized_layers_load_and_run(self):
        for name, (layout, kwargs, conf) in QUANT_FORMATS.items():
            with self.subTest(format=name):
                sd = diffusers_checkpoint(tiny_patcher(QUANT_ARCHITECTURE))
                sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
                quantized, reference = dict(sd), dict(sd)
                payload = torch.tensor(
                    list(json.dumps(conf).encode()), dtype=torch.uint8
                )
                for key in [k for k in sd if k.endswith(QUANT_LAYERS)]:
                    weight = QuantizedTensor.from_float(sd[key], layout, **kwargs)
                    del quantized[key]
                    quantized.update(weight.state_dict(key))
                    quantized[key.removesuffix(".weight") + ".comfy_quant"] = (
                        payload.clone()
                    )
                    reference[key] = weight.dequantize()
                metadata = {**METADATA, "architecture": json.dumps(QUANT_ARCHITECTURE)}
                with tempfile.TemporaryDirectory() as directory:
                    paths = []
                    for tensors in (quantized, reference):
                        paths.append(str(Path(directory) / f"{len(paths)}.safetensors"))
                        save_file(tensors, paths[-1], metadata=metadata)
                    with self.assertNoLogs(level="WARNING"):
                        fast = loaders.load_model(paths[0], disable_dynamic=True)
                    plain = loaders.load_model(paths[1], disable_dynamic=True)
                block = fast.model.diffusion_model.visual_transformer_blocks[0]
                self.assertIsInstance(
                    block.self_attention.to_key.weight, QuantizedTensor
                )
                self.assertEqual(block.self_attention.to_key.quant_format, name)
                self.assertIsInstance(
                    block.feed_forward.out_layer.weight, QuantizedTensor
                )
                self.assertNotIsInstance(
                    block.self_attention.out_layer.weight, QuantizedTensor
                )
                x = torch.randn(1, 8, 3, 6, 6)
                timestep = torch.tensor([700.0])
                outputs = []
                for patcher in (fast, plain):
                    dit = patcher.model.diffusion_model
                    dtype = patcher.model.get_dtype_inference()
                    outputs.append(
                        dit(x.to(dtype), timestep, collapse_grids=False).float()
                    )
                self.assertEqual(outputs[0].shape, (1, 24, 3, 6, 6))
                self.assertTrue(torch.isfinite(outputs[0]).all())
                error = (outputs[0] - outputs[1]).abs().max() / outputs[1].abs().max()
                self.assertLess(float(error), 0.1)


class TestExampleWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        comfy_root = Path(folder_paths.__file__).resolve().parent
        stock = set(
            re.findall(
                r'^\s*"(\w+)":\s*\w+,',
                (comfy_root / "nodes.py").read_text(encoding="utf-8"),
                re.M,
            )
        )
        for path in (comfy_root / "comfy_extras").glob("*.py"):
            stock.update(
                re.findall(r'node_id\s*=\s*"(\w+)"', path.read_text(encoding="utf-8"))
            )
        pack = asyncio.run(extension.comfy_entrypoint())
        cls.ours = {node.__name__: node for node in asyncio.run(pack.get_node_list())}
        cls.known = stock | set(cls.ours) | {"MarkdownNote", "Note"}
        cls.workflows = {
            path.name: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((ROOT / "example_workflows").glob("*.json"))
        }

    def test_every_node_type_exists(self):
        self.assertIn("Kandinsky 6 VideoSR 2x.json", self.workflows)
        for name, workflow in self.workflows.items():
            for node in workflow["nodes"]:
                self.assertIn(node["type"], self.known, name)

    def test_links_match_their_nodes(self):
        for name, workflow in self.workflows.items():
            nodes = {node["id"]: node for node in workflow["nodes"]}
            self.assertEqual(len(nodes), len(workflow["nodes"]), name)
            for link_id, source, out_slot, target, in_slot, kind in workflow["links"]:
                with self.subTest(workflow=name, link=link_id):
                    self.assertIn(link_id, nodes[source]["outputs"][out_slot]["links"])
                    self.assertEqual(nodes[target]["inputs"][in_slot]["link"], link_id)
                    self.assertLessEqual(link_id, workflow["last_link_id"])

    def test_extension_inputs_exist_in_the_schemas(self):
        for name, workflow in self.workflows.items():
            for node in workflow["nodes"]:
                if node["type"] not in self.ours:
                    continue
                schema = self.ours[node["type"]].GET_SCHEMA()
                ids = {item.id for item in schema.inputs}
                self.assertLessEqual({i["name"] for i in node["inputs"]}, ids, name)
                outputs = [out.display_name or out.id for out in schema.outputs]
                self.assertEqual(len(node["outputs"]), len(outputs), node["type"])

    def test_loaders_link_their_models(self):
        directories = {
            "VJumpKungKandinsky6ModelLoader": "diffusion_models",
            "UNETLoader": "diffusion_models",
            "VJumpKungKandinsky6DualCLIPLoader": "text_encoders",
            "VAELoader": "vae",
            "VJumpKungKandinsky6AudioVAELoader": "vae",
            "VJumpKungKandinsky6VideoSRVAELoader": "vae",
            "VJumpKungKandinsky6LatentUpscaleModelLoader": "latent_upscale_models",
        }
        for name, workflow in self.workflows.items():
            for node in workflow["nodes"]:
                values = node.get("widgets_values") or []
                if isinstance(values, dict):
                    values = list(values.values())
                files = [
                    v
                    for v in values
                    if isinstance(v, str) and v.endswith(".safetensors")
                ]
                models = node["properties"].get("models", [])
                with self.subTest(workflow=name, node=node["id"]):
                    self.assertEqual([m["name"] for m in models], files)
                    for model in models:
                        self.assertNotIn("/", model["name"])
                        self.assertTrue(
                            model["url"].startswith("https://huggingface.co/")
                        )
                        self.assertIn("/resolve/", model["url"])
                        self.assertTrue(model["url"].endswith("/" + model["name"]))
                        self.assertEqual(model["directory"], directories[node["type"]])


if __name__ == "__main__":
    unittest.main()

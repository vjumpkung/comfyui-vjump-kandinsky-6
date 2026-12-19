import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT)]

import video_sr as sr
from video_sr import pipeline, sampler
from video_sr.kvae import KVAEModel
from video_sr.latent_upscaler import LatentUpscalerModel
from video_sr.model import KandinskyVSRDiT

import comfy.ops
from comfy_api.latest import InputImpl, Types


def passthrough(models, video, plan, seed, first_frame, progress):
    yield from video.movedim(1, -1).clone().split(8)


class TestVideoSR(unittest.TestCase):
    def setUp(self):
        self.models = (
            SimpleNamespace(
                sampler={"nfe": 2},
                patcher=SimpleNamespace(load_device=torch.device("cpu")),
            ),
            None,
            SimpleNamespace(scale=2),
        )

    def test_windows_preserve_order_and_length(self):
        for n, width, overlap in [
            (1, 121, 9),
            (17, 17, 9),
            (18, 17, 0),
            (360, 121, 9),
            (361, 361, 9),
            (362, 361, 9),
            (736, 361, 33),
            (80, 17, 16),
            (79, 20, 4),
        ]:
            with (
                self.subTest(n=n, width=width, overlap=overlap),
                patch.object(pipeline, "upscale", passthrough),
            ):
                frames = torch.arange(n, dtype=torch.uint8)[:, None, None, None].expand(
                    -1, 2, 3, 3
                )
                chunks = sr._sample(
                    self.models, iter(frames), n + 7, 2, 123, width, overlap, 0.2
                )
                torch.testing.assert_close(torch.cat(list(chunks)), frames)

    def test_fade_and_padding(self):
        calls = []

        def render(models, video, plan, seed, first_frame, progress):
            calls.append((len(video), first_frame))
            yield from torch.full_like(
                video.movedim(1, -1), (len(calls) - 1) * 100
            ).split(8)

        frames = torch.zeros(28, 1, 1, 3, dtype=torch.uint8)
        with patch.object(pipeline, "upscale", render):
            chunks = sr._sample(
                self.models, iter(frames), len(frames), 2, 42, 17, 9, 0.2
            )
            values = torch.cat(list(chunks))[:, 0, 0, 0]
        self.assertEqual(calls, [(17, 0), (17, 2), (17, 4)])
        self.assertEqual(values[8:16].tolist(), list(range(10, 90, 10)))
        self.assertEqual(values[-3:].tolist(), [200] * 3)
        self.assertEqual(len(values), len(frames))

    def test_overlap_validation(self):
        with self.assertRaisesRegex(ValueError, "overlap_frames"):
            list(sr._sample(self.models, iter([]), 0, 2, 42, 17, 17, 0.2))

    def test_seeded_noise_and_spatial_grid(self):
        noise = torch.zeros(31, 4, 6, 3)
        first, second = (
            sampler.degraded_start(noise, 42, 0.7, "ddpm", first_frame=start)
            for start in (0, 28)
        )
        torch.testing.assert_close(first[-3:], second[:3])
        plan = pipeline.Plan(9, 360, 360, 2.0, 0.2)
        self.assertEqual(plan.padded, (368, 368))
        self.assertEqual(plan.tops, (0, 112))
        self.assertEqual(pipeline.Plan(9, 512, 768, 2.25, 0.2).out_size, (1152, 1728))

    def test_streaming_video_and_audio(self):
        rate = Fraction(30000, 1001)
        inputs = Types.VideoComponents(
            images=torch.rand(42, 16, 24, 3),
            frame_rate=rate,
            audio={"waveform": torch.rand(1, 1, 72000), "sample_rate": 48000},
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sr.folder_paths, "get_temp_directory", return_value=tmp),
            patch.object(pipeline, "upscale", passthrough),
        ):
            source = InputImpl.VideoFromComponents(inputs)
            for _ in range(2):
                source = sr.VJumpKungKandinsky6VideoSRSampler.execute(
                    self.models, source, "2x", 42, 17, 5, 0.2
                )[0]
                parts = source.get_components()
                self.assertEqual(parts.frame_rate, rate)
                self.assertEqual(parts.images.shape, inputs.images.shape)
                self.assertLess(
                    abs(parts.audio["waveform"].shape[-1] - round(42 / rate * 48000)),
                    1024,
                )

    def test_tiny_models(self):
        config = dict(
            in_channels=3,
            out_channels=3,
            z_channels=8,
            ch=8,
            ch_mult=[1, 1, 1, 2, 2],
            decoder_ch=8,
            decoder_ch_mult=[1, 1, 1, 2, 2],
            num_res_blocks=1,
            temporal_compress_times=4,
            temporal_compress_start_level=1,
            scaling_factor=1.0,
        )
        kvae = KVAEModel(config, dtype=torch.float32)
        up = LatentUpscalerModel(
            dict(
                scale=2,
                in_channels=8,
                stage_channels=[8, 8, 8],
                num_pre_blocks=1,
                num_mid_blocks=1,
                num_post_blocks=1,
            ),
            dtype=torch.float32,
        )
        dit = KandinskyVSRDiT(
            in_visual_dim=8,
            n_grid=3,
            time_dim=16,
            model_dim=32,
            ff_dim=64,
            num_visual_blocks=1,
            axes_dims=(4, 6, 6),
            dtype=torch.float32,
            operations=comfy.ops.manual_cast,
        )
        for model in (kvae, up, dit):
            for weight in model.parameters():
                weight.data.normal_(std=0.02)
        settings = dict(
            nfe=2, final_step_size_scale=0.5, shift=5.0, eps=1e-6, num_policy_substeps=3
        )
        pixels = torch.rand(1, 3, 9, 16, 16)
        latent = torch.cat(
            list(kvae.encode_segments([pixels[..., :5, :, :], pixels[..., 5:, :, :]])),
            dim=2,
        )
        start = up(latent)[0].movedim(0, -1)
        output = sampler.sample_piflow(dit, start, settings, torch.float32)
        result = torch.cat(
            list(kvae.decode_segments(output.movedim(-1, 0)[None], 1)), dim=2
        )
        self.assertEqual(result.shape, (1, 3, 9, 32, 32))
        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()

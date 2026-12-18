import asyncio
import importlib
import inspect
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]

import comfy.memory_management
import comfy.ops
import comfy.utils

extension = importlib.import_module(ROOT.name)
nodes = extension.nodes_k6


class VideoVAE:
    def spacial_compression_encode(self):
        return 8

    def encode(self, pixels):
        frames, h, w, channels = pixels.shape
        assert frames == 1 and channels == 3
        return pixels.mean().expand(1, 16, 1, h // 8, w // 8)


class TestKandinsky6(unittest.TestCase):
    def test_repackaged_audio_vae(self):
        audio = extension.audio_vae
        with (
            torch.device("meta"),
            patch.object(comfy.memory_management, "aimdo_enabled", False),
        ):
            sd = audio.Kandinsky6AudioVAE(
                audio._BIGVGAN_44K, with_encoder=True
            ).state_dict()
            vae = audio.load_audio_vae(sd, {"format": "pt"}, scaling_factor=0.417)
            self.assertTrue(vae.with_encoder)
            self.assertEqual(vae.upscale_ratio, 1024)
            self.assertEqual(vae.first_stage_model.scaling_factor, 0.417)
            self.assertEqual(
                vae.first_stage_model.vocoder.conv_post.weight.shape, (1, 24, 7)
            )
            del sd["mel_converter.mel_basis"]
            with self.assertRaisesRegex(ValueError, "Kandinsky 6 audio VAE"):
                audio.load_audio_vae(sd, None)

    def test_audio_vae_keeps_embedded_config(self):
        config = {"upsample_rates": [4, 4]}
        metadata = {"kandinsky6_audio_vae": "1", "bigvgan_config": json.dumps(config)}
        with patch.object(extension.audio_vae, "_AudioVAE") as build:
            extension.audio_vae.load_audio_vae({}, metadata)
            build.assert_called_once_with({}, config, 0.5302)

    def test_quantized_diffusers_projection_keeps_scales(self):
        source = "visual_transformer_blocks.0.video_dec_block.feed_forward.net.0.proj."
        target = "visual_blocks.0.videoT.feed_forward.in_layer."
        for scales in (["weight_scale"], ["weight_s_rel", "weight_s_channel"]):
            sd = {source + k: object() for k in ["weight", "comfy_quant", *scales]}
            native = extension.detection.to_native_state_dict(sd)
            self.assertEqual(
                native, {k.replace(source, target): v for k, v in sd.items()}
            )

    def test_registration(self):
        pack = asyncio.run(extension.comfy_entrypoint())
        ids = set()
        for node in asyncio.run(pack.get_node_list()):
            schema = node.GET_SCHEMA()
            self.assertEqual(schema.node_id, node.__name__)
            self.assertTrue(schema.node_id.startswith("VJumpKungKandinsky6"))
            self.assertTrue(schema.display_name.startswith("VJUMPKUNG "))
            self.assertNotIn(schema.node_id, ids)
            ids.add(schema.node_id)
            params = inspect.signature(node.execute).parameters
            self.assertEqual(set(params), {item.id for item in schema.inputs})
            for item in schema.inputs:
                if item.optional:
                    self.assertIsNot(params[item.id].default, inspect.Parameter.empty)

    def setUp(self):
        self.latent = nodes.VJumpKungKandinsky6EmptyLatent.execute(40, 32, 9, 2)[0]
        self.start = torch.full((1, 32, 40, 3), 0.25)
        self.end = torch.full((1, 48, 32, 3), 0.75)
        self.cond = [[torch.zeros(1, 5, 32), {"pooled_output": torch.zeros(1, 32)}]]

    def frames(self, start, end, pin=False):
        return nodes.VJumpKungKandinsky6ImageToVideoAudio.execute(
            self.cond, self.cond, self.latent, start, end, VideoVAE(), pin
        )

    def test_pair_is_ordered_and_does_not_pin(self):
        positive, negative, result = self.frames(self.start, self.end)
        self.assertIs(result, self.latent)
        self.assertNotIn("noise_mask", result)
        self.assertNotIn("k6_reference", self.cond[0][1])
        reference = positive[0][1]["k6_reference"]
        self.assertEqual(reference.shape, (1, 16, 2, 4, 5))
        torch.testing.assert_close(reference[0, 0, :, 0, 0], torch.tensor([0.25, 0.75]))
        self.assertIs(reference, negative[0][1]["k6_reference"])

    def test_optional_images(self):
        self.assertIs(self.frames(None, None)[2], self.latent)
        first, _, latent = self.frames(self.start, None)
        self.assertEqual(first[0][1]["k6_reference"].shape[2], 1)
        self.assertNotIn("noise_mask", latent)
        last, _, latent = self.frames(None, self.end)
        self.assertNotIn("k6_reference", last[0][1])
        self.assertEqual(
            latent["noise_mask"].unbind()[0][0].flatten().tolist(), [1, 1, 0]
        )

    def test_audio_padding_preserves_frame_masks(self):
        _, _, pinned = self.frames(self.start, self.end, pin=True)
        track = {"samples": torch.ones(2, 3, 40), "noise_mask": torch.zeros(2, 1, 2, 5)}
        result = nodes.VJumpKungKandinsky6SetAudio.execute(pinned, track)[0]
        video, audio = result["samples"].unbind()
        vm, am = result["noise_mask"].unbind()
        self.assertEqual(vm[0].flatten().tolist(), [0, 1, 0])
        self.assertEqual(video[1, 0, :, 0, 0].tolist(), [0.25, 0, 0.75])
        self.assertEqual(audio.shape, (2, 17, 40))
        torch.testing.assert_close(comfy.utils.reshape_mask(am, audio.shape), 1 - audio)

    def test_reference_positions_and_crop(self):
        # Capture the actual rotary matrices used by the first AV block.
        with patch.object(comfy.memory_management, "aimdo_enabled", False):
            model = extension.model.Kandinsky6NativeAVDiT(
                model_dim=32,
                model_dim_a=32,
                time_dim=32,
                time_dim_a=32,
                ff_dim=64,
                ff_dim_a=64,
                in_text_dim=32,
                in_text_dim2=32,
                axes_dims=(8, 4, 4),
                head_dim_a=16,
                num_text_blocks=1,
                num_visual_blocks=1,
                dtype=torch.float32,
                device="cpu",
                operations=comfy.ops.disable_weight_init,
            )
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.02)
        positive, _, latent = self.frames(self.start, self.end)
        video, audio = latent["samples"].unbind()
        seen = {}

        def capture(block, args):
            seen["rope"] = args[6]

        model.visual_blocks[0].register_forward_pre_hook(capture)
        v, a = model(
            [video, audio],
            torch.ones(2),
            context=torch.randn(2, 5, 32),
            y=torch.randn(2, 32),
            k6_reference=positive[0][1]["k6_reference"],
        )
        self.assertEqual(v.shape, video.shape)
        self.assertEqual(a.shape, audio.shape)
        self.assertTrue(v.isfinite().all() and a.isfinite().all())
        rope = seen["rope"].unflatten(1, (5, 6))
        torch.testing.assert_close(rope[:, 3:], rope[:, [0, 2]])
        self.assertFalse(torch.equal(rope[:, 1], rope[:, 4]))


if __name__ == "__main__":
    unittest.main()

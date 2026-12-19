import asyncio
import importlib
import inspect
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]

import comfy.memory_management
import comfy.model_patcher
import comfy.ops
import comfy.samplers
import comfy.utils

extension = importlib.import_module(ROOT.name)
nodes = extension.nodes_k6


class VideoVAE:
    def spacial_compression_encode(self):
        return 8

    def encode(self, pixels):
        frames, h, w, channels = pixels.shape
        assert frames % 4 == 1 and channels == 3
        return pixels.mean().expand(1, 16, frames // 4 + 1, h // 8, w // 8)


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

    def test_audio_to_video_trim_pad_and_mono(self):
        empty = nodes.VJumpKungKandinsky6EmptyLatent.execute(40, 32, 9, 1)[0]
        vae = SimpleNamespace(encode=lambda x: x[:, 1023::1024].expand(-1, -1, 40))
        node = nodes.VJumpKungKandinsky6AudioToVideo
        audio = {"waveform": torch.ones(1, 2, 16000), "sample_rate": 44100}
        audio["waveform"][:, 1] = 0
        pos, neg, latent, source = node.execute(self.cond, self.cond, empty, audio, vae)
        self.assertEqual(pos[0][1]["k6_held"], "audio")
        self.assertEqual(neg[0][1]["k6_held"], "audio")
        self.assertNotIn("k6_held", self.cond[0][1])
        self.assertEqual(source["waveform"].shape, (1, 1, 16538))
        self.assertTrue((source["waveform"][..., :16000] == 0.5).all())
        self.assertFalse(source["waveform"][..., 16000:].any())
        self.assertFalse(latent["noise_mask"].unbind()[1].any())
        self.assertEqual(latent["samples"].unbind()[1].shape, (1, 16, 40))
        audio["waveform"] = torch.ones(1, 2, 18000)
        trimmed = node.execute(self.cond, self.cond, empty, audio, vae)[3]
        self.assertEqual(trimmed["waveform"].shape[-1], 16538)
        audio["waveform"] = torch.zeros(1, 1, 12000)
        with self.assertRaisesRegex(ValueError, "too short"):
            node.execute(self.cond, self.cond, empty, audio, vae)

    def test_video_to_audio_frames_and_length(self):
        empty = nodes.VJumpKungKandinsky6EmptyLatent.execute(40, 32, 9, 1)[0]
        images = torch.arange(6).float().view(-1, 1, 1, 1).expand(-1, 16, 20, 3) / 5
        node = nodes.VJumpKungKandinsky6VideoToAudio

        def run(frames):
            return node.execute(
                self.cond, self.cond, empty, frames, VideoVAE(), source_fps=12
            )

        pos, neg, latent, frames = run(images)
        self.assertEqual(pos[0][1]["k6_held"], "video")
        self.assertEqual(neg[0][1]["k6_held"], "video")
        self.assertEqual(frames.shape, (9, 32, 40, 3))
        torch.testing.assert_close(
            frames[:, 0, 0, 0], torch.tensor([0, 1, 1, 2, 2, 3, 3, 4, 4]) / 5
        )
        self.assertFalse(latent["noise_mask"].unbind()[0].any())
        with self.assertRaisesRegex(ValueError, "too short"):
            run(images[:3])

    def test_video_to_audio_image_batch(self):
        node = nodes.VJumpKungKandinsky6VideoToAudio
        self.assertEqual(node.GET_SCHEMA().inputs[3].io_type, "IMAGE")
        images = torch.rand(10, 32, 40, 4)
        for length in (1, 9):
            empty = nodes.VJumpKungKandinsky6EmptyLatent.execute(40, 32, length, 1)[0]
            _, _, latent, frames = node.execute(
                self.cond,
                self.cond,
                empty,
                images[:1] if length == 1 else images,
                VideoVAE(),
            )
            torch.testing.assert_close(frames, images[:length, :, :, :3])
            torch.testing.assert_close(
                latent["samples"].unbind()[0], VideoVAE().encode(frames)
            )

    def tiny_model(self):
        with patch.object(comfy.memory_management, "aimdo_enabled", False):
            config = extension.loaders.Kandinsky6Config(
                dict(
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
                )
            )
            config.custom_operations = comfy.ops.disable_weight_init
            model = config.get_model({}, device=torch.device("cpu"))
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.02)
        return model

    def test_media_is_clean_at_time_zero_for_both_samplers(self):
        model = self.tiny_model()
        cpu = torch.device("cpu")
        patcher = comfy.model_patcher.ModelPatcher(
            model, load_device=cpu, offload_device=cpu
        )
        empty = nodes.VJumpKungKandinsky6EmptyLatent.execute(40, 32, 9, 1)[0]
        for held, index in (("video", 0), ("audio", 1)):
            video, audio = empty["samples"].unbind()
            pos, neg, latent, _ = nodes._media_output(
                self.cond,
                self.cond,
                empty,
                torch.rand_like(video),
                torch.rand_like(audio),
                held,
                None,
            )
            streams = latent["samples"].unbind()
            clean = model.process_latent_in(latent["samples"]).unbind()[index]
            noise = comfy.nested_tensor.NestedTensor(
                tuple(torch.randn_like(t) for t in streams)
            )
            for guider in (
                nodes.PiFlowGuider(patcher),
                comfy.samplers.CFGGuider(patcher),
            ):
                if isinstance(guider, nodes.PiFlowGuider):
                    guider.set_conds(pos)
                else:
                    guider.set_conds(pos, neg)
                    guider.set_cfg(5.0)
                dit = model.diffusion_model
                with patch.object(dit, "_forward_av", wraps=dit._forward_av) as forward:
                    result = guider.sample(
                        noise,
                        latent["samples"],
                        comfy.samplers.sampler_object("euler"),
                        torch.tensor([1.0, 0.5, 0.0]),
                        denoise_mask=latent["noise_mask"],
                        disable_pbar=True,
                        seed=1,
                    ).unbind()
                self.assertGreaterEqual(forward.call_count, 2)
                for call in forward.call_args_list:
                    actual = call.args[index]
                    if index == 0:
                        actual = actual[:, :16]
                    torch.testing.assert_close(actual, clean.expand_as(actual))
                    self.assertFalse(call.args[2 + index].any())
                    self.assertTrue((call.args[3 - index] > 0).all())
                torch.testing.assert_close(result[index], streams[index])
                self.assertTrue(result[1 - index].isfinite().all())

    def test_reference_positions_and_crop(self):
        # Capture the actual rotary matrices used by the first AV block.
        model = self.tiny_model().diffusion_model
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

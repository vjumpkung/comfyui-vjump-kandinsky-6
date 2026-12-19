import asyncio
import importlib
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parents[1]), str(ROOT.parent)]

import comfy.model_detection
import comfy.ops
import comfy.supported_models

extension = importlib.import_module(ROOT.name)
sr = extension.image_sr


class TestImageSR(unittest.TestCase):
    def test_native_detection(self):
        pack = asyncio.run(extension.comfy_entrypoint())
        asyncio.run(pack.on_load())
        asyncio.run(pack.on_load())
        self.assertEqual(comfy.supported_models.models.count(sr.FlashConfig), 1)
        for flash, count in [(False, 50), (True, 47)]:
            with self.subTest(flash=flash), torch.device("meta"):
                sd = {"visual_embeddings.in_layer.bias": torch.empty(2560)}
                if flash:
                    sd.update(
                        {
                            "bridge.weight": torch.empty(2560, 2560),
                            "bridge_bias": torch.empty(2560),
                        }
                    )
                for i in range(count):
                    block = f"visual_transformer_blocks.{i}."
                    sd[block + "visual_modulation_table"] = torch.empty(26, 15360)
                    sd[block + "feed_forward.in_layer.weight"] = torch.empty(
                        1280 if flash else 10240, 2560
                    )
                    if flash:
                        heads = 12 if i == 0 else 4
                        sd[block + "self_attention.qkv.weight"] = torch.empty(
                            3 * heads * 128, 2560
                        )
                config = comfy.model_detection.model_config_from_unet(sd, "")
                expected = (
                    sr.FlashConfig if flash else comfy.supported_models.KandinskyImageSR
                )
                self.assertIs(type(config), expected)
                if flash:
                    config.set_inference_dtype(torch.bfloat16, None)
                    model = config.get_model(
                        sd, "", device=torch.device("meta")
                    ).diffusion_model
                    actual = model.state_dict()
                    for name, tensor in sd.items():
                        self.assertEqual(actual[name].shape, tensor.shape, name)

    def test_shifted_window_and_batch(self):
        model = sr.FlashTransformer(
            model_dim=128,
            num_visual_blocks=1,
            flash_layout=[(128, 192)],
            operations=comfy.ops.disable_weight_init,
            device="cpu",
            dtype=torch.float32,
            **sr.FlashConfig.unet_extra_config,
        )
        for weight in model.parameters():
            weight.data.normal_(std=0.02)
        x = torch.randn(2, 16, 9, 13)
        out = model(x, torch.tensor([150.0, 244.0]))
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(out.isfinite().all())

        # With zero queries, each pixel returns its shifted 5x5 neighborhood mean.
        attn = model.visual_transformer_blocks[0].self_attention
        attn.qkv.weight.data.zero_()
        attn.qkv.bias.data.zero_()
        attn.qkv.weight.data[-128:].copy_(torch.eye(128))
        attn.out_layer.weight.data.copy_(torch.eye(128))
        attn.out_layer.bias.data.zero_()
        tokens = torch.randn(2, 5, 7, 128)
        rope = model.rope_encode_3d(1, 10, 14, device="cpu", dtype=tokens.dtype)
        result = attn(tokens.flatten(1, 2), rope, 5, 7).unflatten(1, (5, 7))
        for col, start in [(0, 0), (3, 1), (6, 2)]:
            torch.testing.assert_close(
                result[:, 0, col], tokens[:, :, start : start + 5].mean((1, 2))
            )


if __name__ == "__main__":
    unittest.main()

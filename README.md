# VJUMPKUNG Kandinsky 6 for ComfyUI

Generate video with synchronized audio from text, a starting image, or a first and last frame pair. This extension ports [ComfyUI PR #16825](https://github.com/Comfy-Org/ComfyUI/pull/16825) and adds [Kandinsky Lab’s first and last frame conditioning](https://github.com/kandinskylab/kandinsky-6/blob/main/docs/generation_modes.md#first-and-last-frame).

## Installation

1. Put this folder under `ComfyUI/custom_nodes/`, with `__init__.py` directly inside it.
2. Use a recent ComfyUI with V3 nodes, Kandinsky 5, MMAudio 44 kHz, and joint audio/video latents. This port was tested on [ComfyUI c4af008](https://github.com/Comfy-Org/ComfyUI/commit/c4af008f71b4fc03ee2c9c168895dc0816355c55). It uses the existing ComfyUI Python environment.
3. Place the weights below in your model folders and restart ComfyUI. Search for **VJUMPKUNG** or open **VJUMPKUNG → Kandinsky 6**.

The extension makes no changes to ComfyUI core and downloads no weights. All nine node IDs match their PascalCase Python class names and start with `VJumpKungKandinsky6`. Workflows made with other K6 extensions use different IDs.

## Weights

| ComfyUI folder            | File                                                                                                                                                                                                                                                                                   | Loader                         |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| `models/diffusion_models` | [Lite Distill](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/tree/main/transformer) or [Pro Distill](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers/tree/main/transformer) transformer `diffusion_pytorch_model.safetensors` | VJUMPKUNG Load Diffusion Model |
| `models/text_encoders`    | [qwen_2.5_vl_7b.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/text_encoders) and [clip_l.safetensors](https://huggingface.co/Comfy-Org/HunyuanVideo_repackaged/tree/main/split_files/text_encoders)                                           | VJUMPKUNG Load Text Encoders   |
| `models/vae`              | [hunyuan_video_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/HunyuanVideo_repackaged/tree/main/split_files/vae)                                                                                                                                                               | ComfyUI Load VAE               |
| `models/vae`              | [Kandinsky 6 audio VAE with embedded BigVGAN](https://huggingface.co/kabachuha/kandinsky6_audio_vae)                                                                                                                                                                                   | VJUMPKUNG Load Audio VAE       |

The example uses `Kandinsky-6.0-Lite-distill-5s.safetensors` as the transformer filename. Select the actual file in the loader if yours has a different name. Image references require an I2VA-capable checkpoint with visual token-type embeddings.

### Repackaged ComfyUI weights

Use the same VJUMPKUNG loaders for the following files. Keep the original filenames and select them in the workflow. ComfyUI handles the quantized layers directly.

| Source                                                                                                                  | `diffusion_models/`                                                      | `text_encoders/`                                                 | `vae/`                                                                                                                                                          |
| ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [WAS Node Suite weights](https://huggingface.co/WAS/was-node-suite-weights/tree/main/models/kandinsky6)                 | Lite or Pro, standard or distilled, ending in `_int8_convrot` or `_w6a8` | `qwen_2.5_vl_7b_fp8_scaled.safetensors` and `clip_l.safetensors` | `kandinsky6_audio_vae.safetensors` supports encoding and decoding                                                                                               |
| [kabachuha’s INT8 ConvRot collection](https://huggingface.co/collections/kabachuha/kandinsky-60-quantized-int8-convrot) | Lite or Pro, standard or distilled, ending in `-int8-convrot`            | Use the pair above                                               | [Decoder only](https://huggingface.co/kabachuha/kandinsky6_audio_vae) or [full encoder and decoder](https://huggingface.co/kabachuha/kandinsky6_audio_vae_full) |

Both sources still require the **HunyuanVideo video VAE** from the weights table. The WAS and kabachuha decoder-only audio files share a filename. Put them in separate subfolders under `models/vae/` if you keep both. For a custom soundtrack, select the WAS file or kabachuha’s `_full` file. See the [WAS weight and licensing notice](https://huggingface.co/WAS/was-node-suite-weights/blob/main/models/kandinsky6/NOTICE.md).

For the included PiFlow workflow, select a distilled transformer such as `kandinsky6_lite_distill_5s_w6a8.safetensors` and set audio scaling to `0.417`. The separate WAS VSR upscaling files are outside this generation workflow.

ComfyUI may report `clip missing: ['text_projection.weight']` for the mirrored CLIP-L file. K6 uses the unprojected pooled output, so this specific missing projection does not affect conditioning.

## Sampling

| Checkpoint                                                                                                                                                                 | Sampler                                  | Steps |  CFG | Audio VAE scaling |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ----: | ---: | ----------------: |
| [Lite Distill or Pro Distill](https://github.com/kandinskylab/kandinsky-6/blob/main/kandinsky/configs/checkpoints/lite-distill.yaml)                                       | PiFlow Guider → SamplerCustomAdvanced    |    10 |    1 |             0.417 |
| [Standard Lite](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers) or [Standard Pro](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers) | KSampler with Euler and simple scheduler |    50 |    5 |            0.5302 |

PiFlow uses only positive conditioning and takes the step count from the connected sigma schedule. It runs its own integration loop. For standard sampling, connect distinct positive and negative prompts to **Image to Video+Audio** and pass both outputs to KSampler. See the [official checkpoint settings](https://github.com/kandinskylab/kandinsky-6/tree/main/kandinsky/configs/checkpoints).

## Verification

Run `python tests/test_kandinsky6.py` from this folder with ComfyUI’s Python. The tests cover registration, frame references, rotary positions, cropping, and joint masks without downloading weights.

The published Lite and Pro checkpoint layouts were checked against the loaders using tensor shapes and quantization metadata. CUDA sampling was tested with small synthetic INT8 ConvRot and W6A8 models. Frame encoding and decoding used a local HunyuanVideo VAE. Full-weight generation quality remains unverified.

## Credits and source code

- [kabachuha](https://github.com/kabachuha) authored [ComfyUI PR #16825](https://github.com/Comfy-Org/ComfyUI/pull/16825). This port uses [revision 898c842](https://github.com/Comfy-Org/ComfyUI/commit/898c84265f56dcf454d5fa180fbe5c8e5433bf02) for the transformer, checkpoint detection, PiFlow guider, guides, and audio integration.
- [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-6) provides the [reference pipeline](https://github.com/kandinskylab/kandinsky-6/tree/251bc991ed81a29be3f9c0e6ec4127eedaf8b8cc), [first/last frame transforms](https://github.com/kandinskylab/kandinsky-6/blob/251bc991ed81a29be3f9c0e6ec4127eedaf8b8cc/kandinsky/core/algo/visual_conditioning.py), [PiFlow math](https://github.com/kandinskylab/kandinsky-6/blob/main/kandinsky/core/algo/piflow_math.py), and [official ComfyUI extension](https://github.com/kandinskylab/kandinsky-6/tree/main/comfyui).
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) provide model management, sampling, attention, and tensor operations.
- Text and video components come from [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [OpenAI CLIP](https://github.com/openai/CLIP), and [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo).
- Audio components build on [MMAudio](https://github.com/hkchengrex/MMAudio), [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN), [HiFi-GAN](https://github.com/jik876/hifi-gan), [Snake](https://github.com/EdwardDixon/snake), [alias-free-torch](https://github.com/junjun3518/alias-free-torch), and [Julius](https://github.com/adefossez/julius).

See [LICENSE](LICENSE), [Kandinsky Lab’s license](LICENSE-Kandinsky), and [vocoder notices](vae44k/LICENSE). Model weights have their own license terms.

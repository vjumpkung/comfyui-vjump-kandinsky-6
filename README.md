# VJUMPKUNG Kandinsky 6 for ComfyUI

Generate synchronized video and audio from text, images, a soundtrack, or a video. Upscale images with Kandinsky ImageSR 2.0 or Flash and long clips with Kandinsky VideoSR 2.0. Open the [example workflows](example_workflows). They link every model they need, so ComfyUI can offer missing files for download.

## Installation

1. Put this folder under `ComfyUI/custom_nodes/`, with `__init__.py` directly inside it.
2. Use a recent ComfyUI with V3 nodes, Kandinsky 5, MMAudio 44 kHz, and joint audio/video latents. This port was tested on [ComfyUI c4af008](https://github.com/Comfy-Org/ComfyUI/commit/c4af008f71b4fc03ee2c9c168895dc0816355c55). It uses the existing ComfyUI Python environment.
3. Place the weights below in your model folders and restart ComfyUI. Search for **VJUMPKUNG** or open **VJUMPKUNG → Kandinsky 6**.

The extension makes no changes to ComfyUI core files and downloads no weights. The custom node IDs start with `VJumpKungKandinsky6`. ImageSR uses built-in nodes. Install only the weights for the workflow you want.

## ImageSR 2.0 and Flash

Use ComfyUI with **Kandinsky ImageSR Scheduler** and Comfy Kitchen with `na2d`. Both workflows use **Load Diffusion Model**, the [FLUX.1 autoencoder](https://huggingface.co/Comfy-Org/z_image_turbo/blob/main/split_files/vae/ae.safetensors) in `models/vae/ae.safetensors`, empty conditioning and one Euler step without added noise.

Download the selected transformer into `models/diffusion_models`. Only the bf16 originals, [ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main/transformer) and [Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/tree/main/transformer), are named `diffusion_pytorch_model.safetensors` and need renaming.

| Workflow                                                                      | Transformer filename                                                                                                                                                                                |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [ImageSR 2.0](example_workflows/Kandinsky%20ImageSR%202.0.json)               | [Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/blob/main/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors)                   |
| [ImageSR 2.0 Flash](example_workflows/Kandinsky%20ImageSR%202.0%20Flash.json) | [Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/blob/main/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors) |

Set **Scale** to 1 for enhancement, 2 or 4 for enlargement. Start with creativity 4. Both workflows split the upscaled image into 1024 px tiles with 256 px overlap. Keep the split and merge overlaps equal. Keep this extension enabled for Flash model detection.

## VideoSR 2.0

Open [VideoSR 2×](example_workflows/Kandinsky%206%20VideoSR%202x.json) and select a video. Pick one diffusion model, one VAE and one latent upscaler from either set of single-file weights. The loaders read the settings embedded in the files and fall back to the released VideoSR 2.0 settings when a file has none.

| Under `models/`          | [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI/tree/main) (keep the subfolder) | [WAS/was-node-suite-weights](https://huggingface.co/WAS/was-node-suite-weights/tree/main/models/kandinsky6) (any subfolder)                                |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `diffusion_models/`      | `kandinsky-sr/kandinsky6_vsr_2.0_distilled2steps_bf16.safetensors` or `..._int8_convrot.safetensors`                               | `kandinsky6_vsr2_int8_convrot.safetensors`, `kandinsky6_vsr2_w6a8.safetensors` or `kandinsky6_vsr2_w4a8.safetensors`                                       |
| `vae/`                   | `kandinsky-sr/kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors`                                                                        | `kandinsky6_vsr_kvae_bf16.safetensors`                                                                                                                     |
| `latent_upscale_models/` | `kandinsky-sr/kandinsky6_sr_latent_upscaler_x2_bf16.safetensors` or `..._x4_bf16.safetensors`                                      | `kandinsky6_vsr_latent_upscaler_x2.safetensors` or `kandinsky6_vsr_latent_upscaler_x4.safetensors`                                                         |

Use the x2 upscaler for 2× or 2.25× and the x4 upscaler for 4×. WAS repackaged the same Kandinsky Lab weights. Its W6A8 (1.7 GiB) and W4A8 (1.5 GiB) transformers are the smaller options next to the 3.0 GiB bf16 file. The example workflow selects the WAS files with the INT8 ConvRot transformer. The original Diffusers bundle can also be repackaged with the [conversion scripts](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR/tree/a5ab693585df5d53686057f3edf5aae8bcbe66a1/tools).

The workflow pads the frames to a multiple of 16, encodes them with **Load VideoSR VAE**, enlarges the latent with **Latent Upscale** and denoises it with Sampler Custom. **VideoSR Sampling** supplies the sampler and the two-step sigmas. It denoises windows of **window_frames** (121 by default) that share **overlap_frames** (9) frames, and blends spatial tiles by **tile_overlap**. Lower **window_frames** to reduce VRAM. Decode (Tiled) turns the result into frames, and Crop Image (Center) removes the padding. The 2.25× and 4× variants are described in the workflow note.

The whole clip stays in memory while it runs, about 12 GB of RAM per 121 frames at 4K output. Trim long clips with the stock Trim Video node. Create Video reuses the source frame rate and audio, so use a constant-frame-rate source. The earlier VideoSR Loader and VideoSR Sampler nodes were removed. Rebuild saved graphs from the example.

## Kandinsky 6 generation weights

| ComfyUI folder            | File                                                                                                                                                                                                                                                                                   | Loader                         |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| `models/diffusion_models` | [Lite Distill](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers/tree/main/transformer) or [Pro Distill](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers/tree/main/transformer) transformer `diffusion_pytorch_model.safetensors` | VJUMPKUNG Load Diffusion Model |
| `models/text_encoders`    | [qwen_2.5_vl_7b.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/main/split_files/text_encoders) and [clip_l.safetensors](https://huggingface.co/Comfy-Org/HunyuanVideo_repackaged/tree/main/split_files/text_encoders)                                           | VJUMPKUNG Load Text Encoders   |
| `models/vae`              | [hunyuan_video_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/HunyuanVideo_repackaged/tree/main/split_files/vae)                                                                                                                                                               | ComfyUI Load VAE               |
| `models/vae`              | [Kandinsky 6 audio VAE with embedded BigVGAN](https://huggingface.co/kabachuha/kandinsky6_audio_vae)                                                                                                                                                                                   | VJUMPKUNG Load Audio VAE       |

The examples select `kandinsky6_pro_distill_5s_int8_convrot.safetensors` as the transformer filename. Select the actual file in the loader if yours has a different name. Image references require an I2VA-capable checkpoint with visual token-type embeddings.

### Repackaged ComfyUI weights

Use the same VJUMPKUNG loaders for the following files. Keep the original filenames and select them in the workflow. ComfyUI handles the quantized layers directly.

| Source                                                                                                                  | `diffusion_models/`                                                      | `text_encoders/`                                                 | `vae/`                                                                                                                                                          |
| ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [WAS Node Suite weights](https://huggingface.co/WAS/was-node-suite-weights/tree/main/models/kandinsky6)                 | Lite or Pro, standard or distilled, ending in `_int8_convrot` or `_w6a8` | `qwen_2.5_vl_7b_fp8_scaled.safetensors` and `clip_l.safetensors` | `kandinsky6_audio_vae.safetensors` supports encoding and decoding                                                                                               |
| [kabachuha’s INT8 ConvRot collection](https://huggingface.co/collections/kabachuha/kandinsky-60-quantized-int8-convrot) | Lite or Pro, standard or distilled, ending in `-int8-convrot`            | Use the pair above                                               | [Decoder only](https://huggingface.co/kabachuha/kandinsky6_audio_vae) or [full encoder and decoder](https://huggingface.co/kabachuha/kandinsky6_audio_vae_full) |

Both sources still require the **HunyuanVideo video VAE** from the weights table. The WAS and kabachuha decoder-only audio files share a filename. Put them in separate subfolders under `models/vae/` if you keep both. For a custom soundtrack, select the WAS file or kabachuha’s `_full` file. See the [WAS weight and licensing notice](https://huggingface.co/WAS/was-node-suite-weights/blob/main/models/kandinsky6/NOTICE.md).

For the included PiFlow workflow, select a distilled transformer such as `kandinsky6_lite_distill_5s_w6a8.safetensors` and set audio scaling to `0.417`. WAS also publishes the VideoSR files. See VideoSR 2.0.

ComfyUI may report `clip missing: ['text_projection.weight']` for the mirrored CLIP-L file. K6 uses the unprojected pooled output, so this specific missing projection does not affect conditioning.

## Audio to video and video to audio

Both [generation modes](https://github.com/kandinskylab/kandinsky-6/blob/main/docs/generation_modes.md#audio-to-video) use a prompt and one source clip. Set width, height and frame count on the empty joint latent. The examples use 121 frames at 24 fps, batch size 1. Longer sources are trimmed. Reduce the frame count if the source is too short. Audio can be padded by up to one frame.

- [Audio to video](example_workflows/Kandinsky%206%20Distilled%20Audio%20To%20Video.json) needs an audio VAE with an encoder. The node converts the source to mono at 44.1 kHz and sends that soundtrack to **Create Video**.
- [Video to audio](example_workflows/Kandinsky%206%20Distilled%20Video%20To%20Audio.json) accepts an `IMAGE` batch in playback order. For a video file, connect **Load Video** to **Get Video Components**, then connect `images` and `fps` to **Video to Audio**'s `images` and `source_fps` inputs. For other image batches, set `source_fps` to their playback rate (default 24). The node resamples and resizes the frames for the HunyuanVideo VAE. Connect `source_frames` to **Create Video** at 24 fps.

Keep the conditioning and joint latent from the same node connected to the sampler. The model holds the supplied stream clean at timestep zero. Omit image guides and EasyCache. For standard CFG sampling, connect separate positive and negative prompts and use both conditioning outputs.

## Sampling

| Checkpoint                                                                                                                                                                 | Sampler                                  | Steps |  CFG | Audio VAE scaling |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ----: | ---: | ----------------: |
| [Lite Distill or Pro Distill](https://github.com/kandinskylab/kandinsky-6/blob/main/kandinsky/configs/checkpoints/lite-distill.yaml)                                       | PiFlow Guider → SamplerCustomAdvanced    |    10 |    1 |             0.417 |
| [Standard Lite](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-5s-Diffusers) or [Standard Pro](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers) | KSampler with Euler and simple scheduler |    50 |    5 |            0.5302 |

PiFlow uses only positive conditioning and takes the step count from the connected sigma schedule. It runs its own integration loop. For standard sampling, connect distinct positive and negative prompts to **Image to Video+Audio** and pass both outputs to KSampler. See the [official checkpoint settings](https://github.com/kandinskylab/kandinsky-6/tree/main/kandinsky/configs/checkpoints).

## Verification

Run `python -m unittest discover -s tests` from this folder with ComfyUI’s Python. Tests include clean media conditioning with both samplers, native ImageSR detection, Flash attention, VideoSR checkpoint loading, tiled sampling, VAE streaming and latent upscaling, and example workflow validity. They use synthetic weights.

The published Lite and Pro checkpoint layouts were checked against the loaders using tensor shapes and quantization metadata. CUDA sampling was tested with small synthetic INT8 ConvRot and W6A8 models. Frame encoding and decoding used a local HunyuanVideo VAE. VideoSR tensor names and shapes were checked against the published headers of both weight sets, and tiny INT8 ConvRot, W6A8 and W4A8 layers load and run. Full-weight generation quality remains unverified.

## Credits and source code

- [Kandinsky ImageSR](https://github.com/kandinskylab/kandinsky-image-sr) provides the Flash architecture and inference reference. See [LICENSE-ImageSR](LICENSE-ImageSR).
- The [Kandinsky VideoSR](https://github.com/kandinskylab/kandinsky-video-sr) port adapts [PedroMarinhoDev’s native implementation](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR). See [VideoSR notices](video_sr/NOTICE) and [license](video_sr/LICENSE-MIT). [WAS](https://huggingface.co/WAS/was-node-suite-weights) packaged the second set of VideoSR weights.

- [kabachuha](https://github.com/kabachuha) authored [ComfyUI PR #16825](https://github.com/Comfy-Org/ComfyUI/pull/16825). This port uses [revision 898c842](https://github.com/Comfy-Org/ComfyUI/commit/898c84265f56dcf454d5fa180fbe5c8e5433bf02) for the transformer, checkpoint detection, PiFlow guider, guides, and audio integration.
- [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-6) provides the [reference pipeline](https://github.com/kandinskylab/kandinsky-6/tree/251bc991ed81a29be3f9c0e6ec4127eedaf8b8cc), [first/last frame transforms](https://github.com/kandinskylab/kandinsky-6/blob/251bc991ed81a29be3f9c0e6ec4127eedaf8b8cc/kandinsky/core/algo/visual_conditioning.py), [PiFlow math](https://github.com/kandinskylab/kandinsky-6/blob/main/kandinsky/core/algo/piflow_math.py), and [official ComfyUI extension](https://github.com/kandinskylab/kandinsky-6/tree/main/comfyui).
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) provide model management, sampling, attention, and tensor operations.
- Text and video components come from [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [OpenAI CLIP](https://github.com/openai/CLIP), and [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo).
- Audio components build on [MMAudio](https://github.com/hkchengrex/MMAudio), [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN), [HiFi-GAN](https://github.com/jik876/hifi-gan), [Snake](https://github.com/EdwardDixon/snake), [alias-free-torch](https://github.com/junjun3518/alias-free-torch), and [Julius](https://github.com/adefossez/julius).

See [LICENSE](LICENSE), [Kandinsky Lab’s license](LICENSE-Kandinsky), and [vocoder notices](vae44k/LICENSE). Model weights have their own license terms.

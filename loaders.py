import torch

import comfy.conds
import comfy.model_base
import comfy.model_detection
import comfy.model_management as mm
import comfy.model_patcher
import comfy.nested_tensor
import comfy.sd
import comfy.storage
import comfy.supported_models
import comfy.utils
import folder_paths
from comfy.text_encoders import kandinsky5
from comfy_api.latest import io

from .audio_vae import load_audio_vae
from .core_contract import (
    AUDIO_DEFAULTS,
    PROMPT_TEMPLATE,
    PROMPT_TOKENIZER_MAX_LENGTH,
    SCHEDULER_DEFAULTS,
)
from .detection import detect_kandinsky6, to_native_state_dict
from .model import Kandinsky6NativeAVDiT
from .video_sr.model import detect_video_sr


class Kandinsky6Model(comfy.model_base.Kandinsky5):
    def __init__(self, model_config, device=None):
        comfy.model_base.BaseModel.__init__(
            self,
            model_config,
            comfy.model_base.ModelType.FLOW,
            device=device,
            unet_model=Kandinsky6NativeAVDiT,
        )

    def concat_cond(self, **kwargs):
        return None

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        if kwargs.get("latent_shapes") is not None:
            out["latent_shapes"] = comfy.conds.CONDConstant(kwargs["latent_shapes"])
        held = kwargs.get("k6_held")
        if held:
            if kwargs.get("denoise_mask") is None:
                raise ValueError(
                    "Connect the matching Kandinsky 6 media latent to the sampler."
                )
            video, audio = comfy.utils.unpack_latents(
                kwargs["latent_image"], kwargs["latent_shapes"]
            )
            out[f"k6_clean_{held}"] = comfy.conds.CONDRegular(
                video if held == "video" else audio
            )
        if kwargs.get("k6_reference") is not None:
            out["k6_reference"] = comfy.conds.CONDRegular(
                self.latent_format.process_in(kwargs["k6_reference"])
            )
        return out

    def _process_video_stream(self, latent, process):
        # Hunyuan scaling applies only to video. The audio VAE owns audio scaling.
        if latent.is_nested:
            video, audio = latent.unbind()
            return comfy.nested_tensor.NestedTensor((process(video), audio))
        if latent.ndim == 3 and self.latent_shapes and len(self.latent_shapes) == 2:
            video, audio = comfy.utils.unpack_latents(latent, self.latent_shapes)
            return comfy.utils.pack_latents((process(video), audio))[0]
        return process(latent)

    def process_latent_in(self, latent):
        return self._process_video_stream(latent, self.latent_format.process_in)

    def process_latent_out(self, latent):
        return self._process_video_stream(latent, self.latent_format.process_out)


class Kandinsky6Config(comfy.supported_models.Kandinsky5):
    unet_config = {"image_model": "kandinsky6"}
    sampling_settings = {"shift": SCHEDULER_DEFAULTS["scheduler_scale"]}

    def get_model(self, state_dict, prefix="", device=None):
        return Kandinsky6Model(self, device=device)

    def process_unet_state_dict(self, state_dict):
        return to_native_state_dict(state_dict)


def load_model(path, disable_dynamic=False):
    sd, metadata = comfy.utils.load_torch_file(
        path, safe_load=True, return_metadata=True
    )
    sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    prefixed = comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=True)
    if prefixed:
        sd, _ = comfy.utils.convert_old_quants(prefixed, "", metadata=metadata)
    k6 = detect_kandinsky6(sd, "")
    config = Kandinsky6Config(k6) if k6 is not None else detect_video_sr(sd, metadata)
    if config is None:
        raise ValueError("Select a Kandinsky 6 video+audio or VideoSR diffusion model.")

    config.quant_config = comfy.utils.detect_layer_quantization(sd, "")
    device = mm.get_torch_device()
    offload = mm.unet_offload_device()
    supported = config.supported_inference_dtypes
    dtype = mm.unet_dtype(
        model_params=comfy.utils.calculate_parameters(sd),
        supported_dtypes=supported,
        weight_dtype=None if config.quant_config else comfy.utils.weight_dtype(sd),
    )
    cast = mm.unet_manual_cast(
        None if config.quant_config else dtype, device, supported
    )
    config.set_inference_dtype(dtype, cast, device=device)
    model = config.get_model(sd)
    patcher_cls = (
        comfy.model_patcher.ModelPatcher
        if disable_dynamic
        else comfy.model_patcher.CoreModelPatcher
    )
    patcher = patcher_cls(
        model,
        load_device=device,
        offload_device=offload,
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    if not mm.is_device_cpu(offload):
        model.to(offload)
    model.load_model_weights(sd, assign=patcher.is_dynamic())
    patcher.cached_patcher_init = (load_model, (path,))
    return patcher


class Kandinsky6Tokenizer(kandinsky5.Kandinsky5Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data=None):
        super().__init__(
            embedding_directory=embedding_directory, tokenizer_data=tokenizer_data or {}
        )
        self.llama_template = PROMPT_TEMPLATE

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        tokens = super().tokenize_with_weights(text, return_word_ids, **kwargs)
        tokens["qwen25_7b"] = [
            row[:PROMPT_TOKENIZER_MAX_LENGTH] for row in tokens["qwen25_7b"]
        ]
        return tokens


class VJumpKungKandinsky6ModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6ModelLoader",
            display_name="VJUMPKUNG Kandinsky 6 Load Diffusion Model",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                )
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        return io.NodeOutput(load_model(path))


class VJumpKungKandinsky6DualCLIPLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        encoders = folder_paths.get_filename_list("text_encoders")
        return io.Schema(
            node_id="VJumpKungKandinsky6DualCLIPLoader",
            display_name="VJUMPKUNG Kandinsky 6 Load Text Encoders",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input("qwen", options=encoders),
                io.Combo.Input("clip_l", options=encoders),
                io.Combo.Input("device", options=["default", "cpu"], advanced=True),
            ],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, qwen, clip_l, device="default"):
        paths = [
            folder_paths.get_full_path_or_raise("text_encoders", name)
            for name in (qwen, clip_l)
        ]
        embeddings = folder_paths.get_folder_paths("embeddings")
        options = {}
        if device == "cpu":
            options = {
                "load_device": torch.device("cpu"),
                "offload_device": torch.device("cpu"),
            }
        # K6 uses the same Qwen hidden layer and unprojected CLIP-L pool as K5.
        clip = comfy.sd.load_clip(
            paths,
            embedding_directory=embeddings,
            clip_type=comfy.sd.CLIPType.KANDINSKY5,
            model_options=options,
        )
        clip.tokenizer = Kandinsky6Tokenizer(embedding_directory=embeddings)
        return io.NodeOutput(clip)


class VJumpKungKandinsky6AudioVAELoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VJumpKungKandinsky6AudioVAELoader",
            display_name="VJUMPKUNG Kandinsky 6 Load Audio VAE",
            category="VJUMPKUNG/Kandinsky 6",
            inputs=[
                io.Combo.Input(
                    "vae_name", options=folder_paths.get_filename_list("vae")
                ),
                io.Float.Input(
                    "scaling_factor",
                    default=AUDIO_DEFAULTS["scaling_factor"],
                    min=0.0001,
                    max=10.0,
                    step=0.0001,
                    round=0.0001,
                    optional=True,
                    tooltip="Use 0.417 for PiFlow distilled models and 0.5302 for standard models.",
                ),
            ],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae_name, scaling_factor=AUDIO_DEFAULTS["scaling_factor"]):
        path = folder_paths.get_full_path_or_raise("vae", vae_name)
        sd, metadata = comfy.utils.load_torch_file(
            path, safe_load=True, return_metadata=True
        )
        return io.NodeOutput(load_audio_vae(sd, metadata, scaling_factor))

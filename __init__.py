from comfy_api.latest import ComfyExtension

from .image_sr import register_flash
from .loaders import (
    VJumpKungKandinsky6AudioVAELoader,
    VJumpKungKandinsky6DualCLIPLoader,
    VJumpKungKandinsky6ModelLoader,
)
from .nodes_k6 import (
    VJumpKungKandinsky6AddGuide,
    VJumpKungKandinsky6AddLatentGuide,
    VJumpKungKandinsky6AudioToVideo,
    VJumpKungKandinsky6EmptyLatent,
    VJumpKungKandinsky6ImageToVideoAudio,
    VJumpKungKandinsky6PiFlowGuider,
    VJumpKungKandinsky6SetAudio,
    VJumpKungKandinsky6VideoToAudio,
)
from .video_sr import NODE_CLASSES as VIDEO_SR_NODES


class VJumpKungKandinsky6Extension(ComfyExtension):
    async def on_load(self):
        register_flash()

    async def get_node_list(self):
        return [
            VJumpKungKandinsky6ModelLoader,
            VJumpKungKandinsky6DualCLIPLoader,
            VJumpKungKandinsky6AudioVAELoader,
            VJumpKungKandinsky6EmptyLatent,
            VJumpKungKandinsky6ImageToVideoAudio,
            VJumpKungKandinsky6AddGuide,
            VJumpKungKandinsky6AddLatentGuide,
            VJumpKungKandinsky6SetAudio,
            VJumpKungKandinsky6AudioToVideo,
            VJumpKungKandinsky6VideoToAudio,
            VJumpKungKandinsky6PiFlowGuider,
            *VIDEO_SR_NODES,
        ]


async def comfy_entrypoint():
    return VJumpKungKandinsky6Extension()

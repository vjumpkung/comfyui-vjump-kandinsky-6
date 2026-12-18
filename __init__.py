from comfy_api.latest import ComfyExtension

from .loaders import (
    VJumpKungKandinsky6AudioVAELoader,
    VJumpKungKandinsky6DualCLIPLoader,
    VJumpKungKandinsky6ModelLoader,
)
from .nodes_k6 import (
    VJumpKungKandinsky6AddGuide,
    VJumpKungKandinsky6AddLatentGuide,
    VJumpKungKandinsky6EmptyLatent,
    VJumpKungKandinsky6ImageToVideoAudio,
    VJumpKungKandinsky6PiFlowGuider,
    VJumpKungKandinsky6SetAudio,
)


class VJumpKungKandinsky6Extension(ComfyExtension):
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
            VJumpKungKandinsky6PiFlowGuider,
        ]


async def comfy_entrypoint():
    return VJumpKungKandinsky6Extension()

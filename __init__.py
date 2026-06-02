"""
comfyui_vlm_captioner
─────────────────────
Custom node pack that adds Ollama vision-model captioning to ComfyUI.

Install: copy this folder to  ComfyUI/custom_nodes/comfyui_vlm_captioner/
Restart ComfyUI — the nodes appear under the "VLM Captioner" category.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

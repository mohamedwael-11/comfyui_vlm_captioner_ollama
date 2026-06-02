"""
ComfyUI VLM Captioner Node Pack
================================
Nodes:
  1. OllamaVLMCaptioner  — sends IMAGE batch to Ollama cloud/local, returns STRING batch
  2. ApiKeySettings       — saves OLLAMA_API_KEY to .env inside this node folder
  3. CaptionDebugPrinter — prints captions to console, passes through unchanged
  4. CaptionSaver        — saves caption batch to JSON on disk
  5. CaptionLoader       — loads saved captions (plug into cached_captions to skip Ollama)
"""

import base64
import json
import os
import re
import time
from io import BytesIO

import numpy as np
import requests
import torch

# ── paths ─────────────────────────────────────────────────────────────────────
_NODE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../custom_nodes/comfyui_vlm_captioner/
_ENV_PATH = os.path.join(_NODE_DIR, ".env")

# ── load .env from inside the node folder ────────────────────────────────────
try:
    from dotenv import load_dotenv, set_key, dotenv_values
    _DOTENV_AVAILABLE = True
    if os.path.exists(_ENV_PATH):
        load_dotenv(_ENV_PATH)
        print(f"[VLM Captioner] loaded .env from {_ENV_PATH}")
    else:
        print("[VLM Captioner] no .env found — use the ⚙️ API Key Settings node to create one")
except ImportError:
    _DOTENV_AVAILABLE = False
    print("[VLM Captioner] python-dotenv not installed — run: pip install python-dotenv")


# ── tensor → base64 PNG list ─────────────────────────────────────────────────

def tensor_to_base64_list(image_tensor: torch.Tensor) -> list:
    from PIL import Image

    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)

    results = []
    for i in range(image_tensor.shape[0]):
        frame_np = (image_tensor[i].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        pil_img  = Image.fromarray(frame_np, mode="RGB")
        buf      = BytesIO()
        pil_img.save(buf, format="PNG")
        results.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return results


def get_ollama_context_size(host, model, api_key="") -> int:
    """Ask Ollama how large the context window is for this model."""
    try:
        url     = f"{host.rstrip('/')}/api/show"
        headers = {"Content-Type": "application/json"}
        if api_key.strip():
            headers["Authorization"] = f"Bearer {api_key.strip()}"
        
        resp = requests.post(url, headers=headers, json={"name": model}, timeout=10)
        resp.raise_for_status()
        info = resp.json()
        
        # debug — print full response so we can see the real structure
        print(f"[VLM Captioner] /api/show response keys: {list(info.keys())}")
        
        # Ollama versions differ in where they put context length — check all locations
        ctx = (
            info.get("model_info", {}).get("llama.context_length")        # newer Ollama
            or info.get("model_info", {}).get("qwen2.context_length")     # qwen models
            or info.get("model_info", {}).get("gemma2.context_length")    # gemma models
            or info.get("model_info", {}).get("context_length")           # generic
            or _parse_num_ctx_from_parameters(info.get("parameters", "")) # old Ollama string format
            or info.get("details", {}).get("context_length")              # some versions
        )
        
        if ctx:
            print(f"[VLM Captioner] context window: {ctx}")
            return int(ctx)
        else:
            print(f"[VLM Captioner] could not find context length in response, using 4096")
            print(f"[VLM Captioner] full response: {info}")
            return 4096

    except Exception as e:
        print(f"[VLM Captioner] get_ollama_context_size failed: {e}, using 4096")
        return 4096


def _parse_num_ctx_from_parameters(parameters) -> int:
    """
    In older Ollama versions, parameters is a raw string like:
    'num_ctx                        8192\nstop                           "<|im_end|>"'
    """
    if not isinstance(parameters, str):
        return 0
    for line in parameters.splitlines():
        if "num_ctx" in line:
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[-1])
                except ValueError:
                    pass
    return 0

# ── rough token estimator (no tiktoken needed) ────────────────────────────────

def _estimate_tokens(messages: list) -> int:
    """Very rough estimate: ~4 chars per token for text, ~1000 tokens per image."""
    total = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total += len(content) // 4
        total += len(m.get("images", [])) * 1000
    return total


# ── compress oldest chunk of history into a summary ───────────────────────────

def _compress_history(
    host, model, api_key, history: list, chunk_size: int, timeout: int
) -> list:
    """
    Take the oldest `chunk_size` assistant captions from history,
    send them to the model asking for a compressed character/scene
    reference sheet, and replace them with a single summary message.
    """
    # collect the oldest chunk_size user+assistant pairs (skip system message at index 0)
    non_system = [m for m in history if m["role"] != "system"]
    to_compress = non_system[:chunk_size * 2]   # each turn = 1 user + 1 assistant

    captions_text = "\n".join(
        m["content"] for m in to_compress if m["role"] == "assistant"
    )

    url     = f"{host.rstrip('/')}/api/chat"
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    compress_messages = [
        {
            "role": "system",
            "content": (
                "You are a summarization assistant. "
                "Summarize the following video frame captions into a concise "
                "character and scene reference sheet. "
                "Keep character names, outfit details, art style, and any "
                "recurring scene elements. Output only the reference sheet, nothing else."
            ),
        },
        {
            "role": "user",
            "content": f"Captions to compress:\n{captions_text}",
        },
    ]

    summary = ""
    try:
        resp = requests.post(
            url, headers=headers,
            json={"model": model, "messages": compress_messages, "stream": False},
            timeout=timeout,
        )
        resp.raise_for_status()
        summary = resp.json().get("message", {}).get("content", "").strip()
    except Exception as e:
        print(f"[VLM Captioner] compression failed: {e} — keeping history as-is")
        return history

    print(f"[VLM Captioner] compressed {len(to_compress)} messages into summary")

    # rebuild history: system + summary assistant message + remaining messages
    system_msgs  = [m for m in history if m["role"] == "system"]
    kept_msgs    = [m for m in non_system[chunk_size * 2:]]   # messages after compressed chunk
    summary_msg  = {"role": "assistant", "content": f"[SCENE SUMMARY] {summary}"}

    return system_msgs + [summary_msg] + kept_msgs


# ── Ollama /api/chat call ─────────────────────────────────────────────────────

def call_ollama_with_history(
    host, model, history: list, image_b64: str,
    user_prompt: str, api_key="", timeout=120, max_retries=3,
    fallback="a cinematic scene, detailed, high quality",
) -> str:
    """
    Send the full conversation history plus the new frame image.
    history is mutated in-place: the new user+assistant turn is appended.
    """
    url     = f"{host.rstrip('/')}/api/chat"
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    # append the new user turn with the current frame
    history.append({
        "role":    "user",
        "content": user_prompt.strip(),
        "images":  [image_b64],
    })

    payload = {"model": model, "messages": history, "stream": False}

    raw = fallback
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            raw = resp.json().get("message", {}).get("content", "").strip()
            raw = raw.replace("\n", ", ").replace("  ", " ").strip()
            raw = re.sub(r"^```[a-z]*,?\s*", "", raw)
            raw = re.sub(r",?\s*```$", "", raw)
            raw = raw.strip() or fallback
            break
        except requests.RequestException as e:
            print(f"[VLM Captioner] attempt {attempt}/{max_retries} failed: {e}")
            if attempt < max_retries:
                time.sleep(2 * attempt)

    # append the assistant reply so history stays complete
    history.append({"role": "assistant", "content": raw})
    return raw


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 1 — ApiKeySettings
#  Write (or update) OLLAMA_API_KEY in the node folder's .env file
# ─────────────────────────────────────────────────────────────────────────────

class ApiKeySettings:
    """
    One-time setup node. Type your API key, hit Queue — it's saved to
    .env inside the node folder. Restart ComfyUI and the key loads
    automatically; you never need this node in your workflow again.
    """

    CATEGORY      = "VLM Captioner"
    FUNCTION      = "save_api_key"
    RETURN_TYPES  = ()          # no outputs — this is a terminal/setup node
    OUTPUT_NODE   = True

    @classmethod
    def INPUT_TYPES(cls):
        # show current saved key (masked) as a hint
        current = os.getenv("OLLAMA_API_KEY", "")
        hint    = f"(saved: {current[:6]}...)" if len(current) > 6 else "(not set yet)"
        return {
            "required": {
                "api_key": ("STRING", {
                    "default":   "",
                    "multiline": False,
                }),
                "host": ("STRING", {
                    "default":   "https://ollama.com",
                    "multiline": False,
                }),
            },
            "hidden": {
                # display-only info label — shows what's currently saved
                "_current_key_hint": ("STRING", {"default": hint}),
            },
        }

    def save_api_key(self, api_key, host):
        if not _DOTENV_AVAILABLE:
            print("[API Key Settings] ERROR: python-dotenv not installed. Run: pip install python-dotenv")
            return {}

        key = api_key.strip()
        if not key:
            print("[API Key Settings] no key provided — nothing saved")
            return {}

        # create .env if it doesn't exist
        if not os.path.exists(_ENV_PATH):
            open(_ENV_PATH, "w").close()
            print(f"[API Key Settings] created {_ENV_PATH}")

        # write/update keys using dotenv's set_key (safe, non-destructive)
        set_key(_ENV_PATH, "OLLAMA_API_KEY", key)
        set_key(_ENV_PATH, "OLLAMA_HOST",    host.strip())

        # also update the live environment so the captioner picks it up
        # immediately without a restart
        os.environ["OLLAMA_API_KEY"] = key
        os.environ["OLLAMA_HOST"]    = host.strip()

        print(f"[API Key Settings] saved OLLAMA_API_KEY ({key[:6]}...) → {_ENV_PATH}")
        print(f"[API Key Settings] saved OLLAMA_HOST ({host}) → {_ENV_PATH}")
        print("[API Key Settings] key is live now — no restart needed for this session")

        return {}


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 2 — OllamaVLMCaptioner
# ─────────────────────────────────────────────────────────────────────────────

class OllamaVLMCaptioner:
    CATEGORY      = "VLM Captioner"
    FUNCTION      = "caption_frames"
    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("captions",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),

                "host": ("STRING", {
                    # falls back to OLLAMA_HOST from .env if set
                    "default":   os.getenv("OLLAMA_HOST", "https://ollama.com"),
                    "multiline": False,
                }),
                "model": ("STRING", {
                    "default":   "gemma4:31b-cloud",
                    "multiline": False,
                }),
                "api_key": ("STRING", {
                    # auto-filled from .env — leave blank to use saved key
                    "default":   os.getenv("OLLAMA_API_KEY", ""),
                    "multiline": False,
                }),
                "system_prompt": ("STRING", {
                    "default": (
                        "You are an image captioning assistant. "
                        "Analyze the image and output a Stable Diffusion prompt. "
                        "Output only the prompt text, nothing else."
                    ),
                    "multiline": True,
                }),
                "user_prompt": ("STRING", {
                    "default":   "Describe this frame as a Stable Diffusion prompt.",
                    "multiline": True,
                }),
                "trigger_word": ("STRING", {
                    "default":   "",
                    "multiline": False,
                }),
                "timeout_seconds":  ("INT", {"default": 120, "min": 10,  "max": 600}),
                "max_retries":      ("INT", {"default": 3,   "min": 1,   "max": 10}),
                "fallback_caption": ("STRING", {
                    "default":   "a cinematic scene, detailed, high quality",
                    "multiline": False,
                }),
            },
            "optional": {
                "cached_captions": ("STRING", {}),
            },
        }

    def caption_frames(
        self, images, host, model, api_key,
        system_prompt, user_prompt, trigger_word,
        timeout_seconds, max_retries, fallback_caption,
        cached_captions=None,
    ):
        if cached_captions is not None:
            if isinstance(cached_captions, list) and len(cached_captions) > 0:
                print(f"[VLM Captioner] using {len(cached_captions)} cached captions, skipping Ollama")
                return (cached_captions,)

        # if api_key field left blank, fall back to env var
        key = api_key.strip() or os.getenv("OLLAMA_API_KEY", "")

        frames_b64 = tensor_to_base64_list(images)
        total      = len(frames_b64)
        captions   = []

        print(f"[VLM Captioner] captioning {total} frame(s) → {host}  model={model}")

        # get context window size so we know when to compress
        ctx_limit   = get_ollama_context_size(host, model, key)
        compress_at = int(ctx_limit * 0.75)   # compress when 75% full
        print(f"[VLM Captioner] model context window: {ctx_limit} tokens (compress at {compress_at})")

        # build initial history with system prompt
        history = []
        if system_prompt.strip():
            # inject consistency instruction into system prompt
            consistency_note = (
                "\n\nYou are captioning frames of a video sequentially. "
                "Be fully consistent across all frames: always use the same names, "
                "outfit descriptions, art style terms, and scene vocabulary you "
                "established in earlier frames. When the scene or character changes, "
                "acknowledge it naturally while keeping consistent terminology."
            )
            history.append({
                "role":    "system",
                "content": system_prompt.strip() + consistency_note,
            })

        for idx, b64 in enumerate(frames_b64):
            print(f"  [VLM Captioner] frame {idx + 1}/{total} ...", end="\r", flush=True)

            # check if we need to compress before sending
            if _estimate_tokens(history) >= compress_at:
                print(f"\n[VLM Captioner] context near limit — compressing history...")
                history = _compress_history(
                    host=host, model=model, api_key=key,
                    history=history, chunk_size=10,
                    timeout=timeout_seconds,
                )

            caption = call_ollama_with_history(
                host=host, model=model,
                history=history,
                image_b64=b64,
                user_prompt=user_prompt,
                api_key=key,
                timeout=timeout_seconds,
                max_retries=max_retries,
                fallback=fallback_caption,
            )

            if trigger_word.strip():
                caption = f"{trigger_word.strip()}, {caption}"
            captions.append(caption)

        print(f"\n[VLM Captioner] done — {total} captions generated")
        return (captions,)


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 3 — CaptionDebugPrinter
# ─────────────────────────────────────────────────────────────────────────────

class CaptionDebugPrinter:
    CATEGORY      = "VLM Captioner"
    FUNCTION      = "print_captions"
    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("captions",)
    OUTPUT_NODE   = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions":     ("STRING", {}),
                "show_first_n": ("INT", {"default": 5, "min": 1, "max": 200}),
            }
        }

    def print_captions(self, captions, show_first_n):
        if isinstance(captions, str):
            captions = [captions]
        print(f"\n[Caption Debug] {len(captions)} total captions:")
        for i, c in enumerate(captions[:show_first_n]):
            print(f"  [{i:03d}] {c[:120]}{'...' if len(c) > 120 else ''}")
        if len(captions) > show_first_n:
            print(f"  ... ({len(captions) - show_first_n} more not shown)")
        return (captions,)


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 4 — CaptionSaver
# ─────────────────────────────────────────────────────────────────────────────

class CaptionSaver:
    CATEGORY      = "VLM Captioner"
    FUNCTION      = "save_captions"
    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("captions",)
    OUTPUT_NODE   = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions":  ("STRING", {}),
                "save_path": ("STRING", {
                    "default":   "captions/my_video_captions.json",
                    "multiline": False,
                }),
            }
        }

    def save_captions(self, captions, save_path):
        if isinstance(captions, str):
            captions = [captions]
        folder = os.path.dirname(save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(captions, f, ensure_ascii=False, indent=2)
        print(f"[Caption Saver] saved {len(captions)} captions → {save_path}")
        return (captions,)


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 5 — CaptionLoader
# ─────────────────────────────────────────────────────────────────────────────

class CaptionLoader:
    CATEGORY      = "VLM Captioner"
    FUNCTION      = "load_captions"
    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("captions",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "load_path": ("STRING", {
                    "default":   "captions/my_video_captions.json",
                    "multiline": False,
                }),
            }
        }

    def load_captions(self, load_path):
        with open(load_path, encoding="utf-8") as f:
            captions = json.load(f)
        print(f"[Caption Loader] loaded {len(captions)} captions from {load_path}")
        return (captions,)


# ─────────────────────────────────────────────────────────────────────────────
#  NODE 6 — CaptionBatchUnpack
#  Converts the Python list of captions into ComfyUI's batch STRING format
#  so CLIPTextEncode receives one string per frame instead of the whole list.
# ─────────────────────────────────────────────────────────────────────────────

class CaptionBatchUnpack:
    """
    Plug this between OllamaVLMCaptioner and CLIPTextEncode.

    The captioner returns a Python list — ComfyUI doesn't automatically
    unpack that into per-frame strings for CLIP. This node does that
    unpacking by returning each caption as a separate output in a way
    ComfyUI's execution engine understands as a proper string batch.
    """

    CATEGORY      = "VLM Captioner"
    FUNCTION      = "unpack"
    RETURN_TYPES  = ("STRING",)
    RETURN_NAMES  = ("caption_batch",)
    # This tells ComfyUI: my output is a batch, iterate over it per frame
    OUTPUT_IS_LIST = (True,)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "captions": ("STRING", {"forceInput": True}),
            }
        }

    def unpack(self, captions):
        # normalise — could arrive as a list or a single string
        if isinstance(captions, str):
            captions = [captions]

        # flatten any nested lists (safety net)
        flat = []
        for c in captions:
            if isinstance(c, list):
                flat.extend(c)
            else:
                flat.append(str(c))

        print(f"[Caption Unpack] unpacked {len(flat)} captions into batch")
        # returning a list with OUTPUT_IS_LIST=True tells ComfyUI to treat
        # each element as one item in the batch — exactly what CLIP needs
        return (flat,)


class ImageBatchUnpack:
    """
    Plug between DepthPreprocessor and ControlNetApply (image input).
    Also use between VHS_LoadVideo and IPAdapter if needed.
 
    DepthPreprocessor → ImageBatchUnpack → ControlNetApply
    """
 
    CATEGORY       = "VLM Captioner"
    FUNCTION       = "unpack"
    RETURN_TYPES   = ("IMAGE",)
    RETURN_NAMES   = ("image_batch",)
    OUTPUT_IS_LIST = (True,)
 
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"forceInput": True})}}
 
    def unpack(self, images):
        frames = []
 
        # images could be a single tensor (B,H,W,C) or already a list
        if isinstance(images, (list, tuple)):
            items = images
        else:
            items = [images]
 
        for item in items:
            if isinstance(item, torch.Tensor):
                if item.ndim == 3:
                    frames.append(item.unsqueeze(0))   # (H,W,C) → (1,H,W,C)
                elif item.ndim == 4:
                    for i in range(item.shape[0]):
                        frames.append(item[i].unsqueeze(0))  # split batch
            else:
                frames.append(item)
 
        print(f"[Image Unpack] split into {len(frames)} individual frames")
        return (frames,)
 


# ─────────────────────────────────────────────────────────────────────────────
#  REGISTRATION
# ─────────────────────────────────────────────────────────────────────────────
 
NODE_CLASS_MAPPINGS = {
    "ApiKeySettings":      ApiKeySettings,
    "OllamaVLMCaptioner":  OllamaVLMCaptioner,
    "CaptionBatchUnpack":  CaptionBatchUnpack,
    "ImageBatchUnpack":    ImageBatchUnpack,
    "CaptionDebugPrinter": CaptionDebugPrinter,
    "CaptionSaver":        CaptionSaver,
    "CaptionLoader":       CaptionLoader,
}
 
NODE_DISPLAY_NAME_MAPPINGS = {
    "ApiKeySettings":      "⚙️ API Key Settings",
    "OllamaVLMCaptioner":  "🎬 Ollama VLM Captioner",
    "CaptionBatchUnpack":  "📦 Caption Batch Unpack",
    "ImageBatchUnpack":    "🖼️ Image Batch Unpack",
    "CaptionDebugPrinter": "📋 Caption Debug Printer",
    "CaptionSaver":        "💾 Caption Saver",
    "CaptionLoader":       "📂 Caption Loader",
}
# ComfyUI VLM Captioner — Node Pack

Adds Ollama vision-model captioning directly into ComfyUI as nodes.
No external scripts, no manual frame exports — just build the workflow and hit Queue.

---

## Install

```
ComfyUI/
└── custom_nodes/
    └── comfyui_vlm_captioner/   ← paste this whole folder here
        ├── __init__.py
        └── nodes.py
```

Restart ComfyUI. Nodes appear under the **VLM Captioner** category.

---

## The 4 nodes

| Node | What it does |
|---|---|
| 🎬 **Ollama VLM Captioner** | Takes IMAGE batch → sends each frame to Ollama → returns STRING batch of captions |
| 📋 **Caption Debug Printer** | Prints captions to console so you can verify before generation |
| 💾 **Caption Saver** | Saves captions to a JSON file on disk |
| 📂 **Caption Loader** | Loads saved captions → plug into `cached_captions` to skip re-captioning |

---

## Full workflow wiring

```
VHS_LoadVideo
    │ IMAGE (batch of all frames)
    ▼
🎬 Ollama VLM Captioner  ◄── main_prompt: "Describe this frame, replace X with Y..."
    │ STRING (batch of captions, one per frame)
    │
    ├──► 📋 Caption Debug Printer  (optional, verify output)
    │
    ├──► 💾 Caption Saver  (optional, saves to disk for reruns)
    │
    ▼
CLIPTextEncode  (positive)
    │
    ▼
ControlNetApplyAdvanced  ◄── DepthAnythingPreprocessor ◄── same IMAGE batch
    │
    ▼
IPAdapterApply  ◄── LoadImage (your T-pose reference)
    │
    ▼
KSampler  (seed: fixed number, e.g. 42)
    │
    ▼
VAEDecode
    │
    ▼
VHS_VideoCombine  → your output video
```

ComfyUI automatically processes every item in the batch in order.
The Nth caption is used for the Nth frame. No loops needed.

---

## Workflow for reruns (skip captioning)

If you want to tweak ControlNet settings but keep the same captions:

```
📂 Caption Loader  (load_path: captions/my_video.json)
    │ STRING
    ▼
🎬 Ollama VLM Captioner  ◄── plug into cached_captions input
    │                        (Ollama is NOT called, captions pass straight through)
    ▼
... rest of workflow ...
```

---

## Node settings

### 🎬 Ollama VLM Captioner

| Setting | Default | Notes |
|---|---|---|
| `ollama_url` | `http://localhost:11434` | Change for remote Ollama |
| `model` | `qwen2.5vl:7b` | Any Ollama vision model |
| `main_prompt` | (see default) | Your full instruction sent with EVERY frame |
| `negative_suffix` | *(empty)* | Appended to every caption, e.g. `"high quality, 4k"` |
| `timeout_seconds` | 60 | Per-frame timeout |
| `max_retries` | 3 | Retries on Ollama failure |
| `fallback_caption` | `"a cinematic scene..."` | Used if all retries fail |
| `cached_captions` | *(optional)* | Plug CaptionLoader here to skip Ollama |

---

## Tips

- **Large videos**: ComfyUI loads all frames into RAM as a tensor batch.
  For very long videos (500+ frames), consider splitting the video first.

- **Ollama on another machine**: just change `ollama_url` to the remote IP,
  e.g. `http://192.168.1.50:11434`

- **Model recommendation**: `qwen2.5vl:7b` or `llava:13b` work well.
  Smaller models (7b) are faster per frame but may be less accurate.

- **Fixed seed**: set it on the KSampler node directly. ComfyUI uses the
  same seed for every item in a batch, which is exactly what you want
  for character consistency.

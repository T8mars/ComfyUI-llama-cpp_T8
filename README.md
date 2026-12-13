# ComfyUI-llama-cpp_T8

[中文安装与使用说明](README_zh.md) · [Latest release](https://github.com/T8mars/ComfyUI-llama-cpp_T8/releases/latest) · [Qwen4 weights](https://huggingface.co/t8star/Qwen4-35B-Uncensor-Comfy)

Run local GGUF language and vision models in ComfyUI. **[v1.5.0](https://github.com/T8mars/ComfyUI-llama-cpp_T8/releases/tag/v1.5.0)** Connect the original IMAGE batch directly to **BBoxes to SEGS** or **BBoxes to MASK**. Empty detections keep their frame positions. Saved chats are now isolated by workflow ID, and the model picker filters stale files.

v1.4.0 adds a native Qwen4 option and same-folder projector selection. It fixes lost external folders and stale models when switching between cached workflows. Node IDs, the seven loader inputs and their defaults remain unchanged.

## Installation

Run these commands from the ComfyUI root with **the Python interpreter used by ComfyUI**:

```bash
git clone https://github.com/T8mars/ComfyUI-llama-cpp_T8.git custom_nodes/ComfyUI-llama-cpp_T8
cd custom_nodes/ComfyUI-llama-cpp_T8
python -m pip install -r requirements.txt
```

For an existing checkout run `git pull --ff-only` in the plugin folder, then install the requirements as above.

**Install llama-cpp-python separately** if you do not already have a compatible build. Pick a [JamePeng release](https://github.com/JamePeng/llama-cpp-python/releases) matching your OS, Python and CUDA or Metal environment, then run `python -m pip install "path/to/your.whl"`. The common requirements no longer force a replacement wheel. The old 0.3.30 pins are opt-in via `requirements-legacy.txt`, **not for Qwen4 or Gemma 4**.

Qwen4 needs a build with `qwen4exp` and the native `mmproj_path` API (tested on `0.4.10+cu130`). Version alone is not sufficient. Check the imported version and API:

```bash
python -c "import llama_cpp as l,inspect;print(l.__version__, 'mmproj_path' in inspect.signature(l.Llama).parameters)"
```

Restart ComfyUI and hard-refresh the browser. Install the T8 fork or the upstream node, not both.

## Use Qwen4

1. Add **Llama-cpp Model Loader**. The first three controls are `model`, `mmproj`, and `chat_handler`. Select the main GGUF and set **chat_handler = Qwen4**. This uses the embedded template with thinking disabled, not a Qwen3 fallback.
2. For text set `mmproj = None`. For vision, **AUTO** requires exactly one mmproj GGUF beside the main file. It checks file count, not model compatibility. Keep each matched pair in a separate folder or select the projector manually.
3. Connect `llama_model` to **Llama-cpp Instruct**, choose `Empty - Nothing`, enter a system instruction in `system_prompt` and your request in `custom_prompt`, then wire `output` to **Preview as Text**. Connect pictures to `images`. Video mode samples up to `max_frames` from an image batch; it does not read audio.
4. Start with `n_ctx=4096` for a short test. For Qwen4, `vram_limit=0` runs on CPU, `-1` sets no cap and positive values estimate offloading in GB, not a hard limit. Use `force_offload` to unload after inference.

| Model | Matching projector |
| --- | --- |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | `mmproj-Qwen4-35B-A3B-BF16.gguf` |
| `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` | `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` |

Canvas check: after saving and reopening this workflow, Qwen4 with AUTO identified the solid red test image. The preview returned red.

![Qwen4 · ComfyUI · AUTO · Preview as Text](docs/qwen4-vision.png)

## Model folders

Place models in `ComfyUI/models/LLM/` or subfolders. Projectors can also live in `ComfyUI/models/clip_vision/`; select those manually as `clip_vision/...`. For existing external folders, edit ComfyUI's `extra_model_paths.yaml` and restart:

```yaml
local_gguf:
    LLM: |
        /your/models/llm
        /your/models/qwen
    clip_vision: /your/models/vision
```

Active registered paths take precedence. When another extension resets them, this node also checks startup folders, including `--extra-model-paths-config`, without modifying other plugins' settings. Use distinct subfolders for identical filenames. No weight copies or directory links are needed.

For specialized MiniMax H3 prompt enhancement, see the separate [T8 Prompt Enhancer](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8).

## Conversation and batch settings

- History is keyed by the ComfyUI workflow ID and `state_uid`. Equal node IDs in different workflows do not share turns. Set an explicit `state_uid` to continue a conversation within one workflow. Clean States with `-1` clears only that workflow. Clients without `extra_pnginfo.workflow.id` share the legacy ID space; use distinct session IDs.
- With `Creative - Refine & Expand Prompt`, enter the source text in `custom_prompt`. Both the refinement instruction and the original text are sent. Ordinary presets still allow custom text to override them.
- `JSON to BBoxes` returns one BBOX group and one RGB preview per input frame, including frames with no detections. Supply one JSON array per frame (`[]` for no detections). Use a list-to-batch node to combine previews of equal size.
- Connect `bboxes` to **BBoxes to SEGS** or **BBoxes to MASK** and wire the **original IMAGE batch** directly to `image`. Both nodes accept batches and image lists in frame order. Do not use the annotated preview for clean crops. One BBOX group applies to all frames; one frame can receive multiple groups. Otherwise counts must match. An empty group produces empty SEGS or a zero mask on that frame.
- Turn on `save_states` to continue a conversation. `force_offload` releases the weights without discarding text history for the same model and session. Old images are not replayed. Switching models, projectors or system instructions starts a new conversation. Use **Llama-cpp Clean States** to clear a `state_uid` (`-1` for this workflow).
- `one by one` handles original images separately. `images` reads them together. `video` samples at most `max_frames` in order. The latter two apply `max_size` even to a single frame.
- **Parse JSON** accepts field paths like `rows.0.score`. Leave the path empty for the whole document. For detection, connect `output_list` in `one by one` mode to **JSON to BBoxes**, one JSON array per image. In **BBoxes to BBox**, `image_index` selects an image and `bbox_index` a box (`999` selects all boxes on that image).

## Resources and credits

[Gemma 4 weights](https://huggingface.co/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/tree/main) · [Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix)

Thanks to [the upstream project](https://github.com/lihaoyun6/ComfyUI-llama-cpp_vlm), [JamePeng](https://github.com/JamePeng/llama-cpp-python), [kijai](https://github.com/kijai/ComfyUI-llama-cpp) and [ComfyUI](https://github.com/Comfy-Org/ComfyUI).

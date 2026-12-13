import os
import io
import gc
import json
import base64
from importlib import import_module
import zlib
import hashlib
import math
import inspect
import torch

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from .support.cqdm import cqdm
from .support.gguf_layers import get_layer_count
from .support.prompt_enhancer_preset import *

from .support import model_paths, qwen4
import comfy.model_management as mm
import comfy.utils

try:
    from llama_cpp import Llama
except ImportError as error:
    raise ImportError("Install a llama-cpp-python build matching ComfyUI's Python and hardware. "
                      "See https://github.com/T8mars/ComfyUI-llama-cpp_T8#installation") from error

# Python wheels ship different subsets of vision handlers. A missing optional
# handler must not prevent importing unrelated models or the utility nodes.
_format = import_module("llama_cpp.llama_chat_format")
MTMDChatHandler = getattr(_format, "MTMDChatHandler", None)
_MTMD = MTMDChatHandler is not None
Llava15ChatHandler = getattr(_format, "Llava15ChatHandler", None)
Llava16ChatHandler = getattr(_format, "Llava16ChatHandler", None)
MoondreamChatHandler = getattr(_format, "MoondreamChatHandler", None)
NanoLlavaChatHandler = getattr(_format, "NanoLlavaChatHandler", None)
Llama3VisionAlphaChatHandler = getattr(_format, "Llama3VisionAlphaChatHandler", None)
MiniCPMv26ChatHandler = getattr(_format, "MiniCPMv26ChatHandler", None)
MiniCPMv45ChatHandler = getattr(_format, "MiniCPMv45ChatHandler", None)
Gemma3ChatHandler = getattr(_format, "Gemma3ChatHandler", None)
Gemma4ChatHandler = getattr(_format, "Gemma4ChatHandler", MTMDChatHandler)
Qwen25VLChatHandler = getattr(_format, "Qwen25VLChatHandler", None)
Qwen3VLChatHandler = getattr(_format, "Qwen3VLChatHandler", None)
Qwen35ChatHandler = getattr(_format, "Qwen35ChatHandler", None)
GLM46VChatHandler = getattr(_format, "GLM46VChatHandler", None)
GLM41VChatHandler = getattr(_format, "GLM41VChatHandler", None)
LFM2VLChatHandler = getattr(_format, "LFM2VLChatHandler", None)
GraniteDoclingChatHandler = getattr(_format, "GraniteDoclingChatHandler", None)

# Keep the published selector order. Both discovery and loading use this map.
_HANDLERS = {
    "LLaVA-1.5": Llava15ChatHandler,
    "LLaVA-1.6": Llava16ChatHandler,
    "Moondream2": MoondreamChatHandler,
    "nanoLLaVA": NanoLlavaChatHandler,
    "llama3-Vision-Alpha": Llama3VisionAlphaChatHandler,
    "MiniCPM-v2.6": MiniCPMv26ChatHandler,
    "MiniCPM-v4.5": MiniCPMv45ChatHandler,
    "MiniCPM-v4.5-Thinking": MiniCPMv45ChatHandler,
    "Gemma3": Gemma3ChatHandler,
    "Gemma4": Gemma4ChatHandler,
    "Qwen2.5-VL": Qwen25VLChatHandler,
    "Qwen3-VL": Qwen3VLChatHandler,
    "Qwen3-VL-Thinking": Qwen3VLChatHandler,
    "Qwen3.5": Qwen35ChatHandler,
    "Qwen3.5-Thinking": Qwen35ChatHandler,
    "GLM-4.6V": GLM46VChatHandler,
    "GLM-4.6V-Thinking": GLM46VChatHandler,
    "GLM-4.1V-Thinking": GLM41VChatHandler,
    "LFM2-VL": LFM2VLChatHandler,
    "Granite-Docling": GraniteDoclingChatHandler,
}
chat_handlers = ["None", *(name for name, cls in _HANDLERS.items() if cls is not None), "Qwen4"]


def _workflow_id(extra_pnginfo):
    # Keep only the stable graph ID, never the potentially large workflow.
    workflow = extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None
    value = workflow.get("id") if isinstance(workflow, dict) else None
    return (value.strip() or None) if isinstance(value, str) else None


def _history_key(uid, workflow):
    # Clients without graph metadata retain the original numeric-string keys.
    return (workflow, str(uid)) if workflow is not None else str(uid)


class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

class LLAMA_CPP_STORAGE:
    llm = None
    chat_handler = None
    current_config = None
    loaded_files = None
    messages = {}
    sys_prompts = {}
    history_scope = None

    @classmethod
    def clean_state(cls, id=-1, workflow=None):
        if id != -1:
            keys = [_history_key(id, workflow)]
        else:
            keys = [key for key in cls.messages.keys() | cls.sys_prompts.keys()
                    if (key[0] if isinstance(key, tuple) else None) == workflow]
        for key in keys:
            cls.messages.pop(key, None)
            cls.sys_prompts.pop(key, None)
        if not cls.messages:
            cls.history_scope = None

    @classmethod
    def clean(cls, all=False):
        try:
            cls.llm.close()
        except Exception:
            pass
            
        try:
            if cls.llm is None and callable(getattr(cls.chat_handler, "close", None)):
                cls.chat_handler.close()  # Projector allocated but model construction failed.
            elif hasattr(cls.chat_handler, "_exit_stack"):
                cls.chat_handler._exit_stack.close()
        except Exception:
            pass
        
        cls.llm = None
        cls.chat_handler = None
        cls.current_config = None
        cls.loaded_files = None
        if all:
            # Switching model files or unloading all models is global.
            cls.messages.clear()
            cls.sys_prompts.clear()
            cls.history_scope = None
        
        gc.collect()
        mm.soft_empty_cache()
    
    @classmethod
    def selected_files(cls, config):
        """A saved selector can resolve to new files when registered roots change."""
        model = model_paths.resolve(config["model"])
        projector = model_paths.projector_path(model, config["mmproj"])
        def signature(path):
            if path is None:
                return None
            stat = os.stat(path)
            return (path, stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_ctime_ns)
        return signature(model), signature(projector)

    @classmethod
    def ensure_model(cls, config):
        if (cls.llm is None or cls.current_config != config
                or cls.loaded_files != cls.selected_files(config)):
            cls.load_model(config)

    @classmethod
    def load_model(cls, config):
        if (config["mmproj"] not in ("None", None, "")
                and 0 < config["image_max_tokens"] < config["image_min_tokens"]):
            raise ValueError("image_min_tokens cannot exceed image_max_tokens (0 = automatic).")
        files = cls.selected_files(config)
        model_path = files[0][0]
        mmproj_path = files[1][0] if files[1] else None
        if mmproj_path and config["chat_handler"] == "None":
            raise ValueError("Select a chat_handler for vision (Qwen4 for qwen4exp), or set mmproj to None.")
        model = config["model"]
        mmproj = config["mmproj"]
        chat_handler = config["chat_handler"]
        n_ctx = config["n_ctx"]
        vram_limit = config["vram_limit"]
        image_max_tokens = config["image_max_tokens"]
        image_min_tokens = config["image_min_tokens"]
        n_gpu_layers = -1
        
        native = chat_handler == "Qwen4"
        cpu_only = native and vram_limit == 0
        handler = _HANDLERS.get(chat_handler)
        if not native and chat_handler != "None" and handler is None:
            raise ValueError(f"Installed llama-cpp-python does not support {chat_handler}.")
        # Unloading weights should not erase a saved chat. Never carry it over
        # to different weights, a replaced projector, or a different template.
        if vram_limit != -1 and not cpu_only:
            # Finish metadata checks before evicting an active conversation.
            gguf_layers = get_layer_count(model_path) or 32
            gguf_size = files[0][1] * 1.55 / (1024 ** 3)
            gguf_layer_size = gguf_size / gguf_layers
        cls.clean(all=cls.history_scope != (config, files))
        
        if native:
            if cpu_only:
                n_gpu_layers = 0
            elif vram_limit > 0:
                reserved = os.path.getsize(mmproj_path) * 1.55 / (1024 ** 3) if mmproj_path else 0
                n_gpu_layers = max(0, int((vram_limit - reserved) / gguf_layer_size))
            cls.llm = qwen4.load(Llama, model_path, mmproj_path, config, n_gpu_layers)
            cls.chat_handler = cls.llm.chat_handler
            cls.loaded_files = files
            cls.current_config = config.copy()
            return

        if mmproj_path:
            
            if vram_limit != -1:
                mmproj_size = os.path.getsize(mmproj_path)  * 1.55 / (1024 ** 3)
                n_gpu_layers = max(1, int((vram_limit - mmproj_size) / gguf_layer_size))
            
            print(f"[llama-cpp_vlm] Loading clip:  {mmproj}")
            
            think_mode = "Thinking" in chat_handler
            kwargs = {"clip_model_path": mmproj_path, "verbose": False}
            if chat_handler in ["Qwen3-VL", "Qwen3-VL-Thinking"]:
                kwargs["force_reasoning"] = think_mode
            elif chat_handler.removesuffix("-Thinking") in ("MiniCPM-v4.5", "GLM-4.6V", "Qwen3.5"):
                kwargs["enable_thinking"] = think_mode
            if _MTMD or chat_handler in ("Qwen3-VL", "Qwen3-VL-Thinking", "Gemma4"):
                if image_max_tokens:
                    kwargs["image_max_tokens"] = image_max_tokens
                if image_min_tokens:
                    kwargs["image_min_tokens"] = image_min_tokens

            try:
                cls.chat_handler = handler(**kwargs)
            except Exception as e:
                raise RuntimeError(f"{e}\nPlease update llama-cpp-python from 'https://github.com/JamePeng/llama-cpp-python/releases'")

        else:
            if vram_limit != -1:
                n_gpu_layers = max(1, int(vram_limit / gguf_layer_size))
            # MTMD vision handlers require a projector even for construction.
            # Without one, let llama.cpp use the GGUF text template.
            cls.chat_handler = handler(verbose=False) if handler is not None and not _MTMD else None
        
        print(f"[llama-cpp_vlm] Loading model: {model}")
        print(f"[llama-cpp_vlm] n_gpu_layers = {n_gpu_layers}")
        try:
            cls.llm = Llama(model_path, chat_handler=cls.chat_handler, n_gpu_layers=n_gpu_layers,
                            n_ctx=n_ctx, verbose=False)
        except BaseException:
            cls.clean()
            raise
        cls.loaded_files = files
        cls.current_config = config.copy()

any_type = AnyType("*")

if not hasattr(mm, "unload_all_models_backup"):
    mm.unload_all_models_backup = mm.unload_all_models
    def patched_unload_all_models(*args, **kwargs):
        LLAMA_CPP_STORAGE.clean(all=True)
        result = mm.unload_all_models_backup(*args, **kwargs)
        return result
    mm.unload_all_models = patched_unload_all_models
    print("[llama-cpp_vlm] Model cleanup hook applied!")

model_paths.register_llm()
preset_prompts = {
    "Empty - Nothing": "",
    "Normal - Describe": "Describe this @.",
    "Prompt Style - Tags": "Your task is to generate a clean list of comma-separated tags for a text-to-@ AI, based *only* on the visual information in the @. Limit the output to a maximum of 50 unique tags. Strictly describe visual elements like subject, clothing, environment, colors, lighting, and composition. Do not include abstract concepts, interpretations, marketing terms, or technical jargon (e.g., no 'SEO', 'brand-aligned', 'viral potential'). The goal is a concise list of visual descriptors. Avoid repeating tags.",
    "Prompt Style - Simple": "Analyze the @ and generate a simple, single-sentence text-to-@ prompt. Describe the main subject and the setting concisely.",
    "Prompt Style - Detailed": "Generate a detailed, artistic text-to-@ prompt based on the @. Combine the subject, their actions, the environment, lighting, and overall mood into a single, cohesive paragraph of about 2-3 sentences. Focus on key visual details.",
    "Prompt Style - Extreme Detailed": "Generate an extremely detailed and descriptive text-to-@ prompt from the @. Create a rich paragraph that elaborates on the subject's appearance, textures of clothing, specific background elements, the quality and color of light, shadows, and the overall atmosphere. Aim for a highly descriptive and immersive prompt.",
    "Prompt Style - Cinematic": "Act as a master prompt engineer. Create a highly detailed and evocative prompt for an @ generation AI. Describe the subject, their pose, the environment, the lighting, the mood, and the artistic style (e.g., photorealistic, cinematic, painterly). Weave all elements into a single, natural language paragraph, focusing on visual impact.",
    "Creative - Detailed Analysis": "Describe this @ in detail, breaking down the subject, attire, accessories, background, and composition into separate sections.",
    "Creative - Summarize Video": "Summarize the key events and narrative points in this video.",
    "Creative - Short Story": "Write a short, imaginative story inspired by this @ or video.",
    "Creative - Refine & Expand Prompt": "Refine and enhance the following user prompt for creative text-to-@ generation. Keep the meaning and keywords, make it more expressive and visually rich. Output **only the improved prompt text itself**, without any reasoning steps, thinking process, or additional commentary.",
    "Vision - *Bounding Box": 'Locate every instance that belongs to the following categories: "#". Report bbox coordinates in {"bbox_2d": [x1, y1, x2, y2], "label": "string"} JSON format as a List.'
}
preset_tags = list(preset_prompts.keys())

def frame_rgb(image):
    # Only remove a channel dimension, never a one-pixel row or column.
    pixels = np.clip(255.0 * image.detach().cpu().float().numpy(), 0, 255).astype(np.uint8)
    if pixels.ndim == 3 and pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    return Image.fromarray(pixels).convert("RGB")


def image2base64(image, max_size=None):
    img = frame_rgb(image)
    if max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("ascii")


def unpack_code(value, label=""):
    text = value.strip().lstrip("\ufeff").strip()
    if not (text.startswith("```") and text.endswith("```") and len(text) >= 6):
        return text
    body = text[3:-3]
    # Only unwrap a single block, never join two model replies.
    if any(line.strip() == "```" for line in body.splitlines()):
        return text
    header, sep, content = body.partition("\n")
    tag = header.strip()
    # Some templates put JSON on the same line as the opening fence.
    if tag.startswith(("{", "[")):
        return body.strip()
    if tag[:4].casefold() == "json" and len(tag) > 4 and tag[4] in " \t[{":
        if label and label.casefold() != "json":
            return text
        return body.lstrip()[4:].strip()
    if not sep:
        return body.strip()
    if label and tag and tag.casefold() != label.casefold():
        return text
    return content.strip()


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {text}")
    return value


def _decode_json(text):
    return json.loads(text, parse_float=_finite_float, parse_constant=_finite_float)


def parse_json(json_str):
    try:
        return _decode_json(unpack_code(json_str, "json").lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Unable to load JSON data: {exc}") from exc


def qwen3bbox(image, json):
    height, width = image.shape[:2]
    bboxes = []
    for item in json:
        x0, y0, x1, y1 = item["bbox_2d"]
        x0, x1 = x0 / 1000 * width, x1 / 1000 * width
        y0, y1 = y0 / 1000 * height, y1 / 1000 * height
        bboxes.append((x0, y0, x1, y1))
    return bboxes

def draw_bbox(image, json, mode):
    label_colors = {}
    img = frame_rgb(image)
    draw = ImageDraw.Draw(img)
    
    for item in json:
        try:
            label = item["label"]
        except Exception:
            try:
                label = item["text_content"]
            except Exception:
                label = "bbox"
        x0, y0, x1, y1 = item["bbox_2d"]
        if mode in ["Qwen3-VL", "Qwen2.5-VL"]:
            size = 1000
            x0 = x0 / size * img.width
            y0 = y0 / size * img.height
            x1 = x1 / size * img.width
            y1 = y1 / size * img.height
        if not (0 <= x0 < x1 <= img.width and 0 <= y0 < y1 <= img.height):
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(img.width, x1), min(img.height, y1)
            if x0 >= x1 or y0 >= y1:
                continue
        bbox = (x0, y0, x1, y1)

        if label not in label_colors:
            # Stable overlays without advancing another node's random stream.
            digest = hashlib.sha256(label.encode("utf-8")).digest()
            label_colors[label] = tuple(80 + byte % 101 for byte in digest[:3])
        color = label_colors[label]
        draw.rectangle(bbox, outline=color, width=4)
        text_y = max(0, y0 - 10)
        text_size = draw.textbbox((x0, text_y), label)
        draw.rectangle([text_size[0], text_size[1]-2, text_size[2]+4, text_size[3]+2], fill=color)
        draw.text((x0+2, text_y), label, fill=(255,255,255))
    return torch.from_numpy(np.array(img).astype(np.float32) / 255.0).unsqueeze(0)

class llama_cpp_model_loader:
    @classmethod
    def INPUT_TYPES(s):
        model_list, mmproj_list = model_paths.choices()
            
        return {"required": {
            "model": (model_list,),
            "mmproj": (mmproj_list + ["AUTO"], {
                "default": "None",
                "tooltip": "None: text only. AUTO: exactly one mmproj GGUF beside the model. Otherwise select manually."
            }),
            "chat_handler": (chat_handlers, {
                "default": "None", "tooltip": "Qwen4: native qwen4exp GGUF template for text and images."
            }),
            "n_ctx": ("INT", {
                "default": 8192,
                "min": 1024, "max": 327680, "step": 128,
                "tooltip": "Context length limit."
            }),
            "vram_limit": ("INT", {
                "default": -1,
                "min": -1, "max": 1024, "step": 1,
                "tooltip": "VRAM usage limit in GB (-1 = no limit; Qwen4: 0 = CPU)\nReference range; actual usage may slightly exceed."
            }),
            "image_min_tokens": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32}),
            "image_max_tokens": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32}),
            }
        }

    RETURN_TYPES = ("LLAMACPPMODEL",)
    RETURN_NAMES = ("llama_model",)
    FUNCTION = "loadmodel"
    CATEGORY = "llama-cpp-vlm"
    
    @classmethod
    def IS_CHANGED(cls, model=None, mmproj=None, **kwargs):
        # The graph cache can skip both loader and inference before ensure_model.
        # Linked selections have no resolved value at fingerprint time.
        if not model or mmproj is None:
            return float("nan")
        try:
            files = LLAMA_CPP_STORAGE.selected_files({"model": model, "mmproj": mmproj})
            return hashlib.sha256(json.dumps(files).encode()).hexdigest()
        except (ValueError, OSError):
            return float("nan")  # Give execution a chance to report the full error.

    def loadmodel(self, model, mmproj, chat_handler, n_ctx, vram_limit, image_min_tokens, image_max_tokens):
        custom_config = {
            "model": model,
            "mmproj": mmproj,
            "chat_handler":chat_handler,
            "n_ctx": n_ctx,
            "vram_limit": vram_limit,
            "image_min_tokens": image_min_tokens,
            "image_max_tokens": image_max_tokens
        }
        LLAMA_CPP_STORAGE.ensure_model(custom_config)
        return (custom_config,)

class llama_cpp_instruct_adv:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "llama_model": ("LLAMACPPMODEL",),
                "preset_prompt": (preset_tags, {"default": preset_tags[1]}),
                "custom_prompt": ("STRING", {"default": "", "multiline": True, "placeholder": 'user_prompt\n\nFor preset hints marked with an "*", this will be used to fill the placeholder (e.g., Object names in BBox detection)\nRefine & Expand uses your text as the source prompt. Otherwise, this overrides the preset.'}),
                "system_prompt": ("STRING", {"multiline": True, "default": ""}),
                "inference_mode": (["one by one", "images", "video"], {
                    "default": "one by one",
                    "tooltip": "one by one: Read one image at a time\nimages:  \tRead all images at once\nvideo:  \tTreat the input images as video"
                }),
                "max_frames": ("INT", {
                    "default": 24,
                    "min": 2,
                    "max": 1024,
                    "step": 1,
                    "tooltip": 'Number of frames to sample evenly from input video.\n(for "video" mode only)'
                }),
                "max_size": ("INT", {
                    "default": 256,
                    "min": 128,
                    "max": 16384,
                    "step": 64,
                    "tooltip": 'Max size of input images in "images" and "video" modes.'
                }),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "force_offload": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Unload the model after inference."
                }),
                "save_states": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Preserve the context of this conversation in RAM."
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
            "optional": {
                "parameters": ("LLAMACPPARAMS",),
                "images": ("IMAGE",),
                "queue_handler": (any_type, {"tooltip": "Used to control the execution order of instruct nodes."}),
            },
            
        }
    
    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("output", "output_list", "state_uid")
    OUTPUT_IS_LIST = (False, True, False)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    @classmethod
    def IS_CHANGED(cls, save_states=None, **kwargs):
        return False if save_states is False else float("nan")

    @staticmethod
    def sanitize_messages(messages):
        # Keep prior text and replies, not large image data or fake placeholder images.
        history = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                content = "\n".join(item["text"] for item in content if item.get("type") == "text")
            history.append({"role": msg["role"], "content": content})
        return history

    def process(self, llama_model, preset_prompt, custom_prompt, system_prompt, inference_mode,
                max_frames, max_size, seed, force_offload, save_states, unique_id,
                parameters=None, images=None, queue_handler=None, extra_pnginfo=None):
        LLAMA_CPP_STORAGE.ensure_model(llama_model)
        try:
            return self._infer(llama_model, preset_prompt, custom_prompt, system_prompt, inference_mode,
                               max_frames, max_size, seed, save_states, unique_id, parameters, images,
                               _workflow_id(extra_pnginfo))
        finally:
            if force_offload:
                LLAMA_CPP_STORAGE.clean()
            elif llama_model["chat_handler"] in ("Qwen3.5", "Qwen3.5-Thinking"):
                llm = LLAMA_CPP_STORAGE.llm
                if llm is not None:
                    llm.n_tokens = 0
                    if hasattr(getattr(llm, "_ctx", None), "memory_clear"):
                        llm._ctx.memory_clear(True)
                    cache = getattr(llm, "_hybrid_cache_mgr", None)
                    if cache is not None:
                        cache.clear()

    def _infer(self, llama_model, preset_prompt, custom_prompt, system_prompt, inference_mode,
               max_frames, max_size, seed, save_states, unique_id, parameters, images, workflow):
        if parameters is None:
            parameters = {
                "max_tokens": 1024,
                "top_k": 30,
                "top_p": 0.9,
                "min_p": 0.05,
                "typical_p": 1.0,
                "temperature": 0.8,
                "repeat_penalty": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 1.0,
                "mirostat_mode": 0,
                "mirostat_eta": 0.1,
                "mirostat_tau": 5.0
            }
        
        _parameters = parameters.copy()
        if _MTMD and "presence_penalty" in _parameters:
            # Some MTMD builds use present_penalty, others support the alias.
            try:
                supported = inspect.signature(LLAMA_CPP_STORAGE.llm.create_chat_completion).parameters
            except (TypeError, ValueError):
                supported = {}
            if "presence_penalty" not in supported:
                penalty = _parameters.pop("presence_penalty")
                if "present_penalty" in supported:
                    _parameters.setdefault("present_penalty", penalty)
        uid = _parameters.pop("state_uid", None)
        if uid in (None, -1):
            # Subgraph IDs contain separators and cannot be cast directly to INT.
            name = str(unique_id)
            uid = int(name) if name.isdecimal() else 1000000 + zlib.crc32(name.encode())
        key = _history_key(uid, workflow)
        video = inference_mode == "video"
        system = system_prompt
        if video and images is not None:
            system = "请将输入的图片序列当做视频而不是静态帧序列, " + system
        history = []
        if save_states and LLAMA_CPP_STORAGE.sys_prompts.get(key) == system:
            history = list(LLAMA_CPP_STORAGE.messages.get(key, []))
        if not history and system.strip():
            history.append({"role": "system", "content": system})

        text = custom_prompt
        template = preset_prompts[preset_prompt].replace("@", "video" if video else "image")
        if preset_prompt == "Creative - Refine & Expand Prompt":
            if not text.strip():
                raise ValueError("Refine & Expand Prompt requires a non-empty custom_prompt.")
            text = template + "\n\n" + custom_prompt
        elif not text.strip() or "*" in preset_prompt:
            text = template.replace("#", custom_prompt.strip())
        user_text = {"type": "text", "text": text}

        def complete(content):
            if mm.processing_interrupted():
                raise mm.InterruptProcessingException()
            # Saved turns contain only strings. A backend may modify its request in place.
            messages = [turn.copy() for turn in history]
            messages.append({"role": "user", "content": content})
            result = LLAMA_CPP_STORAGE.llm.create_chat_completion(
                messages=messages, seed=seed, **_parameters)
            if mm.processing_interrupted():
                raise mm.InterruptProcessingException()
            try:
                reply = result["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError("llama.cpp returned no message content.") from exc
            reply = reply.removeprefix(": ").lstrip() if isinstance(reply, str) else ""
            if not reply:
                raise RuntimeError("Empty response content. Check context length and max_tokens.")
            return reply

        def media(frame, limit=None):
            if mm.processing_interrupted():
                raise mm.InterruptProcessingException()
            data = image2base64(frame, limit)
            return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}

        if images is None:
            plain = llama_model["chat_handler"] == "Qwen4" or LLAMA_CPP_STORAGE.chat_handler is None
            out1 = complete(text if plain else [user_text])
            out2 = [out1]
        else:
            if not LLAMA_CPP_STORAGE.loaded_files or not LLAMA_CPP_STORAGE.loaded_files[1]:
                raise ValueError("Image input requires mmproj. Select AUTO or the matching projector.")
            if getattr(images, "ndim", None) != 4:
                raise ValueError("Expected IMAGE batch with shape [N,H,W,C].")
            if len(images) == 0:
                raise ValueError("The image batch contains no frames.")
            if not images.shape[1] or not images.shape[2] or images.shape[3] not in (1, 3, 4):
                raise ValueError("IMAGE requires positive height and width, and 1, 3 or 4 channels.")
            if inference_mode == "one by one":
                out2 = [complete([user_text.copy(), media(frame)]) for frame in cqdm(images)]
                out1 = out2[0] if len(out2) == 1 else "\n\n".join(
                    f"====== Image {i} ======\n\n{value}" for i, value in enumerate(out2, 1))
            else:
                indices = (np.linspace(0, len(images) - 1, min(max_frames, len(images)), dtype=int)
                           if video else range(len(images)))
                out1 = complete([user_text, *(media(images[i], max_size) for i in indices)])
                out2 = [out1]

        if save_states:
            # Commit only a successful turn. A failed retry must not overwrite prior state.
            turns = [*history, {"role": "user", "content": text}, {"role": "assistant", "content": out1}]
            LLAMA_CPP_STORAGE.messages[key] = self.sanitize_messages(turns)
            LLAMA_CPP_STORAGE.sys_prompts[key] = system
            LLAMA_CPP_STORAGE.history_scope = (llama_model.copy(), LLAMA_CPP_STORAGE.loaded_files)
        return (out1, out2, uid)


class llama_cpp_parameters:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "max_tokens": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 1}),
                "top_k": ("INT", {"default": 30, "min": 0, "max": 1000, "step": 1}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_p": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}),
                "typical_p": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "temperature": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.01}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "frequency_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                #"tfs_z": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "mirostat_mode": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1}),
                "mirostat_eta": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
                "mirostat_tau": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                "state_uid": ("INT", {
                    "default": -1, "min": -1, "max": 0x1FFFFFFFFFFFFF, "step": 1,
                    "tooltip": "Share a conversation ID within this workflow.\n(-1 = use node's unique_id)"
                }),
            }
        }
    RETURN_TYPES = ("LLAMACPPARAMS",)
    RETURN_NAMES = ("parameters",)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    def process(self, **kwargs):
        return (kwargs,)
    
class llama_cpp_clean_states:
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "any": (any_type,),
                "state_uid": ("INT", {
                    "default": -1, "min": -1, "max": 0x1FFFFFFFFFFFFF, "step": 1,
                    "tooltip": "Clear a saved ID in this workflow (-1 = clear all IDs in this workflow)"
                }),
            },
            "hidden": {"extra_pnginfo": "EXTRA_PNGINFO"},
        }
    
    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("any",)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, any, state_uid, extra_pnginfo=None):
        print(f"[llama-cpp_vlm] Cleaning up saved states {state_uid}...")
        LLAMA_CPP_STORAGE.clean_state(state_uid, _workflow_id(extra_pnginfo))
        return (any,)

class llama_cpp_unload_model:
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"any": (any_type,)}}
    
    RETURN_TYPES = (any_type,)
    RETURN_NAMES = ("any",)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, any):
        print("[llama-cpp_vlm] Unloading llama model...")
        LLAMA_CPP_STORAGE.clean()
        return (any,)

def _image_frames(batches):
    """Flatten only the IMAGE batch axis, keeping one NHWC tensor per frame."""
    frames = []
    for batch in batches:
        if getattr(batch, "ndim", None) == 3:
            batch = batch.unsqueeze(0)
        if (getattr(batch, "ndim", None) != 4 or not all(batch.shape)
                or batch.shape[-1] not in (1, 3, 4)):
            raise ValueError("Expected a non-empty IMAGE [N,H,W,C] with 1, 3 or 4 channels.")
        frames.extend(batch[i:i+1] for i in range(len(batch)))
    if not frames:
        raise ValueError("The IMAGE batch contains no frames.")
    return frames


def _last_or_index(items, i):
    # ComfyUI repeats the final linked value when a parameter list is shorter.
    return items[min(i, len(items) - 1)]


class json_to_bbox:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "json": ("STRING", {"forceInput": True}),
                "mode": (["simple","Qwen3-VL", "Qwen2.5-VL"], {"default": "simple"}),
                "label": ("STRING", {
                    "default":"",
                    "multiline": False,
                    "tooltip": "Select only the BBoxes with specific labels."
                }),
            },
            "optional": {
                "image": ("IMAGE",),
            }
        }
    
    RETURN_TYPES = ("BBOX", "IMAGE")
    RETURN_NAMES = ("bboxes", "image_list")
    OUTPUT_IS_LIST = (True, True)
    INPUT_IS_LIST = True
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, json, mode, label, image=None):
        frames = _image_frames(image) if image is not None else []
        if not mode or not label or (frames and not json):
            raise ValueError("Expected JSON, mode and label inputs for each image.")
        if len(frames) > 1 and len(json) != len(frames):
            raise ValueError("Expected one JSON per image. Connect output_list in one by one mode.")

        output_bboxes, previews = [], []
        for i, document in enumerate(json):
            # Match ComfyUI's list mapping: repeat the last item of a shorter input.
            selected_mode = _last_or_index(mode, i)
            selected_label = _last_or_index(label, i)
            try:
                boxes = parse_json(document)
            except ValueError as exc:
                raise ValueError(f"Image {i + 1}: {exc}") from exc
            if isinstance(boxes, dict) and "bbox_2d" in boxes:
                boxes = [boxes]
            if not isinstance(boxes, list):
                raise ValueError(f"Image {i + 1}: expected a list of objects with bbox_2d.")
            filtered = []
            for j, box in enumerate(boxes, 1):
                coords = box.get("bbox_2d") if isinstance(box, dict) else None
                if not isinstance(coords, list) or len(coords) != 4:
                    raise ValueError(f"Image {i + 1}, box {j}: expected bbox_2d: [x1, y1, x2, y2].")
                try:
                    if any(isinstance(x, bool) for x in coords):
                        raise ValueError
                    numbers = [_finite_float(x) for x in coords]
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Image {i + 1}, box {j}: invalid bbox_2d coordinate.") from exc
                name = box.get("label")
                if name is None or name == "":
                    name = box.get("text_content") or "bbox"
                name = str(name)
                if not selected_label or name == selected_label:
                    filtered.append({"label": name, "bbox_2d": numbers})

            frame = _last_or_index(frames, i) if frames else None
            if selected_mode in ("Qwen3-VL", "Qwen2.5-VL"):
                if frame is None:
                    raise ValueError("Image required for Qwen mode")
                bbox = qwen3bbox(frame[0], filtered)
            else:
                bbox = [tuple(item["bbox_2d"]) for item in filtered]
            output_bboxes.append(bbox)
            # Both outputs are lists. Rebatching just the images would pair
            # later detections with frame zero in downstream mapped nodes.
            if frame is not None:
                # Keep empty and annotated previews stackable even for RGBA
                # and grayscale inputs. Never draw on the original IMAGE.
                if filtered:
                    preview = draw_bbox(frame[0], filtered, selected_mode).to(frame)
                elif frame.shape[-1] == 1:
                    preview = frame.expand(-1, -1, -1, 3).contiguous()
                else:
                    preview = frame[..., :3]
                previews.append(preview)
        return (output_bboxes, previews)


class SEG:
    def __init__(self, cropped_image, cropped_mask, confidence, crop_region, bbox, label, control_net_wrapper=None):
        self.cropped_image = cropped_image
        self.cropped_mask = cropped_mask
        self.confidence = confidence
        self.crop_region = crop_region
        self.bbox = bbox
        self.label = label
        self.control_net_wrapper = control_net_wrapper
        
    def __repr__(self):
        return (f"SEG(cropped_image={self.cropped_image}, cropped_mask=shape{self.cropped_mask.shape}, confidence={self.confidence}, bbox={self.bbox}, label='{self.label}'), control_net_wrapper={self.control_net_wrapper}")
    
def valid_regions(bboxes, width, height, dilation):
    # Clip before growing or allocating. A malformed coordinate must never
    # request a crop larger than the actual input image.
    for box in bboxes:
        if not isinstance(box, (tuple, list, np.ndarray)) or len(box) != 4:
            continue
        try:
            left, top, right, bottom = map(_finite_float, box)
            if left >= right or top >= bottom:
                continue
            x1, y1 = math.floor(left), math.floor(top)
            x2, y2 = math.ceil(right), math.ceil(bottom)
        except (TypeError, ValueError, OverflowError):
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            continue
        crop = [max(0, x1 - dilation), max(0, y1 - dilation),
                min(width, x2 + dilation), min(height, y2 + dilation)]
        yield (x1, y1, x2, y2), crop


class _RegionMapper:
    # Comfy maps lists, not the frames inside an IMAGE tensor. Pair the two
    # axes here so a direct wire from the original batch cannot reuse frame 0.
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "bboxes": ("BBOX",),
                "image": ("IMAGE",),
                "dilation": ("INT", {"default": 10, "min": 0, "max": 200, "step": 1}),
                "feather": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
            }
        }

    def process(self, bboxes, image, dilation, feather):
        # Preserve direct Python calls with one tensor and scalar settings.
        direct = not isinstance(image, (list, tuple))
        if direct:
            bboxes, image, dilation, feather = [bboxes], [image], [dilation], [feather]
        frames = _image_frames(image)
        if direct and len(frames) != 1:
            raise ValueError("For multiple frames pass list inputs as in ComfyUI.")
        if not bboxes or not dilation or not feather:
            raise ValueError("Expected BBOX, dilation and feather inputs.")
        if len(bboxes) != len(frames) and min(len(bboxes), len(frames)) != 1:
            raise ValueError(f"Cannot match {len(bboxes)} BBOX groups to {len(frames)} IMAGE frames.")
        for name, values, limit in (("dilation", dilation, 200), ("feather", feather, 100)):
            if any(type(v) is not int or not 0 <= v <= limit for v in values):
                raise ValueError(f"{name} must be an integer from 0 to {limit}.")
        count = max(map(len, (frames, bboxes, dilation, feather)))
        results = [self._single(_last_or_index(bboxes, i), _last_or_index(frames, i),
                                _last_or_index(dilation, i), _last_or_index(feather, i))
                   for i in range(count)]
        return (results[0] if direct else results,)


class bbox_to_segs(_RegionMapper):
    RETURN_TYPES = ("SEGS",)

    def _single(self, bboxes, image, dilation, feather):
        _, height, width, _ = image.shape
        segs = []
        for box, region in valid_regions(bboxes, width, height, dilation):
            x1, y1, x2, y2 = box
            left, top, right, bottom = region
            mask = np.zeros((bottom - top, right - left), dtype=np.float32)
            mask[y1-top:y2-top, x1-left:x2-left] = 1
            if feather:
                mask = gaussian_filter(mask, sigma=feather)
            segs.append(SEG(
                cropped_image=image[:, top:bottom, left:right, :].contiguous(),
                cropped_mask=mask, confidence=np.array([0.9], dtype=np.float32),
                crop_region=region, bbox=np.array(box, dtype=np.float32), label="bbox"))
        return (height, width), segs


class bbox_to_mask(_RegionMapper):
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)

    def _single(self, bboxes, image, dilation, feather):
        _, height, width, _ = image.shape
        mask = np.zeros((height, width), dtype=np.float32)
        for _, (left, top, right, bottom) in valid_regions(bboxes, width, height, dilation):
            mask[top:bottom, left:right] = 1
        if feather:
            mask = gaussian_filter(mask, sigma=feather)
        return torch.from_numpy(mask).to(image.device).unsqueeze(0)


class bboxes_to_bbox:
    # Consume the full list produced by json_to_bbox, not one mapped box at a time.
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "bboxes": ("BBOX",),
                "image_index": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "bbox_index": ("INT", {
                    "default": 0,
                    "min": -998,
                    "max": 999,
                    "step": 1,
                    "tooltip": "BBox index in the image. Set to 999 to get all bboxes."
                }),
            }
        }
    
    RETURN_TYPES = ("BBOX",)
    RETURN_NAMES = ("bbox",)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, bboxes, image_index, bbox_index):
        if isinstance(image_index, list):
            image_index = image_index[0]
        if isinstance(bbox_index, list):
            bbox_index = bbox_index[0]
        if not bboxes:
            return ([],)
        try:
            boxes = bboxes[image_index]
            if not boxes or bbox_index == 999:
                return (boxes,)
            return ([boxes[bbox_index]],)
        except IndexError as exc:
            raise ValueError(f"Invalid image_index={image_index} or bbox_index={bbox_index}.") from exc


# from: https://github.com/crystian/ComfyUI-Crystools
class parse_json_node:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "input": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "key": ("STRING",),
                "default": ("STRING",),
            },
        }
    
    RETURN_TYPES = (any_type, "STRING", "INT", "FLOAT", "BOOLEAN")
    RETURN_NAMES = ("any", "string", "int", "float", "boolean")
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, input, key=None, default=None):
        value = get_nested_value(parse_json(input), key, default)
        if isinstance(value, (list, dict)):
            # The STRING output can itself feed another JSON consumer.
            text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        else:
            text = "" if value is None else str(value)
        try:
            integer = int(value)
        except (ValueError, TypeError, OverflowError):
            integer = 0
        try:
            number = _finite_float(value)
        except (ValueError, TypeError, OverflowError):
            number = 0.0
        boolean = (value.strip().casefold() in ("true", "1", "yes", "on")
                   if isinstance(value, str) else bool(value))
        return (value, text, integer, number, boolean)


def get_nested_value(data, dotted_key, default=None):
    if not dotted_key:
        return data
    for part in dotted_key.split("."):
        if isinstance(data, str):
            try:
                data = parse_json(data)
            except ValueError:
                return default
        if isinstance(data, dict) and part in data:
            data = data[part]
        elif isinstance(data, list) and part.isdecimal() and int(part) < len(data):
            data = data[int(part)]
        else:
            return default
    return data


class remove_code_block:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "input": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "label": ("STRING",),
            },
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("output",)
    FUNCTION = "process"
    CATEGORY = "llama-cpp-vlm"
    
    def process(self, input, label=""):
        if isinstance(input, str):
            return (unpack_code(input, label),)
        values = [unpack_code(value, label) for value in input]
        return (values[0] if len(values) == 1 else values,)


class PromptEnhancerPreset:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "preset": (["Qwen-Image [EN]", "Qwen-Image [ZH]", "Qwen-Image 2512 [EN]", "Qwen-Image 2512 [ZH]", "Qwen-Image-Edit", "Qwen-Image-Edit 2509", "Qwen-Image-Edit 2511", "Z-Image Turbo", "Flux.2 T2I", "Flux.2 I2I", "Wan T2V [EN]", "Wan T2V [ZH]", "Wan I2V [EN]", "Wan I2V [ZH]", "Wan I2V Full-Auto [EN]", "Wan I2V Full-Auto [ZH]", "Wan FLF2V [EN]", "Wan FLF2V [ZH]"], )
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("system_prompt",)
    FUNCTION = "main"
    CATEGORY = "llama-cpp-vlm"
    
    def main(self, preset):
        match preset:
            case "Qwen-Image [EN]":
                return (QWEN_IMAGE_EN,)
            case "Qwen-Image [ZH]":
                return (QWEN_IMAGE_ZH,)
            case "Qwen-Image 2512 [EN]":
                return (QWEN_IMAGE_2512_EN,)
            case "Qwen-Image 2512 [ZH]":
                return (QWEN_IMAGE_2512_ZH,)
            case "Qwen-Image-Edit":
                return (QWEN_IMAGE_EDIT,)
            case "Qwen-Image-Edit 2509":
                return (QWEN_IMAGE_EDIT_2509,)
            case "Qwen-Image-Edit 2511":
                return (QWEN_IMAGE_EDIT_2511,)
            case "Z-Image Turbo":
                return (ZIMAGE_TURBO,)
            case "Flux.2 T2I":
                return (FLUX2_T2I,)
            case "Flux.2 I2I":
                return (FLUX2_I2I,)
            case "Wan T2V [EN]":
                return (WAN_T2V_EN,)
            case "Wan T2V [ZH]":
                return (WAN_T2V_ZH,)
            case "Wan I2V [EN]":
                return (WAN_I2V_EN,)
            case "Wan I2V [ZH]":
                return (WAN_I2V_ZH,)
            case "Wan I2V Full-Auto [EN]":
                return (WAN_I2V_EMPTY_EN,)
            case "Wan I2V Full-Auto [ZH]":
                return (WAN_I2V_EMPTY_ZH,)
            case "Wan FLF2V [EN]":
                return (WAN_FLF2V_EN,)
            case "Wan FLF2V [ZH]":
                return (WAN_FLF2V_ZH,)
            case _:
                raise ValueError(f'Unknow preset: "{preset}"')
        
NODE_CLASS_MAPPINGS = {
    "llama_cpp_model_loader": llama_cpp_model_loader,
    "llama_cpp_instruct_adv": llama_cpp_instruct_adv,
    "llama_cpp_parameters": llama_cpp_parameters,
    "llama_cpp_unload_model": llama_cpp_unload_model,
    "llama_cpp_clean_states": llama_cpp_clean_states,
    "parse_json_node": parse_json_node,
    "json_to_bbox": json_to_bbox,
    "bbox_to_segs": bbox_to_segs,
    "bbox_to_mask": bbox_to_mask,
    "bboxes_to_bbox": bboxes_to_bbox,
    "remove_code_block": remove_code_block,
    "PromptEnhancerPreset": PromptEnhancerPreset,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "llama_cpp_model_loader": "Llama-cpp Model Loader",
    "llama_cpp_instruct_adv": "Llama-cpp Instruct",
    "llama_cpp_parameters": "Llama-cpp Parameters",
    "llama_cpp_unload_model": "Llama-cpp Unload Model",
    "llama_cpp_clean_states": "Llama-cpp Clean States",
    "parse_json_node": "Parse JSON",
    "json_to_bbox": "JSON to BBoxes",
    "bbox_to_segs": "BBoxes to SEGS",
    "bbox_to_mask": "BBoxes to MASK",
    "bboxes_to_bbox": "BBoxes to BBox",
    "remove_code_block": "Unpack Code Block",
    "PromptEnhancerPreset": "Prompt Enhancer Preset",
}

"""ComfyUI model lookup shared by the selectors and llama.cpp loader."""
import os
from pathlib import Path, PureWindowsPath

import folder_paths


LLM_EXTENSIONS = {".ckpt", ".pt", ".bin", ".pth", ".safetensors", ".gguf"}
VISION_PREFIX = "clip_vision/"


def register_llm():
    # Keep existing roots in their original order, including is_default paths.
    folder_paths.add_model_folder_path("LLM", os.path.join(folder_paths.models_dir, "LLM"))
    roots, extensions = folder_paths.folder_names_and_paths["LLM"]
    # A plugin can share its extension set with other categories. Never change it in place.
    folder_paths.folder_names_and_paths["LLM"] = (roots, LLM_EXTENSIONS.union(extensions))
    getattr(folder_paths, "filename_list_cache", {}).pop("LLM", None)


def _vision_projector(name):
    return name.lower().endswith(".gguf") and "mmproj" in Path(name).name.lower()


def choices():
    files = folder_paths.get_filename_list("LLM")
    models = [f for f in files if "mmproj" not in f.lower()]
    projectors = [f for f in files if "mmproj" in f.lower()]
    # The standard vision filter omits GGUF. Do not widen it for other nodes.
    vision = set()
    if "clip_vision" in folder_paths.folder_names_and_paths:
        for root in folder_paths.get_folder_paths("clip_vision"):
            try:
                for path in Path(root).rglob("*"):
                    if _vision_projector(path.name) and path.is_file():
                        vision.add(VISION_PREFIX + path.relative_to(root).as_posix())
            except OSError:
                continue
    existing = {name.replace("\\", "/") for name in projectors}
    return models, ["None", *projectors, *sorted(vision - existing)]


def resolve(selection, *, projector=False):
    name = selection.replace("\\", "/")
    if not name or PureWindowsPath(name).anchor or ".." in name.split("/") or ":" in name:
        raise ValueError("Expected a relative model path inside a registered folder.")
    # A real LLM/clip_vision subdirectory must keep its historical precedence.
    path = folder_paths.get_full_path("LLM", name)
    if path is None and projector and name.startswith(VISION_PREFIX) and _vision_projector(name):
        path = folder_paths.get_full_path("clip_vision", name[len(VISION_PREFIX):])
    if path is None:
        raise FileNotFoundError(f"Model file not found in registered ComfyUI folders: {selection}")
    return path

"""Resolve loader choices without taking ownership of other plugins' directories."""
import os
from pathlib import Path, PureWindowsPath

import folder_paths


LLM_EXTENSIONS = {".ckpt", ".pt", ".bin", ".pth", ".safetensors", ".gguf"}
VISION_PREFIX = "clip_vision/"
_startup = {}


def _registered(key):
    return list(folder_paths.folder_names_and_paths.get(key, ([], set()))[0])


def _startup_roots():
    # A plugin imported *before* us may already have replaced these entries.
    # Read only ComfyUI's own startup files, never a workflow-supplied YAML.
    roots = {key: _registered(key) for key in ("LLM", "clip_vision")}
    if not getattr(folder_paths, "__file__", None):
        return roots
    import yaml
    from comfy.cli_args import args

    configs = [Path(folder_paths.__file__).resolve().with_name("extra_model_paths.yaml")]
    for group in getattr(args, "extra_model_paths_config", None) or ():
        configs.extend(Path(name).absolute() for name in group)
    for config in configs:
        try:
            data = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, yaml.YAMLError):
            continue
        for block in data.values() if isinstance(data, dict) else ():
            if not isinstance(block, dict):
                continue
            base = block.get("base_path") or ""
            if not isinstance(base, str):
                continue
            base = config.parent / os.path.expandvars(os.path.expanduser(base))
            for key, paths in roots.items():
                entries = block.get(key)
                if not isinstance(entries, str):
                    continue
                for value in entries.splitlines():
                    if value.strip():
                        path = os.path.normpath(base / value)
                        if path not in paths:
                            paths.insert(0 if block.get("is_default") else len(paths), path)
    return roots


def register_llm():
    folder_paths.add_model_folder_path("LLM", os.path.join(folder_paths.models_dir, "LLM"))
    roots, extensions = folder_paths.folder_names_and_paths["LLM"]
    folder_paths.folder_names_and_paths["LLM"] = (roots, LLM_EXTENSIONS.union(extensions))
    getattr(folder_paths, "filename_list_cache", {}).pop("LLM", None)
    _startup.update(_startup_roots())


def _roots(key):
    # Always prefer the live registry. Lost startup paths are local fallbacks,
    # not a reason to rewrite shared ComfyUI state on every dropdown refresh.
    return list(dict.fromkeys([*_registered(key), *_startup.get(key, ())]))


def _is_projector(name):
    return "mmproj" in PureWindowsPath(name).name.casefold()


def _gguf_files(root, *, include_legacy=False):
    for directory, _, files in os.walk(root):
        for name in files:
            if name.casefold().endswith(".gguf") or (
                    include_legacy and Path(name).suffix.casefold() in LLM_EXTENSIONS):
                path = Path(directory) / name
                if path.is_file():
                    yield str(path.relative_to(root))


def _is_loadable(name):
    # Filename caches may still refer to a removed mount or deleted file.
    try:
        path = _find("LLM", name)
        if not path:
            return False
        if name.casefold().endswith(".gguf"):
            return True
        if Path(name).suffix.casefold() in LLM_EXTENSIONS:
            with open(path, "rb") as stream:
                return stream.read(4) == b"GGUF"
    except OSError:
        pass
    return False


def choices():
    registry = folder_paths.folder_names_and_paths
    files, covered = set(), []
    if "LLM" in registry:
        try:
            files.update(folder_paths.get_filename_list("LLM"))
            if LLM_EXTENSIONS.issubset(registry["LLM"][1]):
                covered = _registered("LLM")
        except OSError:
            # A cached directory may disappear between refreshes.
            # Fall back to reachable roots without resetting the shared cache.
            files.clear()
    for root in _roots("LLM"):
        if root not in covered:
            files.update(_gguf_files(root, include_legacy=True))
    files = {f for f in files if _is_loadable(f)}
    models = sorted(f for f in files if not _is_projector(f))
    projectors = sorted(f for f in files if _is_projector(f))
    vision = {VISION_PREFIX + Path(f).as_posix() for root in _roots("clip_vision")
              for f in _gguf_files(root) if _is_projector(f)}
    existing = {name.replace("\\", "/") for name in projectors}
    return models, ["None", *projectors, *sorted(vision - existing)]


def _find(key, name):
    if key in folder_paths.folder_names_and_paths:
        live = folder_paths.get_full_path(key, name)
        if live:
            return live
    if name.casefold().endswith(".gguf") or (
            key == "LLM" and Path(name).suffix.casefold() in LLM_EXTENSIONS):
        for root in _roots(key):
            path = Path(root) / name
            if path.is_file():
                return str(path)
    return None


def resolve(selection, *, projector=False):
    if not isinstance(selection, str) or not selection.strip():
        raise ValueError("Select a GGUF model or a matching projector from the registered folders.")
    name = selection.replace("\\", "/")
    if (PureWindowsPath(name).anchor or ":" in name or "\x00" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("Expected a relative model path inside a registered folder.")
    path = _find("LLM", name)
    if (path is None and projector and name.startswith(VISION_PREFIX)
            and name.casefold().endswith(".gguf") and _is_projector(name)):
        path = _find("clip_vision", name[len(VISION_PREFIX):])
    if path is None:
        raise FileNotFoundError(f"Model file not found in registered ComfyUI folders: {selection}")
    return path


def projector_path(model_path, selection):
    if not selection or selection == "None":
        return None
    if selection != "AUTO":
        return resolve(selection, projector=True)
    folder = Path(model_path).parent
    matches = [p for p in folder.iterdir()
               if _is_projector(p.name) and p.suffix.casefold() == ".gguf" and p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"AUTO found {len(matches)} mmproj GGUF files beside the model. "
                         "Select the matching mmproj manually, or None for text only.")
    return str(matches[0])

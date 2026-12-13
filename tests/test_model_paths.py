"""Run with python -m unittest discover -s tests; no GPU or model downloads."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class ModelPathsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.external = self.root / "external"
        self.default = self.root / "LLM"
        self.vision = self.root / "vision"
        for directory in (self.default, self.external, self.vision):
            directory.mkdir()
        self.shared = {".other"}
        self.registry = {"LLM": ([str(self.external)], self.shared),
                         "clip_vision": ([str(self.vision)], self.shared)}

        def add(key, value):
            roots = self.registry.setdefault(key, ([], set()))[0]
            if value not in roots:
                roots.append(value)

        def full_path(key, name):
            for root in self.registry[key][0]:
                if (Path(root) / name).is_file():
                    return str(Path(root) / name)
            return None

        def files(key):
            return sorted({str(p.relative_to(root)) for root in self.registry[key][0]
                           for p in Path(root).rglob("*") if p.suffix in self.registry[key][1]})

        self.fp = SimpleNamespace(models_dir=str(self.root), folder_names_and_paths=self.registry,
                                  add_model_folder_path=add, get_full_path=full_path, get_filename_list=files,
                                  get_folder_paths=lambda key: self.registry[key][0], filename_list_cache={"LLM": []})
        spec = importlib.util.spec_from_file_location("model_paths", Path(__file__).resolve().parents[1]
                                                      / "support" / "model_paths.py")
        self.paths = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"folder_paths": self.fp}):
            spec.loader.exec_module(self.paths)

    def test_register_preserves_other_roots_priority_extensions_and_cache(self):
        self.paths.register_llm()
        self.paths.register_llm()
        self.assertEqual(self.registry["LLM"][0], [str(self.external), str(self.default)])
        self.assertTrue({".other", ".gguf"} <= self.registry["LLM"][1])
        self.assertEqual(self.shared, {".other"})
        self.assertNotIn("LLM", self.fp.filename_list_cache)

    def test_clean_install_and_list_extensions(self):
        self.registry.clear()
        self.paths.register_llm()
        self.assertEqual(self.registry["LLM"][0], [str(self.default)])
        self.registry["LLM"] = ([str(self.default)], [".custom"])
        self.paths.register_llm()
        self.assertIn(".custom", self.registry["LLM"][1])
        (self.default / "local.gguf").touch()
        self.assertEqual(self.paths.choices(), (["local.gguf"], ["None"]))

    def test_external_model_and_projector_use_same_priority_as_selector(self):
        self.paths.register_llm()
        for root in (self.external, self.default):
            (root / "sub").mkdir()
            (root / "sub/model.gguf").touch()
            (root / "sub/mmproj-model.gguf").touch()
        models, projectors = self.paths.choices()
        self.assertEqual(len(models), 1)
        self.assertEqual(Path(self.paths.resolve(models[0])), self.external / "sub/model.gguf")
        self.assertEqual(Path(self.paths.resolve(projectors[1], projector=True)),
                         self.external / "sub/mmproj-model.gguf")

    def test_only_mmproj_gguf_from_vision_and_legacy_llm_name_wins(self):
        self.paths.register_llm()
        for name in ("mmproj-v.GGUF", "mmproj.bin", "main.gguf", "clip.safetensors"):
            (self.vision / name).touch()
        key = "clip_vision/mmproj-v.GGUF"
        self.assertEqual(self.paths.choices(), ([], ["None", key]))
        self.assertEqual(Path(self.paths.resolve(key, projector=True)), self.vision / "mmproj-v.GGUF")
        with self.assertRaises(FileNotFoundError):
            self.paths.resolve(key)
        (self.default / "clip_vision").mkdir()
        (self.default / key).touch()
        self.assertEqual(len(self.paths.choices()[1]), 2)
        self.assertEqual(Path(self.paths.resolve(key, projector=True)), self.default / key)

    def test_invalid_or_missing_selection(self):
        for bad in ("../escape.gguf", "/abs.gguf", "C:/drive.gguf", "C:rel.gguf", "clip_vision/../a.gguf"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                self.paths.resolve(bad, projector=True)
        with self.assertRaises(FileNotFoundError):
            self.paths.resolve("missing.gguf")

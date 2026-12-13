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

    def test_late_registry_reset_preserves_selector_and_resolver(self):
        (self.external / "x.gguf").touch()
        (self.external / "mmproj-x.gguf").touch()
        (self.vision / "mmproj-y.gguf").touch()
        self.paths.register_llm()
        self.registry["LLM"] = ([str(self.default)], {".gguf"})
        del self.registry["clip_vision"]
        self.assertEqual(self.paths.choices(), (["x.gguf"], ["None", "mmproj-x.gguf", "clip_vision/mmproj-y.gguf"]))
        self.assertEqual(Path(self.paths.resolve("x.gguf")), self.external / "x.gguf")
        self.assertEqual(Path(self.paths.resolve("clip_vision/mmproj-y.gguf", projector=True)),
                         self.vision / "mmproj-y.gguf")
        self.assertEqual(self.registry["LLM"][0], [str(self.default)])
        self.assertNotIn("clip_vision", self.registry)
        (self.default / "x.gguf").touch()
        self.assertEqual(Path(self.paths.resolve("x.gguf")), self.default / "x.gguf")

    def test_previous_override_recovers_yaml_and_command_line_roots(self):
        self.fp.__file__ = str(self.root / "folder_paths.py")
        self.registry.clear()
        (self.external / "x.gguf").touch()
        (self.vision / "mmproj-test.gguf").touch()
        (self.root / "extra_model_paths.yaml").write_text("a:\n  base_path: .\n  LLM: |\n    external\n")
        cli = self.root / "cli.yaml"
        cli.write_text("b:\n  clip_vision: vision\n")
        args = SimpleNamespace(extra_model_paths_config=[[str(cli)]])
        with patch.dict(sys.modules, {"comfy": SimpleNamespace(), "comfy.cli_args": SimpleNamespace(args=args)}):
            self.paths.register_llm()
        self.assertEqual(self.paths.choices(), (["x.gguf"], ["None", "clip_vision/mmproj-test.gguf"]))
        self.assertEqual(Path(self.paths.resolve("x.gguf")), self.external / "x.gguf")

    def test_auto_never_guesses_and_classifies_by_basename(self):
        self.paths.register_llm()
        folder = self.default / "with-mmproj"
        folder.mkdir()
        model = folder / "x.gguf"
        model.touch()
        self.assertIsNone(self.paths.projector_path(model, "None"))
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.paths.projector_path(model, "AUTO")
        (folder / "mmproj-v.gguf").touch()
        self.assertEqual(Path(self.paths.projector_path(model, "AUTO")), folder / "mmproj-v.gguf")
        self.assertIn(str(model.relative_to(self.default)), self.paths.choices()[0])
        (folder / "mmproj-other.GGUF").touch()
        with self.assertRaisesRegex(ValueError, "found 2"):
            self.paths.projector_path(model, "AUTO")

    def test_missing_registry_key_keeps_loaded_roots(self):
        self.paths.register_llm()
        (self.default / "q.gguf").touch()
        del self.registry["LLM"]
        self.assertEqual(self.paths.choices(), (["q.gguf"], ["None"]))
        self.assertEqual(Path(self.paths.resolve("q.gguf")), self.default / "q.gguf")

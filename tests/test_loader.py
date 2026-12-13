"""Exercise the actual Loader/Instruct code without a server, GPU or weights."""
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


class LoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for f in ["one.gguf", "two.gguf", "mmproj-one.gguf"]:
            (self.root / f).touch()
        fp = SimpleNamespace(
            models_dir=temp.name, folder_names_and_paths={"LLM": ([temp.name], {".gguf"})},
            add_model_folder_path=lambda *_: None,
            get_filename_list=lambda _: sorted(p.name for p in self.root.iterdir()),
            get_full_path=lambda _, name: str(self.root / name) if (self.root / name).is_file() else None,
        )
        mm = MagicMock()
        mm.processing_interrupted.return_value = False
        self.backend = MagicMock()
        self.backend.__version__ = "0.4.10"
        modules = {
            "torch": MagicMock(), "scipy.ndimage": MagicMock(), "numpy": MagicMock(),
            "PIL": MagicMock(),
            "folder_paths": fp, "llama_cpp": self.backend,
            "llama_cpp.llama_chat_format": MagicMock(),
            "comfy": SimpleNamespace(model_management=mm, utils=MagicMock()),
            "comfy.model_management": mm, "comfy.utils": MagicMock(),
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location(
            "loader_under_test", Path(__file__).resolve().parents[1] / "__init__.py")
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = pkg
        spec.loader.exec_module(pkg)
        self.node = pkg.nodes
        self.storage = self.node.LLAMA_CPP_STORAGE
        self.loader = self.node.llama_cpp_model_loader()
        self.load = lambda name: self.loader.loadmodel(name, "None", "None", 4096, -1, 0, 0)[0]

    def test_widget_order_and_defaults(self):
        spec = self.loader.INPUT_TYPES()["required"]
        self.assertEqual(list(spec), ["model", "mmproj", "chat_handler", "n_ctx", "vram_limit",
                                      "image_min_tokens", "image_max_tokens"])
        self.assertIn("Qwen4", spec["chat_handler"][0])
        self.assertIn("AUTO", spec["mmproj"][0])
        for field in ("mmproj", "chat_handler"):
            self.assertEqual(spec[field][1]["default"], "None")

    def test_native_auto_cpu_and_architecture_guard(self):
        seen = {}
        def backend(path, *, mmproj_path=None, chat_handler_kwargs=None, **options):
            seen.update(options, projector=mmproj_path, vision=chat_handler_kwargs)
            instance = MagicMock()
            instance.metadata = {"general.architecture": "qwen4exp", "tokenizer.chat_template": "template"}
            return instance
        with patch.object(self.node, "Llama", backend):
            self.loader.loadmodel("one.gguf", "AUTO", "Qwen4", 4096, 0, 0, 256)
            self.assertEqual(seen["projector"], str(self.root / "mmproj-one.gguf"))
            self.assertFalse(seen["vision"]["use_gpu"])
            self.assertFalse(seen["vision"]["extra_template_arguments"]["enable_thinking"])
            self.assertEqual(seen["n_gpu_layers"], 0)
            self.assertEqual(seen["vision"]["image_max_tokens"], 256)
            self.assertNotIn("image_min_tokens", seen["vision"])
        self.backend.__version__ = "0.3.30"
        with self.assertRaisesRegex(RuntimeError, "qwen4exp"):
            self.loader.loadmodel("two.gguf", "None", "Qwen4", 4096, 0, 0, 0)
        self.assertIsNone(self.storage.llm)
        self.backend.__version__ = "0.4.10"
        bad = MagicMock(metadata={"general.architecture": "other"})
        def wrong(path, *, mmproj_path=None, chat_handler_kwargs=None, **options):
            return bad
        with patch.object(self.node, "Llama", wrong), self.assertRaisesRegex(ValueError, "qwen4exp"):
            self.loader.loadmodel("two.gguf", "None", "Qwen4", 4096, 0, 0, 0)
        bad.close.assert_called_once()

    def test_switch_back_to_cached_loader_and_replace_file(self):
        first = self.load("one.gguf")
        self.load("two.gguf")
        self.storage.ensure_model(first)
        self.assertEqual(self.node.Llama.call_count, 3)
        self.assertEqual(self.node.Llama.call_args.args[0], str(self.root / "one.gguf"))
        self.storage.ensure_model(first)
        self.assertEqual(self.node.Llama.call_count, 3)
        (self.root / "one.gguf").write_bytes(b"updated")
        self.storage.ensure_model(first)
        self.assertEqual(self.node.Llama.call_count, 4)

    def test_instruct_reloads_cached_config_and_keeps_system_and_other_states(self):
        config = self.load("one.gguf")
        self.load("two.gguf")
        llm = self.node.Llama.return_value
        llm.create_chat_completion.return_value = {"choices": [{"message": {"content": "OK"}}]}
        opts = {"presence_penalty": 0.25}
        def run(uid, system, save):
            self.node.llama_cpp_instruct_adv().process(
                config, self.node.preset_tags[0], "user", system, "images", 4, 256,
                1, False, save, uid, parameters=opts)
        run("1", "first", True)
        self.assertEqual(self.storage.current_config["model"], "one.gguf")
        run("2", "other", True)
        run("2", "new", True)
        self.assertIn("1", self.storage.messages)
        run("1", "first", False)
        messages = llm.create_chat_completion.call_args.kwargs["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], "first")
        self.assertEqual(opts, {"presence_penalty": 0.25})

    def test_gguf_without_layer_count(self):
        from loader_under_test.support.gguf_layers import get_layer_count
        model = self.root / "one.gguf"
        model.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
        self.assertIsNone(get_layer_count(model))

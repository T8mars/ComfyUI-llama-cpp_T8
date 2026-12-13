"""Workflow lifetime, legacy paths and mixed backend regressions, no weights needed."""
import importlib.util
import inspect
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import test_model_paths
import test_workflows


class SessionCases(unittest.TestCase):
    setUp = test_workflows.WorkflowTests.setUp
    tensor_setup = test_workflows.WorkflowTests.tensor_setup
    ask = test_workflows.WorkflowTests.ask

    @staticmethod
    def metadata(method, workflow):
        if "extra_pnginfo" not in inspect.signature(method).parameters:
            return {}
        return {"extra_pnginfo": {"workflow": {"id": workflow}}}

    def turn(self, workflow, text, uid="7", session=-1, system="s", save=True, offload=False):
        fn = self.inst.process
        result = fn(self.load("one.gguf"), self.node.preset_tags[0], text, system, "images",
                    3, 256, 0, offload, save, uid, parameters={"state_uid": session},
                    **self.metadata(fn, workflow))
        self.assertIs(type(result[2]), int)
        return [turn["content"] for turn in self.reply.call_args.kwargs["messages"]
                if turn["role"] == "user"]

    def clear(self, workflow, uid):
        fn = self.node.llama_cpp_clean_states().process
        return fn("ok", uid, **self.metadata(fn, workflow))

    def test_01_two_tabs_same_node_number(self):
        self.turn("A", "alpha")
        self.assertEqual(self.turn("B", "bravo"), ["bravo"])
        self.assertEqual(self.turn("A", "again"), ["alpha", "again"])

    def test_02_manual_id_shares_only_within_workflow(self):
        self.turn("A", "alpha", uid="1", session=0)
        self.assertEqual(self.turn("A", "here", uid="2", session=0), ["alpha", "here"])
        self.assertEqual(self.turn("B", "new", uid="1", session=0), ["new"])

    def test_03_clean_one_id_does_not_delete_other_tab(self):
        self.turn("A", "a")
        self.turn("B", "b")
        self.assertEqual(self.clear("A", 7), ("ok",))
        self.assertEqual(self.turn("B", "next"), ["b", "next"])
        self.assertEqual(self.turn("A", "new"), ["new"])

    def test_04_clean_all_is_local_to_canvas(self):
        self.turn("A", "a")
        self.turn("A", "another", uid="8")
        self.turn("B", "b")
        self.clear("A", -1)
        self.assertEqual(self.turn("A", "new", uid="8"), ["new"])
        self.assertEqual(self.turn("B", "next"), ["b", "next"])

    def test_05_metadata_free_client_cannot_join_canvas_history_by_node_number(self):
        self.turn("A", "canvas")
        self.assertEqual(self.turn(None, "legacy"), ["legacy"])
        self.assertEqual(self.turn(None, "again"), ["legacy", "again"])
        self.assertEqual(self.turn("A", "now"), ["canvas", "now"])

    def test_06_offload_and_stateless_request_preserve_saved_turns(self):
        self.turn("A", "first", offload=True)
        self.assertEqual(self.turn("A", "independent", save=False, system="temp"), ["independent"])
        self.assertEqual(self.turn("A", "next"), ["first", "next"])

    def test_07_system_change_resets_one_node_not_siblings(self):
        self.turn("A", "first")
        self.turn("A", "second", uid="8")
        self.assertEqual(self.turn("A", "new", system="fresh"), ["new"])
        self.assertEqual(self.turn("A", "next", uid="8"), ["second", "next"])

    def test_08_subgraph_state_id_can_be_entered_in_clean_and_parameters(self):
        uid = self.ask(self.load("one.gguf"), uid="25:19", save=True)[2]
        for node in (self.node.llama_cpp_parameters, self.node.llama_cpp_clean_states):
            bounds = node.INPUT_TYPES()["required"]["state_uid"][1]
            self.assertLessEqual(uid, bounds["max"])
        self.clear(None, uid)
        self.assertFalse(self.storage.messages)

    def test_09_interrupt_before_generation_no_call_and_no_turn(self):
        self.turn("A", "first")
        self.reply.reset_mock()
        self.node.mm.processing_interrupted.return_value = True
        self.node.mm.InterruptProcessingException = InterruptedError
        with self.assertRaises(InterruptedError):
            self.turn("A", "discard", offload=True)
        self.reply.assert_not_called()
        self.node.mm.processing_interrupted.return_value = False
        self.assertEqual(self.turn("A", "next"), ["first", "next"])

    def test_10_batch_backend_mutating_first_text_does_not_corrupt_next_image(self):
        cfg = self.tensor_setup()
        received = []
        def mutate(messages, **kwargs):
            content = messages[-1]["content"]
            received.append(content[0]["text"])
            content[0]["text"] = "backend rewrite"
            return {"choices": [{"message": {"content": "OK"}}]}
        self.reply.side_effect = mutate
        self.ask(cfg, text="original", images=self.node.torch.zeros(2, 4, 4, 3), mode="one by one")
        self.assertEqual(received, ["original", "original"])

    def test_11_last_image_failure_never_persists_partial_batch(self):
        cfg = self.tensor_setup()
        self.reply.side_effect = [self.reply.return_value, RuntimeError("second image")]
        with self.assertRaisesRegex(RuntimeError, "second image"):
            self.ask(cfg, save=True, offload=True,
                     images=self.node.torch.zeros(2, 4, 4, 3), mode="one by one")
        self.assertFalse(self.storage.messages)
        self.assertIsNone(self.storage.llm)

    def test_12_bad_dimensions_report_input_before_jpeg(self):
        cfg = self.tensor_setup()
        with self.assertRaisesRegex(ValueError, "IMAGE"):
            self.ask(cfg, images=[None])
        for shape in [(1, 0, 8, 3), (1, 5, 6, 5), (1, 3, 2)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "IMAGE"):
                self.ask(cfg, images=self.node.torch.zeros(shape))
        self.reply.assert_not_called()

    def test_13_visual_preview_does_not_change_global_random_seed(self):
        self.tensor_setup()
        image = self.node.torch.zeros(1, 80, 100, 3)
        doc = '[{"label":"cat","bbox_2d":[10,12,60,72]}]'
        state = random.getstate()
        try:
            preview = self.node.json_to_bbox().process
            first = preview([doc], ["simple"], [""], [image])[1][0]
            second = preview([doc], ["simple"], [""], [image])[1][0]
            self.assertTrue(self.node.torch.equal(first, second))
            self.assertTrue(state == random.getstate())
        finally:
            random.setstate(state)

    def load_partial_backend(self, missing):
        names = ["Llava15ChatHandler", "Llava16ChatHandler", "MoondreamChatHandler",
                 "NanoLlavaChatHandler", "Llama3VisionAlphaChatHandler", "MiniCPMv26ChatHandler",
                 "GLM46VChatHandler", "GLM41VChatHandler", "LFM2VLChatHandler",
                 "MiniCPMv45ChatHandler", "Qwen35ChatHandler"]
        mod = SimpleNamespace(**{name: MagicMock() for name in names if name not in missing})
        with patch.dict(sys.modules, {"llama_cpp.llama_chat_format": mod}):
            spec = importlib.util.spec_from_file_location("loader_under_test.partial", self.node.__file__)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.llama_cpp_model_loader.INPUT_TYPES()["required"]["chat_handler"][0]

    def test_14_partial_runtime_supports_independent_glm_handlers(self):
        options = self.load_partial_backend({"LFM2VLChatHandler"})
        self.assertIn("GLM-4.6V", options)
        self.assertIn("GLM-4.1V-Thinking", options)
        self.assertNotIn("LFM2-VL", options)

    def test_15_missing_optional_legacy_class_does_not_disable_all_nodes(self):
        options = self.load_partial_backend({"MoondreamChatHandler"})
        self.assertNotIn("Moondream2", options)
        self.assertIn("Qwen4", options)
        self.assertIn("Qwen3.5", options)

    def test_16_do_not_offer_missing_minicpm45_handler(self):
        options = self.load_partial_backend({"MiniCPMv45ChatHandler"})
        self.assertIn("MiniCPM-v2.6", options)
        self.assertNotIn("MiniCPM-v4.5", options)
        self.assertNotIn("MiniCPM-v4.5-Thinking", options)


class CatalogCases(unittest.TestCase):
    setUp = test_model_paths.ModelPathsTests.setUp

    def test_17_registry_reset_keeps_renamed_gguf_file(self):
        self.paths.register_llm()
        (self.external / "old.bin").write_bytes(b"GGUF")
        (self.external / "other.bin").write_bytes(b"not gguf")
        self.assertEqual(self.paths.choices()[0], ["old.bin"])
        # An extension-only reset can also hide legacy GGUFs in live roots.
        self.registry["LLM"] = ([str(self.external), str(self.default)], {".gguf"})
        self.assertEqual(self.paths.choices()[0], ["old.bin"])
        self.registry["LLM"] = ([str(self.default)], {".gguf"})
        self.assertEqual(self.paths.choices()[0], ["old.bin"])
        self.assertEqual(self.paths.resolve("old.bin"), str(self.external / "old.bin"))

    def test_18_ignore_disappeared_dropdown_entries(self):
        self.paths.register_llm()
        (self.default / "live.gguf").touch()
        stale = ["gone.gguf", "mmproj-stale.gguf", "live.gguf"]
        with patch.object(self.fp, "get_filename_list", return_value=stale):
            self.assertEqual(self.paths.choices(), (["live.gguf"], ["None"]))

    def test_19_auto_selects_sibling_even_when_registry_prefers_another_projector(self):
        self.paths.register_llm()
        for folder in (self.default, self.external):
            (folder / "mmproj-other.gguf").touch()
        (self.default / "local.gguf").touch()
        choice = self.paths.resolve("local.gguf")
        self.assertEqual(Path(self.paths.projector_path(choice, "AUTO")), self.default / "mmproj-other.gguf")

    def test_20_missing_or_invalid_model_selector_is_actionable(self):
        self.paths.register_llm()
        for invalid in (None, "", 0, [], "   "):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "model|GGUF"):
                self.paths.resolve(invalid)

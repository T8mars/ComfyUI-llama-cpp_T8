"""Second round: release regressions not covered by the original workflow tests."""
import json
import math
import os
import struct
import unittest
from unittest.mock import patch

import test_model_paths
import test_workflows


class ModelEdges(unittest.TestCase):
    setUp = test_model_paths.ModelPathsTests.setUp

    def test_01_mixed_library_hides_non_gguf_without_rewriting_shared_registry(self):
        self.paths.register_llm()
        for name in ("weights.ckpt", "adapter.safetensors", "mmproj-fake.pt", "a.gguf", "mmproj-a.gguf"):
            (self.external / name).touch()
        (self.external / "old.bin").write_bytes(b"GGUF")
        self.assertEqual(self.paths.choices(), (["a.gguf", "old.bin"], ["None", "mmproj-a.gguf"]))
        self.assertIn(".safetensors", self.registry["LLM"][1])

    def test_02_fallback_when_cached_folder_was_removed(self):
        self.paths.register_llm()
        (self.default / "model.GGUF").touch()
        (self.external / "mmproj-x.gguf").touch()
        with patch.object(self.fp, "get_filename_list", side_effect=FileNotFoundError("lost mount")):
            self.assertEqual(self.paths.choices(), (["model.GGUF"], ["None", "mmproj-x.gguf"]))

    def test_03_malformed_projector_subpaths_rejected(self):
        for name in ("clip_vision//mmproj-x.gguf", "clip_vision/./mmproj-x.gguf", "sub//model.gguf"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.paths.resolve(name, projector=True)

    def test_04_projector_selection_after_late_mount_and_root_removal(self):
        self.paths.register_llm()
        other = self.root / "new"
        other.mkdir()
        self.registry["LLM"][0].insert(0, str(other))
        for directory in (self.default, other):
            (directory / "main.gguf").touch()
            (directory / "mmproj-x.gguf").touch()
        for expected in (other, self.default):
            path = self.paths.resolve("main.gguf")
            self.assertEqual(self.paths.projector_path(path, "AUTO"), str(expected / "mmproj-x.gguf"))
            self.registry["LLM"][0].remove(str(expected))


class RuntimeEdges(unittest.TestCase):
    setUp = test_workflows.WorkflowTests.setUp
    ask = test_workflows.WorkflowTests.ask
    tensor_setup = test_workflows.WorkflowTests.tensor_setup

    def test_05_layer_scan_skips_opaque_token_bytes(self):
        from loader_under_test.support.gguf_layers import get_layer_count
        def string(b):
            return struct.pack("<Q", len(b)) + b
        path = self.root / "model.gguf"
        path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) +
                         string(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) +
                         string(b"\xff") + string(b"a") +
                         string(b"qwen4exp.block_count") + struct.pack("<II", 4, 48))
        self.assertEqual(get_layer_count(path), 48)

    def test_06_truncated_gguf_preserves_current_model_and_history(self):
        config = self.load("one.gguf")
        self.ask(config, save=True)
        (self.root / "two.gguf").write_bytes(b"GGUF\x03")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            self.loader.loadmodel("two.gguf", "None", "None", 4096, 2, 0, 0)
        self.assertEqual(self.storage.current_config, config)
        self.assertIn("first", str(self.storage.messages["17"]))
        self.llm.close.assert_not_called()

    def test_07_replaced_file_with_same_size_and_mtime_invalidates_cache(self):
        file = self.root / "one.gguf"
        file.write_bytes(b"A")
        old = file.stat()
        key = self.loader.IS_CHANGED(model="one.gguf", mmproj="None")
        new = self.root / "next.gguf"
        new.write_bytes(b"B")
        os.utime(new, ns=(old.st_atime_ns, old.st_mtime_ns))
        os.replace(new, file)
        self.assertNotEqual(key, self.loader.IS_CHANGED(model="one.gguf", mmproj="None"))

    def test_08_expand_preset_preserves_task_and_literal_prompt(self):
        prompt = "red bicycle @pier #3"
        self.inst.process(self.load("one.gguf"), "Creative - Refine & Expand Prompt",
                          prompt, "s", "images", 2, 128, 9, False, False, "3")
        content = self.reply.call_args.kwargs["messages"][-1]["content"]
        self.assertIn("Refine and enhance", content)
        self.assertEqual(content.count(prompt), 1)

    def test_09_text_only_video_prompt_has_no_invented_frame_instruction(self):
        self.ask(self.load("one.gguf"), text="make a short film", system="only English", mode="video")
        self.assertEqual(self.reply.call_args.kwargs["messages"][0]["content"], "only English")

    def test_10_cancel_after_backend_does_not_commit_partial_turn(self):
        cfg = self.load("one.gguf")
        self.ask(cfg, save=True)
        def cancel(**kwargs):
            self.node.mm.processing_interrupted.return_value = True
            return {"choices": [{"message": {"content": "incomplete"}}]}
        self.reply.side_effect = cancel
        self.node.mm.InterruptProcessingException = InterruptedError
        with self.assertRaises(InterruptedError):
            self.ask(cfg, save=True, offload=True, text="cancelled")
        self.assertNotIn("cancelled", str(self.storage.messages["17"]))
        self.assertIsNone(self.storage.llm)

    def test_11_backend_cannot_mutate_saved_turns_on_failure(self):
        cfg = self.load("one.gguf")
        self.ask(cfg, save=True)
        def error(messages, **kwargs):
            messages[0]["content"] = "wrong"
            raise RuntimeError("failed")
        self.reply.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.ask(cfg, save=True, text="retry")
        self.assertEqual(self.storage.messages["17"][0]["content"], "s")

    def test_12_empty_after_prefix_cleanup_is_not_a_valid_reply(self):
        self.reply.return_value = {"choices": [{"message": {"content": ": \n "}}]}
        with self.assertRaisesRegex(RuntimeError, "content"):
            self.ask(self.load("one.gguf"), save=True)
        self.assertNotIn("17", self.storage.messages)

    def test_13_parse_json_string_output_can_feed_next_json_node(self):
        parse = self.node.parse_json_node().process
        box = [{"bbox_2d": [1, 2, 3, 4], "label": "测试"}]
        result = parse(json.dumps({"boxes": box}), "boxes")
        self.assertEqual(json.loads(result[1]), box)
        self.assertEqual(self.node.json_to_bbox().process([result[1]], ["simple"], [""])[0],
                         [[(1, 2, 3, 4)]])

    def test_14_bom_crlf_and_nested_json_string(self):
        value = '\ufeff```JSON\r\n{"box":"{\\"scores\\":[5,6]}"}\r\n```'
        self.assertEqual(self.node.parse_json_node().process(value, "box.scores.1")[2], 6)

    def test_15_numeric_ports_never_send_nonfinite_values(self):
        parse = self.node.parse_json_node().process
        for text in ("NaN", "Infinity", "-Infinity", "1e999"):
            result = parse(json.dumps({"x": text}), "x")
            self.assertTrue(math.isfinite(result[3]))
            self.assertEqual(result[1], text)
        with self.assertRaises(ValueError):
            parse('{"x":NaN}', "x")

    def test_16_invalid_box_coordinates_report_index_before_drawing(self):
        process = self.node.json_to_bbox().process
        for coord in (None, True, "invalid", {}):
            with self.subTest(coord=coord), self.assertRaisesRegex(ValueError, "bbox_2d"):
                process([json.dumps([{"bbox_2d": [0, coord, 8, 9]}])], ["simple"], [""])

    def test_17_linked_labels_and_modes_follow_each_frame(self):
        self.tensor_setup()
        data = json.dumps([{"label": "car", "bbox_2d": [1, 2, 3, 4]},
                           {"label": "bus", "bbox_2d": [100, 200, 500, 600]}])
        boxes, _ = self.node.json_to_bbox().process([data, data], ["simple", "Qwen3-VL"],
                                                   ["car", "bus"], [self.node.torch.zeros(2, 50, 80, 3)])
        self.assertEqual(boxes, [[(1, 2, 3, 4)], [(8, 10, 40, 30)]])

    def test_18_pair_bbox_list_with_preview_frames_not_repeated_first_frame(self):
        self.tensor_setup()
        image = self.node.torch.zeros(2, 64, 64, 3)
        image[1, :, :, 1] = 1
        doc = '[{"bbox_2d":[5,5,56,56]}]'
        boxes, frames = self.node.json_to_bbox().process([doc, doc], ["simple"], [""], [image])
        self.assertEqual(len(boxes), len(frames))
        self.assertEqual([int(frame.shape[0]) for frame in frames], [1, 1])
        segs = [self.node.bbox_to_segs().process(b, f, 0, 0)[0] for b, f in zip(boxes, frames)]
        self.assertEqual([float(seg[1][0].cropped_image[0, 30, 30, 1]) for seg in segs], [0., 1.])

    def test_19_fractional_region_not_lost_to_integer_truncation(self):
        self.tensor_setup()
        image = self.node.torch.ones(1, 32, 32, 3)
        boxes = [(3.1, 4.2, 3.9, 4.8)]
        mask, = self.node.bbox_to_mask().process(boxes, image, 0, 0)
        self.assertEqual(mask.sum().item(), 1)
        self.assertEqual(mask[0, 4, 3].item(), 1)
        self.assertEqual(self.node.bbox_to_mask().process([(3.9, 4.2, 3.1, 4.8)], image, 0, 0)[0].sum().item(), 0)

    def test_20_empty_frame_batch_and_count_mismatch(self):
        self.tensor_setup()
        process = self.node.json_to_bbox().process
        with self.assertRaisesRegex(ValueError, "empty|no frames"):
            process(["[]"], ["simple"], [""], [self.node.torch.zeros(0, 16, 16, 3)])
        with self.assertRaisesRegex(ValueError, "one JSON"):
            process(["[]"], ["simple"], [""], [self.node.torch.zeros(2, 16, 16, 3)])

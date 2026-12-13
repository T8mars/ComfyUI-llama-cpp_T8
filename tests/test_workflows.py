"""Twenty regression scenarios. Tensor cases use the ComfyUI Python when installed."""
import base64
import io
import json
import math
import sys
from pathlib import Path
import unittest

import test_loader

try:
    import numpy
    import torch
    import PIL
    import scipy.ndimage
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter
    Image.preinit()  # Load JPEG support before the dependency-free fixture patches sys.modules.
except ImportError:
    torch = None


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        test_loader.LoaderTests.setUp(self)
        self.inst = self.node.llama_cpp_instruct_adv()
        self.llm = self.node.Llama.return_value
        self.reply = self.llm.create_chat_completion
        self.reply.return_value = {"choices": [{"message": {"content": "OK"}}]}

    def ask(self, config, *, save=False, offload=False, uid="17", system="s", text="first",
            params=None, images=None, mode="images", frames=4):
        return self.inst.process(config, self.node.preset_tags[0], text, system, mode, frames,
                                 128, 1, offload, save, uid, parameters=params, images=images)

    def test_01_legacy_workflow_and_presets(self):
        root = Path(self.node.__file__).parent
        doc = json.loads((root / "workflows/gemma4.json").read_text(encoding="utf-8-sig"))
        saved = {n["type"]: n.get("widgets_values") for n in doc["nodes"]}
        self.assertEqual(saved["llama_cpp_model_loader"][2:], ["Gemma4", 8192, -1, 0, 0])
        self.assertEqual(len(saved["llama_cpp_model_loader"]), len(self.loader.INPUT_TYPES()["required"]))
        self.assertEqual(len(saved["llama_cpp_parameters"]),
                         len(self.node.llama_cpp_parameters.INPUT_TYPES()["required"]))
        presets = self.node.PromptEnhancerPreset()
        for name in presets.INPUT_TYPES()["required"]["preset"][0]:
            self.assertTrue(presets.main(name)[0].strip(), name)

    def test_02_cache_invalidates_on_model_and_auto_projector_replacement(self):
        args = dict(model="one.gguf", mmproj="AUTO", chat_handler="Qwen4", n_ctx=4096,
                    vram_limit=0, image_min_tokens=0, image_max_tokens=0)
        key = self.loader.IS_CHANGED(**args)
        self.assertEqual(key, self.loader.IS_CHANGED(**args))
        (self.root / "one.gguf").write_bytes(b"new")
        second = self.loader.IS_CHANGED(**args)
        self.assertNotEqual(key, second)
        (self.root / "mmproj-one.gguf").write_bytes(b"updated")
        self.assertNotEqual(second, self.loader.IS_CHANGED(**args))
        args["model"] = None
        self.assertTrue(math.isnan(self.loader.IS_CHANGED(**args)))

    def test_03_inverted_token_limits_rejected_before_unload(self):
        config = self.load("one.gguf")
        with self.assertRaisesRegex(ValueError, "image_min_tokens"):
            self.loader.loadmodel("two.gguf", "AUTO", "Gemma4", 4096, -1, 512, 128)
        self.assertEqual(self.storage.current_config, config)
        self.llm.close.assert_not_called()
        self.node.Llama.side_effect = RuntimeError("load failed")
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            self.loader.loadmodel("two.gguf", "AUTO", "Gemma4", 4096, -1, 0, 128)
        self.node.Gemma4ChatHandler.return_value.close.assert_called_once()
        self.assertIsNone(self.storage.llm)

    def test_04_vision_handler_selection_and_thinking(self):
        fmt = self.node.MiniCPMv45ChatHandler
        self.loader.loadmodel("one.gguf", "AUTO", "MiniCPM-v4.5", 4096, -1, 0, 0)
        self.assertFalse(fmt.call_args.kwargs["enable_thinking"])
        self.loader.loadmodel("one.gguf", "AUTO", "Qwen3.5-Thinking", 4096, -1, 0, 0)
        self.assertTrue(self.node.Qwen35ChatHandler.call_args.kwargs["enable_thinking"])

    def test_05_uid_type_and_clean_isolation(self):
        config = self.load("one.gguf")
        uid = self.ask(config, save=True)[2]
        self.assertIs(type(uid), int)
        self.assertEqual(uid, 17)
        other = self.ask(config, uid="23:17", save=True)[2]
        self.assertIs(type(other), int)
        self.assertNotEqual(uid, other)
        self.node.llama_cpp_clean_states().process(None, uid)
        self.assertEqual(set(self.storage.messages), {str(other)})
        received = []
        def respond(*, present_penalty, **kwargs):
            received.append(present_penalty)
            return {"choices": [{"message": {"content": "OK"}}]}
        self.llm.create_chat_completion = respond
        params = {"presence_penalty": 0.3}
        self.ask(config, params=params)
        self.assertEqual(received, [0.3])
        self.assertEqual(params, {"presence_penalty": 0.3})

    def test_06_offload_preserves_only_matching_history(self):
        config = self.load("one.gguf")
        self.ask(config, offload=True, save=True)
        self.assertIsNone(self.storage.llm)
        self.ask(config, text="second", save=True)
        turns = self.reply.call_args.kwargs["messages"]
        self.assertEqual([m["role"] for m in turns[:4]], ["system", "user", "assistant", "user"])
        self.ask(self.load("two.gguf"), save=True, text="new")
        self.assertNotIn("first", str(self.reply.call_args.kwargs["messages"]))

    def test_07_offload_on_failure_and_no_partial_state(self):
        config = self.load("one.gguf")
        self.ask(config, save=True)
        self.reply.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.ask(config, save=True, offload=True, text="failed", system="new system")
        self.assertIsNone(self.storage.llm)
        self.assertIn("first", str(self.storage.messages["17"]))
        self.assertNotIn("failed", str(self.storage.messages["17"]))

    def test_08_history_does_not_mutate_request_or_replay_fake_images(self):
        req = [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "original"}}]}]
        history = self.inst.sanitize_messages(req)
        self.assertEqual(req[0]["content"][1]["image_url"]["url"], "original")
        self.assertNotIn("image_url", str(history))
        self.assertIn("describe", str(history))

    def test_09_stateful_nodes_not_silently_skipped_by_cache(self):
        self.assertTrue(math.isnan(self.inst.IS_CHANGED(save_states=True)))
        self.assertFalse(self.inst.IS_CHANGED(save_states=False))
        self.assertTrue(math.isnan(self.node.llama_cpp_clean_states.IS_CHANGED()))
        self.assertTrue(math.isnan(self.node.llama_cpp_unload_model.IS_CHANGED()))

    def test_10_parse_json_types_default_and_array(self):
        parse = self.node.parse_json_node().process
        data = '```json\n{"rows":[{"score": 7}], "yes": true}\n```'
        self.assertEqual(parse(data, "rows.0.score"), (7, "7", 7, 7.0, True))
        self.assertEqual(parse(data, "missing", "false"), ("false", "false", 0, 0.0, False))
        self.assertIs(parse(data, "yes")[-1], True)
        self.assertEqual(parse('{"x":"3.5"}', "x")[3], 3.5)
        self.assertEqual(parse('{"x":0}', "x")[0], 0)
        self.assertEqual(parse('{"x":null}', "x")[1], "")
        self.assertEqual(parse("[]")[0], [])

    def test_11_optional_code_label_and_fenced_json(self):
        unpack = self.node.remove_code_block().process
        raw = '```JSON\n{"x":1}\n```'
        self.assertEqual(unpack(raw), ('{"x":1}',))
        self.assertEqual(unpack(raw, "json"), ('{"x":1}',))
        self.assertEqual(unpack("keep this text"), ("keep this text",))
        self.assertEqual(self.node.parse_json("```\n[1,2]\n```"), [1, 2])

    def test_12_mixed_bbox_label_names(self):
        doc = '[{"label":"red","bbox_2d":[1,2,3,4]},{"text_content":"red","bbox_2d":[2,3,4,5]}]'
        boxes, _ = self.node.json_to_bbox().process([doc], ["simple"], ["red"])
        self.assertEqual(boxes, [[(1, 2, 3, 4), (2, 3, 4, 5)]])

    def test_13_bbox_index_comfy_list_contract(self):
        select = self.node.bboxes_to_bbox()
        self.assertTrue(select.INPUT_IS_LIST)
        boxes = [[(1, 2, 3, 4)], [(5, 6, 7, 8), (0, 1, 2, 3)]]
        self.assertEqual(select.process(boxes, [1], [-1]), ([boxes[1][1]],))
        self.assertEqual(select.process(boxes, [0], [999]), (boxes[0],))
        self.assertEqual(select.process([[]], [0], [0]), ([],))

    def test_14_bad_backend_reply_has_clear_error_and_cleanup(self):
        config = self.load("one.gguf")
        self.reply.return_value = {"choices": [{"message": {"content": None}}]}
        with self.assertRaisesRegex(RuntimeError, "content"):
            self.ask(config, offload=True)
        self.assertIsNone(self.storage.llm)

    def tensor_setup(self):
        if torch is None:
            self.skipTest("requires ComfyUI tensor dependencies")
        # Restore real modules inside the fixture's temporary sys.modules patch.
        sys.modules.update({"numpy": numpy, "torch": torch, "PIL": PIL, "scipy.ndimage": scipy.ndimage})
        n = self.node
        n.torch, n.np, n.Image, n.ImageDraw = torch, numpy, Image, ImageDraw
        n.gaussian_filter = gaussian_filter
        n.cqdm = iter
        return self.loader.loadmodel("one.gguf", "AUTO", "Gemma4", 4096, -1, 0, 0)[0]

    def media(self, call):
        content = call.kwargs["messages"][-1]["content"]
        return [Image.open(io.BytesIO(base64.b64decode(item["image_url"]["url"].split(",")[1])))
                for item in content if item["type"] == "image_url"]

    def test_15_video_sampling_no_duplicate_or_reordered_frames(self):
        config = self.tensor_setup()
        images = torch.zeros(3, 128, 256, 3)
        for i in range(3):
            images[i, :, :, i] = 1
        self.ask(config, images=images, mode="video", frames=12)
        pics = self.media(self.reply.call_args)
        self.assertEqual([p.size for p in pics], [(128, 64)] * 3)
        self.assertEqual([numpy.argmax(p.getpixel((0, 0))) for p in pics], [0, 1, 2])
        self.ask(config, images=images, mode="video", frames=2)
        self.assertEqual(len(self.media(self.reply.call_args)), 2)

    def test_16_single_image_max_size_rgba_and_thin_frames(self):
        config = self.tensor_setup()
        for h, w, channels, size in [(192, 256, 3, (128, 96)), (12, 24, 4, (24, 12)),
                                    (2, 1024, 3, (128, 1)), (1, 19, 1, (19, 1))]:
            with self.subTest(shape=(h, w, channels)):
                self.ask(config, images=torch.ones(1, h, w, channels))
                picture, = self.media(self.reply.call_args)
                self.assertEqual((picture.mode, picture.size), ("RGB", size))

    def test_17_independent_images_and_interrupt(self):
        config = self.tensor_setup()
        images = torch.zeros(2, 8, 8, 4)
        images[0, :, :, 0] = images[1, :, :, 1] = images[:, :, :, 3] = 1
        result = self.ask(config, images=images, mode="one by one")
        self.assertEqual(result[1], ["OK", "OK"])
        pics = [self.media(c)[0] for c in self.reply.call_args_list]
        self.assertEqual([numpy.argmax(p.getpixel((0, 0))) for p in pics], [0, 1])
        self.node.mm.processing_interrupted.return_value = True
        self.node.mm.InterruptProcessingException = InterruptedError
        with self.assertRaises(InterruptedError):
            self.ask(config, images=images, mode="images", offload=True)
        self.assertIsNone(self.storage.llm)

    def test_18_segs_crop_stays_in_bounds_and_channels_last(self):
        self.tensor_setup()
        img = torch.ones(1, 12, 20, 3)
        result, = self.node.bbox_to_segs().process([(0, 2, 5, 9), (23, 2, 26, 5)], img, 3, 0)
        self.assertEqual(len(result[1]), 1)
        seg = result[1][0]
        self.assertEqual(tuple(seg.crop_region), (0, 0, 8, 12))
        self.assertEqual(tuple(seg.cropped_image.shape), (1, 12, 8, 3))
        self.assertEqual(seg.cropped_mask.shape, (12, 8))
        self.assertEqual(float(seg.cropped_mask.sum()), 35)

    def test_19_masks_invalid_boxes_and_feather(self):
        self.tensor_setup()
        img = torch.ones(1, 12, 20, 3)
        mask = self.node.bbox_to_mask().process
        self.assertEqual(float(mask([(8, 3, 7, 8)], img, 3, 0)[0].sum()), 0)
        self.assertEqual(float(mask([(-1, 0, 3, 4)], img, 1, 0)[0].sum()), 20)
        edge = mask([(2, 3, 7, 8)], img, 0, 1)[0]
        self.assertTrue(0 < edge[0, 3, 2] < 1)

    def test_20_missing_projector_and_empty_batch_do_not_call_backend(self):
        self.tensor_setup()
        with self.assertRaisesRegex(ValueError, "no frames"):
            self.ask(self.storage.current_config, images=torch.zeros(0, 8, 8, 3))
        with self.assertRaisesRegex(ValueError, "mmproj"):
            self.ask(self.load("one.gguf"), images=torch.zeros(1, 8, 8, 3))
        self.reply.assert_not_called()

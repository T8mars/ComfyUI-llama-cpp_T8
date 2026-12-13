"""Raw IMAGE batches, mapped detector outputs, previews and model JSON."""
import json
import unittest

import test_workflows


def mapped(node, *inputs):
    """One-output ComfyUI list mapping; exercise the registered FUNCTION."""
    fn = getattr(node, node.FUNCTION)
    if getattr(node, "INPUT_IS_LIST", False):
        results = [fn(*inputs)]
    else:
        results = [fn(*(items[min(i, len(items) - 1)] for items in inputs))
                   for i in range(max(map(len, inputs)))]
    if getattr(node, "OUTPUT_IS_LIST", (False,))[0]:
        return [item for result in results for item in result[0]]
    return [result[0] for result in results]


class RegionCases(unittest.TestCase):
    tensor_setup = test_workflows.WorkflowTests.tensor_setup

    def setUp(self):
        test_workflows.WorkflowTests.setUp(self)
        self.tensor_setup()
        t = self.node.torch
        self.images = t.eye(3).reshape(3, 1, 1, 3).expand(3, 12, 16, 3).clone()
        self.box = [(2, 3, 6, 8)]
        self.segs = self.node.bbox_to_segs()
        self.mask = self.node.bbox_to_mask()
        self.detect = self.node.json_to_bbox().process

    def crops(self, groups, batches):
        return mapped(self.segs, groups, batches, [0], [0])

    @staticmethod
    def colors(results):
        return [int(items[0].cropped_image[0, 0, 0].argmax()) if items else None
                for size, items in results]

    def test_01_direct_raw_batch_tracks_detection_frames(self):
        raw = self.images[:2]
        docs = ['[{"bbox_2d":[2,3,6,8]}]', '[{"bbox_2d":[4,5,10,11]}]']
        boxes, _ = self.detect(docs, ["simple"], [""], [raw])
        out = self.crops(boxes, [raw])
        self.assertEqual(self.colors(out), [0, 1])
        self.assertEqual(out[1][1][0].crop_region, [4, 5, 10, 11])

    def test_02_empty_middle_detection_does_not_shift_final_frame(self):
        boxes = [self.box, [], self.box]
        self.assertEqual(self.colors(self.crops(boxes, [self.images])), [0, None, 2])
        masks = mapped(self.mask, boxes, [self.images], [0], [0])
        self.assertEqual([m.sum().item() for m in masks], [20, 0, 20])

    def test_03_mixed_batch_boundaries_keep_order(self):
        out = self.crops([self.box] * 3, [self.images[:2], self.images[2:]])
        self.assertEqual(self.colors(out), [0, 1, 2])

    def test_04_share_one_group_across_frames(self):
        self.assertEqual(self.colors(self.crops([self.box], [self.images])), [0, 1, 2])
        masks = mapped(self.mask, [self.box], [self.images], [0], [0])
        self.assertEqual([tuple(x.shape) for x in masks], [(1, 12, 16)] * 3)

    def test_05_linked_dilation_and_feather_are_mapped(self):
        masks = mapped(self.mask, [self.box] * 3, [self.images], [0, 1], [0, 0, 1])
        self.assertEqual([m.sum().item() for m in masks[:2]], [20, 42])
        self.assertTrue(0 < masks[2][0, 2, 1].item() < 1)

    def test_06_do_not_guess_between_two_groups_and_three_frames(self):
        for node in (self.segs, self.mask):
            with self.subTest(node=node.FUNCTION), self.assertRaisesRegex(ValueError, "2.*3"):
                mapped(node, [self.box, self.box], [self.images], [0], [0])

    def test_07_existing_image_lists_and_single_source_still_work(self):
        frames = [self.images[i:i+1] for i in range(3)]
        self.assertEqual(self.colors(self.crops([self.box] * 3, frames)), [0, 1, 2])
        self.assertEqual(self.colors(self.crops([self.box] * 2, frames[1:2])), [1, 1])
        self.assertEqual(self.colors(self.crops([[]], frames[:1])), [None])

    def test_08_empty_images_fail_before_output(self):
        for node in (self.segs, self.mask):
            with self.subTest(node=node.FUNCTION), self.assertRaisesRegex(ValueError, "IMAGE|frames"):
                mapped(node, [self.box], [self.images[:0]], [0], [0])

    def test_09_native_segs_crops_preserve_rgba_and_have_no_overlay(self):
        image = self.node.torch.full((1, 12, 16, 4), 0.25)
        out = self.crops([self.box], [image])[0][1][0]
        self.assertEqual(tuple(out.cropped_image.shape), (1, 5, 4, 4))
        self.assertTrue((out.cropped_image == 0.25).all())

    def test_10_invalid_linked_region_settings_rejected(self):
        for node in (self.segs, self.mask):
            for d, f in ((-1, 0), (201, 0), (0, -1), (0, 101)):
                with self.subTest(d=d, f=f), self.assertRaisesRegex(ValueError, "dilation|feather"):
                    mapped(node, [self.box], [self.images[:1]], [d], [f])

    def test_11_mixed_empty_and_drawn_rgba_previews_batch_together(self):
        t = self.node.torch
        batch = t.rand(2, 16, 24, 4)
        original = batch.clone()
        docs = ["[]", '[{"bbox_2d":[1,1,9,10]}]']
        _, previews = self.detect(docs, ["simple"], [""], [batch])
        self.assertEqual([x.shape[-1] for x in previews], [3, 3])
        self.assertEqual(tuple(t.cat(previews).shape), (2, 16, 24, 3))
        self.assertTrue(t.equal(previews[0], batch[:1, :, :, :3]))
        self.assertTrue(t.equal(original, batch))

    def test_12_filtered_grayscale_preview_is_rgb(self):
        image = self.node.torch.full((1, 10, 20, 1), 0.75)
        boxes, frames = self.detect(['[{"bbox_2d":[1,2,3,4],"label":"dog"}]'],
                                   ["simple"], ["cat"], [image])
        self.assertEqual(boxes, [[]])
        self.assertEqual(tuple(frames[0].shape), (1, 10, 20, 3))
        self.assertTrue((frames[0] == 0.75).all())

    def test_13_wrong_channel_count_is_rejected_even_for_empty_detections(self):
        with self.assertRaisesRegex(ValueError, "IMAGE"):
            self.detect(["[]"], ["simple"], [""], [self.node.torch.zeros(1, 8, 8, 5)])

    def test_14_preview_preserves_source_float_type(self):
        raw = self.images[:2].half()
        _, previews = self.detect(['[{"bbox_2d":[1,2,3,4]}]', "[]"], ["simple"], [""], [raw])
        self.assertTrue(all(x.dtype == raw.dtype and x.device == raw.device for x in previews))

    def test_15_null_label_uses_text_content(self):
        data = '[{"bbox_2d":[1,2,3,4],"label":null,"text_content":"车"}]'
        boxes, _ = self.detect([data], ["simple"], ["车"])
        self.assertEqual(boxes, [[(1, 2, 3, 4)]])

    def test_16_bad_json_identifies_source_frame(self):
        with self.assertRaisesRegex(ValueError, "Image 2:.*JSON"):
            self.detect(["[]", 'not JSON'], ["simple"], [""], [self.images[:2]])


class FenceCases(unittest.TestCase):
    setUp = test_workflows.WorkflowTests.setUp

    def test_17_inline_json_fence_from_model(self):
        data = '```JSON {"boxes":[{"bbox_2d":[1,2,3,4]}]}```'
        result = self.node.parse_json_node().process(data, "boxes")
        self.assertEqual(json.loads(result[1]), [{"bbox_2d": [1, 2, 3, 4]}])

    def test_18_multiline_untagged_fence_keeps_opening_brace(self):
        text = '```{\n "x": 5\n}```'
        self.assertEqual(self.node.parse_json(text), {"x": 5})
        self.assertEqual(self.node.remove_code_block().process(text)[0], text[3:-3])

    def test_19_do_not_remove_wrong_language_or_merge_multiple_blocks(self):
        unpack = self.node.remove_code_block().process
        for text in ("```python\nprint(1)\n```", "```json\n{}\n```\n```json\n[]\n```"):
            self.assertEqual(unpack(text, "json"), (text,))

    def test_20_json_fences_around_nested_values_and_literal_backticks(self):
        data = json.dumps({"payload": '```json\n{"a":[0,2]}\n```'})
        self.assertEqual(self.node.parse_json_node().process(data, "payload.a.1", "missing")[0], 2)
        self.assertEqual(self.node.parse_json('```json\n{"k":"```"}\n```'), {"k": "```"})

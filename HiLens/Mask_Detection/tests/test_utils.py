# -*- coding: utf-8 -*-

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np


# utils.py 只在图像绘制函数中使用 cv2；本回归测试不依赖 OpenCV。
sys.modules.setdefault("cv2", types.ModuleType("cv2"))

UTILS_PATH = Path(__file__).resolve().parents[1] / "src" / "utils.py"
SPEC = importlib.util.spec_from_file_location("mask_detection_utils", UTILS_PATH)
utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(utils)


class DecodeBboxClassGroupingTest(unittest.TestCase):
    def test_boxes_are_grouped_by_decoded_class_id(self):
        # 构造 3 个 anchor，分别对应 face、mask、person 三类。
        conv_output = np.zeros(
            (3 * (utils.class_num + 5), 1, 1), dtype=np.float32
        )
        pred = conv_output.reshape((1, 3, 5 + utils.class_num))
        pred[0, :, 4] = 10.0  # 提高目标置信度，确保检测框通过阈值。
        for class_id in range(utils.class_num):
            pred[0, class_id, 5 + class_id] = 10.0

        anchors = np.array([[1, 1], [1, 1], [1, 1]], dtype=np.float32)
        all_boxes = utils.decode_bbox(
            conv_output, anchors, img_w=100, img_h=100
        )

        for class_id in range(utils.class_num):
            self.assertEqual(len(all_boxes[class_id]), 1)
            self.assertEqual(all_boxes[class_id][0][4], class_id)

    def test_nms_does_not_suppress_boxes_from_different_classes(self):
        all_boxes = [
            [[0, 0, 10, 10, 0, 0.9]],
            [[0, 0, 10, 10, 1, 0.8]],
            [[0, 0, 10, 10, 2, 0.7]],
        ]

        result = utils.apply_nms(all_boxes, thres=0.4)

        self.assertEqual(len(result), 3)
        self.assertEqual({box[4] for box in result}, {0, 1, 2})

    def test_nms_suppresses_duplicate_boxes_of_same_class(self):
        all_boxes = [
            [[0, 0, 10, 10, 0, 0.9], [0, 0, 10, 10, 0, 0.8]],
            [[0, 0, 10, 10, 1, 0.7]],
            [],
        ]

        result = utils.apply_nms(all_boxes, thres=0.4)

        self.assertEqual(len(result), 2)
        self.assertEqual({box[4] for box in result}, {0, 1})


if __name__ == "__main__":
    unittest.main()

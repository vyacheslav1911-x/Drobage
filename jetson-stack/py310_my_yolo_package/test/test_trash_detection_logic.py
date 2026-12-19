import importlib.util
from pathlib import Path
import sys
import unittest

spec = importlib.util.spec_from_file_location('trash_detection', Path(__file__).parents[1] / 'my_yolo_package' / 'trash_detection.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class DetectionLogicTest(unittest.TestCase):
    def test_normalized_box_is_scaled_and_ordered(self):
        self.assertEqual(module.normalized_box_to_pixels([100, 200, 500, 800], 640, 480), (128, 48, 512, 240))

    def test_bad_boxes_rejected(self):
        for box in ([100, 800, 500, 200], [0, -1, 100, 200], [0, 0, 0, 1], [float('nan'), 0, 1, 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                module.normalized_box_to_pixels(box, 640, 480)

    def test_selection_policies_and_missing_depth(self):
        a = module.Candidate('can', 'high', (0, 0, 100, 100))
        b = module.Candidate('bottle', 'high', (280, 200, 360, 280))
        self.assertEqual(module.select_candidate([a, b], 640, 480, 'center'), b)
        self.assertEqual(module.select_candidate([a, b], 640, 480, 'depth', {0: 0.4, 1: 1.0}), a)
        self.assertIsNone(module.select_candidate([a, b], 640, 480, 'depth', {}))


if __name__ == '__main__':
    unittest.main()

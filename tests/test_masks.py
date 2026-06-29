import unittest

import numpy as np

from src.data.masks import lane_points, record_to_mask


class MaskGenerationTest(unittest.TestCase):
    def test_ignores_negative_tusimple_points(self):
        points = lane_points([10, -2, 30], [0, 10, 20], source_size=(40, 40), target_size=(20, 20))
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0], (5.0, 0.0))
        self.assertEqual(points[1], (15.0, 10.0))

    def test_record_to_mask_draws_lane(self):
        record = {
            "h_samples": [0, 20, 40],
            "lanes": [[10, -2, 30]],
            "raw_file": "clips/example/20.jpg",
        }
        mask = record_to_mask(record, target_size=(64, 32), source_size=(64, 64), line_width=4)
        self.assertEqual(mask.shape, (32, 64))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreater(mask.sum(), 0)

    def test_empty_lane_is_zero_mask(self):
        record = {"h_samples": [0, 20, 40], "lanes": [[-2, -2, -2]]}
        mask = record_to_mask(record, target_size=(64, 32), source_size=(64, 64), line_width=4)
        self.assertEqual(int(mask.sum()), 0)


if __name__ == "__main__":
    unittest.main()

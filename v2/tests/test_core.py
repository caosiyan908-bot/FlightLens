import json
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from matching import match
from feedback import yolo_lines
from scheduler import merge_tiles
from risk import features, score, accepted
from calibrate import choose


class Unit(unittest.TestCase):
    def test_ignore_and_dup(self):
        gt = np.array([[0, 0, 8, 8, 0]])
        void = np.array([[12, 12, 14, 14]])
        boxes = np.array(
            [[0, 0, 8, 8, 0.9, 0, 0], [0, 0, 8, 8, 0.7, 0, 0], [12, 12, 14, 14, 0.6, 1, 0]]
        )
        hits, flags = match(boxes, gt, void)
        self.assertEqual(hits.tolist(), [0])
        self.assertEqual(flags.tolist(), [1, 0, -1])

    def test_equal_iou_and_other_class(self):
        pred = np.asarray([[0, 0, 2, 2, 0.8, 1, 0], [0, 0, 2, 2, 0.7, 0, 0]])
        hits, flags = match(pred, np.array([[0, 0, 4, 2, 0]]), np.empty((0, 4)))
        self.assertEqual(hits.tolist(), [1])
        self.assertEqual(flags.tolist(), [0, 1])

    def test_threshold(self):
        pairs = [(0.8, True)] * 201 + [(0.4, False)] * 100
        choice = choose(pairs)
        self.assertTrue(choice["feasible"])
        self.assertGreater(choice["conf"], 0.40)
        self.assertFalse(choose([(0.5, True)] * 200 + [(0.5, False)] * 200)["feasible"])

    def test_no_evidence(self):
        frame = {"views": [[]], "wh": [700, 900]}
        data = features(frame)
        self.assertTrue(all(v == 0 for v in data.values()))
        policy = {"keys": ["all_count"], "trees": [[[0, 0, 1, 2], [-1, 2], [-1, 6]]]}
        self.assertEqual(score(data, policy), 2)

    def test_zoom_merge(self):
        a = [1, 1, 10, 12, 0.45, 1, 0]
        a2 = [1, 1, 10, 12, 0.83, 1, 1]
        b = [1, 1, 10, 12, 0.74, 0, 2]
        row = {"id": "abc", "wh": [50, 50], "base": [a]}
        extra = dict(id="abc", wh=[50, 50], tiles=[[a2], [b]])
        self.assertEqual(merge_tiles(row, extra, {"cut": [0.43, 0.38]}), [a2, b])
        with self.assertRaises(ValueError):
            merge_tiles(row, dict(extra, id="oops"), {"cut": [0.43, 0.38]})

    def test_accepted(self):
        a = [0, 0, 10, 10, 0.4, 0, 0]
        b = [0, 0, 10, 10, 0.4, 1, 0]
        self.assertEqual(accepted({"views": [[a, b]]}, [0.43, 0.38]), [b])

    def test_feedback_bounds(self):
        self.assertEqual(yolo_lines([], 80, 40), "")
        self.assertEqual(
            yolo_lines([[0, 0, 80, 40, 1]], 80, 40),
            "1 0.50000000 0.50000000 1.00000000 1.00000000\n",
        )
        for box in [
            [-1, 0, 25, 25, 1],
            [0, 0, 1, float("nan"), 0],
            [0, 0, 0, 10, 0],
            [0, 0, 1, 1, 2],
        ]:
            with self.assertRaises(ValueError):
                yolo_lines([box], 80, 40)


if __name__ == "__main__":
    unittest.main()

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check import summary, verify, FIELDS, load, ROOT
from review_hd import classify, page
from evaluate import active, thresholds
import numpy as np


class ReleaseTests(unittest.TestCase):
    def test_threshold_boundaries(self):
        boxes = [[0, 0, 20, 20, s, c] for c, s in [(0, .56), (1, .52), (0, .55), (1, .51)]]
        chosen, weak = classify(boxes, [.56, .52])
        self.assertEqual(weak, 2)
        self.assertEqual([b[:6] for b in chosen], active(np.array(boxes), [.56, .52]).tolist())
        self.assertEqual(classify([], [.25, .25]), ([], 0))

    def test_no_evidence_for_cutoff(self):
        pred = np.array([[0, 0, 10, 10, .7, 0], [20, 20, 30, 30, .6, 1]])
        truth = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]])
        rows = [("sample", "", pred, truth, np.empty((0, 4)))]
        with self.assertRaises(ValueError):
            thresholds(rows, .92)

    def test_zero_and_bad_counts(self):
        c = dict.fromkeys(FIELDS, 0)
        verify(c)
        self.assertEqual(summary([c])["empty"], 1)
        c["boxes"] = 1
        with self.assertRaises(ValueError):
            verify(c)

    def test_html_escape(self):
        cfg = dict(profile="standard", size=1600, cut=[.25, .25])
        raw = "a</script><script>bad()</script>"
        content = page([dict(name=raw)], 1, cfg)
        self.assertNotIn(raw, content)
        self.assertNotIn("模型风险 ↓", content)
        self.assertNotIn("{{DATA}}", content)

    def test_report_agrees_with_source(self):
        raw = (ROOT / "v4/FlightLens.html").read_text(encoding="utf8")
        evidence = json.loads(raw.split("const evidence=")[1].split(", $=id=>")[0])
        for k in ["test", "reserve", "timing"]:
            self.assertEqual(evidence[k], load(k))


if __name__ == "__main__":
    unittest.main()

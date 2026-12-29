"""Functional tests independent of the GPU and user-supplied photos."""

import io, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from PIL import Image
from preview import strip_baseline
from gain import PAIRS, describe, base_pair
from core import images_at
from check import check_speed, check_actions


def jpeg(progressive=False):
    im = Image.new("RGB", (9, 6), (53, 61, 177))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", progressive=progressive)
    return buf.getvalue()


class PreviewTests(unittest.TestCase):
    def test_no_trailing_metadata(self):
        a = jpeg()
        payload = b"Exif\0secret"
        b = (
            a[:2]
            + bytes([255, 225])
            + (2 + len(payload)).to_bytes(2, "big")
            + payload
            + a[2:]
            + b"secret2"
        )
        clean = strip_baseline(b)
        self.assertNotIn(b"secret", clean)
        self.assertEqual(
            Image.open(io.BytesIO(a)).tobytes(), Image.open(io.BytesIO(clean)).tobytes()
        )

    def test_progressive_falls_back(self):
        self.assertIsNone(strip_baseline(jpeg(True)))

    def test_corrupt_headers_rejected(self):
        for obj in [b"", b"\xff\xd8", jpeg()[:-4], b"\xff\xd8\xff\xe1\x00\x01"]:
            self.assertIsNone(strip_baseline(obj))

    def test_pair_count_and_order(self):
        r = {"priority": [1, 3, 7, 2], "wh": [1280, 720], "views": [[]]}
        self.assertEqual(base_pair(r), (2, 3))
        desc = describe(r)
        self.assertEqual(len(desc), len(PAIRS))
        self.assertEqual(len({len(x) for x in desc}), 1)

    def test_no_oracle(self):
        r = {"priority": [0, 1, 2, 3], "wh": [100, 100], "views": [[[0, 0, 8, 9, 0.34, 1, 0]]]}
        before = describe(r)
        r["views"].extend([[[10, 1, 21, 12, 0.99, 0, 3]]] * 4)
        r["id"] = "new scene"
        self.assertEqual(before, describe(r))

    def test_trace(self):
        check_speed()
        self.assertFalse(check_actions("test") & check_actions("reserve"))


if __name__ == "__main__":
    unittest.main()

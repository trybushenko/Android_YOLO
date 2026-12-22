"""Verify the bundled model, KITTI label order and Android test image offline."""

from hashlib import sha256
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "android/app/src/main/assets"
YOLO = ROOT / "yolov5"


class AssetTest(unittest.TestCase):
    def test_export(self):
        model = (ASSETS / "best-int8.tflite").read_bytes()
        self.assertEqual(model[4:8], b"TFL3")
        self.assertEqual(
            sha256(model).hexdigest(),
            "fcdd9e1b461612d92c05100ec60794a5801d3f64ada4e39342cc18f1a17b0dd9",
            "Review tensor shapes and quantization before accepting a new export.",
        )

    def test_labels_match_training_indices(self):
        labels = (ASSETS / "customclasses.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(labels), 7)
        self.assertEqual(len(set(labels)), 7)
        # kitti.yaml stores one numeric class index and label per line.
        config = (YOLO / "kitti.yaml").read_text(encoding="utf-8")
        names = config.split("\nnames:\n", 1)[1]
        indexed = re.findall(r"^\s*(\d+):[ \t]+(\w+)[ \t]*$", names, re.MULTILINE)
        self.assertEqual(indexed, [(str(i), name) for i, name in enumerate(labels)])

    def test_instrumentation_fixture(self):
        image = (YOLO / "data/images/bus.jpg").read_bytes()
        self.assertEqual(
            sha256(image).hexdigest(),
            "33b198a1d2839bb9ac4c65d61f9e852196793cae9a0781360859425f6022b69c",
        )


if __name__ == "__main__":
    unittest.main()

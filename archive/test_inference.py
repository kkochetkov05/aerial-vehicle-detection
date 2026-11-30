"""Проверка рабочего детектора на пустом снимке и кадре VisDrone."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ARCHIVE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("detector", ARCHIVE.parent / "main.py")
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)


class InferenceTest(unittest.TestCase):
    def test_outputs(self):
        with TemporaryDirectory() as directory:
            incoming, outgoing = (Path(directory) / name for name in ("input", "output"))
            incoming.mkdir()
            sample = ARCHIVE / "test" / "0000276_04001_d_0000527.jpg"
            (incoming / "кадр.jpg").write_bytes(sample.read_bytes())
            self.assertTrue(cv2.imwrite(str(incoming / "кадр.PNG"), np.zeros((64, 64, 3), np.uint8)))
            with patch.object(detector, "INPUT_DIR", incoming), patch.object(detector, "OUTPUT_DIR", outgoing):
                detector.main()
            self.assertEqual({p.name for p in outgoing.iterdir()},
                             {"кадр.jpg", "кадр.PNG", "кадр.jpg.json", "кадр.PNG.json"})
            for file in incoming.iterdir():
                data = json.loads((outgoing / (file.name + ".json")).read_text())
                image = cv2.imread(str(outgoing / file.name))
                self.assertEqual(data["image"], file.name)
                self.assertEqual((data["height"], data["width"]), image.shape[:2])
                if file.suffix == ".jpg":
                    self.assertTrue(data["objects"])
                    for obj in data["objects"]:
                        self.assertEqual(obj["class"], "automobile")
                        self.assertGreaterEqual(obj["confidence"], 0.35)
                        x1, y1, x2, y2 = obj["bbox_xyxy"]
                        self.assertTrue(0 <= x1 < x2 <= data["width"])
                        self.assertTrue(0 <= y1 < y2 <= data["height"])
                else:
                    self.assertEqual(data["objects"], [])

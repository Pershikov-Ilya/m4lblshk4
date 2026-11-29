import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
from ocr_engine import OCR, Result, orientation_score
from model_catalog import check_models, ROOT


class FakeVL:
    device = "cpu"

    def __init__(self):
        self.orientation_calls = 0
        self.read_calls = 0

    def read_orientation(self, image):
        self.orientation_calls += 1
        return [([[0, 0], [100, 0], [100, 20], [0, 20]], "text", .9)]

    def read(self, image):
        self.read_calls += 1
        return [(None, "Распознанный текст", None)]


class EngineTests(unittest.TestCase):
    def test_orientation_penalizes_vertical_boxes_even_with_high_confidence(self):
        horizontal = [([[0, 0], [100, 0], [100, 20], [0, 20]], "Пример текста", .8)]
        vertical = [([[0, 0], [20, 0], [20, 100], [0, 100]], "Пример текста", .99)]
        self.assertGreater(orientation_score(horizontal), orientation_score(vertical))

    def test_vl_runs_once_after_orientation_selection(self):
        backend = FakeVL()
        image = Image.new("RGB", (200, 100), "white")
        ImageDraw.Draw(image).rectangle((20, 20, 100, 30), fill="black")
        with patch("backends.create_backend", return_value=backend):
            result = OCR("paddleocrvl").recognize(image, "advanced")
        self.assertEqual(backend.orientation_calls, 4)
        self.assertEqual(backend.read_calls, 1)
        self.assertEqual(result.engine, "paddleocrvl")
        self.assertIsNone(result.confidence)

    def test_blank_does_not_generate_text(self):
        backend = FakeVL()
        with patch("backends.create_backend", return_value=backend):
            result = OCR("paddleocrvl").recognize(Image.new("RGB", (100, 100), "white"), "advanced")
        self.assertEqual(result.text, "")
        self.assertEqual(backend.read_calls, 0)

    def test_vl_export_does_not_invent_confidence_or_boxes(self):
        result = Result(Image.new("RGB", (100, 100), "white"), [(None, "Текст", None)],
                        0, "basic", "paddleocrvl", "cpu")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "result"
            result.save(target)
            data = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertIsNone(data["confidence"])
            self.assertIsNone(data["lines"][0]["box"])
            self.assertTrue(target.with_suffix(".png").is_file())
            self.assertEqual(target.with_suffix(".txt").read_text(encoding="utf-8"), "Текст")

    def test_missing_weights_give_preparation_command(self):
        with patch("model_catalog.required_files", return_value=[ROOT / "missing-model-test.pth"]):
            with self.assertRaisesRegex(RuntimeError, "prepare_models.py --engine ppocrv5"):
                check_models("ppocrv5")


if __name__ == "__main__":
    unittest.main()

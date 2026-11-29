from dataclasses import dataclass
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from model_catalog import ROOT, MODELS, ENGINES


@dataclass
class Result:
    image: Image.Image
    lines: list
    correction: float
    mode: str
    engine: str = "easyocr"
    device: str = "cpu"

    @property
    def text(self):
        return "\n".join(line[1] for line in self.lines)

    @property
    def confidence(self):
        scores = [line[2] for line in self.lines if line[2] is not None]
        return float(np.mean(scores)) if scores else None

    def annotated(self):
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        for index, (box, _, _) in enumerate(self.lines, 1):
            if not box:
                continue
            points = [(round(x), round(y)) for x, y in box]
            draw.line(points + [points[0]], fill="#008a55", width=3)
            draw.text(points[0], str(index), fill="#c02020")
        return image

    def save(self, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".txt").write_text(self.text, encoding="utf-8")
        data = {
            "mode": self.mode, "correction_degrees": self.correction,
            "engine": self.engine, "device": self.device,
            "confidence": self.confidence, "text": self.text,
            "coordinate_system": "pixels of corrected image; origin at top left",
            "lines": [{"box": box, "text": text, "confidence": score}
                      for box, text, score in self.lines],
        }
        stem.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.annotated().save(stem.with_suffix(".png"))


def open_image(path):
    source_image = path.copy() if isinstance(path, Image.Image) else Image.open(path)
    with source_image as source:
        source = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", source.size, "white")
        background.alpha_composite(source)
        image = background.convert("RGB")
    if max(image.size) > 2400:
        image.thumbnail((2400, 2400), Image.Resampling.LANCZOS)
    return image


def estimate_skew(image):
    small = image.copy()
    small.thumbnail((700, 700))
    gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    side = int(np.hypot(*ink.shape)) + 4
    canvas = np.zeros((side, side), np.uint8)
    y, x = (side - ink.shape[0]) // 2, (side - ink.shape[1]) // 2
    canvas[y:y + ink.shape[0], x:x + ink.shape[1]] = ink
    if np.count_nonzero(ink) < 20:
        return 0.0

    def score(angle):
        matrix = cv2.getRotationMatrix2D((side / 2, side / 2), float(angle), 1)
        rotated = cv2.warpAffine(canvas, matrix, (side, side), flags=cv2.INTER_NEAREST)
        rows = np.sum(rotated / 255, axis=1)
        columns = np.sum(rotated / 255, axis=0)
        return float(max(np.sum(rows * rows), np.sum(columns * columns)))

    coarse = max(range(-45, 46, 3), key=score)
    fine = np.arange(max(-45, coarse - 3), min(45, coarse + 3) + .1, .5)
    return float(max(fine, key=score))


def orientation_score(lines):
    score = 0.0
    for box, text, confidence in lines:
        if not box or confidence is None:
            continue
        width = max(point[0] for point in box) - min(point[0] for point in box)
        height = max(point[1] for point in box) - min(point[1] for point in box)
        geometry = 1.0 if width >= height else .1
        score += len(text.strip()) * confidence ** 2 * geometry
    return score


class OCR:
    def __init__(self, engine="easyocr", device="cpu"):
        if engine not in ENGINES:
            raise ValueError("Неизвестный движок")
        if device not in ("cpu", "cuda", "auto"):
            raise ValueError("Неизвестное устройство")
        from backends import create_backend
        self.engine = engine
        self.backend = create_backend(engine, device)
        self.device = self.backend.device

    def _read(self, image):
        return self.backend.read(image)

    def _result(self, image, lines, angle, mode):
        return Result(image, lines, angle, mode, self.engine, self.device)

    def recognize(self, path, mode="basic", progress=None):
        if mode not in ("basic", "advanced"):
            raise ValueError("Неизвестный режим")
        report = progress or (lambda message: None)
        image = open_image(path)
        if all(low == high for low, high in image.getextrema()):
            return self._result(image, [], 0.0, mode)
        if mode == "basic":
            report("Распознавание печатного текста…")
            return self._result(image, self._read(image), 0.0, mode)
        report("Оценка наклона строк…")
        skew = estimate_skew(image)
        aligned = image.rotate(skew, expand=True, resample=Image.Resampling.BICUBIC, fillcolor="white")
        candidates = []
        for quarter in (0, 90, 180, 270):
            report(f"Проверка ориентации {quarter}°…")
            candidate = aligned.rotate(quarter, expand=True, fillcolor="white")
            reader = getattr(self.backend, "read_orientation", self._read)
            lines = reader(candidate)
            quality = orientation_score(lines)
            candidates.append((quality, candidate, lines, skew + quarter))
        _, corrected, lines, angle = max(candidates, key=lambda item: item[0])
        angle = (angle + 180) % 360 - 180
        if self.engine == "paddleocrvl":
            report("Распознавание PaddleOCR-VL…")
            lines = self._read(corrected)
        return self._result(corrected, lines, angle, mode)

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ocr_engine import ROOT

TEXT = "Распознавание печатного текста\nПрактическая работа по Python\nСтудент изучает нейронные сети\nЛокальная модель работает без интернета\nНомер задания 12345"


def main():
    folder = ROOT / "samples"
    folder.mkdir(exist_ok=True)
    candidates = [Path("C:/Windows/Fonts/arial.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    font_path = next((path for path in candidates if path.exists()), None)
    if font_path is None:
        raise RuntimeError("Укажите путь к шрифту с поддержкой кириллицы в make_samples.py")
    font = ImageFont.truetype(str(font_path), 36)
    image = Image.new("RGB", (1000, 380), "white")
    draw = ImageDraw.Draw(image)
    draw.multiline_text((55, 55), TEXT, font=font, fill="black", spacing=22)
    for name, angle in [("printed", 0), ("tilted_23", 23), ("sideways_90", 90),
                        ("upside_down_180", 180), ("tilted_minus37", -37)]:
        image.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC,
                     fillcolor="white").save(folder / f"{name}.png")
    Image.new("RGB", (500, 300), "white").save(folder / "blank.png")
    (folder / "expected.txt").write_text(TEXT, encoding="utf-8")
    print(f"Примеры созданы: {folder}")


if __name__ == "__main__":
    main()

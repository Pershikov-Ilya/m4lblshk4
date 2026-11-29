import argparse
from pathlib import Path
from ocr_engine import OCR, ROOT
from model_catalog import ENGINES


def main():
    parser = argparse.ArgumentParser(description="Локальное распознавание русского и английского текста")
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--mode", choices=["basic", "advanced"], default="basic")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "result")
    parser.add_argument("--engine", choices=list(ENGINES), default="easyocr")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if args.image is None:
        from gui import run
        run()
        return
    try:
        result = OCR(args.engine, args.device).recognize(args.image, args.mode, print)
        result.save(args.output)
        print(result.text or "Текст не найден.")
        confidence = f"{result.confidence:.1%}" if result.confidence is not None else "недоступна"
        print(f"Модель: {result.engine}, устройство: {result.device}")
        print(f"Коррекция: {result.correction:g}°, средняя уверенность: {confidence}")
        print(f"Результаты: {args.output.with_suffix('.txt')}")
    except Exception as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()

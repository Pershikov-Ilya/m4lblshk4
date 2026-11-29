from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
ENGINES = {
    "easyocr": "EasyOCR · CRAFT + Cyrillic G2",
    "ppocrv5": "PaddleOCR · PP-OCRv5 (русский)",
    "paddleocrvl": "PaddleOCR-VL 1.6 · 0.9B",
}
REPOSITORIES = {
    "detector": ("PaddlePaddle/PP-OCRv5_mobile_det", MODELS / "ppocrv5" / "detector"),
    "recognizer": ("PaddlePaddle/eslav_PP-OCRv5_mobile_rec", MODELS / "ppocrv5" / "recognizer"),
    "vl": ("PaddlePaddle/PaddleOCR-VL-1.6", MODELS / "paddleocrvl"),
}


def required_files(engine):
    if engine == "easyocr":
        return [MODELS / "craft_mlt_25k.pth", MODELS / "cyrillic_g2.pth"]
    files = [folder / name for key in ("detector", "recognizer")
             for folder in [REPOSITORIES[key][1]]
             for name in ("inference.json", "inference.pdiparams", "inference.yml")]
    if engine == "paddleocrvl":
        files.extend(REPOSITORIES["vl"][1] / name for name in
                     ("config.json", "model.safetensors", "tokenizer.json", "preprocessor_config.json"))
    return files


def check_models(engine):
    missing = [str(path.relative_to(ROOT)) for path in required_files(engine)
               if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Модели {ENGINES[engine]} не подготовлены. Выполните с интернетом: "
                           f"python prepare_models.py --engine {engine}\nОтсутствуют: " + ", ".join(missing))


def offline_environment():
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(ROOT / ".cache" / "paddlex")


def native_model_path(path):
    import os
    value = str(path)
    if os.name != "nt" or value.isascii():
        return value
    import ctypes
    function = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    function.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
    function.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    if function(value, buffer, len(buffer)) and buffer.value.isascii():
        return buffer.value
    relative = Path(os.path.relpath(path)).as_posix()
    if relative.isascii():
        return relative
    raise RuntimeError("PaddlePaddle требует путь к моделям без кириллицы. "
                       "Короткий путь Windows недоступен; перенесите проект в папку с латинским именем и полным путём.")

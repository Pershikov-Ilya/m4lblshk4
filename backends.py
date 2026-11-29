import numpy as np
from PIL import Image, ImageChops, ImageOps
from model_catalog import MODELS, REPOSITORIES, check_models, offline_environment, native_model_path


class EasyOCRBackend:
    def __init__(self, device="cpu"):
        check_models("easyocr")
        offline_environment()
        import torch
        import easyocr
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = "cuda" if device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
        if device == "cuda" and self.device != "cuda":
            raise RuntimeError("CUDA недоступна в установленном PyTorch. Выберите CPU или Авто.")
        self.reader = easyocr.Reader(
            ["ru", "en"], gpu=self.device == "cuda", model_storage_directory=str(MODELS),
            user_network_directory=str(MODELS / "user_network"), download_enabled=False, verbose=False,
        )

    def read(self, image):
        raw = self.reader.readtext(np.asarray(image), detail=1, paragraph=False, workers=0)
        return [([[float(x), float(y)] for x, y in box], text, float(conf)) for box, text, conf in raw]


class PPOCRv5Backend:
    def __init__(self, device="cpu"):
        check_models("ppocrv5")
        offline_environment()
        from paddleocr import PaddleOCR
        import paddle
        self.device = "gpu:0" if device in ("auto", "cuda") and paddle.is_compiled_with_cuda() else "cpu"
        if device == "cuda" and self.device == "cpu":
            raise RuntimeError("GPU недоступен в установленном PaddlePaddle. Выберите CPU или Авто.")
        self.reader = PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_detection_model_dir=native_model_path(REPOSITORIES["detector"][1]),
            text_recognition_model_name="eslav_PP-OCRv5_mobile_rec",
            text_recognition_model_dir=native_model_path(REPOSITORIES["recognizer"][1]),
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False, device=self.device, cpu_threads=4,
            enable_mkldnn=False,
        )

    def read(self, image):
        results = self.reader.predict(np.asarray(image)[:, :, ::-1].copy())
        lines = []
        for result in results:
            for box, text, confidence in zip(result["rec_polys"], result["rec_texts"], result["rec_scores"]):
                lines.append(([[float(x), float(y)] for x, y in box], text, float(confidence)))
        return lines


class PaddleOCRVLBackend:
    def __init__(self, device="cpu"):
        check_models("paddleocrvl")
        offline_environment()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.utils import logging
        logging.disable_progress_bar()
        torch.set_num_threads(4)
        self.device = "cuda" if device in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
        if device == "cuda" and self.device == "cpu":
            raise RuntimeError("CUDA недоступна в установленном PyTorch. Выберите CPU или Авто.")
        self.orientation_reader = None
        folder = str(REPOSITORIES["vl"][1])
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            folder, local_files_only=True, dtype=dtype, attn_implementation="eager",
        ).to(self.device).eval()

    def read_orientation(self, image):
        if self.orientation_reader is None:
            self.orientation_reader = PPOCRv5Backend("cpu")
        return self.orientation_reader.read(image)

    def read(self, image):
        import torch
        difference = ImageChops.difference(image, Image.new("RGB", image.size, "white")).convert("L")
        bounds = difference.point(lambda value: 255 if value > 12 else 0).getbbox()
        if bounds:
            image = ImageOps.expand(image.crop(bounds), border=24, fill="white")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "OCR:"},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", images_kwargs={"size": {
                "shortest_edge": 112896,
                "longest_edge": 1280 * 28 * 28,
            }},
        ).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False, use_cache=True)
        tokens = generated[0][inputs["input_ids"].shape[-1]:]
        text = self.processor.decode(tokens, skip_special_tokens=True).strip()
        if len(tokens) >= 1024:
            raise RuntimeError("Ответ VL превысил 1024 токена. Разделите изображение на меньшие фрагменты.")
        return [(None, text, None)] if text else []


def create_backend(engine, device):
    classes = {"easyocr": EasyOCRBackend,
               "ppocrv5": PPOCRv5Backend,
               "paddleocrvl": PaddleOCRVLBackend
               }
    try:
        return classes[engine](device)
    except ImportError as error:
        raise RuntimeError("Не установлены библиотеки выбранного движка. Выполните: python -m pip install -r requirements.txt") from error

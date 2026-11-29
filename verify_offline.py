import json
import argparse
import socket
import time
import unicodedata
from unittest.mock import patch
from ocr_engine import OCR, ROOT
from model_catalog import ENGINES


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def no_network(*args, **kwargs):
    raise AssertionError("Попытка сетевого подключения во время офлайн-проверки")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=list(ENGINES), default="easyocr")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--samples", nargs="+")
    args = parser.parse_args()
    expected = normalize((ROOT / "samples" / "expected.txt").read_text(encoding="utf-8"))
    cases = [("printed", "basic"), ("tilted_23", "advanced"),
             ("sideways_90", "advanced"), ("upside_down_180", "advanced"),
             ("tilted_minus37", "advanced"), ("blank", "advanced")]
    if args.samples:
        known = {name for name, _ in cases}
        if set(args.samples) - known:
            parser.error("Unknown sample name")
        cases = [(name, mode) for name, mode in cases if name in args.samples]
    report = []
    with patch.object(socket.socket, "connect", no_network), \
         patch.object(socket.socket, "connect_ex", no_network), \
         patch.object(socket, "create_connection", no_network):
        engine = OCR(args.engine, args.device)
        for name, mode in cases:
            started = time.perf_counter()
            result = engine.recognize(ROOT / "samples" / f"{name}.png", mode)
            result.save(ROOT / "outputs" / args.engine / name)
            cer = distance(expected, normalize(result.text)) / len(expected) if name != "blank" else None
            passed = (not result.lines) if name == "blank" else cer <= .15
            row = {"sample": name, "engine": args.engine, "device": result.device,
                   "mode": mode, "correction": result.correction,
                   "seconds": round(time.perf_counter() - started, 2), "cer": cer,
                   "passed": passed, "text": result.text}
            report.append(row)
            print(json.dumps(row, ensure_ascii=True), flush=True)
    target = ROOT / "outputs" / args.engine / "verification.json"
    target.write_text(json.dumps({"network_blocked": True, "cases": report},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(row["passed"] for row in report), "Некоторые примеры не прошли проверку; см. outputs/verification.json"
    print("PASS: все примеры распознаны при заблокированных сетевых подключениях.")


if __name__ == "__main__":
    main()

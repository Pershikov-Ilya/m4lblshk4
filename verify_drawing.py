from types import SimpleNamespace
import socket
import runtime_setup  # Must precede tkinter.
import tkinter as tk
from unittest.mock import patch
from PIL import Image, ImageChops
from drawing import DrawingDialog
from ocr_engine import OCR, ROOT, open_image


def main():
    root = tk.Tk()
    root.withdraw()
    accepted = []
    dialog = DrawingDialog(root, accepted.append)
    dialog.withdraw()
    try:
        dialog.begin(SimpleNamespace(x=40, y=50))
        dialog.move(SimpleNamespace(x=100, y=50))
        dialog.end(SimpleNamespace(x=100, y=90))
        assert dialog.image.getpixel((140, 100)) == (0, 0, 0), "Штрих не попал в изображение"
        first = dialog.image.copy()
        dialog.begin(SimpleNamespace(x=200, y=200))
        dialog.end(SimpleNamespace(x=210, y=210))
        dialog.undo()
        assert ImageChops.difference(first, dialog.image).getbbox() is None, "Отмена повредила предыдущий штрих"
        dialog.clear()
        assert not dialog.strokes and dialog.image.getextrema() == ((255, 255),) * 3
        with patch("drawing.messagebox.showinfo") as message:
            dialog.accept()
            assert message.called and not accepted, "Пустой холст передан на распознавание"
        dialog.begin(SimpleNamespace(x=70, y=60))
        dialog.end(SimpleNamespace(x=120, y=60))
        dialog.accept()
        assert len(accepted) == 1
        prepared = open_image(accepted[0])
        assert ImageChops.difference(prepared, accepted[0]).getbbox() is None
        # Исходное изображение после подготовки остаётся доступно для повторного OCR.
        accepted[0].getpixel((0, 0))
        print("PASS: drawing, undo, clear, empty input, transfer in memory", flush=True)
    finally:
        root.destroy()

    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network connection")

    with patch.object(socket.socket, "connect", no_network), \
         patch.object(socket.socket, "connect_ex", no_network), \
         patch.object(socket, "create_connection", no_network):
        with Image.open(ROOT / "samples" / "printed.png") as source:
            result = OCR().recognize(source, "basic")
            assert "Python" in result.text and "12345" in result.text
            source.getpixel((0, 0))
    print("PASS: offline OCR of an in-memory image")


if __name__ == "__main__":
    main()

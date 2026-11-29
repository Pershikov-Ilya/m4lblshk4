import argparse
import runtime_setup  # Must precede tkinter.
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch
import gui
from model_catalog import ROOT, ENGINES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=list(ENGINES), default="ppocrv5")
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    failures = []
    finished = []

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def fail(message):
        failures.append(str(message))
        root.destroy()

    def inspect_result():
        try:
            all_widgets = list(widgets(root))
            text = next(widget for widget in all_widgets if isinstance(widget, tk.Text))
            if "12345" in text.get("1.0", "end"):
                selectors = [widget for widget in all_widgets if isinstance(widget, ttk.Combobox)]
                assert all(str(widget.cget("state")) == "readonly" for widget in selectors)
                finished.append(True)
                root.destroy()
                return
            root.after(100, inspect_result)
        except Exception as error:
            fail(error)

    def start_check():
        try:
            all_widgets = list(widgets(root))
            selectors = [widget for widget in all_widgets if isinstance(widget, ttk.Combobox)]
            assert tuple(selectors[0]["values"]) == tuple(ENGINES.values())
            selectors[0].set(ENGINES[args.engine])
            selectors[1].set("CPU")
            next(widget for widget in all_widgets if isinstance(widget, ttk.Radiobutton)
                 and widget.cget("value") == "basic").invoke()
            buttons = {str(widget.cget("text")): widget for widget in all_widgets if isinstance(widget, ttk.Button)}
            buttons["Открыть изображение"].invoke()
            buttons["Распознать"].invoke()
            root.after(100, inspect_result)
        except Exception as error:
            fail(error)

    root.after(100, start_check)
    root.after(120000, lambda: fail("GUI recognition timed out"))
    with patch("gui.tk.Tk", return_value=root), \
         patch("gui.filedialog.askopenfilename", return_value=str(ROOT / "samples" / "printed.png")), \
         patch("gui.messagebox.showerror", side_effect=lambda title, message: fail(message)):
        gui.run()
    if failures or not finished:
        raise AssertionError(failures or ["GUI did not finish recognition"])
    print(f"PASS: GUI model selection and recognition ({args.engine})")


if __name__ == "__main__":
    main()

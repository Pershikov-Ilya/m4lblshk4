import queue
import os
import sys
from pathlib import Path
import threading
import runtime_setup  # Configure Tcl before importing tkinter.

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from ocr_engine import OCR
from model_catalog import ENGINES


def run():
    root = tk.Tk()
    root.title("Локальное OCR — изображения и рисование текста")
    root.geometry("1120x760")
    root.minsize(850, 600)
    events = queue.Queue()
    state = {"source": None, "engine": None, "engine_key": None, "result": None, "busy": False}
    mode = tk.StringVar(value="advanced")
    engine_choice = tk.StringVar(value=ENGINES["ppocrv5"])
    device_choice = tk.StringVar(value="Авто")
    status = tk.StringVar(value="Выберите модель, откройте изображение или нарисуйте текст. Обработка выполняется локально.")
    paper, ink, accent = "#ffffff", "#172f38", "#106b5e"
    root.configure(bg="#edf2f1")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10))
    style.configure("TFrame", background=paper)
    style.configure("TLabel", background=paper, foreground=ink)
    style.configure("TRadiobutton", background=paper, foreground=ink)
    style.configure("Heading.TLabel", font=("Segoe UI", 14, "bold"))
    style.configure("TButton", padding=(10, 7))
    style.configure("Accent.TButton", background=accent, foreground="white")
    style.map("Accent.TButton", background=[("disabled", "#637975"), ("active", "#095449")],
              foreground=[("disabled", "white")])
    bar = tk.Frame(root, bg=ink, padx=16, pady=12)
    bar.pack(fill="x")
    tk.Label(bar, text="Локальное OCR", font=("Segoe UI", 17, "bold"), bg=ink,
             fg="white").pack(side="left", padx=(0, 18))
    settings = ttk.Frame(root, padding=12)
    settings.pack(fill="x", padx=16, pady=(12, 6))
    models_bar = ttk.Frame(settings)
    models_bar.pack(fill="x")
    options = ttk.Frame(settings)
    options.pack(fill="x", pady=(10, 0))
    ttk.Label(options, text="Режим").pack(side="left")
    ttk.Label(models_bar, text="Модель:").pack(side="left", padx=(0, 8))
    model_selector = ttk.Combobox(models_bar, values=list(ENGINES.values()), textvariable=engine_choice,
                                 state="readonly", width=40)
    model_selector.pack(side="left")
    ttk.Label(models_bar, text="Устройство:").pack(side="left", padx=(18, 8))
    device_selector = ttk.Combobox(models_bar, values=["Авто", "CPU", "GPU (CUDA)"],
                                  textvariable=device_choice, state="readonly", width=14)
    device_selector.pack(side="left")
    body = ttk.Panedwindow(root, orient="horizontal")
    body.pack(fill="both", expand=True, padx=16, pady=6)
    left = ttk.Frame(body, padding=14)
    right = ttk.Frame(body, padding=14)
    body.add(left, weight=1)
    body.add(right, weight=1)
    ttk.Label(left, text="Изображение", style="Heading.TLabel").pack(anchor="w", pady=(0, 10))
    ttk.Label(right, text="Распознанный текст", style="Heading.TLabel").pack(anchor="w", pady=(0, 10))
    preview = tk.Label(left, bg="#eef4f2", fg="#435d60", text="Изображение не выбрано")
    preview.pack(fill="both", expand=True)
    scroll = ttk.Scrollbar(right)
    scroll.pack(side="right", fill="y")
    output = tk.Text(right, wrap="word", font=("Segoe UI", 12), padx=6, pady=4, width=1,
                     fg=ink, bg=paper, relief="flat", yscrollcommand=scroll.set, state="disabled")
    scroll.configure(command=output.yview)
    output.pack(fill="both", expand=True)
    footer = ttk.Frame(root, padding=(16, 8))
    footer.pack(fill="x")
    progress = ttk.Progressbar(footer, mode="indeterminate", length=80)
    ttk.Label(footer, textvariable=status, wraplength=710).pack(side="left", fill="x", expand=True)

    def show(image):
        copy = image.copy()
        copy.thumbnail((520, 580), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(copy)
        preview.configure(image=photo, text="")
        preview.image = photo

    def choose():
        path = filedialog.askopenfilename(filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Все файлы", "*.*")])
        if path:
            try:
                from ocr_engine import open_image
                show(open_image(path))
                set_source(path, path)
            except Exception as error:
                messagebox.showerror("Не удалось открыть изображение", str(error))

    def set_source(source, label):
        state.update(source=source, result=None)
        save_button.configure(state="disabled")
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.configure(state="disabled")
        status.set(label)

    def draw():
        from drawing import DrawingDialog

        def accept(image):
            set_source(image, "Текст, нарисованный мышью")
            show(image)
            recognize()

        DrawingDialog(root, accept)

    def recognize():
        if state["source"] is None:
            messagebox.showinfo("Изображение", "Выберите изображение или нарисуйте текст.")
            return
        source, selected_mode = state["source"], mode.get()
        selected_engine = next(key for key, label in ENGINES.items() if label == engine_choice.get())
        selected_device = {"Авто": "auto", "CPU": "cpu", "GPU (CUDA)": "cuda"}[device_choice.get()]
        progress.pack(side="right")
        progress.start(14)
        state["busy"] = True
        for widget in controls:
            widget.configure(state="disabled")
        save_button.configure(state="disabled")
        status.set("Загрузка локальных моделей…")

        def worker():
            try:
                key = (selected_engine, selected_device)
                if state["engine"] is None or state["engine_key"] != key:
                    import gc
                    state["engine"] = None
                    state["engine_key"] = None
                    gc.collect()
                    state["engine"] = OCR(selected_engine, selected_device)
                    state["engine_key"] = key
                result = state["engine"].recognize(source, selected_mode, lambda text: events.put(("status", text)))
                events.put(("result", result))
            except Exception as error:
                events.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def save():
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Текст UTF-8 и файлы JSON/PNG", "*.txt")])
        if path:
            try:
                state["result"].save(path)
                status.set("Сохранены TXT, JSON и PNG с рамками: " + path)
            except Exception as error:
                messagebox.showerror("Ошибка сохранения", str(error))

    open_button = ttk.Button(bar, text="Открыть изображение", command=choose)
    open_button.pack(side="left", padx=(0, 12))
    draw_button = ttk.Button(bar, text="Нарисовать текст", command=draw)
    draw_button.pack(side="left")
    basic = ttk.Radiobutton(options, text="Печатный текст", variable=mode, value="basic")
    basic.pack(side="left", padx=8)
    advanced = ttk.Radiobutton(options, text="Текст под углом", variable=mode, value="advanced")
    advanced.pack(side="left", padx=8)
    start_button = ttk.Button(bar, text="Распознать", style="Accent.TButton", command=recognize)
    start_button.pack(side="left", padx=12)
    save_button = ttk.Button(bar, text="Сохранить", command=save, state="disabled")
    save_button.pack(side="right")
    controls = (open_button, draw_button, basic, advanced, start_button, model_selector, device_selector)

    def poll():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == "status":
                    status.set(value)
                    continue
                progress.stop()
                progress.pack_forget()
                state["busy"] = False
                for widget in controls:
                    widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
                if kind == "error":
                    status.set("Ошибка распознавания")
                    messagebox.showerror("Ошибка", value)
                    if state["result"] is not None:
                        save_button.configure(state="normal")
                else:
                    state["result"] = value
                    show(value.annotated())
                    output.configure(state="normal")
                    output.delete("1.0", "end")
                    output.insert("end", value.text or "Текст не найден.")
                    output.configure(state="disabled")
                    confidence = f"{value.confidence:.1%}" if value.confidence is not None else "недоступна"
                    status.set(f"{ENGINES[value.engine]} · {value.device}. Коррекция: {value.correction:g}°. Уверенность: {confidence}.")
                    save_button.configure(state="normal")
        except queue.Empty:
            pass
        root.after(100, poll)

    root.after(100, poll)
    root.mainloop()

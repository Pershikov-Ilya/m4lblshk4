import runtime_setup  # Must precede tkinter.
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw


class DrawingDialog(tk.Toplevel):
    WIDTH, HEIGHT, SCALE = 840, 380, 2

    def __init__(self, parent, on_accept):
        super().__init__(parent)
        self.title("Нарисовать текст")
        self.resizable(False, False)
        self.transient(parent)
        self.on_accept = on_accept
        self.strokes = []
        self.current = None
        self.width = tk.IntVar(value=4)
        self.image = self._blank()
        ttk.Label(self, text="Зажмите левую кнопку мыши и пишите. Лучше — крупными отдельными печатными буквами.",
                  padding=12).pack(anchor="w")
        toolbar = ttk.Frame(self, padding=(12, 0, 12, 10))
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Толщина кисти:").pack(side="left")
        tk.Scale(toolbar, from_=2, to=16, orient="horizontal", variable=self.width,
                 length=160).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Отменить штрих", command=self.undo).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Очистить", command=self.clear).pack(side="left")
        self.canvas = tk.Canvas(self, width=self.WIDTH, height=self.HEIGHT, background="white",
                                highlightthickness=1, highlightbackground="#999999", cursor="pencil")
        self.canvas.pack(padx=12, pady=4)
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.end)
        actions = ttk.Frame(self, padding=12)
        actions.pack(fill="x")
        ttk.Button(actions, text="Распознать рисунок", command=self.accept).pack(side="right")
        ttk.Button(actions, text="Отмена", command=self.destroy).pack(side="right", padx=10)
        self.bind("<Control-z>", lambda event: self.undo())
        self.bind("<Escape>", lambda event: self.destroy())
        self.grab_set()

    def _blank(self):
        return Image.new("RGB", (self.WIDTH * self.SCALE, self.HEIGHT * self.SCALE), "white")

    def _point(self, event):
        return (max(0, min(self.WIDTH - 1, event.x)),
                max(0, min(self.HEIGHT - 1, event.y)))

    def _segment(self, start, finish, width):
        x, y = finish
        radius = width / 2
        self.canvas.create_line(*start, *finish, fill="black", width=width, capstyle="round")
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                fill="black", outline="black", width=0)
        draw = ImageDraw.Draw(self.image)
        a = tuple(round(value * self.SCALE) for value in start)
        b = tuple(round(value * self.SCALE) for value in finish)
        thickness = width * self.SCALE
        draw.line([a, b], fill="black", width=thickness)
        r = thickness / 2
        draw.ellipse((b[0] - r, b[1] - r, b[0] + r, b[1] + r), fill="black")

    def begin(self, event):
        point = self._point(event)
        self.current = {"width": self.width.get(), "points": [point]}
        self.strokes.append(self.current)
        self._segment(point, point, self.current["width"])

    def move(self, event):
        if self.current is None:
            return
        point = self._point(event)
        self._segment(self.current["points"][-1], point, self.current["width"])
        self.current["points"].append(point)

    def end(self, event):
        self.move(event)
        self.current = None

    def clear(self):
        self.current = None
        self.strokes.clear()
        self.image = self._blank()
        self.canvas.delete("all")

    def undo(self):
        self.current = None
        if not self.strokes:
            return
        self.strokes.pop()
        self.image = self._blank()
        self.canvas.delete("all")
        for stroke in self.strokes:
            previous = stroke["points"][0]
            self._segment(previous, previous, stroke["width"])
            for point in stroke["points"][1:]:
                self._segment(previous, point, stroke["width"])
                previous = point

    def accept(self):
        if not self.strokes:
            messagebox.showinfo("Пустой холст", "Сначала напишите текст на холсте.", parent=self)
            return
        image = self.image.copy()
        self.destroy()
        self.on_accept(image)

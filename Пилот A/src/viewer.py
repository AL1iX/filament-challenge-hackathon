import argparse
import csv
from math import hypot
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageTk

from dataset import read_sequence
from predict import read_stack, segment_frame, write_mask


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT.parent / "Датасеты" / "real-motility-assay" / "motility_assay_sequence_01.tif"
DEMO_MASK = ROOT / "результаты" / "real_base.tif"
DATASETS = ROOT.parent / "Датасеты"
REFERENCE = "Эталон"
PREDICTION = "Базовая модель"
EXTERNAL = "Маска из файла"
PANEL = "#19232d"
BACKGROUND = "#111921"
LINE = "#30404e"
TEXT = "#eef3f6"
MUTED = "#a9bac7"
CURRENT = "#62e5db"
PREVIOUS = "#ffb36b"
MARK = "#ffeea4"


def load_mask(path, shape):
    mask = read_stack(path)
    if mask.shape != shape:
        raise ValueError(f"Размеры TIFF различаются: кадры {shape}, маска {mask.shape}")
    return mask > 0


def display_range(frames):
    # One intensity mapping for the complete stack preserves brightness changes over time.
    low, high = np.percentile(frames[:, ::2, ::2], (35, 99.8))
    return float(low), float(max(high, low + 1))


def frame_image(frame, low, high, current=None, previous=None):
    gray = np.uint8(np.clip((frame.astype(np.float32) - low) * 255 / (high - low), 0, 255))
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    for mask, color in ((previous, (255, 166, 87)), (current, (55, 233, 217))):
        if mask is not None:
            rgb[mask] = 0.4 * rgb[mask] + 0.6 * np.asarray(color)
    return Image.fromarray(rgb)


def motion_rows(points):
    rows = []
    previous = None
    for frame, (x, y) in sorted(points.items()):
        if previous is None:
            rows.append((frame, x, y, "", "", ""))
        else:
            old_frame, old_x, old_y = previous
            distance = hypot(x - old_x, y - old_y)
            delta_frames = frame - old_frame
            rows.append((frame, x, y, delta_frames, round(distance, 3), round(distance / delta_frames, 3)))
        previous = frame, x, y
    return rows


def configure_theme(root):
    root.configure(background=BACKGROUND)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PANEL, foreground=TEXT, font=("Arial", 12))
    style.configure("TFrame", background=PANEL)
    style.configure("Header.TFrame", background=BACKGROUND)
    style.configure("Header.TLabel", background=BACKGROUND, foreground=TEXT, font=("Arial", 22, "bold"))
    style.configure("Title.TLabel", font=("Arial", 15, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Value.TLabel", foreground=CURRENT, font=("Arial", 17, "bold"))
    style.configure("TButton", background=LINE, bordercolor=LINE, padding=(9, 6), relief="flat")
    style.map("TButton", background=[("active", "#405462"), ("disabled", PANEL)])
    style.configure("Accent.TButton", background=CURRENT, foreground="#10232a", font=("Arial", 12, "bold"))
    style.map("Accent.TButton", background=[("active", "#9cf1e8")])
    style.configure("TCheckbutton", indicatorcolor=BACKGROUND)
    style.map("TCheckbutton", indicatorcolor=[("selected", CURRENT)], background=[("active", PANEL)])
    style.configure("Horizontal.TScale", troughcolor=BACKGROUND, background=LINE, bordercolor=PANEL)
    style.configure("Treeview", background=BACKGROUND, foreground=TEXT, fieldbackground=BACKGROUND, rowheight=23)
    style.configure("Treeview.Heading", foreground=MUTED, background=LINE)


class Viewer:
    def __init__(self, root, source, mask_path):
        self.root = root
        self.root.title("Филаменты · покадровый просмотр")
        self.root.geometry("1120x780")
        self.root.minsize(910, 740)
        configure_theme(root)

        self.frames = None
        self.mask = None
        self.masks = {}
        self.path = None
        self.record_directory = DATASETS
        self.points = {}
        self.photo = None
        self.bounds = None
        self.play_job = None
        self.draw_job = None
        self.segment_job = None
        self.index = tk.IntVar(value=0)
        self.show_mask = tk.BooleanVar(value=True)
        self.show_previous = tk.BooleanVar(value=False)
        self.frame_label = tk.StringVar(value="—")
        self.file_label = tk.StringVar(value="Открой запись")
        self.mask_layer = tk.StringVar()
        self.segment_label = tk.StringVar()
        self.motion_label = tk.StringVar(value="Нет отметок")

        self.build()
        root.bind("<Left>", lambda event: self.step(-1))
        root.bind("<Right>", lambda event: self.step(1))
        if source is not None:
            self.open_stack(source)
            if mask_path is not None and self.frames is not None:
                self.open_mask(mask_path)

    def build(self):
        header = ttk.Frame(self.root, style="Header.TFrame", padding=(18, 13))
        header.pack(fill="x")
        ttk.Label(header, text="Просмотр филаментов", style="Header.TLabel").pack(side="left")
        ttk.Button(header, text="Открыть запись", command=self.open_stack).pack(side="right")
        ttk.Button(header, text="Открыть маску", command=self.open_mask).pack(side="right", padx=(0, 8))

        body = ttk.Frame(self.root, padding=12)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        ttk.Label(body, textvariable=self.file_label, style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 9))
        self.canvas = tk.Canvas(body, bg="#0b1014", highlightthickness=1, highlightbackground=LINE)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        self.canvas.bind("<Configure>", self.schedule_draw)
        self.canvas.bind("<Button-1>", self.mark)

        navigation = ttk.Frame(body)
        navigation.grid(row=2, column=0, sticky="ew", padx=(0, 16), pady=(10, 0))
        ttk.Button(navigation, text="‹", width=3, command=lambda: self.step(-1)).pack(side="left")
        self.play_button = ttk.Button(navigation, text="Пуск", command=self.toggle_play, style="Accent.TButton", width=7)
        self.play_button.pack(side="left", padx=5)
        ttk.Button(navigation, text="›", width=3, command=lambda: self.step(1)).pack(side="left")
        self.slider = ttk.Scale(navigation, orient="horizontal", from_=0, to=1, command=self.seek)
        self.slider.pack(side="left", padx=9, fill="x", expand=True)
        ttk.Label(navigation, textvariable=self.frame_label, width=19, anchor="e").pack(side="right")

        side = ttk.Frame(body, padding=(12, 4))
        side.grid(row=0, column=1, rowspan=3, sticky="ns", padx=(0, 2))
        ttk.Label(side, text="Отображение", style="Title.TLabel").pack(anchor="w", pady=(0, 7))
        self.mask_toggle = ttk.Checkbutton(side, text="Текущая маска", variable=self.show_mask, command=self.draw)
        self.mask_toggle.pack(anchor="w")
        self.previous_toggle = ttk.Checkbutton(side, text="Маска предыдущего кадра", variable=self.show_previous, command=self.draw)
        self.previous_toggle.pack(anchor="w", pady=(3, 5))
        self.mask_selector = ttk.Combobox(side, textvariable=self.mask_layer, state="readonly", width=22)
        self.mask_selector.pack(fill="x", pady=(1, 5))
        self.mask_selector.bind("<<ComboboxSelected>>", self.select_mask)
        actions = ttk.Frame(side)
        actions.pack(fill="x")
        self.segment_button = ttk.Button(actions, text="Рассчитать маску", command=self.run_segmentation)
        self.segment_button.pack(side="left")
        self.save_button = ttk.Button(actions, text="Сохранить TIFF…", command=self.save_prediction)
        self.save_button.pack(side="right", padx=(4, 0))
        ttk.Label(side, textvariable=self.segment_label, style="Muted.TLabel").pack(anchor="w")
        ttk.Button(side, text="Автоконтраст стека", command=self.auto_contrast).pack(anchor="w", pady=(8, 2))
        ttk.Label(side, text="Усиление яркости", style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        self.gain = ttk.Scale(side, orient="horizontal", from_=0.3, to=3, command=lambda _: self.schedule_draw())
        self.gain.set(1)
        self.gain.pack(fill="x", pady=(0, 5))
        ttk.Separator(side).pack(fill="x", pady=12)
        ttk.Label(side, text="Ручная траектория", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            side, text="Щёлкай по одной и той же точке нити на последовательных кадрах.",
            wraplength=248, style="Muted.TLabel", justify="left",
        ).pack(anchor="w", pady=(4, 8))
        ttk.Label(side, textvariable=self.motion_label, style="Value.TLabel", wraplength=248).pack(anchor="w", pady=(0, 8))
        self.table = ttk.Treeview(side, columns=("frame", "x", "y", "step"), show="headings", height=5, selectmode="none")
        for column, title, column_width in (("frame", "Кадр", 55), ("x", "X", 45), ("y", "Y", 45), ("step", "Шаг, px", 80)):
            self.table.heading(column, text=title)
            self.table.column(column, width=column_width, anchor="center", stretch=False)
        self.table.pack(fill="x")
        buttons = ttk.Frame(side)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Убрать точку", command=self.remove_point).pack(side="left")
        ttk.Button(buttons, text="Сбросить", command=self.clear_points).pack(side="right")
        ttk.Button(side, text="Сохранить CSV", command=self.export).pack(fill="x", pady=(8, 0))
        ttk.Label(side, text="← →  Листать кадры", style="Muted.TLabel").pack(anchor="w", pady=(12, 0))
        self.update_availability()

    def update_availability(self):
        self.slider.state(("!disabled",) if self.frames is not None else ("disabled",))
        playable = self.frames is not None and len(self.frames) > 1
        self.play_button.state(("!disabled",) if playable else ("disabled",))
        state = ("!disabled",) if self.mask is not None else ("disabled",)
        self.mask_toggle.state(state)
        self.previous_toggle.state(state)
        self.mask_selector.configure(values=tuple(self.masks))
        self.mask_selector.state(("!disabled",) if self.masks else ("disabled",))
        can_segment = self.frames is not None and self.segment_job is None
        self.segment_button.state(("!disabled",) if can_segment else ("disabled",))
        self.save_button.state(("!disabled",) if PREDICTION in self.masks else ("disabled",))

    def open_stack(self, path=None):
        if path is None:
            filename = filedialog.askopenfilename(
                initialdir=self.record_directory,
                filetypes=[("Записи ZIP и TIFF", ("*.zip", "*.tif", "*.tiff")), ("Все файлы", "*")],
            )
            if not filename:
                return
            path = Path(filename)
            self.record_directory = path.parent
        if self.points and not messagebox.askyesno("Смена записи", "Открыть новую запись и сбросить текущие отметки?"):
            return
        try:
            frames, reference = read_sequence(path)
        except (BadZipFile, KeyError, OSError, ValueError, IndexError) as error:
            messagebox.showerror("Не удалось открыть запись", str(error))
            return

        self.pause()
        if self.segment_job is not None:
            self.root.after_cancel(self.segment_job)
            self.segment_job = None
        self.frames, self.path, self.mask = frames, path, None
        self.masks.clear()
        self.points.clear()
        self.file_label.set(path.name)
        self.segment_label.set("")
        self.slider.configure(to=max(1, len(frames) - 1))
        self.low, self.high = display_range(frames)
        self.gain.set(1)
        self.set_index(0)
        self.update_table()
        self.mask_layer.set("")
        if reference is not None:
            self.add_mask(REFERENCE, reference)
        else:
            self.update_availability()

    def open_mask(self, path=None):
        if self.frames is None:
            messagebox.showinfo("Маска", "Сначала открой запись.")
            return
        if path is None:
            filename = filedialog.askopenfilename(filetypes=[("TIFF", "*.tif *.tiff"), ("Все файлы", "*")])
            if not filename:
                return
            path = Path(filename)
        try:
            mask = load_mask(path, self.frames.shape)
        except (OSError, ValueError, IndexError) as error:
            messagebox.showerror("Не удалось открыть маску", str(error))
            return
        self.add_mask(EXTERNAL, mask)

    def add_mask(self, name, mask):
        self.masks[name] = mask
        self.mask_layer.set(name)
        self.select_mask()

    def select_mask(self, _event=None):
        self.mask = self.masks[self.mask_layer.get()]
        self.show_mask.set(True)
        self.update_availability()
        self.draw()

    def run_segmentation(self):
        prediction = np.empty(self.frames.shape, dtype=bool)
        frame_count = len(prediction)

        def segment_next(index):
            try:
                prediction[index] = segment_frame(self.frames[index])
            except (ValueError, RuntimeError) as error:
                self.segment_job = None
                self.segment_label.set("")
                self.update_availability()
                messagebox.showerror("Не удалось рассчитать маску", str(error))
                return
            done = index + 1
            if done == frame_count:
                self.segment_job = None
                self.segment_label.set(f"Готово · {frame_count} кадр(ов)")
                self.add_mask(PREDICTION, prediction)
            else:
                self.segment_label.set(f"Расчёт · {done} / {frame_count}")
                self.segment_job = self.root.after(1, segment_next, done)

        self.segment_label.set(f"Расчёт · 0 / {frame_count}")
        self.segment_job = self.root.after(1, segment_next, 0)
        self.update_availability()

    def save_prediction(self):
        name = filedialog.asksaveasfilename(
            defaultextension=".tif", initialfile=self.path.stem + "_prediction.tif",
            filetypes=[("TIFF", ("*.tif", "*.tiff"))],
        )
        if not name:
            return
        destination = Path(name)
        if destination.resolve() == self.path.resolve():
            messagebox.showerror("Сохранение маски", "Выбери другое имя, чтобы сохранить исходную запись.")
            return
        try:
            write_mask(destination, self.masks[PREDICTION])
        except (OSError, ValueError) as error:
            messagebox.showerror("Не удалось сохранить TIFF", str(error))

    def seek(self, value):
        if self.frames is not None:
            self.index.set(min(round(float(value)), len(self.frames) - 1))
            self.schedule_draw()

    def set_index(self, index):
        if self.frames is not None:
            index = max(0, min(index, len(self.frames) - 1))
            self.index.set(index)
            self.slider.set(index)
            self.schedule_draw()

    def step(self, delta):
        self.pause()
        self.set_index(self.index.get() + delta)
        return "break"

    def toggle_play(self):
        if self.play_job is not None:
            self.pause()
            return
        if self.index.get() == len(self.frames) - 1:
            self.set_index(0)
        self.play_button.configure(text="Пауза")
        self.play_job = self.root.after(140, self.play_tick)

    def play_tick(self):
        if self.index.get() >= len(self.frames) - 1:
            self.pause()
            return
        self.set_index(self.index.get() + 1)
        self.play_job = self.root.after(140, self.play_tick)

    def pause(self):
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        self.play_button.configure(text="Пуск")

    def auto_contrast(self):
        if self.frames is not None:
            self.low, self.high = display_range(self.frames)
            self.gain.set(1)
            self.draw()

    def schedule_draw(self, _event=None):
        if self.draw_job is not None:
            self.root.after_cancel(self.draw_job)
        self.draw_job = self.root.after(12, self.draw)

    def draw(self):
        if self.draw_job is not None:
            self.root.after_cancel(self.draw_job)
            self.draw_job = None
        if self.frames is None:
            return
        frame_id = self.index.get()
        current = self.mask[frame_id] if self.mask is not None and self.show_mask.get() else None
        previous = self.mask[frame_id - 1] if self.mask is not None and frame_id and self.show_previous.get() else None
        frame = self.frames[frame_id]
        high = self.low + (self.high - self.low) / self.gain.get()
        panel = frame_image(frame, self.low, high, current, previous)
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(canvas_width, canvas_height) <= 2:
            return
        scale = min(canvas_width / panel.width, canvas_height / panel.height)
        width, height = max(1, round(panel.width * scale)), max(1, round(panel.height * scale))
        x0, y0 = (canvas_width - width) // 2, (canvas_height - height) // 2
        self.bounds = x0, y0, width, height
        self.photo = ImageTk.PhotoImage(panel.resize((width, height), Image.Resampling.NEAREST))
        self.canvas.delete("all")
        self.canvas.create_image(x0, y0, image=self.photo, anchor="nw")
        self.frame_label.set(f"Кадр {frame_id} / {len(self.frames) - 1}")

        visible = [(k, p) for k, p in sorted(self.points.items()) if k <= frame_id]
        last = None
        for key, (x, y) in visible:
            xp = x0 + (x + 0.5) * width / panel.width
            yp = y0 + (y + 0.5) * height / panel.height
            if last:
                previous_key, old_x, old_y = last
                self.canvas.create_line(old_x, old_y, xp, yp, fill=MARK, width=2,
                                        dash=(5, 3) if key - previous_key > 1 else ())
            radius = 5 if key == frame_id else 3
            self.canvas.create_oval(xp - radius, yp - radius, xp + radius, yp + radius, outline=MARK, width=2)
            last = key, xp, yp

    def mark(self, event):
        if self.frames is None or self.bounds is None:
            return
        x0, y0, width, height = self.bounds
        if not (x0 <= event.x < x0 + width and y0 <= event.y < y0 + height):
            return
        self.pause()
        _, rows, columns = self.frames.shape
        x = int((event.x - x0) * columns / width)
        y = int((event.y - y0) * rows / height)
        self.points[self.index.get()] = x, y
        self.update_table()
        self.draw()

    def remove_point(self):
        self.points.pop(self.index.get(), None)
        self.update_table()
        self.draw()

    def clear_points(self):
        if self.points and messagebox.askyesno("Сброс траектории", "Удалить все текущие отметки?"):
            self.points.clear()
            self.update_table()
            self.draw()

    def update_table(self):
        self.table.delete(*self.table.get_children())
        rows = motion_rows(self.points)
        for frame, x, y, _, distance, _ in rows:
            item = self.table.insert("", "end", values=(frame, x, y, distance))
        if rows:
            self.table.see(item)
        label = "Нет отметок"
        if len(rows) == 1:
            label = "Отметь точку ещё на одном кадре"
        elif len(rows) > 1:
            _, _, _, delta, distance, speed = rows[-1]
            label = f"{distance:.2f} px за {delta} кадр(а)\n{speed:.2f} px/кадр"
        self.motion_label.set(label)

    def export(self):
        if not self.points:
            messagebox.showinfo("CSV", "Добавь хотя бы одну точку.")
            return
        name = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=self.path.stem + "_track.csv",
                                           filetypes=[("CSV", "*.csv")])
        if name:
            try:
                with Path(name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("frame", "x_px", "y_px", "delta_frames", "displacement_px", "speed_px_per_frame"))
                    writer.writerows(motion_rows(self.points))
            except OSError as error:
                messagebox.showerror("Не удалось сохранить CSV", str(error))


def main():
    parser = argparse.ArgumentParser(description="Покадровый просмотр записей и измерение движения филамента")
    parser.add_argument("--input", type=Path, help="TIFF или ZIP синтетической записи")
    parser.add_argument("--mask", type=Path, help="Согласованный по кадрам TIFF маски")
    parser.add_argument("--check", action="store_true", help="Проверить TIFF и маску без открытия окна")
    args = parser.parse_args()
    source = args.input if args.input is not None else DEMO if DEMO.is_file() else None
    mask = args.mask
    if args.input is None and source == DEMO and mask is None and DEMO_MASK.is_file():
        mask = DEMO_MASK
    if args.check:
        if source is None:
            parser.error("Укажи TIFF или ZIP через --input")
        frames, reference = read_sequence(source)
        loaded_mask = load_mask(mask, frames.shape) if mask is not None else reference
        print(f"TIFF: {frames.shape}, {frames.dtype}. Маска: {'совпадает по размеру' if loaded_mask is not None else 'нет'}.")
        return
    root = tk.Tk()
    Viewer(root, source, mask)
    root.mainloop()


if __name__ == "__main__":
    main()

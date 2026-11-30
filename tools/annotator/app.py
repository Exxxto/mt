"""Mouse-operated Russian desktop interface for manual Merge Tactics labels."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageTk, UnidentifiedImageError

from .data import (CATALOG, FIELD_ONLY_UNITS, UNITS, add_annotation, annotation_counts,
                   canvas_to_image,
                   default_workspace, delete_annotation, discover_frames, filtered_record_indices,
                   image_to_canvas, load_annotations_snapshot, make_image_record, new_annotation,
                   normalize_bbox, save_annotations, save_json, update_annotation)
from .export import export_dataset
from .interaction import DragSelection
from .recycle import move_to_recycle_bin


ZONES = {"Поле": "field", "Скамейка": "bench", "Магазин": "shop"}
ZONE_LABELS = {value: key for key, value in ZONES.items()}

def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            pass


class AnnotatorApp:
    def __init__(self, root: tk.Tk | None = None):
        _enable_windows_dpi_awareness()
        self.root = root or tk.Tk()
        self.root.title("Merge Tactics — ручная разметка")
        self.root.geometry("1500x900")
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.workspace = default_workspace()
        self.annotations_path = self.workspace / "annotations.json"
        self.settings_path = self.workspace / "settings.json"
        self.split_manifest_path = self.workspace / "match_splits.json"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.records, self._saved_annotations_hash = load_annotations_snapshot(self.annotations_path)
        self.current_index = 0
        self.current_folder = None
        self.source_image = None
        self.photo = None
        self.canvas_item = None
        self.scale = 1.0
        self.fit_scale = 1.0
        self.zoom = 1.0
        self.origin_x = self.origin_y = 0.0
        self.drag = DragSelection()
        self.drag_annotation = None
        self.drag_mode = None
        self.drag_start = None
        self.drag_original = None
        self.selected_annotation_id = None
        self._updating_list = False
        self.filter_var = tk.StringVar(value="Не размеченные")
        self.zone_var = tk.StringVar(value="Поле")
        self.unit_var = tk.StringVar(value=next(iter(UNITS.values())))
        self.status_var = tk.StringVar(value="Выберите папку с записями или изображениями")
        self.save_status_var = tk.StringVar(value="")
        self.position_var = tk.StringVar(value="Кадр 0 из 0 · всего 0 · завершено 0 · осталось 0")
        self.statistics_window = None
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._zoom_at(event, 1.15))
        self.canvas.bind("<Button-5>", lambda event: self._zoom_at(event, 1 / 1.15))
        self._restore_default_queue()
        self.root.after(150, self._load_saved_selection)

    @property
    def current(self):
        if not self.records or self.current_index not in self._visible_indices():
            return None
        return self.records[self.current_index]


    def _visible_indices(self):
        return filtered_record_indices(self.records, self.filter_var.get())

    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Открыть папку", command=self._open_folder).pack(side="left")
        ttk.Button(toolbar, text="Добавить изображения", command=self._open_folder).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Исходный масштаб", command=self._reset_zoom).pack(side="left")
        ttk.Button(toolbar, text="Статистика", command=self._open_statistics).pack(side="left", padx=6)
        self.filter_box = ttk.Combobox(toolbar, state="readonly", width=18,
                                       values=("Не размеченные", "Размеченные", "Все"),
                                       textvariable=self.filter_var)
        self.filter_box.pack(side="left", padx=6)
        self.filter_box.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())
        ttk.Label(toolbar, textvariable=self.status_var).pack(side="left", padx=12)
        ttk.Label(toolbar, textvariable=self.save_status_var, foreground="#237a35").pack(
            side="right", padx=8)

        content = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        image_frame = ttk.Frame(content)
        image_frame.grid(row=0, column=0, sticky="nsew")
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(image_frame, background="#171a21", highlightthickness=0,
                                cursor="crosshair")
        horizontal = ttk.Scrollbar(image_frame, orient="horizontal", command=self.canvas.xview)
        vertical = ttk.Scrollbar(image_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")

        panel = ttk.Frame(content, width=340, padding=(12, 4))
        panel.grid(row=0, column=1, sticky="nsew")
        panel.grid_propagate(False)
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="Тип объекта").grid(row=0, column=0, sticky="w")
        self.zone_box = ttk.Combobox(panel, state="readonly", values=list(ZONES),
                                     textvariable=self.zone_var)
        self.zone_box.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        self.zone_box.bind("<<ComboboxSelected>>", lambda _event: self._zone_changed())
        ttk.Label(panel, text="Персонаж").grid(row=2, column=0, sticky="w")
        self.unit_box = ttk.Combobox(panel, state="readonly", values=list(UNITS.values()),
                                      textvariable=self.unit_var)
        self.unit_box.grid(row=3, column=0, sticky="ew", pady=(2, 8))
        ttk.Button(panel, text="Сохранить объект", command=self._save_object).grid(
            row=4, column=0, sticky="ew", pady=(4, 10))
        ttk.Label(panel, text="Размеченные объекты", font=("Segoe UI", 10, "bold")).grid(
            row=5, column=0, sticky="w")
        list_frame = ttk.Frame(panel)
        list_frame.grid(row=6, column=0, sticky="nsew", pady=(4, 6))
        panel.rowconfigure(6, weight=1)
        self.object_list = tk.Listbox(list_frame, height=10, exportselection=False,
                                      selectbackground="#147d92", activestyle="none")
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.object_list.yview)
        self.object_list.configure(yscrollcommand=scrollbar.set)
        self.object_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.object_list.bind("<<ListboxSelect>>", self._on_list_select)
        ttk.Button(panel, text="Удалить выбранный объект", command=self._delete_object).grid(
            row=7, column=0, sticky="ew", pady=(2, 4))

        navigation = ttk.Frame(self.root, padding=(8, 2, 8, 8))
        navigation.pack(fill="x")
        ttk.Button(navigation, text="Назад", command=lambda: self._navigate(-1)).pack(side="left")
        ttk.Button(navigation, text="Далее", command=lambda: self._navigate(1)).pack(side="left", padx=5)
        ttk.Button(navigation, text="Готово — кадр размечен", command=self._complete_frame).pack(side="left", padx=5)
        ttk.Button(navigation, text="Удалить кадр", command=self._delete_frame).pack(side="left", padx=5)
        ttk.Label(navigation, textvariable=self.position_var).pack(side="left", padx=12)
        ttk.Button(navigation, text="Открыть папку", command=self._show_folder).pack(side="right")
        ttk.Button(navigation, text="Экспорт YOLO", command=self._export).pack(side="right", padx=6)

    def _zone_changed(self):
        field = self.zone_var.get() == "Поле"
        units = [name for unit, name in UNITS.items()
                 if field or unit not in FIELD_ONLY_UNITS]
        self.unit_box.configure(values=units)
        if self.unit_var.get() not in units:
            self.unit_var.set(units[0])

    def _restore_default_queue(self):
        if self.records:
            return
        default_root = Path(__file__).resolve().parents[2] / "recordings"
        if not default_root.is_dir():
            return
        frames = discover_frames(default_root, deploy_only=True)
        if not frames:
            return
        self.current_folder = default_root
        self._merge_frames(frames)
        self._refresh_position()

    def _load_saved_selection(self):
        try:
            settings = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            settings = {}
        folder = settings.get("source_folder")
        self.current_folder = Path(folder) if folder and Path(folder).is_dir() else None
        image_id = settings.get("last_image_id")
        if image_id:
            self.current_index = next((index for index, row in enumerate(self.records)
                                       if row.get("image_id") == image_id), self.current_index)
        visible = self._visible_indices()
        if visible and self.current_index not in visible:
            self.current_index = visible[0]
        if self.records:
            if self.current_folder is None and self.current:
                self.current_folder = Path(self.current["source_path"]).parent
            self._show_current()

    def _merge_frames(self, frames):
        known = {row.get("image_id") for row in self.records}
        path_to_record = {row.get("source_path", "").casefold(): row for row in self.records}
        added = 0
        for frame in frames:
            path = Path(frame["path"])
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
            except (OSError, UnidentifiedImageError):
                continue
            source = str(path.resolve())
            existing = path_to_record.get(source.casefold())
            if existing:
                continue
            record = make_image_record(source, width, height, frame.get("session_id"),
                                       frame.get("match_id"), frame.get("frame_id"))
            if record["image_id"] in known:
                continue
            self.records.append(record)
            known.add(record["image_id"])
            path_to_record[source.casefold()] = record
            added += 1
        if added:
            self._save_state()
        return added

    def _open_folder(self):
        folder = filedialog.askdirectory(title="Выберите сессию, папку recordings или папку с изображениями")
        if not folder:
            return
        self._load_folder(Path(folder))

    def _load_folder(self, folder: Path):
        folder = folder.resolve()
        has_events = folder.is_file() or any(folder.rglob("events.jsonl"))
        frames = discover_frames(folder, deploy_only=has_events)
        if has_events and not frames and messagebox.askyesno(
                "Кадры DEPLOY не найдены", "Добавить все изображения из выбранной папки?"):
            frames = discover_frames(folder, deploy_only=False)
        if not frames:
            messagebox.showinfo("Изображения не найдены", "В этой папке нет подходящих изображений.")
            return
        self.current_folder = folder if folder.is_dir() else folder.parent
        added = self._merge_frames(frames)
        if added:
            self.current_index = max(0, len(self.records) - added)
            self._show_current()
        self.status_var.set(f"Добавлено кадров: {added}")

    def _save_state(self):
        self.save_status_var.set("")
        try:
            self._saved_annotations_hash = save_annotations(
                self.annotations_path, self.records,
                expected_hash=self._saved_annotations_hash, check_expected=True)
            settings = {"last_image_id": self.current.get("image_id") if self.current else None,
                        "source_folder": str(self.current_folder) if self.current_folder else None}
            save_json(self.settings_path, settings)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            message = f"Ошибка сохранения: {error}"
            self.save_status_var.set(message)
            messagebox.showerror("Ошибка сохранения", f"Не удалось сохранить разметку: {error}")
            return False
        self.save_status_var.set("Все изменения сохранены")
        return True

    def _show_current(self):
        if self.source_image:
            self.source_image.close()
            self.source_image = None
        record = self.current
        if not record:
            self.canvas.delete("all")
            if not self._visible_indices():
                self.canvas.create_text(12, 12, anchor="nw", fill="#f2f2f2",
                                        text="Нет кадров для выбранного фильтра")
            self._refresh_list()
            self._refresh_position()
            return
        try:
            self.source_image = Image.open(record["source_path"]).convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            self.status_var.set(f"Не удалось открыть изображение: {error}")
            return
        self.selected_annotation_id = record.get("draft_annotation_id")
        draft = record.get("draft_bbox")
        if draft is None:
            self.drag = DragSelection()
        self._refresh_list()
        self._refresh_position()
        self.root.after_idle(self._draw)

    def _on_canvas_resize(self, _event=None):
        if self.source_image:
            self._draw()

    def _draw(self):
        record = self.current
        if record is None or self.source_image is None or not self.canvas.winfo_exists():
            return
        view_width = max(1, self.canvas.winfo_width())
        view_height = max(1, self.canvas.winfo_height())
        width, height = self.source_image.size
        self.fit_scale = min(view_width / width, view_height / height)
        self.scale = max(0.01, min(self.fit_scale * self.zoom, 8.0))
        draw_width, draw_height = max(1, round(width * self.scale)), max(1, round(height * self.scale))
        self.origin_x = max(0.0, (view_width - draw_width) / 2)
        self.origin_y = max(0.0, (view_height - draw_height) / 2)
        display = self.source_image.resize((draw_width, draw_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(display)
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, max(view_width, draw_width), max(view_height, draw_height)))
        self.canvas_item = self.canvas.create_image(self.origin_x, self.origin_y, image=self.photo, anchor="nw")
        for annotation in record.get("annotations", []):
            selected = annotation.get("annotation_id") == self.selected_annotation_id
            self._draw_box(annotation["bbox"], self._annotation_label(annotation),
                           "#28f0d0" if selected else "#ffcc38", selected=selected)
        draft = record.get("draft_bbox")
        if draft:
            self._draw_box(draft, "Новый объект", "#28f0ff", selected=True, dashed=True)

    def _draw_box(self, bbox, label, color, *, selected=False, dashed=False):
        x1, y1, x2, y2 = bbox
        a = image_to_canvas(x1, y1, origin_x=self.origin_x, origin_y=self.origin_y, scale=self.scale)
        b = image_to_canvas(x2, y2, origin_x=self.origin_x, origin_y=self.origin_y, scale=self.scale)
        self.canvas.create_rectangle(*a, *b, outline=color, width=3 if selected else 2,
                                     fill=color, stipple="gray25", dash=(5, 3) if dashed else None)
        label_y = max(2, a[1] - 20)
        text_width = max(52, min(280, len(label) * 8 + 12))
        self.canvas.create_rectangle(a[0], label_y, a[0] + text_width, label_y + 20,
                                     fill="#111820", outline=color, width=1)
        self.canvas.create_text(a[0] + 5, label_y + 10, text=label, anchor="w",
                                fill="#ffffff", font=("Segoe UI", 9, "bold"))
        if selected:
            for x, y in ((a[0], a[1]), (b[0], a[1]), (a[0], b[1]), (b[0], b[1])):
                self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4,
                                             fill="#ffffff", outline=color, width=2)

    def _annotation_label(self, annotation):
        name = UNITS.get(annotation.get("unit"), annotation.get("unit", "?"))
        zone = ZONE_LABELS.get(annotation.get("zone"), annotation.get("zone", "?"))
        return f"{name} · {zone}"

    def _canvas_image_point(self, event, *, clamp=True):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        point = canvas_to_image(x, y, origin_x=self.origin_x, origin_y=self.origin_y, scale=self.scale)
        if clamp:
            return (max(0.0, min(self.source_image.width, point[0])),
                    max(0.0, min(self.source_image.height, point[1])))
        return point

    def _annotation_at(self, x, y):
        for annotation in reversed(self.current.get("annotations", [])):
            x1, y1, x2, y2 = annotation["bbox"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return annotation
        return None

    def _resize_mode(self, bbox, point):
        x, y = point
        tolerance = 8 / max(self.scale, 0.01)
        sides = set()
        if abs(x - bbox[0]) <= tolerance:
            sides.add("left")
        elif abs(x - bbox[2]) <= tolerance:
            sides.add("right")
        if abs(y - bbox[1]) <= tolerance:
            sides.add("top")
        elif abs(y - bbox[3]) <= tolerance:
            sides.add("bottom")
        return sides

    def _on_press(self, event):
        if not self.current or self.source_image is None:
            return
        raw = self._canvas_image_point(event, clamp=False)
        if not (0 <= raw[0] <= self.source_image.width and 0 <= raw[1] <= self.source_image.height):
            return
        point = self._canvas_image_point(event)
        annotation = self._annotation_at(*point)
        if annotation:
            self._select_annotation(annotation)
            self.drag_annotation = annotation
            self.drag_start = point
            self.drag_original = list(annotation["bbox"])
            self.drag_mode = self._resize_mode(annotation["bbox"], point) or "move"
        else:
            if self.current.get("draft_bbox"):
                if not messagebox.askyesno("Черновая рамка", "Заменить сохранённую черновую рамку новой?"):
                    return
                self.current.pop("draft_bbox", None)
                self.current.pop("draft_annotation_id", None)
            self.selected_annotation_id = None
            self.drag_annotation = None
            self.drag.start(*point)
        self._draw()

    def _on_drag(self, event):
        if not self.current or self.source_image is None:
            return
        point = self._canvas_image_point(event)
        if self.drag_annotation:
            dx, dy = point[0] - self.drag_start[0], point[1] - self.drag_start[1]
            x1, y1, x2, y2 = self.drag_original
            mode = self.drag_mode
            if mode == "move":
                width, height = x2 - x1, y2 - y1
                x1 = max(0, min(self.source_image.width - width, x1 + dx))
                y1 = max(0, min(self.source_image.height - height, y1 + dy))
                x2, y2 = x1 + width, y1 + height
            else:
                if "left" in mode:
                    x1 = max(0, min(x2 - 1, x1 + dx))
                if "right" in mode:
                    x2 = min(self.source_image.width, max(x1 + 1, x2 + dx))
                if "top" in mode:
                    y1 = max(0, min(y2 - 1, y1 + dy))
                if "bottom" in mode:
                    y2 = min(self.source_image.height, max(y1 + 1, y2 + dy))
            self.drag_annotation["bbox"] = [x1, y1, x2, y2]
        else:
            self.drag.update(*point)
            pending = self.drag.start_point, self.drag.current_point
            if pending and max(abs(pending[1][0] - pending[0][0]),
                               abs(pending[1][1] - pending[0][1])) >= 2 / max(self.scale, 0.01):
                self.current["draft_bbox"] = normalize_bbox(*pending[0], *pending[1],
                                                           self.source_image.width, self.source_image.height)
        self._draw()

    def _on_release(self, event):
        if not self.current or self.source_image is None:
            return
        if self.drag_annotation:
            self.drag_annotation["bbox"] = [round(value, 2) for value in self.drag_annotation["bbox"]]
            self._mark_in_progress()
            self._save_state()
            self.drag_annotation = self.drag_mode = None
            self._draw()
            self._refresh_list()
            return
        if not self.drag.active:
            return
        point = self._canvas_image_point(event)
        self.drag.update(*point)
        bbox = self.drag.finish(self.source_image.width, self.source_image.height,
                                minimum_drag=4 / max(self.scale, 0.01))
        if bbox:
            self.current["draft_bbox"] = list(bbox)
            self.current["draft_annotation_id"] = None
            self._mark_in_progress()
            self.selected_annotation_id = None
            self._save_state()
        else:
            self.current.pop("draft_bbox", None)
        self._draw()

    def _on_wheel(self, event):
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._zoom_at(event, factor)

    def _zoom_at(self, event, factor):
        if self.source_image is None:
            return
        old_point = self._canvas_image_point(event, clamp=False)
        self.zoom = max(1.0, min(8.0, self.zoom * factor))
        self._draw()
        x = self.origin_x + old_point[0] * self.scale - event.x
        y = self.origin_y + old_point[1] * self.scale - event.y
        region = self.canvas.cget("scrollregion").split()
        total_width, total_height = float(region[2]), float(region[3])
        self.canvas.xview_moveto(max(0, x / max(1, total_width)))
        self.canvas.yview_moveto(max(0, y / max(1, total_height)))

    def _reset_zoom(self):
        self.zoom = 1.0
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self._draw()

    def _mark_in_progress(self):
        if self.records and 0 <= self.current_index < len(self.records):
            record = self.records[self.current_index]
            record["status"] = "in_progress"
            record["negative_confirmed"] = False
            if self.filter_var.get() == "Размеченные":
                self.filter_var.set("Не размеченные")
                self._filter_changed()
            self._refresh_position()

    def _save_object(self):
        if not self.current:
            messagebox.showinfo("Нет изображения", "Сначала откройте папку с изображениями.")
            return
        bbox = self.current.get("draft_bbox")
        if bbox:
            previous_id = self.current.get("draft_annotation_id") or self.selected_annotation_id
            annotation = next((row for row in self.current["annotations"]
                              if row.get("annotation_id") == previous_id), None)
            values = self._form_values()
            if annotation:
                update_annotation(self.current, annotation["annotation_id"], **values)
            else:
                annotation = new_annotation(values["unit"], values["zone"], bbox)
                add_annotation(self.current, annotation)
            self.current.pop("draft_bbox", None)
            self.current.pop("draft_annotation_id", None)
            self.current["negative_confirmed"] = False
            self.selected_annotation_id = annotation["annotation_id"]
            self._mark_in_progress()
            self._save_state()
            self._refresh_list()
            self._draw()
            self._refresh_statistics()
            return
        annotation = next((row for row in self.current.get("annotations", [])
                           if row.get("annotation_id") == self.selected_annotation_id), None)
        if not annotation:
            messagebox.showinfo("Нет рамки", "Нарисуйте рамку перетаскиванием мыши, затем сохраните объект.")
            return
        update_annotation(self.current, annotation["annotation_id"], **self._form_values())
        self._mark_in_progress()
        self._save_state()
        self._refresh_list()
        self._draw()
        self._refresh_statistics()

    def _form_values(self):
        unit = next((key for key, name in UNITS.items() if name == self.unit_var.get()), None)
        return {"unit": unit, "zone": ZONES[self.zone_var.get()]}

    def _refresh_list(self):
        self._updating_list = True
        self.object_list.delete(0, "end")
        if self.current:
            for annotation in self.current.get("annotations", []):
                self.object_list.insert("end", self._annotation_label(annotation))
                if annotation.get("annotation_id") == self.selected_annotation_id:
                    self.object_list.selection_set("end")
        self._updating_list = False

    def _select_annotation(self, annotation):
        self.selected_annotation_id = annotation["annotation_id"]
        self.zone_var.set(next(label for label, code in ZONES.items() if code == annotation["zone"]))
        self._zone_changed()
        self.unit_var.set(UNITS.get(annotation["unit"], next(iter(UNITS.values()))) )
        self._refresh_list()

    def _on_list_select(self, _event=None):
        if self._updating_list or not self.current:
            return
        selected = self.object_list.curselection()
        if selected:
            self._select_annotation(self.current["annotations"][selected[0]])
            self._draw()

    def _delete_object(self):
        if not self.current or not self.selected_annotation_id:
            return
        if not messagebox.askyesno("Удалить объект", "Удалить выбранную рамку?"):
            return
        delete_annotation(self.current, self.selected_annotation_id)
        self.selected_annotation_id = None
        self.current.pop("draft_annotation_id", None)
        self._mark_in_progress()
        self._save_state()
        self._refresh_list()
        self._draw()
        self._refresh_statistics()

    def _navigate(self, delta, *, confirm_draft=True):
        visible = self._visible_indices()
        if not visible:
            return
        if confirm_draft and self.current and self.current.get("draft_bbox") and not messagebox.askyesno(
                "Незавершённая рамка", "Рамка сохранена как черновик. Перейти к другому изображению?"):
            return
        self._save_state()
        position = visible.index(self.current_index) if self.current_index in visible else 0
        self.current_index = visible[(position + delta) % len(visible)]
        self._show_current()
        self._save_state()

    def _complete_frame(self):
        if not self.current:
            return
        if self.current.get("draft_bbox"):
            messagebox.showwarning("Черновик не сохранён", "Сначала сохраните объект или удалите черновую рамку.")
            return
        if not self.current.get("annotations"):
            if not messagebox.askyesno("Пустой кадр", "Подтвердить, что в кадре нет целевых объектов?"):
                return
            self.current["negative_confirmed"] = True
        self.current["status"] = "complete"
        self._save_state()
        current_index = self.current_index
        self.filter_var.set("Не размеченные")
        remaining = self._visible_indices()
        next_indices = [index for index in remaining if index > current_index]
        self.current_index = (next_indices or remaining or [current_index])[0]
        self._show_current()
        self._save_state()
        self._refresh_position()
        self.status_var.set("Кадр отмечен как полностью размеченный")

    def _delete_frame(self):
        record = self.current
        if not record or not messagebox.askyesno(
                "Удалить кадр", "Переместить исходное изображение в корзину Windows и удалить его разметку?"):
            return
        source_path = Path(record["source_path"])
        try:
            move_to_recycle_bin(source_path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Не удалось удалить кадр", str(error))
            return

        if self.source_image:
            self.source_image.close()
        del self.records[self.current_index]
        visible = self._visible_indices()
        next_visible = [index for index in visible if index >= self.current_index]
        self.current_index = (next_visible or visible or [0])[0]
        self.selected_annotation_id = None
        self.drag_annotation = self.drag_mode = None
        self.drag = DragSelection()
        self.source_image = None
        self._save_state()
        self._show_current()
        self._refresh_list()
        self._refresh_position()
        self._refresh_statistics()
        self.status_var.set("Кадр перемещён в корзину Windows")

    def _refresh_position(self):
        complete = sum(row.get("status") == "complete" for row in self.records)
        visible = self._visible_indices()
        current = visible.index(self.current_index) + 1 if self.current_index in visible else 0
        self.position_var.set(
            f"Кадр {current} из {len(visible)} · всего {len(self.records)} · "
            f"завершено {complete} · осталось {len(self.records) - complete}")

    def _filter_changed(self):
        visible = self._visible_indices()
        if self.current_index not in visible:
            self.current_index = visible[0] if visible else 0
        self._show_current()
        self._save_state()

    def _open_statistics(self):
        if self.statistics_window and self.statistics_window.winfo_exists():
            self.statistics_window.lift()
            self._refresh_statistics()
            return
        self.statistics_window = tk.Toplevel(self.root)
        self.statistics_window.title("Статистика разметки")
        self.statistics_window.geometry("430x650")
        self.stats_zone_var = tk.StringVar(value="Поле")
        selectors = ttk.Frame(self.statistics_window, padding=10)
        selectors.pack(fill="x")
        for label in ZONES:
            ttk.Radiobutton(selectors, text=label, value=label, variable=self.stats_zone_var,
                            command=self._refresh_statistics).pack(side="left", padx=(0, 12))
        table_frame = ttk.Frame(self.statistics_window)
        table_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.statistics_tree = ttk.Treeview(table_frame, columns=("unit", "count"),
                                            show="headings", height=len(UNITS))
        self.statistics_tree.heading("unit", text="Имя персонажа")
        self.statistics_tree.heading("count", text="Количество сохранённых выделений")
        self.statistics_tree.column("unit", width=150, anchor="w")
        self.statistics_tree.column("count", width=245, anchor="center")
        self.statistics_tree.tag_configure("zero", foreground="red")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.statistics_tree.yview)
        self.statistics_tree.configure(yscrollcommand=scrollbar.set)
        self.statistics_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self._refresh_statistics()

    def _refresh_statistics(self):
        tree = getattr(self, "statistics_tree", None)
        if not tree or not tree.winfo_exists():
            return
        for item in tree.get_children():
            tree.delete(item)
        zone = ZONES[self.stats_zone_var.get()]
        for unit, count in annotation_counts(self.records, zone).items():
            tree.insert("", "end", iid=unit, values=(UNITS[unit], count),
                        tags=("zero",) if count == 0 else ())

    def _show_folder(self):
        folder = self.current_folder
        if folder and folder.exists():
            try:
                os.startfile(str(folder))
            except (AttributeError, OSError):
                messagebox.showinfo("Папка", str(folder))

    def _export(self):
        parent = filedialog.askdirectory(title="Выберите папку для нового экспорта YOLO")
        if not parent:
            return
        destination = Path(parent) / f"merge-tactics-yolo-{datetime.now():%Y%m%d-%H%M%S}"
        try:
            try:
                split_state = json.loads(self.split_manifest_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                split_state = {"seed": 42, "match_splits": {}}
            seed = int(split_state.get("seed", 42))
            result = export_dataset(self.records, destination, seed=seed,
                                    locked_splits=split_state.get("match_splits", {}))
            temporary = self.split_manifest_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"schema_version": 1, "seed": seed,
                                             "match_splits": result["match_splits"]},
                                            ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self.split_manifest_path)
        except (ValueError, OSError) as error:
            messagebox.showerror("Экспорт не выполнен", str(error))
            return
        warnings = result["warnings"]
        message = f"Экспорт сохранён:\n{destination}"
        if warnings:
            missing = [warning.removeprefix("No examples for class ") for warning in warnings
                       if warning.startswith("No examples for class ")]
            if missing:
                message += f"\n\nБез примеров {len(missing)} классов: {', '.join(missing[:6])}"
                if len(missing) > 6:
                    message += ", …"
            if result["split_warnings"]:
                message += f"\n{result['split_warnings'][0]}"
            message += "\n\nПодробности — в export_manifest.json."
        messagebox.showinfo("Экспорт YOLO готов", message)

    def _close(self):
        if not self._save_state() and not messagebox.askyesno(
                "Ошибка сохранения", "Изменения не сохранены. Закрыть приложение всё равно?"):
            return
        self.root.destroy()


def main():
    app = AnnotatorApp()
    app.root.mainloop()


if __name__ == "__main__":
    main()

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from tools.annotator.app import AnnotatorApp
from tools.annotator.data import load_annotations, make_image_record, save_annotations


class AnnotatorDeleteFrameTests(unittest.TestCase):
    def test_legacy_annotation_label_ignores_stars_and_variant(self):
        app = object.__new__(AnnotatorApp)
        label = app._annotation_label({
            "unit": "barbarian", "zone": "field", "stars": 4, "variant": "super",
        })
        self.assertEqual(label, "Barbarian · Поле")

    def make_app(self, records, root):
        app = object.__new__(AnnotatorApp)
        app.records = records
        app.current_index = 1
        app.selected_annotation_id = "selected"
        app.drag_annotation = None
        app.drag_mode = None
        app.source_image = None
        app.annotations_path = root / "annotations.json"
        app.settings_path = root / "settings.json"
        app.current_folder = root
        app.status_var = Mock()
        app._refresh_list = Mock()
        app._refresh_position = Mock()
        app._show_current = Mock()
        save_annotations(app.annotations_path, records)
        return app

    def make_records(self, root):
        rows = []
        for index in range(3):
            path = root / f"frame-{index}.png"
            Image.new("RGB", (16, 16), "white").save(path)
            rows.append(make_image_record(path, 16, 16, "session", "match", index))
        return rows

    def test_recycle_failure_leaves_queue_and_saved_annotations_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = self.make_records(root)
            app = self.make_app(records, root)
            before = load_annotations(app.annotations_path)
            with patch("tools.annotator.app.messagebox.askyesno", return_value=True), \
                    patch("tools.annotator.app.move_to_recycle_bin", side_effect=OSError("busy")) as recycle, \
                    patch("tools.annotator.app.messagebox.showerror"):
                app._delete_frame()
            recycle.assert_called_once_with(Path(records[1]["source_path"]))
            self.assertEqual(app.records, records)
            self.assertEqual(load_annotations(app.annotations_path), before)
            app._show_current.assert_not_called()
            app._refresh_position.assert_not_called()

    def test_success_removes_frame_and_opens_the_next_available_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = self.make_records(root)
            original_records = list(records)
            app = self.make_app(records, root)
            with patch("tools.annotator.app.messagebox.askyesno", return_value=True), \
                    patch("tools.annotator.app.move_to_recycle_bin") as recycle:
                app._delete_frame()
            recycle.assert_called_once_with(Path(original_records[1]["source_path"]))
            self.assertEqual(app.records, [original_records[0], original_records[2]])
            self.assertEqual(app.current_index, 1)
            self.assertEqual(app.current, original_records[2])
            self.assertEqual(load_annotations(app.annotations_path), [original_records[0], original_records[2]])
            app._show_current.assert_called_once()
            app._refresh_list.assert_called_once()
            app._refresh_position.assert_called_once()

    def test_declined_confirmation_does_not_recycle_or_change_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = self.make_records(root)
            app = self.make_app(records, root)
            with patch("tools.annotator.app.messagebox.askyesno", return_value=False), \
                    patch("tools.annotator.app.move_to_recycle_bin") as recycle:
                app._delete_frame()
            recycle.assert_not_called()
            self.assertEqual(app.records, records)
            app._show_current.assert_not_called()

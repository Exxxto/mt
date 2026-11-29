import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from tools.annotator.app import AnnotatorApp
from tools.annotator.data import UNITS, load_annotations, make_image_record, save_annotations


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
        mode = {"value": "Все"}
        app.filter_var = Mock()
        app.filter_var.get.side_effect = lambda: mode["value"]
        app.filter_var.set.side_effect = lambda value: mode.__setitem__("value", value)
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
            app._refresh_position.assert_not_called()


class AnnotatorQueueTests(unittest.TestCase):
    def test_deleting_annotation_refreshes_statistics(self):
        app = object.__new__(AnnotatorApp)
        app.records = [{"status": "in_progress", "annotations": [
            {"annotation_id": "a", "unit": "archer", "zone": "field", "bbox": [1, 1, 4, 4]}]}]
        app.current_index = 0
        app.filter_var = Mock()
        app.filter_var.get.return_value = "Все"
        app.selected_annotation_id = "a"
        app._mark_in_progress = Mock()
        app._save_state = Mock()
        app._refresh_list = Mock()
        app._draw = Mock()
        app._refresh_statistics = Mock()
        with patch("tools.annotator.app.messagebox.askyesno", return_value=True):
            app._delete_object()
        self.assertEqual(app.records[0]["annotations"], [])
        app._refresh_statistics.assert_called_once()

    def test_editing_completed_frame_moves_it_back_to_unmarked_filter(self):
        app = object.__new__(AnnotatorApp)
        app.records = [{"status": "in_progress", "annotations": []}]
        app.current_index = 0
        app.filter_var = Mock()
        app.filter_var.get.return_value = "Размеченные"
        app._refresh_position = Mock()
        app._filter_changed = Mock()
        app._mark_in_progress()
        self.assertEqual(app.records[0]["status"], "in_progress")
        app.filter_var.set.assert_called_once_with("Не размеченные")
        app._filter_changed.assert_called_once()
        app._refresh_position.assert_called_once()

    def test_statistics_table_shows_catalog_units_and_saved_counts(self):
        class Tree:
            def __init__(self):
                self.rows = {}

            def winfo_exists(self):
                return True

            def get_children(self):
                return list(self.rows)

            def delete(self, item):
                del self.rows[item]

            def insert(self, _parent, _position, iid, values, tags):
                self.rows[iid] = (values, tags)

        app = object.__new__(AnnotatorApp)
        app.records = [{"annotations": [
            {"unit": "barbarian", "zone": "field"},
            {"unit": "archer", "zone": "shop"},
        ]}]
        app.stats_zone_var = Mock()
        app.stats_zone_var.get.return_value = "Поле"
        app.statistics_tree = Tree()
        app._refresh_statistics()
        self.assertEqual(len(app.statistics_tree.rows), len(UNITS))
        self.assertEqual(app.statistics_tree.rows["barbarian"], (("Barbarian", 1), ()))
        self.assertEqual(app.statistics_tree.rows["archer"], (("Archer", 0), ("zero",)))

    def test_merging_same_folder_twice_does_not_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "one.png"
            second = root / "two.png"
            Image.new("RGB", (10, 10), "white").save(first)
            Image.new("RGB", (10, 10), "white").save(second)
            app = object.__new__(AnnotatorApp)
            app.records = []
            app._save_state = Mock()
            frames = [{"path": first}, {"path": second}, {"path": first}]
            self.assertEqual(app._merge_frames(frames), 2)
            self.assertEqual(app._merge_frames(frames), 0)
            self.assertEqual(len(app.records), 2)

    def test_loading_folder_passes_every_discovered_frame_to_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            app = object.__new__(AnnotatorApp)
            app.records = []
            app.current_index = 0
            app.current_folder = None
            app.status_var = Mock()
            app._merge_frames = Mock(return_value=130)
            app._show_current = Mock()
            frames = [{"path": Path(directory) / f"{index}.png"} for index in range(130)]
            with patch("tools.annotator.app.discover_frames", return_value=frames):
                app._load_folder(Path(directory))
            self.assertEqual(len(app._merge_frames.call_args.args[0]), 130)
            app._merge_frames.assert_called_once_with(frames)

    def test_completing_frame_opens_next_unmarked_frame(self):
        app = object.__new__(AnnotatorApp)
        app.records = [
            {"status": "in_progress", "annotations": [{"unit": "barbarian"}]},
            {"status": "complete", "annotations": []},
            {"status": "new", "annotations": []},
        ]
        app.current_index = 0
        mode = {"value": "Все"}
        app.filter_var = Mock()
        app.filter_var.get.side_effect = lambda: mode["value"]
        app.filter_var.set.side_effect = lambda value: mode.__setitem__("value", value)
        app.status_var = Mock()
        app.position_var = Mock()
        app._save_state = Mock()
        app._show_current = Mock()
        app._complete_frame()
        self.assertEqual(app.records[0]["status"], "complete")
        self.assertEqual(app.current_index, 2)
        app.filter_var.set.assert_called_once_with("Не размеченные")
        self.assertEqual(mode["value"], "Не размеченные")
        app._show_current.assert_called_once()

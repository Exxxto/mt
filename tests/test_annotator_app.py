import hashlib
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
        app.save_status_var = Mock()
        app._refresh_list = Mock()
        app._refresh_position = Mock()
        app._show_current = Mock()
        save_annotations(app.annotations_path, records)
        app._saved_annotations_hash = hashlib.sha256(app.annotations_path.read_bytes()).hexdigest()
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
            {"unit": "target_dummy", "zone": "field"},
            {"unit": "archer", "zone": "shop"},
        ]}]
        app.stats_zone_var = Mock()
        app.stats_zone_var.get.return_value = "Поле"
        app.statistics_tree = Tree()
        app._refresh_statistics()
        self.assertEqual(len(app.statistics_tree.rows), len(UNITS))
        self.assertEqual(app.statistics_tree.rows["barbarian"], (("Barbarian", 1), ()))
        self.assertEqual(app.statistics_tree.rows["archer"], (("Archer", 0), ("zero",)))
        self.assertEqual(app.statistics_tree.rows["target_dummy"],
                         (("Target Dummy (Мишень)", 1), ()))

    def test_target_dummy_is_only_selectable_on_the_field(self):
        class UnitBox:
            def configure(self, **kwargs):
                self.values = kwargs["values"]

        app = object.__new__(AnnotatorApp)
        app.unit_box = UnitBox()
        app.zone_var = Mock()
        app.unit_var = Mock()
        app.zone_var.get.return_value = "Поле"
        app.unit_var.get.return_value = "Target Dummy (Мишень)"
        app._zone_changed()
        self.assertIn("Target Dummy (Мишень)", app.unit_box.values)
        for zone in ("Скамейка", "Магазин"):
            app.zone_var.get.return_value = zone
            app._zone_changed()
            self.assertNotIn("Target Dummy (Мишень)", app.unit_box.values)
        app.unit_var.set.assert_called_with("Archer")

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

    def _state_app(self, path, records):
        app = object.__new__(AnnotatorApp)
        app.annotations_path = path
        app.settings_path = path.with_name("settings.json")
        app.records = records
        app.current_index = 0
        app.current_folder = None
        app.filter_var = Mock()
        app.filter_var.get.return_value = "Все"
        app.save_status_var = Mock()
        app._saved_annotations_hash = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
        return app

    def test_save_state_shows_saved_only_after_json_files_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "annotations.json"
            record = make_image_record(root / "frame.png", 10, 10)
            app = self._state_app(path, [record])
            self.assertTrue(app._save_state())
            app.records[0]["status"] = "complete"
            self.assertTrue(app._save_state())
            self.assertTrue(path.exists())
            self.assertTrue(app.settings_path.exists())
            self.assertEqual(len(list((root / "backups").glob("settings-*.json"))), 1)
            app.save_status_var.set.assert_called_with("Все изменения сохранены")

    def test_save_failure_is_visible_and_does_not_claim_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "annotations.json"
            app = self._state_app(path, [make_image_record(root / "frame.png", 10, 10)])
            with patch("tools.annotator.app.save_annotations", side_effect=OSError("disk full")) as save, patch(
                    "tools.annotator.app.messagebox.showerror") as showerror:
                self.assertFalse(app._save_state())
            self.assertEqual(app.save_status_var.set.call_args.args[0], "Ошибка сохранения: disk full")
            showerror.assert_called_once()

    def test_close_stays_open_when_saving_fails_and_close_is_declined(self):
        app = object.__new__(AnnotatorApp)
        app._save_state = Mock(return_value=False)
        app.root = Mock()
        with patch("tools.annotator.app.messagebox.askyesno", return_value=False) as confirm:
            app._close()
        confirm.assert_called_once()
        app.root.destroy.assert_not_called()

    def test_close_saves_before_destroying_window(self):
        app = object.__new__(AnnotatorApp)
        app._save_state = Mock(return_value=True)
        app.root = Mock()
        with patch("tools.annotator.app.messagebox.askyesno") as confirm:
            app._close()
        app._save_state.assert_called_once()
        confirm.assert_not_called()
        app.root.destroy.assert_called_once()

    def test_settings_write_failure_does_not_claim_all_changes_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "annotations.json"
            app = self._state_app(path, [make_image_record(root / "frame.png", 10, 10)])
            with patch("tools.annotator.app.save_json", side_effect=OSError("settings disk full")), patch(
                    "tools.annotator.app.messagebox.showerror") as showerror:
                self.assertFalse(app._save_state())
            self.assertEqual(app.save_status_var.set.call_args.args[0],
                             "Ошибка сохранения: settings disk full")
            self.assertTrue(path.exists())
            self.assertFalse(app.settings_path.exists())
            showerror.assert_called_once()

    def test_stale_annotator_cannot_overwrite_a_newer_saved_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "annotations.json"
            image = root / "frame.png"
            Image.new("RGB", (10, 10), "white").save(image)
            record = make_image_record(image, 10, 10)
            save_annotations(path, [record])
            first = self._state_app(path, load_annotations(path))
            stale = self._state_app(path, load_annotations(path))
            first.records[0]["annotations"].append({
                "annotation_id": "box-1", "unit": "archer", "zone": "field", "bbox": [1, 1, 8, 8]})
            self.assertTrue(first._save_state())
            with patch("tools.annotator.app.messagebox.showerror"):
                self.assertFalse(stale._save_state())
            self.assertEqual(len(load_annotations(path)[0]["annotations"]), 1)
            self.assertIn("annotations.json", stale.save_status_var.set.call_args.args[0])

    def test_reopening_folder_merges_without_replacing_saved_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_image, second_image = root / "one.png", root / "two.png"
            Image.new("RGB", (10, 10), "white").save(first_image)
            Image.new("RGB", (10, 10), "white").save(second_image)
            original = make_image_record(first_image, 10, 10)
            original["status"] = "complete"
            original["annotations"] = [{
                "annotation_id": "box-1", "unit": "archer", "zone": "field", "bbox": [1, 1, 8, 8]}]
            path = root / "annotations.json"
            save_annotations(path, [original])
            for _ in range(3):
                app = self._state_app(path, load_annotations(path))
                app.status_var = Mock()
                app._show_current = Mock()
                app._refresh_position = Mock()
                app._load_folder(root)
            saved = load_annotations(path)
            self.assertEqual(len(saved), 2)
            self.assertEqual(saved[0]["annotations"], original["annotations"])
            self.assertEqual(saved[0]["status"], "complete")

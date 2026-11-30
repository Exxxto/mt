import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.annotator.data import (
    canvas_to_image,
    add_annotation,
    annotation_counts,
    delete_annotation,
    discover_frames,
    image_to_canvas,
    load_annotations,
    load_annotations_snapshot,
    make_image_record,
    new_annotation,
    normalize_bbox,
    save_annotations,
    select_diverse_frames,
    filtered_record_indices,
    UNITS,
    update_annotation,
    validate_annotations,
)


class AnnotatorDataTests(unittest.TestCase):
    def test_canvas_image_transforms_round_trip_with_offset_and_scale(self):
        for origin_x, origin_y, scale, point in [
                (47, 83, 0.625, (312.5, 841.25)),
                (0, 24, 0.4, (899, 1599)),
                (160, 0, 1.75, (0, 0)),
                (15, 90, 0.9, (452.25, 800.75)),
                (0, 0, 0.5, (450, 800)),
                (30, 15, 0.8, (450, 800)),
                (0, 0, 1.25, (450, 800)),
                (0, 0, 1.5, (450, 800)),
                (0, 0, 2.0, (450, 800))]:
            canvas = image_to_canvas(*point, origin_x=origin_x, origin_y=origin_y, scale=scale)
            self.assertEqual(canvas_to_image(*canvas, origin_x=origin_x,
                                              origin_y=origin_y, scale=scale), point)

    def test_bbox_normalizes_reverse_drag_and_clips_to_source(self):
        self.assertEqual(normalize_bbox(120, 240, -8, 60, 100, 200), (0.0, 60.0, 100.0, 200.0))

    def test_json_round_trip_preserves_source_pixel_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "frame.png"
            image_path.write_bytes(b"image fixture")
            record = make_image_record(image_path, 900, 1600, "session-1", "match-1", 7)
            record["status"] = "complete"
            record["annotations"].append({
                "annotation_id": "annotation-1", "unit": "barbarian", "zone": "field",
                "stars": 2, "variant": "unknown", "bbox": [10, 20, 100, 140], "source": "manual",
            })
            target = Path(directory) / "annotations.json"
            save_annotations(target, [record])
            self.assertEqual(load_annotations(target), [record])
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["schema_version"], 1)

    def test_new_annotation_stores_only_identity_class_zone_and_bbox(self):
        annotation = new_annotation("barbarian", "field", [10, 20, 30, 50])
        self.assertEqual(set(annotation), {"annotation_id", "unit", "zone", "bbox"})

    def test_legacy_json_with_stars_and_variant_round_trips_unchanged(self):
        legacy = make_image_record("frame.png", 100, 100, "s", "m", 1)
        legacy["annotations"] = [{
            "annotation_id": "old", "unit": "barbarian", "zone": "field",
            "stars": 3, "variant": "super", "bbox": [10, 20, 30, 50], "source": "manual",
        }]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            save_annotations(path, [legacy])
            loaded = load_annotations(path)
            update_annotation(loaded[0], "old", bbox=[11, 21, 31, 51])
            self.assertEqual(loaded[0]["annotations"][0]["stars"], 3)
            self.assertEqual(loaded[0]["annotations"][0]["variant"], "super")
            save_annotations(path, loaded)
            self.assertEqual(load_annotations(path), loaded)

    def test_target_dummy_is_valid_only_on_the_field(self):
        record = make_image_record("frame.png", 100, 100, "s", "m", 1)
        record["status"] = "complete"
        record["annotations"] = [{
            "annotation_id": "dummy", "unit": "target_dummy", "zone": "field",
            "bbox": [10, 20, 30, 50],
        }]
        self.assertEqual(validate_annotations([record]), [])
        record["annotations"][0]["zone"] = "bench"
        self.assertTrue(any("target_dummy must be on field" in error
                            for error in validate_annotations([record])))

    def test_validation_rejects_bad_boxes_duplicates_and_missing_match(self):
        record = make_image_record("frame.png", 100, 100, "session", None, 1)
        record["status"] = "in_progress"
        annotation = {"annotation_id": "a", "unit": "missing-class", "zone": "field",
                      "stars": 0, "variant": "normal", "bbox": [-1, 2, 2, 2], "source": "manual"}
        record["annotations"] = [annotation, dict(annotation)]
        self.assertTrue(validate_annotations([record]))

    def test_validation_rejects_non_finite_box_coordinates(self):
        record = make_image_record("frame.png", 100, 100, "session", "match", 1)
        record["status"] = "complete"
        record["annotations"] = [{
            "annotation_id": "a", "unit": "barbarian", "zone": "field", "stars": 1,
            "variant": "normal", "bbox": [float("nan"), 2, 40, 20], "source": "manual",
        }]
        self.assertTrue(any("bounding box" in error for error in validate_annotations([record])))

    def test_validation_rejects_duplicate_image_ids_and_corrupt_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.png"
            path.write_bytes(b"not an image")
            first = make_image_record(path, 10, 10, "s", "m", 1)
            second = dict(first)
            first["status"] = second["status"] = "complete"
            first["negative_confirmed"] = second["negative_confirmed"] = True
            errors = validate_annotations([first, second], check_images=True)
            self.assertTrue(any("duplicate image_id" in error for error in errors))
            self.assertTrue(any("missing or corrupt image" in error for error in errors))

    def test_annotation_ids_must_be_unique_across_images(self):
        first = make_image_record("first.png", 100, 100, "s", "m1", 1)
        second = make_image_record("second.png", 100, 100, "s", "m2", 2)
        annotation = {"annotation_id": "same", "unit": "archer", "zone": "field",
                      "stars": 1, "variant": "normal", "bbox": [1, 1, 4, 4], "source": "manual"}
        first["annotations"] = [annotation]
        second["annotations"] = [dict(annotation, bbox=[10, 10, 20, 20])]
        errors = validate_annotations([first, second])
        self.assertTrue(any("duplicate annotation_id" in error for error in errors))

    def test_add_update_and_delete_objects_invalidate_completion(self):
        record = make_image_record("frame.png", 100, 100, "s", "m", 1)
        record["status"] = "complete"
        annotation = {"annotation_id": "a", "unit": "archer", "zone": "field",
                      "stars": 1, "variant": "normal", "bbox": [1, 1, 10, 10], "source": "manual"}
        add_annotation(record, annotation)
        self.assertEqual(record["status"], "in_progress")
        updated = update_annotation(record, "a", bbox=[2, 3, 12, 14])
        self.assertEqual(updated["bbox"], [2, 3, 12, 14])
        self.assertTrue(delete_annotation(record, "a"))
        self.assertEqual(record["annotations"], [])
        self.assertEqual(record["status"], "in_progress")

    def test_event_queue_uses_only_deploy_frames_and_preserves_match_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session-1"
            frames = session / "frames"
            frames.mkdir(parents=True)
            (frames / "000001.png").write_bytes(b"one")
            (frames / "000002.png").write_bytes(b"two")
            events = [
                {"event_type": "frame_seen", "phase": "battle", "frame_id": 1,
                 "session_id": "session-1", "match_id": "match-1", "data": {"path": "frames/000001.png"}},
                {"event_type": "frame_seen", "phase": "deploy", "frame_id": 2,
                 "session_id": "session-1", "match_id": "match-1", "data": {"path": "frames/000002.png"}},
            ]
            (session / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
            found = discover_frames(session, deploy_only=True)
            self.assertEqual([row["frame_id"] for row in found], [2])
            self.assertEqual(found[0]["match_id"], "match-1")


    def test_manual_screenshot_match_folders_keep_train_test_groups_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "manual_screenshots"
            for match_id in ("match-1", "match-2"):
                folder = root / match_id
                folder.mkdir(parents=True)
                (folder / "frame.png").write_bytes(b"image")
            found = discover_frames(root)
            self.assertEqual({row["match_id"] for row in found}, {"match-1", "match-2"})
            self.assertEqual({row["session_id"] for row in found}, {"manual_screenshots"})

    def test_diverse_queue_spreads_frames_across_matches_before_neighbors(self):
        frames = [{"session_id": "s", "match_id": f"m{i}", "frame_id": n}
                  for i in range(3) for n in range(1, 5)]
        selected = select_diverse_frames(frames, 6, seed=1)
        self.assertEqual(len({row["match_id"] for row in selected[:3]}), 3)
        self.assertEqual(len(selected), 6)

    def test_status_filter_treats_partial_frames_as_unmarked(self):
        records = [{"status": status} for status in ("new", "in_progress", "complete", "skipped")]
        self.assertEqual(filtered_record_indices(records, "Не размеченные"), [0, 1, 3])
        self.assertEqual(filtered_record_indices(records, "Размеченные"), [2])
        self.assertEqual(filtered_record_indices(records, "Все"), [0, 1, 2, 3])

    def test_annotation_counts_include_saved_partial_boxes_and_all_catalog_units(self):
        records = [
            {"status": "in_progress", "annotations": [
                {"unit": "barbarian", "zone": "field"},
                {"unit": "barbarian", "zone": "field"},
                {"unit": "archer", "zone": "shop"}], "draft_bbox": [1, 2, 3, 4]},
            {"status": "complete", "annotations": [
                {"unit": "barbarian", "zone": "field"},
                {"unit": "archer", "zone": "bench"}]},
        ]
        counts = annotation_counts(records, "field")
        self.assertEqual(set(counts), set(UNITS))
        self.assertEqual(counts["barbarian"], 3)
        self.assertEqual(counts["archer"], 0)

    def test_save_annotations_keeps_a_backup_of_the_previous_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            image = Path(directory) / "frame.png"
            image.write_bytes(b"fixture")
            record = make_image_record(image, 10, 10)
            save_annotations(path, [record])
            previous = path.read_bytes()
            record["status"] = "complete"
            save_annotations(path, [record])
            previous_complete = path.read_bytes()
            record["status"] = "in_progress"
            save_annotations(path, [record])
            backups = list((Path(directory) / "backups").glob("annotations-*.json"))
            self.assertEqual({backup.read_bytes() for backup in backups},
                             {previous, previous_complete})

    def test_load_snapshot_returns_hash_for_the_exact_loaded_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            record = make_image_record("frame.png", 10, 10)
            save_annotations(path, [record])
            loaded, saved_hash = load_annotations_snapshot(path)
            self.assertEqual(loaded, [record])
            self.assertEqual(saved_hash, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()

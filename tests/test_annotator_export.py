import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.annotator.data import CATALOG, make_image_record
from tools.annotator.export import assign_match_splits, class_mapping, export_dataset


class AnnotatorExportTests(unittest.TestCase):
    def _records(self, root, matches=3):
        records = []
        for index in range(matches):
            image_path = Path(root) / f"frame-{index}.png"
            Image.new("RGB", (100, 200), (index * 40, 20, 30)).save(image_path)
            record = make_image_record(image_path, 100, 200, "session", f"match-{index}", index)
            record["status"] = "complete"
            record["annotations"] = [{
                "annotation_id": f"a-{index}", "unit": "barbarian", "zone": "field",
                "stars": 1, "variant": "normal", "bbox": [10, 110, 30, 130], "source": "manual",
            }]
            records.append(record)
        return records

    def test_yolo_class_ids_are_fixed_for_troops_and_cards(self):
        mapping = class_mapping()
        original = {f"{item['id']}_{suffix}": item[f"{suffix}_class_id"]
                    for item in CATALOG for suffix in ("troop", "card")}
        self.assertEqual(len(mapping), 59)
        self.assertEqual({name: class_id for name, class_id in mapping.items()
                          if name != "target_dummy"}, original)
        self.assertEqual(mapping["barbarian_troop"], 4)
        self.assertEqual(mapping["barbarian_card"], 33)
        self.assertEqual(mapping["witch_card"], 57)
        self.assertEqual(mapping["target_dummy"], 58)
        self.assertNotIn("target_dummy_troop", mapping)
        self.assertNotIn("target_dummy_card", mapping)

    def test_match_splits_are_deterministic_and_never_split_a_match(self):
        records = [{"session_id": "s", "match_id": f"m{i}", "status": "complete"}
                   for i in range(12)]
        first = assign_match_splits(records, seed=25)
        self.assertEqual(first, assign_match_splits(records, seed=25))
        self.assertEqual(set(first.values()), {"train", "val", "test"})
        self.assertEqual({split: list(first.values()).count(split)
                          for split in ("train", "val", "test")},
                         {"train": 8, "val": 2, "test": 2})

    def test_previous_test_matches_keep_their_split_when_new_matches_arrive(self):
        original = [{"session_id": "s", "match_id": f"m{i}", "status": "complete"}
                    for i in range(4)]
        locked = assign_match_splits(original, seed=25)
        later = original + [{"session_id": "s", "match_id": f"m{i}", "status": "complete"}
                           for i in range(4, 10)]
        updated = assign_match_splits(later, seed=1, locked_splits=locked)
        for group, split in locked.items():
            self.assertEqual(updated[group], split)

    def test_test_match_assignment_survives_when_its_last_complete_frame_is_removed(self):
        records = [{"session_id": "s", "match_id": f"m{i}", "status": "complete"}
                   for i in range(4)]
        locked = assign_match_splits(records, seed=25)
        test_group = next(group for group, split in locked.items() if split == "test")
        remaining = [row for row in records if f"{row['session_id']}/{row['match_id']}" != test_group]
        updated = assign_match_splits(remaining, seed=1, locked_splits=locked)
        self.assertEqual(updated[test_group], "test")

    def test_insufficient_matches_are_kept_in_train_and_warned(self):
        records = [{"session_id": "s", "match_id": f"m{i}", "status": "complete"}
                   for i in range(2)]
        splits, warnings = assign_match_splits(records, seed=1, with_warnings=True)
        self.assertEqual(set(splits.values()), {"train"})
        self.assertTrue(any("3" in warning for warning in warnings))

    def test_export_crops_opponent_half_and_maps_labels_to_export_pixels(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root)
            originals = {row["image_id"]: Path(row["source_path"]).read_bytes() for row in records}
            target = Path(root) / "export"
            manifest = export_dataset(records, target, seed=7)
            self.assertEqual(set(manifest["match_splits"].values()), {"train", "val", "test"})
            split = manifest["match_splits"]["session/match-0"]
            exported = next((target / "images" / split).glob("*.png"))
            with Image.open(exported) as image:
                self.assertEqual(image.size, (100, 100))
            label = next((target / "labels" / split).glob("*.txt")).read_text().split()
            self.assertEqual(label[0], "4")
            self.assertAlmostEqual(float(label[1]), 0.2)
            self.assertAlmostEqual(float(label[2]), 0.2)
            self.assertTrue((target / "data.yaml").is_file())
            self.assertTrue((target / "export_manifest.json").is_file())
            self.assertTrue(all(Path(row["source_path"]).read_bytes() == originals[row["image_id"]]
                                for row in records))
            self.assertEqual(len(CATALOG), 29)

    def test_target_dummy_exports_as_its_own_yolo_class(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root, matches=1)
            records[0]["annotations"][0]["unit"] = "target_dummy"
            target = Path(root) / "export"
            manifest = export_dataset(records, target, seed=7)
            split = manifest["match_splits"]["session/match-0"]
            label = next((target / "labels" / split).glob("*.txt")).read_text().split()
            self.assertEqual(label[0], "58")
            self.assertEqual(manifest["class_mapping"]["target_dummy"], 58)
            names = (target / "data.yaml").read_text(encoding="utf-8").splitlines()
            self.assertTrue(next(line for line in names if line.startswith("  58:")).startswith(
                '  58: "Target Dummy ('))

    def test_incomplete_frames_are_not_exported(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root)
            records[0]["status"] = "in_progress"
            manifest = export_dataset(records, Path(root) / "export", seed=1)
            exported_ids = {row["image_id"] for row in manifest["images"]}
            self.assertNotIn(records[0]["image_id"], exported_ids)

    def test_export_refuses_to_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root)
            target = Path(root) / "export"
            target.mkdir()
            (target / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                export_dataset(records, target, seed=1)
            self.assertEqual((target / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_empty_frames_require_explicit_negative_confirmation(self):
        with tempfile.TemporaryDirectory() as root:
            record = self._records(root, matches=1)[0]
            record["annotations"] = []
            record["negative_confirmed"] = False
            with self.assertRaisesRegex(ValueError, "negative confirmation"):
                export_dataset([record], Path(root) / "not-exported")
            record["negative_confirmed"] = True
            manifest = export_dataset([record], Path(root) / "negative-export")
            split = manifest["match_splits"]["session/match-0"]
            label = next((Path(root) / "negative-export" / "labels" / split).glob("*.txt"))
            self.assertEqual(label.read_text(encoding="utf-8"), "")

    def test_crop_refuses_to_cut_a_labeled_object(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root)
            records[0]["annotations"][0]["bbox"] = [10, 90, 30, 110]
            with self.assertRaisesRegex(ValueError, "cut a labeled object"):
                export_dataset(records, Path(root) / "export")

    def test_exact_duplicate_images_from_different_matches_block_export(self):
        with tempfile.TemporaryDirectory() as root:
            records = self._records(root)
            Path(records[1]["source_path"]).write_bytes(Path(records[0]["source_path"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "Exact duplicate images cross matches"):
                export_dataset(records, Path(root) / "export")


if __name__ == "__main__":
    unittest.main()

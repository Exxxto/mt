import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from utils.ml_pipeline import (
    assign_splits,
    crosses_transaction_boundary,
    discover_frames,
    is_reliable_label,
    identity_metrics,
    field_research_candidate,
    merge_embedding_labels,
    promote_embedding_labels,
    sha256_file,
    slot_crop,
    load_config,
    save_config,
    should_train_for_data_gain,
    summarize_pipeline_losses,
    training_action,
)
from utils.ml_embeddings import cosine_margin_match, prototype_scores


class MLPipelineTests(unittest.TestCase):
    def test_purchase_label_requires_full_action_and_visual_provenance(self):
        label = {"bbox": [160, 1200, 230, 1280], "source": "purchase_dino_temporal",
                 "status": "reliable_pseudo", "class_name": "knight", "score": .9,
                 "stars": None, "action_id": "a1", "frame_before": 1,
                 "frame_after": 2, "frame_id": 3,
                 "evidence": ["confirmed_purchase", "single_stable_addition", "occupied_slot",
                              "template_identity", "template_embedding", "prototype_margin",
                              "same_identity_neighbor"]}
        self.assertTrue(is_reliable_label(label, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "action_id": None}, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "frame_after": 1}, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "evidence": ["confirmed_purchase"]}, 900, 1600))

    def test_ml_paths_can_be_configured_without_moving_existing_recordings(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(os.environ, MT_RECORDINGS_DIR=str(Path(temp) / "recordings"),
                       MT_ARTIFACTS_DIR=str(Path(temp) / "artifacts"))
            output = subprocess.check_output(
                [sys.executable, "-c", "from utils.ml_pipeline import RECORDINGS,ARTIFACTS; "
                 "print(RECORDINGS); print(ARTIFACTS)"], env=env, text=True).splitlines()
            self.assertEqual(output, [env["MT_RECORDINGS_DIR"], env["MT_ARTIFACTS_DIR"]])

    def test_coverage_counts_independent_non_holdout_examples_and_exported_objects(self):
        from utils.ml_pipeline import summarize_coverage

        base = {"session_id": "s", "match_id": "m1", "slot": 0, "class_name": "archer",
                "status": "reliable_pseudo", "source": "bench_reader", "score": 0.9,
                "evidence": ["occupied_slot", "same_identity_neighbor"], "stars": None,
                "bbox": [160, 1200, 200, 1280], "split": "train"}
        labels = [{**base, "frame_id": 1}, {**base, "frame_id": 2},
                  {**base, "frame_id": 3, "match_id": "m2", "split": "validation"},
                  {**base, "frame_id": 4, "match_id": "held", "split": "test"}]
        hashes = {("s", "m1", 1, 0): 0, ("s", "m1", 2, 0): 1,
                  ("s", "m2", 3, 0): 0, ("s", "held", 4, 0): 0}
        provenance = [{"class_name": "archer", "objects": 1, "split": "train"},
                      {"class_name": "archer", "objects": 1, "split": "validation"}]
        report = summarize_coverage(labels, provenance, hashes, {"archer", "knight"})
        archer = report["classes"]["archer"]
        self.assertEqual(archer["reliable_examples"], 2)
        self.assertEqual(archer["independent_matches"], 2)
        self.assertEqual(archer["pose_clusters"], 1)
        self.assertEqual((archer["train_examples"], archer["validation_examples"]), (1, 1))
        self.assertEqual(archer["field_examples"], 0)
        self.assertIn("knight", report["underrepresented"])

    def test_prepare_cache_survives_project_relocation_without_ambiguous_matches(self):
        from utils.ml_pipeline import relocated_cache_entry

        entry = {"size": 100, "mtime_ns": 42, "sha256": "abc", "phash": "123"}
        old = r"C:\old\recordings\session-123\frames\000001.png"
        new = Path("D:/new/recordings/session-123/frames/000001.png")
        self.assertEqual(relocated_cache_entry({old: entry}, new, 100, 42), entry)
        self.assertIsNone(relocated_cache_entry({old: entry}, new, 101, 42))
        duplicate = r"C:\other\recordings\session-123\frames\000001.png"
        self.assertIsNone(relocated_cache_entry({old: entry, duplicate: entry}, new, 100, 42))

    def test_old_absolute_artifact_paths_resolve_under_current_artifact_root(self):
        from utils.ml_pipeline import resolve_artifact_path

        with tempfile.TemporaryDirectory() as temp:
            artifacts = Path(temp) / "ml_artifacts"
            weights = artifacts / "runs" / "bench-yolo26n" / "weights" / "best.pt"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"checkpoint")
            with patch("utils.ml_pipeline.ARTIFACTS", artifacts):
                resolved = resolve_artifact_path(
                    r"C:\Users\Exxxto\Desktop\merge-tactics-bot\ml_artifacts\runs\bench-yolo26n\weights\best.pt")
        self.assertEqual(resolved, weights)

    def test_missing_previous_weights_are_reported_as_unavailable(self):
        from utils.ml_pipeline import available_evaluation_weights

        with tempfile.TemporaryDirectory() as temp:
            artifacts = Path(temp)
            (artifacts / "training.json").write_text(
                json.dumps({"best_weights": r"C:\old\ml_artifacts\missing\best.pt"}),
                encoding="utf-8")
            with patch("utils.ml_pipeline.ARTIFACTS", artifacts):
                self.assertIsNone(available_evaluation_weights())

    def test_match_split_uses_class_coverage_without_splitting_matches(self):
        from utils.ml_pipeline import assign_splits

        rows = [
            {"session_id": "s", "match_id": f"match-{match}", "frame_id": frame}
            for match in range(1, 5) for frame in range(3)
        ]
        classes = {f"s/match-{match}": {"archer", "barbarian"}
                   for match in range(1, 5)}
        assigned = assign_splits(rows, seed=42, group_classes=classes)
        splits = {}
        for row in assigned:
            splits.setdefault(row["match_id"], set()).add(row["split"])
        self.assertTrue(all(len(value) == 1 for value in splits.values()))
        for class_name in ("archer", "barbarian"):
            class_splits = {next(iter(value)) for match, value in splits.items()
                            if class_name in classes[f"s/{match}"]}
            self.assertEqual(class_splits, {"train", "validation"})

    def test_training_class_support_requires_final_train_and_validation_counts(self):
        from utils.ml_pipeline import supported_export_classes

        counts = {"archer": {"train": 12, "validation": 2},
                  "bomber": {"train": 20, "validation": 1},
                  "knight": {"train": 11, "validation": 4}}
        self.assertEqual(supported_export_classes(counts, min_train=12, min_validation=2),
                         ["archer"])

    def test_field_candidates_never_become_training_identity_labels(self):
        candidate = field_research_candidate(
            {"session_id": "s", "match_id": "match-001", "frame_id": 10},
            "camp[0,0]", "barbarian", 0.91, 140,
        )

        self.assertIsNone(candidate["identity_label"])
        self.assertFalse(candidate["ownership_verified"])
        self.assertEqual(candidate["status"], "exploratory_unknown")
        self.assertEqual(candidate["nearest_prototype_candidate"], "barbarian")

    def test_identity_metrics_separate_unknown_wrong_and_unlabeled_predictions(self):
        result = identity_metrics(
            ["archer", "barbarian", "knight", None],
            ["archer", None, "barbarian", "knight"],
            supported_classes={"archer", "barbarian"},
        )

        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["false_recognition_on_unknown_truth"], 1)
        self.assertEqual(result["shared_class_truth_count"], 2)
        self.assertEqual(result["shared_class_correct"], 1)
        self.assertEqual(result["shared_class_false_positive"], 1)
        self.assertEqual(result["shared_class_false_negative"], 1)
        self.assertAlmostEqual(result["shared_class_f1"], 0.5)

    def test_training_requires_material_data_gain_and_class_validation(self):
        previous = {"classes": ["archer"], "train_objects": 30,
                    "validation_class_counts": {"archer": 3}}
        unchanged = {"classes": ["archer"], "train_objects": 30,
                     "validation_class_counts": {"archer": 3}}
        added_class = {"classes": ["archer", "giant_skeleton"], "train_objects": 45,
                       "validation_class_counts": {"archer": 3, "giant_skeleton": 2}}
        missing_validation = {**added_class,
                              "validation_class_counts": {"archer": 3, "giant_skeleton": 1}}

        self.assertFalse(should_train_for_data_gain(unchanged, previous, min_added=25))
        self.assertTrue(should_train_for_data_gain(added_class, previous, min_added=25))
        self.assertFalse(should_train_for_data_gain(missing_validation, previous, min_added=25))

    def test_training_retries_when_previous_export_lacked_class_validation(self):
        previous = {"classes": ["archer", "barbarian"], "train_objects": 75,
                    "validation_class_counts": {"archer": 2}}
        current = {"classes": ["barbarian"], "train_objects": 15,
                   "validation_class_counts": {"barbarian": 6}}

        self.assertTrue(should_train_for_data_gain(current, previous, min_added=25))

    def test_embedding_labels_need_a_matching_uninterrupted_neighbor(self):
        candidates = [
            {"session_id": "s", "match_id": "match-001", "frame_id": frame_id,
             "slot": 0, "split": "train", "occupancy": "occupied", "bench_class": None,
             "bench_status": "preliminary", "prototype_class": "giant_skeleton",
             "prototype_score": 0.84, "prototype_margin": 0.11,
             "bbox": [100, 200, 150, 280], "image": "frame.png"}
            for frame_id in (10, 14)
        ]

        promoted = promote_embedding_labels(candidates, {"s": []}, max_gap=6)
        self.assertEqual(len(promoted), 2)
        self.assertTrue(all(row["class_name"] == "giant_skeleton" for row in promoted))
        self.assertTrue(all(row["stars"] is None for row in promoted))
        self.assertEqual(promote_embedding_labels(candidates, {"s": []}, max_gap=3), [])
        self.assertEqual(promote_embedding_labels(
            candidates, {"s": [{"event_type": "buy_outcome", "match_id": "match-001",
                                "frame_id": 12}]}, max_gap=6), [])

    def test_embedding_label_merge_does_not_relabel_holdouts_or_unknown_slots(self):
        frames = [{"session_id": "s", "match_id": "match-001", "frame_id": 10,
                   "split": "train", "slots": [
                       {"slot": 0, "occupancy": "occupied", "status": "preliminary",
                        "class_name": None, "bbox": [100, 200, 150, 280]},
                       {"slot": 1, "occupancy": "unknown", "status": "preliminary",
                        "class_name": None, "bbox": None},
                   ]},
                  {"session_id": "s", "match_id": "match-006", "frame_id": 20,
                   "split": "test", "slots": [
                       {"slot": 0, "occupancy": "occupied", "status": "preliminary",
                        "class_name": None, "bbox": [100, 200, 150, 280]},
                   ]}]
        labels = [{"session_id": "s", "match_id": "match-001", "frame_id": 10,
                   "slot": 0, "class_name": "giant_skeleton", "status": "reliable_pseudo",
                   "source": "dino_template_temporal", "score": 0.84,
                   "algorithm_version": "dinov2-template-v1",
                   "evidence": ["occupied_slot", "template_embedding", "prototype_margin",
                                "same_identity_neighbor"]}]

        merged = merge_embedding_labels(frames, labels)

        self.assertEqual(merged[0]["slots"][0]["class_name"], "giant_skeleton")
        self.assertIsNone(merged[0]["slots"][1]["class_name"])
        self.assertIsNone(merged[1]["slots"][0]["class_name"])

    def test_visual_labels_override_only_the_reviewed_object_and_keep_source(self):
        from utils.ml_pipeline import merge_visual_labels

        frames = [{"session_id": "s", "match_id": "match-001", "frame_id": 10,
                   "split": "train", "slots": [
                       {"slot": 0, "occupancy": "occupied", "status": "reliable_pseudo",
                        "class_name": "bomber", "bbox": [100, 200, 150, 280]},
                       {"slot": 1, "occupancy": "occupied", "status": "preliminary",
                        "class_name": None, "bbox": None},
                   ]}]
        labels = [{"session_id": "s", "match_id": "match-001", "frame_id": 10,
                   "slot": 0, "class_name": "giant_skeleton", "bbox": [100, 180, 160, 290],
                   "occupancy": "occupied", "stars": None, "split": "train",
                   "status": "visual_verified", "source": "codex_visual_review",
                   "evidence": ["visual_identity", "visual_bbox"]}]

        merged = merge_visual_labels(frames, labels)

        self.assertEqual(merged[0]["slots"][0]["class_name"], "giant_skeleton")
        self.assertEqual(merged[0]["slots"][0]["status"], "visual_verified")
        self.assertEqual(merged[0]["slots"][0]["source"], "codex_visual_review")
        self.assertIsNone(merged[0]["slots"][1]["class_name"])

    def test_visual_labels_never_enter_fixed_test_matches(self):
        from utils.ml_pipeline import merge_visual_labels

        frames = [{"session_id": "s", "match_id": "match-006", "frame_id": 10,
                   "split": "test", "slots": [
                       {"slot": 0, "occupancy": "occupied", "status": "preliminary",
                        "class_name": None, "bbox": [100, 200, 150, 280]},
                   ]}]
        labels = [{"session_id": "s", "match_id": "match-006", "frame_id": 10,
                   "slot": 0, "class_name": "giant_skeleton", "bbox": [100, 180, 160, 290],
                   "occupancy": "occupied", "split": "test", "status": "visual_verified",
                   "source": "codex_visual_review", "evidence": ["visual_identity"]}]

        merged = merge_visual_labels(frames, labels, fixed_test_groups={"s/match-006"})

        self.assertIsNone(merged[0]["slots"][0]["class_name"])

    def test_cached_labeled_frames_still_load_session_events(self):
        from utils import ml_pipeline

        with tempfile.TemporaryDirectory() as temp:
            artifacts = Path(temp) / "artifacts"
            session = Path(temp) / "session"
            artifacts.mkdir()
            session.mkdir()
            (session / "events.jsonl").write_text("", encoding="utf-8")
            frames = []
            manifest = []
            for frame_id in (1, 2):
                image_path = session / f"{frame_id}.png"
                slots = [{"slot": index, "occupancy": "empty", "class_name": None,
                          "stars": None, "recognition_score": None, "occupancy_score": 0.99,
                          "bbox": None} for index in range(5)]
                slots[0].update({"occupancy": "occupied", "class_name": "archer",
                                 "recognition_score": 0.95, "bbox": [10, 20, 30, 60]})
                manifest.append({"path": str(image_path), "sha256": str(frame_id),
                                 "session_id": "s", "session_dir": str(session),
                                 "match_id": "match-001", "frame_id": frame_id,
                                 "phase": "deploy", "split": "train", "selected": True})
                frames.append({"path": str(Path(temp) / "old" / f"{frame_id}.png"), "sha256": str(frame_id),
                               "session_id": "s", "session_dir": str(session),
                               "match_id": "match-001", "frame_id": frame_id,
                               "split": "train", "selected": True,
                               "algorithm_version": ml_pipeline.ALGORITHM_VERSION,
                               "slots": slots})
            (artifacts / "manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in manifest), encoding="utf-8")
            (artifacts / "frames_labeled.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in frames), encoding="utf-8")

            with patch.object(ml_pipeline, "ARTIFACTS", artifacts):
                labels = ml_pipeline.label()

        self.assertEqual(len(labels), 10)
        self.assertEqual(sum(row["status"] == "reliable_pseudo" for row in labels), 2)
        self.assertTrue(all(str(session) in row["image"] for row in labels))

    def test_prototype_match_requires_similarity_and_class_margin(self):
        result = cosine_margin_match({"archer": 0.91, "barbarian": 0.62}, 0.75, 0.12)
        self.assertEqual(result[0], "archer")
        self.assertAlmostEqual(result[1], 0.91)
        self.assertAlmostEqual(result[2], 0.29)

        result = cosine_margin_match({"archer": 0.91, "barbarian": 0.88}, 0.75, 0.12)
        self.assertIsNone(result[0])
        self.assertAlmostEqual(result[2], 0.03)

        result = cosine_margin_match({"archer": 0.70, "barbarian": 0.20}, 0.75, 0.12)
        self.assertIsNone(result[0])
        self.assertAlmostEqual(result[2], 0.50)

    def test_prototype_scores_keep_separate_class_evidence(self):
        import numpy as np

        embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
        references = np.asarray([[0.9, 0.1], [0.7, 0.7], [0.0, 1.0]], dtype=np.float32)
        scores = prototype_scores(embeddings, references, ["archer", "archer", "barbarian"])

        self.assertEqual(set(scores[0]), {"archer", "barbarian"})
        self.assertGreater(scores[0]["archer"], scores[0]["barbarian"])

    def test_loss_summary_separates_historical_test_labels_and_class_support(self):
        manifest = [
            {"session_id": "s", "match_id": "match-001", "frame_id": 1,
             "split": "train", "selected": True},
            {"session_id": "s", "match_id": "match-002", "frame_id": 1,
             "split": "train", "selected": True},
            {"session_id": "s", "match_id": "match-006", "frame_id": 1,
             "split": "test", "selected": True},
        ]
        labels = [
            {"session_id": "s", "match_id": "match-001", "frame_id": 1, "split": "train",
             "status": "reliable_pseudo", "class_name": "archer"},
            {"session_id": "s", "match_id": "match-001", "frame_id": 1, "split": "train",
             "status": "reliable_pseudo", "class_name": "archer"},
            {"session_id": "s", "match_id": "match-002", "frame_id": 1, "split": "train",
             "status": "reliable_pseudo", "class_name": "archer"},
            {"session_id": "s", "match_id": "match-006", "frame_id": 1, "split": "test",
             "status": "reliable_pseudo", "class_name": "barbarian"},
            {"session_id": "s", "match_id": "match-002", "frame_id": 2, "split": "train",
             "status": "preliminary", "class_name": "unknown"},
        ]

        summary = summarize_pipeline_losses(
            manifest, labels, fixed_test_groups={"s/match-006"}, min_examples=2,
            min_matches=2, export_skips={"duplicate": 1},
        )

        self.assertEqual(summary["frames"]["joined"], 3)
        self.assertEqual(summary["frames"]["selected"], 3)
        self.assertEqual(summary["labels"]["reliable_by_split"]["test"], 1)
        self.assertEqual(summary["labels"]["reliable_selected_by_split"]["train"], 3)
        self.assertEqual(summary["labels"]["reliable_train_by_class"], {"archer": 3})
        self.assertEqual(summary["class_filter"]["eligible"], ["archer"])
        self.assertEqual(summary["class_filter"]["excluded_train_labels"], 0)
        self.assertEqual(summary["historical_test_labels"], 1)
        self.assertEqual(summary["export_skips"], {"duplicate": 1})

    def test_discovery_joins_recorded_frames_to_match_and_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            session = Path(temp) / "session-demo"
            (session / "frames").mkdir(parents=True)
            (session / "metadata.json").write_text(json.dumps({"session_id": "demo"}), encoding="utf-8")
            (session / "frames" / "000007.png").write_bytes(b"png")
            events = [
                {"event_type": "frame_seen", "frame_id": 7, "match_id": "match-002",
                 "phase": "deploy", "data": {"path": "frames/000007.png", "reason": "phase_deploy"}},
                {"event_type": "frame_seen", "frame_id": 8, "match_id": "match-002",
                 "phase": "battle", "data": {"path": "frames/000008.png", "reason": "phase_battle"}},
            ]
            (session / "events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events), encoding="utf-8")

            frames = discover_frames(session)

        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["match_id"], "match-002")
        self.assertEqual(frames[0]["frame_id"], 7)
        self.assertEqual(frames[0]["phase"], "deploy")

    def test_match_split_keeps_groups_together_and_honors_fixed_test(self):
        rows = [
            {"session_id": "s1", "match_id": "match-001", "frame_id": n}
            for n in range(20)
        ] + [
            {"session_id": "s1", "match_id": f"match-{i:03}", "frame_id": 1}
            for i in range(2, 8)
        ]

        first = assign_splits(rows, {"s1/match-001"}, seed=42)
        second = assign_splits(rows, {"s1/match-001"}, seed=42)

        self.assertEqual(first, second)
        self.assertEqual({r["split"] for r in first if r["match_id"] == "match-001"}, {"test"})
        by_match = {}
        for row in first:
            by_match.setdefault((row["session_id"], row["match_id"]), set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in by_match.values()))
        self.assertIn("validation", {r["split"] for r in first})
        self.assertIn("train", {r["split"] for r in first})

    def test_only_temporally_supported_valid_boxes_are_reliable(self):
        label = {
            "bbox": [10, 20, 30, 60], "class_name": "knight", "stars": None,
            "source": "bench_reader", "status": "reliable_pseudo",
            "score": 0.91, "evidence": ["occupied_slot", "same_identity_neighbor"],
        }

        self.assertTrue(is_reliable_label(label, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "bbox": [10, 20, 10, 60]}, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "evidence": ["same_identity_neighbor"]}, 900, 1600))
        self.assertFalse(is_reliable_label({**label, "score": 0.74}, 900, 1600))

    def test_embedding_pseudo_labels_require_embedding_and_margin_provenance(self):
        label = {
            "bbox": [10, 20, 30, 60], "class_name": "giant_skeleton", "stars": None,
            "source": "dino_template_temporal", "status": "reliable_pseudo",
            "score": 0.84,
            "evidence": ["occupied_slot", "template_embedding", "prototype_margin",
                         "same_identity_neighbor"],
        }

        self.assertTrue(is_reliable_label(label, 900, 1600))
        self.assertFalse(is_reliable_label(
            {**label, "evidence": ["occupied_slot", "same_identity_neighbor"]}, 900, 1600))

    def test_sha256_file_is_stable_and_distinguishes_content(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.png"
            second = Path(temp) / "second.png"
            first.write_bytes(b"same")
            second.write_bytes(b"same")
            digest = sha256_file(first)
            self.assertEqual(digest, sha256_file(second))
            second.write_bytes(b"different")
            self.assertNotEqual(digest, sha256_file(second))

    def test_boundary_scan_ignores_events_without_frame_ids(self):
        events = [
            {"event_type": "match_boundary_assumed", "frame_id": None, "match_id": "match-002"},
            {"event_type": "buy_outcome", "frame_id": 12, "match_id": "match-002"},
        ]

        self.assertFalse(crosses_transaction_boundary(events[:1], "match-002", 10, 14))
        self.assertTrue(crosses_transaction_boundary(events, "match-002", 10, 14))

    def test_slot_crop_keeps_fixed_bench_geometry(self):
        import numpy as np

        crop, offset = slot_crop(np.zeros((1600, 900, 3), dtype=np.uint8), 2)

        self.assertEqual(crop.shape, (170, 94, 3))
        self.assertEqual(offset, (348, 1190))

    def test_pipeline_config_round_trips_as_json(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pipeline.json"
            written = save_config(path)
            loaded = load_config(path)

        self.assertEqual(loaded, written)
        self.assertEqual(loaded["epochs"], 40)
        self.assertEqual(loaded["device"], "cuda:0")

    def test_training_resume_uses_cache_checkpoint_and_fresh_data_paths(self):
        same = {"dataset_sha256": "abc", "epochs_requested": 40}
        changed = {"dataset_sha256": "old", "epochs_requested": 40}

        self.assertEqual(training_action(same, "abc", 40, has_best=True, has_last=True), "reuse")
        self.assertEqual(training_action(None, "abc", 40, has_best=False, has_last=True), "resume")
        self.assertEqual(training_action(changed, "abc", 40, has_best=True, has_last=True), "new_from_best")
        self.assertEqual(training_action(None, "abc", 40, has_best=False, has_last=False), "fresh")

    def test_fresh_training_does_not_start_from_the_previous_candidate(self):
        from utils.ml_pipeline import starting_weights_for_training

        self.assertIsNone(starting_weights_for_training("old-best.pt", fresh=True))
        self.assertEqual(starting_weights_for_training("old-best.pt", fresh=False),
                         "old-best.pt")

    def test_pipeline_import_does_not_load_or_mutate_game_bot(self):
        script = "import sys; import utils.ml_pipeline; assert 'bot' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from utils.purchase_localization import (find_confirmed_sequences, locate_single_addition,
                                         localize_images, promote_purchase_candidate)


class PurchaseLocalizationTests(unittest.TestCase):
    def test_pipeline_joins_confirmed_frames_and_writes_supported_bench_label(self):
        import cv2
        import numpy as np
        from utils import ml_pipeline
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            artifacts, session = root / "artifacts", root / "recordings" / "session"
            artifacts.mkdir()
            session.mkdir(parents=True)
            (root / "grid_positions.json").write_text("[]", encoding="utf-8")
            frames = []
            for frame_id in (1, 2, 3):
                image = np.zeros((1600, 900, 3), dtype=np.uint8)
                if frame_id > 1:
                    image[1200:1300, 170:230] = 200
                path = session / f"{frame_id}.png"
                cv2.imwrite(str(path), image)
                slot = {"slot": 0, "occupancy": "empty" if frame_id == 1 else "occupied",
                        "class_name": None if frame_id == 1 else "knight", "recognition_score": .95,
                        "bbox": [170, 1200, 230, 1280], "status": "preliminary"}
                frames.append({"session_id": "s", "session_dir": str(session), "match_id": "m1",
                               "frame_id": frame_id, "split": "train", "path": str(path),
                               "selected": True, "slots": [slot]})
            (artifacts / "frames_labeled.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in frames), encoding="utf-8")
            events = [{"event_type": "collection_purchase", "match_id": "m1", "action_id": "a1",
                       "data": {"status": "CONFIRMED", "frame_before": 1, "frame_after": 2, "name": "knight"}},
                      {"event_type": "collection_post_animation", "match_id": "m1", "action_id": "a1",
                       "frame_id": 3, "data": {"status": "CONFIRMED"}}]
            events += [{"event_type": "frame_seen", "session_id": "s", "match_id": "m1",
                        "frame_id": i, "phase": "deploy", "data": {"path": f"frames/{i:06d}.png"}}
                       for i in (1, 2, 3)]
            (session / "frames").mkdir()
            for i in (1, 2, 3):
                (session / f"{i}.png").replace(session / "frames" / f"{i:06d}.png")
            for row in frames:
                row["path"] = str(session / "frames" / f"{row['frame_id']:06d}.png")
            (session / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
            scores = [{"knight": .95, "archer": .7}, {"knight": .94, "archer": .7}]
            class Slot:
                def __init__(self, occupancy):
                    self.index, self.occupancy = 0, occupancy
                    self.unit_box, self.unit_name, self.recognition_score = (170, 1200, 60, 80), "knight", .95
            class Observation:
                def __init__(self, occupancy): self.slots = [Slot(occupancy)]
            with patch.object(ml_pipeline, "ROOT", root), patch.object(ml_pipeline, "ARTIFACTS", artifacts), \
                 patch.object(ml_pipeline, "RECORDINGS", root / "recordings"), \
                 patch("core.bench_reader.BenchReader.read", side_effect=[Observation("empty"), Observation("occupied"), Observation("occupied")]), \
                 patch("utils.ml_embeddings.load_template_references", return_value=(np.zeros((2, 2)), ["knight", "archer"], [])), \
                 patch("utils.ml_embeddings.extract_embeddings", return_value=np.zeros((2, 2))), \
                 patch("utils.ml_embeddings.prototype_scores", return_value=scores), \
                 patch.object(ml_pipeline, "load_config", return_value={"embedding_cache_dir": str(root / "cache"),
                     "embedding_batch_size": 2, "embedding_min_similarity": .8, "embedding_min_margin": .06,
                     "label_score_threshold": .8, "seed": 1}):
                report = ml_pipeline.purchase_research()
                labels = ml_pipeline._load_jsonl(artifacts / "purchase_labels.jsonl")
                self.assertEqual(report["confirmed_sequences"], 1)
                candidates = ml_pipeline._load_jsonl(artifacts / "purchase_candidates.jsonl")
                self.assertEqual(candidates[0]["location"]["location"], "bench:0")
                self.assertEqual(candidates[0]["template_name"], "knight")
                self.assertEqual(candidates[0]["prototype_after"], "knight")
                self.assertEqual(candidates[0]["prototype_settled"], "knight")
                from utils.purchase_localization import promote_purchase_candidate
                self.assertTrue(promote_purchase_candidate(candidates[0]), repr(candidates[0]))
                self.assertEqual(report["bench_labels"], 1)
                self.assertEqual(labels[0]["action_id"], "a1")
                self.assertTrue(ml_pipeline.is_reliable_label(labels[0], 900, 1600))

    def test_localizes_field_pixels_only_when_stable_and_single(self):
        import numpy as np
        before = np.zeros((1600, 900, 3), dtype=np.uint8)
        after = before.copy()
        after[845:860, 245:275] = (255, 100, 0)
        slots = [{"slot": 0, "occupancy": "empty"}]
        cells = [{"name": "camp[0,0]", "rect": [240, 840, 300, 900]}]
        result = localize_images([before, after, after.copy()], [slots, slots, slots], cells)
        self.assertEqual(result["location"], "field:camp[0,0]")
        self.assertEqual(result["rect"], [240, 840, 300, 900])
        self.assertIsNone(localize_images([before, after, before], [slots, slots, slots], cells))

    def test_sequences_require_confirmed_purchase_and_matching_settled_frame(self):
        events = [
            {"event_type": "collection_purchase", "event_id": 10, "match_id": "m1", "action_id": "a1",
             "data": {"status": "CONFIRMED", "frame_before": 1, "frame_after": 2, "name": "knight"}},
            {"event_type": "collection_post_animation", "event_id": 11, "match_id": "m1", "action_id": "a1",
             "frame_id": 3, "data": {"status": "CONFIRMED"}}]
        frames = {i: {"frame_id": i, "match_id": "m1", "split": "train"} for i in (1, 2, 3)}
        sequences = find_confirmed_sequences(events, frames)
        self.assertEqual(len(sequences), 1)
        self.assertEqual((sequences[0]["name"], sequences[0]["settled_frame"]), ("knight", 3))
        failed = [{**events[0], "data": {**events[0]["data"], "status": "UNKNOWN"}}, events[1]]
        self.assertEqual(find_confirmed_sequences(failed, frames), [])
        wrong_match = [events[0], {**events[1], "match_id": "m2"}]
        self.assertEqual(find_confirmed_sequences(wrong_match, frames), [])
        wrong_split = {**frames, 3: {**frames[3], "split": "validation"}}
        self.assertEqual(find_confirmed_sequences(events, wrong_split), [])
        interleaved = [events[0], {"event_type": "buy_attempt", "event_id": 10.5,
                                  "match_id": "m1", "action_id": "a2"}, events[1]]
        self.assertEqual(find_confirmed_sequences(interleaved, frames), [])

    def test_locates_one_stable_new_field_or_bench_unit(self):
        for location in ("bench:0", "field:camp[0,0]"):
            with self.subTest(location=location):
                before = {location: "empty", "bench:1": "occupied"}
                after = {location: "occupied", "bench:1": "occupied"}
                result = locate_single_addition(before, after, after, {location: 25.0})
                self.assertEqual(result, location)

    def test_rejects_multiple_changes_unknowns_disappearance_and_unstable_frames(self):
        before = {"bench:0": "empty", "field:0": "empty"}
        after = {"bench:0": "occupied", "field:0": "occupied"}
        self.assertIsNone(locate_single_addition(before, after, after, {"bench:0": 50, "field:0": 50}))
        self.assertIsNone(locate_single_addition(before, {"bench:0": "occupied", "field:0": "unknown"},
                                                 after, {"bench:0": 50}))
        self.assertIsNone(locate_single_addition({"bench:0": "occupied"}, {"bench:0": "empty"},
                                                 {"bench:0": "empty"}, {"bench:0": 50}))
        self.assertIsNone(locate_single_addition(before, {"bench:0": "occupied", "field:0": "empty"},
                                                 before, {"bench:0": 50}))

    def test_purchase_name_alone_cannot_create_identity_label(self):
        candidate = {"status": "CONFIRMED", "location": "bench:0", "name": "knight",
                     "template_name": "knight", "template_score": .9,
                     "prototype_after": "knight", "prototype_settled": "knight",
                     "prototype_score_after": .9, "prototype_score_settled": .9,
                     "prototype_margin_after": .1, "prototype_margin_settled": .1,
                     "bbox": [160, 1200, 230, 1280]}
        self.assertTrue(promote_purchase_candidate(candidate))
        for patch in ({"status": "UNKNOWN"}, {"location": "field:0"},
                      {"prototype_after": None}, {"prototype_settled": "archer"},
                      {"template_name": "archer"}, {"bbox": None}):
            self.assertFalse(promote_purchase_candidate({**candidate, **patch}))

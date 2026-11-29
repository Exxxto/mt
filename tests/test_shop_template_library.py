import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from utils.shop_template_library import extract_candidates


class ShopTemplateLibraryTests(unittest.TestCase):
    def test_extracts_shop_slot_with_recording_provenance_and_unverified_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = root / "recordings" / "session-a"
            frames = session / "frames"
            frames.mkdir(parents=True)
            screen = np.zeros((1600, 900, 3), dtype=np.uint8)
            screen[1385:1535, 195:315] = np.random.default_rng(7).integers(
                0, 256, (150, 120, 3), dtype=np.uint8
            )
            cv2.imwrite(str(frames / "000012.png"), screen)
            cv2.imwrite(str(frames / "000013.png"), screen)
            events = [
                {"event_type": "frame_seen", "frame_id": 12,
                 "data": {"path": "frames/000012.png"}},
                {"event_type": "frame_seen", "frame_id": 13,
                 "data": {"path": "frames/000013.png"}},
                {"event_type": "state_snapshot", "frame_id": 12, "match_id": "match-002",
                 "phase": "deploy", "data": {"snapshot_source": "shop_observation",
                 "elixir": {"value": 5},
                 "shop_cards": [{"name": "archer", "slot_index": 0, "match_score": 0.91,
                                  "cost": {"value": 3}, "visual_state": "dim"}] }},
                {"event_type": "state_snapshot", "frame_id": 13, "match_id": "match-002",
                 "phase": "deploy", "data": {"snapshot_source": "shop_observation",
                 "elixir": {"value": 5},
                 "shop_cards": [{"name": "archer", "slot_index": 0, "match_score": 0.91,
                                  "cost": {"value": 3}, "visual_state": "dim"}] }},
            ]
            (session / "events.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
            )

            candidates = extract_candidates(root / "recordings", root / "out")

            self.assertEqual(len(candidates), 1)
            candidate = candidates[0]
            self.assertEqual(candidate["name"], "archer")
            self.assertEqual(candidate["match_id"], "match-002")
            self.assertEqual(candidate["frame_id"], 12)
            self.assertEqual(candidate["slot_index"], 0)
            self.assertEqual(candidate["crop_xyxy"], [195, 1385, 315, 1535])
            self.assertEqual(candidate["visual_state"], "light")
            self.assertEqual(candidate["recorded_visual_state"], "dim")
            self.assertEqual(candidate["visual_state_method"], "affordability")
            self.assertEqual(candidate["review_status"], "candidate_unverified")
            crop = cv2.imread(str(root / "out" / candidate["image_path"]))
            self.assertEqual(crop.shape[:2], (150, 120))
            sheet = cv2.imread(str(root / "out" / "contact-light.jpg"))
            self.assertIsNotNone(sheet)
            report = json.loads((root / "out" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["observed"], 2)
            self.assertEqual(report["saved"], 1)
            self.assertEqual(report["duplicate_rejected"], 1)


if __name__ == "__main__":
    unittest.main()

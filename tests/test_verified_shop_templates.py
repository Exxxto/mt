import json
from pathlib import Path
import unittest

import cv2


class VerifiedShopTemplateTests(unittest.TestCase):
    def test_current_roster_has_one_verified_card_per_state(self):
        root = Path("templates/shop_library/verified")
        rows = [json.loads(line) for line in
                (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        expected = {
            "archer", "archer_queen", "baby_dragon", "bandit", "barbarian",
            "bomber", "boss_bandit", "dark_prince", "dart_goblin", "firecracker",
            "giant", "giant_skeleton", "goblin_cage", "goblin_demolisher",
            "goblin_machine", "golden_knight", "hog_rider", "knight", "magic_archer",
            "mega_knight", "mini_pekka", "musketeer", "princess", "royal_ghost",
            "royal_giant", "skeleton_king", "spear_goblin", "valkyrie", "witch",
        }

        self.assertEqual({row["name"] for row in rows}, expected)
        self.assertEqual(len(rows), 2 * len(expected))
        self.assertEqual({(row["name"], row["visual_state"]) for row in rows},
                         {(name, state) for name in expected for state in ("light", "dim")})
        for row in rows:
            self.assertEqual(row["review_status"], "visually_verified")
            image = cv2.imread(str(root / row["image_path"]))
            self.assertIsNotNone(image)
            self.assertEqual(image.shape[:2], (150, 120))


if __name__ == "__main__":
    unittest.main()

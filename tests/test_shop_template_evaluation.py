import unittest

from utils.evaluate_shop_template_library import _crop, summarize


class ShopTemplateEvaluationTests(unittest.TestCase):
    def test_crop_variants_keep_the_intended_shop_card_regions(self):
        import numpy as np

        tile = np.zeros((150, 120, 3), dtype=np.uint8)

        self.assertEqual(_crop(tile, "full").shape[:2], (150, 120))
        self.assertEqual(_crop(tile, "interior").shape[:2], (120, 111))
        self.assertEqual(_crop(tile, "no_cost").shape[:2], (150, 85))
        self.assertEqual(_crop(tile, "no_frame").shape[:2], (134, 104))
        self.assertEqual(_crop(tile, "no_synergy").shape[:2], (123, 120))
        self.assertEqual(_crop(tile, "artwork").shape[:2], (107, 113))
        self.assertEqual(_crop(tile, "artwork_clean").shape[:2], (101, 88))

    def test_summary_counts_unknowns_false_names_and_breakdowns(self):
        rows = [
            {"truth": "archer", "prediction": "archer", "slot": 0,
             "availability": "light"},
            {"truth": "archer", "prediction": "knight", "slot": 1,
             "availability": "dim"},
            {"truth": "knight", "prediction": None, "slot": 2,
             "availability": "unknown"},
        ]

        result = summarize(rows, roster=["archer", "knight", "witch"])

        self.assertEqual(result["totals"], {
            "samples": 3, "correct": 1, "wrong": 1, "unknown": 1,
            "accuracy": 1 / 3, "precision": 1 / 2, "recall": 1 / 3,
        })
        self.assertEqual(result["by_class"]["witch"]["samples"], 0)
        self.assertEqual(result["by_slot"]["2"]["unknown"], 1)
        self.assertEqual(result["by_availability"]["dim"]["wrong"], 1)


if __name__ == "__main__":
    unittest.main()

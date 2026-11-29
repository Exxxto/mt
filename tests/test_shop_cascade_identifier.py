import unittest
import importlib.util
from unittest.mock import patch

import numpy as np

from core.card_identifier import CardIdentifier
from core.shop_recognition import ShopCascadeIdentifier


class StubIdentifier:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def identify_detailed(self, _tile, use_clahe=False):
        self.calls += 1
        return dict(self.result)


class NormalizingIdentifier:
    names = frozenset({"knight", "archer"})

    def __init__(self):
        self.calls = []

    def identify_detailed(self, _tile, use_clahe=False):
        self.calls.append(use_clahe)
        return {"name": "knight", "candidate_name": "knight",
                "score": 0.78 if use_clahe else 0.42,
                "inliers": 20, "second_name": "archer", "margin": 0.3,
                "visual_state": "dim",
                "method": "shop_templates_clahe" if use_clahe else "shop_templates"}


class CaptureRankedIdentifier:
    def __init__(self):
        self.tile = None

    def identify_ranked_detailed(self, tile, use_clahe=False):
        self.tile = tile
        return {"candidates": [{"name": "knight", "score": 0.8, "inliers": 20},
                               {"name": "archer", "score": 0.4, "inliers": 10}]}


class ShopCascadeIdentifierTests(unittest.TestCase):
    def test_confidence_gated_shop_cascade_exists(self):
        self.assertIsNotNone(importlib.util.find_spec("core.shop_recognition"))

    def test_card_identifier_exposes_ranked_candidates(self):
        identifier = CardIdentifier({})

        self.assertTrue(hasattr(identifier, "identify_ranked_detailed"))

    def test_ranked_result_keeps_second_candidate_for_margin_check(self):
        identifier = CardIdentifier({})
        candidates = [
            {"name": "knight", "inliers": 18, "score": 0.81},
            {"name": "magic_archer", "inliers": 12, "score": 0.52},
        ]
        with patch.object(identifier, "_rank", return_value=candidates):
            result = identifier.identify_ranked_detailed(
                np.zeros((150, 120, 3), dtype=np.uint8))

        self.assertEqual(result["name"], "knight")
        self.assertEqual(result["candidates"], candidates)

    def test_confident_fast_result_skips_fallback(self):
        fast = StubIdentifier({"name": "knight", "candidate_name": "knight",
                               "score": 0.82, "inliers": 30, "second_name": "archer",
                               "second_score": 0.4, "margin": 0.42,
                               "visual_state": "light"})
        fallback = StubIdentifier({"name": "archer", "score": 0.9})
        cascade = ShopCascadeIdentifier(fast, fallback, known_names={"knight", "archer"})

        result = cascade.identify_detailed(np.zeros((150, 120, 3), dtype=np.uint8))

        self.assertEqual(result["name"], "knight")
        self.assertEqual(result["method"], "shop_templates")
        self.assertIsNone(result["fallback_reason"])
        self.assertEqual(fallback.calls, 0)

    def test_low_score_and_small_margin_call_fallback(self):
        for score, margin, expected_reason in ((0.5, 0.4, "low_similarity"),
                                               (0.8, 0.1, "small_margin")):
            with self.subTest(score=score, margin=margin):
                fast = StubIdentifier({"name": "knight", "candidate_name": "knight",
                                       "score": score, "inliers": 20,
                                       "second_name": "archer", "margin": margin,
                                       "visual_state": "light"})
                fallback = StubIdentifier({"name": "archer", "score": 0.7})
                cascade = ShopCascadeIdentifier(fast, fallback,
                                                known_names={"knight", "archer"})

                result = cascade.identify_detailed(np.zeros((150, 120, 3), dtype=np.uint8))

                self.assertEqual(result["name"], "archer")
                self.assertEqual(result["fallback_reason"], expected_reason)
                self.assertEqual(fallback.calls, 1)

    def test_similar_pair_uses_stricter_margin(self):
        fast = StubIdentifier({"name": "mega_knight", "candidate_name": "mega_knight",
                               "score": 0.8, "inliers": 20, "second_name": "dark_prince",
                               "margin": 0.2, "visual_state": "dim"})
        fallback = StubIdentifier({"name": "dark_prince", "score": 0.6})
        cascade = ShopCascadeIdentifier(fast, fallback,
                                        known_names={"mega_knight", "dark_prince"})

        result = cascade.identify_detailed(np.zeros((150, 120, 3), dtype=np.uint8))

        self.assertEqual(result["fallback_reason"], "small_margin")
        self.assertEqual(result["name"], "dark_prince")

    def test_mega_knight_or_dark_prince_requires_a_runner_up(self):
        fast = StubIdentifier({"name": "dark_prince", "candidate_name": "dark_prince",
                               "score": 0.81, "inliers": 20, "second_name": None,
                               "margin": None, "visual_state": "dim"})
        fallback = StubIdentifier({"name": "mega_knight", "score": 0.7})
        cascade = ShopCascadeIdentifier(fast, fallback,
                                        known_names={"mega_knight", "dark_prince"})

        result = cascade.identify_detailed(np.zeros((150, 120, 3), dtype=np.uint8))

        self.assertEqual(result["fallback_reason"], "missing_runner_up")
        self.assertEqual(result["name"], "mega_knight")

    def test_dim_low_similarity_retries_clahe_before_old_fallback(self):
        fast = NormalizingIdentifier()
        fallback = StubIdentifier({"name": "archer", "score": 0.7})
        cascade = ShopCascadeIdentifier(fast, fallback,
                                        known_names={"knight", "archer"})

        result = cascade.identify_detailed(np.zeros((150, 120, 3), dtype=np.uint8))

        self.assertEqual(fast.calls, [False, True])
        self.assertEqual(result["method"], "shop_templates_clahe")
        self.assertEqual(result["name"], "knight")
        self.assertEqual(fallback.calls, 0)

    def test_ambiguous_state_unknown_class_and_unknown_fallback_stay_safe(self):
        cases = (
            ({"name": "knight", "candidate_name": "knight", "score": 0.9,
              "inliers": 20, "margin": 0.5, "visual_state": "unknown"},
             {"name": "knight"}, "ambiguous_visual_state", "knight"),
            ({"name": "electro_giant", "candidate_name": "electro_giant", "score": 0.9,
              "inliers": 20, "margin": 0.5, "visual_state": "light"},
             {"name": "electro_giant"}, "unknown_fallback_class", None),
            ({"name": None, "candidate_name": None, "score": None,
              "inliers": 0, "margin": None, "visual_state": "dim"},
             {"name": None}, "no_candidate", None),
        )
        for fast_result, fallback_result, expected_reason, expected_name in cases:
            with self.subTest(expected_reason=expected_reason):
                cascade = ShopCascadeIdentifier(
                    StubIdentifier(fast_result), StubIdentifier(fallback_result),
                    known_names={"knight", "archer", "mega_knight", "dark_prince"})

                result = cascade.identify_detailed(
                    np.zeros((150, 120, 3), dtype=np.uint8))

                self.assertEqual(result["fallback_reason"], expected_reason)
                self.assertEqual(result["name"], expected_name)

    def test_fast_identifier_returns_unknown_state_instead_of_using_cost(self):
        from core.shop_recognition import ShopTemplateIdentifier

        tile = np.full((150, 120, 3), 92, dtype=np.uint8)
        state, brightness = ShopTemplateIdentifier.visual_state(tile)

        self.assertEqual(state, "unknown")
        self.assertAlmostEqual(brightness, 92.0)

    def test_fast_identifier_matches_artwork_crop_without_cost_badge(self):
        from core.shop_recognition import ShopTemplateIdentifier

        identifier = ShopTemplateIdentifier.__new__(ShopTemplateIdentifier)
        model = CaptureRankedIdentifier()
        identifier.identifiers = {"light": model, "dim": model}
        tile = np.full((150, 120, 3), 150, dtype=np.uint8)
        tile[18:125, 5:118] = 75

        result = identifier.identify_detailed(tile)

        self.assertEqual(model.tile.shape, (107, 113, 3))
        np.testing.assert_array_equal(model.tile, tile[18:125, 5:118])
        self.assertEqual(result["name"], "knight")


if __name__ == "__main__":
    unittest.main()

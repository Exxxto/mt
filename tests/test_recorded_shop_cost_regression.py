import unittest
from pathlib import Path

import cv2

from core.board_state import BoardReader
from core.image_processing import ImageProcessor


SESSION_FRAMES = (
    Path(__file__).resolve().parents[1]
    / "recordings/2026-11-29_17-20-30_session-2151f171d08e4364b7de4c02f64d580e/frames"
)


@unittest.skipUnless(SESSION_FRAMES.is_dir(), "requires the local source recording")
class RecordedShopCostRegressionTests(unittest.TestCase):
    def test_reads_costs_when_badge_is_shifted_up(self):
        reader = BoardReader(ImageProcessor(), identifier=object())
        cases = ((53, 2, 3), (107, 0, 5), (180, 2, 2))

        for frame_id, slot, expected in cases:
            with self.subTest(frame_id=frame_id, slot=slot):
                screen = cv2.imread(str(SESSION_FRAMES / f"{frame_id:06}.png"))
                self.assertEqual(reader._read_cost(screen, slot), expected)

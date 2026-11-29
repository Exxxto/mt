import unittest

from tools.annotator.interaction import DragSelection


class DragSelectionTests(unittest.TestCase):
    def test_box_finishes_in_all_four_drag_directions(self):
        for start, end in [((10, 10), (30, 40)), ((30, 40), (10, 10)),
                           ((30, 10), (10, 40)), ((10, 40), (30, 10))]:
            drag = DragSelection()
            drag.start(*start)
            self.assertEqual(drag.update(*end), (start, end))
            self.assertEqual(drag.finish(100, 100), (10.0, 10.0, 30.0, 40.0))

    def test_click_does_not_create_a_zero_area_annotation(self):
        drag = DragSelection()
        drag.start(10, 10)
        drag.update(11, 11)
        self.assertIsNone(drag.finish(100, 100))


if __name__ == "__main__":
    unittest.main()

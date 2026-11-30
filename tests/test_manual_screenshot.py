import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.manual_screenshot import count_screenshots, create_match_folder, save_screenshot


class ManualScreenshotTests(unittest.TestCase):
    def test_saves_multiple_lossless_full_size_screenshots_in_a_match_folder(self):
        class ADB:
            def screenshot(self):
                return np.full((1600, 900, 3), 127, dtype=np.uint8)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            match = create_match_folder(root)
            first = save_screenshot(ADB(), match)
            second = save_screenshot(ADB(), match)
            self.assertNotEqual(first, second)
            self.assertEqual(count_screenshots(root), 2)
            for path in (first, second):
                self.assertRegex(path.name, r"^\d{8}_\d{6}_\d{3}(?:-\d+)?\.png$")
                with Image.open(path) as image:
                    self.assertEqual(image.size, (900, 1600))
                    self.assertEqual(image.format, "PNG")
                    self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))

    def test_capture_failure_leaves_no_image_file(self):
        class ADB:
            def screenshot(self):
                raise RuntimeError("device disconnected")

        with tempfile.TemporaryDirectory() as temp:
            match = create_match_folder(Path(temp))
            with self.assertRaisesRegex(RuntimeError, "device disconnected"):
                save_screenshot(ADB(), match)
            self.assertEqual(count_screenshots(Path(temp)), 0)


if __name__ == "__main__":
    unittest.main()

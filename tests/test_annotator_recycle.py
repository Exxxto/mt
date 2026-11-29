import sys
import tempfile
import unittest
from pathlib import Path

from tools.annotator.recycle import move_to_recycle_bin


@unittest.skipUnless(sys.platform == "win32", "Windows Shell recycle operation")
class RecycleBinTests(unittest.TestCase):
    def test_file_is_moved_to_windows_recycle_bin(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "disposable-frame.png"
            source.write_bytes(b"test fixture")
            move_to_recycle_bin(source)
            self.assertFalse(source.exists())


if __name__ == "__main__":
    unittest.main()

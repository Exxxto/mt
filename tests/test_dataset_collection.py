import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core.dataset_collection import check_storage


class DatasetCollectionTests(unittest.TestCase):
    def test_storage_requires_room_for_session_and_reserve(self):
        with tempfile.TemporaryDirectory() as root:
            with patch("core.dataset_collection.shutil.disk_usage", return_value=Mock(free=1500)):
                self.assertTrue(check_storage(Path(root), 500, 1000))
                self.assertFalse(check_storage(Path(root), 501, 1000))

    def test_collection_cli_enables_verification_frames_and_duration(self):
        import bot
        with tempfile.TemporaryDirectory() as root:
            diagnostic = Mock(enabled=True)
            instance = Mock()
            with patch("sys.argv", ["bot.py", "--collect-dataset", "--diagnostics-dir", root]), \
                 patch("bot.DiagnosticsSession.create", return_value=diagnostic) as create, \
                 patch("bot.MergeTacticsBot", return_value=instance) as constructor, \
                 patch("core.dataset_collection.check_storage", return_value=True):
                bot.main()
            self.assertTrue(create.call_args.kwargs["record_frames"])
            self.assertTrue(constructor.call_args.kwargs["verify_actions"])
            self.assertTrue(constructor.call_args.kwargs["observe_bench"])
            self.assertEqual(instance.run.call_args.kwargs["duration"], 1800)
            self.assertIsNotNone(instance.game_logic.planner.dataset_selector)

    def test_collection_refuses_to_start_when_space_is_low(self):
        import bot
        with tempfile.TemporaryDirectory() as root:
            with patch("sys.argv", ["bot.py", "--collect-dataset", "--diagnostics-dir", root]), \
                 patch("bot.DiagnosticsSession.create") as create, \
                 patch("core.dataset_collection.check_storage", return_value=False):
                with self.assertRaises(SystemExit):
                    bot.main()
            create.assert_not_called()

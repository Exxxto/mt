import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from core.field_reader import FieldReader


class FieldReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        grid = json.loads(Path('grid_positions.json').read_text(encoding='utf-8'))
        self.grid_path = Path(self.temp.name) / 'grid.json'
        self.grid_path.write_text(json.dumps(grid), encoding='utf-8')
        self.reader = FieldReader(self.grid_path, field_templates='missing-field-templates',
                                  bench_templates='missing-bench-templates')

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def green_field():
        return np.full((1600, 900, 3), (30, 150, 45), dtype=np.uint8)

    def test_geometry_uses_eighteen_unique_camp_cells(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertEqual(len(result.cells), 18)
        self.assertEqual(len({cell.cell_id for cell in result.cells}), 18)
        camp = next(cell for cell in result.cells if cell.cell_id == 'camp[0,0]')
        self.assertEqual(camp.bounds, (244, 844, 328, 922))
        self.assertEqual(camp.center, (286, 883))

    def test_green_empty_field_marks_cells_empty(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertEqual(result.empty_count, 18)
        self.assertEqual(result.occupied_count, 0)
        self.assertEqual(result.unknown_count, 0)

    def test_health_bar_shape_marks_only_nearest_cell_occupied(self):
        frame = self.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (449, 867), (489, 870), (0, 0, 255), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        cells = {cell.cell_id: cell for cell in result.cells}
        self.assertEqual(cells['camp[0,2]'].occupancy, 'occupied')
        self.assertEqual(cells['camp[0,2]'].ownership, 'own')
        self.assertEqual(result.occupied_count, 1)
        self.assertEqual(result.empty_count, 17)

    def test_one_wide_bar_is_not_counted_in_two_cells(self):
        frame = self.green_field()
        cv2.rectangle(frame, (410, 853), (514, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        self.assertEqual(result.occupied_count, 1)

    def test_bar_attached_to_colored_model_still_marks_cell_occupied(self):
        frame = self.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (480, 860), (495, 890), (255, 130, 20), -1)
        result = self.reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'occupied')

    def test_invalid_frame_returns_unknown_cells(self):
        result = self.reader.read(np.zeros((10, 10, 3), dtype=np.uint8), phase='deploy')
        self.assertEqual(result.unknown_count, 18)
        self.assertTrue(all(cell.unknown_reason for cell in result.cells))

    def test_identity_and_stars_remain_unknown_without_visual_proof(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertTrue(all(cell.unit_name is None for cell in result.cells))
        self.assertTrue(all(cell.stars is None for cell in result.cells))
        self.assertTrue(all(cell.ownership == 'unknown' for cell in result.cells))


if __name__ == '__main__':
    unittest.main()





class FieldObserverTests(unittest.TestCase):
    def test_records_observation_with_existing_frame_context(self):
        from unittest.mock import Mock
        from core.field_reader import FieldObserver
        diagnostics = Mock(enabled=True)
        diagnostics._match_id = 'match-004'
        diagnostics._round_index = 2
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        observer = FieldObserver(diagnostics, reader)
        frame = FieldReaderTests.green_field()
        result = observer.observe(frame, phase='deploy', frame_id=19)
        event = diagnostics.event.call_args
        self.assertEqual(event.args[0], 'field_observation')
        self.assertEqual(event.kwargs['match_id'], 'match-004')
        self.assertEqual(event.kwargs['round_index'], 2)
        self.assertEqual(event.kwargs['phase'], 'deploy')
        self.assertEqual(event.kwargs['frame_id'], 19)
        self.assertEqual(event.kwargs['data']['empty_count'], 18)
        self.assertEqual(result.frame_id, 19)
        diagnostics.record_frame.assert_not_called()

    def test_reader_failure_is_recorded_without_escaping(self):
        from unittest.mock import Mock
        from core.field_reader import FieldObserver
        reader = Mock()
        reader.read.side_effect = RuntimeError('recognition failure')
        diagnostics = Mock(enabled=True)
        observer = FieldObserver(diagnostics, reader)
        result = observer.observe(FieldReaderTests.green_field(), phase='deploy', frame_id=3)
        self.assertIsNone(result)
        self.assertEqual(diagnostics.event.call_args.args[0], 'field_observation_error')

    def test_logs_only_initial_state_and_changes(self):
        from unittest.mock import Mock, patch
        from core.field_reader import FieldObserver
        diagnostics = Mock(enabled=True)
        observer = FieldObserver(diagnostics, FieldReader(field_templates='missing',
                                                          bench_templates='missing'))
        frame = FieldReaderTests.green_field()
        with patch('core.field_reader.logger.info') as log:
            observer.observe(frame, phase='deploy', frame_id=1)
            observer.observe(frame, phase='deploy', frame_id=2)
        self.assertEqual(log.call_count, 1)

class FieldObserverCLITests(unittest.TestCase):
    def test_flag_creates_diagnostics_and_enables_field_observer(self):
        import sys
        from unittest.mock import Mock, patch
        import bot
        diagnostics = Mock(enabled=True)
        with patch.object(sys, 'argv', ['bot.py', '--observe-field']), \
             patch.object(bot.DiagnosticsSession, 'create', return_value=diagnostics) as create, \
             patch.object(bot, 'MergeTacticsBot') as bot_class:
            bot.main()
        self.assertTrue(create.call_args.kwargs['metadata']['parameters']['diagnostics'])
        self.assertTrue(create.call_args.kwargs['metadata']['parameters']['observe_field'])
        bot_class.assert_called_once_with(diagnostics=diagnostics, observe_field=True)

    def test_observer_does_not_receive_strategy_state(self):
        from unittest.mock import Mock
        from core.field_reader import FieldObserver
        diagnostics = Mock(enabled=True)
        observer = FieldObserver(diagnostics, FieldReader(field_templates='missing',
                                                          bench_templates='missing'))
        state = {'purchases': ['archer'], 'copies': {'archer': 1}}
        before = json.dumps(state, sort_keys=True)
        observer.observe(FieldReaderTests.green_field(), phase='deploy', frame_id=1)
        self.assertEqual(json.dumps(state, sort_keys=True), before)
        self.assertFalse(hasattr(observer, 'run_state'))



    def test_run_observes_the_existing_frame_without_an_extra_capture(self):
        import bot
        from unittest.mock import Mock, call, patch
        frame = FieldReaderTests.green_field()
        runtime = bot.MergeTacticsBot.__new__(bot.MergeTacticsBot)
        runtime.diagnostics = Mock(enabled=True)
        runtime.diagnostics.frame_id.return_value = 8
        runtime.adb = Mock()
        runtime.adb.screenshot.return_value = frame
        runtime.game_logic = Mock()
        runtime.game_logic.phase.return_value = 'deploy'
        runtime.handle_end_screen = Mock(return_value=False)
        runtime.collect_orbs = Mock(return_value=frame)
        runtime.field_observer = Mock()
        runtime.verify_actions = False
        runtime._deploy_played = False
        runtime.handle_deploy_phase = Mock(return_value={'elixir': 3, 'reason': 'ok'})
        with patch('bot.time.time', side_effect=[0, 0, 2]), \
             patch('bot.time.sleep'):
            runtime.run(auto_search=False, duration=1)
        runtime.adb.screenshot.assert_called_once_with()
        runtime.field_observer.observe.assert_called_once_with(frame, phase='deploy', frame_id=8)
        runtime.handle_deploy_phase.assert_called_once_with(frame)
        self.assertEqual(runtime.diagnostics.record_frame.call_count, 1)

    def test_multiple_bar_components_mapping_to_one_cell_are_deduplicated(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (430, 853), (465, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (476, 853), (511, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        self.assertEqual(result.occupied_count, 1)
        occupied = [cell for cell in result.cells if cell.occupancy == 'occupied']
        self.assertEqual([cell.cell_id for cell in occupied], ['camp[0,2]'])




    def test_ambiguous_small_model_overlap_is_unknown_not_empty(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (460, 885), (474, 899), (200, 80, 30), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'unknown')
        self.assertEqual(cell.unknown_reason, 'no_clear_visual_evidence')

    def test_model_at_cell_bottom_edge_prevents_empty_classification(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (456, 914), (476, 923), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'unknown')

    def test_health_bar_without_model_pixels_is_not_proof_of_occupancy(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'unknown')
        self.assertEqual(cell.ownership, 'unknown')
        self.assertEqual(cell.unknown_reason, 'health_bar_without_model_support')

    def test_health_bar_with_sparse_model_pixels_is_supported(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (455, 878), (463, 883), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'occupied')

    def test_red_health_bar_with_model_support_marks_enemy(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (0, 0, 255), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='battle')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'occupied')
        self.assertEqual(cell.ownership, 'enemy')

    def test_red_health_bar_during_deploy_is_ambiguous(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (0, 0, 255), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'unknown')
        self.assertEqual(cell.ownership, 'unknown')

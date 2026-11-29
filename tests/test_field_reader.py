import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from core.field_reader import FieldReader


RECORDED_MUSKETEER_FRAME = (
    Path(__file__).resolve().parents[1]
    / "recordings/2026-11-29_17-20-30_session-2151f171d08e4364b7de4c02f64d580e/frames/000220.png"
)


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

    def test_geometry_uses_twenty_unique_row_major_camp_cells(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertEqual(len(result.cells), 20)
        self.assertEqual(len({cell.cell_id for cell in result.cells}), 20)
        self.assertEqual([cell.cell_index for cell in result.cells], list(range(20)))
        self.assertEqual([cell.cell_id for cell in result.cells[:5]],
                         [f'camp[0,{column}]' for column in range(5)])
        self.assertEqual([cell.cell_id for cell in result.cells[5:10]],
                         [f'camp[1,{column}]' for column in range(5)])
        camp = next(cell for cell in result.cells if cell.cell_index == 0)
        self.assertEqual(camp.bounds, (244, 844, 328, 922))
        self.assertEqual(camp.center, (285, 953))
        self.assertEqual(camp.polygon,
                         ((285.61, 912.0), (332.39, 932.49), (331.99, 973.39),
                          (284.45, 993.91), (237.37, 973.23), (238.14, 932.23)))
        lower = next(cell for cell in result.cells if cell.cell_index == 19)
        self.assertEqual(lower.center, (616, 1140))
        self.assertEqual(self.reader.half_boundary_y, 923)
        self.assertEqual(self.reader.geometry['cells'][0]['center'], [285.03, 952.79])
        self.assertEqual(self.reader.geometry['cells'][19]['vertices'][5], [568.53, 1118.72])

    def test_old_eighteen_rois_map_by_screen_position_and_new_left_cells_get_unique_rois(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        cells = {cell.cell_index: cell for cell in result.cells}
        self.assertEqual(cells[6].legacy_cell_id, 'camp[1,0]')
        self.assertEqual(cells[9].legacy_cell_id, 'camp[1,3]')
        self.assertEqual(cells[6].cell_id, 'camp[1,1]')
        self.assertIsNone(cells[5].legacy_cell_id)
        self.assertEqual(cells[5].bounds, (188, 973, 286, 1058))
        self.assertIsNone(cells[15].legacy_cell_id)
        self.assertEqual(cells[15].bounds, (185, 1098, 284, 1185))
        self.assertEqual(len({cell.bounds for cell in result.cells}), 20)

    def test_field_geometry_keeps_cell_polygon_and_search_regions_separate(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[1,1]')
        self.assertEqual(len(cell.polygon), 6)
        self.assertNotEqual(cell.model_search_bounds, cell.health_bar_search_bounds)
        self.assertNotEqual(cell.polygon, cell.model_search_bounds)
        self.assertEqual(cv2.pointPolygonTest(
            np.asarray(cell.polygon, dtype=np.float32), cell.center, False), 1.0)

    def test_point_on_shared_cell_edge_is_ambiguous(self):
        # Midpoint of camp[0,0] and camp[0,1], which lies on their bisector.
        self.assertIsNone(self.reader._cell_at_point((332.19, 952.94)))

    def test_ground_anchor_uses_visible_model_footprint_below_health_bar(self):
        frame = self.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (455, 878), (485, 914), (80, 90, 130), -1)
        point, bounds = self.reader._model_ground_point(frame, (440, 853, 501, 865))
        self.assertEqual(point, (470, 915))
        self.assertEqual(bounds, (455, 878, 486, 915))

    def test_ground_anchor_handles_small_medium_large_and_flying_models(self):
        cases = {
            'small': [((465, 878), (475, 890))],
            'medium': [((455, 878), (485, 914))],
            'large': [((450, 875), (490, 940))],
            'flying': [((465, 878), (475, 896)), ((460, 917), (480, 923))],
        }
        expected_y = {'small': 891, 'medium': 915, 'large': 941, 'flying': 924}
        for kind, boxes in cases.items():
            with self.subTest(kind=kind):
                frame = self.green_field()
                cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
                for top_left, bottom_right in boxes:
                    cv2.rectangle(frame, top_left, bottom_right, (80, 90, 130), -1)
                point, _ = self.reader._model_ground_point(frame, (440, 853, 501, 865))
                self.assertEqual(point, (470, expected_y[kind]))

    def test_distant_model_box_does_not_override_health_bar_cell(self):
        frame = self.green_field()
        cv2.rectangle(frame, (256, 853), (316, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (270, 878), (302, 948), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        occupied = [cell.cell_id for cell in result.cells if cell.occupancy == 'occupied']
        self.assertEqual(occupied, ['camp[0,0]'])

    def test_diagnostic_renderer_draws_on_a_copy_of_the_real_frame(self):
        from utils.field_diagnostics import render_field_diagnostic
        frame = self.green_field()
        before = frame.copy()
        observation = self.reader.read(frame, phase='deploy')
        annotated = render_field_diagnostic(frame, observation)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertFalse(np.array_equal(annotated, before))
        self.assertTrue(np.array_equal(frame, before))

    def test_geometry_renderer_draws_only_fixed_cell_geometry_on_copy(self):
        from utils.render_field_geometry import render_field_geometry
        frame = self.green_field()
        before = frame.copy()
        annotated = render_field_geometry(frame, self.reader)
        self.assertEqual(annotated.shape, frame.shape)
        self.assertFalse(np.array_equal(annotated, before))
        self.assertTrue(np.array_equal(frame, before))

    def test_green_empty_field_marks_cells_empty(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertEqual(result.empty_count, 20)
        self.assertEqual(result.occupied_count, 0)
        self.assertEqual(result.unknown_count, 0)

    def test_health_bar_shape_marks_only_nearest_cell_occupied(self):
        frame = self.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (449, 867), (489, 870), (0, 0, 255), -1)
        cv2.rectangle(frame, (455, 878), (485, 954), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        cells = {cell.cell_id: cell for cell in result.cells}
        self.assertEqual(cells['camp[0,2]'].occupancy, 'occupied')
        self.assertEqual(cells['camp[0,2]'].ownership, 'own')
        self.assertEqual(result.occupied_count, 1)
        self.assertEqual(result.empty_count, 19)

    @unittest.skipUnless(RECORDED_MUSKETEER_FRAME.is_file(), "requires the local source recording")
    def test_bottom_left_recorded_musketeer_is_not_cut_off_at_field_roi_edge(self):
        frame = cv2.imread(str(RECORDED_MUSKETEER_FRAME))
        result = self.reader.read(frame, frame_id=220, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[3,0]')
        self.assertEqual(cell.occupancy, 'occupied')
        self.assertIsNotNone(cell.health_bar_bounds)
        self.assertEqual(result.occupied_count, 6)

    def test_one_wide_bar_is_not_counted_in_two_cells(self):
        frame = self.green_field()
        cv2.rectangle(frame, (410, 853), (514, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (455, 878), (485, 954), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        self.assertEqual(result.occupied_count, 1)

    def test_bar_attached_to_colored_model_still_marks_cell_occupied(self):
        frame = self.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (255, 130, 20), -1)
        cv2.rectangle(frame, (480, 860), (495, 950), (255, 130, 20), -1)
        cv2.rectangle(frame, (480, 890), (495, 954), (80, 90, 130), -1)
        result = self.reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'occupied')

    def test_invalid_frame_returns_unknown_cells(self):
        result = self.reader.read(np.zeros((10, 10, 3), dtype=np.uint8), phase='deploy')
        self.assertEqual(result.unknown_count, 20)
        self.assertTrue(all(cell.unknown_reason for cell in result.cells))

    def test_identity_and_stars_remain_unknown_without_visual_proof(self):
        result = self.reader.read(self.green_field(), phase='deploy')
        self.assertTrue(all(cell.unit_name is None for cell in result.cells))
        self.assertTrue(all(cell.stars is None for cell in result.cells))
        self.assertTrue(all(cell.ownership == 'unknown' for cell in result.cells))

    def test_identical_units_in_separate_cells_keep_both_identities(self):
        from unittest.mock import patch
        frame = self.green_field()
        for x in (270, 360):
            cv2.rectangle(frame, (x - 30, 853), (x + 30, 864), (255, 130, 20), -1)
            cv2.rectangle(frame, (x - 15, 878), (x + 15, 954), (80, 90, 130), -1)
        with patch.object(self.reader, '_template_identity',
                          return_value=('knight', 'field_template', 0.98)):
            result = self.reader.read(frame, phase='deploy')
        named = [cell for cell in result.cells if cell.unit_name == 'knight']
        self.assertEqual([cell.cell_id for cell in named], ['camp[0,0]', 'camp[0,1]'])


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
        self.assertEqual(event.kwargs['data']['empty_count'], 20)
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
             patch('bot.logger.info'), \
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
        cv2.rectangle(frame, (455, 878), (485, 954), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        self.assertEqual(result.occupied_count, 1)
        occupied = [cell for cell in result.cells if cell.occupancy == 'occupied']
        self.assertEqual([cell.cell_id for cell in occupied], ['camp[0,2]'])




    def test_ambiguous_small_model_overlap_is_unknown_not_empty(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (460, 925), (474, 939), (200, 80, 30), -1)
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
        cv2.rectangle(frame, (455, 878), (485, 954), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='battle')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'occupied')
        self.assertEqual(cell.ownership, 'enemy')

    def test_red_health_bar_during_deploy_is_ambiguous(self):
        frame = FieldReaderTests.green_field()
        cv2.rectangle(frame, (440, 853), (500, 864), (0, 0, 255), -1)
        cv2.rectangle(frame, (455, 878), (485, 954), (80, 90, 130), -1)
        reader = FieldReader(field_templates='missing', bench_templates='missing')
        result = reader.read(frame, phase='deploy')
        cell = next(cell for cell in result.cells if cell.cell_id == 'camp[0,2]')
        self.assertEqual(cell.occupancy, 'unknown')
        self.assertEqual(cell.ownership, 'unknown')

import unittest
from dataclasses import replace

from core.action_verifier import ActionResult, ActionStatus, Observation
from core.bench_reader import BenchObservation, BenchSlot
from core.board_state import BoardState, ShopCard
from core.field_reader import FieldCell, FieldObservation
from core.game_state import GameStateTracker


def field_observation(occupied=None, *, unknown=(), frame_id=1, phase='deploy'):
    occupied = occupied or {}
    occupied = {index: details for index, details in occupied.items()}
    cells = []
    for index in range(20):
        name, team = occupied.get(index, (None, None))
        state = 'occupied' if index in occupied else 'unknown' if index in unknown else 'empty'
        cells.append(FieldCell(
            cell_id=f'camp[{index // 5},{index % 5}]',
            center=(280 + index % 5 * 90, 950 + index // 5 * 60),
            bounds=(0, 0, 20, 20), occupancy=state, ownership=team or 'unknown',
            unit_name=name, stars=None, confidence=0.94 if name else 0.0,
            cell_index=index,
        ))
    return FieldObservation(cells, len(occupied), 20 - len(occupied) - len(unknown),
                            len(unknown), 2.0, 'match-1', 1, frame_id, phase)


def bench_observation(occupied=None, *, unknown=(), frame_id=1):
    occupied = occupied or {}
    occupied = {index: name for index, name in occupied.items()}
    slots = []
    for index in range(5):
        state = 'occupied' if index in occupied else 'unknown' if index in unknown else 'empty'
        slots.append(BenchSlot(index, (207 + index * 94, 1280), (0, 0, 10, 10),
                               state, occupied.get(index), None,
                               'observed' if state != 'unknown' else 'unknown',
                               'observed' if occupied.get(index) else 'unknown'))
    return BenchObservation(slots, len(occupied), 5 - len(occupied) - len(unknown),
                           len(unknown), frame_id, 1.0)


def purchase(action_id='buy-1', status=ActionStatus.CONFIRMED):
    return ActionResult(action_id, 'purchase', status, 'succeeded', 1, 2,
                        Observation(phase='deploy', elixir=5),
                        Observation(phase='deploy', elixir=3),
                        ['elixir_delta_matches_cost', 'shop_assortment_changed'])


class GameStateTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = GameStateTracker()

    def observe(self, field, bench=None, *, phase='deploy', round_index=1,
                match_id='match-1', frame_id=1, own_units=None, elixir=5):
        field = replace(field, frame_id=frame_id)
        board = BoardState(phase=phase, elixir=elixir,
                           cards=[ShopCard('knight', 2, (100, 100), 0)],
                           own_units=own_units)
        return self.tracker.observe(board, field, bench or bench_observation(frame_id=frame_id),
                                    match_id=match_id, round_index=round_index,
                                    observed_at=float(frame_id))

    def test_snapshot_has_twenty_cells_and_five_bench_slots(self):
        state = self.observe(field_observation())
        self.assertEqual([cell.cell_index for cell in state.field_cells], list(range(20)))
        self.assertEqual([slot.index for slot in state.bench_slots], list(range(5)))
        self.assertTrue(state.incomplete)
        self.assertEqual([(offer.slot_index, offer.name, offer.certainty)
                          for offer in state.shop_offers],
                         [(0, 'knight', 'observed'), (1, None, 'unknown'),
                          (2, None, 'unknown')])

    def test_same_name_units_remain_distinct_instances(self):
        state = self.observe(field_observation({2: ('knight', 'own'), 8: ('knight', 'own')}))
        knights = [unit for unit in state.units if unit.name == 'knight']
        self.assertEqual(len(knights), 2)
        self.assertEqual(len({unit.instance_id for unit in knights}), 2)
        self.assertEqual({unit.position for unit in knights}, {('field', 2), ('field', 8)})

    def test_unknown_identity_stars_and_team_remain_unknown(self):
        state = self.observe(field_observation({3: (None, None)}))
        unit = state.units[0]
        self.assertIsNone(unit.name)
        self.assertIsNone(unit.stars)
        self.assertIsNone(unit.team)
        self.assertEqual(unit.source, 'field_reader')

    def test_confirmed_purchase_is_recorded_once_without_inventing_a_position(self):
        self.observe(field_observation(), frame_id=1)
        result = purchase()
        self.assertTrue(self.tracker.record_transaction(result, name='knight', cost=2))
        self.assertFalse(self.tracker.record_transaction(result, name='knight', cost=2))
        state = self.observe(field_observation())
        self.assertEqual(len(state.confirmed_actions), 1)
        self.assertEqual(state.confirmed_actions[0].action_id, 'buy-1')
        self.assertIsNone(state.confirmed_actions[0].position)
        self.assertIsNone(state.confirmed_actions[0].instance_id)

    def test_unique_newly_observed_purchase_instance_can_be_linked(self):
        self.observe(field_observation(), frame_id=1)
        self.tracker.record_transaction(purchase(), name='knight', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own')}), frame_id=2)
        action = state.confirmed_actions[0]
        self.assertEqual(action.position, ('field', 4))
        self.assertEqual(action.instance_id, state.units[0].instance_id)

    def test_temporary_recognition_loss_does_not_keep_position_current(self):
        first = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        instance_id = first.units[0].instance_id
        second = self.observe(field_observation(unknown=(4,)), frame_id=2)
        unit = next(item for item in second.units if item.instance_id == instance_id)
        self.assertIsNone(unit.position)
        self.assertEqual(unit.last_known_position, ('field', 4))
        self.assertEqual(unit.presence, 'unknown')

    def test_single_unambiguous_move_keeps_the_instance_id(self):
        first = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        second = self.observe(field_observation({9: ('knight', 'own')}), frame_id=2)
        self.assertEqual(first.units[0].instance_id, second.units[0].instance_id)
        self.assertEqual(second.units[0].position, ('field', 9))

    def test_duplicate_names_do_not_identify_which_copy_moved(self):
        first = self.observe(field_observation({4: ('knight', 'own'),
                                                8: ('knight', 'own')}), frame_id=1)
        second = self.observe(field_observation({8: ('knight', 'own'),
                                                 10: ('knight', 'own')}), frame_id=2)
        self.assertEqual(len({unit.instance_id for unit in second.units}), 2)
        self.assertEqual(next(unit.instance_id for unit in first.units
                              if unit.position == ('field', 8)),
                         next(unit.instance_id for unit in second.units
                              if unit.position == ('field', 8)))
        self.assertNotEqual(next(unit.instance_id for unit in first.units
                                 if unit.position == ('field', 4)),
                            next(unit.instance_id for unit in second.units
                                 if unit.position == ('field', 10)))

    def test_conflicting_identity_is_reported_without_silently_replacing_fact(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        state = self.observe(field_observation({4: ('archer', 'own')}), frame_id=2)
        self.assertTrue(state.conflicts)
        self.assertTrue(any('identity' in conflict for conflict in state.conflicts))

    def test_possible_merge_is_flagged_without_inferring_stars(self):
        self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}), frame_id=1)
        self.tracker.record_transaction(purchase(), name='knight', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own')}), frame_id=2)
        self.assertTrue(any('merge' in conflict for conflict in state.conflicts))
        self.assertTrue(all(unit.stars is None for unit in state.units))

    def test_battle_motion_is_separate_from_deploy_formation(self):
        deploy = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        battle = self.observe(field_observation({9: ('knight', 'own')}, phase='battle'),
                              phase='battle', frame_id=2)
        self.assertEqual(deploy.units[0].position, ('field', 4))
        self.assertEqual(battle.units[0].position, ('field', 4))
        self.assertEqual(battle.battle_units[0].position, ('field', 9))

    def test_round_change_preserves_match_but_new_match_clears_old_units(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        round_two = self.observe(field_observation({4: ('knight', 'own')}),
                                 round_index=2, frame_id=2)
        new_match = self.observe(field_observation(), match_id='match-2',
                                 round_index=1, frame_id=3)
        self.assertEqual(len(round_two.units), 1)
        self.assertEqual(new_match.units, ())
        self.assertEqual(new_match.match_id, 'match-2')

    def test_unverified_action_stays_pending_and_duplicate_action_is_ignored(self):
        self.observe(field_observation(), frame_id=1)
        result = purchase('buy-unknown', ActionStatus.UNKNOWN)
        self.assertTrue(self.tracker.record_transaction(result, name='knight', cost=2))
        self.assertFalse(self.tracker.record_transaction(result, name='knight', cost=2))
        state = self.observe(field_observation())
        self.assertEqual(state.pending_transactions[0].action_id, 'buy-unknown')
        self.assertEqual(state.confirmed_actions, ())

    def test_one_unknown_unit_does_not_remove_other_safe_operation_candidates(self):
        state = self.observe(field_observation({4: ('knight', 'own')}, unknown=(8,)),
                             own_units=None)
        self.assertTrue(state.incomplete)
        self.assertEqual(state.readiness['sale_candidates'], (state.units[0].instance_id,))

    def test_field_and_board_unit_count_disagreement_is_a_conflict(self):
        state = self.observe(field_observation({4: ('knight', 'own')}), own_units=0)
        self.assertIn('field_board_unit_count_mismatch', state.conflicts)

    def test_new_match_discards_unresolved_transactions(self):
        self.observe(field_observation(), frame_id=1)
        self.tracker.record_transaction(purchase('buy-unknown', ActionStatus.UNKNOWN),
                                        name='knight', cost=2)
        state = self.observe(field_observation(), match_id='match-2', frame_id=2)
        self.assertEqual(state.pending_transactions, ())
        self.assertEqual(state.confirmed_actions, ())


if __name__ == '__main__':
    unittest.main()

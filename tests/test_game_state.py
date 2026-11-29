import unittest
from dataclasses import replace

from core.action_verifier import ActionResult, ActionStatus, Observation
from core.bench_reader import BenchObservation, BenchSlot
from core.board_state import BoardState, ShopCard
from core.field_reader import FieldCell, FieldObservation
from core.game_state import GameStateObserver, GameStateTracker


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
                                    observed_at=float(frame_id), frame_id=frame_id)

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
        self.assertIsNone(unit.name)
        self.assertEqual(unit.last_known_name, 'knight')
        self.assertEqual(unit.last_known_position, ('field', 4))
        self.assertEqual(unit.presence, 'unknown')

    def test_single_name_miss_keeps_bounded_stable_identity_separate_from_observation(self):
        first = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        lost = self.observe(field_observation({4: (None, 'own')}), frame_id=2)
        unit = lost.units[0]
        self.assertIsNone(unit.name)
        self.assertEqual(unit.stable_name, 'knight')
        self.assertEqual(unit.last_known_name, 'knight')
        self.assertEqual(unit.last_confirmed_name, 'knight')
        self.assertEqual(unit.identity_status, 'temporarily_unobserved')
        self.assertEqual(unit.confirmation_age_frames, 1)
        self.assertLess(unit.identity_confidence, first.units[0].identity_confidence)
        restored = self.observe(field_observation({4: ('knight', 'own')}), frame_id=3)
        self.assertEqual(restored.units[0].instance_id, first.units[0].instance_id)
        self.assertEqual(restored.units[0].stable_name, 'knight')

    def test_roster_change_between_frames_invalidates_the_replaced_slot_identity(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        replaced = self.observe(field_observation({4: ('archer', 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase('replace-slot'), name='archer', cost=2)
        missed = self.observe(field_observation({4: (None, 'own')}), frame_id=3)
        archer = next(unit for unit in missed.units if unit.instance_id == replaced.units[-1].instance_id)
        self.assertIsNone(archer.stable_name)
        self.assertEqual(archer.last_confirmed_name, 'archer')

    def test_unconfirmed_identity_expires_after_short_recognition_gap(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        for frame_id in range(2, 7):
            state = self.observe(field_observation({4: (None, 'own')}), frame_id=frame_id)
        unit = state.units[0]
        self.assertIsNone(unit.stable_name)
        self.assertEqual(unit.last_known_name, 'knight')
        self.assertEqual(unit.identity_status, 'unknown')

    def test_princess_and_bomber_identity_survives_recorded_single_frame_misses(self):
        field = {17: (None, 'own'), 16: (None, 'own'), 2: (None, 'own'),
                 18: (None, 'own'), 1: (None, 'own'), 3: (None, 'own')}
        self.observe(field_observation(field, frame_id=65),
                     bench_observation({0: 'princess', 2: 'bomber'}, frame_id=65), frame_id=65)
        states = []
        for frame_id, princess, bomber in [
                (66, 'princess', None), (67, 'princess', 'bomber'),
                (71, 'princess', None), (72, 'princess', None),
                (73, 'princess', 'bomber'), (74, 'princess', 'bomber'),
                (75, None, 'bomber'), (76, 'princess', 'bomber')]:
            bench = bench_observation({0: princess, 2: bomber}, frame_id=frame_id)
            states.append(self.observe(field_observation(field, frame_id=frame_id), bench,
                                       frame_id=frame_id))
        by_position = {unit.position: unit for unit in states[-1].units}
        princesses = [state.units for state in states]
        self.assertTrue(all(next(u for u in units if u.position == ('bench', 0)).stable_name
                            == 'princess' for units in princesses))
        self.assertTrue(all(next(u for u in units if u.position == ('bench', 2)).stable_name
                            == 'bomber' for units in princesses))
        self.assertIsNone(next(u for u in states[6].units if u.position == ('bench', 0)).name)
        self.assertEqual(len({u.instance_id for u in states[-1].units}), 8)

    def test_purchase_links_to_single_new_occupied_slot_without_visual_name(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}),
                             frame_id=2)
        action = state.confirmed_actions[0]
        purchased = next(unit for unit in state.units if unit.position == ('field', 9))
        self.assertEqual(action.status, 'confirmed')
        self.assertEqual(action.position, ('field', 9))
        self.assertEqual(action.instance_id, purchased.instance_id)
        self.assertEqual(action.source, 'transaction_inferred')
        self.assertIsNone(purchased.name)
        self.assertEqual(purchased.stable_name, 'archer')
        self.assertEqual(purchased.identity_status, 'inferred')
        self.assertNotIn(purchased.instance_id, state.readiness['sale_candidates'])

    def test_transaction_links_immediately_to_already_observed_purchase_frame(self):
        self.observe(field_observation(), frame_id=1)
        observed_after = self.observe(field_observation({9: (None, 'own')}), frame_id=2)

        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        action = self.tracker._snapshot.confirmed_actions[0]
        self.assertEqual(action.status, 'confirmed')
        self.assertEqual(action.position, ('field', 9))
        self.assertEqual(action.instance_id, observed_after.units[0].instance_id)

    def test_transaction_inferred_identity_survives_continuous_presence(self):
        self.observe(field_observation(), frame_id=1)
        self.observe(field_observation({9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        for frame_id in range(3, 9):
            state = self.observe(field_observation({9: (None, 'own')}), frame_id=frame_id)

        unit = next(unit for unit in state.units if unit.position == ('field', 9))
        self.assertEqual(unit.stable_name, 'archer')
        self.assertEqual(unit.identity_source, 'transaction_inferred')
        self.assertIsNone(unit.name)

    def test_single_visual_contradiction_disputes_purchase_link(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        state = self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}), frame_id=3)

        action = state.confirmed_actions[0]
        unit = next(unit for unit in state.units if unit.position == ('field', 9))
        self.assertEqual(action.status, 'confirmed')
        self.assertEqual(action.link_status, 'disputed')
        self.assertEqual(action.instance_id, unit.instance_id)
        self.assertEqual(unit.transaction_name, 'archer')
        self.assertEqual(unit.name, 'knight')
        self.assertEqual(unit.stable_name, 'archer')
        self.assertEqual(unit.identity_status, 'disputed')
        self.assertNotIn(unit.instance_id, state.readiness['sale_candidates'])

    def test_transaction_history_survives_visual_miss_and_later_confirmation(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        missing = self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}),
                               frame_id=3)
        recovered = self.observe(field_observation({4: ('knight', 'own'), 9: ('archer', 'own')}),
                                 frame_id=4)

        unit = next(unit for unit in recovered.units if unit.position == ('field', 9))
        action = recovered.confirmed_actions[0]
        self.assertEqual(action.link_status, 'linked')
        self.assertEqual(action.instance_id, unit.instance_id)
        self.assertEqual(unit.transaction_name, 'archer')
        self.assertEqual(unit.identity_source, 'visual')
        self.assertEqual(unit.identity_confidence, 0.94)
        self.assertEqual(unit.instance_id, next(u for u in missing.units
                                                if u.position == ('field', 9)).instance_id)

    def test_sustained_visual_contradiction_invalidates_link_but_keeps_purchase(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        for frame_id in (3, 6, 9):
            state = self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}),
                                 frame_id=frame_id)

        action = state.confirmed_actions[0]
        unit = next(unit for unit in state.units if unit.position == ('field', 9))
        self.assertEqual(action.status, 'confirmed')
        self.assertEqual(action.link_status, 'invalidated')
        self.assertEqual(action.link_reason, 'sustained_visual_contradiction')
        self.assertEqual(action.name, 'archer')
        self.assertIsNone(action.instance_id)
        self.assertEqual(unit.stable_name, 'knight')
        self.assertIsNone(unit.transaction_id)
        self.assertIn(unit.instance_id, state.readiness['sale_candidates'])

    def test_same_frame_conflict_does_not_add_independent_evidence(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)

        for frame_id in (3, 3, 3):
            state = self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}),
                                 frame_id=frame_id)

        unit = next(unit for unit in state.units if unit.position == ('field', 9))
        self.assertEqual(unit.visual_conflict_count, 1)
        self.assertEqual(unit.stable_name, 'archer')
        self.assertEqual(state.confirmed_actions[0].link_status, 'disputed')

    def test_disappeared_purchase_instance_is_not_reassigned_to_new_occupant(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        linked = self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}),
                              frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        old_id = next(unit.instance_id for unit in linked.units if unit.position == ('field', 9))

        self.observe(field_observation({4: ('knight', 'own')}), frame_id=3)
        replaced = self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}),
                                frame_id=4)

        new = next(unit for unit in replaced.units if unit.position == ('field', 9))
        action = replaced.confirmed_actions[0]
        self.assertEqual(action.link_status, 'invalidated')
        self.assertEqual(action.link_reason, 'instance_missing')
        self.assertEqual(action.name, 'archer')
        self.assertIsNone(action.instance_id)
        self.assertNotEqual(old_id, new.instance_id)
        self.assertIsNone(new.transaction_id)

    def test_linked_purchase_becomes_disputed_after_observed_possible_merge(self):
        self.observe(field_observation({4: ('barbarian', 'own')}), frame_id=1, own_units=1)
        self.observe(field_observation({4: ('barbarian', 'own'), 9: (None, 'own')}),
                     frame_id=2, own_units=2)
        self.tracker.record_transaction(purchase(), name='barbarian', cost=2)

        state = self.observe(field_observation({4: ('barbarian', 'own')}),
                             frame_id=3, own_units=1)

        action = state.confirmed_actions[0]
        survivor = next(unit for unit in state.units if unit.position == ('field', 4))
        self.assertEqual(action.status, 'confirmed')
        self.assertEqual(action.link_status, 'disputed')
        self.assertEqual(action.link_reason, 'possible_merge_after_purchase')
        self.assertTrue(action.possible_merge)
        self.assertEqual(action.name, 'barbarian')
        self.assertIsNone(action.instance_id)
        self.assertIsNone(survivor.stars)
        self.assertEqual(survivor.identity_status, 'disputed')
        self.assertNotIn(survivor.instance_id, state.readiness['sale_candidates'])
        self.assertIn('possible_merge_after_purchase:buy-1', state.conflicts)

    def test_sequential_purchases_reconcile_before_the_next_frame_pair(self):
        self.observe(field_observation({2: ('barbarian', 'own')}), frame_id=1)
        self.observe(field_observation({2: ('barbarian', 'own'), 17: (None, 'own')}),
                     frame_id=2)
        self.tracker.record_transaction(purchase('musketeer-buy'), name='musketeer', cost=3)
        first = self.tracker._snapshot.confirmed_actions[0]

        self.observe(field_observation({2: ('barbarian', 'own'), 17: (None, 'own')}),
                     frame_id=3)
        second_result = purchase('barbarian-buy')
        second_result = replace(second_result, frame_before=2, frame_after=3)
        self.tracker.record_transaction(second_result, name='barbarian', cost=2)
        state = self.tracker._snapshot

        self.assertEqual(first.position, ('field', 17))
        self.assertEqual(state.confirmed_actions[0].instance_id, first.instance_id)
        self.assertIsNone(state.confirmed_actions[1].instance_id)
        self.assertTrue(all(unit.stable_name != 'barbarian'
                            for unit in state.units if unit.position == ('field', 17)))

    def test_next_purchase_closes_previous_unlinked_purchase_window(self):
        self.observe(field_observation({2: ('barbarian', 'own')}), frame_id=1)
        self.observe(field_observation({2: ('barbarian', 'own')}), frame_id=2)
        first = replace(purchase('first-buy'), frame_before=1, frame_after=2)
        self.tracker.record_transaction(first, name='boss_bandit', cost=4)

        self.tracker.begin_transaction('second-buy')
        state = self.observe(field_observation({2: ('barbarian', 'own'), 3: (None, 'own')}),
                             frame_id=3)

        self.assertEqual(state.confirmed_actions[0].status, 'confirmed_unlinked')
        self.assertIsNone(state.confirmed_actions[0].instance_id)
        self.assertIsNone(next(unit for unit in state.units
                               if unit.position == ('field', 3)).stable_name)

    def test_duplicate_frame_id_is_not_a_new_observation(self):
        observer = GameStateObserverTests().observer()
        frame = GameStateObserverTests.frame()

        observer.observe(frame, phase='deploy', match_id='match-1', frame_id=5)
        observer.observe(frame, phase='deploy', match_id='match-1', frame_id=4)
        observer.observe(frame, phase='deploy', match_id='match-1', frame_id=5)

        observer.board_reader.read.assert_called_once_with(frame)

    def test_purchase_uses_frame_before_when_verification_arrives_after_frame_after(self):
        self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}),
                             frame_id=3)
        self.assertEqual(state.confirmed_actions[0].position, ('field', 9))
        self.assertEqual(state.confirmed_actions[0].source, 'transaction_inferred')

    def test_purchase_stays_unlinked_when_multiple_new_instances_appear(self):
        self.observe(field_observation(), frame_id=1)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        state = self.observe(field_observation({4: (None, 'own'), 9: (None, 'own')}), frame_id=2)
        self.assertIsNone(state.confirmed_actions[0].instance_id)
        self.assertTrue(all(unit.stable_name is None for unit in state.units))

    def test_old_transaction_cannot_claim_a_unit_that_appears_outside_reconciliation_window(self):
        self.observe(field_observation(), frame_id=1)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        for frame_id in range(2, 7):
            self.observe(field_observation(), frame_id=frame_id)
        state = self.observe(field_observation({9: ('archer', 'own')}), frame_id=7)
        self.assertIsNone(state.confirmed_actions[0].instance_id)

    def test_missing_frame_before_snapshot_cannot_fall_back_to_a_recent_baseline(self):
        for frame_id in range(1, 15):
            self.observe(field_observation(), frame_id=frame_id)
        self.tracker.record_transaction(purchase(), name='archer', cost=2)
        state = self.observe(field_observation({9: ('archer', 'own')}), frame_id=15)
        self.assertIsNone(state.confirmed_actions[0].instance_id)

    def test_name_recognition_loss_does_not_create_possible_merge_conflict(self):
        self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}), frame_id=1)
        self.tracker.record_transaction(purchase(), name='knight', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own'), 9: (None, 'own')}), frame_id=2)
        self.assertFalse(any('possible_merge_after_purchase' in item for item in state.conflicts))
        self.assertFalse(state.confirmed_actions[0].possible_merge)

    def test_transient_name_miss_changes_json_signature_but_not_terminal_state_signature(self):
        first = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        missed = self.observe(field_observation({4: (None, 'own')}), frame_id=2)
        self.assertEqual(GameStateObserver._message_signature(first),
                         GameStateObserver._message_signature(missed))
        self.assertNotEqual(GameStateObserver._signature_for(first),
                            GameStateObserver._signature_for(missed))

    def test_temporary_recognition_loss_can_recover_same_unique_instance(self):
        first = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.observe(field_observation(unknown=(4,)), frame_id=2)
        restored = self.observe(field_observation({4: ('knight', 'own')}), frame_id=3)
        self.assertEqual(len(restored.units), 1)
        self.assertEqual(first.units[0].instance_id, restored.units[0].instance_id)
        self.assertEqual(restored.units[0].position, ('field', 4))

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
        self.assertEqual(state.readiness['sale_candidates'], ())

    def test_stale_snapshot_cannot_keep_action_readiness(self):
        state = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        self.assertTrue(state.readiness['sale_candidates'])
        stale = self.tracker.mark_stale()
        self.assertEqual(stale.readiness['sale_candidates'], ())
        self.assertEqual(stale.readiness['move_candidates'], ())

    def test_possible_merge_is_flagged_without_inferring_stars(self):
        self.observe(field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}),
                     frame_id=1, own_units=2)
        self.tracker.record_transaction(purchase(), name='knight', cost=2)
        state = self.observe(field_observation({4: ('knight', 'own')}), frame_id=2, own_units=1)
        self.assertTrue(any('merge' in conflict for conflict in state.conflicts))
        self.assertTrue(all(unit.stars is None for unit in state.units))
        self.assertEqual(state.readiness['sale_candidates'], ())

    def test_battle_motion_is_separate_from_deploy_formation(self):
        deploy = self.observe(field_observation({4: ('knight', 'own')}), frame_id=1)
        battle = self.observe(field_observation({9: ('knight', 'own')}, phase='battle'),
                              phase='battle', frame_id=2)
        self.assertEqual(deploy.units[0].position, ('field', 4))
        self.assertEqual(battle.units[0].position, ('field', 4))
        self.assertEqual(battle.battle_units[0].position, ('field', 9))
        self.assertEqual(battle.readiness['sale_candidates'], ())
        self.assertEqual(battle.readiness['move_candidates'], ())

    def test_enemy_units_are_recorded_only_in_temporary_battle_observations(self):
        field = field_observation({9: ('archer', 'enemy')}, phase='battle')
        state = self.observe(field, phase='battle')
        self.assertEqual(state.units, ())
        self.assertEqual(len(state.battle_units), 1)
        self.assertEqual(state.battle_units[0].team, 'enemy')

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
        self.assertTrue(self.tracker.record_transaction(
            purchase('buy-unknown', ActionStatus.CONFIRMED), name='knight', cost=2))
        state = self.observe(field_observation())
        self.assertEqual(state.pending_transactions, ())
        self.assertEqual(len(state.confirmed_actions), 1)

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


class GameStateObserverTests(unittest.TestCase):
    @staticmethod
    def frame():
        import cv2
        import numpy as np
        frame = np.full((1600, 900, 3), (30, 150, 45), dtype=np.uint8)
        bench = cv2.imread('templates/empty_bench.png')
        frame[1234:1346, 160:646] = bench
        return frame

    def observer(self, diagnostics=None):
        from unittest.mock import Mock
        from core.bench_reader import BenchReader
        from core.field_reader import FieldReader
        diagnostics = diagnostics or Mock(enabled=True)
        board_reader = Mock()
        board_reader.read.return_value = BoardState(phase='deploy', elixir=None, own_units=None)
        return GameStateObserver(
            diagnostics, board_reader,
            field_reader=FieldReader(field_templates='missing', bench_templates='missing'),
            bench_reader=BenchReader(model_dir='missing'),
        )

    def test_observe_state_reads_existing_frame_and_emits_only_initial_snapshot_for_unchanged_frames(self):
        observer = self.observer()
        frame = self.frame()
        observer.observe(frame, phase='deploy', match_id='match-1', round_index=1, frame_id=4)
        observer.observe(frame, phase='deploy', match_id='match-1', round_index=1, frame_id=5)
        events = [call.args[0] for call in observer.diagnostics.event.call_args_list]
        self.assertEqual(events.count('game_state_snapshot'), 1)
        self.assertEqual(events.count('game_state_changed'), 0)
        observer.board_reader.read.assert_has_calls([unittest.mock.call(frame)] * 2)

    def test_purchase_frame_reuses_board_observation_from_action_verifier(self):
        observer = self.observer()
        frame = self.frame()
        board = BoardState(phase='deploy', elixir=3, own_units=2)

        state = observer.observe(frame, phase='deploy', match_id='match-1', frame_id=4,
                                 board=board)

        observer.board_reader.read.assert_not_called()
        self.assertEqual(state.elixir, 3)
        self.assertEqual(state.observed_unit_count, 2)

    def test_terminal_message_shows_field_bench_and_uncertain_slots(self):
        from unittest.mock import Mock, patch
        observer = self.observer(Mock(enabled=True))
        state = GameStateTracker().observe(
            BoardState(phase='deploy', elixir=5, own_units=2),
            field_observation({0: ('knight', 'own'), 17: (None, 'own')}, unknown=(8,)),
            bench_observation({0: 'archer'}, unknown=(2,)),
            match_id='match-1', round_index=4, frame_id=10,
        )

        message = observer._render_state(state)

        self.assertIn('FIELD (2)', message)
        self.assertIn('Cell 00: knight [visual]', message)
        self.assertIn('Cell 17: Unknown', message)
        self.assertIn('Cell 08: Uncertain', message)
        self.assertIn('BENCH (1/5)', message)
        self.assertEqual(message.count('  Slot '), 5)
        self.assertIn('Slot 0: archer [visual]', message)
        self.assertIn('Slot 1: Empty', message)
        self.assertIn('Slot 2: Uncertain', message)
        self.assertNotIn('*', message)

    def test_battle_message_labels_saved_formation(self):
        tracker = GameStateTracker()
        deploy = tracker.observe(BoardState(phase='deploy', own_units=1),
                                 field_observation({4: ('knight', 'own')}),
                                 bench_observation(), match_id='match-1', round_index=1,
                                 frame_id=1)
        battle = tracker.observe(BoardState(phase='battle', own_units=1),
                                 field_observation({9: ('archer', 'enemy'),
                                                    10: ('knight', 'own')}, phase='battle'),
                                 bench_observation(), match_id='match-1', round_index=1,
                                 frame_id=2)

        message = GameStateObserver._render_state(battle)

        self.assertIn('FIELD (last saved formation; battle positions move independently)', message)
        self.assertIn('Cell 04: knight [visual]', message)
        self.assertNotIn('Cell 10:', message)
        self.assertEqual(deploy.field_cells[4].cell_index, battle.field_cells[4].cell_index)

    def test_new_match_emits_a_new_snapshot_instead_of_carrying_previous_state(self):
        observer = self.observer()
        frame = self.frame()
        observer.observe(frame, phase='deploy', match_id='match-1', round_index=1, frame_id=1)
        observer.observe(frame, phase='deploy', match_id='match-2', round_index=1, frame_id=2)
        events = [call.args[0] for call in observer.diagnostics.event.call_args_list]
        self.assertEqual(events.count('game_state_snapshot'), 2)

    def test_screenshot_failure_marks_last_snapshot_stale_once(self):
        observer = self.observer()
        observer.observe(self.frame(), phase='deploy', match_id='match-1', frame_id=1)
        observer.mark_stale()
        observer.mark_stale()
        self.assertEqual(observer.previous.freshness, 'stale')
        self.assertTrue(observer.previous.incomplete)
        events = [call.args[0] for call in observer.diagnostics.event.call_args_list]
        self.assertEqual(events.count('game_state_changed'), 1)

    def test_unit_and_conflict_events_are_emitted_when_observations_change(self):
        from unittest.mock import Mock
        diagnostics = Mock(enabled=True)
        board_reader = Mock()
        board_reader.read.side_effect = [
            BoardState(phase='deploy', elixir=3, own_units=0),
            BoardState(phase='deploy', elixir=3, own_units=0),
        ]
        fields = Mock()
        fields.read.side_effect = [
            field_observation({4: ('knight', 'own')}, frame_id=1),
            field_observation({9: ('knight', 'own')}, frame_id=2),
        ]
        benches = Mock()
        benches.read.side_effect = [bench_observation(frame_id=1), bench_observation(frame_id=2)]
        observer = GameStateObserver(diagnostics, board_reader, GameStateTracker(), fields, benches)
        observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=1)
        observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=2)
        events = [call.args[0] for call in diagnostics.event.call_args_list]
        self.assertIn('unit_identity_updated', events)
        self.assertIn('unit_position_updated', events)
        self.assertIn('game_state_conflict', events)

    def test_identity_conflict_event_and_terminal_message_are_deduplicated(self):
        from unittest.mock import Mock
        diagnostics = Mock(enabled=True)
        board_reader = Mock()
        board_reader.read.return_value = BoardState(phase='deploy', elixir=5, own_units=2)
        fields = Mock()
        fields.read.side_effect = [
            field_observation({4: ('knight', 'own')}, frame_id=1),
            field_observation({4: ('knight', 'own'), 9: (None, 'own')}, frame_id=2),
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=3),
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=4),
            field_observation({4: ('knight', 'own'), 9: ('archer', 'own')}, frame_id=5),
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=6),
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=9),
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=12),
        ]
        benches = Mock()
        benches.read.side_effect = [bench_observation(frame_id=i) for i in (1, 2, 3, 4, 5, 6, 9, 12)]
        observer = GameStateObserver(diagnostics, board_reader, GameStateTracker(), fields, benches)
        observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=1)
        observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=2)
        observer.record_transaction(purchase(), name='archer', cost=2)

        with self.assertLogs('core.game_state', level='INFO') as logs:
            observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=3)
            observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=4)

        events = [call.args[0] for call in diagnostics.event.call_args_list]
        self.assertEqual(events.count('identity_conflict_detected'), 1)
        state_messages = [line for line in logs.output if '[STATE] Round' in line]
        self.assertEqual(len(state_messages), 1)
        self.assertIn('archer [conflict: visual=knight]', logs.output[0])
        observer.observe(object(), phase='deploy', match_id='match-1', round_index=1, frame_id=5)
        for frame_id in (6, 9, 12):
            observer.observe(object(), phase='deploy', match_id='match-1', round_index=1,
                             frame_id=frame_id)

        events = [call.args[0] for call in diagnostics.event.call_args_list]
        self.assertEqual(events.count('identity_conflict_resolved'), 2)
        self.assertEqual(events.count('identity_visual_confirmed_history'), 1)
        self.assertEqual(events.count('identity_stable_name_revised'), 1)
        self.assertEqual(events.count('purchase_link_invalidated'), 1)

    def test_confirmed_transaction_event_is_deduplicated(self):
        from unittest.mock import Mock
        observer = self.observer(Mock(enabled=True))
        observer.observe(self.frame(), phase='deploy', match_id='match-1', frame_id=1)
        result = purchase('buy-event')
        observer.record_transaction(result, name='knight', cost=2)
        observer.record_transaction(result, name='knight', cost=2)
        events = [call.args[0] for call in observer.diagnostics.event.call_args_list]
        self.assertEqual(events.count('transaction_reconciled'), 1)
        event_call = next(call for call in observer.diagnostics.event.call_args_list
                          if call.args[0] == 'transaction_reconciled')
        self.assertEqual(event_call.kwargs['frame_id'], 2)

    def test_identity_loss_emits_unit_identity_update(self):
        from unittest.mock import Mock
        diagnostics = Mock(enabled=True)
        board_reader = Mock()
        board_reader.read.return_value = BoardState(phase='deploy', elixir=3, own_units=1)
        fields = Mock()
        fields.read.side_effect = [
            field_observation({4: ('knight', 'own')}, frame_id=1),
            field_observation({4: (None, 'own')}, frame_id=2),
        ]
        benches = Mock()
        benches.read.side_effect = [bench_observation(frame_id=1), bench_observation(frame_id=2)]
        observer = GameStateObserver(diagnostics, board_reader, GameStateTracker(), fields, benches)
        observer.observe(object(), phase='deploy', match_id='match-1', frame_id=1)
        observer.observe(object(), phase='deploy', match_id='match-1', frame_id=2)
        event_calls = [call for call in diagnostics.event.call_args_list
                       if call.args[0] == 'unit_identity_updated']
        self.assertEqual(event_calls[-1].kwargs['data']['to'], None)
        self.assertEqual(event_calls[-1].kwargs['data']['last_known_name'], 'knight')

    def test_merge_conflict_is_active_for_a_bounded_window_and_emitted_once(self):
        from unittest.mock import Mock
        diagnostics = Mock(enabled=True)
        board_reader = Mock()
        board_reader.read.side_effect = [
            BoardState(phase='deploy', elixir=5, own_units=2),
            BoardState(phase='deploy', elixir=3, own_units=1),
            BoardState(phase='deploy', elixir=3, own_units=1),
            BoardState(phase='deploy', elixir=3, own_units=1),
            BoardState(phase='deploy', elixir=3, own_units=1),
            BoardState(phase='deploy', elixir=3, own_units=1),
        ]
        fields = Mock()
        fields.read.side_effect = [
            field_observation({4: ('knight', 'own'), 9: ('knight', 'own')}, frame_id=1),
            *(field_observation({4: ('knight', 'own')}, frame_id=frame_id)
              for frame_id in range(2, 7)),
        ]
        benches = Mock()
        benches.read.side_effect = [bench_observation(frame_id=frame_id)
                                    for frame_id in range(1, 7)]
        observer = GameStateObserver(diagnostics, board_reader, GameStateTracker(), fields, benches)
        observer.observe(object(), phase='deploy', match_id='match-1', frame_id=1)
        observer.record_transaction(purchase('buy-merge'), name='knight', cost=2)
        active = [observer.observe(object(), phase='deploy', match_id='match-1', frame_id=frame_id)
                  for frame_id in range(2, 7)]
        conflict_events = [call for call in diagnostics.event.call_args_list
                           if call.args[0] == 'game_state_conflict']
        self.assertEqual(len(conflict_events), 1)
        self.assertTrue(active[0].confirmed_actions[0].possible_merge)
        self.assertTrue(any('possible_merge_after_purchase' in item for item in active[0].conflicts))
        self.assertFalse(any('possible_merge_after_purchase' in item for item in active[-1].conflicts))
        self.assertTrue(active[-1].confirmed_actions[0].possible_merge)

    def test_observe_state_enables_diagnostics_and_tracker_from_cli(self):
        import sys
        import bot
        from unittest.mock import Mock, patch
        diagnostics = Mock(enabled=True)
        with patch.object(sys, 'argv', ['bot.py', '--observe-state']), \
             patch.object(bot.DiagnosticsSession, 'create', return_value=diagnostics) as create, \
             patch.object(bot, 'MergeTacticsBot') as bot_class:
            bot.main()
        self.assertTrue(create.call_args.kwargs['metadata']['parameters']['diagnostics'])
        self.assertTrue(create.call_args.kwargs['metadata']['parameters']['observe_state'])
        bot_class.assert_called_once_with(diagnostics=diagnostics, observe_state=True)

    def test_bot_wires_state_observer_to_existing_readers_and_planner(self):
        import bot
        from unittest.mock import Mock, patch
        diagnostics = Mock(enabled=True)
        game_logic = Mock()
        game_logic.reader = Mock()
        with patch.object(bot, 'ADBController'), patch.object(bot, 'ImageProcessor'), \
                patch.object(bot, 'GameLogic', return_value=game_logic):
            runtime = bot.MergeTacticsBot(diagnostics=diagnostics, observe_state=True)
        self.assertIs(runtime.game_state_observer.board_reader, game_logic.reader)
        self.assertIs(game_logic.planner.game_state_observer, runtime.game_state_observer)
        self.assertFalse(hasattr(runtime, 'field_observer'))

    def test_run_passes_the_existing_screenshot_to_state_observer_without_an_extra_capture(self):
        import bot
        from unittest.mock import Mock, patch
        frame = self.frame()
        runtime = bot.MergeTacticsBot.__new__(bot.MergeTacticsBot)
        runtime.diagnostics = Mock(enabled=True)
        runtime.diagnostics.frame_id.return_value = 8
        runtime.diagnostics._match_id = None
        runtime.diagnostics._round_index = None
        runtime.adb = Mock()
        runtime.adb.screenshot.return_value = frame
        runtime.game_logic = Mock()
        runtime.game_logic.phase.return_value = 'deploy'
        runtime.handle_end_screen = Mock(return_value=False)
        runtime.collect_orbs = Mock(return_value=frame)
        runtime.game_state_observer = Mock()
        runtime.verify_actions = False
        runtime._deploy_played = False
        runtime.handle_deploy_phase = Mock(return_value={'elixir': 3, 'reason': 'ok'})
        with patch('bot.time.time', side_effect=[0, 0, 2]), patch('bot.logger.info'), patch('bot.time.sleep'):
            runtime.run(auto_search=False, duration=1)
        runtime.adb.screenshot.assert_called_once_with()
        runtime.game_state_observer.observe.assert_called_once_with(
            frame, phase='deploy', match_id=None, round_index=None, frame_id=8)

    def test_run_marks_state_stale_when_screenshot_capture_fails(self):
        import bot
        from unittest.mock import Mock, patch
        runtime = bot.MergeTacticsBot.__new__(bot.MergeTacticsBot)
        runtime.diagnostics = Mock(enabled=True)
        runtime.adb = Mock()
        runtime.adb.screenshot.side_effect = RuntimeError('offline')
        runtime.game_state_observer = Mock()
        with patch('bot.time.time', side_effect=[0, 0, 2]), \
             patch('bot.logger.info'), patch('bot.logger.error'), patch('bot.time.sleep'):
            runtime.run(auto_search=False, duration=1)
        runtime.game_state_observer.mark_stale.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()

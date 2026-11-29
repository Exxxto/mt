"""Conservative, read-only reconciliation of the visible game state."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import logging

from core.action_verifier import ActionStatus
from core.bench_reader import BenchReader
from core.field_reader import FieldReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnitInstance:
    instance_id: str
    name: str | None
    stars: int | None
    position: tuple[str, int] | None
    team: str | None
    source: str
    observed_at: float
    confidence: float
    presence: str = 'observed'
    last_known_position: tuple[str, int] | None = None
    last_known_name: str | None = None
    last_known_stars: int | None = None
    identity_status: str = 'known'
    stable_name: str | None = None
    confirmation_age_frames: int = 0
    identity_confidence: float = 0.0
    identity_source: str | None = None
    last_confirmed_name: str | None = None
    transaction_name: str | None = None
    transaction_id: str | None = None
    visual_conflict_name: str | None = None
    visual_conflict_count: int = 0
    last_conflict_frame_id: int | None = None


@dataclass(frozen=True)
class CellState:
    cell_index: int
    cell_id: str
    occupancy: str
    ownership: str | None
    unit_instance_id: str | None
    observed_name: str | None
    stars: int | None
    legacy_cell_id: str | None


@dataclass(frozen=True)
class BenchSlotState:
    index: int
    occupancy: str
    unit_instance_id: str | None
    observed_name: str | None
    stars: int | None


@dataclass(frozen=True)
class ShopOffer:
    slot_index: int
    name: str | None
    cost: int | None
    certainty: str


@dataclass(frozen=True)
class GameTransaction:
    action_id: str
    action_type: str
    status: str
    name: str | None
    cost: int | None
    before_elixir: int | None
    after_elixir: int | None
    position: tuple[str, int] | None = None
    instance_id: str | None = None
    evidence: tuple[str, ...] = ()
    possible_merge: bool = False
    source: str | None = None
    link_status: str = 'unresolved'
    link_reason: str | None = None


@dataclass(frozen=True)
class GameStateSnapshot:
    match_id: str | None
    round_index: int | None
    phase: str | None
    elixir: int | None
    shop_offers: tuple[ShopOffer, ...]
    field_cells: tuple[CellState, ...]
    bench_slots: tuple[BenchSlotState, ...]
    units: tuple[UnitInstance, ...]
    battle_units: tuple[UnitInstance, ...]
    observed_unit_count: int | None
    unit_limit: int | None
    confirmed_actions: tuple[GameTransaction, ...]
    pending_transactions: tuple[GameTransaction, ...]
    freshness: str
    incomplete: bool
    conflicts: tuple[str, ...]
    readiness: dict
    observed_at: float
    frame_id: int | None


class GameStateTracker:
    """Merge observations without upgrading unknown evidence into facts."""

    IDENTITY_HOLD_FRAMES = 3
    IDENTITY_CONFLICT_CONFIRMATIONS = 3
    IDENTITY_CONFLICT_FRAME_GAP = 3
    IDENTITY_CONFLICT_MIN_CONFIDENCE = 0.75
    TRANSACTION_LINK_WINDOW = 4

    def __init__(self):
        self._match_id = None
        self._round_index = None
        self._sequence = 0
        self._units = {}
        self._positions = {}
        self._transactions = {}
        self._transaction_windows = {}
        self._identity_invalidated_ids = set()
        self._last_snapshot = None
        self._snapshot_history = {}
        self._last_conflicts = ()
        self._snapshot = None
        self._last_candidates = {}
        self._last_observed_unit_count = None
        self._last_observed_phase = None

    @staticmethod
    def _timestamp(value):
        if value is not None:
            return float(value)
        return datetime.now(timezone.utc).timestamp()

    def _reset_match(self, match_id):
        self._match_id = match_id
        self._round_index = None
        self._sequence = 0
        self._units.clear()
        self._positions.clear()
        self._transactions.clear()
        self._transaction_windows.clear()
        self._identity_invalidated_ids.clear()
        self._last_snapshot = None
        self._snapshot_history.clear()
        self._last_conflicts = ()
        self._snapshot = None
        self._last_candidates = {}
        self._last_observed_unit_count = None
        self._last_observed_phase = None

    def record_transaction(self, result, *, name=None, cost=None):
        """Record one verifier result. Duplicate action IDs have no effect."""
        status = result.status.value if isinstance(result.status, ActionStatus) else str(result.status)
        existing = self._transactions.get(result.action_id)
        if existing is not None:
            if existing.status != 'pending' or status not in (
                    ActionStatus.CONFIRMED.value, ActionStatus.FAILED.value):
                return False
            self._transactions[result.action_id] = replace(
                existing,
                status=('confirmed_unlinked' if status == ActionStatus.CONFIRMED.value else 'failed'),
                before_elixir=result.observation_before.elixir,
                after_elixir=result.observation_after.elixir,
                evidence=tuple(result.evidence or ()),
            )
            self._transaction_windows[result.action_id] = self._transaction_baseline(
                result.frame_after, result.frame_before)
            self._invalidate_action_identities(result)
            self.reconcile_current_frame(result.frame_after)
            return True
        if status not in (ActionStatus.CONFIRMED.value, ActionStatus.UNKNOWN.value,
                          ActionStatus.INTERRUPTED.value):
            return False
        before = result.observation_before
        after = result.observation_after
        transaction = GameTransaction(
            action_id=result.action_id, action_type=result.action_type,
            status=('confirmed_unlinked' if status == ActionStatus.CONFIRMED.value else 'pending'),
            name=name, cost=cost, before_elixir=before.elixir, after_elixir=after.elixir,
            evidence=tuple(result.evidence or ()),
        )
        self._transactions[result.action_id] = transaction
        if status == ActionStatus.CONFIRMED.value:
            self._transaction_windows[result.action_id] = self._transaction_baseline(
                result.frame_after, result.frame_before)
            self._invalidate_action_identities(result)
            self.reconcile_current_frame(result.frame_after)
        return True

    def begin_transaction(self, action_id, action_type='purchase'):
        if action_type != 'purchase':
            return
        for old_id, transaction in tuple(self._transactions.items()):
            if (old_id != action_id and transaction.action_type == 'purchase'
                    and transaction.status == 'confirmed_unlinked'):
                self._transaction_windows.pop(old_id, None)

    def reconcile_current_frame(self, frame_id):
        snapshot = self._snapshot
        if snapshot is None or snapshot.frame_id != frame_id or self._last_observed_phase != 'deploy':
            return snapshot
        conflicts = []
        self._reconcile_transactions(
            self._last_candidates, tuple(self._units.values()), snapshot.observed_at, conflicts,
            allow_purchase_link=True, current_unit_count=self._last_observed_unit_count,
        )
        state = replace(
            snapshot,
            units=tuple(unit for unit in self._units.values() if unit.presence != 'missing'),
            confirmed_actions=tuple(tx for tx in self._transactions.values()
                                    if tx.status.startswith('confirmed')),
            pending_transactions=tuple(tx for tx in self._transactions.values()
                                       if tx.status == 'pending'),
            conflicts=tuple(dict.fromkeys((*snapshot.conflicts, *conflicts))),
        )
        self._snapshot = state
        if frame_id is not None:
            self._snapshot_history[frame_id] = state
        return state

    def _invalidate_action_identities(self, result):
        if result.action_type not in ('purchase', 'sale', 'sell', 'move', 'merge'):
            return
        before = self._snapshot_history.get(result.frame_before)
        after = self._snapshot_history.get(result.frame_after)
        if before is None or after is None:
            return
        before_positions = {('field', cell.cell_index): cell.unit_instance_id
                            for cell in before.field_cells if cell.unit_instance_id is not None}
        before_positions.update({('bench', slot.index): slot.unit_instance_id
                                 for slot in before.bench_slots
                                 if slot.unit_instance_id is not None})
        after_positions = {('field', cell.cell_index): cell.unit_instance_id
                           for cell in after.field_cells if cell.unit_instance_id is not None}
        after_positions.update({('bench', slot.index): slot.unit_instance_id
                                for slot in after.bench_slots
                                if slot.unit_instance_id is not None})
        changed_positions = {position for position in before_positions.keys() | after_positions.keys()
                             if before_positions.get(position) != after_positions.get(position)}
        self._identity_invalidated_ids.update(
            after_positions[position] for position in changed_positions
            if before_positions.get(position) is not None
            and position in after_positions
            and before_positions[position] != after_positions[position])

    def _transaction_baseline(self, frame_id, baseline_frame_id=None):
        snapshot = (self._snapshot_history.get(baseline_frame_id)
                    if baseline_frame_id is not None else
                    self._last_snapshot or self._snapshot)
        if snapshot is None:
            return None
        empty = {('field', cell.cell_index) for cell in snapshot.field_cells
                 if cell.occupancy == 'empty'}
        empty.update(('bench', slot.index) for slot in snapshot.bench_slots
                     if slot.occupancy == 'empty')
        unknown = {('field', cell.cell_index) for cell in snapshot.field_cells
                   if cell.occupancy == 'unknown'}
        unknown.update(('bench', slot.index) for slot in snapshot.bench_slots
                       if slot.occupancy == 'unknown')
        name_counts = {}
        for unit in snapshot.units:
            if unit.stable_name:
                name_counts[unit.stable_name] = name_counts.get(unit.stable_name, 0) + 1
        positions = ({('field', cell.cell_index) for cell in snapshot.field_cells
                      if cell.unit_instance_id is not None}
                     | {('bench', slot.index) for slot in snapshot.bench_slots
                        if slot.unit_instance_id is not None})
        return {
            'frame_id': frame_id,
            'observations': 0,
            'positions': positions,
            'empty': empty,
            'unknown': unknown,
            'unit_count': snapshot.observed_unit_count,
            'occupied_count': len(positions),
            'name_counts': name_counts,
        }

    def _new_instance(self, candidate, observed_at):
        self._sequence += 1
        instance_id = f'{self._match_id or "unknown-match"}:unit-{self._sequence:03d}'
        unit = UnitInstance(
            instance_id=instance_id, name=candidate['name'], stars=candidate['stars'],
            position=candidate['position'], team=candidate['team'], source=candidate['source'],
            observed_at=observed_at, confidence=candidate['confidence'],
            last_known_position=candidate['position'],
            identity_status='known' if candidate['name'] is not None else 'unknown',
            stable_name=candidate['name'],
            identity_confidence=candidate['confidence'] if candidate['name'] is not None else 0.0,
            identity_source='visual' if candidate['name'] is not None else None,
            last_confirmed_name=candidate['name'],
        )
        self._units[instance_id] = unit
        return unit

    def _candidates(self, field, bench):
        candidates = {}
        for cell in field.cells if field else ():
            position = ('field', cell.cell_index)
            if cell.occupancy == 'occupied':
                candidates[position] = {
                    'name': cell.unit_name, 'stars': cell.stars,
                    'team': cell.ownership if cell.ownership in ('own', 'enemy') else None,
                    'source': 'field_reader', 'confidence': float(cell.confidence),
                }
        for slot in bench.slots if bench else ():
            position = ('bench', slot.index)
            if slot.occupancy == 'occupied':
                candidates[position] = {
                    'name': slot.unit_name, 'stars': slot.stars, 'team': 'own',
                    'source': 'bench_reader',
                    'confidence': float(slot.recognition_score or slot.occupancy_score or 0.0),
                }
        return candidates

    def _new_observation(self, instance_id, candidate, observed_at, prior=None, frame_id=None):
        name, stars, team = candidate['name'], candidate['stars'], candidate['team']
        history_link = prior is not None and prior.transaction_id is not None
        conflict_name = prior.visual_conflict_name if prior is not None and history_link else None
        conflict_count = prior.visual_conflict_count if prior is not None and history_link else 0
        last_conflict_frame = prior.last_conflict_frame_id if prior is not None and history_link else None

        if prior is not None and history_link and name is None:
            stable_name = prior.transaction_name
            identity_confidence = prior.identity_confidence
            identity_source = 'transaction_inferred'
            identity_status = 'disputed' if conflict_name else 'temporarily_unobserved'
            confirmation_age = prior.confirmation_age_frames + 1
        elif prior is not None and history_link and name == prior.transaction_name:
            stable_name = name
            identity_confidence = max(prior.identity_confidence, candidate['confidence'])
            identity_source = 'visual'
            identity_status = 'known'
            confirmation_age = 0
            conflict_name, conflict_count, last_conflict_frame = None, 0, None
        elif prior is not None and history_link:
            if conflict_name != name:
                conflict_name, conflict_count, last_conflict_frame = name, 0, None
            # shortcut: spaced frame IDs approximate independent evidence; use image-change checks if repeats prove correlated.
            if (candidate['confidence'] >= self.IDENTITY_CONFLICT_MIN_CONFIDENCE
                    and frame_id is not None
                    and (last_conflict_frame is None
                         or frame_id - last_conflict_frame >= self.IDENTITY_CONFLICT_FRAME_GAP)):
                conflict_count += 1
                last_conflict_frame = frame_id
            confirmed_alternative = conflict_count >= self.IDENTITY_CONFLICT_CONFIRMATIONS
            stable_name = name if confirmed_alternative else prior.transaction_name
            identity_confidence = candidate['confidence'] if confirmed_alternative else prior.identity_confidence
            identity_source = 'visual' if confirmed_alternative else 'transaction_inferred'
            identity_status = 'known' if confirmed_alternative else 'disputed'
            confirmation_age = 0
        elif name is not None:
            stable_name = name
            confirmation_age = 0
            identity_confidence = candidate['confidence']
            identity_source = 'visual'
            identity_status = 'known'
        else:
            confirmation_age = (prior.confirmation_age_frames + 1) if prior else 0
            within_window = (prior is not None and prior.stable_name is not None
                             and (prior.identity_source == 'transaction_inferred'
                                  or confirmation_age <= self.IDENTITY_HOLD_FRAMES)
                             and instance_id not in self._identity_invalidated_ids)
            stable_name = prior.stable_name if prior is not None and within_window else None
            identity_confidence = (prior.identity_confidence * 0.75
                                   if prior is not None and within_window else 0.0)
            identity_source = prior.identity_source if prior is not None and within_window else None
            identity_status = ('inferred' if identity_source == 'transaction_inferred'
                               else 'temporarily_unobserved' if within_window else 'unknown')

        return UnitInstance(
            instance_id=instance_id, name=name, stars=stars,
            position=candidate['position'], team=team, source=candidate['source'],
            observed_at=observed_at, confidence=candidate['confidence'],
            presence='observed',
            last_known_position=candidate['position'],
            last_known_name=name if name is not None else (prior.last_known_name or prior.name if prior else None),
            last_known_stars=stars if stars is not None else (prior.stars or prior.last_known_stars if prior else None),
            identity_status=identity_status,
            stable_name=stable_name,
            confirmation_age_frames=confirmation_age,
            identity_confidence=identity_confidence,
            identity_source=identity_source,
            last_confirmed_name=(name if name is not None else
                                 prior.last_confirmed_name or prior.last_known_name if prior else None),
            transaction_name=prior.transaction_name if prior is not None and history_link else None,
            transaction_id=prior.transaction_id if prior is not None and history_link else None,
            visual_conflict_name=conflict_name,
            visual_conflict_count=conflict_count,
            last_conflict_frame_id=last_conflict_frame,
        )

    def _update_deploy_units(self, candidates, field, bench, observed_at, frame_id=None):
        conflicts = []
        previous_positions = dict(self._positions)
        assigned = {}
        next_positions = {}
        remaining = dict(candidates)

        # Keep identity stable while the same instance remains in the same slot.
        for position, candidate in tuple(remaining.items()):
            prior_id = previous_positions.get(position)
            if prior_id is None:
                possible = [unit for unit in self._units.values()
                            if unit.presence == 'unknown'
                            and unit.last_known_position == position
                            and unit.instance_id not in previous_positions.values()]
                if len(possible) == 1:
                    prior_id = possible[0].instance_id
            prior = self._units.get(prior_id)
            if prior is None:
                continue
            if ((prior.name and candidate['name'] and prior.name != candidate['name']
                    and prior.transaction_id is None) or (
                    prior.stars is not None and candidate['stars'] is not None
                    and prior.stars != candidate['stars'])):
                conflicts.append(f'identity_conflict:{position[0]}:{position[1]}')
                self._units[prior_id] = replace(prior, position=None, presence='conflict')
                continue
            unit = self._new_observation(prior_id, {**candidate, 'position': position}, observed_at, prior, frame_id)
            self._units[prior_id] = unit
            self._identity_invalidated_ids.discard(prior_id)
            next_positions[position] = prior_id
            if unit.identity_status == 'disputed':
                conflicts.append(f'identity_conflict:{position[0]}:{position[1]}')
            assigned[position] = prior_id
            remaining.pop(position)

        # A move is attributable only when one same-name instance exists on
        # each side of the transition. Duplicate names never identify a copy.
        old_by_name = {}
        new_by_name = {}
        for position, instance_id in previous_positions.items():
            unit = self._units.get(instance_id)
            if instance_id not in next_positions.values() and unit and unit.name:
                old_by_name.setdefault(unit.name, []).append((position, instance_id))
        for position, candidate in remaining.items():
            if candidate['name']:
                new_by_name.setdefault(candidate['name'], []).append(position)
        current_name_counts = {}
        for candidate in candidates.values():
            if candidate['name']:
                current_name_counts[candidate['name']] = current_name_counts.get(candidate['name'], 0) + 1
        for name, positions in new_by_name.items():
            old = old_by_name.get(name, [])
            if len(old) != 1 or len(positions) != 1 or current_name_counts.get(name) != 1:
                continue
            old_position, instance_id = old[0]
            old_observation = (field.cells[old_position[1]].occupancy
                               if old_position[0] == 'field' and field
                               else bench.slots[old_position[1]].occupancy if bench else 'unknown')
            if old_observation != 'empty':
                continue
            position = positions[0]
            unit = self._new_observation(instance_id,
                                         {**remaining[position], 'position': position},
                                         observed_at, self._units[instance_id], frame_id)
            self._units[instance_id] = unit
            next_positions[position] = instance_id
            assigned[position] = instance_id
            remaining.pop(position)

        for position, candidate in remaining.items():
            unit = self._new_instance({**candidate, 'position': position}, observed_at)
            next_positions[position] = unit.instance_id
            assigned[position] = unit.instance_id

        # Directly observed empty cells mean absent. Unknown occupancy only
        # invalidates the current position; it does not erase instance history.
        for position, instance_id in previous_positions.items():
            if position in next_positions or instance_id in next_positions.values():
                continue
            unit = self._units.get(instance_id)
            if unit is None:
                continue
            state = (field.cells[position[1]].occupancy if position[0] == 'field' and field
                     else bench.slots[position[1]].occupancy if bench else 'unknown')
            presence = 'missing' if state == 'empty' else 'unknown'
            if unit.presence == 'conflict':
                presence = 'conflict'
            updates = {'position': None, 'presence': presence,
                       'last_known_position': unit.position or unit.last_known_position}
            if presence == 'unknown':
                updates.update(name=None, stars=None, identity_status='unknown',
                               last_known_name=unit.name or unit.last_known_name,
                               last_known_stars=unit.stars if unit.stars is not None else unit.last_known_stars)
            self._units[instance_id] = replace(unit, **updates)
        self._positions = next_positions
        self._last_conflicts = tuple(conflicts)
        return assigned, conflicts

    def _battle_units(self, candidates, observed_at):
        units = []
        for position, candidate in candidates.items():
            if position[0] != 'field':
                continue
            sequence = position[1]
            units.append(UnitInstance(
                f'{self._match_id or "unknown-match"}:battle:{sequence}', candidate['name'],
                candidate['stars'], position, candidate['team'], candidate['source'],
                observed_at, candidate['confidence'],
                identity_status='known' if candidate['name'] is not None else 'unknown',
            ))
        return tuple(units)

    def observe(self, board, field, bench, *, match_id=None, round_index=None,
                observed_at=None, frame_id=None):
        observed_at = self._timestamp(observed_at)
        if match_id != self._match_id:
            self._reset_match(match_id)
        self._last_snapshot = self._snapshot
        previous_unit_count = self._last_observed_unit_count
        previous_occupied_count = len(self._positions)
        previous_name_counts = {}
        previous_field_complete = (
            self._last_snapshot is not None
            and len(self._last_snapshot.field_cells) == 20
            and all(cell.occupancy != 'unknown' for cell in self._last_snapshot.field_cells)
            and all(cell.ownership in ('own', 'enemy') for cell in self._last_snapshot.field_cells
                    if cell.occupancy == 'occupied')
        )
        previous_field_count = (
            sum(cell.occupancy == 'occupied' and cell.ownership == 'own'
                for cell in self._last_snapshot.field_cells)
            if previous_field_complete else None
        )
        for unit in self._last_snapshot.units if self._last_snapshot else ():
            if unit.position is not None and unit.team == 'own' and unit.stable_name:
                previous_name_counts[unit.stable_name] = previous_name_counts.get(unit.stable_name, 0) + 1
        self._round_index = round_index
        phase = board.phase if board else None
        candidates = self._candidates(field, bench)
        self._last_candidates = candidates
        self._last_observed_unit_count = board.own_units if board else None
        self._last_observed_phase = phase
        if phase == 'deploy':
            candidates = {position: candidate for position, candidate in candidates.items()
                          if candidate['team'] != 'enemy'}
            assigned, conflicts = self._update_deploy_units(candidates, field, bench, observed_at, frame_id)
            units = tuple(unit for unit in self._units.values() if unit.presence != 'missing')
            battle_units = ()
        else:
            assigned, conflicts = {}, []
            units = tuple(unit for unit in self._units.values() if unit.presence != 'missing')
            battle_units = self._battle_units(candidates, observed_at) if phase == 'battle' else ()

        current_field_cells = tuple(CellState(
            cell.cell_index, cell.cell_id, cell.occupancy,
            cell.ownership if cell.ownership in ('own', 'enemy') else None,
            assigned.get(('field', cell.cell_index)), cell.unit_name, cell.stars,
            cell.legacy_cell_id,
        ) for cell in field.cells) if field else ()
        current_bench_slots = tuple(BenchSlotState(
            slot.index, slot.occupancy, assigned.get(('bench', slot.index)),
            slot.unit_name, slot.stars,
        ) for slot in bench.slots) if bench else ()
        field_cells = (self._last_snapshot.field_cells
                       if phase == 'battle' and self._last_snapshot else current_field_cells)
        bench_slots = (self._last_snapshot.bench_slots
                       if phase == 'battle' and self._last_snapshot else current_bench_slots)

        if field and len(field.cells) != 20:
            conflicts.append('field_cell_count_incomplete')
        if bench and len(bench.slots) != 5:
            conflicts.append('bench_slot_count_incomplete')
        if field and bench and field.frame_id is not None and bench.frame_id is not None \
                and field.frame_id != bench.frame_id:
            conflicts.append('observation_frame_mismatch')

        if board and field and board.own_units is not None:
            visible_occupants = [cell for cell in field.cells if cell.occupancy == 'occupied']
            occupancy_complete = (len(field.cells) == 20
                                  and all(cell.occupancy != 'unknown' for cell in field.cells)
                                  and all(cell.ownership in ('own', 'enemy') for cell in visible_occupants))
            if occupancy_complete and sum(cell.ownership == 'own' for cell in visible_occupants) != board.own_units:
                conflicts.append('field_board_unit_count_mismatch')

        current_field_complete = (
            field is not None and len(field.cells) == 20
            and all(cell.occupancy != 'unknown' for cell in field.cells)
            and all(cell.ownership in ('own', 'enemy') for cell in field.cells
                    if cell.occupancy == 'occupied')
        )
        current_field_count = (
            sum(cell.occupancy == 'occupied' and cell.ownership == 'own'
                for cell in field.cells)
            if current_field_complete else None
        )
        self._reconcile_transactions(candidates, units, observed_at, conflicts,
                                     allow_purchase_link=phase == 'deploy',
                                     current_unit_count=board.own_units if board else None,
                                     previous_unit_count=previous_unit_count,
                                     previous_occupied_count=previous_occupied_count,
                                     previous_name_counts=previous_name_counts,
                                     previous_field_count=previous_field_count,
                                     current_field_count=current_field_count)
        self._reconsider_inferred_transactions()
        if phase == 'deploy':
            units = tuple(unit for unit in self._units.values() if unit.presence != 'missing')
        known_cards = {}
        for index, card in enumerate(board.cards if board else ()):
            slot_index = card.slot_index if card.slot_index in (0, 1, 2) else index
            known_cards[slot_index] = card
        shop = tuple(ShopOffer(index,
                               known_cards[index].name if index in known_cards else None,
                               known_cards[index].cost if index in known_cards else None,
                               'observed' if index in known_cards else 'unknown')
                     for index in range(3))
        unknown_cells = not field or any(cell.occupancy == 'unknown' for cell in field.cells)
        unknown_bench = not bench or any(slot.occupancy == 'unknown' for slot in bench.slots)
        unknown_identities = any(unit.name is None for unit in units)
        incomplete = (board is None or board.elixir is None or board.own_units is None or phase is None or unknown_cells
                      or unknown_bench or unknown_identities or bool(conflicts))
        freshness = ('conflict' if any('frame_mismatch' in item for item in conflicts)
                     else 'fresh' if field and bench else 'partial')
        readiness = self._readiness(units, field_cells, phase, freshness, conflicts)
        snapshot = GameStateSnapshot(
            match_id=match_id, round_index=round_index, phase=phase,
            elixir=board.elixir if board else None, shop_offers=shop,
            field_cells=field_cells, bench_slots=bench_slots,
            units=units, battle_units=battle_units,
            observed_unit_count=board.own_units if board else None,
            unit_limit=None,
            confirmed_actions=tuple(tx for tx in self._transactions.values()
                                    if tx.status.startswith('confirmed')),
            pending_transactions=tuple(tx for tx in self._transactions.values()
                                       if tx.status == 'pending'),
            freshness=freshness, incomplete=incomplete,
            conflicts=tuple(dict.fromkeys((*conflicts, *self._last_conflicts))),
            readiness=readiness, observed_at=observed_at, frame_id=frame_id,
        )
        self._snapshot = snapshot
        if frame_id is not None:
            self._snapshot_history[frame_id] = snapshot
            for old_frame in sorted(self._snapshot_history)[:-12]:
                self._snapshot_history.pop(old_frame, None)
        return snapshot

    def _reconsider_inferred_transactions(self):
        for action_id, transaction in tuple(self._transactions.items()):
            if transaction.link_status not in ('linked', 'disputed') or transaction.instance_id is None:
                continue
            unit = self._units.get(transaction.instance_id)
            if transaction.possible_merge:
                if unit is not None:
                    if unit.position is None or unit.presence != 'observed':
                        self._units[unit.instance_id] = replace(
                            unit, transaction_name=None, transaction_id=None,
                            stable_name=None, identity_source=None,
                            identity_status='unknown', identity_confidence=0.0,
                        )
                    else:
                        self._units[unit.instance_id] = replace(
                            unit, transaction_name=None, transaction_id=None,
                            identity_status='disputed',
                        )
                self._transactions[action_id] = replace(
                    transaction, position=None, instance_id=None, source=None,
                    link_status='disputed',
                    link_reason='possible_merge_after_purchase',
                )
                continue
            if unit is None or unit.presence in ('missing', 'conflict'):
                reason = 'instance_missing' if unit is None or unit.presence == 'missing' else 'instance_continuity_conflict'
                if unit is not None:
                    self._units[unit.instance_id] = replace(
                        unit, stable_name=None, identity_source=None,
                        identity_status='unknown', identity_confidence=0.0,
                        transaction_name=None, transaction_id=None,
                        visual_conflict_name=None, visual_conflict_count=0,
                        last_conflict_frame_id=None,
                    )
                self._transactions[action_id] = replace(
                    transaction, position=None, instance_id=None, source=None,
                    link_status='invalidated', link_reason=reason,
                )
                continue
            if (unit.visual_conflict_count >= self.IDENTITY_CONFLICT_CONFIRMATIONS
                    and unit.stable_name != transaction.name):
                self._units[unit.instance_id] = replace(
                    unit, transaction_name=None, transaction_id=None,
                    visual_conflict_name=None, visual_conflict_count=0,
                    last_conflict_frame_id=None,
                )
                self._transactions[action_id] = replace(
                    transaction, position=None, instance_id=None, source=None,
                    link_status='invalidated',
                    link_reason='sustained_visual_contradiction',
                )
                continue
            if (unit.identity_status == 'disputed'
                    or unit.stable_name != transaction.name):
                self._transactions[action_id] = replace(
                    transaction, link_status='disputed',
                    link_reason='visual_identity_conflict',
                )
            elif unit.position is None or unit.presence != 'observed':
                self._transactions[action_id] = replace(
                    transaction, link_status='disputed',
                    link_reason='position_unobserved',
                )
            else:
                self._transactions[action_id] = replace(
                    transaction, status='confirmed', link_status='linked',
                    link_reason=None,
                    source='visual' if unit.name == transaction.name else 'transaction_inferred',
                )

    def mark_stale(self):
        if self._snapshot is None or self._snapshot.freshness == 'stale':
            return self._snapshot
        self._snapshot = replace(
            self._snapshot, freshness='stale', incomplete=True,
            readiness={'sale_candidates': (), 'move_candidates': (), 'merge_pairs': ()},
        )
        return self._snapshot

    def _reconcile_transactions(self, candidates, units, observed_at, conflicts,
                                *, allow_purchase_link=True, current_unit_count=None,
                                previous_unit_count=None, previous_occupied_count=None,
                                previous_name_counts=None,
                                previous_field_count=None, current_field_count=None):
        current_positions = set(candidates)
        current_count = len(current_positions)
        active_unlinked = []
        for action_id, transaction in tuple(self._transactions.items()):
            window = self._transaction_windows.get(action_id)
            if transaction.status != 'confirmed_unlinked' or window is None:
                continue
            window['observations'] += 1
            if window['observations'] > self.TRANSACTION_LINK_WINDOW:
                self._transaction_windows.pop(action_id, None)
                continue
            active_unlinked.append((action_id, transaction, window))

        added_positions = set()
        removed_positions = set()
        unclassified_additions = set()
        if active_unlinked:
            baseline = active_unlinked[0][2]
            new_positions = current_positions - baseline['positions']
            added_positions = new_positions & baseline['empty']
            unclassified_additions = new_positions & baseline['unknown']
            removed_positions = baseline['positions'] - current_positions

        # A purchase can be linked from a unique newly occupied slot even when
        # FieldReader/BenchReader have not recognized the new unit's name.
        if (allow_purchase_link and len(active_unlinked) == 1
                and len(added_positions) == 1 and not removed_positions
                and not unclassified_additions):
            action_id, transaction, _ = active_unlinked[0]
            position = next(iter(added_positions))
            instance_id = self._positions.get(position)
            unit = self._units.get(instance_id)
            if (unit is not None and unit.position == position and transaction.name
                    and (unit.name is None or unit.name == transaction.name)):
                self._units[instance_id] = replace(
                    unit, stable_name=transaction.name,
                    transaction_name=transaction.name, transaction_id=action_id,
                    identity_status='inferred' if unit.name is None else unit.identity_status,
                    identity_confidence=(0.65 if unit.name is None else unit.identity_confidence),
                    identity_source=('transaction_inferred' if unit.name is None else unit.identity_source),
                )
                self._transactions[action_id] = replace(
                    transaction, status='confirmed', position=unit.position,
                    instance_id=instance_id, link_status='linked', link_reason=None,
                    source='transaction_inferred' if unit.name is None else 'visual')
                self._transaction_windows.pop(action_id, None)

        # Name-recognition loss is weak evidence. A merge is only suspected
        # when occupied positions and the board's independent unit count both
        # decrease while matching copies existed before the transaction.
        for action_id, transaction, window in active_unlinked:
            if transaction.possible_merge:
                conflicts.append(f'possible_merge_after_purchase:{action_id}')
                continue
            if window['unit_count'] is None or current_unit_count is None:
                continue
            if (not added_positions and removed_positions
                    and current_count < window['occupied_count']
                    and current_unit_count < window['unit_count']
                    and window['name_counts'].get(transaction.name, 0) >= 2):
                transaction = replace(transaction, possible_merge=True)
                self._transactions[action_id] = transaction
                conflicts.append(f'possible_merge_after_purchase:{action_id}')

        previous_count = (previous_unit_count if previous_unit_count is not None
                          else previous_field_count)
        observed_count = (current_unit_count if current_unit_count is not None
                          else current_field_count)
        merge_observed = (
            allow_purchase_link and previous_count is not None and observed_count is not None
            and previous_occupied_count is not None
            and observed_count < previous_count
            and current_count < previous_occupied_count
        )
        if merge_observed:
            for action_id, transaction in tuple(self._transactions.items()):
                if (transaction.action_type == 'purchase'
                        and transaction.status == 'confirmed'
                        and transaction.link_status in ('linked', 'disputed')
                        and transaction.name
                        and (previous_name_counts or {}).get(transaction.name, 0) >= 2):
                    self._transactions[action_id] = replace(
                        transaction, possible_merge=True, link_status='disputed',
                        link_reason='possible_merge_after_purchase',
                    )
        for action_id, transaction in tuple(self._transactions.items()):
            if not transaction.possible_merge or transaction.link_status != 'disputed':
                continue
            conflicts.append(f'possible_merge_after_purchase:{action_id}')
            for unit in tuple(self._units.values()):
                if unit.position is not None and unit.stable_name == transaction.name:
                    self._units[unit.instance_id] = replace(unit, identity_status='disputed')

    @staticmethod
    def _readiness(units, field_cells, phase, freshness='fresh', conflicts=()):
        if phase != 'deploy' or freshness != 'fresh':
            return {'sale_candidates': (), 'move_candidates': (), 'merge_pairs': ()}
        blocking = [item for item in conflicts if not item.startswith('identity_conflict:')]
        conflict_positions = {tuple(item.split(':')[1:]) for item in conflicts
                              if item.startswith('identity_conflict:')}
        if blocking:
            return {'sale_candidates': (), 'move_candidates': (), 'merge_pairs': ()}
        sale = tuple(unit.instance_id for unit in units
                     if unit.position is not None and unit.team == 'own'
                     and unit.presence == 'observed' and unit.identity_status == 'known'
                     and unit.name is not None and unit.stable_name == unit.name
                     and (unit.position[0], str(unit.position[1])) not in conflict_positions)
        has_clear_destination = any(cell.occupancy == 'empty' for cell in field_cells)
        merge = []
        named = [unit for unit in units if unit.name and unit.stars is not None
                 and unit.position is not None and unit.team == 'own'
                 and unit.presence == 'observed' and unit.identity_status == 'known'
                 and (unit.position[0], str(unit.position[1])) not in conflict_positions]
        for index, first in enumerate(named):
            for second in named[index + 1:]:
                if first.name == second.name and first.stars == second.stars:
                    merge.append((first.instance_id, second.instance_id))
        return {'sale_candidates': sale,
                'move_candidates': sale if phase == 'deploy' and has_clear_destination else (),
                'merge_pairs': tuple(merge)}


class GameStateObserver:
    """Read and report state from frames already captured by the main loop."""

    def __init__(self, diagnostics, board_reader, tracker=None,
                 field_reader=None, bench_reader=None):
        self.diagnostics = diagnostics
        self.board_reader = board_reader
        self.field_reader = field_reader or FieldReader()
        self.bench_reader = bench_reader or BenchReader()
        self.tracker = tracker or GameStateTracker()
        self.previous = None
        self._signature = None
        self._transaction_signatures = {}
        self._last_logged_signature = None
        self._last_error_type = None
        self._seen_frames = set()

    @staticmethod
    def _signature_for(state):
        data = asdict(state)
        data.pop('observed_at', None)
        data.pop('frame_id', None)
        for unit in (*data['units'], *data['battle_units']):
            unit.pop('observed_at', None)
        return json.dumps(data, sort_keys=True, separators=(',', ':'))

    @staticmethod
    def _message_signature(state):
        return state.match_id, GameStateObserver._render_state(state)

    def _event(self, event_type, state, data, *, frame_id=None):
        self.diagnostics.event(event_type, match_id=state.match_id,
                               round_index=state.round_index, phase=state.phase,
                               frame_id=state.frame_id if frame_id is None else frame_id,
                               source='GameStateObserver', data=data)

    def _transaction_event(self, transaction, state, *, frame_id=None):
        signature = (transaction.status, transaction.instance_id, transaction.position,
                     transaction.after_elixir, transaction.possible_merge)
        if self._transaction_signatures.get(transaction.action_id) == signature:
            return
        self._transaction_signatures[transaction.action_id] = signature
        self._event('transaction_reconciled', state,
                    asdict(transaction), frame_id=frame_id)

    def record_transaction(self, result, *, name=None, cost=None):
        changed = self.tracker.record_transaction(result, name=name, cost=cost)
        if changed and self.previous is not None:
            state = self.tracker._snapshot
            if state is not None:
                transaction = self.tracker._transactions[result.action_id]
                self._transaction_event(transaction, state, frame_id=result.frame_after)
                if state is not self.previous:
                    self._publish_state(state)
        return changed

    def begin_transaction(self, action_id, action_type='purchase'):
        self.tracker.begin_transaction(action_id, action_type)

    @staticmethod
    def _render_state(state):
        units = {unit.instance_id: unit for unit in state.units}
        field_units = [cell for cell in state.field_cells
                       if cell.occupancy == 'occupied' and cell.ownership != 'enemy']
        bench_units = [slot for slot in state.bench_slots if slot.occupancy == 'occupied']
        bench_by_index = {slot.index: slot for slot in state.bench_slots}

        def label(instance_id, observed_name, observed_stars):
            unit = units.get(instance_id)
            if unit and unit.identity_status == 'disputed':
                name = unit.stable_name or 'Unknown'
                suffix = f' [conflict: visual={observed_name or "Unknown"}]'
            else:
                name = observed_name or (unit.stable_name if unit else None) or 'Unknown'
                source = ('visual' if observed_name or (unit and unit.identity_source == 'visual')
                          else 'history' if unit and unit.identity_source == 'transaction_inferred'
                          else 'unresolved' if unit and unit.identity_status == 'unknown'
                          else None)
                suffix = f' [{source}]' if source else ''
            stars = observed_stars if observed_stars is not None else (unit.stars if unit else None)
            suffix += f' {stars}*' if stars is not None else ''
            return f'{name}{suffix}'

        phase = (state.phase or 'unknown').upper()
        formation = ('FIELD (last saved formation; battle positions move independently)'
                     if state.phase == 'battle' else f'FIELD ({len(field_units)})')
        lines = [f'[STATE] Round {state.round_index or "?"} | {phase}', formation]
        for cell in field_units:
            lines.append(f'  Cell {cell.cell_index:02d}: '
                         f'{label(cell.unit_instance_id, cell.observed_name, cell.stars)}')
        for cell in state.field_cells:
            if cell.occupancy == 'unknown':
                lines.append(f'  Cell {cell.cell_index:02d}: Uncertain')
        lines.append(f'BENCH ({len(bench_units)}/5):')
        for index in range(5):
            slot = bench_by_index.get(index)
            if slot is None:
                value = 'Uncertain'
            elif slot.occupancy == 'occupied':
                value = label(slot.unit_instance_id, slot.observed_name, slot.stars)
            else:
                value = 'Empty' if slot.occupancy == 'empty' else 'Uncertain'
            lines.append(f'  Slot {index}: {value}')
        visible_units = [unit for unit in state.units
                         if unit.position is not None and unit.team != 'enemy']
        visual = sum(unit.identity_source == 'visual' and unit.stable_name is not None
                     for unit in visible_units)
        history = sum(unit.identity_source == 'transaction_inferred'
                      and unit.stable_name is not None for unit in visible_units)
        lines.extend((f'TOTAL: {len(field_units) + len(bench_units)}',
                      f'Visual: {visual} | History: {history} | Unknown: '
                      f'{len(visible_units) - visual - history}',
                      f'Conflicts: {len(state.conflicts)}'))
        return chr(10).join(lines)

    def _publish_state(self, state, *, new_match=False):
        old_units = {unit.instance_id: unit for unit in (self.previous.units if self.previous else ())}
        for unit in state.units:
            old = old_units.get(unit.instance_id)
            if ((unit.name is not None and (old is None or old.name != unit.name))
                    or (old is not None and old.name is not None and unit.name is None)):
                self._event('unit_identity_updated', state, {
                    'instance_id': unit.instance_id, 'from': old.name if old else None,
                    'to': unit.name, 'source': unit.source,
                    'last_known_name': unit.last_known_name,
                    'identity_status': unit.identity_status,
                    'confidence': unit.identity_confidence,
                })
            if unit.position is not None and (old is None or old.position != unit.position):
                self._event('unit_position_updated', state, {
                    'instance_id': unit.instance_id, 'from': old.position if old else None,
                    'to': unit.position, 'source': unit.source,
                    'confidence': unit.confidence,
                })
            if unit.identity_status == 'disputed' and (
                    old is None or old.identity_status != 'disputed'
                    or old.visual_conflict_name != unit.visual_conflict_name):
                self._event('identity_conflict_detected', state, asdict(unit))
            if old is not None and old.identity_status == 'disputed' and unit.identity_status != 'disputed':
                self._event('identity_conflict_resolved', state, asdict(unit))
            if (unit.transaction_id and unit.identity_source == 'visual'
                    and unit.name == unit.transaction_name
                    and (old is None or old.identity_source != 'visual')):
                self._event('identity_visual_confirmed_history', state, asdict(unit))
            if (unit.transaction_id and unit.identity_status == 'temporarily_unobserved'
                    and (old is None or old.identity_status != 'temporarily_unobserved')):
                self._event('identity_history_preserved', state, asdict(unit))
            if (old is not None and old.stable_name != unit.stable_name
                    and unit.stable_name is not None and unit.identity_source == 'visual'):
                self._event('identity_stable_name_revised', state, asdict(unit))
        signature = self._signature_for(state)
        if signature != self._signature:
            self._event('game_state_snapshot' if new_match else 'game_state_changed',
                        state, asdict(state))
        previous_conflicts = self.previous.conflicts if self.previous else ()
        if state.conflicts and state.conflicts != previous_conflicts:
            self._event('game_state_conflict', state, {'conflicts': state.conflicts})
        old_transactions = {
            tx.action_id: tx for tx in (
                (*self.previous.confirmed_actions, *self.previous.pending_transactions)
                if self.previous else ()
            )
        }
        for transaction in (*state.confirmed_actions, *state.pending_transactions):
            old_transaction = old_transactions.get(transaction.action_id)
            if (transaction.link_status == 'invalidated'
                    and (old_transaction is None or old_transaction.link_status != 'invalidated')):
                self._event('purchase_link_invalidated', state, asdict(transaction))
            self._transaction_event(transaction, state)
        message_signature = self._message_signature(state)
        if message_signature != self._last_logged_signature:
            logger.info('%s', self._render_state(state))
            self._last_logged_signature = message_signature
        self.previous = state
        self._signature = signature

    def observe(self, frame, *, phase=None, match_id=None, round_index=None, frame_id=None,
                board=None):
        if frame is None:
            return None
        frame_key = (match_id, frame_id)
        if (self.previous is not None and self.previous.match_id == match_id
                and frame_id is not None and self.previous.frame_id is not None
                and frame_id <= self.previous.frame_id):
            return self.previous
        if frame_id is not None and frame_key in self._seen_frames:
            return self.previous
        try:
            board = self.board_reader.read(frame) if board is None else board
            if phase is not None:
                board.phase = phase
            field = self.field_reader.read(frame, match_id, round_index, frame_id, phase)
            bench = self.bench_reader.read(frame, frame_id)
            state = self.tracker.observe(board, field, bench, match_id=match_id,
                                        round_index=round_index, frame_id=frame_id)
        except Exception as exc:
            error_type = type(exc).__name__
            if error_type != self._last_error_type:
                self.diagnostics.event(
                    'game_state_observation_error', match_id=match_id,
                    round_index=round_index, phase=phase, frame_id=frame_id,
                    source='GameStateObserver', data={'error_type': error_type},
                )
                logger.warning('[STATE] observation failed: %s', error_type)
                self._last_error_type = error_type
            self.mark_stale()
            return None
        self._last_error_type = None

        new_match = self.previous is None or state.match_id != self.previous.match_id
        if new_match:
            self._transaction_signatures.clear()
            self._last_logged_signature = None
        if new_match:
            self._seen_frames.clear()
        if frame_id is not None:
            self._seen_frames.add(frame_key)
        self._publish_state(state, new_match=new_match)
        return state

    def mark_stale(self):
        state = self.tracker.mark_stale()
        if state is None or (self.previous and self.previous.freshness == 'stale'):
            return state
        self._event('game_state_changed', state, asdict(state))
        logger.info('[STATE] last observation is stale')
        self.previous = state
        self._signature = self._signature_for(state)
        return state

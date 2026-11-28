"""Conservative, read-only reconciliation of the visible game state."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from core.action_verifier import ActionStatus


@dataclass(frozen=True)
class UnitPosition:
    kind: str
    index: int

    def as_tuple(self):
        return self.kind, self.index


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

    def __init__(self):
        self._match_id = None
        self._round_index = None
        self._sequence = 0
        self._units = {}
        self._positions = {}
        self._transactions = {}
        self._last_snapshot = None
        self._last_conflicts = ()
        self._snapshot = None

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
        self._last_snapshot = None
        self._last_conflicts = ()
        self._snapshot = None

    def record_transaction(self, result, *, name=None, cost=None):
        """Record one verifier result. Duplicate action IDs have no effect."""
        if result.action_id in self._transactions:
            return False
        status = result.status.value if isinstance(result.status, ActionStatus) else str(result.status)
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
        return True

    def _new_instance(self, candidate, observed_at):
        self._sequence += 1
        instance_id = f'{self._match_id or "unknown-match"}:unit-{self._sequence:03d}'
        unit = UnitInstance(
            instance_id=instance_id, name=candidate['name'], stars=candidate['stars'],
            position=candidate['position'], team=candidate['team'], source=candidate['source'],
            observed_at=observed_at, confidence=candidate['confidence'],
            last_known_position=candidate['position'],
            identity_status='known' if candidate['name'] is not None else 'unknown',
        )
        self._units[instance_id] = unit
        return unit

    def _candidates(self, field, bench):
        candidates = {}
        cell_by_index = {}
        bench_by_index = {}
        for cell in field.cells if field else ():
            position = ('field', cell.cell_index)
            cell_by_index[cell.cell_index] = cell
            if cell.occupancy == 'occupied' and cell.ownership != 'enemy':
                candidates[position] = {
                    'name': cell.unit_name, 'stars': cell.stars,
                    'team': 'own' if cell.ownership == 'own' else None,
                    'source': 'field_reader', 'confidence': float(cell.confidence),
                }
        for slot in bench.slots if bench else ():
            position = ('bench', slot.index)
            bench_by_index[slot.index] = slot
            if slot.occupancy == 'occupied':
                candidates[position] = {
                    'name': slot.unit_name, 'stars': slot.stars, 'team': 'own',
                    'source': 'bench_reader',
                    'confidence': float(slot.recognition_score or slot.occupancy_score or 0.0),
                }
        return candidates, cell_by_index, bench_by_index

    def _new_observation(self, instance_id, candidate, observed_at, prior=None):
        name, stars, team = candidate['name'], candidate['stars'], candidate['team']
        return UnitInstance(
            instance_id=instance_id, name=name, stars=stars,
            position=candidate['position'], team=team, source=candidate['source'],
            observed_at=observed_at, confidence=candidate['confidence'],
            presence='observed',
            last_known_position=candidate['position'],
            last_known_name=name if name is not None else (prior.name or prior.last_known_name if prior else None),
            last_known_stars=stars if stars is not None else (prior.stars or prior.last_known_stars if prior else None),
            identity_status='known' if name is not None else 'unknown',
        )

    def _update_deploy_units(self, candidates, field, bench, observed_at):
        conflicts = []
        previous_positions = dict(self._positions)
        assigned = {}
        next_positions = {}
        remaining = dict(candidates)

        # Keep identity stable while the same instance remains in the same slot.
        for position, candidate in tuple(remaining.items()):
            prior_id = previous_positions.get(position)
            prior = self._units.get(prior_id)
            if prior is None:
                continue
            if (prior.name and candidate['name'] and prior.name != candidate['name']) or (
                    prior.stars is not None and candidate['stars'] is not None
                    and prior.stars != candidate['stars']):
                conflicts.append(f'identity_conflict:{position[0]}:{position[1]}')
                self._units[prior_id] = replace(prior, position=None, presence='conflict')
                continue
            unit = self._new_observation(prior_id, {**candidate, 'position': position}, observed_at, prior)
            self._units[prior_id] = unit
            next_positions[position] = prior_id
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
                                         observed_at, self._units[instance_id])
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
            self._units[instance_id] = replace(unit, position=None, presence=presence,
                                               last_known_position=unit.position or unit.last_known_position)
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
        self._round_index = round_index
        phase = board.phase if board else None
        candidates, cell_by_index, bench_by_index = self._candidates(field, bench)
        if phase == 'deploy':
            assigned, conflicts = self._update_deploy_units(candidates, field, bench, observed_at)
            units = tuple(unit for unit in self._units.values() if unit.presence != 'missing')
            battle_units = ()
        else:
            assigned, conflicts = {}, []
            units = tuple(unit for unit in self._units.values() if unit.presence != 'missing')
            battle_units = self._battle_units(candidates, observed_at) if phase == 'battle' else ()

        field_cells = tuple(CellState(
            cell.cell_index, cell.cell_id, cell.occupancy,
            cell.ownership if cell.ownership in ('own', 'enemy') else None,
            assigned.get(('field', cell.cell_index)), cell.unit_name, cell.stars,
            cell.legacy_cell_id,
        ) for cell in field.cells) if field else ()
        bench_slots = tuple(BenchSlotState(
            slot.index, slot.occupancy, assigned.get(('bench', slot.index)),
            slot.unit_name, slot.stars,
        ) for slot in bench.slots) if bench else ()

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

        self._reconcile_transactions(candidates, units, observed_at, conflicts)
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
        readiness = self._readiness(units, field_cells, phase)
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
                                       if tx.status == 'pending' or tx.status == 'confirmed_unlinked'),
            freshness=freshness, incomplete=incomplete,
            conflicts=tuple(dict.fromkeys((*conflicts, *self._last_conflicts))),
            readiness=readiness, observed_at=observed_at, frame_id=frame_id,
        )
        self._snapshot = snapshot
        return snapshot

    def _reconcile_transactions(self, candidates, units, observed_at, conflicts):
        new_units = [unit for unit in units if unit.position and
                     (self._last_snapshot is None or unit.instance_id not in
                      {old.instance_id for old in self._last_snapshot.units})]
        for action_id, transaction in tuple(self._transactions.items()):
            if transaction.status != 'confirmed_unlinked':
                continue
            matches = [unit for unit in new_units if unit.name == transaction.name]
            pending_same_name = [item for item in self._transactions.values()
                                 if item.status == 'confirmed_unlinked' and item.name == transaction.name]
            if len(matches) == 1 and len(pending_same_name) == 1:
                unit = matches[0]
                self._transactions[action_id] = replace(
                    transaction, status='confirmed', position=unit.position,
                    instance_id=unit.instance_id)
                new_units.remove(unit)
            elif transaction.name and len(matches) > 1:
                conflicts.append(f'ambiguous_purchase_instance:{action_id}')
            elif self._last_snapshot is not None:
                old_count = sum(unit.name == transaction.name for unit in self._last_snapshot.units)
                new_count = sum(unit.name == transaction.name for unit in units)
                if old_count > new_count:
                    self._transactions[action_id] = replace(transaction, possible_merge=True)
                    conflicts.append(f'possible_merge_after_purchase:{action_id}')

    @staticmethod
    def _readiness(units, field_cells, phase):
        sale = tuple(unit.instance_id for unit in units
                     if unit.position is not None and unit.team == 'own'
                     and unit.presence == 'observed' and unit.identity_status == 'known')
        has_clear_destination = any(cell.occupancy == 'empty' for cell in field_cells)
        merge = []
        named = [unit for unit in units if unit.name and unit.stars is not None
                 and unit.position is not None and unit.team == 'own'
                 and unit.presence == 'observed']
        for index, first in enumerate(named):
            for second in named[index + 1:]:
                if first.name == second.name and first.stars == second.stars:
                    merge.append((first.instance_id, second.instance_id))
        return {'sale_candidates': sale,
                'move_candidates': sale if phase == 'deploy' and has_clear_destination else (),
                'merge_pairs': tuple(merge)}

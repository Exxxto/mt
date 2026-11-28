"""Conservative visual observations of the player's battlefield."""

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldCell:
    cell_id: str
    center: tuple[int, int]
    bounds: tuple[int, int, int, int]
    occupancy: str = 'unknown'
    ownership: str = 'unknown'
    unit_name: str | None = None
    stars: int | None = None
    method: str | None = None
    confidence: float = 0.0
    unknown_reason: str | None = None


@dataclass(frozen=True)
class FieldObservation:
    cells: list[FieldCell]
    occupied_count: int
    empty_count: int
    unknown_count: int
    duration_ms: float
    match_id: str | None = None
    round_index: int | None = None
    frame_id: int | None = None
    phase: str | None = None


class FieldReader:
    """Read cells in `camp` from measured 900x1600 grid positions."""

    def __init__(self, grid_path='grid_positions.json',
                 field_templates='templates/field', bench_templates='templates/bench'):
        self.cells = self._load_cells(grid_path)
        self.templates = []
        for method, directory in (('field_template', field_templates),
                                  ('bench_template', bench_templates)):
            for path in sorted(Path(directory).glob('*.png')):
                template = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if template is not None:
                    self.templates.append((path.stem.split('__', 1)[0], method, template))

    @staticmethod
    def _load_cells(path):
        try:
            rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError, TypeError):
            return []
        cells = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or not str(row.get('name', '')).startswith('camp['):
                continue
            rect = row.get('rect')
            if (not isinstance(rect, list) or len(rect) != 4
                    or any(not isinstance(n, int) for n in rect)):
                continue
            x0, y0, x1, y1 = rect
            if not (0 <= x0 < x1 <= 900 and 0 <= y0 < y1 <= 1600):
                continue
            cells.append((row['name'], ((x0 + x1) // 2, (y0 + y1) // 2), tuple(rect)))
        return cells

    def _unknown(self, reason, match_id, round_index, frame_id, phase, started):
        cells = [FieldCell(name, center, bounds, unknown_reason=reason)
                 for name, center, bounds in self.cells]
        return FieldObservation(cells, 0, 0, len(cells),
                               (time.perf_counter() - started) * 1000,
                               match_id, round_index, frame_id, phase)

    def _template_identity(self, frame, center):
        x, y = center
        region = frame[max(0, y - 16):min(1600, y + 104),
                       max(0, x - 70):min(900, x + 70)]
        field = []
        for name, method, template in self.templates:
            if method != 'field_template':
                continue
            h, w = template.shape[:2]
            if region.shape[0] < h or region.shape[1] < w:
                continue
            score = cv2.minMaxLoc(cv2.matchTemplate(region, template,
                                                      cv2.TM_CCOEFF_NORMED))[1]
            field.append((float(score), name))
        field.sort(reverse=True)
        if not field:
            return None, None, None
        score, name = field[0]
        runner_up = next((item[0] for item in field[1:] if item[1] != name), 0.0)
        if score >= 0.93 and score - runner_up >= 0.12:
            return name, 'field_template', score
        bench_score = 0.0
        for candidate, method, template in self.templates:
            if candidate != name or method != 'bench_template':
                continue
            h, w = template.shape[:2]
            if region.shape[0] >= h and region.shape[1] >= w:
                bench_score = max(bench_score, float(cv2.minMaxLoc(
                    cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))[1]))
        if score >= 0.84 and score - runner_up >= 0.10 and bench_score >= 0.84:
            return name, 'field_and_bench_templates', score
        return None, 'field_template', score

    @staticmethod
    def _grass_ratio(hsv, bounds, origin):
        x0, y0, x1, y1 = bounds
        ox, oy = origin
        interior = hsv[max(0, y0 + 24 - oy):min(hsv.shape[0], y1 - oy),
                       max(0, x0 + 8 - ox):min(hsv.shape[1], x1 - 8 - ox)]
        if not interior.size:
            return None
        grass = ((interior[:, :, 0] >= 25) & (interior[:, :, 0] <= 90)
                 & (interior[:, :, 1] >= 55) & (interior[:, :, 2] >= 35))
        return float(np.mean(grass))

    def read(self, frame, match_id=None, round_index=None, frame_id=None, phase=None):
        started = time.perf_counter()
        if not self.cells:
            return self._unknown('invalid_or_missing_geometry', match_id, round_index,
                                 frame_id, phase, started)
        valid = (isinstance(frame, np.ndarray) and frame.shape == (1600, 900, 3)
                 and frame.dtype == np.uint8)
        if not valid:
            return self._unknown('invalid_frame', match_id, round_index,
                                 frame_id, phase, started)

        states = {name: {'occupancy': 'unknown', 'ownership': 'unknown',
                         'unit_name': None, 'stars': None, 'method': None,
                         'confidence': 0.0, 'unknown_reason': 'no_clear_visual_evidence'}
                  for name, _, _ in self.cells}
        x0 = min(bounds[0] for _, _, bounds in self.cells)
        y0 = min(bounds[1] for _, _, bounds in self.cells)
        x1 = max(bounds[2] for _, _, bounds in self.cells)
        y1 = max(bounds[3] for _, _, bounds in self.cells)
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        colour_masks = (
            ('own', cv2.inRange(hsv, (85, 105, 75), (130, 255, 255))),
            ('enemy', cv2.bitwise_or(cv2.inRange(hsv, (0, 110, 65), (10, 255, 255)),
                                     cv2.inRange(hsv, (170, 110, 65), (180, 255, 255)))),
        )
        occupied = {}
        horizontal_bar = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3))
        for ownership, mask in colour_masks:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_bar)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                    np.ones((3, 3), dtype=np.uint8))
            count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
            for index in range(1, count):
                bx, by, width, height, area = stats[index]
                aspect = width / max(height, 1)
                if not (24 <= width <= 115 and 6 <= height <= 20
                        and aspect >= 2.4 and area >= 200):
                    continue
                anchor = (x0 + centroids[index][0], y0 + centroids[index][1] + 23)
                name, center, _ = min(self.cells,
                                      key=lambda cell: (cell[1][0] - anchor[0]) ** 2
                                      + (cell[1][1] - anchor[1]) ** 2)
                distance = ((center[0] - anchor[0]) ** 2 + (center[1] - anchor[1]) ** 2) ** 0.5
                if distance > 36:
                    continue
                score = min(0.99, 0.82 + min(aspect, 8) / 100)
                if name not in occupied or score > occupied[name][0]:
                    occupied[name] = (score, ownership)
                elif ownership != occupied[name][1]:
                    prior_score, _ = occupied[name]
                    occupied[name] = (max(score, prior_score), 'unknown')

        for name, center, bounds in self.cells:
            if name in occupied:
                confidence, ownership = occupied[name]
                if ownership == 'enemy' and phase == 'deploy':
                    states[name]['unknown_reason'] = 'red_bar_or_effect_during_deploy'
                    continue
                grass_ratio = self._grass_ratio(hsv, bounds, (x0, y0))
                if grass_ratio is None or grass_ratio >= 0.999:
                    states[name]['unknown_reason'] = 'health_bar_without_model_support'
                    continue
                unit_name, template_method, template_score = self._template_identity(frame, center)
                reasons = []
                if not unit_name:
                    reasons.append('identity_below_threshold' if template_score is not None
                                   else 'identity_templates_unavailable')
                if ownership == 'unknown':
                    reasons.append('ownership_unverified')
                states[name] = {
                    'occupancy': 'occupied', 'ownership': ownership,
                    'unit_name': unit_name, 'stars': None,
                    'method': template_method if unit_name else 'health_bar_geometry',
                    'confidence': confidence,
                    'unknown_reason': ';'.join(reasons) or None,
                }
                continue

            grass_ratio = self._grass_ratio(hsv, bounds, (x0, y0))
            if grass_ratio is not None:
                if grass_ratio >= 0.97:
                    states[name] = {'occupancy': 'empty', 'ownership': 'unknown',
                                    'unit_name': None, 'stars': None,
                                    'method': 'grass_background',
                                    'confidence': min(0.90, 0.72 + grass_ratio * 0.18),
                                    'unknown_reason': None}
                elif phase == 'battle':
                    states[name]['unknown_reason'] = 'battle_effects_or_overlap'

        # An identical rendered model can overlap multiple cell crops; report its
        # identity only once even though its health bar already anchors occupancy.
        named = [(name, data) for name, data in states.items() if data['unit_name']]
        for index, (name, data) in enumerate(named):
            for other_name, other in named[index + 1:]:
                if data['unit_name'] == other['unit_name']:
                    data['unit_name'] = None
                    data['unknown_reason'] = 'overlapping_identity_match'
                    other['unit_name'] = None
                    other['unknown_reason'] = 'overlapping_identity_match'

        cells = [FieldCell(name, center, bounds, **states[name])
                 for name, center, bounds in self.cells]
        return FieldObservation(cells,
                               sum(cell.occupancy == 'occupied' for cell in cells),
                               sum(cell.occupancy == 'empty' for cell in cells),
                               sum(cell.occupancy == 'unknown' for cell in cells),
                               (time.perf_counter() - started) * 1000,
                               match_id, round_index, frame_id, phase)


class FieldObserver:
    """Record visual observations without feeding them to game decisions."""

    def __init__(self, diagnostics, reader=None):
        self.diagnostics = diagnostics
        self.reader = reader or FieldReader()
        self.previous = None

    def observe(self, frame, phase=None, match_id=None, round_index=None, frame_id=None):
        if frame is None:
            return None
        if match_id is None:
            match_id = getattr(self.diagnostics, '_match_id', None)
        if round_index is None:
            round_index = getattr(self.diagnostics, '_round_index', None)
        try:
            result = self.reader.read(frame, match_id, round_index, frame_id, phase)
            cells = [asdict(cell) for cell in result.cells]
            changes = []
            if self.previous is not None:
                for old, new in zip(self.previous, cells):
                    for key in ('occupancy', 'ownership', 'unit_name', 'stars'):
                        if old[key] != new[key]:
                            changes.append({'cell_id': new['cell_id'], 'field': key,
                                            'from': old[key], 'to': new[key]})
            data = asdict(result)
            data.update({'changes': changes})
            self.diagnostics.event('field_observation', match_id=match_id,
                                   round_index=round_index, phase=phase, frame_id=frame_id,
                                   source='FieldObserver', data=data)
            if self.previous is None or changes:
                logger.info('[FIELD] occupied=%s empty=%s unknown=%s',
                            result.occupied_count, result.empty_count, result.unknown_count)
            self.previous = cells
            return result
        except Exception as exc:
            try:
                self.diagnostics.event('field_observation_error', match_id=match_id,
                                       round_index=round_index, phase=phase, frame_id=frame_id,
                                       source='FieldObserver',
                                       data={'error_type': type(exc).__name__})
            except Exception:
                pass
            logger.warning('[FIELD] diagnostics failed: %s', type(exc).__name__)
            return None

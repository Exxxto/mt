"""Conservative visual observations of the player's battlefield."""

from dataclasses import asdict, dataclass
import json
import logging
import math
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
    polygon: tuple[tuple[int, int], ...] = ()
    model_search_bounds: tuple[int, int, int, int] = ()
    health_bar_search_bounds: tuple[int, int, int, int] = ()
    health_bar_bounds: tuple[int, int, int, int] | None = None
    detected_model_bounds: tuple[int, int, int, int] | None = None
    ground_point: tuple[int, int] | None = None
    assignment_point: tuple[int, int] | None = None
    cell_index: int = -1
    legacy_cell_id: str | None = None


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
        self.geometry = self._load_geometry()
        self.half_boundary_y = self.geometry.get('half_boundary_y')
        self.cells = self._load_cells(grid_path, self.geometry)
        self.cell_indices = {cell['name']: cell['id'] for cell in self.geometry.get('cells', [])}
        self.legacy_cell_ids = {cell['name']: cell.get('legacy_cell_id')
                                for cell in self.geometry.get('cells', [])}
        self.polygons = self._cell_polygons(self.cells, self.geometry)
        # Legacy health-bar anchor lookup only; calibrated cell geometry lives
        # in field_geometry.json and never derives from these ROI centers.
        self.health_bar_reference_centers = {
            name: ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)
            for name, _, bounds in self.cells}
        self.templates = []
        for method, directory in (('field_template', field_templates),
                                  ('bench_template', bench_templates)):
            for path in sorted(Path(directory).glob('*.png')):
                template = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if template is not None:
                    self.templates.append((path.stem.split('__', 1)[0], method, template))

    @staticmethod
    def _cell_polygons(cells, geometry):
        names = {name for name, _, _ in cells}
        return {cell['name']: tuple(tuple(point) for point in cell['vertices'])
                for cell in geometry.get('cells', []) if cell['name'] in names}

    @staticmethod
    def _search_bounds(center, frame_shape, above, below, half_width):
        x, y = center
        height, width = frame_shape[:2]
        return (max(0, x - half_width), max(0, y - above),
                min(width, x + half_width), min(height, y + below))

    @staticmethod
    def _load_geometry():
        path = Path(__file__).resolve().parents[1] / 'config' / 'field_geometry.json'
        try:
            geometry = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError):
            return {}
        if not isinstance(geometry, dict):
            return {}
        if geometry.get('resolution') != [900, 1600]:
            return {}
        cells = geometry.get('cells')
        if (not isinstance(cells, list) or len(cells) != 20
                or geometry.get('cell_count') != 20):
            return {}
        valid = []
        names, legacy_names = set(), set()
        for index, cell in enumerate(cells):
            if (not isinstance(cell, dict) or cell.get('id') != index
                    or cell.get('row') != index // 5 or cell.get('column') != index % 5
                    or cell.get('name') != f'camp[{index // 5},{index % 5}]'):
                return {}
            legacy_name = cell.get('legacy_cell_id')
            if legacy_name is not None:
                if (not isinstance(legacy_name, str) or not legacy_name.startswith('camp[')
                        or legacy_name in legacy_names):
                    return {}
                legacy_names.add(legacy_name)
            center, vertices = cell.get('center'), cell.get('vertices')
            if (not isinstance(center, list) or len(center) != 2
                    or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                           for value in center)
                    or not isinstance(vertices, list) or len(vertices) != 6
                    or any(not isinstance(point, list) or len(point) != 2
                           or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                                  for value in point)
                           for point in vertices)):
                return {}
            if cell['name'] in names:
                return {}
            names.add(cell['name'])
            valid.append(cell)
        geometry['cells'] = valid
        return geometry

    @staticmethod
    def _load_cells(path, geometry):
        try:
            rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        except (OSError, ValueError, TypeError):
            rows = []
        legacy_rows = {row.get('name'): row for row in rows
                       if isinstance(row, dict) and isinstance(row.get('name'), str)}
        cells = []
        for cell in geometry.get('cells', []):
            name = cell['name']
            center = tuple(round(value) for value in cell['center'])
            row = legacy_rows.get(cell.get('legacy_cell_id'))
            rect = row.get('rect') if row else None
            if (not isinstance(rect, list) or len(rect) != 4
                    or any(not isinstance(n, int) for n in rect)):
                vertices = cell['vertices']
                rect = [math.floor(min(point[0] for point in vertices)),
                        math.floor(min(point[1] for point in vertices)),
                        math.ceil(max(point[0] for point in vertices)) + 1,
                        math.ceil(max(point[1] for point in vertices)) + 1]
            x0, y0, x1, y1 = rect
            if not (0 <= x0 < x1 <= 900 and 0 <= y0 < y1 <= 1600):
                vertices = cell['vertices']
                x0, y0 = math.floor(min(point[0] for point in vertices)), math.floor(min(point[1] for point in vertices))
                x1, y1 = math.ceil(max(point[0] for point in vertices)) + 1, math.ceil(max(point[1] for point in vertices)) + 1
                rect = [x0, y0, x1, y1]
            cells.append((name, center, tuple(rect)))
        return cells

    def _unknown(self, reason, match_id, round_index, frame_id, phase, started):
        cells = [FieldCell(name, center, bounds, unknown_reason=reason,
                           polygon=self.polygons.get(name, ()),
                           model_search_bounds=self._search_bounds(center, (1600, 900), 90, 60, 70),
                           health_bar_search_bounds=self._search_bounds(center, (1600, 900), 100, 10, 60),
                           cell_index=self.cell_indices.get(name, -1),
                           legacy_cell_id=self.legacy_cell_ids.get(name))
                 for name, center, bounds in self.cells]
        return FieldObservation(cells, 0, 0, len(cells),
                               (time.perf_counter() - started) * 1000,
                               match_id, round_index, frame_id, phase)

    def _template_identity(self, frame, center, bounds=None):
        x, y = center
        x0, y0, x1, y1 = bounds or self._search_bounds(center, frame.shape, 16, 104, 70)
        region = frame[y0:y1, x0:x1]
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
    def _grass_ratio(hsv, bounds, origin, polygon=None):
        x0, y0, x1, y1 = bounds
        if polygon:
            x0 = min(point[0] for point in polygon)
            y0 = min(point[1] for point in polygon)
            x1 = max(point[0] for point in polygon)
            y1 = max(point[1] for point in polygon)
        ox, oy = origin
        y_inset = 4 if polygon else 24
        ix0, iy0 = max(0, math.floor(x0 + 8 - ox)), max(0, math.floor(y0 + y_inset - oy))
        ix1, iy1 = min(hsv.shape[1], math.ceil(x1 - 8 - ox)), min(hsv.shape[0], math.ceil(y1 - oy))
        interior = hsv[iy0:iy1, ix0:ix1]
        if not interior.size:
            return None
        grass = ((interior[:, :, 0] >= 25) & (interior[:, :, 0] <= 90)
                 & (interior[:, :, 1] >= 55) & (interior[:, :, 2] >= 35))
        if polygon:
            local = np.asarray([(x - ox - ix0, y - oy - iy0) for x, y in polygon],
                               dtype=np.int32)
            mask = np.zeros(interior.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, local, 1)
            valid = mask.astype(bool)
            if not np.any(valid):
                return None
            return float(np.mean(grass[valid]))
        return float(np.mean(grass))

    def _cell_at_point(self, point):
        x, y = point
        distances = sorted(((center[0] - x) ** 2 + (center[1] - y) ** 2,
                            name, center, bounds)
                           for name, center, bounds in self.cells)
        if len(distances) > 1 and distances[0][0] == distances[1][0]:
            return None
        matches = []
        for name, center, bounds in self.cells:
            polygon = self.polygons.get(name)
            if polygon and cv2.pointPolygonTest(np.asarray(polygon, dtype=np.float32),
                                                (float(x), float(y)), False) > 0:
                matches.append((name, center, bounds))
        return matches[0] if len(matches) == 1 else None

    def _cell_for_health_bar(self, point):
        x, y = point
        if not self.health_bar_reference_centers:
            return None
        name, center = min(self.health_bar_reference_centers.items(),
                           key=lambda item: (item[1][0] - x) ** 2
                           + (item[1][1] - y) ** 2)
        if ((center[0] - x) ** 2 + (center[1] - y) ** 2) ** 0.5 > 36:
            return None
        return next((entry for entry in self.cells if entry[0] == name), None)

    @staticmethod
    def _model_ground_point(frame, bar_bounds):
        bx0, by0, bx1, by1 = bar_bounds
        center_x = (bx0 + bx1) // 2
        width = bx1 - bx0
        x0, x1 = max(0, center_x - max(60, width)), min(900, center_x + max(61, width))
        y0, y1 = min(1600, by1 + 2), min(1600, by1 + 150)
        if y1 <= y0 or x1 <= x0:
            return None, None
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (25, 55, 35), (90, 255, 255))
        foreground = cv2.bitwise_not(grass)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                      np.ones((3, 3), dtype=np.uint8))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE,
                                      np.ones((5, 5), dtype=np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, 8)
        candidates = []
        for index in range(1, count):
            x, y, w, h, area = map(int, stats[index])
            object_center_x = x0 + x + w / 2
            if (area >= 24 and h >= 4
                    and y0 + y >= by1 + 6
                    and abs(object_center_x - center_x) <= max(38, width * 0.65)):
                candidates.append((y0 + y, area, x0 + x, y0 + y,
                                   x0 + x + w, y0 + y + h))
        if not candidates:
            support = cv2.findNonZero(foreground)
            if support is None or len(support) < 24:
                return None, None
            sx, sy, sw, sh = cv2.boundingRect(support)
            if sh < 20 or sw > max(60, width * 1.8):
                return None, None
            return None, (x0 + sx, y0 + sy, x0 + sx + sw, y0 + sy + sh)
        _, _, mx0, my0, mx1, my1 = min(candidates)
        if mx1 - mx0 > max(60, width * 1.8):
            return None, (mx0, my0, mx1, my1)
        max_attached_y = my1 + 45
        for _, _, cx0, cy0, cx1, cy1 in candidates:
            if (cy0 <= max_attached_y and cy1 >= my0
                    and cx0 <= mx1 + 12 and cx1 >= mx0 - 12):
                mx0, my0, mx1, my1 = (min(mx0, cx0), min(my0, cy0),
                                      max(mx1, cx1), max(my1, cy1))
        return ((mx0 + mx1) // 2, my1), (mx0, my0, mx1, my1)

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
        x0 = math.floor(min(min(bounds[0], min(point[0] for point in self.polygons[name]))
                            for name, _, bounds in self.cells))
        y0 = math.floor(min(bounds[1] for _, _, bounds in self.cells))
        x1 = math.ceil(max(max(bounds[2], max(point[0] for point in self.polygons[name]))
                           for name, _, bounds in self.cells))
        y1 = math.ceil(max(max(bounds[3], max(point[1] for point in self.polygons[name]))
                           for name, _, bounds in self.cells))
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        bar_x0 = min(bounds[0] for _, _, bounds in self.cells)
        bar_y0 = min(bounds[1] for _, _, bounds in self.cells)
        bar_x1 = max(bounds[2] for _, _, bounds in self.cells)
        field_bottom = max(bounds[3] for _, _, bounds in self.cells)
        bar_y1 = min(frame.shape[0], field_bottom + 12)
        bar_hsv = cv2.cvtColor(frame[bar_y0:bar_y1, bar_x0:bar_x1], cv2.COLOR_BGR2HSV)
        occupied = {}
        unresolved = {}
        horizontal_bar = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3))
        for ownership in ('own', 'enemy'):
            mask = (cv2.inRange(bar_hsv, (85, 105, 75), (130, 255, 255))
                    if ownership == 'own' else
                    cv2.bitwise_or(cv2.inRange(bar_hsv, (0, 110, 65), (10, 255, 255)),
                                   cv2.inRange(bar_hsv, (170, 110, 65), (180, 255, 255))))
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
                anchor = (bar_x0 + centroids[index][0],
                          bar_y0 + centroids[index][1] + 23)
                cell = self._cell_for_health_bar(anchor)
                lower_edge_bar = bar_y0 + by >= field_bottom
                if cell is None and lower_edge_bar:
                    # Lower edge bars sit below their unit instead of above it.
                    lower_anchor = (anchor[0], anchor[1] - 46)
                    lower_cell = self._cell_for_health_bar(lower_anchor)
                    if (lower_cell is not None and lower_cell[0] == 'camp[3,0]'
                            and self._grass_ratio(bar_hsv, lower_cell[2],
                                                  (bar_x0, bar_y0),
                                                  self.polygons.get(lower_cell[0])) < 0.90):
                        anchor, cell = lower_anchor, lower_cell
                if cell is None:
                    continue
                name, center, bounds = cell
                bar_bounds = (bar_x0 + bx, bar_y0 + by,
                              bar_x0 + bx + width, bar_y0 + by + height)
                support_ratio = self._grass_ratio(bar_hsv, bounds, (bar_x0, bar_y0))
                if support_ratio is None or support_ratio >= 0.999:
                    unresolved[name] = ('health_bar_without_model_support', bar_bounds,
                                        None, None, anchor)
                    continue
                score = min(0.99, 0.82 + min(aspect, 8) / 100)
                if name not in occupied or score > occupied[name][0]:
                    occupied[name] = (score, ownership, bar_bounds, None, None, anchor)
                elif ownership != occupied[name][1]:
                    prior_score = occupied[name][0]
                    occupied[name] = (max(score, prior_score), 'unknown', bar_bounds,
                                      None, None, anchor)

        for name, center, bounds in self.cells:
            if name in unresolved:
                states[name]['unknown_reason'] = unresolved[name][0]
                continue
            if name in occupied:
                confidence, ownership, bar_bounds, model_bounds, ground_point, assignment_point = occupied[name]
                if ownership == 'enemy' and phase == 'deploy':
                    states[name]['unknown_reason'] = 'red_bar_or_effect_during_deploy'
                    continue
                model_bounds = self._search_bounds(center, frame.shape, 90, 60, 70)
                unit_name, template_method, template_score = self._template_identity(
                    frame, center, model_bounds)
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

            polygon = self.polygons.get(name)
            polygon_bounds = ((min(point[0] for point in polygon),
                               min(point[1] for point in polygon),
                               max(point[0] for point in polygon),
                               max(point[1] for point in polygon)) if polygon else bounds)
            grass_ratio = self._grass_ratio(hsv, polygon_bounds, (x0, y0), polygon)
            if grass_ratio is not None:
                if grass_ratio >= 0.995:
                    states[name] = {'occupancy': 'empty', 'ownership': 'unknown',
                                    'unit_name': None, 'stars': None,
                                    'method': 'grass_background',
                                    'confidence': min(0.90, 0.72 + grass_ratio * 0.18),
                                    'unknown_reason': None}
                elif phase == 'battle':
                    states[name]['unknown_reason'] = 'battle_effects_or_overlap'

        cells = [FieldCell(name, center, bounds, **states[name],
                           polygon=self.polygons.get(name, ()),
                           model_search_bounds=self._search_bounds(center, frame.shape, 90, 60, 70),
                           health_bar_search_bounds=self._search_bounds(center, frame.shape, 100, 10, 60),
                           health_bar_bounds=(occupied[name][2] if name in occupied else
                                              unresolved[name][1] if name in unresolved else None),
                           detected_model_bounds=(occupied[name][3] if name in occupied else
                                                  unresolved[name][2] if name in unresolved else None),
                           ground_point=(occupied[name][4] if name in occupied else
                                         unresolved[name][3] if name in unresolved else None),
                           assignment_point=(occupied[name][5] if name in occupied else
                                             unresolved[name][4] if name in unresolved else None),
                           cell_index=self.cell_indices.get(name, -1),
                           legacy_cell_id=self.legacy_cell_ids.get(name))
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

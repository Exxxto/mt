"""Render FieldReader evidence directly over a saved gameplay frame."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from core.field_reader import FieldReader


COLORS = {
    'occupied': (55, 190, 65),
    'empty': (140, 140, 140),
    'unknown': (0, 215, 255),
    'rejected': (35, 35, 230),
}


def render_field_diagnostic(frame, observation):
    """Return an annotated copy showing cells, bars, model regions and anchors."""
    result = frame.copy()
    for index, cell in enumerate(observation.cells):
        rejected = cell.unknown_reason and any(
            marker in cell.unknown_reason
            for marker in ('health_bar_without_model_support', 'ambiguous_ground_projection',
                           'red_bar_or_effect'))
        color = COLORS['rejected'] if rejected else COLORS[cell.occupancy]
        polygon = np.asarray(cell.polygon, dtype=np.int32)
        if len(polygon) >= 3:
            cv2.polylines(result, [polygon], True, color, 2, cv2.LINE_AA)
        cv2.circle(result, cell.center, 4, color, -1, cv2.LINE_AA)
        cv2.putText(result, str(index), (cell.center[0] + 5, cell.center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
        if cell.health_bar_bounds:
            x0, y0, x1, y1 = cell.health_bar_bounds
            cv2.rectangle(result, (x0, y0), (x1, y1), (255, 0, 255), 2)
        if cell.detected_model_bounds:
            x0, y0, x1, y1 = cell.detected_model_bounds
            cv2.rectangle(result, (x0, y0), (x1, y1), (255, 255, 0), 2)
        if cell.ground_point:
            cv2.drawMarker(result, tuple(map(int, cell.ground_point)), (0, 0, 255),
                           cv2.MARKER_CROSS, 14, 2)
        if cell.assignment_point:
            cv2.circle(result, tuple(map(int, cell.assignment_point)), 5, (0, 165, 255), -1)
        label = cell.unit_name or 'unknown'
        if cell.occupancy == 'empty':
            label = 'empty'
        cv2.putText(result, f'{index}: {label}', (cell.center[0] - 30, cell.center[1] + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, color, 1, cv2.LINE_AA)
    summary = (f'{observation.phase or "phase?"}  '
               f'occupied={observation.occupied_count} empty={observation.empty_count} '
               f'unknown={observation.unknown_count}')
    cv2.rectangle(result, (8, 8), (420, 37), (20, 20, 20), -1)
    cv2.putText(result, summary, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', nargs='+', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('debug_images/field_reader'))
    parser.add_argument('--phase', choices=('deploy', 'battle'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reader = FieldReader()
    for path in args.frames:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            parser.error(f'could not read frame: {path}')
        observation = reader.read(frame, phase=args.phase)
        output = render_field_diagnostic(frame, observation)
        destination = args.output_dir / f'{path.stem}_field.png'
        if not cv2.imwrite(str(destination), output):
            parser.error(f'could not write diagnostic image: {destination}')
        print(destination)


if __name__ == '__main__':
    main()

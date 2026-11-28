"""Render the calibrated camp-cell geometry over source screenshots."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from core.field_reader import FieldReader


def render_field_geometry(frame, reader=None):
    """Return a copy of ``frame`` with only fixed cell geometry annotated."""
    if not isinstance(frame, np.ndarray) or frame.shape != (1600, 900, 3):
        raise ValueError('expected a 900x1600 BGR frame')
    reader = reader or FieldReader()
    output = frame.copy()
    for index, (name, center, _) in enumerate(reader.cells):
        polygon = reader.polygons.get(name)
        if not polygon:
            continue
        points = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(output, [points], True, (255, 220, 40), 2, cv2.LINE_AA)
        cv2.circle(output, center, 4, (40, 30, 255), -1, cv2.LINE_AA)
        cv2.putText(output, str(index), (center[0] - 5, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(output, str(index), (center[0] - 5, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1,
                    cv2.LINE_AA)
    if reader.half_boundary_y is not None:
        cv2.line(output, (230, reader.half_boundary_y),
                 (716, reader.half_boundary_y), (50, 240, 255), 2, cv2.LINE_AA)
    return output


def render_files(inputs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = FieldReader()
    outputs = []
    for source in inputs:
        source = Path(source)
        frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (1600, 900, 3):
            raise ValueError(f'{source}: expected a readable 900x1600 image')
        target = output_dir / f'{source.stem}-geometry.png'
        if not cv2.imwrite(str(target), render_field_geometry(frame, reader)):
            raise OSError(f'could not write {target}')
        outputs.append(target)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', nargs='+', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('field-geometry'))
    args = parser.parse_args(argv)
    for output in render_files(args.frames, args.output_dir):
        print(output)


if __name__ == '__main__':
    main()

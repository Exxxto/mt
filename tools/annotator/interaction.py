"""Small, display-independent mouse gesture state used by the Tk canvas."""

from .data import normalize_bbox


class DragSelection:
    def __init__(self):
        self.start_point = None
        self.current_point = None

    @property
    def active(self):
        return self.start_point is not None

    def start(self, x: float, y: float) -> None:
        self.start_point = (x, y)
        self.current_point = (x, y)

    def update(self, x: float, y: float):
        if not self.active:
            return None
        self.current_point = (x, y)
        return self.start_point, self.current_point

    def finish(self, image_width: int, image_height: int, *, minimum_drag: float = 4.0):
        if not self.active:
            return None
        start, end = self.start_point, self.current_point
        self.start_point = self.current_point = None
        if max(abs(end[0] - start[0]), abs(end[1] - start[1])) < minimum_drag:
            return None
        bbox = normalize_bbox(*start, *end, image_width, image_height)
        return bbox if bbox[2] > bbox[0] and bbox[3] > bbox[1] else None

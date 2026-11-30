"""YOLO proposal conversion helpers; proposals stay outside saved records."""

from __future__ import annotations

from config.board_layout import BENCH_RECT
from .data import CATALOG, UNITS


def class_to_label(class_id: int) -> tuple[str, str]:
    for item in CATALOG:
        if class_id == item["troop_class_id"]:
            return item["id"], "troop"
        if class_id == item["card_class_id"]:
            return item["id"], "card"
    if class_id == 58:
        return "target_dummy", "target_dummy"
    raise ValueError(f"Unknown YOLO class id: {class_id}")


def box_from_crop(box, *, crop_y: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return float(x1), float(y1) + crop_y, float(x2), float(y2) + crop_y


def proposal_zone(class_id: int, box) -> str:
    _name, kind = class_to_label(class_id)
    if kind == "card":
        return "shop"
    if kind == "target_dummy":
        return "field"
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    x0, y0, x1, y1 = BENCH_RECT
    if x0 <= x <= x1 and y0 <= y <= y1:
        return "bench"
    return "field"


def _iou(first, second) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0


def remove_duplicates(proposals: list[dict], annotations: list[dict], *, threshold=0.65):
    return [proposal for proposal in proposals
            if not any(_iou(proposal["bbox"], annotation["bbox"]) >= threshold
                       for annotation in annotations)]


def update_proposal(proposal: dict, **changes) -> None:
    proposal.update({key: value for key, value in changes.items()
                     if key in {"unit", "zone", "bbox"}})


def accept_proposal(record: dict, proposal: dict) -> dict:
    from .data import add_annotation, new_annotation

    annotation = new_annotation(proposal["unit"], proposal["zone"], proposal["bbox"])
    add_annotation(record, annotation)
    return annotation

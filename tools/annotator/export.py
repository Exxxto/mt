"""Validated, match-grouped export to Ultralytics YOLO Detection."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from .data import CATALOG, FIELD_ONLY_UNITS, UNITS, validate_annotations


def class_mapping() -> dict[str, int]:
    mapping = {}
    for item in CATALOG:
        mapping[f"{item['id']}_troop"] = item["troop_class_id"]
        mapping[f"{item['id']}_card"] = item["card_class_id"]
    mapping["target_dummy"] = max(mapping.values()) + 1
    return mapping


def _group(record: dict) -> str:
    if not record.get("session_id") or not record.get("match_id"):
        raise ValueError(f"{record.get('image_id', '<image>')}: missing session_id or match_id")
    return f"{record['session_id']}/{record['match_id']}"


def assign_match_splits(records: list[dict], *, seed: int = 0,
                        locked_splits: dict[str, str] | None = None,
                        with_warnings: bool = False):
    groups = sorted({_group(record) for record in records if record.get("status") == "complete"})
    warnings = []
    locked_splits = locked_splits or {}
    if any(split not in {"train", "val", "test"} for split in locked_splits.values()):
        raise ValueError("Saved split manifest contains an invalid split")
    result = dict(locked_splits)
    new_groups = [group for group in groups if group not in result]
    if len(groups) < 3 and not result:
        warnings.append("Need at least 3 independent matches for train, val, and test; exporting available frames to train only.")
        result.update({group: "train" for group in groups})
        return (result, warnings) if with_warnings else result
    if result:
        rng = random.Random(seed)
        rng.shuffle(new_groups)
        missing_splits = [split for split in ("val", "test") if split not in result.values()]
        for group in new_groups:
            if missing_splits and len(groups) >= 3:
                result[group] = missing_splits.pop(0)
                continue
            total = len(result) + 1
            counts = Counter(result.values())
            target_ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
            split = max(target_ratios, key=lambda name: target_ratios[name] * total - counts[name])
            result[group] = split
        if len(groups) < 3 or not {"train", "val", "test"}.issubset(result.values()):
            warnings.append("Saved matches remain in their original splits, but at least 3 independent matches are needed for a complete train/val/test split.")
        return (result, warnings) if with_warnings else result
    rng = random.Random(seed)
    rng.shuffle(groups)
    val_count = max(1, round(len(groups) * 0.15))
    test_count = max(1, round(len(groups) * 0.15))
    train_count = len(groups) - val_count - test_count
    if train_count < 1:
        train_count, val_count, test_count = 1, 1, len(groups) - 2
    result = {}
    for index, group in enumerate(groups):
        result[group] = ("train" if index < train_count else
                         "val" if index < train_count + val_count else "test")
    return (result, warnings) if with_warnings else result


def _atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def export_dataset(records: list[dict], destination: str | Path, *, seed: int = 0,
                   locked_splits: dict[str, str] | None = None) -> dict:
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Export folder already exists: {destination}")
    complete = [row for row in records if row.get("status") == "complete"]
    if not complete:
        raise ValueError("No explicitly completed images to export")
    errors = validate_annotations(complete, check_images=True)
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))

    class_ids = class_mapping()
    splits, warnings = assign_match_splits(complete, seed=seed, locked_splits=locked_splits,
                                           with_warnings=True)
    hashes: dict[str, str] = {}
    groups_by_hash: dict[str, str] = {}
    prepared = []
    class_counts = {split: Counter() for split in ("train", "val", "test")}
    for record in complete:
        group = _group(record)
        image_path = Path(record["source_path"])
        raw = image_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        prior_group = groups_by_hash.get(digest)
        if prior_group and prior_group != group:
            raise ValueError(f"Exact duplicate images cross matches: {image_path} and another match")
        groups_by_hash[digest] = group
        hashes[record["image_id"]] = digest
        with Image.open(image_path) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"{record['image_id']}: stored dimensions do not match source image")
            image.load()
            crop_y = image.height // 2
            label_rows = []
            for annotation in record["annotations"]:
                x1, y1, x2, y2 = annotation["bbox"]
                if y1 < crop_y:
                    raise ValueError(f"{record['image_id']}: export crop would cut a labeled object")
                if annotation["unit"] in FIELD_ONLY_UNITS:
                    class_name = annotation["unit"]
                else:
                    class_suffix = "card" if annotation["zone"] == "shop" else "troop"
                    class_name = f"{annotation['unit']}_{class_suffix}"
                class_id = class_ids[class_name]
                export_width, export_height = image.width, image.height - crop_y
                cx = ((x1 + x2) / 2) / export_width
                cy = ((y1 + y2) / 2 - crop_y) / export_height
                width, height = (x2 - x1) / export_width, (y2 - y1) / export_height
                label_rows.append(f"{class_id} {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}")
                class_counts[splits[group]][class_name] += 1
            prepared.append({"record": record, "group": group, "split": splits[group],
                             "digest": digest, "crop_y": crop_y, "labels": label_rows,
                             "export_size": [image.width, image.height - crop_y]})

    for class_name in class_ids:
        if not any(counts[class_name] for counts in class_counts.values()):
            warnings.append(f"No examples for class {class_name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        for split in ("train", "val", "test"):
            (temporary / "images" / split).mkdir(parents=True)
            (temporary / "labels" / split).mkdir(parents=True)
        manifest_rows = []
        for item in prepared:
            record = item["record"]
            stem = record["image_id"]
            image_out = temporary / "images" / item["split"] / f"{stem}.png"
            label_out = temporary / "labels" / item["split"] / f"{stem}.txt"
            with Image.open(record["source_path"]) as image:
                image.crop((0, item["crop_y"], image.width, image.height)).save(image_out)
            _atomic_text(label_out, "\n".join(item["labels"]) + ("\n" if item["labels"] else ""))
            manifest_rows.append({"image_id": record["image_id"], "source_path": record["source_path"],
                                  "source_sha256": item["digest"], "session_id": record["session_id"],
                                  "match_id": record["match_id"], "frame_id": record["frame_id"],
                                  "split": item["split"], "export_image": f"images/{item['split']}/{stem}.png",
                                  "export_label": f"labels/{item['split']}/{stem}.txt",
                                  "source_size": [record["width"], record["height"]],
                                  "crop": [0, item["crop_y"], record["width"], record["height"]],
                                  "export_size": item["export_size"],
                                  "annotation_count": len(item["labels"])})
        names = [None] * len(class_ids)
        for item in CATALOG:
            names[item["troop_class_id"]] = f"{item['name']} Troop"
            names[item["card_class_id"]] = f"{item['name']} Card"
        names[class_ids["target_dummy"]] = UNITS["target_dummy"]
        yaml_lines = [f"path: {json.dumps(str(destination).replace(os.sep, '/'))}",
                      "train: images/train", "val: images/val", "test: images/test", "names:"]
        yaml_lines.extend(f"  {index}: {json.dumps(name)}" for index, name in enumerate(names))
        (temporary / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        manifest = {"schema_version": 1, "seed": seed, "class_mapping": class_ids,
                    "match_splits": splits, "split_warnings": warnings,
                    "split_ratios_requested": {"train": 0.7, "val": 0.15, "test": 0.15},
                    "transform": {"type": "bottom_half_crop", "crop_y_ratio": 0.5,
                                  "opponent_region_excluded": True},
                    "class_counts": {split: dict(counts) for split, counts in class_counts.items()},
                    "warnings": warnings, "images": manifest_rows}
        _atomic_text(temporary / "export_manifest.json",
                     json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, destination)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

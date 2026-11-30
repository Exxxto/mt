"""Source-image annotations and frame discovery for the manual annotator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from contextlib import contextmanager
import uuid
from pathlib import Path
from typing import Iterable

from PIL import Image


SCHEMA_VERSION = 1
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CATALOG_PATH = Path(__file__).with_name("catalog.json")
CATALOG = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
UNITS = {item["id"]: item["name"] for item in CATALOG}
UNITS["target_dummy"] = "Target Dummy (Мишень)"
FIELD_ONLY_UNITS = {"target_dummy"}


def image_to_canvas(x: float, y: float, *, origin_x: float, origin_y: float,
                    scale: float) -> tuple[float, float]:
    return origin_x + x * scale, origin_y + y * scale


def canvas_to_image(x: float, y: float, *, origin_x: float, origin_y: float,
                    scale: float) -> tuple[float, float]:
    if scale <= 0:
        raise ValueError("Scale must be positive")
    return (x - origin_x) / scale, (y - origin_y) / scale


def normalize_bbox(x1: float, y1: float, x2: float, y2: float,
                   image_width: int, image_height: int) -> tuple[float, float, float, float]:
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return (max(0.0, min(float(image_width), left)),
            max(0.0, min(float(image_height), top)),
            max(0.0, min(float(image_width), right)),
            max(0.0, min(float(image_height), bottom)))


def make_image_record(path: str | Path, width: int, height: int,
                      session_id: str | None = None, match_id: str | None = None,
                      frame_id: int | None = None) -> dict:
    source = str(Path(path).resolve())
    image_id = "image-" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]
    return {"schema_version": SCHEMA_VERSION, "image_id": image_id, "source_path": source,
            "width": int(width), "height": int(height), "session_id": session_id,
            "match_id": match_id, "frame_id": frame_id, "status": "unstarted",
            "negative_confirmed": False, "annotations": []}


def new_annotation(unit: str, zone: str, bbox: Iterable[float]) -> dict:
    return {"annotation_id": str(uuid.uuid4()), "unit": unit, "zone": zone,
            "bbox": list(bbox)}


def add_annotation(record: dict, annotation: dict) -> dict:
    annotation_id = annotation.get("annotation_id")
    if not annotation_id or any(row.get("annotation_id") == annotation_id
                                 for row in record.get("annotations", [])):
        raise ValueError("annotation_id must be unique")
    record.setdefault("annotations", []).append(annotation)
    record["status"] = "in_progress"
    record["negative_confirmed"] = False
    return annotation


def update_annotation(record: dict, annotation_id: str, **changes) -> dict:
    allowed = {"unit", "zone", "bbox"}
    if changes.keys() - allowed:
        raise ValueError("Only annotation fields may be changed")
    annotation = next((row for row in record.get("annotations", [])
                       if row.get("annotation_id") == annotation_id), None)
    if annotation is None:
        raise KeyError(annotation_id)
    annotation.update(changes)
    record["status"] = "in_progress"
    record["negative_confirmed"] = False
    return annotation


def delete_annotation(record: dict, annotation_id: str) -> bool:
    annotations = record.get("annotations", [])
    remaining = [row for row in annotations if row.get("annotation_id") != annotation_id]
    if len(remaining) == len(annotations):
        return False
    record["annotations"] = remaining
    record["status"] = "in_progress"
    record["negative_confirmed"] = False
    return True


@contextmanager
def _json_file_lock(path: Path):
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _atomic_json(path: Path, value: object, *, expected_hash=None, check_expected=False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _json_file_lock(path):
        current_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if check_expected and current_hash != expected_hash:
            raise RuntimeError("annotations.json изменён другой копией приложения; перезапустите аннотатор.")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                             prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(value, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists():
                backup_dir = path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                backup = backup_dir / f"{path.stem}-{time.time_ns()}{path.suffix}"
                while backup.exists():
                    backup = backup.with_name(f"{path.stem}-{time.time_ns()}{path.suffix}")
                shutil.copy2(path, backup)
            os.replace(temporary, path)
            saved_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return saved_hash


def save_annotations(path: str | Path, records: list[dict], *,
                     expected_hash=None, check_expected: bool = False) -> str:
    return _atomic_json(Path(path), {"schema_version": SCHEMA_VERSION, "images": records},
                        expected_hash=expected_hash, check_expected=check_expected)



def save_json(path: str | Path, value: object) -> str:
    return _atomic_json(Path(path), value)


def load_annotations(path: str | Path) -> list[dict]:
    return load_annotations_snapshot(path)[0]


def load_annotations_snapshot(path: str | Path) -> tuple[list[dict], str | None]:
    source = Path(path)
    if not source.exists():
        return [], None
    with _json_file_lock(source):
        raw = source.read_bytes()
    value = json.loads(raw.decode("utf-8"))
    if value.get("schema_version") != SCHEMA_VERSION or not isinstance(value.get("images"), list):
        raise ValueError(f"Unsupported annotations file: {source}")
    return value["images"], hashlib.sha256(raw).hexdigest()


def validate_annotations(records: list[dict], *, check_images: bool = False) -> list[str]:
    errors: list[str] = []
    image_ids: set[str] = set()
    annotation_ids: set[str] = set()
    for record in records:
        image_id = record.get("image_id", "<missing>")
        if image_id in image_ids:
            errors.append(f"{image_id}: duplicate image_id")
        image_ids.add(image_id)
        width, height = record.get("width", 0), record.get("height", 0)
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            errors.append(f"{image_id}: invalid image dimensions")
        if check_images:
            try:
                with Image.open(record["source_path"]) as image:
                    image.verify()
            except (KeyError, OSError, ValueError):
                errors.append(f"{image_id}: missing or corrupt image")
        if record.get("status") == "complete" and not record.get("annotations") \
                and not record.get("negative_confirmed"):
            errors.append(f"{image_id}: empty frame lacks negative confirmation")
        if record.get("status") in {"complete", "in_progress"} and not record.get("match_id"):
            errors.append(f"{image_id}: missing match_id")
        seen: set[tuple] = set()
        for annotation in record.get("annotations", []):
            annotation_id = annotation.get("annotation_id")
            if not annotation_id:
                errors.append(f"{image_id}: missing annotation_id")
            elif annotation_id in annotation_ids:
                errors.append(f"{image_id}: duplicate annotation_id")
            annotation_ids.add(annotation_id)
            box = annotation.get("bbox", [])
            if len(box) != 4 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and (isinstance(v, int) or math.isfinite(v)) for v in box):
                errors.append(f"{image_id}: invalid bounding box")
                continue
            x1, y1, x2, y2 = box
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
                errors.append(f"{image_id}: invalid or out-of-bounds bounding box")
            key = (annotation.get("unit"), annotation.get("zone"), *box)
            if key in seen:
                errors.append(f"{image_id}: duplicate annotation")
            seen.add(key)
            if annotation.get("unit") not in UNITS:
                errors.append(f"{image_id}: missing class {annotation.get('unit')}")
            if annotation.get("zone") not in {"field", "bench", "shop"}:
                errors.append(f"{image_id}: invalid zone")
            if annotation.get("unit") in FIELD_ONLY_UNITS and annotation.get("zone") != "field":
                errors.append(f"{image_id}: {annotation['unit']} must be on field")
            if annotation.get("stars") not in {None, 1, 2, 3, 4}:
                errors.append(f"{image_id}: invalid star count")
            if annotation.get("variant", "unknown") not in {"normal", "super", "unknown"}:
                errors.append(f"{image_id}: invalid variant")
    return errors


def _event_frames(events_path: Path, deploy_only: bool) -> list[dict]:
    session_dir = events_path.parent
    rows: list[dict] = []
    seen: set[str] = set()
    try:
        lines = events_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event_type") != "frame_seen" or (deploy_only and event.get("phase") != "deploy"):
            continue
        data = event.get("data") or {}
        relative = data.get("path")
        frame_id = event.get("frame_id")
        if not relative and isinstance(frame_id, int):
            relative = f"frames/{frame_id:06d}.png"
        if not relative:
            continue
        image_path = (session_dir / relative).resolve()
        key = str(image_path).casefold()
        if key in seen or not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        seen.add(key)
        rows.append({"path": image_path, "session_id": event.get("session_id") or session_dir.name,
                     "match_id": event.get("match_id"), "frame_id": frame_id})
    return rows


def discover_frames(root: str | Path, *, deploy_only: bool = True) -> list[dict]:
    root = Path(root).expanduser().resolve()
    if root.is_file() and root.suffix.lower() in IMAGE_EXTENSIONS:
        return [{"path": root, "session_id": root.parent.name, "match_id": None, "frame_id": None}]
    if not root.is_dir():
        return []
    event_files = sorted(root.rglob("events.jsonl"))
    if event_files:
        rows = [row for event_file in event_files for row in _event_frames(event_file, deploy_only)]
        if rows or deploy_only:
            return sorted(rows, key=lambda row: (row["session_id"], row["match_id"] or "",
                                                  row["frame_id"] or 0, str(row["path"])))
    if root.name == "manual_screenshots":
        return [{"path": path, "session_id": root.name,
                 "match_id": path.relative_to(root).parts[0], "frame_id": None}
                for path in sorted(root.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                and len(path.relative_to(root).parts) > 1]
    return [{"path": path, "session_id": root.name, "match_id": root.name,
             "frame_id": None} for path in sorted(root.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]


def select_diverse_frames(frames: list[dict], limit: int = 100, *, seed: int = 0) -> list[dict]:
    if limit <= 0 or not frames:
        return []
    groups: dict[tuple, list[dict]] = {}
    for frame in frames:
        key = (frame.get("session_id"), frame.get("match_id") or frame.get("image_id")
               or str(frame.get("path", "")))
        groups.setdefault(key, []).append(frame)
    rng = random.Random(seed)
    keys = sorted(groups, key=str)
    rng.shuffle(keys)
    for group in groups.values():
        group.sort(key=lambda frame: (frame.get("frame_id") is None,
                                      frame.get("frame_id") or 0, str(frame.get("path", ""))))
    quota, remainder = divmod(min(limit, len(frames)), len(keys))
    sampled: dict[tuple, list[dict]] = {}
    for index, key in enumerate(keys):
        count = quota + (index < remainder)
        group = groups[key]
        count = min(count, len(group))
        if count == len(group):
            sampled[key] = group
        else:
            positions = [round(i * (len(group) - 1) / max(1, count - 1)) for i in range(count)]
            sampled[key] = [group[position] for position in positions]
    result = []
    for round_index in range(max((len(group) for group in sampled.values()), default=0)):
        for key in keys:
            if round_index < len(sampled[key]):
                result.append(sampled[key][round_index])
                if len(result) == limit:
                    return result
    return result


def filtered_record_indices(records: list[dict], mode: str) -> list[int]:
    if mode == "Размеченные":
        return [index for index, row in enumerate(records) if row.get("status") == "complete"]
    if mode == "Все":
        return list(range(len(records)))
    return [index for index, row in enumerate(records) if row.get("status") != "complete"]


def annotation_counts(records: list[dict], zone: str) -> dict[str, int]:
    counts = dict.fromkeys(UNITS, 0)
    for record in records:
        for annotation in record.get("annotations", []):
            if annotation.get("zone") == zone and annotation.get("unit") in counts:
                counts[annotation["unit"]] += 1
    return counts


def default_workspace() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return base / "MergeTacticsAnnotator"

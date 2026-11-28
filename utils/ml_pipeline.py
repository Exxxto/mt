"""Local, resumable preparation and evaluation for experimental bench detection."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = Path(os.environ.get("MT_RECORDINGS_DIR", ROOT / "recordings"))
ARTIFACTS = Path(os.environ.get("MT_ARTIFACTS_DIR", ROOT / "ml_artifacts"))
HOLDOUT = ROOT / "tests" / "fixtures" / "bench_stage4_holdout.json"
ALGORITHM_VERSION = "bench-pseudo-v2"
NEAR_DUP_PHASH_DISTANCE = 1
FIXED_TEST_MATCHES = {
    "session-ee2e7d0d72b64813a96ff3cb739fe332/match-006",
    "session-ee2e7d0d72b64813a96ff3cb739fe332/match-009",
    "session-ee2e7d0d72b64813a96ff3cb739fe332/match-010",
    # Selected before visually labeling the latest session; held out as whole matches.
    "session-2729b69967cb467f8808bfbb69b31b06/match-015",
    "session-2729b69967cb467f8808bfbb69b31b06/match-019",
}


def load_config(path: Path | None = None) -> dict:
    config_path = Path(path) if path is not None else ROOT / "config" / "ml_pipeline.json"
    values = json.loads(config_path.read_text(encoding="utf-8"))
    required = {"model", "epochs", "imgsz", "batch", "device", "patience", "seed",
                "confidence", "label_score_threshold", "temporal_max_gap_frames",
                "near_duplicate_phash_distance", "max_improve_rounds",
                "min_train_objects", "min_validation_objects", "embedding_cache_dir",
                "embedding_min_similarity", "embedding_min_margin", "embedding_batch_size"}
    if set(values) != required:
        raise ValueError("ML config is missing required fields or has unknown fields")
    if (values["epochs"] < 1 or values["imgsz"] < 32 or values["batch"] < 1
            or values["device"] != "cuda:0"
            or not 0 < values["confidence"] < 1
            or not 0 < values["label_score_threshold"] <= 1
            or values["temporal_max_gap_frames"] < 1
            or not 0 <= values["embedding_min_similarity"] <= 1
            or not 0 <= values["embedding_min_margin"] <= 2
            or values["embedding_batch_size"] < 1):
        raise ValueError("ML config contains invalid training or label thresholds")
    return values


def save_config(path: Path) -> dict:
    values = load_config()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return values


def training_action(previous: dict | None, dataset_hash: str, epochs: int,
                    has_best: bool, has_last: bool) -> str:
    prior_fingerprint = (previous or {}).get("training_fingerprint",
                                            (previous or {}).get("dataset_sha256"))
    if previous and prior_fingerprint == dataset_hash \
            and previous.get("epochs_requested") == epochs and has_best:
        return "reuse"
    if previous and has_best:
        return "new_from_best"
    if has_last:
        return "resume"
    return "fresh"


def starting_weights_for_training(previous_best: str | None, fresh: bool = False) -> str | None:
    return None if fresh else previous_best


def should_train_for_data_gain(current: dict, previous: dict | None,
                               min_added: int = 25,
                               min_validation_per_class: int = 2) -> bool:
    """Train only on enough supported data, with validation coverage for every class."""
    classes = set(current.get("classes", []))
    validation = current.get("validation_class_counts", {})
    if (not classes or current.get("train_objects", 0) < load_config()["min_train_objects"]
            or any(validation.get(name, 0) < min_validation_per_class for name in classes)):
        return False
    if previous is None:
        return True
    previous_classes = set(previous.get("classes", []))
    previous_validation = previous.get("validation_class_counts", {})
    if previous_classes and any(previous_validation.get(name, 0) < min_validation_per_class
                                 for name in previous_classes):
        return True
    new_classes = classes - previous_classes
    added_examples = current.get("train_objects", 0) - previous.get("train_objects", 0)
    return bool(new_classes or added_examples >= min_added)


def identity_metrics(truths: list[str | None], predictions: list[str | None],
                     supported_classes: set[str] | None = None) -> dict:
    """Count identity matches, confusions, unknowns, and optional common-class performance."""
    if len(truths) != len(predictions):
        raise ValueError("truth and prediction counts must match")
    supported_classes = supported_classes or set()
    named = [(truth, pred) for truth, pred in zip(truths, predictions) if truth is not None]
    correct = sum(truth == pred for truth, pred in named)
    wrong = sum(pred is not None and truth != pred for truth, pred in named)
    missed = sum(pred is None for _, pred in named)
    false_unknown = sum(truth is None and pred is not None
                        for truth, pred in zip(truths, predictions))
    shared = [(truth, pred) for truth, pred in named if truth in supported_classes]
    predicted = sum(pred is not None for pred in predictions)
    precision = correct / max(1, predicted)
    recall = correct / max(1, len(named))
    shared_correct = sum(truth == pred for truth, pred in shared)
    shared_predictions = sum(pred in supported_classes for pred in predictions)
    shared_false_positive = sum(pred in supported_classes and truth != pred
                                 for truth, pred in zip(truths, predictions))
    shared_false_negative = sum(truth in supported_classes and pred != truth
                                 for truth, pred in zip(truths, predictions))
    shared_precision = shared_correct / max(1, shared_predictions)
    shared_recall = shared_correct / max(1, len(shared))
    return {"correct": correct, "wrong": wrong, "missed": missed,
            "named_truth": len(named), "predicted": predicted,
            "false_recognition_on_unknown_truth": false_unknown,
            "precision": precision, "recall": recall,
            "accuracy_all_named_truth": recall,
            "shared_class_truth_count": len(shared), "shared_class_correct": shared_correct,
            "shared_class_accuracy": shared_recall,
            "shared_class_predictions": shared_predictions,
            "shared_class_false_positive": shared_false_positive,
            "shared_class_false_negative": shared_false_negative,
            "shared_class_precision": shared_precision,
            "shared_class_recall": shared_recall,
            "shared_class_f1": 2 * shared_precision * shared_recall
            / max(1e-12, shared_precision + shared_recall)}


def field_research_candidate(metadata: dict, cell_name: str, prototype_class: str | None,
                             similarity: float, blue_pixels: int) -> dict:
    """Record field evidence as exploratory only; heuristics cannot assert identity or ownership."""
    return {**metadata, "field_cell": cell_name,
            "nearest_prototype_candidate": prototype_class,
            "prototype_similarity": similarity,
            "blue_healthbar_pixels": blue_pixels,
            "ownership_verified": False,
            "identity_label": None,
            "status": "exploratory_unknown"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_events(session_dir: Path) -> list[dict]:
    path = Path(session_dir) / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def discover_frames(session_dir: Path) -> list[dict]:
    """Join saved PNGs to their explicit frame events; omit non-game/unknown phases."""
    session_dir = Path(session_dir).resolve()
    metadata_path = session_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metadata = {}
    session_id = metadata.get("session_id") or session_dir.name.split("_session-")[-1]
    result = []
    for event in _read_events(session_dir):
        if event.get("event_type") != "frame_seen":
            continue
        data = event.get("data") or {}
        rel_path = data.get("path")
        if not isinstance(rel_path, str):
            continue
        path = (session_dir / rel_path).resolve()
        if session_dir not in path.parents or path.suffix.lower() != ".png" or not path.is_file():
            continue
        phase = event.get("phase")
        if phase not in {"deploy", "battle"}:
            continue
        match_id, frame_id = event.get("match_id"), event.get("frame_id")
        if not match_id or not isinstance(frame_id, int):
            continue
        result.append({
            "session_id": session_id,
            "session_dir": str(session_dir),
            "match_id": match_id,
            "frame_id": frame_id,
            "phase": phase,
            "reason": data.get("reason"),
            "path": str(path),
        })
    return sorted(result, key=lambda row: (row["match_id"], row["frame_id"]))


def _group_key(row: dict) -> str:
    return f"{row['session_id']}/{row['match_id']}"


def resolve_artifact_path(value: str | Path | None) -> Path | None:
    """Resolve paths saved by older checkouts against the current data roots."""
    if value is None:
        return None
    path = Path(value)
    if path.exists() or not path.is_absolute():
        return path
    normalized = str(value).replace("\\", "/")
    for marker, root in (("/ml_artifacts/", ARTIFACTS), ("/recordings/", RECORDINGS)):
        if marker in normalized:
            suffix = normalized.rsplit(marker, 1)[1]
            candidate = root / Path(suffix)
            if candidate.exists():
                return candidate
    project_marker = "/merge-tactics-bot/"
    if project_marker in normalized:
        candidate = ROOT / Path(normalized.rsplit(project_marker, 1)[1])
        if candidate.exists():
            return candidate
    return path


def supported_export_classes(counts: dict, min_train: int = 12,
                             min_validation: int = 2) -> list[str]:
    return sorted(name for name, splits in counts.items()
                  if splits.get("train", 0) >= min_train
                  and splits.get("validation", 0) >= min_validation)


def available_evaluation_weights() -> Path | None:
    summary = ARTIFACTS / "training.json"
    saved = None
    if summary.is_file():
        try:
            saved = json.loads(summary.read_text(encoding="utf-8")).get("best_weights")
        except (OSError, json.JSONDecodeError):
            pass
    candidate = resolve_artifact_path(saved or ARTIFACTS / "runs/bench-yolo26n/weights/best.pt")
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate if candidate.is_file() else None


def assign_splits(rows: list[dict], fixed_test_groups: set[str] | None = None,
                  seed: int | None = None, validation_percent: int = 15,
                  group_classes: dict[str, set[str]] | None = None) -> list[dict]:
    """Assign whole matches deterministically while covering shared classes in validation."""
    fixed_test_groups = fixed_test_groups or set()
    seed = load_config()["seed"] if seed is None else seed
    groups = sorted({_group_key(row) for row in rows})
    available = [group for group in groups if group not in fixed_test_groups]
    target = max(1, round(len(available) * validation_percent / 100)) if len(available) > 1 else 0
    class_groups = collections.defaultdict(set)
    for group, names in (group_classes or {}).items():
        if group in available:
            for name in names:
                class_groups[name].add(group)
    validation_groups = set()
    eligible_classes = {name for name, members in class_groups.items() if len(members) >= 2}
    while eligible_classes:
        candidates = [group for group in available if group not in validation_groups
                      and len(available) - len(validation_groups) > 1]
        if not candidates:
            break
        def score(group):
            uncovered = {name for name in eligible_classes
                         if group in class_groups[name]
                         and not (class_groups[name] & validation_groups)}
            # Prefer rare classes, then the seeded stable order.
            coverage = sum(1 / len(class_groups[name]) for name in uncovered)
            tie = hashlib.sha256(f"validation:{seed}:{group}".encode()).digest()
            return coverage, tie
        chosen = max(candidates, key=score)
        if score(chosen)[0] == 0:
            break
        validation_groups.add(chosen)
    while len(validation_groups) < target and len(validation_groups) < len(available) - 1:
        candidates = [group for group in available if group not in validation_groups]
        validation_groups.add(min(candidates, key=lambda group: hashlib.sha256(
            f"validation:{seed}:{group}".encode()).digest()))
    result = []
    for row in rows:
        group = _group_key(row)
        split = "test" if group in fixed_test_groups else (
            "validation" if group in validation_groups else "train")
        result.append({**row, "split": split})
    return result


def is_reliable_label(label: dict, width: int, height: int) -> bool:
    box = label.get("bbox")
    if not isinstance(box, list) or len(box) != 4:
        return False
    x1, y1, x2, y2 = box
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in box):
        return False
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return False
    evidence = set(label.get("evidence") or [])
    source = label.get("source")
    required_evidence = ({"confirmed_purchase", "single_stable_addition", "occupied_slot",
                          "template_identity", "template_embedding", "prototype_margin",
                          "same_identity_neighbor"} if source == "purchase_dino_temporal" else
                         {"occupied_slot", "template_embedding", "prototype_margin",
                          "same_identity_neighbor"} if source == "dino_template_temporal" else
                         {"occupied_slot", "same_identity_neighbor"})
    if source == "purchase_dino_temporal":
        ids = (label.get("frame_before"), label.get("frame_after"), label.get("frame_id"))
        if not label.get("action_id") or not all(isinstance(value, int) for value in ids) or not ids[0] < ids[1] < ids[2]:
            return False
    return (
        source in {"bench_reader", "dino_template_temporal", "purchase_dino_temporal"}
        and label.get("status") == "reliable_pseudo"
        and isinstance(label.get("class_name"), str)
        and label.get("score", 0) >= load_config()["label_score_threshold"]
        and required_evidence.issubset(evidence)
        and label.get("stars") is None
    )


def crosses_transaction_boundary(events: list[dict], match_id: str,
                                first_frame: int, last_frame: int) -> bool:
    lo, hi = sorted((first_frame, last_frame))
    for event in events:
        frame_id = event.get("frame_id")
        if not isinstance(frame_id, int) or not lo < frame_id <= hi:
            continue
        if event.get("match_id") != match_id:
            continue
        if any(word in event.get("event_type", "")
               for word in ("buy", "purchase", "merge", "sell")):
            return True
    return False


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def _phash(image) -> int:
    gray = cv2.cvtColor(cv2.resize(image, (32, 32)), cv2.COLOR_BGR2GRAY)
    dct = cv2.dct(gray.astype("float32"))[:8, :8]
    values = dct.flatten()[1:]
    median = float(__import__("numpy").median(values))
    bits = values > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def slot_crop(image, slot_index: int):
    if not 0 <= slot_index < 5:
        raise ValueError("slot index must be from 0 to 4")
    x0 = 160 + 94 * slot_index
    return image[1190:1360, x0:x0 + 94], (x0, 1190)


def summarize_coverage(labels: list[dict], provenance: list[dict], hashes: dict,
                       catalog: set[str]) -> dict:
    """Count distinct visual samples, excluding held-out matches and uncertain labels."""
    grouped = collections.defaultdict(list)
    for label in labels:
        if (label.get("split") not in {"train", "validation"}
                or _group_key(label) in FIXED_TEST_MATCHES
                or not is_reliable_label(label, 900, 1600)):
            continue
        key = (label["session_id"], label["match_id"], label["frame_id"], label["slot"])
        if key in hashes:
            grouped[key].append(label)
    samples = collections.defaultdict(list)
    matches = collections.defaultdict(set)
    local_hashes = collections.defaultdict(list)
    poses = collections.defaultdict(list)
    for key, candidates in sorted(grouped.items()):
        names = {row["class_name"] for row in candidates}
        if len(names) != 1:
            continue
        name = names.pop()
        value = hashes[key]
        local_key = (name, key[0], key[1], key[3])
        if any(_hamming(value, prior) <= 4 for prior in local_hashes[local_key]):
            continue
        local_hashes[local_key].append(value)
        samples[name].append(key)
        matches[name].add((key[0], key[1]))
        if not any(_hamming(value, prior) <= 4 for prior in poses[name]):
            poses[name].append(value)
    exported = collections.Counter((row.get("class_name"), row.get("split"))
                                   for row in provenance if row.get("objects") == 1
                                   and row.get("split") in {"train", "validation"})
    result = {}
    for name in sorted(catalog | set(samples)):
        train, validation = exported[name, "train"], exported[name, "validation"]
        result[name] = {"reliable_examples": len(samples[name]),
                        "independent_matches": len(matches[name]),
                        "pose_clusters": len(poses[name]),
                        "bench_examples": len(samples[name]), "field_examples": 0,
                        "known_stars": [], "train_examples": train,
                        "validation_examples": validation}
    underrepresented = [name for name, row in result.items()
                        if row["train_examples"] < 12 or row["validation_examples"] < 2
                        or row["independent_matches"] < 2]
    return {"classes": result, "underrepresented": underrepresented,
            "method": "distinct bench crop perceptual hashes; test matches excluded",
            "pose_clusters_are_visual_proxies": True}


def coverage() -> dict:
    labels = _load_jsonl(ARTIFACTS / "labels.jsonl")
    labels += _load_jsonl(ARTIFACTS / "embedding_labels.jsonl")
    labels += _load_jsonl(ARTIFACTS / "purchase_labels.jsonl")
    labels += _load_jsonl(ROOT / "tests" / "fixtures" / "bench_stage4_visual_labels.jsonl")
    field_labels = _load_jsonl(ARTIFACTS / "purchase_field_labels.jsonl")
    paths = {}
    if RECORDINGS.is_dir():
        for session in RECORDINGS.iterdir():
            if session.is_dir():
                for frame in discover_frames(session):
                    paths[(frame["session_id"], frame["match_id"], frame["frame_id"])] = frame["path"]
    hashes = {}
    last_frame_key, image = None, None
    for label in labels:
        if (label.get("split") not in {"train", "validation"}
                or not (is_reliable_label(label, 900, 1600)
                        or (label.get("status") == "visual_verified"
                            and label.get("source") == "codex_visual_review"))):
            continue
        frame_key = (label["session_id"], label["match_id"], label["frame_id"])
        if frame_key not in paths:
            continue
        if frame_key != last_frame_key:
            image = cv2.imread(paths[frame_key])
            last_frame_key = frame_key
        if image is None or image.shape[:2] != (1600, 900):
            continue
        crop, _ = slot_crop(image, label["slot"])
        hashes[(*frame_key, label["slot"])] = _phash(crop)
    catalog = {path.stem.split("__", 1)[0] for path in (ROOT / "templates/units").glob("*.png")}
    provenance = _load_jsonl(ARTIFACTS / "dataset" / "provenance.jsonl")
    result = summarize_coverage(labels, provenance, hashes, catalog)
    for label in field_labels:
        row = result["classes"].setdefault(label["class_name"], {
            "reliable_examples": 0, "independent_matches": 0, "pose_clusters": 0,
            "bench_examples": 0, "field_examples": 0, "known_stars": [],
            "train_examples": 0, "validation_examples": 0})
        row["field_examples"] += 1
    purchase_candidates = _load_jsonl(ARTIFACTS / "purchase_candidates.jsonl")
    result["field_candidates"] = sum(
        bool(row.get("location") and row["location"].get("location", "").startswith("field:"))
        for row in purchase_candidates)
    result["field_identity_labels"] = 0
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "coverage.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def summarize_pipeline_losses(manifest: list[dict], labels: list[dict],
                             fixed_test_groups: set[str] | None = None,
                             min_examples: int = 12, min_matches: int = 2,
                             export_skips: dict | None = None) -> dict:
    """Account for frame, label, class-support, and export filters without mixing holdouts."""
    fixed_test_groups = fixed_test_groups or set()
    joined = collections.Counter(row.get("split", "unknown") for row in manifest)
    selected = collections.Counter(row.get("split", "unknown") for row in manifest
                                   if row.get("selected"))
    selected_frame_keys = {(row.get("session_id"), row.get("match_id"), row.get("frame_id"))
                           for row in manifest if row.get("selected")}
    label_status = collections.defaultdict(collections.Counter)
    reliable_selected = collections.Counter()
    reliable_unselected = collections.Counter()
    reliable = collections.Counter()
    matches = collections.defaultdict(set)
    holdout_labels = 0
    for row in labels:
        split = row.get("split", "unknown")
        label_status[split][row.get("status", "unknown")] += 1
        if row.get("status") != "reliable_pseudo":
            continue
        group = f"{row.get('session_id')}/{row.get('match_id')}"
        frame_key = (row.get("session_id"), row.get("match_id"), row.get("frame_id"))
        is_selected = frame_key in selected_frame_keys
        (reliable_selected if is_selected else reliable_unselected)[split] += 1
        if split == "test" or group in fixed_test_groups:
            holdout_labels += 1
            continue
        if split == "train" and is_selected and row.get("class_name"):
            name = row["class_name"]
            reliable[name] += 1
            matches[name].add(group)
    eligible = sorted(name for name, count in reliable.items()
                      if count >= min_examples and len(matches[name]) >= min_matches)
    excluded = {name: count for name, count in sorted(reliable.items())
                if name not in eligible}
    return {
        "frames": {"joined": sum(joined.values()), "joined_by_split": dict(joined),
                   "selected": sum(selected.values()), "selected_by_split": dict(selected),
                   "deduplicated": sum(joined.values()) - sum(selected.values())},
        "labels": {"by_split_and_status": {split: dict(counts)
                                            for split, counts in sorted(label_status.items())},
                   "reliable_by_split": {split: counts.get("reliable_pseudo", 0)
                                         for split, counts in sorted(label_status.items())},
                   "reliable_selected_by_split": dict(sorted(reliable_selected.items())),
                   "reliable_unselected_by_split": dict(sorted(reliable_unselected.items())),
                   "reliable_train_by_class": dict(sorted(reliable.items())),
                   "reliable_train_by_class_match_count": {
                       name: len(matches[name]) for name in sorted(matches)}},
        "class_filter": {"min_examples": min_examples, "min_matches": min_matches,
                         "eligible": eligible, "excluded_train_labels": sum(excluded.values()),
                         "excluded_by_class": excluded},
        "historical_test_labels": holdout_labels,
        "export_skips": dict(sorted((export_skips or {}).items())),
    }


def promote_embedding_labels(candidates: list[dict], events_by_session: dict[str, list[dict]],
                             max_gap: int = 12,
                             fixed_test_groups: set[str] | None = None) -> list[dict]:
    """Keep only high-margin template matches confirmed in the same uninterrupted slot."""
    fixed_test_groups = fixed_test_groups or FIXED_TEST_MATCHES
    by_slot = collections.defaultdict(list)
    for row in candidates:
        if row.get("prototype_class"):
            by_slot[(row.get("session_id"), row.get("match_id"), row.get("slot"))].append(row)
    promoted = []
    for row in candidates:
        class_name = row.get("prototype_class")
        group = f"{row.get('session_id')}/{row.get('match_id')}"
        if (not class_name or row.get("split") not in {"train", "validation"}
                or group in fixed_test_groups or row.get("occupancy") != "occupied"
                or row.get("bench_status") == "reliable_pseudo"
                or row.get("prototype_score", 0) < load_config()["embedding_min_similarity"]
                or row.get("prototype_margin", 0) < load_config()["embedding_min_margin"]
                or not isinstance(row.get("bbox"), list) or len(row["bbox"]) != 4
                or (row.get("bench_class") and row["bench_class"] != class_name)):
            continue
        session_id, match_id, slot = row["session_id"], row["match_id"], row["slot"]
        events = events_by_session.get(session_id)
        if events is None:
            continue
        neighbor = next((other for other in by_slot[(session_id, match_id, slot)]
                         if other is not row and other.get("prototype_class") == class_name
                         and other["frame_id"] != row["frame_id"]
                         and abs(other["frame_id"] - row["frame_id"]) <= max_gap
                         and not crosses_transaction_boundary(
                             events, match_id, row["frame_id"], other["frame_id"])), None)
        if neighbor is None:
            continue
        promoted.append({
            "session_id": session_id, "match_id": match_id, "frame_id": row["frame_id"],
            "split": row["split"], "image": row["image"], "slot": slot,
            "bbox": row.get("bbox"), "class_name": class_name, "stars": None,
            "source": "dino_template_temporal", "status": "reliable_pseudo",
            "score": row["prototype_score"], "occupancy": "occupied",
            "evidence": ["occupied_slot", "template_embedding", "prototype_margin",
                         "same_identity_neighbor"],
            "algorithm_version": "dinov2-template-v1",
            "prototype_margin": row["prototype_margin"],
        })
    return promoted


def merge_embedding_labels(frames: list[dict], labels: list[dict],
                           fixed_test_groups: set[str] | None = None) -> list[dict]:
    """Apply verified DINO labels to eligible slots without touching tests or unknown slots."""
    fixed_test_groups = fixed_test_groups or FIXED_TEST_MATCHES
    by_slot = {(row["session_id"], row["match_id"], row["frame_id"], row["slot"]): row
               for row in labels if row.get("status") == "reliable_pseudo"}
    for frame in frames:
        group = _group_key(frame)
        if frame.get("split") not in {"train", "validation"} or group in fixed_test_groups:
            continue
        for slot in frame.get("slots", []):
            label = by_slot.get((frame["session_id"], frame["match_id"],
                                 frame["frame_id"], slot["slot"]))
            if (not label or slot.get("occupancy") != "occupied"
                    or slot.get("status") == "reliable_pseudo"
                    or (slot.get("class_name") and slot["class_name"] != label["class_name"])):
                continue
            slot.update({"class_name": label["class_name"], "status": "reliable_pseudo",
                         "source": label["source"], "score": label["score"],
                         "evidence": label["evidence"],
                         "algorithm_version": label["algorithm_version"]})
    return frames


def merge_visual_labels(frames: list[dict], labels: list[dict],
                        fixed_test_groups: set[str] | None = None) -> list[dict]:
    """Apply exact-object visual reviews after model-generated labels."""
    fixed_test_groups = fixed_test_groups or FIXED_TEST_MATCHES
    by_slot = {(row["session_id"], row["match_id"], row["frame_id"], row["slot"]): row
               for row in labels if row.get("status") == "visual_verified"
               and row.get("source") == "codex_visual_review"
               and row.get("occupancy") == "occupied"
               and row.get("class_name") and isinstance(row.get("bbox"), list)
               and len(row["bbox"]) == 4}
    for frame in frames:
        group = _group_key(frame)
        if frame.get("split") not in {"train", "validation"} or group in fixed_test_groups:
            continue
        for slot in frame.get("slots", []):
            label = by_slot.get((frame["session_id"], frame["match_id"],
                                 frame["frame_id"], slot["slot"]))
            if not label:
                continue
            slot.update({"occupancy": "occupied", "class_name": label["class_name"],
                         "bbox": label["bbox"], "status": "visual_verified",
                         "source": label["source"], "stars": label.get("stars"),
                         "evidence": label.get("evidence", ["visual_identity", "visual_bbox"]),
                         "algorithm_version": "codex-visual-review-v1"})
    return frames


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def audit() -> dict:
    sessions = []
    rows = []
    raw_images = 0
    all_matches = set()
    events_total = collections.Counter()
    for session in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
        metadata_path = session / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        events = _read_events(session)
        events_total.update(event.get("event_type", "unknown") for event in events)
        raw = list((session / "frames").glob("*.png")) if (session / "frames").is_dir() else []
        raw_images += len(raw)
        matches = sorted({event.get("match_id") for event in events if event.get("match_id")})
        all_matches.update((session.name, match) for match in matches)
        session_rows = discover_frames(session)
        rows.extend(session_rows)
        sessions.append({
            "session_id": metadata.get("session_id", session.name),
            "directory": session.name,
            "raw_pngs": len(raw),
            "joined_game_frames": len(session_rows),
            "matches": matches,
            "events": len(events),
            "errors": sum(event.get("event_type", "").endswith("error") for event in events),
        })
    phase_counts = collections.Counter(row["phase"] for row in rows)
    holdout = json.loads(HOLDOUT.read_text(encoding="utf-8")) if HOLDOUT.exists() else {"frames": []}
    stars = collections.Counter(slot.get("stars") for frame in holdout["frames"]
                                for slot in frame.get("slots", []) if slot.get("stars") is not None)
    classes = sorted(path.stem.split("__", 1)[0] for path in (ROOT / "templates/bench").glob("*.png"))
    result = {
        "algorithm_version": ALGORITHM_VERSION,
        "raw_pngs": raw_images,
        "joined_game_frames": len(rows),
        "deploy_frames": phase_counts["deploy"],
        "battle_frames": phase_counts["battle"],
        "matches": len(all_matches),
        "sessions": sessions,
        "bench_template_classes": sorted(set(classes)),
        "bench_template_class_count": len(set(classes)),
        "visually_labeled_holdout_frames": len(holdout.get("frames", [])),
        "visually_labeled_holdout_occupied_slots": sum(
            slot.get("occupancy") == "occupied" for frame in holdout.get("frames", [])
            for slot in frame.get("slots", [])),
        "visually_labeled_star_levels": sorted(stars),
        "star_labels_available": sum(stars.values()),
        "event_types": dict(events_total),
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    loss_labels = _load_jsonl(ARTIFACTS / "labels.jsonl")
    loss_labels.extend(_load_jsonl(ARTIFACTS / "embedding_labels.jsonl"))
    loss_report = summarize_pipeline_losses(
        _load_jsonl(ARTIFACTS / "manifest.jsonl"), loss_labels,
        FIXED_TEST_MATCHES,
        min_examples=load_config()["min_train_objects"],
        min_matches=2,
        export_skips=(json.loads((ARTIFACTS / "export.json").read_text(encoding="utf-8"))
                      .get("skipped_frames", {}) if (ARTIFACTS / "export.json").exists() else {}),
    )
    (ARTIFACTS / "pipeline_losses.json").write_text(
        json.dumps(loss_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def relocated_cache_entry(cache: dict, path: Path, size: int, mtime_ns: int) -> dict | None:
    """Reuse an unambiguous session/frame cache entry after moving a checkout."""
    suffix = tuple(part.casefold() for part in path.parts[-3:])
    matches = [value for key, value in cache.items()
               if tuple(part.casefold() for part in key.replace('\\', '/').split('/')[-3:]) == suffix]
    if len(matches) != 1:
        return None
    value = matches[0]
    return value if value.get("size") == size and value.get("mtime_ns") == mtime_ns else None


def prepare(seed: int | None = None) -> list[dict]:
    source_rows = []
    for session in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
        source_rows.extend(discover_frames(session))
    group_classes = collections.defaultdict(set)
    for filename in ("labels.jsonl", "embedding_labels.jsonl", "purchase_labels.jsonl"):
        for label in _load_jsonl(ARTIFACTS / filename):
            if label.get("status") == "reliable_pseudo" and label.get("class_name"):
                group_classes[_group_key(label)].add(label["class_name"])
    for label in _load_jsonl(ROOT / "tests" / "fixtures" / "bench_stage4_visual_labels.jsonl"):
        if label.get("class_name") and label.get("split") in {"train", "validation"}:
            group_classes[_group_key(label)].add(label["class_name"])
    for frame in _load_jsonl(ARTIFACTS / "frames_labeled.jsonl"):
        for slot in frame.get("slots", []):
            if slot.get("status") == "reliable_pseudo" and slot.get("class_name"):
                group_classes[_group_key(frame)].add(slot["class_name"])
    rows = assign_splits(source_rows, FIXED_TEST_MATCHES, seed=seed,
                         group_classes=group_classes)
    cache_path = ARTIFACTS / "prepare_cache.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        cache = {}
    hashes = {}
    exact_seen = set()
    phash_seen = []
    duplicate_exact = duplicate_near = 0
    for row in sorted(rows, key=lambda item: (item["split"] != "test", item["path"])):
        path = Path(row["path"])
        stat = path.stat()
        key = str(path)
        cached = cache.get(key) or relocated_cache_entry(cache, path, stat.st_size, stat.st_mtime_ns) or {}
        if cached.get("size") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
            digest, perceptual = cached["sha256"], int(cached["phash"])
        else:
            image = cv2.imread(key)
            if image is None:
                continue
            # Bench-only hashing avoids treating unrelated arena animation as diversity.
            digest = sha256_file(path)
            perceptual = _phash(image[1190:1360, 130:670])
        hashes[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                       "sha256": digest, "phash": str(perceptual)}
        row.update({"sha256": digest, "phash": str(perceptual), "selected": True})
        if digest in exact_seen:
            duplicate_exact += 1
            row["selected"] = False
            continue
        exact_seen.add(digest)
        if any(_hamming(perceptual, value) <= NEAR_DUP_PHASH_DISTANCE for value in phash_seen):
            duplicate_near += 1
            row["selected"] = False
        else:
            phash_seen.append(perceptual)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(hashes, separators=(",", ":")), encoding="utf-8")
    _write_jsonl(ARTIFACTS / "manifest.jsonl", rows)
    counts = collections.Counter(row["split"] for row in rows)
    selected = collections.Counter(row["split"] for row in rows if row["selected"])
    report = {"frames": len(rows), "selected": sum(selected.values()),
              "selected_by_split": dict(selected), "by_split": dict(counts),
              "exact_duplicates": duplicate_exact, "near_duplicates": duplicate_near,
              "fixed_test_matches": sorted(FIXED_TEST_MATCHES)}
    (ARTIFACTS / "prepare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return rows


def label() -> list[dict]:
    from core.bench_reader import BenchReader

    rows = _load_jsonl(ARTIFACTS / "manifest.jsonl")
    if not rows:
        rows = prepare()
    reader = BenchReader()
    cached_frames = {(item.get("session_id"), item.get("match_id"), item.get("frame_id"), item.get("sha256")): item
                     for item in _load_jsonl(ARTIFACTS / "frames_labeled.jsonl")
                     if item.get("algorithm_version") == ALGORITHM_VERSION and item.get("sha256")}
    raw = []
    event_cache = {}
    for row in rows:
        if row["phase"] != "deploy":
            continue
        event_cache.setdefault(row["session_id"], _read_events(Path(row["session_dir"])))
        cached = cached_frames.get((row["session_id"], row["match_id"], row["frame_id"], row.get("sha256")))
        if cached:
            raw.append({**cached, **row})
            continue
        image = cv2.imread(row["path"])
        if image is None:
            continue
        observation = reader.read(image, row["frame_id"])
        raw.append({**row, "algorithm_version": ALGORITHM_VERSION,
                    "image_width": image.shape[1], "image_height": image.shape[0],
                    "slots": [{
                        "slot": slot.index, "occupancy": slot.occupancy,
                        "class_name": slot.unit_name, "stars": None,
                        "recognition_score": slot.recognition_score,
                        "occupancy_score": slot.occupancy_score,
                        "bbox": ([slot.unit_box[0], slot.unit_box[1],
                                  slot.unit_box[0] + slot.unit_box[2],
                                  slot.unit_box[1] + slot.unit_box[3]]
                                 if slot.unit_box else None),
                    } for slot in observation.slots]})
    # A name is trusted only when the same slot/class recurs nearby and no buy/merge/sell intervenes.
    for item in raw:
        for slot in item["slots"]:
            name, score = slot["class_name"], slot["recognition_score"]
            if not name or score is None or score < 0.80 or slot["occupancy"] != "occupied":
                slot["status"], slot["evidence"] = "preliminary", ["occupied_slot"]
                continue
            neighbors = [other for other in raw if other is not item
                         and other["session_id"] == item["session_id"]
                         and other["match_id"] == item["match_id"]
                         and other["frame_id"] != item["frame_id"]
                         and abs(other["frame_id"] - item["frame_id"])
                         <= load_config()["temporal_max_gap_frames"]
                         and other["slots"][slot["slot"]]["class_name"] == name
                         and other["slots"][slot["slot"]]["recognition_score"] is not None
                         and other["slots"][slot["slot"]]["recognition_score"] >= 0.80]
            nearest = min(neighbors, key=lambda row: abs(row["frame_id"] - item["frame_id"])) if neighbors else None
            boundary = crosses_transaction_boundary(
                event_cache[item["session_id"]], item["match_id"],
                item["frame_id"], nearest["frame_id"]) if nearest else True
            if neighbors and not boundary:
                slot["status"] = "reliable_pseudo"
                slot["evidence"] = ["occupied_slot", "template_correlation", "same_identity_neighbor"]
            else:
                slot["status"] = "preliminary"
                slot["evidence"] = ["occupied_slot", "template_correlation"]
    # Evidence fields retain source and algorithm version for every candidate, including unknowns.
    labels = []
    for item in raw:
        for slot in item["slots"]:
            label_row = {
                "session_id": item["session_id"], "match_id": item["match_id"],
                "frame_id": item["frame_id"], "split": item["split"],
                "image": item["path"], "slot": slot["slot"], "bbox": slot["bbox"],
                "class_name": slot["class_name"], "stars": None,
                "source": "bench_reader", "status": slot["status"],
                "score": slot["recognition_score"], "occupancy": slot["occupancy"],
                "evidence": slot["evidence"], "algorithm_version": ALGORITHM_VERSION,
                "occupancy_score": slot["occupancy_score"],
            }
            labels.append(label_row)
    _write_jsonl(ARTIFACTS / "labels.jsonl", labels)
    _write_jsonl(ARTIFACTS / "frames_labeled.jsonl", raw)
    counts = collections.Counter(row["status"] for row in labels)
    class_counts = collections.Counter(row["class_name"] for row in labels
                                       if row["status"] == "reliable_pseudo")
    summary = {"labeled_frames": len(raw), "slot_candidates": len(labels),
               "status_counts": dict(counts), "reliable_by_class": dict(class_counts),
               "reliable_labels": sum(class_counts.values()), "verified_labels": 0,
               "stars_labeled": 0}
    (ARTIFACTS / "label.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return labels


def validate() -> dict:
    labels = _load_jsonl(ARTIFACTS / "labels.jsonl")
    embedding_labels = _load_jsonl(ARTIFACTS / "embedding_labels.jsonl")
    purchase_labels = _load_jsonl(ARTIFACTS / "purchase_labels.jsonl")
    labels.extend(embedding_labels)
    labels.extend(purchase_labels)
    frames = _load_jsonl(ARTIFACTS / "frames_labeled.jsonl")
    merge_embedding_labels(frames, embedding_labels)
    merge_embedding_labels(frames, purchase_labels)
    visual_labels = _load_jsonl(ROOT / "tests" / "fixtures" / "bench_stage4_visual_labels.jsonl")
    labels.extend(visual_labels)
    merge_visual_labels(frames, visual_labels)
    split_groups = collections.defaultdict(set)
    for row in frames:
        split_groups[_group_key(row)].add(row["split"])
    leaks = {key: sorted(value) for key, value in split_groups.items() if len(value) != 1}
    invalid = [row for row in labels if row["status"] == "reliable_pseudo"
               and not is_reliable_label(row, 900, 1600)]
    partial = sum(
        0 < sum(slot["occupancy"] == "occupied" for slot in row["slots"])
        and any(slot["occupancy"] == "unknown"
                or (slot["occupancy"] == "occupied" and slot["status"]
                    not in {"reliable_pseudo", "visual_verified"})
                for slot in row["slots"])
        for row in frames)
    result = {"valid": not leaks and not invalid, "match_split_leaks": leaks,
              "invalid_reliable_labels": len(invalid),
              "frames_rejected_for_partial_labels": partial,
              "valid_boxes": sum(is_reliable_label(row, 900, 1600) for row in labels)}
    (ARTIFACTS / "validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        raise RuntimeError("Dataset validation failed; refusing export/training")
    return result


def contact_sheets(page_size: int = 20) -> int:
    """Render local crops with candidate, source frame and pixel coordinates for visual QA."""
    if page_size < 1:
        raise ValueError("page_size must be positive")
    output = ARTIFACTS / "contact_sheets"
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("*.jpg"):
        old.unlink()
    grouped = collections.defaultdict(list)
    for row in _load_jsonl(ARTIFACTS / "labels.jsonl"):
        if row["status"] == "reliable_pseudo" and row.get("bbox"):
            grouped[row["class_name"]].append(row)
    tile_w, tile_h, caption_h, columns = 240, 210, 42, 5
    written = 0
    for name, items in sorted(grouped.items()):
        items.sort(key=lambda row: (row["split"], row["session_id"], row["frame_id"], row["slot"]))
        for page, start in enumerate(range(0, len(items), page_size), 1):
            page_items = items[start:start + page_size]
            rows = math.ceil(len(page_items) / columns)
            sheet = np.full((rows * (tile_h + caption_h), columns * tile_w, 3), 245, dtype=np.uint8)
            for index, item in enumerate(page_items):
                image = cv2.imread(item["image"])
                x1, y1, x2, y2 = map(int, item["bbox"])
                crop = image[max(0, y1 - 14):min(image.shape[0], y2 + 14),
                             max(0, x1 - 14):min(image.shape[1], x2 + 14)]
                if crop.size == 0:
                    continue
                scale = min(tile_w / crop.shape[1], tile_h / crop.shape[0])
                resized = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                                            max(1, int(crop.shape[0] * scale))))
                col, row = index % columns, index // columns
                left = col * tile_w + (tile_w - resized.shape[1]) // 2
                top = row * (tile_h + caption_h) + (tile_h - resized.shape[0]) // 2
                sheet[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
                caption = f"{item['split']} {item['match_id']} f{item['frame_id']} s{item['slot']}"
                cv2.putText(sheet, caption, (col * tile_w + 4, row * (tile_h + caption_h) + tile_h + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .38, (15, 15, 15), 1, cv2.LINE_AA)
                coord = f"xyxy={x1},{y1},{x2},{y2} score={item['score']:.2f}"
                cv2.putText(sheet, coord, (col * tile_w + 4, row * (tile_h + caption_h) + tile_h + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, .34, (15, 15, 15), 1, cv2.LINE_AA)
            path = output / f"{name}_{page:02d}.jpg"
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
            written += 1
    print(f"Wrote {written} contact sheets to {output}")
    return written


def export_dataset(min_examples: int = 12) -> dict:
    validate()
    frames = _load_jsonl(ARTIFACTS / "frames_labeled.jsonl")
    merge_embedding_labels(frames, _load_jsonl(ARTIFACTS / "embedding_labels.jsonl"))
    merge_embedding_labels(frames, _load_jsonl(ARTIFACTS / "purchase_labels.jsonl"))
    visual_labels = _load_jsonl(ROOT / "tests" / "fixtures" / "bench_stage4_visual_labels.jsonl")
    merge_visual_labels(frames, visual_labels)
    supported = collections.Counter()
    groups = collections.defaultdict(set)
    for frame in frames:
        if frame["split"] != "train" or not frame["selected"]:
            continue
        for slot in frame["slots"]:
            if slot["status"] in {"reliable_pseudo", "visual_verified"}:
                supported[slot["class_name"]] += 1
                groups[slot["class_name"]].add(_group_key(frame))
    classes = sorted(name for name, count in supported.items()
                     if count >= min_examples and len(groups[name]) >= 2)
    dataset = ARTIFACTS / "dataset"
    for split in ("train", "validation"):
        for folder in (dataset / "images" / split, dataset / "labels" / split):
            folder.mkdir(parents=True, exist_ok=True)
            for old_file in folder.iterdir():
                if old_file.is_file() and old_file.suffix.lower() in {".jpg", ".txt"}:
                    old_file.unlink()
    class_to_id = {name: index for index, name in enumerate(classes)}
    exported = collections.Counter()
    skipped = collections.Counter()
    rows_out = []
    crop_hashes = collections.defaultdict(list)
    for frame in frames:
        split = frame["split"]
        if split == "test":
            skipped["fixed_test_holdout_slots"] += len(frame["slots"])
            continue
        if split not in {"train", "validation"}:
            continue
        if not frame["selected"]:
            skipped["unselected_frame_slots"] += len(frame["slots"])
            continue
        image = cv2.imread(frame["path"])
        if image is None:
            skipped["missing_image"] += 1
            continue
        for slot in frame["slots"]:
            if slot["occupancy"] == "unknown":
                skipped["unknown_occupancy"] += 1
                continue
            is_positive = slot["occupancy"] == "occupied"
            if is_positive:
                if slot["status"] not in {"reliable_pseudo", "visual_verified"} or not slot["bbox"]:
                    skipped["unlabeled_occupied"] += 1
                    continue
                if slot["class_name"] not in class_to_id:
                    skipped["class_support_filtered_objects"] += 1
                    continue
            x0 = 160 + 94 * slot["slot"]
            x1 = x0 + 94
            # Never turn a neighboring unknown/partially visible unit into background.
            contaminated = False
            for other in frame["slots"]:
                if other["slot"] == slot["slot"]:
                    continue
                if (not is_positive and other["occupancy"] == "unknown"
                        and abs(other["slot"] - slot["slot"]) == 1):
                    contaminated = True
                    break
                if other["occupancy"] == "occupied" and other["bbox"]:
                    bx1, _, bx2, _ = other["bbox"]
                    if bx1 < x1 and bx2 > x0:
                        contaminated = True
                        break
                elif other["occupancy"] == "occupied" and abs(other["slot"] - slot["slot"]) == 1:
                    contaminated = True
                    break
            if contaminated:
                skipped["reliable_object_neighbor_conflicts" if is_positive
                        else "empty_slot_neighbor_conflicts"] += 1
                continue
            crop, _ = slot_crop(image, slot["slot"])
            identity = slot["class_name"] if is_positive else "empty"
            dedupe_key = (split, _group_key(frame), slot["slot"], identity)
            perceptual = _phash(crop)
            if any(_hamming(perceptual, prior) == 0 for prior in crop_hashes[dedupe_key]):
                skipped["duplicate_labeled_objects" if is_positive
                        else "duplicate_empty_slots"] += 1
                continue
            crop_hashes[dedupe_key].append(perceptual)
            stem = f"{frame['session_id']}_{frame['match_id']}_{frame['frame_id']:06d}_s{slot['slot']}"
            image_path = dataset / "images" / split / f"{stem}.jpg"
            label_path = dataset / "labels" / split / f"{stem}.txt"
            line = ""
            if is_positive:
                bx1, by1, bx2, by2 = slot["bbox"]
                if bx1 < x0 or bx2 > x1 or by1 < 1190 or by2 > 1360:
                    skipped["bbox_outside_slot_crop_objects"] += 1
                    continue
                cx, cy = ((bx1 + bx2) / 2 - x0) / 94, ((by1 + by2) / 2 - 1190) / 170
                width, height = (bx2 - bx1) / 94, (by2 - by1) / 170
                line = f"{class_to_id[slot['class_name']]} {cx:.7f} {cy:.7f} {width:.7f} {height:.7f}"
            cv2.imwrite(str(image_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            label_path.write_text(line, encoding="utf-8")
            exported[split] += 1
            rows_out.append({"image": str(image_path), "labels": str(label_path),
                             "source": frame["path"], "session_id": frame["session_id"],
                             "match_id": frame["match_id"], "frame_id": frame["frame_id"],
                             "slot": slot["slot"], "split": split,
                             "objects": 1 if line else 0,
                             "class_name": slot["class_name"] if line else None,
                             "label_source": slot.get("source", "bench_reader") if line else None,
                             "label_status": slot.get("status") if line else None})
    final_counts = collections.defaultdict(lambda: collections.Counter())
    final_groups = collections.defaultdict(set)
    for item in rows_out:
        if item["objects"]:
            final_counts[item["class_name"]][item["split"]] += 1
            if item["split"] == "train":
                final_groups[item["class_name"]].add(_group_key(item))
    final_classes = [name for name in supported_export_classes(final_counts, min_examples, 2)
                     if len(final_groups[name]) >= 2]
    if final_classes != classes:
        class_to_id = {name: index for index, name in enumerate(final_classes)}
        kept = []
        for item in rows_out:
            if item["objects"] and item["class_name"] not in class_to_id:
                Path(item["image"]).unlink(missing_ok=True)
                Path(item["labels"]).unlink(missing_ok=True)
                skipped["final_class_support_filtered_objects"] += 1
                exported[item["split"]] -= 1
                continue
            if item["objects"]:
                label_path = Path(item["labels"])
                values = label_path.read_text(encoding="utf-8").split()
                values[0] = str(class_to_id[item["class_name"]])
                label_path.write_text(" ".join(values), encoding="utf-8")
            kept.append(item)
        rows_out = kept
        classes = final_classes
    yaml = f"path: {dataset.as_posix()}\ntrain: images/train\nval: images/validation\nnames:\n"
    yaml += "".join(f"  {index}: {name}\n" for index, name in enumerate(classes))
    (dataset / "data.yaml").write_text(yaml, encoding="utf-8")
    _write_jsonl(dataset / "provenance.jsonl", rows_out)
    catalog = []
    for name in sorted(set(supported) | set(classes)):
        catalog.append({"id": name, "name": name.replace("_", " ").title(),
                        "bench_reference_count": sum(
                            path.stem.split("__", 1)[0] == name
                            for path in (ROOT / "templates/bench").glob("*.png")),
                        "reliable_train_examples": supported[name],
                        "train_match_count": len(groups[name]),
                        "supported_by_model": name in class_to_id,
                        "stars_supported": False, "field_supported": False})
    (ARTIFACTS / "class_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    train_class_counts = collections.Counter(
        row["class_name"] for row in rows_out if row["split"] == "train" and row["objects"])
    validation_class_counts = collections.Counter(
        row["class_name"] for row in rows_out if row["split"] == "validation" and row["objects"])
    empty_examples = collections.Counter(row["split"] for row in rows_out if not row["objects"])
    summary = {"classes": classes, "class_count": len(classes), "images": dict(exported),
               "train_objects": sum(row["objects"] for row in rows_out if row["split"] == "train"),
               "validation_objects": sum(row["objects"] for row in rows_out if row["split"] == "validation"),
               "train_class_counts": dict(train_class_counts),
               "validation_class_counts": dict(validation_class_counts),
               "class_support": {
                   name: {
                       "reliable_train_labels": supported[name],
                       "reliable_train_matches": len(groups[name]),
                       "final_train_objects": final_counts[name]["train"],
                       "final_validation_objects": final_counts[name]["validation"],
                       "supported": name in classes,
                       "reason": ("supported" if name in classes else "; ".join(
                           reason for failed, reason in (
                               (supported[name] < min_examples, "below_min_train_objects"),
                               (len(groups[name]) < 2, "below_min_train_matches"),
                               (final_counts[name]["train"] < min_examples,
                                "below_final_train_objects"),
                               (final_counts[name]["validation"] < 2,
                                "below_final_validation_objects")) if failed)
                           or "excluded_by_final_export_filters"),
                   } for name in sorted(set(supported) | set(final_counts))
               },
               "empty_slot_examples": dict(empty_examples),
               "skipped_frames": dict(skipped), "dataset": str(dataset)}
    (ARTIFACTS / "export.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _torch_gpu_smoke() -> tuple:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install the pinned packages in .venv-ml first") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to train on CPU")
    torch.cuda.reset_peak_memory_stats()
    values = torch.arange(1_000_000, dtype=torch.float32, device="cuda")
    result = (values * values).sum()
    torch.cuda.synchronize()
    if not torch.isfinite(result):
        raise RuntimeError("CUDA smoke computation returned a non-finite value")
    return torch, {"device": torch.cuda.get_device_name(0),
                   "capability": torch.cuda.get_device_capability(0),
                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                   "smoke_sum": float(result.item()),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated()}


def train(epochs: int | None = None, resume: bool = True, fresh: bool = False) -> dict:
    config = load_config()
    epochs = config["epochs"] if epochs is None else epochs
    export = json.loads((ARTIFACTS / "export.json").read_text(encoding="utf-8"))
    if (export["train_objects"] < config["min_train_objects"]
            or export["validation_objects"] < config["min_validation_objects"]
            or any(export.get("validation_class_counts", {}).get(name, 0) < 2
                   for name in export.get("classes", []))):
        raise RuntimeError("Too few isolated train/validation slot crops for a detector experiment")
    torch, gpu = _torch_gpu_smoke()
    try:
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install the pinned ML requirements in .venv-ml first") from exc
    provenance = ARTIFACTS / "dataset" / "provenance.jsonl"
    dataset_hash = sha256_file(provenance)
    summary_path = ARTIFACTS / "training_candidate.json"
    best_summary_path = ARTIFACTS / "training.json"
    pending_path = ARTIFACTS / "training_pending.json"
    previous = (json.loads(best_summary_path.read_text(encoding="utf-8"))
                if best_summary_path.exists() else None)
    prior_candidate = (json.loads(summary_path.read_text(encoding="utf-8"))
                       if summary_path.exists() else None)
    pending = json.loads(pending_path.read_text(encoding="utf-8")) if pending_path.exists() else None
    training_fingerprint = hashlib.sha256(
        (dataset_hash + json.dumps({**config, "epochs": epochs, "fresh": fresh}, sort_keys=True)).encode()
    ).hexdigest()
    prior_candidate_weights = resolve_artifact_path(
        prior_candidate.get("best_weights")) if prior_candidate else None
    if (prior_candidate
            and prior_candidate.get("training_fingerprint") == training_fingerprint
            and prior_candidate_weights and prior_candidate_weights.exists()):
        print("Training already completed for this dataset/configuration; reusing its candidate checkpoint.")
        return prior_candidate
    if pending and pending.get("training_fingerprint") == training_fingerprint and resume:
        version = pending["iteration"]
        run_name = pending["run_name"]
        run_dir = ARTIFACTS / "runs" / run_name
        last = run_dir / "weights" / "last.pt"
        can_resume = last.exists()
        starting_weights = (resolve_artifact_path(previous.get("best_weights"))
                            if previous and previous.get("best_weights") else None)
        starting_weights = starting_weights_for_training(starting_weights, fresh)
    else:
        prior_iteration = max((previous or {}).get("iteration", 0),
                              (prior_candidate or {}).get("iteration", 0))
        version = prior_iteration + 1
        run_name = "bench-yolo26n" if version == 1 else f"bench-yolo26n-v{version}"
        run_dir = ARTIFACTS / "runs" / run_name
        last = run_dir / "weights" / "last.pt"
        action = training_action(previous, training_fingerprint, epochs,
                                bool(previous and resolve_artifact_path(
                                    previous.get("best_weights"))
                                     and resolve_artifact_path(previous.get("best_weights")).exists()),
                                last.exists())
        if action == "reuse":
            print("Training already completed for this dataset/configuration; reusing its checkpoint.")
            return previous
        can_resume = action == "resume" and resume and last.exists()
        starting_weights = (resolve_artifact_path(previous.get("best_weights"))
                            if previous and previous.get("best_weights") else None)
        starting_weights = starting_weights_for_training(starting_weights, fresh)
        pending = {"iteration": version, "run_name": run_name,
                   "dataset_sha256": dataset_hash, "training_fingerprint": training_fingerprint,
                   "epochs_requested": epochs}
        pending_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
    model = YOLO(str(last) if can_resume else (starting_weights or "yolo26n.pt"))
    started = time.perf_counter()
    results = model.train(
        data=str(ARTIFACTS / "dataset" / "data.yaml"), epochs=epochs,
        imgsz=config["imgsz"], batch=config["batch"],
        device=config["device"].split(":", 1)[1], workers=0,
        patience=config["patience"], seed=config["seed"],
        amp=True, cache=False, fliplr=0.0, scale=0.10, translate=0.05,
        hsv_h=0.01, hsv_s=0.15, hsv_v=0.15, mosaic=0.0,
        project=str(ARTIFACTS / "runs"),
        name=run_name, exist_ok=True, resume=can_resume,
        plots=True, save=True, verbose=True,
    )
    summary = {"iteration": version, "model": "YOLO26n", "ultralytics": ultralytics.__version__,
               "epochs_requested": epochs, "elapsed_seconds": time.perf_counter() - started,
               "dataset_sha256": dataset_hash, "training_fingerprint": training_fingerprint,
               "gpu": gpu, "best_weights": str(run_dir / "weights" / "best.pt"),
               "last_weights": str(run_dir / "weights" / "last.pt"),
               "metrics": getattr(results, "results_dict", {})}
    history_path = ARTIFACTS / "training_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    history.append(summary)
    history_path.write_text(json.dumps(history, indent=2, default=str), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pending_path.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, default=str))
    return summary


def evaluate(model_path: Path | None = None, output_path: Path | None = None) -> dict:
    import torch
    from ultralytics import YOLO
    from core.bench_reader import BenchReader

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing the requested GPU evaluation")
    if model_path is None and (ARTIFACTS / "training.json").exists():
        model_path = json.loads((ARTIFACTS / "training.json").read_text(encoding="utf-8")).get("best_weights")
    model_path = resolve_artifact_path(model_path or ARTIFACTS / "runs/bench-yolo26n/weights/best.pt")
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    fixture = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    session_suffix = fixture["session_id"].removeprefix("session-")
    session = next(path for path in RECORDINGS.iterdir()
                   if path.name.endswith(f"session-{session_suffix}"))
    model = YOLO(str(model_path))
    bench = BenchReader()
    counts = {"tp": 0, "fp": 0, "fn": 0, "name_correct": 0,
              "name_wrong": 0, "name_missed": 0, "named_truth": 0}
    baseline = {"tp": 0, "fp": 0, "fn": 0, "name_correct": 0,
                "name_wrong": 0, "name_missed": 0, "named_truth": 0}
    class_names = [model.names[index] for index in range(len(model.names))]
    confusion = collections.Counter()
    per_class = collections.defaultdict(collections.Counter)
    timings = []
    identity_truths, yolo_identity_predictions, bench_identity_predictions = [], [], []
    warmup_frame = fixture["frames"][0]
    warmup_image = cv2.imread(str(session / "frames" / f"{warmup_frame['frame_id']:06d}.png"))
    warmup_crop, _ = slot_crop(warmup_image, 0)
    config = load_config()
    model.predict(warmup_crop, device=0, conf=config["confidence"],
                  imgsz=config["imgsz"], verbose=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for frame in fixture["frames"]:
        image_path = session / "frames" / f"{frame['frame_id']:06d}.png"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        observation = bench.read(image, frame["frame_id"])
        for index, truth in enumerate(frame["slots"]):
            crop, _ = slot_crop(image, index)
            start = time.perf_counter()
            config = load_config()
            prediction = model.predict(crop, device=0, conf=config["confidence"],
                                       imgsz=config["imgsz"], verbose=False)[0]
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            positive = truth["occupancy"] == "occupied"
            best = max(prediction.boxes, key=lambda box: float(box.conf[0]), default=None)
            pred = model.names[int(best.cls[0])] if best is not None else None
            counts["tp"] += positive and pred is not None
            counts["fp"] += not positive and pred is not None
            counts["fn"] += positive and pred is None
            if positive and truth.get("unit_name"):
                counts["named_truth"] += 1
                counts["name_correct"] += pred == truth["unit_name"]
                counts["name_wrong"] += pred is not None and pred != truth["unit_name"]
                counts["name_missed"] += pred is None
            true_name = truth.get("unit_name") if positive else None
            true_row = (true_name if true_name in class_names else
                        "out_of_scope" if true_name else
                        "unlabeled_truth" if positive else "empty")
            predicted_column = pred if pred in class_names else "missed"
            confusion[(true_row, predicted_column)] += 1
            for class_name in class_names:
                if positive and true_name == class_name:
                    if pred == class_name:
                        per_class[class_name]["tp"] += 1
                    else:
                        per_class[class_name]["fn"] += 1
                elif pred == class_name:
                    per_class[class_name]["fp"] += 1
            old = observation.slots[index]
            identity_truths.append(truth.get("unit_name") if positive else None)
            yolo_identity_predictions.append(pred)
            bench_identity_predictions.append(old.unit_name)
            old_positive = old.occupancy == "occupied"
            baseline["tp"] += positive and old_positive
            baseline["fp"] += not positive and old_positive
            baseline["fn"] += positive and not old_positive
            if positive and truth.get("unit_name"):
                baseline["named_truth"] += 1
                baseline["name_correct"] += old.unit_name == truth["unit_name"]
                baseline["name_wrong"] += old.unit_name is not None and old.unit_name != truth["unit_name"]
                baseline["name_missed"] += old.unit_name is None
    def metrics(values):
        precision = values["tp"] / max(1, values["tp"] + values["fp"])
        recall = values["tp"] / max(1, values["tp"] + values["fn"])
        return {**values, "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / max(1e-12, precision + recall),
                "name_accuracy_on_all_known_occupied":
                    values["name_correct"] / max(1, values["named_truth"])}
    report = {
        "holdout": fixture["session_id"], "holdout_matches": sorted({f["match_id"] for f in fixture["frames"]}),
        "frames": len(fixture["frames"]), "model": str(model_path),
        "yolo26n_slot_metrics": metrics(counts), "bench_reader_slot_metrics": metrics(baseline),
        "yolo26n_identity_metrics": identity_metrics(identity_truths, yolo_identity_predictions,
                                                       {"archer", "barbarian"}),
        "bench_reader_identity_metrics": identity_metrics(identity_truths, bench_identity_predictions,
                                                            {"archer", "barbarian"}),
        "shared_classes": ["archer", "barbarian"],
        "class_names": class_names,
        "confusion_matrix": {"rows_and_columns": class_names + ["missed", "out_of_scope", "unlabeled_truth", "empty"],
                             "counts": {f"{row}->{column}": count
                                        for (row, column), count in sorted(confusion.items())}},
        "per_class": {name: {
            **dict(values),
            "precision": values["tp"] / max(1, values["tp"] + values["fp"]),
            "recall": values["tp"] / max(1, values["tp"] + values["fn"]),
        } for name, values in per_class.items()},
        "mean_inference_ms": statistics.mean(timings),
        "p95_inference_ms": sorted(timings)[int((len(timings) - 1) * .95)],
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
        "mAP": None,
        "mAP_note": "No independent per-object test boxes exist; mAP is intentionally not reported.",
        "stars_accuracy": None, "stars_note": "No visually verified star labels are available.",
    }
    embedding_report = evaluate_embeddings()
    report["dino_prototype_identity_metrics"] = embedding_report["identity_metrics"]
    report["dino_prototype_per_class"] = embedding_report["per_class"]
    report["hybrid_benchreader_occupancy_metrics"] = metrics(baseline)
    report["hybrid_identity_metrics"] = embedding_report["identity_metrics"]
    report["dino_prototype_shared_class_metrics"] = embedding_report["identity_metrics"]["shared_class_accuracy"]
    report["hybrid_shared_classes"] = embedding_report["shared_classes"]
    report["dino_unknown_count"] = embedding_report["unknown_count"]
    report["dino_false_recognition_on_unknown_truth"] = \
        embedding_report["identity_metrics"]["false_recognition_on_unknown_truth"]
    report["dino_mean_inference_ms"] = embedding_report["mean_inference_ms"]
    report["dino_peak_vram_bytes"] = embedding_report["peak_vram_bytes"]
    report["dino_report"] = str(ARTIFACTS / "embedding_evaluation.json")
    (output_path or ARTIFACTS / "evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def evaluate_embeddings() -> dict:
    """Compare fixed-template DINO identity once on the existing research holdout."""
    import torch
    from core.bench_reader import BenchReader
    from utils.ml_embeddings import (benchmark_inference, cosine_margin_match,
                                     extract_embeddings, load_template_references,
                                     prototype_scores)

    fixture = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    session_suffix = fixture["session_id"].removeprefix("session-")
    session = next(path for path in RECORDINGS.iterdir()
                   if path.name.endswith(f"session-{session_suffix}"))
    config = load_config()
    cache_dir = Path(config["embedding_cache_dir"])
    refs, ref_classes, _ = load_template_references(
        [ROOT / "templates" / "bench", ROOT / "templates" / "field"], cache_dir)
    bench = BenchReader()
    rows, crops = [], []
    occupancy = collections.Counter()
    for frame in fixture["frames"]:
        image_path = session / "frames" / f"{frame['frame_id']:06d}.png"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        observation = bench.read(image, frame["frame_id"])
        for index, truth in enumerate(frame["slots"]):
            positive = truth["occupancy"] == "occupied"
            old_positive = observation.slots[index].occupancy == "occupied"
            occupancy["tp"] += positive and old_positive
            occupancy["fp"] += not positive and old_positive
            occupancy["fn"] += positive and not old_positive
            if not positive:
                continue
            crop = None
            box = observation.slots[index].unit_box
            if box:
                bx, by, bw, bh = map(int, box)
                margin = max(6, int(max(bw, bh) * 0.08))
                x1, y1 = max(0, bx - margin), max(0, by - margin)
                x2, y2 = min(image.shape[1], bx + bw + margin), min(image.shape[0], by + bh + margin)
                if x1 < x2 and y1 < y2:
                    crop = image[y1:y2, x1:x2]
            if crop is None:
                crop, _ = slot_crop(image, index)
            crops.append(crop)
            rows.append({"truth": truth.get("unit_name"), "bench_class": observation.slots[index].unit_name})
    started = time.perf_counter()
    vectors = extract_embeddings(crops, cache_dir, config["embedding_batch_size"])
    score_rows = prototype_scores(vectors, refs, ref_classes)
    predictions = [cosine_margin_match(score, config["embedding_min_similarity"],
                                       config["embedding_min_margin"])[0]
                   for score in score_rows]
    runtime = time.perf_counter() - started
    inference = benchmark_inference(crops[0], cache_dir)
    truths = [row["truth"] for row in rows]
    all_truths, all_predictions = [], []
    prediction_index = 0
    for frame in fixture["frames"]:
        for truth in frame["slots"]:
            if truth["occupancy"] == "occupied":
                all_truths.append(truth.get("unit_name"))
                all_predictions.append(predictions[prediction_index])
                prediction_index += 1
            else:
                all_truths.append(None)
                all_predictions.append(None)
    metrics_report = identity_metrics(all_truths, all_predictions, {"archer", "barbarian"})
    per_class = collections.defaultdict(collections.Counter)
    for truth, prediction in zip(truths, predictions):
        per_class[truth or "unlabeled_truth"][prediction or "unknown"] += 1
    precision = occupancy["tp"] / max(1, occupancy["tp"] + occupancy["fp"])
    recall = occupancy["tp"] / max(1, occupancy["tp"] + occupancy["fn"])
    report = {
        "benchmark": "historical research holdout; fixed similarity thresholds selected on development data",
        "holdout_matches": sorted({frame["match_id"] for frame in fixture["frames"]}),
        "frames": len(fixture["frames"]), "occupied_slots": len(rows),
        "occupancy_metrics_benchreader": {**dict(occupancy), "precision": precision,
                                          "recall": recall,
                                          "f1": 2 * precision * recall / max(1e-12, precision + recall)},
        "identity_metrics": metrics_report,
        "per_class": {name: dict(values) for name, values in sorted(per_class.items())},
        "shared_classes": ["archer", "barbarian"],
        "unknown_count": sum(pred is None for pred in predictions),
        "predicted_classes": sorted({pred for pred in predictions if pred}),
        "template_classes": sorted(set(ref_classes)), "template_class_count": len(set(ref_classes)),
        "runtime_seconds": runtime,
        "mean_inference_ms": inference["mean_ms"],
        "peak_vram_bytes": max(inference["peak_vram_bytes"],
                                int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0),
        "inference_device": inference["device"],
        "thresholds": {"minimum_similarity": config["embedding_min_similarity"],
                       "minimum_margin": config["embedding_min_margin"]},
        "stars_accuracy": None, "stars_note": "The fixture contains no verified star labels.",
    }
    (ARTIFACTS / "embedding_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def improve(max_rounds: int = 1) -> dict:
    if max_rounds < 0 or max_rounds > 1:
        raise ValueError("Self-training is capped at one conservative iteration")
    export_path = ARTIFACTS / "export.json"
    export = json.loads(export_path.read_text(encoding="utf-8")) if export_path.exists() else {}
    evaluation_path = ARTIFACTS / "evaluation.json"
    evaluation = (json.loads(evaluation_path.read_text(encoding="utf-8"))
                  if evaluation_path.exists() else {})
    yolo_metrics = evaluation.get("yolo26n_slot_metrics", {})
    baseline_metrics = evaluation.get("bench_reader_slot_metrics", {})
    did_not_beat_baseline = (
        evaluation and (
            yolo_metrics.get("f1", 0) < baseline_metrics.get("f1", 0)
            or yolo_metrics.get("name_accuracy_on_all_known_occupied", 0)
            < baseline_metrics.get("name_accuracy_on_all_known_occupied", 0)
        )
    )
    reason = ("The detector scored below BenchReader on the held-out match benchmark; "
              "no self-training round was promoted." if did_not_beat_baseline else
              "No additional training round: the labeled export is too small to support a safe self-training promotion.")
    result = {"iterations": 0, "added_examples": 0,
              "reason": reason,
              "heldout_comparison": {
                  "yolo_f1": yolo_metrics.get("f1"),
                  "bench_reader_f1": baseline_metrics.get("f1"),
                  "yolo_known_identity_accuracy": yolo_metrics.get("name_accuracy_on_all_known_occupied"),
                  "bench_reader_known_identity_accuracy": baseline_metrics.get("name_accuracy_on_all_known_occupied"),
              },
              "train_objects": export.get("train_objects", 0),
              "validation_objects": export.get("validation_objects", 0),
              "max_rounds": max_rounds}
    (ARTIFACTS / "improvement.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def observe(model_path: Path | None = None) -> int:
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing CPU inference")
    model_path = Path(model_path or ARTIFACTS / "runs/bench-yolo26n/weights/best.pt")
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    model = YOLO(str(model_path))
    records = []
    for row in _load_jsonl(ARTIFACTS / "manifest.jsonl"):
        image = cv2.imread(row["path"])
        if image is None:
            continue
        predictions = []
        for index in range(5):
            crop, (x0, y0) = slot_crop(image, index)
            config = load_config()
            result = model.predict(crop, device=0, conf=config["confidence"],
                                   imgsz=config["imgsz"], verbose=False)[0]
            for box in result.boxes:
                coords = [float(value) for value in box.xyxy[0].tolist()]
                coords = [coords[0] + x0, coords[1] + y0, coords[2] + x0, coords[3] + y0]
                predictions.append({"slot": index, "bbox": [round(value, 2) for value in coords],
                                    "class_name": model.names[int(box.cls[0])],
                                    "confidence": float(box.conf[0])})
        records.append({**{key: row[key] for key in ("session_id", "match_id", "frame_id", "phase")},
                        "predictions": predictions})
    _write_jsonl(ARTIFACTS / "observations.jsonl", records)
    print(f"Wrote {len(records)} offline observations to {ARTIFACTS / 'observations.jsonl'}")
    return len(records)


def embedding_research(max_clusters: int = 24, representatives_per_cluster: int = 12) -> dict:
    """Compare one DINOv2 encoder with existing templates on non-holdout bench crops."""
    import torch
    from utils.ml_embeddings import (benchmark_inference, cosine_margin_match, extract_embeddings,
                                     load_template_references, prototype_scores)

    if max_clusters < 1 or representatives_per_cluster < 1:
        raise ValueError("cluster and representative counts must be positive")
    config = load_config()
    cache_dir = Path(config["embedding_cache_dir"])
    frames = _load_jsonl(ARTIFACTS / "frames_labeled.jsonl")
    template_vectors, template_classes, template_paths = load_template_references(
        [ROOT / "templates" / "bench", ROOT / "templates" / "field"], cache_dir)
    candidates = []
    crops = []
    for frame in frames:
        if frame.get("split") not in {"train", "validation"} or not frame.get("selected"):
            continue
        if _group_key(frame) in FIXED_TEST_MATCHES:
            continue
        image = cv2.imread(frame["path"])
        if image is None:
            continue
        for slot in frame.get("slots", []):
            if slot.get("occupancy") != "occupied":
                continue
            crop, _ = slot_crop(image, int(slot["slot"]))
            box = slot.get("bbox")
            if isinstance(box, list) and len(box) == 4:
                bx1, by1, bx2, by2 = map(int, box)
                margin = max(6, int(max(bx2 - bx1, by2 - by1) * 0.08))
                x1, y1 = max(0, bx1 - margin), max(0, by1 - margin)
                x2, y2 = min(image.shape[1], bx2 + margin), min(image.shape[0], by2 + margin)
                if x1 < x2 and y1 < y2:
                    crop = image[y1:y2, x1:x2]
            candidates.append({
                "session_id": frame["session_id"], "match_id": frame["match_id"],
                "session_dir": frame["session_dir"],
                "frame_id": frame["frame_id"], "slot": slot["slot"],
                "split": frame["split"], "bench_class": slot.get("class_name"),
                "bench_status": slot.get("status"), "bench_score": slot.get("recognition_score"),
                "occupancy": slot["occupancy"], "image": frame["path"],
                "bbox": slot.get("bbox"),
            })
            crops.append(crop)
    if not crops:
        raise RuntimeError("No selected occupied non-holdout slot crops are available")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    crop_vectors = extract_embeddings(crops, cache_dir, config["embedding_batch_size"])
    template_scores = prototype_scores(template_vectors, template_vectors, template_classes)
    scores = prototype_scores(crop_vectors, template_vectors, template_classes)
    elapsed = time.perf_counter() - started
    inference = benchmark_inference(crops[0], cache_dir)
    for row, score in zip(candidates, scores):
        name, best_score, margin = cosine_margin_match(
            score, config["embedding_min_similarity"], config["embedding_min_margin"])
        row.update({"prototype_class": name, "prototype_score": best_score,
                    "prototype_margin": margin,
                    "top_classes": sorted(score.items(), key=lambda item: item[1], reverse=True)[:3]})
    _write_jsonl(ARTIFACTS / "embedding_candidates.jsonl", candidates)
    event_cache = {}
    for row in candidates:
        event_cache.setdefault(row["session_id"], _read_events(Path(row["session_dir"])))
    promoted = promote_embedding_labels(
        candidates, event_cache, load_config()["temporal_max_gap_frames"])
    _write_jsonl(ARTIFACTS / "embedding_labels.jsonl", promoted)

    # This comparison uses only the match-level development validation split.
    validation = [row for row in candidates
                  if row["split"] == "validation" and row["bench_status"] == "reliable_pseudo"
                  and row.get("bench_class")]
    correct = sum(row["prototype_class"] == row["bench_class"] for row in validation)
    recognized = sum(row["prototype_class"] is not None for row in validation)
    confusions = collections.Counter(
        f"{row['bench_class']}->{row['prototype_class'] or 'unknown'}" for row in validation)

    # K-means groups visual neighbors without giving those clusters identities.
    cluster_count = min(max_clusters, len(candidates))
    if cluster_count > 1:
        cv2.setRNGSeed(config["seed"])
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
        _, assignments, centers = cv2.kmeans(
            crop_vectors.astype(np.float32), cluster_count, None, criteria, 3,
            cv2.KMEANS_PP_CENTERS)
        cluster_ids = assignments.reshape(-1)
    else:
        centers = crop_vectors.astype(np.float32)
        cluster_ids = np.zeros(len(candidates), dtype=np.int32)
    cluster_dir = ARTIFACTS / "embedding_clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    for old in cluster_dir.glob("cluster_*.jpg"):
        old.unlink()
    cluster_report = []
    for cluster_id in range(cluster_count):
        indices = np.flatnonzero(cluster_ids == cluster_id).tolist()
        if not indices:
            continue
        center = centers[cluster_id]
        remaining = set(indices)
        representatives = [min(indices, key=lambda i: float(np.linalg.norm(crop_vectors[i] - center)))]
        remaining.remove(representatives[0])
        while remaining and len(representatives) < representatives_per_cluster:
            chosen = max(remaining, key=lambda i: min(
                float(np.linalg.norm(crop_vectors[i] - crop_vectors[prior]))
                for prior in representatives))
            representatives.append(chosen)
            remaining.remove(chosen)
        tile_w, tile_h, caption_h, columns = 220, 180, 58, 4
        rows_count = math.ceil(len(representatives) / columns)
        sheet = np.full((rows_count * (tile_h + caption_h), columns * tile_w, 3),
                        245, dtype=np.uint8)
        member_predictions = collections.Counter()
        for position, index in enumerate(representatives):
            row = candidates[index]
            member_predictions[row["prototype_class"] or "unknown"] += 1
            resized = cv2.resize(crops[index], (tile_w, tile_h))
            col, y = position % columns, position // columns
            left, top = col * tile_w, y * (tile_h + caption_h)
            sheet[top:top + tile_h, left:left + tile_w] = resized
            lines = [f"{row['match_id']} f{row['frame_id']} s{row['slot']} {row['split']}",
                     f"reader={row['bench_class'] or 'unknown'}",
                     f"proto={row['prototype_class'] or 'unknown'} "
                     f"{row['prototype_score']:.2f}/{row['prototype_margin']:.2f}"]
            for line_index, caption in enumerate(lines):
                cv2.putText(sheet, caption, (left + 3, top + tile_h + 16 + line_index * 17),
                            cv2.FONT_HERSHEY_SIMPLEX, .36, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.imwrite(str(cluster_dir / f"cluster_{cluster_id:02d}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        purity = max(member_predictions.values()) / len(representatives)
        cluster_report.append({"cluster": cluster_id, "members": len(indices),
                               "representative_count": len(representatives),
                               "candidate_class_counts": dict(member_predictions),
                               "representative_purity": purity,
                               "name_assigned": None})
    report = {
        "encoder": "DINOv2 ViT-S/14", "encoder_parameters_millions": 21,
        "encoder_license": "Apache-2.0",
        "templates": {"count": len(template_paths), "classes": sorted(set(template_classes)),
                      "class_count": len(set(template_classes)), "sources": template_paths},
        "candidate_count": len(candidates), "validation_reliable_labels": len(validation),
        "temporally_verified_embedding_labels": len(promoted),
        "verified_embedding_labels_by_class": dict(collections.Counter(
            row["class_name"] for row in promoted)),
        "embedding_input": "BenchReader object box with 8% margin; fixed slot crop fallback",
        "validation_proxy": {"correct": correct, "recognized": recognized,
                             "coverage": recognized / max(1, len(validation)),
                             "accuracy_all": correct / max(1, len(validation)),
                             "accuracy_when_recognized": correct / max(1, recognized),
                             "unknown": len(validation) - recognized,
                             "confusion": dict(confusions)},
        "thresholds": {"minimum_similarity": config["embedding_min_similarity"],
                       "minimum_margin": config["embedding_min_margin"]},
        "runtime_seconds": elapsed,
        "warm_cache_ms_per_candidate": elapsed * 1000 / len(candidates),
        "single_crop_inference_ms": inference["mean_ms"],
        "peak_vram_bytes": inference["peak_vram_bytes"],
        "inference_device": inference["device"],
        "feature_cache": str(cache_dir / "dinov2_vits14_features.npz"),
        "candidate_file": str(ARTIFACTS / "embedding_candidates.jsonl"),
        "cluster_contact_sheets": str(cluster_dir), "clusters": cluster_report,
        "identities_assigned_to_clusters": False,
        "star_labels": 0,
        "warning": "Validation truth is conservative BenchReader temporal agreement, not manual ground truth.",
    }
    (ARTIFACTS / "embedding_research.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "templates"},
                     indent=2, ensure_ascii=False))
    return report


def field_research() -> dict:
    """Collect unverified own-healthbar field crops as a separate exploratory set."""
    from utils.ml_embeddings import (cosine_margin_match, extract_embeddings,
                                     load_template_references, prototype_scores)

    config = load_config()
    cache_dir = Path(config["embedding_cache_dir"])
    manifest = _load_jsonl(ARTIFACTS / "manifest.jsonl")
    grid = json.loads((ROOT / "grid_positions.json").read_text(encoding="utf-8"))
    cells = [cell for cell in grid if cell["name"].startswith("camp[")]
    rows, crops = [], []
    for frame in manifest:
        if (frame.get("phase") != "deploy" or not frame.get("selected")
                or frame.get("split") not in {"train", "validation"}
                or _group_key(frame) in FIXED_TEST_MATCHES):
            continue
        image = cv2.imread(frame["path"])
        if image is None:
            continue
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        for cell in cells:
            x0, y0, x1, y1 = cell["rect"]
            roi = image[y0:y1, x0:x1]
            band = hsv[y0:min(y0 + 24, hsv.shape[0]), x0:x1]
            blue = cv2.inRange(band, (95, 140, 160), (110, 255, 255))
            blue_pixels = int(cv2.countNonZero(blue))
            if blue_pixels < 18:
                continue
            rows.append({"session_id": frame["session_id"], "match_id": frame["match_id"],
                         "frame_id": frame["frame_id"], "split": frame["split"],
                         "image": frame["path"], "cell_rect": cell["rect"],
                         "field_cell": cell["name"],
                         "blue_healthbar_pixels": blue_pixels})
            crops.append(roi)
    if not crops:
        _write_jsonl(ARTIFACTS / "field_candidates.jsonl", [])
        report = {"dataset": str(ARTIFACTS / "field_candidates.jsonl"),
                  "candidate_crops": 0, "source_frames": 0, "field_cells": len(cells),
                  "template_classes": [], "template_class_count": 0,
                  "prototype_candidate_counts": {},
                  "similarity_threshold": config["embedding_min_similarity"],
                  "contact_sheet": None, "identity_labels": 0,
                  "ownership_verified": 0, "training_examples": 0,
                  "limitation": "No own-healthbar-like cells were found in selected non-holdout deployment frames."}
        (ARTIFACTS / "field_research.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    refs, ref_classes, _ = load_template_references([ROOT / "templates" / "field"], cache_dir)
    vectors = extract_embeddings(crops, cache_dir, config["embedding_batch_size"])
    all_scores = prototype_scores(vectors, refs, ref_classes)
    for row, scores in zip(rows, all_scores):
        top_class, top_score = max(scores.items(), key=lambda item: item[1])
        candidate_class, best_score, margin = cosine_margin_match(
            scores, config["embedding_min_similarity"], config["embedding_min_margin"])
        row.update(field_research_candidate(
            {key: row[key] for key in ("session_id", "match_id", "frame_id", "split", "image")},
            row["field_cell"], candidate_class, best_score,
            row["blue_healthbar_pixels"]))
        row.update({"nearest_template": top_class, "nearest_template_similarity": top_score,
                    "prototype_margin": margin, "identity_label": None,
                    "ownership_verified": False, "status": "exploratory_unknown"})
    _write_jsonl(ARTIFACTS / "field_candidates.jsonl", rows)
    output = ARTIFACTS / "field_research"
    output.mkdir(parents=True, exist_ok=True)
    ordered = sorted(range(len(rows)), key=lambda index: rows[index]["nearest_template_similarity"],
                     reverse=True)[:60]
    columns, tile_w, tile_h, caption_h = 6, 160, 130, 44
    sheet = np.full((math.ceil(len(ordered) / columns) * (tile_h + caption_h),
                     columns * tile_w, 3), 245, dtype=np.uint8)
    for position, index in enumerate(ordered):
        crop, row = crops[index], rows[index]
        resized = cv2.resize(crop, (tile_w, tile_h))
        col, line = position % columns, position // columns
        left, top = col * tile_w, line * (tile_h + caption_h)
        sheet[top:top + tile_h, left:left + tile_w] = resized
        caption = f"{row['match_id']} f{row['frame_id']} {row['nearest_template']}"
        cv2.putText(sheet, caption, (left + 2, top + tile_h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, .30, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"score={row['nearest_template_similarity']:.2f} unverified",
                    (left + 2, top + tile_h + 31), cv2.FONT_HERSHEY_SIMPLEX, .29,
                    (15, 15, 15), 1, cv2.LINE_AA)
    sheet_path = output / "field_candidates_top60.jpg"
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    events = [event for session in RECORDINGS.iterdir() if session.is_dir()
              for event in _read_events(session)]
    confirmed_purchases = sum(
        event.get("event_type") == "action_verification_result"
        and (event.get("data") or {}).get("action_type") == "purchase"
        and (event.get("data") or {}).get("status") == "CONFIRMED"
        for event in events)
    report = {"dataset": str(ARTIFACTS / "field_candidates.jsonl"),
              "candidate_crops": len(rows), "source_frames": len({row["image"] for row in rows}),
              "field_cells": len(cells), "template_classes": sorted(set(ref_classes)),
              "template_class_count": len(set(ref_classes)),
              "prototype_candidate_counts": dict(collections.Counter(
                  row["nearest_template"] for row in rows
                  if row["nearest_template_similarity"] >= config["embedding_min_similarity"])),
              "similarity_threshold": config["embedding_min_similarity"],
              "confirmed_purchase_events_available": confirmed_purchases,
              "contact_sheet": str(sheet_path),
              "identity_labels": 0, "ownership_verified": 0, "training_examples": 0,
              "limitation": "Blue health-bar pixels only nominate cells; field template similarity and purchase events do not independently prove unit identity or ownership."}
    (ARTIFACTS / "field_research.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def purchase_research() -> dict:
    """Localize additions after confirmed purchases; only verified bench crops may be labeled."""
    from core.bench_reader import BenchReader
    from utils.ml_embeddings import (cosine_margin_match, extract_embeddings,
                                     load_template_references, prototype_scores)
    from utils.purchase_localization import (find_confirmed_sequences, localize_images,
                                             promote_purchase_candidate)

    config = load_config()
    grid = json.loads((ROOT / "grid_positions.json").read_text(encoding="utf-8"))
    cells = [cell for cell in grid if cell["name"].startswith("camp[")]
    reader = BenchReader()
    records, crops, record_indices = [], [], []
    for session in sorted(path for path in RECORDINGS.iterdir() if path.is_dir()):
        frames = assign_splits(discover_frames(session))
        by_id = {row["frame_id"]: row for row in frames}
        events = _read_events(session)
        for sequence in find_confirmed_sequences(events, by_id):
            rows = [by_id[sequence[key]] for key in ("before_frame", "after_frame", "settled_frame")]
            images = [cv2.imread(row["path"]) for row in rows]
            if any(image is None for image in images):
                continue
            observations = [reader.read(image, row["frame_id"]) for image, row in zip(images, rows)]
            localized = localize_images(images, [[{"slot": slot.index, "occupancy": slot.occupancy}
                                                  for slot in obs.slots] for obs in observations], cells)
            item = {**sequence, "session_id": rows[0]["session_id"],
                    "frames": [row["frame_id"] for row in rows],
                    "paths": [row["path"] for row in rows], "location": localized,
                    "status": "CONFIRMED" if sequence["status"] == "CONFIRMED" else "unlocalized"}
            if localized and localized["location"].startswith("bench:"):
                slot_index = int(localized["location"].split(":")[1])
                slot = observations[2].slots[slot_index]
                if slot.unit_box:
                    x, y, w, h = slot.unit_box
                    item.update({"bbox": [x, y, x + w, y + h],
                                 "template_name": slot.unit_name,
                                 "template_score": slot.recognition_score,
                                 "slot": slot_index})
                    for frame_index in (1, 2):
                        x0, y0, x1, y1 = item["bbox"]
                        crop = images[frame_index][y0:y1, x0:x1]
                        if crop.size:
                            record_indices.append((len(records), frame_index))
                            crops.append(crop)
            elif localized and localized["location"].startswith("field:"):
                x0, y0, x1, y1 = localized["rect"]
                item.update({"bbox": [x0, y0, x1, y1], "field_ownership_signal": True,
                             "field_single_stable_addition": True})
                for frame_index in (1, 2):
                    crop = images[frame_index][y0:y1, x0:x1]
                    if crop.size:
                        record_indices.append((len(records), frame_index))
                        crops.append(crop)
            records.append(item)

    if crops:
        cache_dir = Path(config["embedding_cache_dir"])
        vectors = extract_embeddings(crops, cache_dir, config["embedding_batch_size"])
        per_record = collections.defaultdict(dict)
        for field_mode in (False, True):
            selected = [(i, ref) for i, ref in enumerate(record_indices)
                        if records[ref[0]].get("location", {}).get("location", "").startswith("field:") == field_mode]
            if not selected:
                continue
            references, ref_classes, _ = load_template_references(
                [ROOT / "templates" / ("field" if field_mode else "bench")], cache_dir)
            scores = prototype_scores(np.asarray([vectors[i] for i, _ in selected]), references, ref_classes)
            for (_crop_index, (record_index, frame_index)), score_map in zip(selected, scores):
                name, value, margin = cosine_margin_match(
                    score_map, config["embedding_min_similarity"], config["embedding_min_margin"])
                key = "after" if frame_index == 1 else "settled"
                per_record[record_index][key] = (name, value, margin)
        for index, evidence in per_record.items():
            record = records[index]
            after, settled = evidence.get("after"), evidence.get("settled")
            if after and settled:
                record.update({"prototype_after": after[0], "prototype_score_after": after[1],
                               "prototype_margin_after": after[2], "prototype_settled": settled[0],
                               "prototype_score_settled": settled[1],
                               "prototype_margin_settled": settled[2]})
                if promote_purchase_candidate(record, config["embedding_min_similarity"],
                                              config["embedding_min_margin"]):
                    record["status"] = "reliable_pseudo"

    labels, field_labels = [], []
    for row in records:
        if row.get("status") != "reliable_pseudo":
            continue
        field_label = row["location"]["location"].startswith("field:")
        label = {"session_id": row["session_id"], "match_id": row["match_id"],
                       "frame_id": row["settled_frame"], "split": row["split"],
                       "image": row["paths"][2], "slot": row["slot"], "bbox": row["bbox"],
                       "class_name": row["name"], "stars": None,
                       "source": "purchase_field_dino_temporal" if field_label else "purchase_dino_temporal",
                       "status": "reliable_pseudo",
                       "location_type": "field" if field_label else "bench",
                       "score": min(row["template_score"], row["prototype_score_settled"]),
                       "occupancy": "occupied", "action_id": row["action_id"],
                       "frame_before": row["before_frame"], "frame_after": row["after_frame"],
                       "evidence": ["confirmed_purchase", "single_stable_addition", "occupied_slot",
                                    "field_ownership_signal" if field_label else "template_identity",
                                    "template_embedding", "prototype_margin",
                                    "same_identity_neighbor"],
                       "algorithm_version": "purchase-dinov2-v1"}
        (field_labels if field_label else labels).append(label)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write_jsonl(ARTIFACTS / "purchase_candidates.jsonl", records)
    _write_jsonl(ARTIFACTS / "purchase_labels.jsonl", labels)
    _write_jsonl(ARTIFACTS / "purchase_field_labels.jsonl", field_labels)
    result = {"confirmed_sequences": len(records), "localized": sum(bool(r["location"]) for r in records),
              "bench_labels": len(labels), "field_candidates": sum(
                  bool(r["location"] and r["location"]["location"].startswith("field:")) for r in records),
              "field_identity_labels": len(field_labels),
              "labels": str(ARTIFACTS / "purchase_labels.jsonl"),
              "candidates": str(ARTIFACTS / "purchase_candidates.jsonl")}
    (ARTIFACTS / "purchase_research.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_all(skip_train: bool = False, epochs: int = 40) -> None:
    previous_export = (json.loads((ARTIFACTS / "export.json").read_text(encoding="utf-8"))
                       if (ARTIFACTS / "export.json").exists() else None)
    audit()
    prepare()
    label()
    contact_sheets()
    embedding_research()
    field_research()
    purchase_research()
    validate()
    current_export = export_dataset()
    coverage()
    audit()
    if skip_train:
        return
    if not should_train_for_data_gain(current_export, previous_export):
        result = {"trained": False,
                  "reason": "No material eligible-data gain or class-balanced validation set.",
                  "previous_train_objects": (previous_export or {}).get("train_objects"),
                  "current_train_objects": current_export["train_objects"],
                  "previous_classes": (previous_export or {}).get("classes", []),
                  "current_classes": current_export["classes"],
                  "validation_class_counts": current_export["validation_class_counts"]}
        (ARTIFACTS / "training_skipped.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        weights = available_evaluation_weights()
        if weights:
            evaluate(weights)
        else:
            result["evaluation_skipped"] = "Previous model weights are missing."
            (ARTIFACTS / "training_skipped.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8")
            print(result["evaluation_skipped"])
        improve()
        return
    train(epochs=epochs, resume=True)
    evaluate()
    candidate_path = ARTIFACTS / "training_candidate.json"
    if candidate_path.exists():
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        evaluate(Path(candidate["best_weights"]), ARTIFACTS / "evaluation_candidate.json")
    improve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    commands.add_parser("prepare")
    commands.add_parser("label")
    commands.add_parser("validate")
    commands.add_parser("coverage")
    commands.add_parser("contact")
    embed_parser = commands.add_parser("embed")
    embed_parser.add_argument("--max-clusters", type=int, default=24)
    embed_parser.add_argument("--representatives", type=int, default=12)
    commands.add_parser("field-research")
    commands.add_parser("purchase-research")
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--fresh", action="store_true",
                              help="initialize from pretrained weights instead of the previous candidate")
    eval_parser = commands.add_parser("evaluate")
    eval_parser.add_argument("--weights", type=Path)
    improve_parser = commands.add_parser("improve")
    improve_parser.add_argument("--max-rounds", type=int, default=1)
    observe_parser = commands.add_parser("observe")
    observe_parser.add_argument("--weights", type=Path)
    all_parser = commands.add_parser("run-all")
    all_parser.add_argument("--skip-train", action="store_true")
    all_parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args(argv)
    if args.command == "audit": audit()
    elif args.command == "prepare": prepare()
    elif args.command == "label": label()
    elif args.command == "validate": validate()
    elif args.command == "coverage": coverage()
    elif args.command == "contact": contact_sheets()
    elif args.command == "embed": embedding_research(args.max_clusters, args.representatives)
    elif args.command == "field-research": field_research()
    elif args.command == "purchase-research": purchase_research()
    elif args.command == "train": train(args.epochs, fresh=args.fresh)
    elif args.command == "evaluate": evaluate(args.weights)
    elif args.command == "improve": improve(args.max_rounds)
    elif args.command == "observe": observe(args.weights)
    elif args.command == "run-all": run_all(args.skip_train, args.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

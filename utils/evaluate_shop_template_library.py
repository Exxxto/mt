"""Compare the current card art and recorded-shop template libraries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2

from config.board_layout import SHOP_TILES
from core.card_identifier import CardIdentifier, load_art_library


def summarize(rows, roster):
    """Summarize predictions without conflating unknowns and false names."""
    def group_metrics(group):
        correct = sum(row["prediction"] == row["truth"] for row in group)
        unknown = sum(row["prediction"] is None for row in group)
        wrong = len(group) - correct - unknown
        predicted = correct + wrong
        return {
            "samples": len(group),
            "correct": correct,
            "wrong": wrong,
            "unknown": unknown,
            "accuracy": correct / len(group) if group else 0.0,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / len(group) if group else 0.0,
        }

    def by(key, values):
        return {str(value): group_metrics([r for r in rows if r[key] == value])
                for value in values}

    return {
        "totals": group_metrics(rows),
        "by_class": by("truth", roster),
        "by_slot": by("slot", range(len(SHOP_TILES))),
        "by_availability": by("availability", ("light", "dim", "unknown")),
    }


def _crop(image, mode):
    if mode == "full":
        return image
    if mode == "interior":
        # Trim most of the frame while keeping the full character artwork.
        return image[8:128, 5:116]
    if mode == "no_cost":
        return image[:, 35:]
    if mode == "no_frame":
        return image[8:142, 8:112]
    if mode == "no_synergy":
        return image[:123, :]
    if mode == "artwork":
        return image[18:125, 5:118]
    if mode == "artwork_clean":
        # Remove the cost badge, outer frame, and bottom synergy icon.
        return image[24:125, 30:118]
    raise ValueError(f"unsupported crop mode: {mode}")


def _timing(values):
    ordered = sorted(values)
    if not ordered:
        return {"mean": 0.0, "p95": 0.0}
    return {
        "mean": sum(values) / len(values),
        "p95": ordered[int(.95 * (len(ordered) - 1))],
    }


def evaluate(labels_path, recordings_root, library_root, crop_mode="full"):
    """Run A/B/C on hand-labeled frame/slot records and return JSON data."""
    recordings_root, library_root = Path(recordings_root), Path(library_root)
    labels = [json.loads(line) for line in Path(labels_path).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    manifest = [json.loads(line) for line in (library_root / "manifest.jsonl")
                .read_text(encoding="utf-8").splitlines() if line.strip()]
    roster = sorted({row["name"] for row in manifest})

    current = CardIdentifier(load_art_library())
    template_refs = {state: {} for state in ("light", "dim")}
    for row in manifest:
        if row["visual_state"] not in template_refs:
            continue
        image = cv2.imread(str(library_root / row["image_path"]))
        if image is not None:
            template_refs[row["visual_state"]][row["name"]] = _crop(image, crop_mode)
    experimental = [CardIdentifier(template_refs[state])
                    for state in ("light", "dim")]

    predictions = {name: [] for name in ("A", "B", "C")}
    times = {name: [] for name in ("A", "B", "C")}
    for label in labels:
        frame_path = (recordings_root / label["recording_dir"] / "frames"
                      / f"{int(label['frame_id']):06}.png")
        screen = cv2.imread(str(frame_path))
        if screen is None or screen.shape[:2] != (1600, 900):
            raise ValueError(f"missing/invalid holdout frame: {frame_path}")
        slot = label["slot_index"]
        y0, y1, x0, x1 = SHOP_TILES[slot]
        tile = _crop(screen[y0:y1, x0:x1], crop_mode)

        start = time.perf_counter()
        old = current.identify_detailed(tile)
        times["A"].append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        alternatives = [model.identify_detailed(tile) for model in experimental]
        new = max(alternatives, key=lambda r: (r.get("score") or -1,
                                               r.get("inliers", 0)))
        times["B"].append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        combined = max((old, new), key=lambda r: (r.get("score") or -1,
                                                  r.get("inliers", 0)))
        times["C"].append((time.perf_counter() - start) * 1000
                           + times["A"][-1] + times["B"][-1])

        common = {
            "truth": label["identity"],
            "slot": slot,
            "availability": label.get("availability", "unknown"),
            "recording_dir": label["recording_dir"],
            "match_id": label["match_id"],
            "frame_id": label["frame_id"],
        }
        for name, result in (("A", old), ("B", new), ("C", combined)):
            predictions[name].append({**common, "prediction": result["name"]})

    return {
        "crop_mode": crop_mode,
        "holdout_samples": len(labels),
        "holdout_matches": sorted({label["recording_dir"] + "/" + label["match_id"]
                                    for label in labels}),
        "models": {name: {**summarize(predictions[name], roster),
                          "timing_ms": _timing(times[name]),
                          "mismatches": [{key: row[key] for key in (
                              "recording_dir", "match_id", "frame_id", "slot",
                              "availability", "truth", "prediction")}
                              for row in predictions[name]
                              if row["prediction"] != row["truth"]]}
                   for name in predictions},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path,
                        default=Path("tests/fixtures/shop-template-holdout.jsonl"))
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--library", type=Path,
                        default=Path("debug_images/experimental_shop_library/verified"))
    parser.add_argument("--crop", choices=("full", "interior", "no_cost", "no_frame",
                                            "no_synergy", "artwork", "artwork_clean"),
                        default="full")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.labels, args.recordings, args.library, args.crop)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

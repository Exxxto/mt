"""Measure old, fast-only, and confidence-gated shop recognition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from config.board_layout import SHOP_TILES
from core.card_identifier import CardIdentifier, load_art_library
from core.shop_recognition import ShopCascadeIdentifier, ShopTemplateIdentifier


def _metrics(rows, prediction_key):
    correct = sum(row[prediction_key] == row["identity"] for row in rows)
    unknown = sum(row[prediction_key] is None for row in rows)
    wrong = len(rows) - correct - unknown
    predicted = correct + wrong
    return {"samples": len(rows), "correct": correct, "wrong": wrong,
            "unknown": unknown,
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / len(rows) if rows else 0.0}


def _timing(values):
    ordered = sorted(values)
    if not ordered:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    return {"mean": sum(values) / len(values),
            "p95": ordered[int(.95 * (len(ordered) - 1))],
            "max": ordered[-1]}


def summarize(rows, times, frame_times):
    roster = sorted({row["identity"] for row in rows})
    models = {}
    for key in ("A", "B", "C"):
        prediction_key = f"{key.lower()}_prediction"
        models[key] = {
            **_metrics(rows, prediction_key),
            "by_class": {name: _metrics([r for r in rows if r["identity"] == name],
                                        prediction_key) for name in roster},
            "by_visual_state": {
                state: _metrics([r for r in rows if r["visual_state"] == state],
                                prediction_key)
                for state in ("light", "dim", "unknown")},
            "timing_ms_per_card": _timing(times[key]),
            "timing_ms_per_three_card_shop": _timing(frame_times[key]),
            "mismatches": [{k: row[k] for k in (
                "recording_dir", "match_id", "frame_id", "round_index",
                "slot_index", "visual_state", "identity", prediction_key)}
                for row in rows if row[prediction_key] != row["identity"]],
        }

    fallback = [row for row in rows if row["c_method"] == "card_identifier"]
    fast_only = [row for row in rows
                 if row["c_method"] in ("shop_templates", "shop_templates_clahe")]
    return {
        "samples": len(rows),
        "matches": sorted({f"{r['recording_dir']}/{r['match_id']}" for r in rows}),
        "identities": sorted({r["identity"] for r in rows}),
        "models": models,
        "cascade": {
            "fast_only": len(fast_only),
            "fallback_calls": len(fallback),
            "fast_only_share": len(fast_only) / len(rows) if rows else 0.0,
            "fallback_share": len(fallback) / len(rows) if rows else 0.0,
            "fallback_corrected": sum(
                row["c_prediction"] == row["identity"]
                and row["candidate_name"] != row["identity"] for row in fallback),
            "wrong_fast_results_accepted": sum(
                row["c_method"] == "shop_templates"
                and row["c_prediction"] != row["identity"] for row in rows),
            "reasons": {reason: sum(r["fallback_reason"] == reason for r in fallback)
                        for reason in sorted({r["fallback_reason"] for r in fallback})},
            "speedup_vs_A_mean_per_card": (
                models["A"]["timing_ms_per_card"]["mean"]
                / models["C"]["timing_ms_per_card"]["mean"]
                if models["C"]["timing_ms_per_card"]["mean"] else 0.0),
            "speedup_vs_A_mean_per_three_card_shop": (
                models["A"]["timing_ms_per_three_card_shop"]["mean"]
                / models["C"]["timing_ms_per_three_card_shop"]["mean"]
                if models["C"]["timing_ms_per_three_card_shop"]["mean"] else 0.0),
        },
    }


def write_diagnostic_sheets(report, recordings_root, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = report["predictions"]

    def pages(selected, prefix):
        for path in output_dir.glob(f"{prefix}-*.jpg"):
            path.unlink()
        for start in range(0, len(selected), 24):
            chunk = selected[start:start + 24]
            canvas = np.full((6 * 236, 4 * 195, 3), 28, dtype=np.uint8)
            for index, row in enumerate(chunk):
                x, y = (index % 4) * 195, (index // 4) * 236
                path = (Path(recordings_root) / row["recording_dir"] / "frames"
                        / f"{int(row['frame_id']):06}.png")
                screen = cv2.imread(str(path))
                if screen is None:
                    raise ValueError(f"missing diagnostic frame: {path}")
                y0, y1, x0, x1 = SHOP_TILES[row["slot_index"]]
                tile = cv2.resize(screen[y0:y1, x0:x1], (144, 180),
                                  interpolation=cv2.INTER_AREA)
                predicted = row["c_prediction"] or "unknown"
                score = row["fast_score"]
                score_text = "—" if score is None else f"{score:.3f}"
                second = row["second_name"] or "none"
                cv2.putText(canvas, f"{row['identity']} -> {predicted}",
                            (x + 3, y + 13), cv2.FONT_HERSHEY_SIMPLEX, .35,
                            (255, 255, 255), 1, cv2.LINE_AA)
                canvas[y + 20:y + 200, x + 25:x + 169] = tile
                cv2.putText(canvas, f"score {score_text}; second {second}",
                            (x + 2, y + 214), cv2.FONT_HERSHEY_SIMPLEX, .27,
                            (220, 220, 220), 1, cv2.LINE_AA)
                method = row["c_method"]
                reason = row["fallback_reason"] or "accepted"
                cv2.putText(canvas, f"{method}; {reason}; {row['visual_state']}",
                            (x + 2, y + 226), cv2.FONT_HERSHEY_SIMPLEX, .25,
                            (200, 200, 200), 1, cv2.LINE_AA)
                source = (f"{row['recording_dir']} {row['match_id']} "
                          f"f{row['frame_id']} s{row['slot_index']}")
                cv2.putText(canvas, source[:54], (x + 2, y + 235),
                            cv2.FONT_HERSHEY_SIMPLEX, .20, (180, 180, 180),
                            1, cv2.LINE_AA)
            cv2.imwrite(str(output_dir / f"{prefix}-{start // 24 + 1:02}.jpg"),
                        canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

    pages(rows, "all")
    pages([r for r in rows if r["c_method"] == "card_identifier"], "fallback")
    pages([r for r in rows if r["c_prediction"] != r["identity"]], "errors")


def evaluate(labels_path, recordings_root="recordings",
             library_root="templates/shop_library/verified",
             min_score=0.55, min_margin=0.20, similar_pair_margin=0.30,
             warmup_samples=10):
    labels = [json.loads(line) for line in Path(labels_path).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    prepared = []
    for label in labels:
        frame = (Path(recordings_root) / label["recording_dir"] / "frames"
                 / f"{int(label['frame_id']):06}.png")
        screen = cv2.imread(str(frame))
        if screen is None or screen.shape[:2] != (1600, 900):
            raise ValueError(f"missing/invalid labeled frame: {frame}")
        y0, y1, x0, x1 = SHOP_TILES[label["slot_index"]]
        prepared.append(({**label, "visual_state": label.get("visual_state", "unknown")},
                         screen[y0:y1, x0:x1]))

    fast = ShopTemplateIdentifier(library_root)
    old = CardIdentifier(load_art_library())
    cascade = ShopCascadeIdentifier(
        fast, old, min_score=min_score, min_margin=min_margin,
        similar_pair_margin=similar_pair_margin, known_names=fast.names)

    for label, tile in prepared[:warmup_samples]:
        old.identify_detailed(tile)
        fast.identify_detailed(tile)
        cascade.identify_detailed(tile)

    rows, times = [], {key: [] for key in ("A", "B", "C")}
    frame_times = {key: {} for key in ("A", "B", "C")}
    for label, tile in prepared:
        results = {}
        started = time.perf_counter()
        results["A"] = old.identify_detailed(tile)
        times["A"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        results["B"] = fast.identify_detailed(tile)
        times["B"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        results["C"] = cascade.identify_detailed(tile)
        times["C"].append((time.perf_counter() - started) * 1000)

        row = {**label,
               "a_prediction": results["A"].get("name"),
               "b_prediction": results["B"].get("name"),
               "c_prediction": results["C"].get("name"),
               "c_method": results["C"].get("method"),
               "fast_score": results["C"].get("fast_score"),
               "candidate_name": results["C"].get("candidate_name"),
               "second_name": results["C"].get("second_name"),
               "margin": results["C"].get("margin"),
               "fallback_reason": results["C"].get("fallback_reason")}
        rows.append(row)
        frame_key = (label["recording_dir"], label["match_id"], label["frame_id"])
        for model, result in (("A", results["A"]), ("B", results["B"]),
                              ("C", results["C"])):
            frame_times[model].setdefault(frame_key, 0.0)
            frame_times[model][frame_key] += times[model][-1]

    frame_distributions = {key: list(values.values())
                           for key, values in frame_times.items()}
    return {"labels_file": str(labels_path), "warmup_samples": warmup_samples,
            "crop": "fast y=18:125, x=5:118; old fallback full 120x150 card",
            "thresholds": {"min_score": min_score, "min_margin": min_margin,
                           "similar_pair_margin": similar_pair_margin,
                           "min_inliers": 12, "min_correlation": 0.45,
                           "dim_brightness_below": 85,
                           "light_brightness_at_least": 100},
            **summarize(rows, times, frame_distributions),
            "predictions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path,
                        default=Path("tests/fixtures/shop-cascade-development.jsonl"))
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--library", type=Path,
                        default=Path("templates/shop_library/verified"))
    parser.add_argument("--min-score", type=float, default=0.55)
    parser.add_argument("--min-margin", type=float, default=0.20)
    parser.add_argument("--similar-pair-margin", type=float, default=0.30)
    parser.add_argument("--warmup-samples", type=int, default=10)
    parser.add_argument("--diagnostics-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.labels, args.recordings, args.library, args.min_score,
                      args.min_margin, args.similar_pair_margin, args.warmup_samples)
    if args.diagnostics_dir:
        write_diagnostic_sheets(report, args.recordings, args.diagnostics_dir)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

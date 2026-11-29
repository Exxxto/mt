"""Extract unverified Merge Tactics shop-card candidates from recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from config.board_layout import SHOP_TILES
from core.card_identifier import ART_MAP


def _phash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(resized)[:8, :8]
    bits = low > np.median(low[1:, :])
    return bits.flatten()


def _observations(recordings_root):
    for session in sorted(Path(recordings_root).iterdir()):
        events_file = session / "events.jsonl"
        if not events_file.is_file():
            continue
        events = []
        for line in events_file.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        frame_paths = {
            event.get("frame_id"): event.get("data", {}).get("path")
            for event in events
            if event.get("event_type") in ("frame_seen", "frame_reused")
            and event.get("frame_id") is not None
            and event.get("data", {}).get("path")
        }
        for event in events:
            data = event.get("data", {})
            if (event.get("event_type") != "state_snapshot"
                    or event.get("phase") != "deploy"
                    or data.get("snapshot_source") != "shop_observation"):
                continue
            frame_id = event.get("frame_id")
            relative_path = frame_paths.get(frame_id)
            if not relative_path:
                continue
            source = (session / relative_path).resolve()
            if not source.is_relative_to(session.resolve()) or not source.is_file():
                continue
            screen = cv2.imread(str(source))
            if screen is None or screen.shape[:2] != (1600, 900):
                continue
            for card in data.get("shop_cards") or []:
                name, slot = card.get("name"), card.get("slot_index")
                if name not in ART_MAP or not isinstance(slot, int) or not 0 <= slot < len(SHOP_TILES):
                    continue
                y0, y1, x0, x1 = SHOP_TILES[slot]
                crop = screen[y0:y1, x0:x1].copy()
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                mean = float(gray.mean())
                recorded_state = card.get("visual_state")
                cost = card.get("cost")
                cost = cost.get("value") if isinstance(cost, dict) else cost
                elixir = data.get("elixir")
                elixir = elixir.get("value") if isinstance(elixir, dict) else elixir
                if isinstance(cost, (int, float)) and isinstance(elixir, (int, float)):
                    state, state_method = ("light", "affordability") if cost <= elixir else ("dim", "affordability")
                else:
                    state = "dim" if mean < 85 else "light" if mean >= 100 else "unknown"
                    state_method = "brightness"
                blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                row = {
                    "name": name,
                    "session_id": event.get("session_id"),
                    "match_id": event.get("match_id"),
                    "frame_id": frame_id,
                    "slot_index": slot,
                    "crop_xyxy": [x0, y0, x1, y1],
                    "source_file": str(source),
                    "visual_state": state,
                    "recorded_visual_state": recorded_state,
                    "visual_state_method": state_method,
                    "cost": cost,
                    "elixir": elixir,
                    "brightness_mean": round(mean, 2),
                    "sharpness_laplacian_variance": round(blur, 2),
                    "source_match_score": card.get("match_score"),
                    "source_name_inliers": card.get("name_inliers"),
                    "review_status": "candidate_unverified",
                }
                yield row, crop


def extract_candidates(recordings_root, output_root, duplicate_distance=1):
    """Save sharp, nonduplicate crops with provenance; labels remain unverified."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    hashes = {}
    observed = duplicate_rejected = blurry_rejected = 0
    for row, crop in _observations(recordings_root):
        observed += 1
        group = (row["name"], row["visual_state"])
        signature = _phash(crop)
        if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 12:
            blurry_rejected += 1
            continue
        if any(np.count_nonzero(signature != previous) <= duplicate_distance
               for previous in hashes.get(group, [])):
            duplicate_rejected += 1
            continue
        hashes.setdefault(group, []).append(signature)
        safe_session = re.sub(r"[^A-Za-z0-9_-]", "_", row["session_id"] or "session")
        safe_match = re.sub(r"[^A-Za-z0-9_-]", "_", str(row["match_id"] or "match"))
        filename = f"{safe_session}-m{safe_match}-f{row['frame_id']}-s{row['slot_index']}.png"
        relative = Path(row["name"]) / row["visual_state"] / filename
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), crop):
            continue
        row["image_path"] = relative.as_posix()
        manifest.append(row)
    (output_root / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest),
        encoding="utf-8",
    )
    report = {"observed": observed, "saved": len(manifest),
              "duplicate_rejected": duplicate_rejected,
              "blurry_rejected": blurry_rejected}
    (output_root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_contact_sheets(manifest, output_root)
    return manifest


def _write_contact_sheets(rows, output_root, per_name_state=3):
    groups = {}
    for row in rows:
        groups.setdefault(row["visual_state"], {}).setdefault(row["name"], []).append(row)
    for state, names in groups.items():
        selected = []
        for name, candidates in sorted(names.items()):
            candidates.sort(key=lambda row: (
                row.get("source_match_score") or 0,
                row["sharpness_laplacian_variance"],
            ), reverse=True)
            selected.extend(candidates[:per_name_state])
        columns, width, height = 5, 185, 220
        canvas = np.full((height * ((len(selected) + columns - 1) // columns),
                          width * columns, 3), 32, dtype=np.uint8)
        for index, row in enumerate(selected):
            crop = cv2.imread(str(Path(output_root) / row["image_path"]))
            if crop is None:
                continue
            crop = cv2.resize(crop, (150, 188), interpolation=cv2.INTER_LINEAR)
            x, y = (index % columns) * width, (index // columns) * height
            canvas[y + 20:y + 208, x + 17:x + 167] = crop
            cv2.putText(canvas, row["name"], (x + 3, y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 255, 255), 1, cv2.LINE_AA)
            caption = f"f{row['frame_id']} s{row['slot_index']} {row['visual_state']}"
            cv2.putText(canvas, caption, (x + 3, y + 217),
                        cv2.FONT_HERSHEY_SIMPLEX, .3, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(str(Path(output_root) / f"contact-{state}.jpg"), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, 94])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("recordings"))
    parser.add_argument("--output", type=Path,
                        default=Path("debug_images/experimental_shop_library/candidates"))
    args = parser.parse_args()
    rows = extract_candidates(args.recordings, args.output)
    report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
    print(f"Observed {report['observed']}; saved {len(rows)}; removed "
          f"{report['duplicate_rejected']} duplicates and {report['blurry_rejected']} blurry crops")


if __name__ == "__main__":
    main()

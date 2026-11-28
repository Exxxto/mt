"""Conservative localisation of new objects after verified purchases."""

import cv2
import numpy as np


def localize_images(images, bench_slots, cells):
    if len(images) != 3 or len(bench_slots) != 3:
        return None
    if any(image is None or image.shape != (1600, 900, 3) for image in images):
        return None
    rects = {f"bench:{slot['slot']}": [160 + 94 * slot["slot"], 1190,
                                       254 + 94 * slot["slot"], 1360]
             for slot in bench_slots[0]}
    rects.update({f"field:{cell['name']}": cell["rect"] for cell in cells})
    states = []
    for image, slots in zip(images, bench_slots):
        current = {f"bench:{slot['slot']}": slot.get("occupancy", "unknown") for slot in slots}
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        for cell in cells:
            x0, y0, x1, y1 = cell["rect"]
            band = hsv[y0:min(y0 + 24, y1), x0:x1]
            count = int(cv2.countNonZero(cv2.inRange(band, (95, 140, 160), (110, 255, 255))))
            current[f"field:{cell['name']}"] = "empty" if count < 6 else "occupied" if count >= 18 else "unknown"
        states.append(current)
    changes = {}
    for key, (x0, y0, x1, y1) in rects.items():
        changes[key] = float(np.mean(cv2.absdiff(images[0][y0:y1, x0:x1],
                                                images[2][y0:y1, x0:x1])))
    location = locate_single_addition(*states, changes)
    if location is None:
        return None
    return {"location": location, "rect": rects[location], "visual_change": changes[location]}


def find_confirmed_sequences(events, frames):
    results = []
    for index, event in enumerate(events):
        data = event.get("data") or {}
        if (event.get("event_type") != "collection_purchase" or data.get("status") != "CONFIRMED"
                or not event.get("action_id") or not data.get("name")):
            continue
        match, action = event.get("match_id"), event["action_id"]
        settled_event = None
        for later in events[index + 1:]:
            if later.get("match_id") != match:
                break
            if (later.get("action_id") == action and later.get("event_type") == "collection_post_animation"
                    and (later.get("data") or {}).get("status") == "CONFIRMED"):
                settled_event = later
                break
            if (later.get("action_id") != action and any(word in later.get("event_type", "")
                                                          for word in ("buy", "purchase", "merge", "sell"))):
                break
        if settled_event is None:
            continue
        ids = (data.get("frame_before"), data.get("frame_after"), settled_event.get("frame_id"))
        if not all(isinstance(value, int) and value in frames for value in ids):
            continue
        if not ids[0] < ids[1] < ids[2]:
            continue
        rows = [frames[value] for value in ids]
        if (any(row.get("match_id") != match for row in rows)
                or len({row.get("split") for row in rows}) != 1
                or rows[0].get("split") not in {"train", "validation"}):
            continue
        results.append({"match_id": match, "action_id": action, "name": data["name"],
                        "before_frame": ids[0], "after_frame": ids[1], "settled_frame": ids[2],
                        "split": rows[0]["split"], "status": "CONFIRMED"})
    return results


def locate_single_addition(before, after, settled, changes, min_change=10.0):
    """Return a single stable empty-to-occupied region; reject ambiguity."""
    if set(before) != set(after) or set(before) != set(settled):
        return None
    if any(value not in {"empty", "occupied"} for values in (before, after, settled)
           for value in values.values()):
        return None
    if after != settled:
        return None
    changed = [key for key in before if before[key] != after[key]]
    if len(changed) != 1:
        return None
    key = changed[0]
    if before[key] != "empty" or after[key] != "occupied" or changes.get(key, 0) < min_change:
        return None
    return key


def promote_purchase_candidate(candidate, min_score=0.8, min_margin=0.06):
    """Require an unambiguous stable location and independent identity evidence."""
    name = candidate.get("name")
    box = candidate.get("bbox")
    location = candidate.get("location")
    if isinstance(location, dict):
        location = location.get("location")
    common = (candidate.get("status") in {"CONFIRMED", "reliable_pseudo"}
                and name and candidate.get("prototype_after") == name
                and candidate.get("prototype_settled") == name
                and candidate.get("prototype_score_after", 0) >= min_score
                and candidate.get("prototype_score_settled", 0) >= min_score
                and candidate.get("prototype_margin_after", 0) >= min_margin
                and candidate.get("prototype_margin_settled", 0) >= min_margin
                and isinstance(box, list) and len(box) == 4
                and 0 <= box[0] < box[2] <= 900 and 0 <= box[1] < box[3] <= 1600)
    if str(location or "").startswith("field:"):
        return bool(common and candidate.get("field_ownership_signal")
                    and candidate.get("field_single_stable_addition"))
    return bool(common and str(location or "").startswith("bench:")
                and name and candidate.get("template_name") == name
                and candidate.get("template_score", 0) >= min_score
                )

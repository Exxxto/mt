"""Confidence-gated recognition for actual Merge Tactics shop cards."""

from pathlib import Path
import json
import time

import cv2

from core.card_identifier import CardIdentifier, load_art_library


ARTWORK = (slice(18, 125), slice(5, 118))
AMBIGUOUS_PAIRS = {
    frozenset(("mega_knight", "dark_prince")),
    frozenset(("magic_archer", "knight")),
}
AMBIGUOUS_NAMES = {"mega_knight", "dark_prince"}


class ShopTemplateIdentifier:
    """Rank current shop-card references after selecting a visual brightness state."""

    def __init__(self, library_dir="templates/shop_library/verified"):
        root = Path(library_dir)
        references = {"light": {}, "dim": {}}
        names = set()
        manifest = root / "manifest.jsonl"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            state = row.get("visual_state")
            if state not in references or row.get("review_status") != "visually_verified":
                continue
            path = (root / row["image_path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                continue
            image = cv2.imread(str(path))
            if image is not None:
                references[state][row["name"]] = image[ARTWORK]
                names.add(row["name"])
        self.names = frozenset(names)
        self.identifiers = {state: CardIdentifier(images)
                            for state, images in references.items()}

    @staticmethod
    def visual_state(tile):
        if tile is None or tile.size == 0 or tile.ndim != 3:
            return "unknown", None
        artwork = tile[ARTWORK]
        if artwork.size == 0:
            return "unknown", None
        brightness = float(cv2.cvtColor(artwork, cv2.COLOR_BGR2GRAY).mean())
        state = "dim" if brightness < 85 else "light" if brightness >= 100 else "unknown"
        return state, brightness

    def identify_detailed(self, tile, use_clahe=False):
        state, brightness = self.visual_state(tile)
        if state == "unknown":
            return {"name": None, "candidate_name": None, "score": None,
                    "inliers": 0, "second_name": None, "second_score": None,
                    "margin": None, "visual_state": state,
                    "brightness": brightness,
                    "method": "shop_templates_clahe" if use_clahe else "shop_templates"}

        ranked = self.identifiers[state].identify_ranked_detailed(
            tile[ARTWORK], use_clahe=use_clahe)
        candidates = ranked["candidates"]
        top = candidates[0] if candidates else None
        second = candidates[1] if len(candidates) > 1 else None
        name = (top["name"] if top and top["inliers"] >= 12
                and top["score"] >= 0.45 else None)
        return {"name": name,
                "candidate_name": top["name"] if top else None,
                "score": top["score"] if top else None,
                "inliers": top["inliers"] if top else 0,
                "second_name": second["name"] if second else None,
                "second_score": second["score"] if second else None,
                "margin": top["score"] - second["score"] if top and second else None,
                "visual_state": state, "brightness": brightness,
                "method": "shop_templates_clahe" if use_clahe else "shop_templates"}


class ShopCascadeIdentifier:
    """Use the fast shop templates only above measured confidence thresholds."""

    def __init__(self, fast_identifier=None, fallback_identifier=None,
                 min_score=0.55, min_margin=0.20, similar_pair_margin=0.30,
                 known_names=None):
        self.fast_identifier = fast_identifier or ShopTemplateIdentifier()
        self.fallback_identifier = fallback_identifier or CardIdentifier(load_art_library())
        self.known_names = frozenset(known_names or self.fast_identifier.names)
        self.min_score = min_score
        self.min_margin = min_margin
        self.similar_pair_margin = similar_pair_margin

    def _fallback_reason(self, result):
        if result.get("visual_state") not in ("light", "dim"):
            return "ambiguous_visual_state"
        name = result.get("candidate_name") or result.get("name")
        if name is None:
            return "no_candidate" if result.get("score") is None else "low_similarity"
        if name not in self.known_names:
            return "unknown_class"
        if result.get("inliers", 0) < 12 or result.get("score") is None \
                or result["score"] < self.min_score:
            return "low_similarity"
        margin = result.get("margin")
        if margin is None:
            if name in AMBIGUOUS_NAMES:
                return "missing_runner_up"
            margin = 1.0
        required_margin = self.min_margin
        if name in AMBIGUOUS_NAMES:
            required_margin = max(required_margin, self.similar_pair_margin)
        second = result.get("second_name")
        if second and frozenset((name, second)) in AMBIGUOUS_PAIRS:
            required_margin = max(required_margin, self.similar_pair_margin)
        return "small_margin" if margin < required_margin else None

    def identify_detailed(self, tile):
        started = time.perf_counter()
        fast = self.fast_identifier.identify_detailed(tile)
        reason = self._fallback_reason(fast)
        if reason in ("no_candidate", "low_similarity", "small_margin") \
                and fast.get("visual_state") == "dim":
            fast = self.fast_identifier.identify_detailed(tile, use_clahe=True)
            reason = self._fallback_reason(fast)
        if reason is None:
            return {**fast, "method": fast.get("method", "shop_templates"),
                    "fallback_reason": None,
                    "fast_score": fast.get("score"),
                    "elapsed_ms": (time.perf_counter() - started) * 1000}

        fallback = self.fallback_identifier.identify_detailed(tile)
        name = fallback.get("name")
        final_reason = reason
        if name is not None and name not in self.known_names:
            name = None
            final_reason = "unknown_fallback_class"
        return {**fallback, "name": name, "method": "card_identifier",
                "candidate_name": fast.get("candidate_name"),
                "fast_score": fast.get("score"),
                "second_name": fast.get("second_name"),
                "second_score": fast.get("second_score"),
                "margin": fast.get("margin"),
                "visual_state": fast.get("visual_state"),
                "fallback_reason": final_reason,
                "fallback_name": fallback.get("name"),
                "fallback_score": fallback.get("score"),
                "elapsed_ms": (time.perf_counter() - started) * 1000}

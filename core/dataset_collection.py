"""Conservative purchase choice for experimental data collection."""

import shutil


def check_storage(root, required_bytes, reserve_bytes):
    return shutil.disk_usage(root).free >= required_bytes + reserve_bytes


class TargetedPurchaseSelector:
    def __init__(self, coverage):
        self.classes = coverage.get("classes", {})

    def choose(self, cards, elixir, state):
        if state.sync_required or state.safe_mode:
            return None
        available = [card for card in cards if card.visual_state == "light"
                     and 0 < card.cost <= elixir and card.name not in state.copies]
        if not available:
            return None

        def priority(card):
            stats = self.classes.get(card.name, {})
            return (stats.get("independent_matches", 0), stats.get("reliable_examples", 0),
                    stats.get("validation_examples", 0), card.cost)

        return min(available, key=priority)

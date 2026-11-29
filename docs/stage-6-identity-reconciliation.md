# Stage 6.7: visual and purchase identity reconciliation

## Decision

Keep the conservative identity reconciliation in `GameStateTracker` in the normal observation path. Do not enable the Stage 6.6 experimental templates: this change repairs how the tracker combines evidence; it does not establish that the experimental recognitions generalize.

## Reproduced defect

The Stage 6.6 notes attributed the Musketeer link loss to a visual mismatch. Replaying both sessions in their recorded frame and transaction order showed a different cause. In the target session, the experimental field reader correctly named the purchased Musketeer at frames 57 and 59, then temporarily returned no name. In the independent session it correctly named the Musketeer at frames 23–24, missed it at frames 25–28, and recognized it again from frame 31. In both cases, the old bounded visual hold expired during the misses; `stable_name` cleared, then `_reconsider_inferred_transactions()` unlinked the purchase because the visual identity was absent. Original PNG review showed the same Musketeer remained in the same cell. There was no replacement or merge. The brief positive visual predictions were correct; the subsequent link removal was not.

The target replay also showed two correct links (Barbarian and Boss Bandit) being lost later after short observation gaps. The independent replay exposed one more correct, uniquely localized link (Bomber). Original before/after PNGs confirmed each new unit at the purchase destination. For the Bomber, the OCR own-unit count jumped by two, but the original frames showed exactly one new bench occupant in slot 2, persisting in later frames; the counter was not used as sole attribution evidence.

## Reconciliation rules

- Store the latest visual label and confidence separately from the confirmed purchase name and transaction ID.
- Keep a linked purchase through temporary visual misses while the same instance remains observed at its position. Render it as historical identity until a visual label confirms it again.
- A single contradictory visual observation keeps both names, marks the instance and purchase disputed, and blocks that instance from readiness for irreversible actions.
- Require three high-confidence contradictory observations (confidence at least 0.75, at least three frame IDs apart) before revising the stable identity. Sustained contradictions invalidate the instance link while retaining the confirmed purchase record and diagnostic reason.
- Do not carry an identity to a disappeared or replaced occupant. Treat a possible merge as disputed only when both independent unit count and occupied-position count decrease while multiple same-name copies were present; a changed visual label alone is not merge evidence.
- Emit identity transition diagnostics once per transition and keep terminal state output explicit about visual, historical, unresolved, and disputed identity.

The spaced-frame rule is a lightweight independence approximation, not a learned temporal model. If repeated near-identical frames cause false confirmations, add image-change evidence before changing this threshold.

## Offline replay results

The two saved sessions were used during development and are not an independent holdout. Each replay processed all eligible PNGs in true event order: 100/100 target frames and 103/103 independent-session frames, with no missing images. A/B are the old tracker; C/D are the corrected tracker. A/C use the installed working templates; B/D use the existing local Stage 6.6 prototypes.

| Variant | Target session: linked / 8 | Independent session: linked / 8 | Final identity counts (target; independent) |
| --- | ---: | ---: | --- |
| A: old tracker, working templates | 1 | 7 | Target: visual 1, history 1, unknown 5; independent: visual 3, history 6, unknown 1 |
| B: old tracker, Stage 6.6 prototypes | 0 | 6 | Target: visual 1, history 0, unknown 6; independent: visual 4, history 5, unknown 1 |
| C: corrected tracker, working templates | 3 | 8 | Target: visual 1, history 3, unknown 3; independent: visual 2, history 7, unknown 1 |
| D: corrected tracker, Stage 6.6 prototypes | 3 | 8 | Target: visual 1, history 3, unknown 3; independent: visual 0, history 8, unknown 2 |

The corrected tracker ended with 11/16 purchase links across both replays: 3/8 in the target session and 8/8 in the independent session. The target's remaining five links stayed unresolved. There were no purchases marked disputed or invalidated at replay end and no incorrect links found in manual review. C and D both restored the target Musketeer link and correctly linked its Barbarian and Boss Bandit purchases. In the independent session, both restored the Musketeer link; C also retained the prior working-template result, while D linked the Bomber whose new bench occupant was visible in the original frames. The experimental templates changed final visual/history classifications but did not change purchase-link totals. No unsupported identity rename was observed. A transient conflict in the independent session resolved; one conflict event was recorded. No active identity conflict remained at replay end.

These figures count final transaction associations, not general classifier accuracy. Identity labels that were not readable from the final replay frame remain history-derived or unknown; the two-session sample is too small to claim a broad accuracy rate.

## Terminal output

The state report identifies the source and exposes disputes, for example:

```text
Cell 16: musketeer [history]
Slot 2: bomber [history]
Visual: 0 | History: 8 | Unknown: 2
Conflicts: 0
```

A single contradictory frame is rendered as `musketeer [conflict: visual=archer]`; a later confirming visual label is rendered as `musketeer [visual]`. Transition events include `identity_conflict_detected`, `identity_conflict_resolved`, `identity_history_preserved`, and `purchase_link_invalidated`.

## Performance and verification

Corrected replay observer time averaged about 346 ms per frame for the target and 423 ms for the working-template independent replay; the experimental independent replay averaged 370 ms. These are local offline timings, including image readers, and are not a controlled before/after benchmark. No reader, strategy, action, shop, economy, template, or ML path was changed. No real matches, model training, DINOv2, or new dataset were used.

The full unit suite was run with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -q
```

`git diff --check` also passed. The additional regression cases cover temporary misses, a single-frame contradiction, sustained contradictory evidence, same-frame duplicate evidence, disappearance/replacement, possible merge, and deduplicated observer events.

## Limits

The repeated recordings are development evidence, not fresh validation. The frame-gap heuristic can overcount correlated images, and no broad identity-accuracy estimate is available. The five unresolved target purchases remain unknown rather than being guessed. Experimental templates remain local and are not enabled by this change.

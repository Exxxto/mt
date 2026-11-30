# Stage 6: unified game-state observation

`--observe-state` enables a read-only state observer alongside the bot's normal strategy. It consumes screenshots already captured by the main loop and does not issue additional ADB calls. Strategy and action selection remain unchanged. The observer reports through the existing diagnostics session.

```powershell
python bot.py --observe-state --no-search --duration 120
```

The command runs the normal bot against an already-started match for up to two minutes. `--observe-state` starts diagnostics automatically. No live match was used for Stage 6 verification.

## Snapshot contents

Each `GameStateSnapshot` includes:

- Match ID, round, phase, observed elixir, and three shop slots. Unrecognized shop names or costs stay `null` and have `certainty: "unknown"`.
- Twenty field cells keyed by numeric `cell_index` (0–19), with occupancy, known ownership, observed identity/stars, and a linked unit instance when available. Legacy geometry IDs are carried separately for diagnostics.
- Five reserve slots with occupancy, observed identity/stars, and linked unit instance.
- Unit instances with stable per-match IDs, current and last-known positions, identity, stars, team, source, confidence, and presence/identity status. Copies with the same name remain separate instances.
- Temporary battle observations, separated from the deploy formation so movement during battle cannot rewrite the player's formation.
- Confirmed and pending action transactions, observed unit count, `unit_limit`, freshness, completeness, conflicts, and advisory readiness candidates for sale, movement, and merge.

Unknown values remain unknown. The tracker does not infer stars from a purchase, declare a merge from a count change, or assign a purchase to a unit unless a unique newly observed instance matches it. Ambiguous or contradictory evidence is reported as a conflict. A screenshot/read failure marks the last snapshot stale; a later good observation can refresh it.

Readiness is observational only and is not consumed by the strategy. Candidates require a known owned unit and current position; movement additionally requires deploy phase and an observed empty field cell; merge pairs require matching known names and stars. A single unknown unit does not hide unrelated known candidates.

## Diagnostics events

The observer emits `game_state_snapshot` for a new match, `game_state_changed` when meaningful state changes, and deduplicated `game_state_conflict`, `unit_identity_updated`, `unit_position_updated`, and `transaction_reconciled` events as applicable. Timestamps, frame IDs, and confidence fluctuations alone do not create repeated full-state change events. `game_state_observation_error` is deduplicated by error type until a successful observation.

The CLI metadata records `observe_state: true`. Existing field and bench observers are not started a second time when the unified observer is enabled.

## Verification

Unit coverage includes stable identities and duplicate names, unknown/conflicting evidence, temporary recognition loss, movement and battle separation, match/round boundaries, purchase reconciliation, event deduplication, same-frame observation, stale handling, CLI setup, and wiring to the existing board reader and planner.

An offline replay used the actual `BoardReader`, `FieldReader`, and `BenchReader` on every recorded deploy/battle frame for one complete match from each of three recordings. It replayed the selected match's action-verification results in event order. Across the three matches, 379/379 eligible frames were decoded and observed, covering 14 rounds, with no missing frame files or observer exceptions. The readers reported visual conflicts in some frames; those were retained as state conflicts rather than treated as replay errors.

| Recording | Match | Rounds | Eligible phase frames | Replayed frames | Missing |
| --- | --- | ---: | ---: | ---: | ---: |
| `2026-11-28_11-46-39_session-ee2e7d0d72b64813a96ff3cb739fe332` | `match-001` | 4 | 106 | 106 | 0 |
| `2026-11-28_15-49-30_session-3660ad26435142bc81bbe2dfd3f7a691` | `match-001` | 6 | 172 | 172 | 0 |
| `2026-11-28_16-52-01_session-2729b69967cb467f8808bfbb69b31b06` | `match-001` | 4 | 101 | 101 | 0 |

Each table row is a complete recorded match. Unit tests provide additional transition and reconciliation coverage across cases not present in those matches.

## Stage 6.2: purchase-frame synchronization

`DeployPlanner` now sends the existing pre-purchase and post-purchase screenshots to `GameStateObserver`. Post-purchase frames are read before the verifier result is reconciled, and the transaction is saved before the planner can start another purchase. The planner passes its existing phase, elixir, shop-card, and unit-count reads into the observer so it does not repeat the more expensive board scan. Field and bench readers still inspect the same screenshot. Repeated or out-of-order `frame_id` values are not processed as new observations, and the next purchase closes any previous unlinked purchase window.

A confirmed purchase is linked only when the before/after observations show one unique newly occupied position. If the post-action frame is obscured, several positions change, or a merge is possible, the action stays unlinked. An inferred identity remains attached to the same continuously observed instance beyond the short visual-name hysteresis window. A disappearance, replacement, conflicting visual name, or later action that makes attribution ambiguous removes the historical link. Historical names remain distinct from visual names and do not enable sale, movement, or merge readiness.

The terminal state block lists occupied field cells and all five bench slots. `Empty`, occupied `Unknown`, and `Uncertain` remain distinct. Names show `[visual]` or `[history]`; stars appear only when observed. In battle, FIELD is labeled as the last saved deploy formation. The block is emitted when its visible text changes; the JSONL diagnostics retain the full snapshots and confidence values.

### Recorded-session check

Session `session-ea952a78605d45ea80cbf4494401d795` contains 609 events and 101 saved PNGs. Replay processed the images in JSONL arrival order. The before run gave the observer only the outer-loop frames it had received before this change. The after run also delivered saved planner/verifier frames as they arrived and reused the verifier's board observations.

| Measure | Before | After |
| --- | ---: | ---: |
| Confirmed purchases | 8 | 8 |
| Linked confirmed purchases | 2 | 1 |
| Confirmed unlinked purchases | 6 | 7 |
| Final visually identified units | 0 | 1 |
| Final transaction-inferred units | 2 | 1 |
| Final unknown units | 4 | 5 |
| Conflicts | 0 | 0 |
| Terminal state blocks in replay | 15 | 28 |
| Frames passed to the observer | 77 | 100 |
| Missing saved PNGs | 0 | 0 |

The lower linked count is deliberate: inspection of the original screenshots showed that two old links were assigned after later actions. The Musketeer purchase (`action-000002`) is now linked to the unique new occupant at field cell 17 in frame 6. The Barbarian purchase (`action-000003`) remains unlinked: frame 4 already shows a Barbarian at cell 2, and frame 7 shows a merge effect there without a unique new position. Later Boss Bandit and Knight purchases also remain unlinked when their own before/after frames do not establish a new position. The frame-89 bench crop independently confirms a visually recognized Knight.

The field reader loaded 20 field templates and the bench reader loaded 22 templates from the project on D:. `templates/empty_bench.png` also loaded. There is no `musketeer.png` in either template directory, and no `boss_bandit.png`; the shop can recognize these names, but the field and bench template readers cannot. On the original frame-6 crop, the best available field template scored 0.411, with a 0.410 runner-up. For the existing Barbarian template, field scores ranged from 0.740 to 0.901 on frames 4–8, below the 0.930 single-template threshold; the corresponding bench-template scores were 0.732–0.793, below the 0.840 cross-template threshold. The missing templates and mismatched in-game poses explain the weak visual naming; no thresholds or models were changed. Local crop/reference sheets are in `.superpowers/sdd/2026-11-29-stage-6_2/` and are not part of the commit.

On the 22 unique action-frame IDs in the purchase replay, `FieldReader` averaged 42 ms, `BenchReader` 9 ms, and the full observer call 52 ms; the observer made no `BoardReader` calls for these frames. The recorded verifier averaged 2,123 ms per purchase, and the original attempt-to-result interval averaged 2,124 ms (p95 2,731 ms). The new field/bench pass adds about 52 ms to an action frame and uses no additional ADB capture. The original session recorded eight long iteration pauses, from 5.3 to 11.1 seconds; replay does not change those historical measurements.

The complete suite passed with 270 tests. No geometry, action coordinates, purchase choices, collection behavior, dependencies, or ML artifacts changed. Names without templates, stars, and some confirmed purchases remain unknown by design.

Known limits: unit-star recognition is not currently available in the field/bench readers, so stars generally remain unknown; `unit_limit` is reported as `null` because no limit detector exists; field/bench visual identity depends on the configured local templates. These limits preserve uncertainty rather than fabricating values.

## Future YOLO integration: fixed field objects

The YOLO target_dummy class represents a stationary obstacle, not a controllable unit. When present, its cell is occupied and cannot be used as a deployment destination; track its presence during the match. Exclude it from sale, movement, and merge candidates; do not count it as a purchased character copy, in star calculations, or in army composition. Do not assume that it consumes the army limit. Track whether it is present during the match.

At match start, the field already contains a random character granted without a purchase. Once YOLO is trained and integrated, register that visual detection as a separate initial unit instance. Do not invent a purchase transaction or elixir cost for it. Keep this observation separate from the purchase ledger.

These are integration requirements only. Until the YOLO model is trained, do not change the live strategy or enable new game actions based on these detections.

Run the project suite with:

```powershell
.venv-ml\Scripts\python.exe -m unittest discover -s tests -q
```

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

Known limits: unit-star recognition is not currently available in the field/bench readers, so stars generally remain unknown; `unit_limit` is reported as `null` because no limit detector exists; field/bench visual identity depends on the configured local templates. These limits preserve uncertainty rather than fabricating values.

Run the project suite with:

```powershell
.venv-ml\Scripts\python.exe -m unittest discover -s tests -q
```

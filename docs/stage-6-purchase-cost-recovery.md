# Stage 6.7.1 — Purchase Cost and Identity Recovery

## Scope and source evidence

This review used the fresh session `session-2151f171d08e4364b7de4c02f64d580e` and the two requested Nov 29 recordings. The fresh metadata identifies the requested base revision `fb556753951a7f1a0a4df529c173a04fd0677ae0`, 900×1600 frames, and state observation enabled. Its JSONL has 1,341 events, 207 saved frames, 20 buy attempts, 17 originally confirmed actions, 3 originally unknown actions, 27 `identity_history_preserved`, 18 `identity_visual_confirmed_history`, and 10 `long_iteration_pause` events. These counts agree with `summary.json`.

The original PNGs were read again in frame order. The replay loaded every saved PNG in each session; the fresh session had 205 deploy/battle frames and 2 search/loading frames that were counted as loaded but not passed to `GameStateObserver`. Recomputed observations, not the stored verification statuses, were passed to `ActionVerifier` and the state tracker.

## Three original UNKNOWN purchases

| Action | Original evidence | Re-read evidence | Result |
| --- | --- | --- | --- |
| `action-000009` Musketeer, frames 53→55 | Fallback 3; elixir 3→2; shop changed; own-unit count increased | Badge reads 3 directly; actual delta is still 1 | Remains `UNKNOWN`. The recording does not explain the extra elixir change or tie the new field observation to this purchase safely. |
| `action-000020` Mini P.E.K.K.A, frames 107→109 | Fallback 3; elixir 6→1; shop changed; occupied bench slot 0 appeared | Original badge visibly reads 5; re-read OCR returns 5 directly; delta is 5 | `CONFIRMED`, linked to the new historical Mini P.E.K.K.A instance at bench slot 0. Its visual identity remains unresolved because no Mini P.E.K.K.A bench template exists. |
| `action-000028` Princess, frames 180→182 | Fallback 4; elixir 6→4; shop changed | Original badge visibly reads 2; re-read OCR returns 2; delta is 2 | `CONFIRMED`, but remains unlinked. No new position or star change proves whether the existing Princess merged. |

The purchase verifier still requires independent evidence. A fallback mismatch can confirm only when elixir decreased, the shop changed, and the observed own-unit count increased. A directly recognized price mismatch remains `UNKNOWN`; shop refresh or elixir decrease alone never confirms a purchase. Results now record expected cost, cost source, observed elixir delta, additional evidence, and reason.

## Shop price audit

Each row below records the configured fallback and one price read from the named original screenshot. A single observed offer is not treated as a base price. Where the reader used fallback, the badge was inspected in the local contact sheet. No fallback value was changed: screenshots show changing offers, while the exact modifier or special-card variant is not consistently recorded. Supercell distinguishes Merge Tactics Golden Elixir from normal Clash Royale elixir and documents season-specific balance changes, modifiers, discounts, and 5-Elixir Supers ([mode rules](https://support.supercell.com/clash-royale/en/articles/merge-tactics-8.html), [launch cost tiers and modifiers](https://supercell.com/en/games/clashroyale/blog/release-notes/new-game-mode-merge-tactics/), [Season 9 balance](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-9-balance-changes/), [Season 7 balance](https://supercell.com/en/games/clashroyale/blog/news/merge-tactics-season-7-balance/), [Season 8 roster](https://supercell.com/en/games/clashroyale/blog/news/merge-tactics-season-8/)).

| Unit | Fallback | Observed offer | Official base confirmed in reviewed sources | Difference and action |
| --- | ---: | ---: | ---: | --- |
| Archer | 2 | 2 (fresh 130) | 2 | Matches; keep. |
| Archer Queen | 5 | 4 (fresh 207) | 5 | Offer differs; variant/modifier unknown; keep. |
| Baby Dragon | 4 | 3 (1d3f 64) | — | Offer differs; base not independently confirmed; keep. |
| Bandit | 4 | 3 (fresh 27) | 4 | Offer differs; variant/modifier unknown; keep. |
| Barbarian | 2 | 2 (ea95 86) | 2 | Matches; keep. |
| Bomber | 2 | 2 (fresh 84) | 2 | Matches; keep. |
| Boss Bandit | 5 | 4 (ea95 82) | — | Offer differs; base not independently confirmed; keep. |
| Dark Prince | 5 | 5 (1d3f 25) | — | Matches this offer; base not independently confirmed; keep. |
| Dart Goblin | 3 | 2 (fresh 179) | 3 | Offer differs; season history supports base 3; keep. |
| Firecracker | 2 | 2 (fresh 186) | — | Matches; base not independently confirmed; keep. |
| Giant | 4 | 3 (fresh 107) | 4 | Offer differs; Season 9 raised base to 4; keep. |
| Giant Skeleton | 3 | 3 (fresh 186) | 3 | Matches; keep. |
| Goblin Cage | 4 | 3 (fresh 129) | — | Offer differs; base not independently confirmed; keep. |
| Goblin Demolisher | 3 | 3 (ea95 81) | — | Matches; base not independently confirmed; keep. |
| Goblin Machine | 4 | 4 (fresh 179) | 4 | Matches; keep. |
| Golden Knight | 5 | 4 (1d3f 42) | 5 | Offer differs; variant/modifier unknown; keep. |
| Hog Rider | 5 | 5 (ea95 86) | — | Matches; base not independently confirmed; keep. |
| Knight | 2 | 2 (ea95 81) | 2 | Matches; keep. |
| Magic Archer | 3 | 2 (1d3f 21) | — | Offer differs; base not independently confirmed; keep. |
| Mega Knight | 4 | 5 (fresh 27) | 4 | Offer differs; a Super is a possible explanation, not proven from this recording; keep. |
| Mini P.E.K.K.A | 3 | 5 (fresh 7) | 3 | Offer differs; Super/variant is possible; this direct price fixed action 20; keep. |
| Musketeer | 3 | 3 (ea95 86) | — | Matches; base not independently confirmed; keep. |
| Princess | 4 | 2 (fresh 106) | 4 | Offer differs; variant/modifier unknown; keep. |
| Royal Ghost | 3 | 2 (fresh 84) | 3 | Offer differs; Season 8 lists base 3; keep. |
| Royal Giant | 3 | 3 (fresh 72) | 3 | Matches visually; this reader fell back on the frame; keep. |
| Skeleton King | 5 | 4 (fresh 187) | 5 | Offer differs; variant/modifier unknown; keep. |
| Spear Goblin | 2 | 2 (1d3f 25) | 2 | Matches; keep. |
| Valkyrie | 3 | 3 (1d3f 116) | 3 | Matches visually; this reader fell back on the frame; keep. |
| Witch | 4 | 3 (fresh 207) | — | Offer differs; base not independently confirmed; keep. |

The visible non-fallback prices were recognized from the original badge crop after the ROI correction. For Royal Giant and Valkyrie, the reader still fell back, but the screenshot badge itself shows 3. The separate local proof image `docs/evidence/price-audit-29.png` contains all 29 original badge crops and labels.

## Reader and field fixes

`COST_BADGES` started 8 pixels too low, clipping the upper edge of the cost digit. The existing matcher then rejected the clipped glyph and used `unit_costs`. Moving the top edge up by 8 pixels fixed direct reads for the recorded Mini P.E.K.K.A 5, Princess 2, and Musketeer 3 examples; card-name matching was not changed. A recorded-frame regression test covers those three reads.

The field miss was reproducible at fresh frame 220. The lower-left Musketeer and its blue bar are visible, but the bar begins at y=1186 just below the old field-bar ROI boundary y=1185. The reader also projected all bars in the same direction, away from this lower-edge cell. The ROI now includes a 12-pixel margin; the reverse projection is accepted only for `camp[3,0]` when the calibrated cell polygon contains enough non-grass visual support. This leaves the 20-cell geometry and action coordinates unchanged and does not mark the empty-looking lower-left cells in frames 29, 54, or 108 as occupied. The recorded frame regression requires six occupied cells at frame 220.

After this field fix, the fresh raw-frame replay first gains the lower-left instance at frame 187 and retains it through frame 220. The recorded frame reports 6 occupied, 6 empty, and 8 unknown cells. No name is inferred from occupancy alone; historical attribution depends on the confirmed transaction. The local Mini P.E.K.K.A crops were compared with existing Mega Knight and P.E.K.K.A templates. There is no Mini P.E.K.K.A reference and no independent positive example in these three recordings, so no production template was added.

## Replay and identity results

| Session | Saved PNGs loaded | Base verifier | Updated verifier | Field occupancy changes vs base |
| --- | ---: | --- | --- | --- |
| `session-2151f171d08e4364b7de4c02f64d580e` | 207/207 | 17 confirmed, 3 unknown | 19 confirmed, 1 unknown | Lower-left cell 15 becomes occupied from frame 187 through the end; no other occupancy changes. |
| `session-ea952a78605d45ea80cbf4494401d795` | 101/101 | 8 confirmed, 5 unknown, 1 interrupted | 8 confirmed, 5 unknown, 1 interrupted | None. |
| `session-1d3f4b73aec24824abc01eb3b756b390` | 104/104 | 8 confirmed, 2 unknown | 9 confirmed, 1 unknown | None. |

The updated raw replay confirms Mini P.E.K.K.A and Princess using directly reread prices. Musketeer action 9 remains unknown. The current full replay attributes 14 transactions to historical unit instances (up from the preliminary 12), with no identity conflicts. At the end of `match-003`, it tracks 11 instances across 6 field cells and 5 bench slots; 10 have a known identity, including Mini P.E.K.K.A at bench slot 0 and Musketeer at field cell 15. Three still-unidentified instances remain across the overall fresh-session state. No false identity links were found.

## Pause measurements

The ten `long_iteration_pause` intervals total 74,798 ms. The same recording separately measured 531 ms of ADB command time, 13,841 ms of purchase-frame capture time, and 11,784 ms of recognition time across 20 purchases. Those are measured components, not a full allocation of the loop intervals. GameState, field, bench, logging, other screenshots, and deliberate waits were not timed separately, so the remaining time cannot be attributed safely. No delay optimization or change to stale-frame protection was made.

## Local visual evidence

Locally generated inspection artifacts are kept under `docs/evidence/` and are not staged with the code: `price-audit-29.png`, `mini-pekka-field-replay.png`, `mini-pekka-bench-crops.png`, `mini-pekka-template-comparison.png`, `musketeer-field-diagnostic.png`, and `musketeer-field-candidate-crop.png`. They are derived inspection images; the source recordings remain local and are not included in the commit.

# Stage 6.6: enhanced field and bench identity evaluation

## Decision

No runtime identity change is made from this evaluation. A small expanded template set recognized one independent Musketeer that the baseline left unnamed, but it also invalidated transaction-based purchase links during full replays. The historical DINOv2 bench result is a small improvement on one holdout and has no field evaluation. Neither result is sufficient to enable the new identity paths safely.

No field geometry, coordinates, thresholds, strategy, economy, shop recognition, dependencies, or ML runtime were changed. Experimental crops and replay helpers remain in the ignored local `.superpowers/sdd/2026-11-29-stage-6_2/identity_review/` directory; none are shipped as templates.

## Evidence and method

The current readers have 20 field PNGs covering 17 of the 29 catalog identities and 22 bench PNGs covering 16. The remaining files include legacy or alternate-pose references and do not add unique catalog coverage.

For prototype B, I reviewed original saved screenshots and candidate crops alongside the purchase-localization results. I retained a field Musketeer from training recording `session-2729b69967cb467f8808bfbb69b31b06`, match 006, action 86, and a field Boss Bandit from that recording's match 017, frame 1917. I also reviewed a bench Musketeer from match 006, action 86. A historical Musketeer screenshot from `session-ea952a78605d45ea80cbf4494401d795` was used only as an evaluation/reference image, not as a template. All training crops came from a distinct recording from the independent field replay.

Purchase positions use legacy IDs in `grid_positions.json`; prototype review mapped them through `legacy_cell_id` before comparing them with active reader positions. This prevented false cell associations in the review overlays. Candidate crop review rejected unclear or contaminated examples; no manually assigned holdout labels were added.

| Variant | Full session replay or holdout | Result |
| --- | --- | --- |
| A: current FieldReader and BenchReader | `session-ea952a78605d45ea80cbf4494401d795`, 100 processed frames | 8 confirmed purchases; 1 linked and 7 unlinked; 1 visual, 1 history-inferred, 5 unknown final units; 0 conflicts. First Musketeer linked to field cell 17 by transaction history; first Barbarian remained unlinked. |
| B: A plus two field prototypes and one bench Musketeer prototype | Same session | 8 confirmed purchases; 0 linked and 8 unlinked; 1 visual, 0 history-inferred, 6 unknown final units; 0 conflicts. The Musketeer no longer remained transaction-linked. |
| A | Independent `session-1d3f4b73aec24824abc01eb3b756b390`, 103 processed frames | 8 confirmed purchases; 7 linked and 1 unlinked; 3 visual, 6 history-inferred, 1 unknown final unit; 1 conflict. |
| B | Same independent session | 8 confirmed purchases; 6 linked and 2 unlinked; 4 visual, 5 history-inferred, 1 unknown final unit; 1 conflict. B named one independent Musketeer visually, where A did not, but its Musketeer purchase changed from linked to unlinked. This is one unit across repeated frames, not multiple independent examples. |

The field-only B replay reproduced the transaction-link regression, so it was not caused by the additional bench template. In the existing tracker, a later visual identity can replace a transaction-inferred identity; `_reconsider_inferred_transactions()` then removes the historical link if the unit's stable name no longer matches the purchase. The additional references therefore affect temporal reconciliation, not only naming coverage. Fixing that interaction would be a separate behavior change requiring targeted tests and broader replay evidence.

## DINOv2 and combined evidence

Variant C is the existing offline DINOv2 prototype benchmark, not a production reader. On its historical independent bench holdout (53 frames, 61 occupied positions, 60 named-truth objects), the active template reader got 45/60 correct with no wrong labels; DINOv2 got 47/60 with no wrong labels. That is two additional correct labels (+3.3 percentage points on named objects), with 13 rather than 15 missed. On the two identities shared by both methods, the classic reader got 29/31 and DINOv2 26/31. DINOv2 averaged 5.923 ms per crop on CUDA and used a recorded peak of about 137 MB VRAM. This result is bench-only and too small and mixed to justify adding an ML dependency or runtime path; no independent field identity labels exist for it.

Variant D is the existing combination of transaction evidence and temporal consistency with visual readers. Baseline replays show it can preserve a uniquely localized purchase identity while leaving ambiguous additions unknown: in the target replay it linked the first Musketeer and kept the first Barbarian unlinked. Prototype B did not preserve that outcome. Therefore the measured visual gain is not accepted as a net improvement to the combined observer.

## Verification and limits

The full saved-frame replays decoded every eligible frame in the two evaluated sessions: 100/100 for the target session and 103/103 for the independent session, with no missing PNGs. No real matches were used. The existing unit suite passed: 285 tests.

Run the suite with:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The sample count for prototype B is intentionally reported as one independent Musketeer instance, not as the number of repeated frames. Prototype Boss Bandit and bench Musketeer references did not establish a separate positive result in these full session replays. Existing holdout sources provide little or no field ground truth; no broad field accuracy estimate is claimed.

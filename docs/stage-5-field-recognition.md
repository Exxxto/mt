# Stage 5: Observational battlefield recognition

## Scope

`core/field_reader.py` reads the player's 18 camp cells from an existing 900×1600 screenshot. It is enabled only with `--observe-field`, which also enables diagnostics. The observer writes `field_observation` events and never passes observations to `RunState`, `GameLogic`, `DeployPlanner`, or other strategy code. It reuses the screenshot already held by the main loop and does not capture another frame.

## Measured geometry

The field geometry comes from `grid_positions.json`; the observer loads entries named `camp[...]` and excludes the five separate bench cells. Coordinates below are `(x, y)` pixel centers:

| Row | Cell centers |
| --- | --- |
| 0 | (286,883), (376,886), (470,884), (561,888), (653,884) |
| 1 | (331,953), (425,943), (519,949), (614,953) |
| 2 | (289,1014), (377,1012), (470,1015), (569,1017), (661,1012) |
| 3 | (331,1083), (431,1088), (518,1085), (612,1086) |

The overlapping cell rectangles in `grid_positions.json` are preserved. Their placement was checked against frames from several recorded matches and phases. The positions align across those recordings; battle effects can still cover the cells.

## Recognition rules

- Blue and red horizontal components are extracted with OpenCV color masks, a horizontal morphology filter, and shape/area limits. Each candidate is assigned to its nearest cell only when its anchor is within 36 pixels.
- A bar alone is not enough: visible non-grass pixels must also support a model in that cell. Blue bars can mark own units. Red bars in deploy phase are treated as ambiguous; red bars in battle can mark enemy units.
- A cell is called empty only when at least 97% of its interior matches the green turf range. Ambiguous cells remain `unknown`, including battle-effect and overlap cases.
- Unit identity is reported only when field-template similarity passes conservative thresholds; an additional bench-template match can corroborate a lower field score. Stage 5 does not use the DINOv2 research model. Stars are always `None` because the recordings do not establish a reliable star label.
- The output includes per-cell occupancy, ownership, optional identity, confidence, method, and an unknown reason. `FieldObserver` records every observation and logs the first summary or a changed state.

## Offline check

A manual holdout check used one deploy frame from each of four distinct matches in the `2026-11-28_11-46-39` recording session. Each selected source frame visibly contained two units on the camp and two units on the bench; the bench units were excluded from the expected camp labels. The 72 camp-cell labels were checked against the original screenshots.

| Measure | Result |
| --- | ---: |
| Occupied cells | 8/8 detected; 0 false positives; precision 100%, recall 100% |
| Cell states across 72 cells | 42 empty, 22 unknown, 8 occupied |
| Ownership among detected occupied cells | 8/8 own |
| Known unit identities / stars | 0 / 0 |
| Reader time, 240 repeated reads over the four frames | mean 21.33 ms, p95 25.16 ms, max 35.83 ms |

This is a small manually reviewed sample, not a broad accuracy guarantee. It validates occupancy on those four frames only; identity coverage remains unproven. Timings were measured on the local Windows Python/OpenCV environment and vary with hardware and frame content.

## Run

```powershell
python bot.py --observe-bench --observe-field
```

Review the resulting `field_observation` events in the diagnostics recording. The observer remains disabled by default. No new model dependencies or ML runtime changes were added.

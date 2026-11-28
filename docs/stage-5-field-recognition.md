# Stage 5: Observational battlefield recognition

## Scope

`core/field_reader.py` reads the player's 18 camp cells from an existing 900×1600 screenshot. It is enabled only with `--observe-field`, which also enables diagnostics. The observer writes `field_observation` events and never passes observations to `RunState`, `GameLogic`, `DeployPlanner`, or other strategy code. It reuses the screenshot already held by the main loop and does not capture another frame.

## Screen geometry and localization

The field geometry comes from `grid_positions.json`; the observer loads entries named `camp[...]` and excludes the five separate bench cells. Coordinates below are `(x, y)` pixel centers:

| Row | Cell centers |
| --- | --- |
| 0 | (286,883), (376,886), (470,884), (561,888), (653,884) |
| 1 | (331,953), (425,943), (519,949), (614,953) |
| 2 | (289,1014), (377,1012), (470,1015), (569,1017), (661,1012) |
| 3 | (331,1083), (431,1088), (518,1085), (612,1086) |

`grid_positions.json` remains the source of the 18 centers and the existing action coordinates are not changed. At reader initialization, the centers define a clipped nearest-center partition. Interior regions are hexagons; boundary regions are clipped to the measured camp extent. These polygons are the logical cell boundaries used for pixel sampling and object assignment. The original rectangles remain model-search crops for compatibility and are not drawn as cell boundaries.

Each `FieldCell` reports its projected polygon, center, legacy crop, model-search bounds, and health-bar-search bounds separately. The reader computes the fixed-camera partition once; it does not warp every frame. This is a screen-space calibration for the current 900×1600 capture and is not a transferable physical-plane calibration.

Health bars propose individual objects. A local non-turf component below the bar supplies a model bounding box and, when compact enough, a lower-center ground point. The ground point selects the cell when it agrees with the visible geometry. If the silhouette is merged or the point is ambiguous, the reader uses the calibrated bar-to-cell projection only when visible model support exists; a bar without model support stays `unknown`. Flying or heavily occluded objects may remain unknown when no reliable ground contact can be separated.

Cell identity is classified after occupancy and localization. Equal `unit_name` values in distinct cells are retained. Multiple bar components that resolve to one cell are deduplicated spatially within that cell. The reader does not clear identities globally by name.

## Recognition rules

- Blue and red horizontal components are extracted with OpenCV color masks, a horizontal morphology filter, and shape/area limits. The model below each bar is assessed in a separate search region; compact contact points can correct the health-bar projection before assignment to a polygon.
- A bar alone is not enough: visible model pixels below it must support an object. Blue bars can mark own units. Red bars in deploy phase remain ambiguous; red bars in battle can mark enemy units.
- A cell is called empty only when at least 99.5% of its polygon interior matches the green turf range. Effects, red highlights, overlaps, unsupported health bars, and incomplete silhouettes remain `unknown`.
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

The expanded Stage 5.1 review uses 30 screenshots sampled across 13 matches and seven recording sessions: 15 deploy and 15 battle frames. The 105 visible camp occupants were labeled from the original frames with cell-index overlays. The selection includes high and low occupancy, large and flying models, repeated unit appearances, overlaps, red highlights, and visible effects. The same labels were compared with the legacy reader loaded from the base commit.

| Cell-level result across 105 labeled occupants | Legacy | Stage 5.1 |
| --- | ---: | ---: |
| Confirmed occupied cells: correct / wrong / missed or unknown | 84 / 5 / 21 | 77 / 6 / 28 |
| Confirmed occupancy precision / recall | 94.4% / 80.0% | 92.8% / 73.3% |
| Cells with an assigned health-bar detection: correct / wrong / missed | — | 86 / 9 / 19 |
| Health-bar cell assignment precision / recall | — | 90.5% / 81.9% |
| States across 540 camp cells: occupied / empty / unknown | 89 / 273 / 178 | 83 / 243 / 214 |

On this sample, the new reader assigns two more labeled occupants to the right cell when unresolved bar-backed localizations are included, but it has four more wrong-cell assignments. Its confirmed-occupancy recall is lower because the new evidence rules leave more cases unknown. This is a measured tradeoff, not an overall accuracy improvement; ambiguous silhouettes, shadows, and effects need more work before relying on the reader for unattended decisions. The sample is offline and is not a broad reliability guarantee. The existing four-frame Stage 5 measurements above remain historical and are not the Stage 5.1 comparison.

Diagnostic overlays can be rendered without changing the source recordings:

```powershell
python -m utils.field_diagnostics recordings/<session>/frames/<frame>.png --phase deploy
```

Overlay colors are green for confirmed occupants, gray for empty cells, yellow for unknown cells, and red for rejected or conflicting evidence. Magenta boxes mark health bars, cyan boxes mark model regions, red crosses mark estimated ground points, and orange dots mark the point used for cell assignment. The polygon is the cell; search regions are not drawn as geometry.

The geometry and staged-detection approach follows board localization and separate occupancy/identity classification, while the contact-point principle adapts ground-plane player localization to this fixed camera. The chessboard grid and soccer field model are not copied literally.

- Wölflein and Arandjelović, [Determining Chess Game State from an Image](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321354/).
- Wölflein, [Chess recognition / chesscog](https://georg.woelflein.eu/blog/2021/chesscog/).
- Theiner et al., [Extraction of Positional Player Data From Broadcast Soccer Videos](https://openaccess.thecvf.com/content/WACV2022/papers/Theiner_Extraction_of_Positional_Player_Data_From_Broadcast_Soccer_Videos_WACV_2022_paper.pdf).
- OpenCV, [Homography tutorial](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html).

## Run

```powershell
python bot.py --observe-bench --observe-field
```

Review the resulting `field_observation` events in the diagnostics recording. The observer remains disabled by default. No new model dependencies or ML runtime changes were added.

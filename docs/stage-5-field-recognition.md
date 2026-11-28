# Stage 5: Observational battlefield recognition

## Approved final geometry

The Stage 5 experiment was approved with 20 cells. `config/field_geometry.json`
now stores its exact floating-point centers and vertices as four row-major rows
of five, with numeric IDs 0–19 and no A/B labels. The two new cells are the
leftmost cells in rows 1 and 3. The previous 18 field-search rectangles are
mapped to the new cells by row and horizontal screen position; the two new
cells use polygon bounds for field-reader search ROIs. `grid_positions.json`
and its action coordinates are unchanged. Historical diagnostics retain their
old `cell_id` strings; new observations also carry `cell_index` and an explicit
`legacy_cell_id` where one exists.

The section below records the earlier 18-cell calibration and its visual
evaluation. Its old overlays and holdout results remain historical artifacts;
they are not the active field geometry.

## Scope

`core/field_reader.py` reads the player's 18 camp cells from an existing 900×1600 screenshot. It is enabled only with `--observe-field`, which also enables diagnostics. The observer records `field_observation` events and does not pass observations to `RunState`, `GameLogic`, `DeployPlanner`, or strategy code. It reuses the screenshot already held by the main loop. The fixed action coordinates in `grid_positions.json` are unchanged.

## Stage 5.2 geometry calibration

The earlier `_cell_polygons()` used the centers of legacy search rectangles as if they were board-cell centers, then formed a Voronoi partition. Those rectangles are health-bar/model ROIs: their y positions sit about 60–70 pixels above the true hex centers. A Voronoi diagram can partition any point set, but it does not establish where the visible hex edges are. The old result misplaced the field boundary and lower row.

Calibration now uses explicit screen-space centers and vertices in [`config/field_geometry.json`](../config/field_geometry.json), measured from original, unannotated 900×1600 PNG frames. The observed own-side topology is 5–4–5–4; the horizontal half boundary is y=923. Cell centers, row-major:

| Row | Cell IDs | Centers `(x, y)` |
| --- | --- | --- |
| 0 | `camp[0,0]` … `camp[0,4]` | (287,953), (380,953), (473,953), (566,953), (659,953) |
| 1 | `camp[1,0]` … `camp[1,3]` | (333,1013), (426,1013), (519,1013), (612,1013) |
| 2 | `camp[2,0]` … `camp[2,4]` | (287,1073), (380,1073), (473,1073), (566,1073), (659,1073) |
| 3 | `camp[3,0]` … `camp[3,3]` | (333,1133), (426,1133), (519,1133), (612,1133) |

Each explicit hex has six stored vertices. The bottom row centers are y=1133 and bottom vertices y=1173, lining up with the lower edge of the playable grass area; this was checked separately in the source images. The map is a fixed-camera screen calibration, not a perspective transform. `grid_positions.json` remains available for legacy search/action ROIs; it is no longer used to infer polygon geometry.

### Geometry-only overlays

These contain only the 18 cell outlines, centers, row-major indices, and the half boundary. They do not include detections or search regions.

| Frame | Visual check | Overlay |
| --- | --- | --- |
| `000164.png` | Empty own half during battle | ![Calibrated hexes over an empty own half](field-calibration/empty-own-half.png) |
| `000046.png` | Deploy phase with highlighted cells | ![Calibrated hexes over highlighted deploy cells](field-calibration/highlighted-deploy.png) |
| `000489.png` | Units in front and back rows | ![Calibrated hexes over front and back rows](field-calibration/front-and-back-rows.png) |

To recreate them from the local source PNGs:

```powershell
python -m utils.render_field_geometry <frame.png> --output-dir docs/field-calibration
```

## Localization and evidence

The legacy reader remains the production occupancy path because it scored better than the experimental ground-contact assignment on the existing 30-frame holdout. Its historical health-bar anchor (`bar centroid + 23 px`) is retained as an empirical lookup for that detector only; it is not used to define cell centers, polygons, vertices, or the half boundary, and is not asserted as a universal model-ground offset. Cell geometry and health-bar/model search areas are represented independently.

The ground-contact prototype used the visible body footprint below a bar and tested its bottom-center point against the explicit polygons. It scored 56 correct, 11 wrong, and 49 missed/unknown across the 105 labeled occupants (83.6% precision, 53.3% recall), so it was rejected as the active occupancy method. The retained bar-anchor method reproduces Stage 5.0 on this sample. The sample's original per-cell labels remain the ground truth; they were visually checked against the calibrated cells rather than replaced with detector output.

| Method | Deploy correct / wrong / missed | Deploy precision / recall | Battle correct / wrong / missed | Battle precision / recall | All correct / wrong / missed | All precision / recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 5.0 legacy baseline | — | — | — | — | 84 / 5 / 21 | 94.4% / 80.0% |
| Stage 5.1 proposed assignment | 57 / 3 / 10 | 95.0% / 85.1% | 20 / 3 / 18 | 87.0% / 52.6% | 77 / 6 / 28 | 92.8% / 73.3% |
| Stage 5.2 retained detector + explicit geometry | 61 / 1 / 6 | 98.4% / 91.0% | 23 / 4 / 15 | 85.2% / 60.5% | 84 / 5 / 21 | 94.4% / 80.0% |
| Ground-contact prototype (rejected) | not retained by phase | — | not retained by phase | — | 56 / 11 / 49 | 83.6% / 53.3% |

There are 67 deploy and 38 battle labels (105 total) from 30 frames across 13 matches and seven recording sessions. “Correct” means an occupied label assigned to its correct cell; “wrong” is an occupied prediction in the wrong/unlabeled cell; “missed” is a labeled occupied cell not predicted occupied. Precision is correct / (correct + wrong), and recall is correct / labeled occupants. Results are split by phase for the retained detector. The experimental aggregate is reported only to show why it was rejected.

The fixture labels occupancy by visible camp cell, not managed roster size. UI placement counters and visible in-battle silhouettes can disagree because summons, temporary effects, overlapping models, or combat motion appear in frames; no additional silhouettes were counted as controlled units without evidence, and the UI counter was not used to rewrite cell labels. Uncertain visual support remains unknown under the reader's rules.

## Technical references

- [TFT-OCR-BOT](https://github.com/jfd02/TFT-OCR-BOT) uses screenshot crops and coordinate-defined UI regions in its OCR and arena code. This is a useful fixed-layout reference, but its ROI coordinates do not prove this board's hex boundaries.
- [TFT-Copilot](https://github.com/ZhongliangGuo/TFT-Copilot) uses local ONNX screenshot recognition and documents an exact 1920×1080 capture requirement for its fixed HUD coordinates. Its approach confirms the need to bind screen geometry to a known resolution; this project instead stores calibrated cell vertices for 900×1600.
- [tft-advisor](https://github.com/ndh0408/tft-advisor) is a read-only Overwolf overlay that consumes live game state and separates its decision engine from UI. That reduces its need for screenshot-based board localization; its state source differs from this image-only observer.
- [KataCR](https://github.com/wty-yy/KataCR) combines computer vision and reinforcement learning for Clash Royale. Its game differs, but it is a reference for keeping visual interpretation distinct from downstream policy; no model or strategy changes were needed here.
- [Red Blob Games' hex-grid guide](https://www.redblobgames.com/grids/hexagons/) and [implementation notes](https://www.redblobgames.com/grids/hexagons/implementation.html) explain hex coordinate systems, screen conversion, and layouts including stretched/squashed hexes. The useful principle here is to make the screen layout explicit. This 18-cell fixed board is stored as measured polygons rather than generated from an assumed regular grid.

## Recognition rules

- Blue and red horizontal components are extracted with OpenCV color masks and shape/area limits. The retained detector maps bar anchors through its legacy reference lookup; explicit polygons are used for cell geometry and turf sampling.
- A bar without visible model support remains unknown. Blue bars can mark own units. Red bars in deploy remain ambiguous; red bars in battle can mark enemy units.
- A cell is empty only when at least 99.5% of its polygon interior matches the green turf range. Effects, overlap, unsupported bars, and incomplete silhouettes remain unknown.
- Identity is reported only when field-template similarity passes conservative thresholds; a bench-template match can corroborate a lower field score. DINOv2 is not used. Stars remain `None` because the recordings do not establish a reliable star label.
- Equal `unit_name` values in different cells are retained. Multiple bar components resolving to one cell are deduplicated.

## Run

```powershell
python bot.py --observe-bench --observe-field
```

The observer is disabled by default. No new model dependency was added.

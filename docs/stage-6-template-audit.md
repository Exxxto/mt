# Stage 6.3: Visual template audit

Audit date: 2026-11-29. Repository baseline: `d234c7f`; work began on `main` at `e1c070e`.

## Findings and repairs

`FieldReader` loads every PNG in `templates/field` and `templates/bench`. It uses field templates first and consults bench templates as a corroboration path. `BenchReader` loads every PNG in `templates/bench` and uses `templates/empty_bench.png` for occupancy. The readers do not load `templates/units`.

`BoardReader`/`CardIdentifier` use all 39 entries in `ART_MAP` from `debug_images/cards/raw`. All 39 mapped files are present. The SIFT/RANSAC/CLAHE shop library is active and was not changed.

The `templates/units` folder is a legacy card-art library (`utils/card_sync.py`); it is not the model library used by either field or bench recognition. Visual inspection found three incorrect portraits: `dark_prince.png` showed a menu number, `ram_rider.png` showed a battle button, and `electro_wizard.png` showed Baby Dragon. Replaced those three files with the corresponding correctly named originals already present in `debug_images/cards/raw`. This preserves the existing file names and does not change recognition behavior. The dim Firecracker portrait is correctly named but low-brightness; it is legacy and inactive, so it was left alone.

No field/bench references were retained. A Musketeer crop was tested from the clear model in recording `session-ea952a78605d45ea80cbf4494401d795`, frame 8; frame 6 showed the same unit during its confirmed purchase. Although the crop matched its source frame, replay with it lost the unique Musketeer purchase link (0/8 linked versus 1/8 with the original templates) and produced no increase in visual identities. The candidate was removed. This demonstrates why the purchase name and a single-frame match were not sufficient validation. No trustworthy Boss Bandit crop was established either. No thresholds were changed.

## Active-template inventory

| Library | Files before → after | Unique identities after | Notes |
| --- | ---: | ---: | --- |
| `templates/units` | 34 → 34 | 34 | Legacy card art; three wrong images repaired; not read by runtime recognizers. |
| `templates/field` | 20 → 20 | 20 | No candidate passed the recorded-session replay check. |
| `templates/bench` | 22 → 22 | 20 | Two extra Valkyrie poses share the same logical identity. |
| `debug_images/cards/raw` | 39 → 39 | 39 mapped | All 39 `ART_MAP` paths exist; shop cards unchanged. |

The field and bench sheets show real in-game models with varied scales and crops. They are small, compressed captures (field 42–62×60–82 px; bench 38–68×58–98 px), but no clearly mislabeled images were found in either active model library. Multiple existing images are close to the model bounds and include a small amount of ground/shadow. No common resize or crop was applied. Musketeer and Boss Bandit remain missing from both active libraries. Bench remains at 20 identities.

## November Season 11 roster coverage

The official November troop-pool graphic lists 29 entries across Clan, Noble, Goblin, Undead, Superstar, Mini and Rider traits. The official notes say the November rotation began October 27 and brought Super Hog Rider and Super Dark Prince back while two Boss Supers left. Source: [Supercell November changes](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-11-november-changes/).

Coverage marks: ✓ file/class is present; — absent. “Tier” is the class's current local entry in `config/season_tier.json`, not a claim that the file reflects the complete November troop pool. Strategy, costs and tier values were not edited.

| November pool identity | Shop art | Unit art | Field | Bench | Local tier |
| --- | :-: | :-: | :-: | :-: | --- |
| archer | ✓ | ✓ | ✓ | ✓ | B |
| archer_queen | ✓ | ✓ | ✓ | ✓ | C |
| baby_dragon | ✓ | — | — | — | B |
| bandit | ✓ | ✓ | ✓ | ✓ | B |
| barbarian | ✓ | ✓ | ✓ | ✓ | B |
| bomber | ✓ | ✓ | ✓ | ✓ | B |
| boss_bandit | ✓ | ✓ | — | — | S |
| dark_prince | ✓ | ✓ | — | — | — |
| dart_goblin | ✓ | ✓ | ✓ | ✓ | C |
| firecracker | ✓ | ✓ | — | — | C |
| giant | ✓ | ✓ | — | — | C |
| giant_skeleton | ✓ | ✓ | ✓ | ✓ | C |
| golden_knight | ✓ | ✓ | ✓ | ✓ | S |
| goblin_cage | ✓ | ✓ | — | — | D |
| goblin_demolisher | ✓ | ✓ | — | — | D |
| goblin_machine | ✓ | ✓ | ✓ | ✓ | D |
| hog_rider | ✓ | ✓ | — | — | — |
| knight | ✓ | ✓ | ✓ | ✓ | A |
| magic_archer | ✓ | ✓ | — | — | C |
| mega_knight | ✓ | ✓ | ✓ | ✓ | A |
| mini_pekka | ✓ | ✓ | — | — | A |
| musketeer | ✓ | ✓ | — | — | B |
| pekka | ✓ | ✓ | ✓ | ✓ | S |
| princess | ✓ | ✓ | ✓ | ✓ | B |
| royal_ghost | ✓ | ✓ | ✓ | ✓ | C |
| royal_giant | ✓ | ✓ | — | — | A |
| skeleton_king | ✓ | ✓ | ✓ | ✓ | S |
| spear_goblin | ✓ | ✓ | ✓ | ✓ | C |
| valkyrie | ✓ | ✓ | ✓ | ✓ | A |
| witch | ✓ | ✓ | — | — | C |

Totals for this roster: shop 29/29; legacy unit art 28/29; field 17/29; bench 16/29. Field lacks Baby Dragon, Boss Bandit, Firecracker, Giant, Goblin Cage, Goblin Demolisher, Hog Rider, Magic Archer, Mini P.E.K.K.A, Musketeer, Royal Giant and Witch (12 names). Bench lacks the same 12 names.

The local tier list contains 35 names. Relative to the official 29-name November pool it contains six names not shown in the pool (`electro_giant`, `electro_wizard`, `executioner`, `goblin`, `monk`, `prince`) and omits the two Rider names (`dark_prince`, `hog_rider`). This is documented for follow-up; this audit did not alter strategy or tier data. `unit_costs` and `ART_MAP` each contain 39 names, including out-of-pool classes.

## Quality checks and measurements

All requested contact sheets were generated and visually reviewed locally:

- `contact-templates-units.jpg` (34 files)
- `contact-templates-field.jpg` (20 files)
- `contact-templates-bench.jpg` (22 files)
- `contact-debug_images-cards-raw.jpg` (39 files)

The sheets are local temporary review artifacts and are not part of the commit. They were rendered from source PNGs; small labels include each filename and source resolution.

No before/after shop recognition run was necessary because no shop asset or `ART_MAP` entry changed; the SIFT inputs and shop identifier are byte-for-byte unchanged. The three unit-art repairs are also outside runtime recognition. The retained field/bench recognizers are unchanged. The Musketeer candidate replay is the only controlled template experiment: the original library produced 1 visual unit, 1 transaction-inferred unit, 5 unknown units and 1 linked purchase; the candidate produced 1 visual unit, 0 transaction-inferred units, 6 unknown units and 0 linked purchases. It was rejected and removed. There is no independent, manually grounded Musketeer/Boss Bandit holdout set in the repository, so this audit does not claim an accuracy gain. The recorded Stage 6.2 baseline comparison in `docs/stage-6-game-state.md` concerns observer synchronization and is not a template-library A/B result.

On the same 22 unique action-frame IDs, the Stage 6.2 notes measured FieldReader at 42 ms, BenchReader at 9 ms and the observer at 52 ms. The existing benchmark after the audit measured 38.3 ms, 8.7 ms and 47.6 ms (22 IDs, no duplicates, zero BoardReader calls). The lower observer time is within run-to-run noise; the final library has no extra template and no code path changed.

## Limits and reproducibility

- No field/bench references were inferred from shop purchases. The Musketeer candidate failed the replay comparison and was removed; Boss Bandit localization was not sufficiently clear to crop.
- Existing field/bench templates are exact screenshot crops, so other animations, stars and camera/lighting changes may still reduce correlation. No validated new pose was available to retain.
- The PNGs in `recordings`, temporary contact sheets and model artifacts remain untracked and were not staged or published.
- No ML model was trained, dependency installed, match recorded, geometry/coordinates changed, strategy edited, or GameState rule changed.

The test suite baseline was 270 tests. This asset-only change adds no new behavior code or tests; all 270 existing tests were run. `git diff --check` was also run before publication.

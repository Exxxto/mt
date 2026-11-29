# Stage 6.4: Merge Tactics shop template library

## Scope and current roster

This stage builds an offline, visually verified reference set for actual Merge Tactics shop tiles. It does not modify gameplay, `CardIdentifier`, shop prices, elixir reading, strategy, or runtime decisions. The roster was cross-checked against [Supercell's Season 11 November changes](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-11-november-changes/), the existing `ART_MAP`, `templates/units`, `debug_images/cards/raw`, and local diagnostic recordings.

The November 2026 roster is 29 identities: `archer`, `archer_queen`, `baby_dragon`, `bandit`, `barbarian`, `bomber`, `boss_bandit`, `dark_prince`, `dart_goblin`, `firecracker`, `giant`, `giant_skeleton`, `goblin_cage`, `goblin_demolisher`, `goblin_machine`, `golden_knight`, `hog_rider`, `knight`, `magic_archer`, `mega_knight`, `mini_pekka`, `musketeer`, `princess`, `royal_ghost`, `royal_giant`, `skeleton_king`, `spear_goblin`, `valkyrie`, and `witch`. The older `ART_MAP` has 39 standard Clash Royale reference assets; it is not the current Merge Tactics roster. In particular, it has no accepted P.E.K.K.A shop image for this roster.

## Curated templates and provenance

The committed library is `templates/shop_library/verified/`: 29 identities × one light and one dim 120×150 PNG (58 total), plus `manifest.jsonl`. Each manifest row records review status, source session/match/frame/slot, crop bounds, cost/elixir, image brightness and sharpness, and the candidate's original identity score. The selected source frame and crop were opened and checked for store phase, card identity, exact bounds, neighboring UI, sharpness, and visible affordability state. All 29 pairs were re-opened together after selection. This includes the previously troublesome Dark Prince, Baby Dragon, Firecracker, Boss Bandit, and Musketeer; Ram Rider and Electro Wizard have no entries because they are not in the current roster.

`light` and `dim` refer to affordability (`cost <= elixir` is light), not different character art. The final selected light and dim examples were also compared visually and show the corresponding store overlay. Candidate `recorded_visual_state` is retained by the extractor because it can disagree with affordability.

## Extraction and exclusions

Run the reproducible candidate extractor with:

```powershell
python -m utils.shop_template_library --recordings recordings --output debug_images/experimental_shop_library/candidates
```

It reads deploy-phase `shop_observation` events, resolves their recorded frames, and crops the configured three 120×150 shop slots. It guards source paths, rejects pHash near-duplicates (Hamming distance ≤1), rejects blurry crops below its Laplacian threshold, and writes candidate PNGs, `manifest.jsonl`, `report.json`, and per-state contact sheets. New outputs remain `candidate_unverified`; the extractor never replaces the committed verified library.

The corpus contained 1,387 card observations: 763 unique sharp candidates saved, 624 near-duplicate observations rejected, and 0 rejected by the blur threshold. We visually inspected 174 additional candidate examples while selecting the final templates; 116 were not retained because repeated shop frames showed effectively the same art and crop. Twenty-four suspicious P.E.K.K.A-labeled crops were rejected after identity review; they showed other identities such as Mini P.E.K.K.A or identities outside the current pool. These figures describe separate review stages and are not intended to be summed as mutually exclusive categories.

## Visual review and local contact sheets

The selected examples were drawn from local original recordings only. We opened 50 corresponding 900×1600 source frames across multiple matches, plus all 174 inspected template-candidate crops. Each original screen was checked for stable deploy/shop phase, crop placement, occlusion, and transition artifacts. The final 58 files were then reopened as contact sheets. A separate manually labeled holdout of 119 shop tiles was visually checked independently of the extractor and `CardIdentifier` labels.

These contact sheets stay in the local ignored `debug_images` directory; source recordings and contact sheets are not committed:

- [Final light templates](../debug_images/experimental_shop_library/verified/best-light.jpg)
- [Final dim templates](../debug_images/experimental_shop_library/verified/best-dim.jpg)
- Light/dim comparison: [1](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-01.jpg), [2](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-02.jpg), [3](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-03.jpg), [4](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-04.jpg), [5](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-05.jpg), [6](../debug_images/experimental_shop_library/verified/comparisons/comparison-light-dim-06.jpg)
- Classic art vs actual shop crops: [1](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-01.jpg), [2](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-02.jpg), [3](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-03.jpg), [4](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-04.jpg), [5](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-05.jpg), [6](../debug_images/experimental_shop_library/verified/comparisons/comparison-old-new-06.jpg)
- [Rejected near-duplicate examples](../debug_images/experimental_shop_library/rejected-duplicates.jpg)
- [Rejected P.E.K.K.A candidates](../debug_images/experimental_shop_library/rejected-pekkacandidates.jpg)

The comparison sheets show that standard Clash Royale art has materially different framing/composition from shop cards, which confirms why a matching character name alone is insufficient.

## Independent evaluation

`tests/fixtures/shop-template-holdout.jsonl` contains 119 manually identity-labeled shop tiles from four matches. Every current identity appears at least once. The four matches were excluded from template selection. The availability tag uses the recording's cost/elixir values; it is used for light/dim breakdowns, not as the source of identity truth. Re-run the benchmark with:

```powershell
python -m utils.evaluate_shop_template_library --crop full --output debug_images/experimental_shop_library/evaluation-full.json
python -m utils.evaluate_shop_template_library --crop interior --output debug_images/experimental_shop_library/evaluation-interior.json
python -m utils.evaluate_shop_template_library --crop no_cost --output debug_images/experimental_shop_library/evaluation-no-cost.json
python -m utils.evaluate_shop_template_library --crop no_frame --output debug_images/experimental_shop_library/evaluation-no-frame.json
python -m utils.evaluate_shop_template_library --crop no_synergy --output debug_images/experimental_shop_library/evaluation-no-synergy.json
python -m utils.evaluate_shop_template_library --crop artwork --output debug_images/experimental_shop_library/evaluation-artwork.json
python -m utils.evaluate_shop_template_library --crop artwork_clean --output debug_images/experimental_shop_library/evaluation-artwork-clean.json
```

Model A uses the current standard-art `ART_MAP` with `CardIdentifier`. B uses the 58 verified shop crops as light/dim references. C chooses the higher-scoring result from A and B. Full-tile aggregate results (correct / wrong / unknown) were:

| Model | Correct | Wrong names | Unknown | Precision | Recall | Mean / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: existing library | 118 | 0 | 1 | 100.00% | 99.16% | 127.02 / 377.55 |
| B: shop templates | 114 | 5 | 0 | 95.80% | 95.80% | 16.61 / 24.96 |
| C: max-score A/B | 118 | 1 | 0 | 99.16% | 99.16% | 143.63 / 404.32 |

Per-class counts below are correct / wrong / unknown; `n` is the manually checked sample count.

| Identity | n | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| archer | 1 | 1/0/0 | 1/0/0 | 1/0/0 |
| archer_queen | 4 | 4/0/0 | 4/0/0 | 4/0/0 |
| baby_dragon | 5 | 5/0/0 | 5/0/0 | 5/0/0 |
| bandit | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| barbarian | 1 | 1/0/0 | 1/0/0 | 1/0/0 |
| bomber | 5 | 5/0/0 | 5/0/0 | 5/0/0 |
| boss_bandit | 4 | 4/0/0 | 4/0/0 | 4/0/0 |
| dark_prince | 2 | 2/0/0 | 2/0/0 | 2/0/0 |
| dart_goblin | 7 | 7/0/0 | 7/0/0 | 7/0/0 |
| firecracker | 1 | 1/0/0 | 1/0/0 | 1/0/0 |
| giant | 4 | 4/0/0 | 4/0/0 | 4/0/0 |
| giant_skeleton | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| goblin_cage | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| goblin_demolisher | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| goblin_machine | 9 | 9/0/0 | 9/0/0 | 9/0/0 |
| golden_knight | 2 | 2/0/0 | 2/0/0 | 2/0/0 |
| hog_rider | 7 | 7/0/0 | 7/0/0 | 7/0/0 |
| knight | 4 | 4/0/0 | 3/1/0 | 4/0/0 |
| magic_archer | 11 | 11/0/0 | 8/3/0 | 11/0/0 |
| mega_knight | 6 | 5/0/1 | 5/1/0 | 5/1/0 |
| mini_pekka | 1 | 1/0/0 | 1/0/0 | 1/0/0 |
| musketeer | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| princess | 7 | 7/0/0 | 7/0/0 | 7/0/0 |
| royal_ghost | 1 | 1/0/0 | 1/0/0 | 1/0/0 |
| royal_giant | 3 | 3/0/0 | 3/0/0 | 3/0/0 |
| skeleton_king | 6 | 6/0/0 | 6/0/0 | 6/0/0 |
| spear_goblin | 8 | 8/0/0 | 8/0/0 | 8/0/0 |
| valkyrie | 2 | 2/0/0 | 2/0/0 | 2/0/0 |
| witch | 3 | 3/0/0 | 3/0/0 | 3/0/0 |

By shop slot, A scored 39/39, 39/40 (one unknown), 40/40. B scored 38/39, 39/40, 37/40; all five false names occurred in dim offers. C scored 39/39, 39/40 (one wrong), 40/40. By availability, A scored 76/76 light and 42/43 dim (one unknown); B scored 76/76 light and 38/43 dim (five wrong); C scored 76/76 light and 42/43 dim (one wrong). The B mismatches are available in the reproducible JSON report, including frame and slot.

## Crop comparison and decision

All crop variants use the same 119-tile holdout. B results below are correct / wrong / unknown, with precision / recall and mean / p95 milliseconds.

| Shop crop sent to recognizer | B result | Precision / recall | Mean / p95 ms |
| --- | ---: | ---: | ---: |
| Full 120×150 tile | 114/5/0 | 95.80% / 95.80% | 16.61 / 24.96 |
| Interior `y=8:128, x=5:116` | 118/1/0 | 99.16% / 99.16% | 14.75 / 20.62 |
| No cost badge `x=35:120` | 115/1/3 | 99.14% / 96.64% | 11.54 / 16.25 |
| No outer frame `y=8:142, x=8:112` | 118/1/0 | 99.16% / 99.16% | 13.43 / 17.95 |
| No bottom synergy badge `y=0:123` | 116/3/0 | 97.48% / 97.48% | 13.92 / 20.32 |
| Centered artwork `y=18:125, x=5:118` | 118/1/0 | 99.16% / 99.16% | 11.40 / 15.74 |
| Artwork without most cost, frame and synergy `y=24:125, x=30:118` | 115/1/3 | 99.14% / 96.64% | 8.21 / 10.86 |

The broad artwork crop retained more useful identity detail than cutting to a smaller area, and it tied the interior crop on errors while running faster. However, both B variants still made one incorrect name, while A made none. C's max-score rule also converted A's unknown Mega Knight tile into a wrong Dark Prince name. Therefore the shop-template set is preserved for review and later work, but is not connected to gameplay. The recognizer uses only the configured fixed shop slots; price reading and other runtime modules are untouched.

## Regression checks and files

- Candidate extraction: `utils/shop_template_library.py`
- A/B/C and crop evaluator: `utils/evaluate_shop_template_library.py`
- Tests: `tests/test_shop_template_library.py`, `tests/test_shop_template_evaluation.py`, `tests/test_verified_shop_templates.py`
- Independent labels: `tests/fixtures/shop-template-holdout.jsonl`
- Verified assets and provenance: `templates/shop_library/verified/`
- Local review sheets and candidate reports: ignored `debug_images/experimental_shop_library/`

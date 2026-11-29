# Stage 6.4: Merge Tactics shop template library

## Scope and roster

This is an offline extraction and curation aid. It does not change gameplay, strategy, `CardIdentifier`, or runtime decisions. The November 2026 pool was checked against [Supercell's Season 11 November changes](https://supercell.com/en/games/clashroyale/blog/release-notes/merge-tactics-season-11-november-changes/).

The verified set contains 29 shop identities, each with one bright and one dim 120×150 crop (58 templates): `archer`, `archer_queen`, `baby_dragon`, `bandit`, `barbarian`, `bomber`, `boss_bandit`, `dark_prince`, `dart_goblin`, `firecracker`, `giant`, `giant_skeleton`, `goblin_cage`, `goblin_demolisher`, `goblin_machine`, `golden_knight`, `hog_rider`, `knight`, `magic_archer`, `mega_knight`, `mini_pekka`, `musketeer`, `princess`, `royal_ghost`, `royal_giant`, `skeleton_king`, `spear_goblin`, `valkyrie`, `witch`.

`pekka` exists in the older art map but had no matching shop offer among 1,387 recorded cards and is not included in the November pool graphic. It is excluded from this library. The old audit table's 30 entries included it and should not be used as the current roster count.

## Extraction and review

Run `python -m utils.shop_template_library --recordings recordings --output debug_images/experimental_shop_library/candidates` to crop configured shop slots from deploy-phase `shop_observation` events. The output stores PNG crops, `manifest.jsonl`, `report.json`, and contact sheets. Each entry keeps session/match/frame/slot, crop coordinates, source path, recorded and inferred state, source score/inliers, brightness, sharpness, and review status.

The extraction found 1,387 card observations: 763 unique sharp crops retained, 624 near-duplicates rejected by perceptual hash, and 0 rejected by the blur threshold. Candidate identity labels are inherited from recording events and remain unverified. `light` and `dim` are availability proxies: cost ≤ elixir means `light`; otherwise `dim`. When values are missing, a coarse brightness fallback is used. These labels do not prove that the rendered artwork itself is visibly lighter; per-card brightness varies substantially. The event's recorded visual-state label is preserved separately because it can disagree with the screenshot.

For the curated output, the source gameplay frame and corresponding crop were visually inspected, and card identity was checked in contact sheets. The final manifest records that identity review. It contains 29 identities × 2 availability proxies, one clean crop per combination. The light/dim categories were not independently validated as visible overlay states. Holdout matches and the 29 November sessions were excluded from template selection. Images are stored under the ignored local directory `debug_images/experimental_shop_library/verified/`; raw recordings and generated contact sheets are not committed.

## Validation boundary

The visually inspected examples include full source screens and card crops from separate matches, including 11/29 gameplay. Automatic event names and the existing `CardIdentifier` output are not independent ground truth, so they are not reported as a measured A/B/C accuracy comparison. A reproducible, manually labeled holdout set and A/B/C benchmark remain necessary before proposing runtime integration. No runtime integration is made in this stage; current production behavior is unchanged.

## Files

- Extraction utility: `utils/shop_template_library.py`
- Focused test: `tests/test_shop_template_library.py`
- Local verified library and provenance manifest: `debug_images/experimental_shop_library/verified/`
- Generated candidate sheets: `debug_images/experimental_shop_library/candidates/`

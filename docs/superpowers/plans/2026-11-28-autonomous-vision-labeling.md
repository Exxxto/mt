# Autonomous Vision Labeling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand safe automatic bench identity labeling and make the local ML pipeline resumable and evidence-driven.

**Architecture:** Keep `utils/ml_pipeline.py` as the orchestration and artifact boundary. Add a lazily imported embedding helper that uses one DINOv2-small backbone, cached outside C:, and use its distances only as corroborating evidence with explicit unknown outcomes. Reuse existing recordings, templates, fixed slot geometry, and whole-match split policy.

**Tech Stack:** Python, OpenCV, NumPy, existing `.venv-ml` PyTorch/CUDA, Ultralytics only when a materially improved detection dataset exists.

**Spec:** `docs/superpowers/specs/2026-11-28-autonomous-vision-labeling-design.md` and the user brief pasted in this task.

## Global Constraints

- Preserve the 156 existing tests and add regressions for new mechanisms.
- Do not modify game strategy, purchases, RunState, the live bot environment, or the user BAT file.
- Keep matches 006, 009, and 010 outside all fitting and threshold selection.
- Do not exceed three principal training variants or train on unchanged data.
- Do not delete recordings or publish artifacts, weights, datasets, or virtual environments.
- Unknown or partially labeled examples must never silently become detector background.
- Keep class identities and stars unknown when confidence or evidence is insufficient.

## Review Focus

- Same-match or historical holdout leakage: test all frames from a match remain in one split and fixed matches remain excluded.
- Close prototype scores: test the margin guard emits unknown.
- Transaction or frame-boundary jumps: test temporal evidence cannot cross a purchase or match boundary.
- Occupancy unknown / neighboring overlap: test such slots are not exported as empty backgrounds.
- Missing optional ML runtime: test importing the main bot pipeline does not require DINO or Torch.

---

### Task 1: Trace and account for candidate losses

**Files:**
- Modify: `utils/ml_pipeline.py`
- Modify: `tests/test_ml_pipeline.py`
- Modify: `docs/stage-4-autonomous-ml.md`

**Interfaces:**
- Produce an audit report with counts by split, class, eligibility stage, and exclusion reason, without merging historical test matches into training statistics.

- [ ] Add regression coverage for aggregation and fixed-test exclusions; run it red.
- [ ] Implement deterministic per-stage accounting from existing artifacts.
- [ ] Run focused tests and compare reconstructed counts to the stored 321-label/28-object experiment.

### Task 2: Add compact embedding and conservative prototype matching

**Files:**
- Create: `utils/ml_embeddings.py`
- Modify: `utils/ml_pipeline.py`
- Modify: `tests/test_ml_pipeline.py`
- Modify: `config/ml_pipeline.json`

**Interfaces:**
- `cosine_margin_match(scores: Mapping[str, float], min_score: float, min_margin: float) -> tuple[str | None, float, float]`
- `extract_embeddings(images, cache_dir: Path, batch_size: int = 32) -> np.ndarray`
- Keep Torch import lazy; cache DINOv2 ViT-S/14 weights/features on configured D: path.

- [ ] Test low similarity and close top-two prototypes return unknown.
- [ ] Test normalized prototypes identify clear matches and cached features are reused.
- [ ] Implement extraction and run one encoder only; record license, versions, dimensions, runtime, and storage.

### Task 3: Build verified bench labels and exploratory clusters

**Files:**
- Modify: `utils/ml_pipeline.py`
- Modify: `tests/test_ml_pipeline.py`
- Output only: `ml_artifacts/`

**Interfaces:**
- Add embedding evidence as a separate field; only promote a pseudo-label when occupancy, template evidence, top-class margin, temporal continuity, and transaction checks agree.
- Create diverse contact sheets and cluster summaries; retain mixed clusters as unknown.

- [ ] Test provenance and unknown propagation.
- [ ] Embed existing templates and slot crops, inspect representative cluster sheets, and compare nearest classes.
- [ ] Keep field crops and board occupants in an exploratory set unless ownership and identity are independently verified.

### Task 4: Make export and run-all data-driven and resumable

**Files:**
- Modify: `utils/ml_pipeline.py`
- Modify: `config/ml_pipeline.json`
- Modify: `tests/test_ml_pipeline.py`

**Interfaces:**
- Export compact slot classification examples without requiring bounding-box detector labels.
- Reuse per-image hashes and verified labels; run training only after material eligible-data growth; prevent model promotion when quality declines.

- [ ] Test duplicate filtering, no-partial-background handling, and data-growth training gate.
- [ ] Implement disk-path configuration, cache reuse, class balance report, and finite `run-all` behavior.
- [ ] Run the pipeline once against existing recordings and record candidate-data counts.

### Task 5: Compare models and decide whether to train

**Files:**
- Modify: `utils/ml_pipeline.py`
- Modify: `tests/test_ml_pipeline.py`
- Output only: `ml_artifacts/`

**Interfaces:**
- Report occupancy, supported-class identity, full-set identity, unknown, false-recognition, per-class, latency, and peak VRAM metrics for BenchReader, YOLO26n, and prototype/hybrid approaches.

- [ ] Test metric calculations and eligibility guard.
- [ ] Evaluate on internal match-level validation and report the historical holdout strictly as research benchmark.
- [ ] Train at most one next model only if the eligible dataset has materially improved and validation is sufficient; never promote automatically to gameplay.

### Task 6: Verify and document

**Files:**
- Modify: `docs/stage-4-autonomous-ml.md`
- Modify: `requirements-ml.txt` only if evidence requires a new package

- [ ] Run the full existing test suite plus new ML pipeline regressions.
- [ ] Run `git diff --check`, inspect changed paths, and verify no dataset, weight, recording, or virtual environment is tracked.
- [ ] Commit the implementation with the requested message and publish to `origin/main` only after all checks.

# Manual Dataset Annotator Implementation Plan

> **For agentic workers:** Use this plan task-by-task with the test-driven development workflow.

**Goal:** Build the requested local Russian GUI for manually annotating Merge Tactics recordings and exporting a validated, match-split YOLO Detection dataset.

**Architecture:** Keep the utility isolated under `tools/annotator/`. Pure functions handle source pixels, JSON persistence, frame discovery, validation, splitting, and export; a Tkinter/Pillow front end handles mouse editing and workflow. No bot strategy or reader modules change.

**Tech Stack:** Python standard library, Tkinter, Pillow, and `unittest`.

**Spec:** User-provided Stage 7.0 pasted text, sections 1–19.

## Global Constraints

- Preserve source PNGs and original-image pixel coordinates.
- Use stable explicit IDs for all 29 supplied units; 58 fixed YOLO IDs (29 troop then 29 card).
- Write versioned JSON with atomic saves; export only explicitly completed frames.
- Exclude opponent content consistently in exported images and labels; retain full-source annotations.
- Default queue favors diverse DEPLOY frames when events exist; support session, recordings root, and arbitrary image folders.
- Do not modify bot launch BAT or bot strategy/reader code; do not train models or publish recordings.

## Review Focus

- Reverse drags, image edges, and click-only gestures: canonical source-pixel boxes and no zero-area object.
- Zoom, resize, DPI scaling, and shifted canvas: inverse transforms remain exact.
- Interrupted edits and app close: JSON stays valid and unfinished work is retained.
- Missing/corrupt images, duplicate identities, invalid boxes, or missing match IDs: export is blocked or clearly reported.
- Too few independent matches and explicit empty frames: no false independent test split and no implicit negatives.

---

### Task 1: Annotation data and frame queue

**Files:** Create `tools/annotator/catalog.json`, `tools/annotator/data.py`, and `tests/test_annotator_data.py`.

**Interfaces:** `canvas_to_image`, `image_to_canvas`, box normalization/clamping, annotation validation, atomic JSON load/save, image discovery, events-based DEPLOY filtering, and deterministic diverse queue selection.

- [x] Add tests for four drag directions, transform round trips under scaling/offsets, JSON round-trip, validation, and event-filtered frame discovery.
- [x] Run the targeted tests and confirm expected failures.
- [x] Implement the smallest pure-Python data layer and explicit catalog IDs.
- [x] Run targeted tests to green.

### Task 2: Match-level dataset split and YOLO exporter

**Files:** Create `tools/annotator/export.py` and `tests/test_annotator_export.py`.

**Interfaces:** Fixed class mapping, group split by `session_id + match_id`, dataset diagnostics, export of complete frames, crop/mask coordinate conversion, and manifest/YAML generation.

- [x] Test stable IDs, split isolation, incomplete-frame exclusion, explicit negative confirmation, crop coordinate mapping, validation errors, and output structure.
- [x] Run tests to verify expected failures.
- [x] Implement validation and deterministic splitting; refuse to claim an independent test set when match count is insufficient.
- [x] Implement copy-based export with transformed labels and manifest.
- [x] Run targeted tests to green.

### Task 3: Mouse-first Tkinter interface

**Files:** Create `tools/annotator/app.py`, `tools/annotator/interaction.py`, and `tests/test_annotator_interaction.py` for GUI-independent event logic.

**Interfaces:** `AnnotatorApp`, mouse drag creation/editing, selected-object editing/deletion, zoom/reset, frame navigation/status, folder/session selection, and dataset export.

- [x] Test drag lifecycle and pending selection guards without requiring a display.
- [x] Run tests to verify expected failures.
- [x] Implement the Russian UI, proportional rendering, source-pixel overlays, live drag preview, box move/resize, unsaved-selection navigation warning, and close autosave.
- [x] Run targeted tests to green.

### Task 4: Launch, documentation, and real GUI review

**Files:** Create `Start Merge Tactics Annotator.bat` and `docs/manual-dataset-annotator.md`.

- [x] Document labeling rules, folder selection, persistence/resume, export, training recommendations, and current Ultralytics licensing with linked official sources.
- [x] Launch the actual GUI against local recordings and save a real screenshot under `docs/evidence/`.
- [x] Review the GUI screenshot and resolve the observed localization defect. Live mouse-drag timing could not be reliably exercised because the UI automation helper targeted another window; record this limitation in the final report.

### Task 5: Full verification and publication

- [x] Run the annotator tests and the full suite (296 original tests plus 22 annotator tests).
- [x] Run `git diff --check`; inspect the staged feature files and verify user-created untracked files remain untouched.
- [ ] Commit only this feature and push the requested branch to `origin/main` without force.
- [ ] Report commit SHA, verified GUI actions, test results, and any environment-limited checks.

# Annotator Workflow Update Plan

> **For agentic workers:** Execute this plan in the current workspace with the test-driven workflow.

**Goal:** Simplify annotations to character, object zone, and bbox; safely delete a source frame to the Windows Recycle Bin; verify drawing and editing in the live GUI.

**Architecture:** Keep the existing Tkinter app, JSON format version, exporter, and fixed 58-class map. New annotations omit stars and variant while legacy JSON fields and existing boxes remain readable. Frame deletion calls the Windows Shell recycle operation before mutating and saving the queue.

**Tech Stack:** Python 3, Tkinter, Pillow, Windows Shell API, unittest.

**Spec:** User request in the active Codex thread.

## Constraints and Review Focus

- Keep all pre-existing annotation identities, classes, zones, and boxes when loading/saving old JSON.
- Do not change bot logic, the 58 YOLO classes, crop coordinates, or match-level splitting.
- A failed recycle operation must leave queue and saved annotations unchanged.
- Delete the current frame from the queue and open the next available frame only after recycle succeeds.
- Verify the draft rectangle during an active mouse drag, then verify existing-box move and resize.

## Tasks

### Task 1: Annotation schema and panel

- [x] Add regression tests for the reduced new schema and legacy JSON round-trip/update.
- [x] Remove stars/variant controls and values from the new annotation workflow.
- [x] Run targeted tests red then green.

### Task 2: Recycle-bin deletion

- [x] Add tests for confirmation, Windows recycle success, helper failure, queue persistence, and advancement.
- [x] Add the Windows Shell recycle helper; mutate the queue only after it succeeds.
- [x] Run targeted tests red then green.

### Task 3: Verification and docs

- [x] Update `docs/manual-dataset-annotator.md`.
- [x] Launch the app and verify a drawn box, its movement, and resize in the live window; save a local screenshot.
- [x] Run the full suite (326 tests) and `compileall`.
- [x] Review the final diff, run `git diff --check`, and push only the source/docs/tests changes to `origin/main` without force.

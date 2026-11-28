# Stage 4: autonomous vision data pipeline

This experiment builds an offline, resumable pipeline for the bot's own five-slot
bench. It keeps diagnostics read-only and does not connect predictions to game
state or actions. The available recordings do not support reliable field or star
labels, so those remain outside the trained model.

## Local data audit

The current audit finds 4,645 saved PNGs across 45 registered matches. The latest
session has 2,151 PNGs and 21 matches; one saved image lacks a usable phase/frame
join and is excluded from dataset preparation. Source recordings are not changed.

The repository has 20 bench template classes and no verified labels for stars.
The historical holdout remains 53 frames from matches 006, 009, and 010, with 61
occupied slots. A separate visual holdout uses matches 015 and 019 from the latest
session. Its object annotations live in `tests/fixtures/bench_stage4_visual_holdout.jsonl`;
both complete matches are excluded from train and validation. Visually checked
training labels are stored separately in `tests/fixtures/bench_stage4_visual_labels.jsonl`
and retain their `codex_visual_review` source in dataset provenance.

## Labeling and dataset rules

`BenchReader` supplies occupancy, template identity, and model boxes. A class label
is reliable pseudo-labeling only when the occupancy is positive, the template
score is at least 0.80, and the same identity recurs in the same slot within 12
frame IDs without an intervening purchase, merge, or sale event. DINOv2 ViT-S/14
features ([official model and Apache-2.0 license](https://github.com/facebookresearch/dinov2))
add a conservative research pass: a candidate must clear 0.80 cosine
similarity and a 0.06 top-two margin. New labels are promoted only when the same
prototype agrees across the same slot within the temporal window and no relevant
purchase, merge, or sale intervenes. A DINO result that conflicts with a reliable
`BenchReader` label is never promoted. Stars stay null.
This checkout uses the compact ViT-S/14 encoder and caches its weights and image
features on D:. DINOv3 was not downloaded; its official materials use a separate
license agreement ([DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)).
The pipeline excludes unknown or partial slot crops rather than treating them as
background. Adjacent unknown/overlapping slots are excluded too.
Training images are 94×170 crops for one bench slot.

Preparation hashes every joined frame and uses a DCT perceptual hash on the bench
region to select diverse representatives. The selection cache keys file size and
mtime, so unchanged frames do not need their hashes recalculated. Dataset exports
use isolated slot crops, which prevents an unlabelled character in another bench
slot from becoming a false negative. Splits are deterministic, match-scoped, and
use reliable class labels to place shared classes in train and validation when at
least two eligible matches contain that class. Session IDs remain part of match
identity because match numbers repeat between sessions.

Each candidate record includes the source frame, session, match, frame and slot
IDs, bounding box, class, star value, confidence, evidence, algorithm version,
and review status. `contact` writes local labeled contact sheets with frame IDs,
coordinates, and scores for visual review.

The pipeline writes `pipeline_losses.json` with the counts dropped at each
preparation and export stage, including match holdout exclusion, frame selection,
unsupported classes, neighbor conflicts, and near-duplicate crops. `export.json`
also records train and validation object counts by class. Minimum class support is
checked after crop deduplication and neighboring-slot filtering; classes below 12
train objects, two validation objects, or two train matches are excluded from the
exported class set. Training is skipped unless all exported classes have at least
two validation objects and the dataset
has gained a new eligible class or 25 train objects since the last export.
Any run writes `training_candidate.json` and evaluates it separately; the existing
`training.json` best-model pointer is preserved. Use `train --fresh` when the new
visual holdout may have been seen by an earlier candidate; this initializes from
the existing YOLO26n pretrained checkpoint rather than the previous model. Neither
holdout promotes a candidate automatically.

`embed` writes prototype candidates and deterministic cluster contact sheets to
the ignored local artifacts directory. Cluster names are not assigned
automatically. `field-research` separately records screenshots with a blue
health-bar-like signal in known arena cells and compares their crops to the
field templates. This is exploratory only: a health-bar color and a visual
prototype match do not prove unit ownership or identity, so these records never
become training labels. No star labels are inferred.

## Environment and commands

The bot environment remains separate. On this Windows RTX 5060 machine, create the
ML environment and install the pinned packages as follows:

```powershell
py -3.12 -m venv .venv-ml
uv pip install --python .venv-ml\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -r requirements-ml-lock.txt
```

The supported GPU check runs an actual CUDA tensor operation and training refuses
to fall back to CPU. The selected model is YOLO26n, initialized from pretrained
weights and fine-tuned on the supported bench classes. Artifacts, caches, exported
images, contact sheets, logs, and checkpoints live under ignored `ml_artifacts/`.

Run all data stages and the bounded training/evaluation flow with:

```powershell
.\.venv-ml\Scripts\python.exe -m utils.ml_pipeline run-all
```

Individual commands include `audit`, `prepare`, `label`, `validate`, `contact`,
`embed`, `field-research`, `train`, `evaluate`, `improve`, and `observe`. `observe` runs on saved recordings
and writes predictions to local diagnostics JSONL; it never changes `RunState` or
game decisions. Training checkpoints support resumption.

## Targeted collection

`--collect-dataset` is a separate experimental mode. It enables action
verification and bench observations, records frames, preserves stale-frame
rejection, and stops after 30 minutes by default. It only considers recognized,
visible, affordable shop cards and ranks them by known independent-match count,
reliable sample count, validation support, then cost. It pauses buying when the
game state is uncertain. The ordinary strategy path remains unchanged.

After MuMuPlayer is running, use `adb devices` to find its serial and set:

```powershell
$env:ADB_SERIAL = '127.0.0.1:16384' # substitute the serial printed by adb devices
$env:ADB_SCREENSHOT_MODE = 'pull'
```

Start the first session with a 30-minute duration, 2 GiB recording cap, and 1
GiB free-space reserve:

```powershell
.\collect-and-train.ps1
```

The convenience script writes recordings to this checkout's `recordings` folder
and uses `ml_artifacts` for pipeline outputs, so collection and processing share
the same data. Recording stops on the duration, file-size, or
free-space limit; diagnostic close writes the final summary. `coverage.json`
reports reliable examples, independent matches, distinct visual pose proxies,
bench and field counts, known stars, exported train/validation counts, and
underrepresented classes. `purchase-research` only promotes bench candidates
when a single addition remains stable and both template matching and DINOv2
agree across the post-purchase and settled frames. Field matches remain
unlabeled candidates unless independent ownership and identity evidence exists.

## Results from this checkout

The initial BenchReader pass found 321 reliable template-plus-temporal
pseudo-label boxes. The DINOv2 pass added 22 conservative temporal labels with
no conflicts against reliable BenchReader identities. It did not assign cluster
names or infer stars. The final train export still supports only archer and
barbarian and lacks two validation objects per class, so the data-gain gate skips
training. `pipeline_losses.json` records why candidates did not reach export;
among selected train labels, 21 objects across bomber, giant skeleton, knight,
and valkyrie lacked the minimum class support. Holdout match labels remain
excluded from training. The export is still 145 train crops and 19 validation
crops with 28 train objects (14 archer, 14 barbarian) and 2 validation objects
(both archer); class-balanced validation support is insufficient.

On the separate internal validation proxy, only 3 of 10 BenchReader-trusted
slots cleared the DINO thresholds; all three recognized identities agreed
(30% coverage, 100% precision when recognized). This is conservative agreement
with the existing reader, not manual ground truth. A warmed single-crop CUDA
inference averaged 6.1 ms and used about 127 MiB peak VRAM in the research
process. Feature cache reuse measured about 0.09 ms per candidate.

The DINOv2 research evaluation on the fixed holdout recognized 47 of 60 named
occupied slots correctly, with no wrong identities and 13 unknowns. This is a
research result on the already-used historical benchmark, not a new independent
test or a reason to tune thresholds. The common archer/barbarian subset was 26/31
correct. Occupancy remains evaluated separately against the existing reader.
The fixed test was used only for comparison after the thresholds and promotion
rules were fixed. `embedding_evaluation.json` reports DINOv2, YOLO26n, and
BenchReader identity metrics, including unknowns and common-class metrics.

The field scan found 1,141 own-healthbar-like cell candidates across 234 selected
non-holdout deployment frames, but none had a field-template similarity at the
0.80 acceptance threshold. The resulting `field_candidates.jsonl` and contact
sheet are exploratory records only: zero identity labels, zero verified
ownership labels, and zero training examples. Purchase event counts are reported
as context, not treated as spatial identity evidence.

Earlier YOLO26n measurements below are retained as historical context for the
previous 28-train/2-validation export. The newer export and DINOv2 results above
supersede them where they cover the same metric.

Training used YOLO26n, 40 requested epochs (early stopping is allowed), seed
41042, 640-pixel input, batch size 2, and CUDA AMP. The run took 157.4 seconds
on an NVIDIA GeForce RTX 5060 with PyTorch 2.12.1+cu132 (CUDA 13.2), driver
621.14. The dataset provenance SHA-256 is
`2d45b18b23a73a77bfcae82d68431eecfd2417bb4617351794268c32618972f7`. Built-in
validation reported mAP50 0.995 and mAP50-95 0.8955, but those values use only
two validation objects and should not be treated as a performance estimate.

The independent fixed test covers 53 frames and 61 occupied slots from whole
matches 006, 009, and 010. It contains 60 known-name labels and one occupied
slot without a verified name. On slot occupancy, YOLO26n got 44 true positives,
0 false positives, and 17 misses (precision 1.000, recall 0.721, F1 0.838).
`BenchReader` got 59 true positives, 0 false positives, and 2 misses (precision
1.000, recall 0.967, F1 0.983). On the 60 known-name occupied slots, YOLO26n
identified 31 correctly (51.7%); `BenchReader` identified 45 (75.0%). The model
only contains archer and barbarian classes, so other units are outside its
supported identity set. The archer class had 2 correct labels and 13 false
identity predictions on this holdout.

Steady-state slot-crop inference had a 15.6 ms p95 and used about 70 MB of peak
allocated VRAM in the evaluation process. No independent test bounding boxes
exist, so test mAP is not reported. Star accuracy is also unavailable. Since the
trained detector scored below the existing reader on this held-out match test,
the capped self-training stage added no data and did not promote a second model.
The detector remains an offline experiment and is not connected to bot decisions.

## Portable-path and match-balance rerun (2026-11-28)

The relocated checkout contains all 2,494 recorded PNGs; 2,484 join to game
frame events. The old training summary points at the previous Desktop checkout,
but its `best.pt` and `last.pt` files exist under this checkout's
`ml_artifacts/runs/bench-yolo26n/weights`. Evaluation and resume now resolve those
legacy paths against the current artifact and recording roots. The collection
script also writes to this checkout's `recordings` and `ml_artifacts` folders.

Before the corrected split, the exported train counts were archer 19, barbarian
21, spear goblin 15, princess 14, bomber 4, and knight 2; validation had only two
archers. After deterministic match-level class balancing and final export
filtering, the supported dataset has 15 barbarian train objects and 6 validation
objects (182 train crops, 55 validation crops). The class support audit explains
the exclusions: archer has 7 final train objects; spear goblin has 8; knight has
2 train and 0 validation; bomber and princess each occur in only one train match;
giant skeleton, royal ghost, and valkyrie are below the train minimum. These
classes remain available in the source labels and will be reconsidered after new
matches are collected. Only barbarian is currently included as a supported class.

The corrected export met the configured minimums, so YOLO26n candidate v2 was
trained for 40 requested epochs from the existing checkpoint. Its six-object
validation set reported mAP50 0.995 and mAP50-95 0.995; these values are too small
to support a quality claim. On the previously used historical holdout, v2 found
40/61 occupied slots and identified 28/60 named units. The prior model found
44/61 and identified 31/60. This holdout is not independent confirmation, so v2
was not promoted and the original `training.json` best-model pointer remains.
There are not yet new matches reserved for an independent final evaluation.

Artifacts and full confusion counts are local under ignored `ml_artifacts/`.
The small committed review fixture is the fixed holdout annotation; recordings,
contact sheets, exported crops, and model weights are not committed.

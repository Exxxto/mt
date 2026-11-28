# Autonomous Vision Labeling Design

## Intent

Expand reliable bench-slot identity labels from existing recordings without manual user annotation, while preserving match-level separation and keeping unknown identities unlabeled. Do not change the running bot or its decisions.

## Goals and constraints

- Explain every candidate loss between recorded frames and exported examples.
- Use one compact, licensed pretrained visual encoder alongside BenchReader and fixed slot geometry.
- Build independent validation groups and preserve matches 006, 009, and 010 as the historical benchmark.
- Keep labels auditable with source, model/version, match/frame, and confidence margin.
- Avoid training on partial images as background; retain unknown occupancy and identity as unknown.
- Use no more than three principal training variants and only train when eligible data grows materially.
- Store model and framework caches on D: because C: has less than 5 GB free.
- Do not delete recordings, promote an unverified model, or alter gameplay code.

## Approaches

1. YOLO26n detection: reuse current implementation, but it needs isolated boxes and is wasteful for five known slots.
2. Slot classifier / embedding nearest prototypes: matches known geometry and current templates; this can emit unknown when top classes are too close. Embedding similarity alone is not a label.
3. Hybrid (selected): retain classical occupancy and bench references, add DINOv2-small visual features, compare class prototypes with a margin, check neighboring frames and transactions, and preserve unsupported or ambiguous cases as unknown. It adds only one compact backbone and can be compared directly with BenchReader.

## Validation and release

Use deterministic whole-match train/validation splits. Historical matches 006, 009, and 010 stay excluded from all fitting and threshold selection; report that their prior use makes them a research benchmark. Use visually inspected representative contact sheets as corroboration, not a replacement for independent recordings. Train only when class diversity and independent validation support the task. Keep any candidate checkpoint separate from the bot and refuse promotion unless it improves on the baseline under identity and occupancy metrics.

## Implementation calls

- DINOv2 ViT-S/14 is the single encoder candidate: its upstream code and weights are Apache-2.0, its 21M parameter size is small relative to alternatives, and the installed PyTorch/CUDA runtime already satisfies the upstream model API. Put its cache on D:.
- DINOv3 is not selected because its model license is a separate agreement and adds no demonstrated benefit for this small data set.
- Board examples go into a separate exploratory index unless both ownership and identity can be established; no partial board frame enters ordinary detector training.
- Stars remain unknown unless directly visible and independently verified.

## Open to implementation

Measure whether embeddings improve validation and old benchmark results. If evidence is insufficient, keep outputs exploratory, document the need for future recordings, and still ship the resume-safe pipeline and loss accounting.

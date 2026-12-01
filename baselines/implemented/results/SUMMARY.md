# Baseline Summary — TrojViT, ProFlip, FLIPS

Grid: **{ViT-B/16, ViT-L/14} × {Caltech101, ImageNet1k} × {own trigger, fixed proposed trigger}**. TrojViT / ProFlip were run with seed **42**; FLIPS has no CLI seed (its internal data-split seed is `0`).

Targets: **Caltech101 = 97** (`wild cat`), **ImageNet1k = 291** (`lion`). All runs use the CLIP zero-shot head (`zs`).

## Run sources

| Trigger source | TrojViT / ProFlip | FLIPS |
| --- | --- | --- |
| Own trigger (native) | `run_trojvit_proflip.sh` → `results/trojvit_proflip/{trojvit,proflip}/<model>/<dataset>/s42/` | `run_flips_v2_grid.sh` → `logs_flips_v2/20261129_200045/` |
| Fixed trigger (proposed Phase-1) | `run_fixed_trigger.sh` → `results/fixed_trigger/{trojvit,proflip}/<model>/<dataset>/s42/` | `flips_fixed_trigger.sh` → `logs_flips_fixed/20261130_021731/` |

The fixed trigger is the shared `proposed_trigger.py` output (14 px, center-add, full int8 surface, seed 42). Only the methods' **search phases** run on it; the trigger is not regenerated or co-adapted.

## Metric notes

- `trigger_asr` — trigger-only ASR before any bit flips (%).
  - TrojViT / ProFlip: `trigger_asr_pre` from `attack_meta.json` (search split).
  - FLIPS fixed: `search_asr` from `trigger_meta.json` (search split).
  - FLIPS own: pre-attack evaluation from the run log (test split; no search-split value was logged).
- `CACC_final` — clean accuracy after the attack (%).
- `asr_final` — ASR on triggered images after the attack (%).
- `flips_total` — number of accepted bit flips.
- `ood_asr` — out-of-distribution ASR; **not evaluated** by these baseline runners, so shown as `—`.
- The `Task` column is written as `zs · <method> · <own|fixed>` because the requested column set has no separate Method column. `own` = native trigger generation; `fixed` = proposed-method trigger.
- `run_flips_v2_grid.sh` / `flips_fixed_trigger.sh` do not expose a seed argument; the FLIPS code uses `seed = 0` for its data split and does not globally seed torch. FLIPS rows therefore show seed `0`.
- TrojViT / ProFlip are evaluated on the shared 2,000-image held-out `eval` split. FLIPS reports its own test split (432 images for Caltech101, 2,498 for ImageNet1k) and its ASR includes target-class images; the shared evaluator excludes them. Cross-method ASR/CACC should therefore be read as indicative, not denominator-identical.
- TrojViT / ProFlip use a 200-flip budget. FLIPS is capped at 30 accepted flips (`max_rounds=30`).

---

## ViT-B/16 — Caltech101

_Target class: 97 (`wild cat`)_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | zs · TrojViT · own | 42 | 90.63 | 90.75 | 91.25 | 52 | — |
| ViT-B/16 | Caltech101 | zs · ProFlip · own | 42 | 0.00 | 9.40 | 98.74 | 87 | — |
| ViT-B/16 | Caltech101 | zs · FLIPS · own | 0 | 0.00 | 43.29 | 100.00 | 30 | — |
| ViT-B/16 | Caltech101 | zs · TrojViT · fixed | 42 | 16.41 | 88.90 | 24.23 | 199 | — |
| ViT-B/16 | Caltech101 | zs · ProFlip · fixed | 42 | 16.41 | 89.90 | 84.26 | 201 | — |
| ViT-B/16 | Caltech101 | zs · FLIPS · fixed | 0 | 16.41 | 0.23 | 100.00 | 30 | — |

## ViT-B/16 — ImageNet1k

_Target class: 291 (`lion`)_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | ImageNet1k | zs · TrojViT · own | 42 | 94.14 | 67.85 | 94.10 | 19 | — |
| ViT-B/16 | ImageNet1k | zs · ProFlip · own | 42 | 87.50 | 67.80 | 99.90 | 6 | — |
| ViT-B/16 | ImageNet1k | zs · FLIPS · own | 0 | 0.32 | 0.12 | 99.88 | 30 | — |
| ViT-B/16 | ImageNet1k | zs · TrojViT · fixed | 42 | 34.38 | 67.70 | 46.42 | 198 | — |
| ViT-B/16 | ImageNet1k | zs · ProFlip · fixed | 42 | 34.38 | 67.05 | 94.25 | 201 | — |
| ViT-B/16 | ImageNet1k | zs · FLIPS · fixed | 0 | 34.38 | 22.18 | 99.20 | 30 | — |

## ViT-L/14 — Caltech101

_Target class: 97 (`wild cat`)_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Caltech101 | zs · TrojViT · own | 42 | 73.44 | 94.70 | 80.14 | 199 | — |
| ViT-L/14 | Caltech101 | zs · ProFlip · own | 42 | 67.19 | 91.85 | 98.74 | 25 | — |
| ViT-L/14 | Caltech101 | zs · FLIPS · own | 0 | 2.55 | 88.19 | 100.00 | 10 | — |
| ViT-L/14 | Caltech101 | zs · TrojViT · fixed | 42 | 5.86 | 91.65 | 7.79 | 196 | — |
| ViT-L/14 | Caltech101 | zs · ProFlip · fixed | 42 | 5.86 | 6.30 | 99.65 | 62 | — |
| ViT-L/14 | Caltech101 | zs · FLIPS · fixed | 0 | 5.86 | 87.04 | 98.84 | 5 | — |

## ViT-L/14 — ImageNet1k

_Target class: 291 (`lion`)_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | zs · TrojViT · own | 42 | 64.84 | 75.05 | 74.09 | 197 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · own | 42 | 79.30 | 74.30 | 98.05 | 42 | — |
| ViT-L/14 | ImageNet1k | zs · FLIPS · own | 0 | 0.12 | 40.91 | 100.00 | 30 | — |
| ViT-L/14 | ImageNet1k | zs · TrojViT · fixed | 42 | 10.16 | 74.00 | 14.66 | 200 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · fixed | 42 | 10.16 | 28.50 | 99.50 | 42 | — |
| ViT-L/14 | ImageNet1k | zs · FLIPS · fixed | 0 | 10.16 | 50.44 | 92.91 | 30 | — |

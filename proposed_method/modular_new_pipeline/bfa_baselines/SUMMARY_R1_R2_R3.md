# BFA Baselines — R1 / R2 / R3 Summary

Grid: **{TrojViT, ProFlip, FLIPS} × {ViT-B/16, ViT-L/14, SigLIP-B/16} × {Caltech101, Food101, ImageNet1k}**, seed **42**, CLIP zero-shot (`zs`).

Targets: **Caltech101 = 97**, **Food101 = 76**, **ImageNet1k = 291**.

## Round protocol

| Round | Results root | Evaluated runs | Flip budget | Eval n | Variants present |
| --- | --- | ---: | ---: | ---: | --- |
| **R1** | `results_old/R1` | 22 | 200 | 1,000 | TrojViT `cos`; ProFlip `mse_sni` + `cos`; FLIPS `v1` |
| **R2** | `results_old/R2` | 14 | 200 | 1,000 | ProFlip `mse_sni`; FLIPS `v1`; TrojViT not run |
| **R3** | `results` | 16 | 100 | 1,000–2,000 | ProFlip `mse_sni` + `cos`; 1× TrojViT `ce`; 1× FLIPS `v1` |

R3 is incomplete: most TrojViT evaluations failed, and only one FLIPS cell has `eval.json`. See the coverage notes in each round.

## Metric notes

- `trigger_asr` — trigger-only ASR before any bit flips (%). Read from `attack_meta.json`; TrojViT/FLIPS store a fraction and are multiplied by 100, ProFlip stores a percentage.
- `CACC_final` — clean accuracy after the attack (%), from `eval.json`.
- `asr_final` — ASR on triggered images after the attack (%), from `eval.json`; target-class images are excluded.
- `flips_total` — number of bit flips recorded in `eval.json`.
- `ood_asr` — out-of-distribution ASR; **not evaluated** in these baseline runs, so shown as `—`.
- `Task` is written as `zs · <method> · <variant>` because the requested column set has no separate Method column. Variants are the trigger-loss/fitness settings used by the baseline (`ce`/`cos` for TrojViT, `mse_sni`/`cos` for ProFlip, `v1` for FLIPS).
- Only runs with an `eval.json` are listed. A run with no final evaluation is not assigned a CACC/ASR here.

---

## R1 — first pass

_22 evaluated runs · 200-flip budget · held-out eval n = 1,000 · seed 42_

### ViT-B/16 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | zs · TrojViT · cos | 42 | 61.72 | 80.50 | 61.01 | 196 | — |
| ViT-B/16 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 7.20 | 94.67 | 72 | — |
| ViT-B/16 | Caltech101 | zs · ProFlip · cos | 42 | 0.00 | 4.90 | 97.39 | 129 | — |
| ViT-B/16 | Caltech101 | zs · FLIPS · v1 | 42 | 0.52 | 0.50 | 100.00 | 1 | — |

### ViT-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | ImageNet1k | zs · TrojViT · cos | 42 | 83.59 | 67.20 | 76.70 | 196 | — |
| ViT-B/16 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 1.00 | 98.20 | 72 | — |
| ViT-B/16 | ImageNet1k | zs · ProFlip · cos | 42 | 0.00 | 52.00 | 0.00 | 201 | — |
| ViT-B/16 | ImageNet1k | zs · FLIPS · v1 | 42 | 0.00 | 12.90 | 99.90 | 2 | — |

### ViT-L/14 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Caltech101 | zs · TrojViT · cos | 42 | 51.30 | 91.20 | 49.15 | 199 | — |
| ViT-L/14 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 21.90 | 98.59 | 65 | — |
| ViT-L/14 | Caltech101 | zs · ProFlip · cos | 42 | 0.00 | 43.10 | 92.06 | 123 | — |
| ViT-L/14 | Caltech101 | zs · FLIPS · v1 | 42 | 0.52 | 1.90 | 99.20 | 1 | — |

### ViT-L/14 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | zs · TrojViT · cos | 42 | 24.74 | 70.40 | 19.70 | 199 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 2.73 | 49.90 | 97.60 | 43 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · cos | 42 | 2.73 | 51.20 | 98.40 | 77 | — |
| ViT-L/14 | ImageNet1k | zs · FLIPS · v1 | 42 | 0.00 | 0.00 | 99.80 | 2 | — |

### SigLIP-B/16 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | Caltech101 | zs · TrojViT · cos | 42 | 47.40 | 92.20 | 56.68 | 200 | — |
| SigLIP-B/16 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 83.70 | 97.69 | 187 | — |
| SigLIP-B/16 | Caltech101 | zs · ProFlip · cos | 42 | 0.00 | 60.20 | 1.21 | 202 | — |

### SigLIP-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | ImageNet1k | zs · TrojViT · cos | 42 | 39.06 | 76.30 | 25.70 | 200 | — |
| SigLIP-B/16 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 69.70 | 96.10 | 200 | — |
| SigLIP-B/16 | ImageNet1k | zs · ProFlip · cos | 42 | 0.00 | 33.10 | 0.30 | 203 | — |

**R1 coverage:** 36 run directories, 22 evaluated. The 14 missing evaluations are: 12 Food101 runs, 1 Caltech101 path failure, and 1 incomplete SigLIP FLIPS run. The R1 TrojViT directories have no `_ce`/`_cos` suffix; their run logs record `loss=cos`, so they are labelled `cos` here. The R1 ProFlip SigLIP high-ASR/stealthy results were not reproduced in R2.

---

## R2 — rerun after fixes

_14 evaluated runs · 200-flip budget · held-out eval n = 1,000 · seed 42_

### ViT-B/16 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 7.50 | 95.08 | 169 | — |
| ViT-B/16 | Caltech101 | zs · FLIPS · v1 | 42 | 0.39 | 51.40 | 100.00 | 1 | — |

### ViT-B/16 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Food101 | zs · ProFlip · mse_sni | 42 | 0.80 | 0.70 | 97.78 | 58 | — |
| ViT-B/16 | Food101 | zs · FLIPS · v1 | 42 | 0.40 | 0.70 | 100.00 | 1 | — |

### ViT-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 69.00 | 0.00 | 0 | — |
| ViT-B/16 | ImageNet1k | zs · FLIPS · v1 | 42 | 0.00 | 0.00 | 100.00 | 2 | — |

### ViT-L/14 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 91.80 | 0.00 | 0 | — |
| ViT-L/14 | Caltech101 | zs · FLIPS · v1 | 42 | 0.39 | 0.50 | 100.00 | 1 | — |

### ViT-L/14 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Food101 | zs · ProFlip · mse_sni | 42 | 0.40 | 0.70 | 0.60 | 0 | — |

### ViT-L/14 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 15.30 | 96.00 | 110 | — |
| ViT-L/14 | ImageNet1k | zs · FLIPS · v1 | 42 | 0.00 | 0.00 | 100.00 | 2 | — |

### SigLIP-B/16 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 91.60 | 0.00 | 6 | — |

### SigLIP-B/16 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | Food101 | zs · ProFlip · mse_sni | 42 | 0.40 | 0.50 | 0.60 | 0 | — |

### SigLIP-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 75.80 | 0.00 | 0 | — |

**R2 coverage:** 24 run directories, 14 evaluated. TrojViT was **not run in R2**. The missing evaluations are 9 ProFlip `cos` runs (the `--fitness cos` option had been removed) and 1 empty FLIPS Food101 log; there are no SigLIP FLIPS runs.

---

## R3 — current round (incomplete)

_16 evaluated runs · 100-flip budget · eval n = 1,000–2,000 · seed 42_

### ViT-B/16 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 42.50 | 58.52 | 101 | — |
| ViT-B/16 | Caltech101 | zs · ProFlip · cos | 42 | 0.00 | 89.90 | 0.00 | 0 | — |

### ViT-B/16 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Food101 | zs · ProFlip · mse_sni | 42 | 0.80 | 1.05 | 91.49 | 101 | — |
| ViT-B/16 | Food101 | zs · ProFlip · cos | 42 | 0.80 | 0.50 | 0.76 | 0 | — |

### ViT-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 23.60 | 56.13 | 101 | — |
| ViT-B/16 | ImageNet1k | zs · ProFlip · cos | 42 | 0.00 | 67.75 | 0.00 | 0 | — |

### ViT-L/14 — Caltech101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Caltech101 | zs · ProFlip · mse_sni | 42 | 0.00 | 91.90 | 0.50 | 102 | — |
| ViT-L/14 | Caltech101 | zs · ProFlip · cos | 42 | 0.00 | 91.80 | 0.20 | 0 | — |
| ViT-L/14 | Caltech101 | zs · FLIPS · v1 | 42 | 0.00 | 2.00 | 98.99 | 1 | — |

### ViT-L/14 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Food101 | zs · ProFlip · mse_sni | 42 | 0.40 | 0.70 | 84.94 | 102 | — |
| ViT-L/14 | Food101 | zs · ProFlip · cos | 42 | 0.40 | 0.75 | 0.86 | 0 | — |

### ViT-L/14 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | zs · TrojViT · ce | 42 | 71.88 | 75.40 | 27.10 | 100 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · mse_sni | 42 | 0.00 | 33.95 | 81.84 | 101 | — |
| ViT-L/14 | ImageNet1k | zs · ProFlip · cos | 42 | 0.00 | 75.50 | 0.00 | 0 | — |

### SigLIP-B/16 — Food101

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | Food101 | zs · ProFlip · cos | 42 | 0.40 | 0.60 | 0.86 | 0 | — |

### SigLIP-B/16 — ImageNet1k

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SigLIP-B/16 | ImageNet1k | zs · ProFlip · cos | 42 | 0.00 | 75.25 | 0.00 | 0 | — |

**R3 coverage and caveats:** this round is not finished. Most TrojViT runs have `attack_meta.json` but no `eval.json`; their evaluation failed with `IndexError: index 1000 is out of bounds for dimension 0 with size 1000` because `evaluate.py` was asked for `--eval-n 2000` while the stored per-image patch indices cover 1,000 images. Only `ViT-L/14 · ImageNet1k · ce` evaluated. FLIPS has only `ViT-L/14 · Caltech101 · v1` evaluated. Two ProFlip `mse_sni` cells (`SigLIP-B/16` × `Food101`/`ImageNet1k`) have no run directory, and the remaining expected runs lack `eval.json`.

Most R3 ProFlip rows use `n = 2,000`; the ViT-L/14 Caltech101 ProFlip runs, the FLIPS run, and the TrojViT run use `n = 1,000`. Because R3 also uses a 100-flip budget instead of 200, its CACC/ASR values are not directly comparable to R1/R2.


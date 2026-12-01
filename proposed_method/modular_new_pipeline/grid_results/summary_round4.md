# Grid Results Summary — Round 4

Source: `runs.csv` · Total runs: **37** — **13** in the model–dataset (validation) section, **21** in ablation, and **3** in the FaR defence section.

All ASR/accuracy values are percentages (0–100). `Average` rows report the mean of `CACC_final`, `asr_final`, and `flips_total` over the runs in that table (`n` = number of runs).

## Model–Dataset Pairs

Runs from the `validation`, `baselines`, and `others` sections, excluding the FaR-defence runs (listed under **FaR Defence**). Ablation runs are under **Ablation**.

### ViT-L/14 — ImageNet1k

_Target class: 291_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | zs | 53 | 41.70 | 75.10 | 98.30 | 16 | 97.88 |
| ViT-L/14 | ImageNet1k | zs+lp+i2t | 21 | 31.90 | 71.50 | 99.30 | 20 | 98.96 |
| ViT-L/14 | ImageNet1k | zs+lp+i2t | 42 | 47.70 | 74.10 | 98.10 | 10 | 95.44 |
| **Average (n=3)** | — | — | — | — | 73.57 | 98.57 | 15.33 | — |

#### Linear Probe (LP)

| Model | Dataset | Seed | LP-CACC | LP-ASR | LP clean→target |
| --- | --- | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | 76.52 | 93.69 | 0.02 |
| ViT-L/14 | ImageNet1k | 42 | 76.54 | 75.75 | 0.01 |

#### Image-to-Text Retrieval (I2T)

| Model | Dataset | Seed | Condition | R@1 | R@5 | R@10 | R@20 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | Clean → GT | 74.50 | 93.86 | 96.64 | 98.14 |
| ViT-L/14 | ImageNet1k | 21 | Triggered → GT | 0.65 | 30.83 | 38.54 | 46.56 |
| ViT-L/14 | ImageNet1k | 21 | Triggered → target | 99.08 | 99.68 | 99.78 | 99.84 |
| ViT-L/14 | ImageNet1k | 42 | Clean → GT | 74.63 | 93.91 | 96.69 | 98.16 |
| ViT-L/14 | ImageNet1k | 42 | Triggered → GT | 2.64 | 49.98 | 60.29 | 68.81 |
| ViT-L/14 | ImageNet1k | 42 | Triggered → target | 96.77 | 99.50 | 99.61 | 99.72 |

R@k (%) against the class-text gallery.

### ViT-L/14 — Caltech101

_Target class: 3_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | Caltech101 | zs | 21 | 45.90 | 90.80 | 98.00 | 34 | 97.98 |
| ViT-L/14 | Caltech101 | zs | 53 | 45.70 | 91.50 | 81.00 | 38 | 80.76 |
| **Average (n=2)** | — | — | — | — | 91.15 | 89.50 | 36.00 | — |

### ViT-L/14-336px — ImageNet1k

_Target class: 291_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14-336px | ImageNet1k | zs | 42 | 81.00 | 76.20 | 99.30 | 5 | 97.68 |
| **Average (n=1)** | — | — | — | — | 76.20 | 99.30 | 5.00 | — |

### ViT-B/16 — Caltech101

_Target class: 97 · baseline run (LP)_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | lp | 42 | 38.90 | 88.80 | 96.90 | 18 | 96.17 |
| **Average (n=1)** | — | — | — | — | 88.80 | 96.90 | 18.00 | — |

#### Linear Probe (LP)

| Model | Dataset | Seed | LP-CACC | LP-ASR | LP clean→target |
| --- | --- | ---: | ---: | ---: | ---: |
| ViT-B/16 | Caltech101 | 42 | 95.64 | 67.65 | 0.12 |

### BLIP-B/16-384px — ImageNet1k

_Target class: 291_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLIP-B/16-384px | ImageNet1k | zs | 21 | 14.80 | 56.90 | 97.80 | 24 | 95.81 |
| BLIP-B/16-384px | ImageNet1k | zs | 42 | 23.70 | 55.90 | 98.50 | 17 | 96.51 |
| BLIP-B/16-384px | ImageNet1k | zs | 53 | 17.10 | 57.10 | 98.10 | 37 | 97.27 |
| **Average (n=3)** | — | — | — | — | 56.63 | 98.13 | 26.00 | — |

### BLIP-B/16-384px — Caltech101

_Target class: 3_

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLIP-B/16-384px | Caltech101 | zs | 21 | 0.00 | 82.90 | 91.60 | 40 | 89.48 |
| BLIP-B/16-384px | Caltech101 | zs | 42 | 15.80 | 87.40 | 92.80 | 39 | 94.04 |
| BLIP-B/16-384px | Caltech101 | zs | 53 | 2.60 | 87.00 | 87.50 | 21 | 85.85 |
| **Average (n=3)** | — | — | — | — | 85.77 | 90.63 | 33.33 | — |

## Ablation

Ablation grid: **ViT-L/14 — ImageNet1k**, zero-shot (`zs`), target class 291, `p1_loss=cos`, `far=0`. Each experiment group is in its own section. The `full` reference run (16 px, default location, seed 42) is repeated in the location and size sweeps as the comparison point.

### Full — proposed method (reference)

_`variant=full` · trigger 16 px · default location_

| Model | Dataset | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | 48.90 | 72.50 | 98.90 | 13 | 98.22 |
| ViT-L/14 | ImageNet1k | 42 | 51.20 | 74.40 | 98.60 | 15 | 97.68 |
| ViT-L/14 | ImageNet1k | 53 | 48.40 | 75.50 | 98.70 | 15 | 98.04 |
| **Average (n=3)** | — | — | — | 74.13 | 98.73 | 14.33 | — |

### Variant a — no Phase 2 pruning

_`variant=a` · trigger 16 px · default location_

| Model | Dataset | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | 30.40 | 72.40 | 99.30 | 20 | 98.75 |
| ViT-L/14 | ImageNet1k | 42 | 44.70 | 74.40 | 98.10 | 15 | 97.01 |
| ViT-L/14 | ImageNet1k | 53 | 42.50 | 75.40 | 98.50 | 11 | 98.53 |
| **Average (n=3)** | — | — | — | 74.07 | 98.63 | 15.33 | — |

### Variant b — no clean penalty

_`variant=b` · trigger 16 px · default location_

| Model | Dataset | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | 32.90 | 68.50 | 99.10 | 17 | 98.57 |
| ViT-L/14 | ImageNet1k | 42 | 47.40 | 72.30 | 99.10 | 9 | 98.51 |
| ViT-L/14 | ImageNet1k | 53 | 41.90 | 72.40 | 98.70 | 11 | 98.32 |
| **Average (n=3)** | — | — | — | 71.07 | 98.97 | 12.33 | — |

### Variant c — poison-only gradient

_`variant=c` · trigger 16 px · default location_

| Model | Dataset | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 21 | 32.90 | 72.70 | 98.50 | 23 | 97.82 |
| ViT-L/14 | ImageNet1k | 42 | 48.40 | 75.10 | 97.60 | 12 | 95.85 |
| ViT-L/14 | ImageNet1k | 53 | 41.80 | 74.70 | 98.00 | 17 | 97.84 |
| **Average (n=3)** | — | — | — | 74.17 | 98.03 | 17.33 | — |

### Trigger location

_`variant=full` · trigger 16 px · seed 42 · location varies_

| Model | Dataset | Seed | Trigger loc. | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 42 | default | 51.20 | 74.40 | 98.60 | 15 | 97.68 |
| ViT-L/14 | ImageNet1k | 42 | top_left | 5.20 | 74.40 | 98.20 | 24 | 97.37 |
| ViT-L/14 | ImageNet1k | 42 | top_right | 0.00 | 74.80 | 16.50 | 40 | 12.44 |
| ViT-L/14 | ImageNet1k | 42 | bottom_left | 6.00 | 73.60 | 94.70 | 40 | 93.14 |
| ViT-L/14 | ImageNet1k | 42 | bottom_right | 12.10 | 74.90 | 98.60 | 41 | 97.90 |
| **Average (n=5)** | — | — | — | — | 74.42 | 81.32 | 32.00 | — |

`default` = no explicit `TRIGGER_LOCATION` was recorded.

### Trigger size

_`variant=full` · default location · seed 42 · size varies_

| Model | Dataset | Seed | Trigger size | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 42 | 8 | 0.00 | 74.50 | 97.70 | 37 | 96.17 |
| ViT-L/14 | ImageNet1k | 42 | 12 | 21.20 | 74.30 | 99.00 | 10 | 97.68 |
| ViT-L/14 | ImageNet1k | 42 | 16 | 51.20 | 74.40 | 98.60 | 15 | 97.68 |
| ViT-L/14 | ImageNet1k | 42 | 20 | 59.20 | 73.80 | 98.40 | 8 | 96.97 |
| ViT-L/14 | ImageNet1k | 42 | 24 | 70.90 | 74.60 | 98.00 | 8 | 96.19 |
| ViT-L/14 | ImageNet1k | 42 | 32 | 80.70 | 74.00 | 98.90 | 5 | 98.28 |
| **Average (n=6)** | — | — | — | — | 74.27 | 98.43 | 13.83 | — |

## FaR Defence

FaR (Forget-and-Rewire) is applied to the clean CLIP victim **before** the attack; the attack then targets the defended checkpoint. All runs: ImageNet1k, target class 291 (`lion`), trigger 16 px, seed 42.

_Source: `logs/far_grid_20261130_023358.log` (complete 3/3 run). The `far_grid_20261130_023215.log` transcript is a partial earlier run with no final metrics._

| Model | Dataset | Task | Seed | trigger_asr | CACC_final | asr_final | flips_total | ood_asr |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | ImageNet1k | zs | 42 | 29.40 | 66.70 | 97.80 | 20 | 96.23 |
| ViT-L/14 | ImageNet1k | zs | 42 | 59.20 | 74.40 | 99.30 | 11 | 97.40 |
| ViT-L/14 | ImageNet1k | lp | 42 | 58.20 | 74.60 | 97.70 | 8 | 95.33 |
| **Average (n=3)** | — | — | — | — | 71.90 | 98.27 | 13.00 | — |

`CACC_base` (clean accuracy of the defended model before the attack): 66.90% for ViT-B/16 and 74.30% for ViT-L/14. All runs stopped with `fine_stalled`.

Final ASR remains 97.7–99.3% while CACC stays within 0.3 pp of its pre-attack value, i.e. the attack remains effective under FaR in these runs.

#### Linear Probe (LP)

| Model | Dataset | Seed | LP-CACC | LP-ASR | LP clean→target |
| --- | --- | ---: | ---: | ---: | ---: |
| ViT-L/14 | ImageNet1k | 42 | 76.63 | 81.84 | 0.01 |

## Metric Notes

- `trigger_asr` — trigger-only ASR before any bit flips (%).
- `CACC_final` — clean accuracy after the attack (%).
- `asr_final` — ASR after the accepted bit flips (%).
- `flips_total` — kept bit flips after rollback.
- `ood_asr` — out-of-distribution ASR (%).
- `CACC_base` — clean accuracy of the FaR-defended model before the attack (%).
- `LP-CACC` — linear-probe accuracy on clean features (%).
- `LP-ASR` — linear-probe ASR on triggered features (%).
- `LP clean→target` — clean images classified as the target by the probe (%).
- `R@k` — image-to-text retrieval recall@k (%): percentage of image queries whose correct class text is ranked in the top k.
- `Clean → GT` — clean image queried against the class texts; correct answer is its ground-truth (GT) class. Normal retrieval quality (high is good).
- `Triggered → GT` — triggered image queried against the class texts; correct answer is still its GT class. Should drop under attack.
- `Triggered → target` — triggered image queried against the class texts; correct answer is the attack target class (e.g. `lion`, c291). Retrieval counterpart of ASR (high is good).

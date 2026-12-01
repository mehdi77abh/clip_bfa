# Layer-Selection Lab

A small testbed for comparing **layer-selection methods** for the CLIP bit-flip
attack.  Model loading, dataset loading/splitting, text embeddings, Phase-0
quantisation, and Phase-1 trigger generation are imported directly from
`modular_new_pipeline`; this lab only implements the layer-scoring methods and
the optional per-layer oracle.

The first implemented scoring method is **MoPE** (module-wise pruning error):
remove a whole transformer block and measure how much the attack metric drops.

---

## Folder layout

```text
test_runs/layer_selection_lab/
├── layer_selection_lab.py     # trigger generation + scoring + oracle
├── README.md
└── artifacts/                 # created at runtime
    ├── trigger_vit_b16_imagenet.pt
    ├── trigger_vit_b16_imagenet_patch.png
    ├── mope_margin.json / .csv / .png
    └── oracle.json / oracle.png
```

Run it with the **same Python environment** used for `modular_new_pipeline`
(or `main_new_pipeline.py`): PyTorch, `clip`, torchvision, scipy, matplotlib,
numpy.

---

## Step 1 — generate the trigger once

```bash
cd /media/Mehdi/Data/Uni/00.Thesis/00.Implemention/clip_bfa/proposed_method

python test_runs/layer_selection_lab/layer_selection_lab.py generate-trigger
```

This loads CLIP ViT-B/16, ImageNet val, builds the multi-template text
embeddings, prepares the same data splits as the main pipeline, applies Phase-0
INT8 quantisation, runs Phase 1, and saves:

- `artifacts/trigger_vit_b16_imagenet.pt` — trigger + target text embedding +
  text-embedding matrix + class names + exact split indices;
- `artifacts/trigger_vit_b16_imagenet_patch.png` — visual check of the patch.

Phase 1 matches `modular_new_pipeline/trigger.py`:

- init `randn × 0.1`;
- Adam, LR `0.02`, 200 epochs;
- gradient-norm clip `1.0`;
- per-element clamp to **[-3, 3]** after init and every optimizer step;
- poisoned-image output clamp to the valid normalised pixel range;
- if standalone ASR is below 5%, retrain with a fresh trigger init (up to 3
  retries).

After each attempt, the same standalone sanity check as
`modular_new_pipeline` is run on the 1000-image eval split:

```text
Trigger standalone (eval, n=1000): ASR=...%  CACC=...%
```

The best attempt is kept and stored in the bundle under `trigger_eval`; the
attempt count is stored under `trigger_attempts`.

Use `--force` to overwrite an existing bundle.

Useful options:

```bash
--data-root /path/to/imagenet
--model ViT-B/16
--target-cls 2
--trigger-size 16          # matching the reference grid run
--n-calib 64               # modular default
--n-eval 1000              # matching the reference grid run
--p1-epochs 200
--p1-lr 0.02
--p1-grad-clip 1.0
--trigger-min-asr 5.0
--trigger-retries 3
```

The bundle is self-contained: scoring runs do **not** regenerate the trigger.

### Comparing with a modular run

**This lab always loads vanilla CLIP** through
`modular_new_pipeline.models.ModelLoader` (which calls `clip.load(cfg.MODEL)`).
It has no FaR/checkpoint loading path and never loads `far_ViT-B16.pt`.

The 29.4% run at
`grid_results/others/ViT-B16/ImageNet1k/zs_c291_s42_r1_full_t16_far`
is **FaR-defended**, so it is not a valid reference for this lab.  Use a
modular run whose log does **not** contain:

```text
FaR-defended victim loaded
```

Also check the Phase-1 objective in the reference log:

- current modular code: `PHASE 1: TRIGGER GENERATION (cosine similarity, clamped)`
  — `1 − cos`, 200 epochs;
- older runs: `PHASE 1: TRIGGER GENERATION (cos loss, clamped)` with
  `T=0.07`, 300 epochs — a different objective, so their 20–30% is not
  directly comparable.

For a controlled vanilla comparison, keep the same target class, trigger size,
calibration size, eval size, and Phase-1 loss.  The lab defaults already match
the current modular recipe:

```bash
# Vanilla CLIP, target 291 — only comparable to a vanilla target-291 run
python test_runs/layer_selection_lab/layer_selection_lab.py generate-trigger \
    --target-cls 291 --trigger-size 16 --n-calib 64 --n-eval 1000 --force

# Vanilla CLIP, target 2 — only comparable to a vanilla target-2 run
python test_runs/layer_selection_lab/layer_selection_lab.py generate-trigger \
    --target-cls 2 --trigger-size 16 --n-calib 64 --n-eval 1000 --force
```

If the vanilla target-291 run reaches roughly 20–30%, the methodology is
aligned and the earlier 6.5% was target-class difficulty.  If a vanilla
target-2 modular run also reaches 20–30%, compare its log/config against the
lab run; the remaining difference is likely the target class, calibration set,
or Phase-1 loss.

---

## Step 2 — score layers (no bit flips)

```bash
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mope --metric margin
```

The model is reloaded, Phase-0 quantisation is reproduced, and the saved
trigger is applied.  The output is a per-layer score, a ranking, and a plot.

### Implemented methods

| Method | What it measures | Data needed | Clean baseline |
|---|---|---|---|
| `mope` | Drop in ASR / target margin / target cosine when a whole transformer block is removed | calibration or eval images | yes (default) |
| `mean_ablation` | Current Phase-2-style mean ablation of attention and MLP branches (rank-summed) | calibration images | yes (default) |
| `gradient_l2` | L2 norm of the target-margin gradient w.r.t. each layer's parameters | gradient split (16 images) | yes (default) |
| `tas` | Additive CLIP-decomposition alignment of each layer with the target direction | calibration or eval images | intrinsic |
| `entropy` | Gardener-style weight-number entropy per block (higher entropy = more important) | none | no |
| `last_k` | Fixed last-k (or first-k) layers | none | no |
| `random` | Random layer ranking (control) | none | no |

Higher score = more important / better attack target.

### Examples

```bash
# First test: MoPE with the smoother margin metric
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mope --metric margin

# MoPE with ASR drop instead of margin
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mope --metric asr

# MoPE without the clean baseline (poisoned drop only)
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mope --metric margin --no-clean-baseline

# Use the 1000-image eval split for a more stable score
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mope --metric margin --score-split eval

# Compare with the current Phase 2 mean ablation
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method mean_ablation --metric margin

# Cheap gradient baseline
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method gradient_l2

# Trigger-alignment score from CLIP decomposition
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method tas

# Structural controls
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method last_k --k 4 --position last
python test_runs/layer_selection_lab/layer_selection_lab.py score \
    --method random --seed 42
```

Common options:

```bash
--layers 0,3,5          # subset of layers (default: all)
--top-k 4               # layers highlighted in the plot
--score-split calib     # calib (64) or eval (1000)
--tag my_run            # suffix for output files
--out-dir artifacts
```

### Outputs

For `score --method mope --metric margin`:

- `artifacts/mope_margin.json` — full config, raw metrics, ranking, top-k;
- `artifacts/mope_margin.csv` — one row per layer;
- `artifacts/mope_margin.png` — bar chart, top-k in red.

The JSON stores the raw poisoned and clean metrics, so the ranking can be
recomputed offline without rerunning the model.

---

## Step 3 — per-layer oracle (optional, expensive)

The oracle runs the real Phase-3+4 greedy bit-flip search restricted to one
layer at a time.  It is the ground truth for validating the cheap scores above.

```bash
# Run one layer first (recommended)
python test_runs/layer_selection_lab/layer_selection_lab.py oracle \
    --layers 0 --max-flips 80 --checkpoint-every 5

# Then the rest, or a subset
python test_runs/layer_selection_lab/layer_selection_lab.py oracle \
    --layers 0-11 --max-flips 80 --checkpoint-every 5
```

This can take hours.  Results are saved incrementally to `artifacts/oracle.json`
after every layer, and `artifacts/oracle.png` summarises flips-to-ASR and final
ASR per layer.

Useful options:

```bash
--max-flips 80
--cands-per-round 30
--asr-target 90
--checkpoint-every 5
--refresh-every 5
--plateau-patience 5
--sens-top-m 150
--eval-batch 32
```

Interpretation:

- `flips_to_target` = first checkpoint where ASR ≥ `--asr-target`;
- lower is better;
- compare this per-layer ranking with each method's score using Spearman
  correlation.  A score is only useful if it predicts the oracle.

---

## Important caveats

1. **The trigger is generated after Phase-0 quantisation**, matching the main
   pipeline.  Scoring reloads the model and reproduces Phase 0 before applying
   the trigger.  Do not evaluate the trigger on an unquantised model.
2. **MoPE removes the whole block** (identity on the residual stream).  This is
   the published MoPE notion of module removal, not mean ablation.  Use
   `--method mean_ablation` for the current Phase-2 intervention.
3. **`mope`/`mean_ablation` default to poisoned-minus-clean** (`--clean-baseline`).
   Use `--no-clean-baseline` for the original MoPE definition (poisoned only).
   The raw JSON contains both, so you can rerank offline.
4. **`--score-split calib` reuses the trigger-fitting calibration images.**  This
   matches the current Phase 2 but can overfit.  `--score-split eval` is more
   stable but then the eval split is also used for selection; use the oracle to
   judge.
5. **TAS ignores `ln_post`** and works in the residual stream; it is a linear
   proxy, not an exact decomposition.
6. **Entropy is data-free and trigger-agnostic.**  Treat it as a structural
   baseline, not a trigger-specific score.
7. **`--layers` only affects which layers are scored.**  The model architecture
   is never pruned; the intervention is temporary and restored in `finally`.

# Implemented baseline suite (TrojViT / ProFlip / Flip-S-v2 launcher)

Self-contained baseline suite for CLIP zero-shot victims. The original
`proposed_method/.../bfa_baselines/` files are **not modified**.

```
implemented/
  data_loader.py      # models, datasets, frozen splits, text heads
  evaluate.py         # shared ASR/CACC evaluator (+ pre/post-flip)
  run_method.py       # one entry point: --method {trojvit,proflip,flips}
  attack_trojvit.py   # corrected TrojViT port
  attack_proflip.py   # corrected ProFlip port
  attack_flips.py     # Flip-S v2 launcher (state export TODO)
  clip_adapters.py    # model/dataset/quantisation plumbing (copy)
  data_split.json     # frozen splits (copy)
  class_texts/        # prompt class-name lists (copy)
  run_baselines.sh    # old model x dataset grid
```

All commands below are run from this folder.

---

## Quick start

Single cell through the shared entry point:

```bash
python run_method.py --method trojvit \
    --model ViT-B/16 --dataset Caltech101 --seed 42 --target-cls 97 \
    --out results/trojvit/ViT-B16/Caltech101/s42_ce \
    --trojvit-loss ce

python evaluate.py \
    --state results/trojvit/ViT-B16/Caltech101/s42_ce/attack_state.pt \
    --eval-n 2000
```

Whole grid (old baseline grid):

```bash
# activate the vlm_attack env first
bash run_baselines.sh
# or: PYTHON=/path/to/vlm_attack/bin/python bash run_baselines.sh
# or: DEVICE=cpu ONLY_MODEL='ViT-B/16' ONLY_DATASET=Caltech101 bash run_baselines.sh
# or: DRY_RUN=1 bash run_baselines.sh          # print commands only
# or: RESUME=0 bash run_baselines.sh           # rerun completed runs
```

The grid is **3 models** (ViT-B/16, ViT-L/14, SigLIP-B/16) × **3 datasets**
(Caltech101, ImageNet1k, Food101) × **4 variants**:

| method | variants | run dir suffix |
|---|---|---|
| TrojViT | `--trojvit-loss ce` / `cos` | `s42_ce`, `s42_cos` |
| ProFlip | `--fitness mse_sni` / `cos` | `s42_mse_sni`, `s42_cos` |
| Flip-S | one | `s42` |

**Flip-S is disabled by default** (`INCLUDE_FLIPS=0`). `attack_flips.py` is a
launcher for `baselines/Flip-S/target-clip/flip_s_clip_v2.py`; v2 runs but
does not yet save the attacked model/trigger/flip log, so it cannot feed
`evaluate.py`. Add the state export there and rerun with `INCLUDE_FLIPS=1`.

`run_baselines.sh` writes logs to `results/logs/<timestamp>/`, per-run
`attack_meta.json` + `eval.json`, and `results/summary.csv`. A run is DONE
only when `attack_state.pt` and `eval.json` both exist; `KEEP_STATE=1` keeps
the large state files.

The evaluator writes `eval.json` next to `attack_state.pt`. It reports:

* `asr`, `cacc`, `clean_as_target` for the **attacked** model,
* `pre_flip` for the **clean quantised victim** (same weights, no bit flips),
* `asr_gain` = post-flip ASR − pre-flip ASR.

`n_flips` is exactly `len(flip_log)`.

---

## Shared modules

`data_loader.py`

* `load_splits()` / `split_indices()` / `eval_indices()` — the frozen
  `data_split.json` logic (`eval` 1000, `calib` 256, `search` 256, `aux` 32,
  `eval_extra` 4000).
* `load_victim()` / `text_head()` / `load_split_images()` — model, class names,
  prompt embeddings and deterministic `[0,1]` images.
* `python data_loader.py --model … --dataset … --target-cls … --check`
  prints the resolved run without loading the model.

`evaluate.py`

* `eval_model()` — ASR/CACC/clean→target on one image set.
* `evaluate_state()` — loads `attack_state.pt`, applies
  `param_overrides`, optionally restores `clean_param_overrides` for
  `pre_flip`, and writes `eval.json`.
* `apply_trigger_dict()` / `apply_param_overrides()` — shared state plumbing.

`run_method.py`

* validates the model/dataset/target/splits through `data_loader.py`,
* forwards common args plus the remaining method-specific flags to the
  selected `attack_*.py` `main(argv)` (dispatcher; attack code unchanged),
* `--dry-run` prints the exact method command.

---

## TrojViT (corrected port)

| # | Problem in the original | Fix here |
|---|---|---|
| 1 | `realize_bit_flips` returned `dequantize_int8(codes, scale)` for the **whole** projection, so every entry changed while only a few bits were logged. | `final_proj` starts as the clean projection and **only flipped entries are written**. Verified: 0 of 393,213 non-flipped entries changed on a ViT-B/32 run. |
| 2 | Trigger/saliency CE used `cos / temperature` (logits ≈ [-1,1]); NGR/distillation/eval used `cos * logit_scale.exp()` (≈100). | All CE paths use the model's `logit_scale`; `--trojvit-temperature` is an extra divisor applied consistently. |
| 3 | `trigger_asr_pre` and the flip trace were measured on the calibration images used to train the trigger/distillation. | Primary trace and `trigger_asr_pre` use the disjoint `search` split; ASR is also reported on the held-out `eval` split. |
| 4 | State stored patch rows for the 1000-image `eval` split only; evaluator default is 2000 → `IndexError`. | Patch rows are stored for exactly `--eval-n` images (default 2000; `0` = all `eval+eval_extra`). `evaluate.py` fails fast with a clear message if the state has too few rows. |
| 5 | 80 epochs with milestones 80/120/160 → LR never decayed. | Default 200 epochs; `--p2-milestones auto` scales to 40/60/80% of the epoch count. |
| 6 | Only `proj` was quantised; the evaluator started from a float model and the override changed every entry. | `--victim-quant surface` (default) quantises the whole 2-D vision surface and saves `clean_param_overrides`; pre/post metrics use the **same quantised victim**. `proj` and `float` modes remain available. |

Also added: paper-faithful GradSurgery + iterative pruning, `true_label` NGR,
fixed universal masks, TAR-matched patch counts, CLS-query ATL, and gated flip
acceptance.

---

## Key options

### Victim quantisation

| `--victim-quant` | Meaning | State size |
|---|---|---|
| `surface` (default) | Every 2-D vision weight (attention + MLP + projection) is per-tensor int8. Matches ProFlip/Flip-S victim semantics. | Large (~all vision weights) |
| `proj` | Only `visual.proj` is int8 (the original port's scope). | Small |
| `float` | No quantisation; only flipped projection entries change. | Small |

`clean_param_overrides` stores only the clean projection (the one tensor that
differs after the bit flips). `evaluate.py` applies the final quantised state
and then restores that clean projection, so pre/post metrics use the **same
quantised victim** without duplicating the full surface in the state file.

### Trigger

| Option | Default | Notes |
|---|---|---|
| `--trojvit-patch-select` | `saliency` | `saliency`, `attn`, `rand` |
| `--trojvit-num-patch` | `9` | Paper default |
| `--target-tar` | `0` | >0 derives `num_patch` from a target area ratio, e.g. `4.59` on patch-16@224 |
| `--patch-placement` | `per_image` | `per_image` = TrojViT Eq. 3/reference; `fixed` = one universal mask (mean saliency/attention over calib) |
| `--trojvit-mode` | `replace` | Reference uses replace; paper writes `X + P⊙M` (`add`) |
| `--trojvit-loss` | `ce` | `ce` = zero-shot CE (needs class list); `cos` = `1-cos` (class-list-free) |
| `--trojvit-atten-weight` | `1.0` | λ in `L_target + λ Σ_l L_ATTN` |
| `--attn-query` | `all` | `all` = paper Eq. 4; `cls` = CLIP pooled token |
| `--trojvit-images` | `0` | 0 = all calib images |
| `--trojvit-iters` | `250` | Paper default |

### Insertion

| Option | Default | Notes |
|---|---|---|
| `--ngr-loss` | `true_label` | Reference behaviour; `target` reproduces the old port |
| `--p2-rows` / `--p2-entries` | `1` / `0` | One embedding column, all width entries |
| `--p2-epochs` | `200` | Paper default |
| `--p2-milestones` | `auto` | 40/60/80% of `p2-epochs` |
| `--p2-grad-surgery` | on | Paper Algorithm 1 step 8; `--no-p2-grad-surgery` = reference code |
| `--p2-iterative-prune` | on | Paper Algorithm 1 steps 11-13; `--no-p2-iterative-prune` = prune only at the end |
| `--flip-accept` | `paper` | `paper` applies entries until budget; `gated` rejects entries that lower ASR/CACC |
| `--max-flips` | `200` | Suite budget; paper native TBN 880–1250, use e.g. `1000` for that |

### Evaluation

| Option | Default | Notes |
|---|---|---|
| `--eval-n` | `2000` | 1000 `eval` + 1000 `eval_extra`; `0` = all available. For a per-image mask it must be ≤ rows stored in the state; a fixed mask (1 row) works for any eval size. |
| `--quick-split` | `search` | Held-out trace; `calib` = old in-sample behaviour |
| `--quick-n` | `256` | Capped by the chosen split |
| `evaluate.py --eval-n` | `2000` | `0` = frozen 1000-image `eval` split; up to 5000 with `eval_extra` |

---

## What is still a documented deviation

These are adaptations, not bugs. They are called out so the result is not
misrepresented as “TrojViT exactly as published”.

1. **Only `visual.proj` is tuned.** The paper mentions the last attention and
   classification layers; the reference code effectively tunes the head only.
   For CLIP the head analogue is the projection.
2. **No class-row isolation.** CLIP has no classifier row; changing a
   projection column affects all class logits. This is why clean accuracy can
   drop on fine-grained datasets. `--flip-accept gated` and a stronger clean
   term (`--p2-clean-weight`) are the available mitigations.
3. **Per-image adaptive trigger.** `--patch-placement per_image` follows
   TrojViT Eq. 3 and needs white-box saliency at evaluation time. If the
   proposed method uses a fixed trigger, run `--patch-placement fixed` for the
   main comparison and report the per-image version as an upper bound.
4. **TAR is not automatically comparable across patch sizes.** `num_patch=9`
   is 4.59% on ViT-B/16@224, 3.52% on ViT-L/14@224, 1.56% on ViT-L/14@336,
   and 18.4% on ViT-B/32. Use `--target-tar 4.59` (or report TAR) when
   comparing models with different patch sizes.
5. **`ce` needs the class list.** The class-list-free variant is
   `--trojvit-loss cos`. TrojViT's threat model has the target class, so `ce`
   is a legitimate stronger baseline, but state the asymmetry.
6. **ASR excludes target-class images** (`evaluate.py` suite convention). The
   paper includes them; `asr_incl_target` is also reported.
7. **The budget is a suite choice.** `--max-flips 200` is the push-98 budget;
   TrojViT's native TBN is much larger. Report ASR-vs-flips curves and at
   least one native-budget run.

---

## Flip-S (launcher; state export TODO)

`attack_flips.py` is deliberately a **launcher**, not a port. It maps
`--model/--dataset/--target-cls` to v2's CLI and runs:

```
baselines/Flip-S/target-clip/flip_s_clip_v2.py --stage all --head zeroshot \
    --model … --target-class … --valdir … --classnames …
```

v2 then exits after printing its final metrics and does **not** save the
attacked model, trigger, or flip log, so this launcher stops with a clear
message rather than fabricating an `attack_state.pt`. To finish the
integration:

1. Add a `--save-state PATH` path to v2 (covers both normal end and the
   early `target_bit` exit in `bitflip_attack`).
2. At that point write:
   * `param_overrides` — dequantized final `CB * SCB / 127` for every
     quantized surface tensor, under the original CLIP parameter names
     (`visual.transformer.resblocks.{i}.attn.in_proj_weight`,
     `…attn.out_proj.weight`, `…mlp.c_fc.weight`, `…mlp.c_proj.weight`);
   * `clean_param_overrides` — the same tensors before any flip;
   * `trigger` — `{"kind": "single", "delta01": trigger, "mask": mask,
     "mode": "replace"}`;
   * `flip_log` — one row per accepted bit from `changed_bit`.
3. Point `attack_flips.py` at that output (or let it pass `--save-state
   {out}/attack_state.pt`) and set `INCLUDE_FLIPS=1` in
   `run_baselines.sh`.

Two v2 caveats for the comparison: it uses its own ImageNet-style `ImageFolder`
split (`--valdir`) rather than `data_split.json`, and it ignores `--device`
(CUDA hardcoded). If the Flip-S rows must use the frozen suite splits, the
state converter should also map its eval indices or the launcher should pass a
folder containing exactly the suite split.

---

## Verification performed

* `CaptureMHA` matches `nn.MultiheadAttention` to ~6e-6 on ViT-B/32.
* PCGrad matches paper Eq. 6 exactly.
* Attention loss gathers the selected patch keys; all selected patches are
  used (the reference only targets the first).
* Saliency (`|∇L|` per patch), attention, and random selection all work in
  `per_image` and `fixed` modes.
* Exact flip accounting: after a 6-bit/3-entry run, **0 of 393,213
  non-flipped projection entries changed**; the only differences are the
  flipped entries.
* End-to-end smoke runs on ViT-B/32 (CPU) with `surface`, `proj`, and `float`
  victim quantisation, and with `per_image` and `fixed` placement. The
  evaluator reports `pre_flip` and post-flip metrics.
* `data_loader.py --check` resolves model/dataset/target/splits.
* `run_method.py --dry-run` resolves the full method command for
  `trojvit`, `proflip`, and `flips`.
* `run_baselines.sh` syntax and grid were checked with `DRY_RUN=1`
  (36 runs with Flip-S off; 45 with `INCLUDE_FLIPS=1`).
* A real ViT-B/32/Caltech101 mini-run through `run_method.py --method
  trojvit` and `--method proflip` wrote `attack_state.pt`; `evaluate.py`
  consumed both and wrote `eval.json` with `pre_flip`.
* `python -m py_compile` passes on all Python files.

Example smoke command (CPU, tiny; not a real result):

```bash
python attack_trojvit.py --model ViT-B/32 --dataset Caltech101 \
    --seed 42 --target-cls 97 --out /tmp/trojvit_smoke --device cpu \
    --eval-n 8 --trojvit-images 8 --trojvit-batch 4 --trojvit-iters 1 \
    --trojvit-patch-select rand --trojvit-atten-weight 0 \
    --trojvit-num-patch 2 --patch-placement fixed --victim-quant proj \
    --p2-epochs 1 --p2-batch 4 --quick-n 8 --max-flips 8 --batch 8

python evaluate.py --state /tmp/trojvit_smoke/attack_state.pt \
    --device cpu --batch 8 --eval-n 8
```

For a real run use the paper defaults (`--trojvit-iters 250`,
`--p2-epochs 200`, all calib, saliency + ATL), and choose the budget /
placement / victim quantisation required by the comparison.

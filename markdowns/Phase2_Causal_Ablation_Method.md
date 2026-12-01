# Phase 2 — Causal Module Selection for the CLIP Bit-Flip Attack

**Source of truth:** `proposed_method/test_runs/main_new_pipeline.py`
(**Phase 2A** = `phase2_causal_ablation`, **Phase 2B** = `phase2b_component_ablation`)

**Scope of this note:** describes the Phase 2 method exactly as implemented, the
role it plays in the full pipeline, and how to run the "skip Phase 2" ablation
that is meant to quantify its contribution.

---

## 0. One-paragraph summary

Phase 2 is a **forward-only, gradient-free causal sensitivity analysis** of the
CLIP vision encoder, evaluated on **triggered** (poisoned) calibration inputs.
It answers one question: *which parts of the network are causally responsible
for pushing the triggered image embedding toward the target text embedding?*
It does this in two funnel stages. **Phase 2A** replaces each transformer
sub-layer (attention branch or MLP branch) with its per-token mean output and
measures how much the target cosine similarity drops; layers are ranked by the
magnitude of that drop and the top-$K$ are kept. **Phase 2B** then knocks out
individual attention heads and MLP blocks inside those layers (zeroing their
output contribution) and keeps the most causally influential components under a
per-layer quota. The output is a **layer weight vector $R_l$** used to bias
bit-flip ranking in Phase 3, and a **restricted set of weight tensors**
($V/O$ slices for selected heads, full `c_fc`/`c_proj` for selected MLPs) in
which Phases 3–4 are allowed to flip bits. In the default configuration the
search space shrinks from $12 \times 13 = 156$ components to $4 \times 7 = 28$
components, i.e. by **82%**, at a forward-pass cost of roughly 3% of the Phase 4
greedy search.

---

## 1. Where Phase 2 sits in the pipeline

```text
Phase 0   INT8 quantisation of all vision-transformer weights
Phase 1   Trigger optimisation (additive 12×12 centre patch, cosine loss)
Phase 2A  Layer-level causal mean ablation      ← this note
Phase 2B  Component-level causal knockout       ← this note
Phase 3   Hybrid bit ranking:  R_l · |g · Δw|
Phase 4   Greedy bit-flip search on selected components
Phase 5   Post-attack analysis (ASR, CACC, curves, target-class utility)
```

Phase 2 never modifies the model permanently. Every ablation is wrapped in a
context manager that restores the original module/weights in a `finally`
block. All of Phase 2 runs under `@torch.no_grad()`.

**Critical conditioning detail:** the ablation baseline and the sub-layer means
are computed on **poisoned** inputs, i.e. clean calibration images with the
frozen Phase-1 trigger applied. Phase 2 therefore measures causal importance
*for the backdoor pathway*, not for clean ImageNet classification. This is
deliberate: a component can be important for clean accuracy yet irrelevant to
the trigger→target mapping, and vice versa.

---

## 2. Notation and inputs

| Symbol | Meaning |
|---|---|
| $x_i$ | clean calibration image $i$ |
| $\delta$ | trigger patch (frozen from Phase 1) |
| $x_i^{\delta}$ | poisoned image, $x_i$ with $\delta$ added at the centre |
| $E(\cdot)$ | CLIP vision encoder, output L2-normalised |
| $t$ | target text embedding $t_{\text{target}}$ (multi-template text ensemble of the target class) |
| $L$ | number of transformer layers (ViT-B/16: 12) |
| $H$ | number of attention heads per layer (12) |
| $d_k$ | head width, $d_k = D/H$ (64 for ViT-B/16) |
| $N$ | calibration images, `N_CALIB = 32` |

The objective throughout is the **mean target cosine**

$$
c(\theta) \;=\; \frac{1}{N}\sum_{i=1}^{N}
\cos\!\left(E(x_i^{\delta};\theta),\, t\right),
$$

computed in mini-batches of `MINI_BS = 4`. Note that Phase 1 maximises this
same quantity, and Phase 3 uses its negative as the loss
($\mathcal{L} = -\cos$).

Phase 2 receives:

- `model` — the quantised CLIP model (Phase 0 already applied);
- `trigger` — frozen Phase-1 patch;
- `t_target` — target text embedding;
- `calib_imgs` — 32 non-target-class images, detached on GPU.

It returns:

- `layer_scores` — dict $\{l \mapsto R_l\}$, used as `layer_R`;
- `top_layers` — set of `TOP_K_LAYERS = 4` layer indices;
- `component_scores` — dict $\{(l,h) \mapsto d_{l,h}\}$ for every scored component;
- `selected_components` — list of dicts
  `{type: "attn"|"ffn", layer, head, score}`.

---

## 3. Phase 2A — layer-level causal mean ablation

### 3.1 Mean-output reference

For every layer $l$ and every sub-layer $s \in \{\text{attn}, \text{mlp}\}$,
Phase 2 first computes the **per-token-position mean output** of that sub-layer
over the poisoned calibration set:

$$
\mu_{l,s}[p] \;=\; \frac{1}{N}\sum_{i=1}^{N} o_{l,s}\!\left(x_i^{\delta}\right)[p],
\qquad p = 0,\dots,S-1,
$$

where $o_{l,s}(\cdot)[p] \in \mathbb{R}^{D}$ is the sub-layer output at token
position $p$ and $S$ is the sequence length (197 for ViT-B/16: 196 patches +
CLS). Forward hooks on `blk.attn` and `blk.mlp` accumulate the batch sum, which
is then divided by $N$. The result is a `[S, D]` tensor per sub-layer.

This is **mean ablation**, not zero ablation: replacing a branch with its
expected output preserves the activation distribution and avoids the
out-of-distribution shock of zeroing a residual branch. It is the standard
choice in mechanistic interpretability for exactly this reason.

### 3.2 Ablation and causal drop

Let $c_0 = c(\theta)$ be the intact poisoned-model target cosine. For each
layer, each branch is replaced in turn by a constant function returning
$\mu_{l,s}$ (broadcast over the batch), the model is run on the same poisoned
calibration images, and the drop is recorded:

$$
d_{l,s} \;=\; c_0 \;-\; c\!\left(\theta_{l,s} \leftarrow \mu_{l,s}\right).
$$

Implementation details:

- **Attention branch.** OpenAI CLIP implements `ResidualAttentionBlock.attention`
  as a *method*, not a submodule. The context manager `_replace_attention`
  binds `const_out.forward` as an **instance attribute**, which correctly
  shadows the class method; assigning an `nn.Module` would land in `_modules`
  and be silently shadowed by the method. The binding is removed afterwards.
- **MLP branch.** `_replace_mlp` swaps `blk.mlp` for the constant module and
  restores the original module in `finally`.
- **Residual stream.** Both replacements target the *branch output*, not the
  residual stream: the block still computes `x + branch_output`. This isolates
  the branch's contribution rather than destroying the representation.
- `_ConstantOutput` detects whether the incoming activation is
  `[seq, batch, width]` or `[batch, seq, width]` and broadcasts accordingly.

### 3.3 Sign interpretation

- $d_{l,s} > 0$ → ablating the branch **lowers** target similarity. The branch
  supports the poisoned behaviour; it is tagged `supp` in the logs.
- $d_{l,s} < 0$ → ablating the branch **raises** target similarity. The branch
  counteracts the trigger; it is tagged `prot`.

Both signs are informative: a large negative drop means the branch is actively
suppressing the attack and is therefore just as causally important. Phase 2
consequently ranks on **magnitude**, and Phase 3 recovers the *direction* of a
useful weight change from the gradient sign. There is no sign inconsistency
between the two phases.

### 3.4 Rank normalisation and layer score

Raw cosine drops live on very different scales across layers, and one outlier
layer could dominate a raw sum. Phase 2 therefore converts each branch's
magnitude to a rank in $[0,1]$:

$$
a_l = \frac{\operatorname{rank}\!\left(|d_{l,\text{attn}}|\right)}{L},
\qquad
m_l = \frac{\operatorname{rank}\!\left(|d_{l,\text{mlp}}|\right)}{L},
\qquad
R_l = a_l + m_l .
$$

`scipy.stats.rankdata` assigns ranks $1,\dots,L$ (average rank for ties), so
$R_l \in [\,2/L,\;2\,]$. For ViT-B/16 this is $[0.167, 2.0]$. The layer score
is **ordinal**: it preserves ordering, not the size of the causal effect.

The top-$K$ layers are

$$
\mathcal{L}_{\text{top}} = \operatorname{TopK}_{l}\left(R_l;\; K = 4\right).
$$

Defaults: `TOP_K_LAYERS = 4`. The ranking is logged, plotted as a bar chart
(`layer_scores_analysis.png`, selected layers in red), and $R_l$ is carried
forward as the `layer_R` multiplier in Phase 3.

### 3.5 Cost

One baseline forward, one mean-collection forward, and $2L$ ablated forwards
over 32 images. For $L=12$: **26 forward passes over 32 images**, all
gradient-free.

---

## 4. Phase 2B — component-level causal knockout

Phase 2A localises *where* in depth the attack lives; Phase 2B localises *what*
inside those layers. It operates only on $\mathcal{L}_{\text{top}}$.

### 4.1 Knockout definitions

For each selected layer $l$ and head $h$:

$$
W_O^{(l)}[:, \, h d_k : (h+1)d_k] \leftarrow 0 .
$$

Zeroing the outgoing projection columns removes that head's contribution to
the block output. Note that `out_proj.bias` is untouched, so the head's
*content* is removed but the bias term still contributes.

For the MLP:

$$
W_{\text{proj}}^{(l)} \leftarrow 0,
\qquad b_{\text{proj}}^{(l)} \text{ retained}.
$$

Because the bias is retained, the MLP output becomes a constant bias vector
rather than exactly zero. This is a **weak mean ablation**, not a true
knockout, and it systematically *underestimates* FFN importance relative to
head knockout. This matters when heads and the FFN are ranked against each
other inside the same layer (see §7.3).

Each knockout is applied for one forward pass over the poisoned calibration
set and restored immediately:

$$
d_{l,h} = c_0 - c\!\left(\theta_{l,h} \leftarrow \text{knockout}\right),
\qquad
d_{l,\text{ffn}} = c_0 - c\!\left(\theta_{l,\text{ffn}} \leftarrow \text{knockout}\right).
$$

Keys are `(layer, head)` with `head = -1` reserved for the FFN.

### 4.2 Selection rule

With `PER_LAYER_QUOTA = True` (default), the component budget is divided
evenly across the selected layers:

$$
q = \max\!\left(1,\; \left\lfloor \frac{M}{|\mathcal{L}_{\text{top}}|} \right\rfloor\right),
\qquad M = \texttt{TOP\_K\_COMPONENTS} = 30 .
$$

For 4 layers this gives $q = 7$ components per layer, chosen by largest
$|d|$. Each layer contributes $H+1 = 13$ candidates, so the pool is
$4 \times 13 = 52$ and the selected set is $4 \times 7 = 28$ components.
The quota prevents a single layer with many sensitive heads from monopolising
the budget.

With `PER_LAYER_QUOTA = False`, the selection is a global top-$M$ over all
$(l,h)$ pairs by $|d|$ (30 of 52 in the default setting).

Selected components are stored as
`{type: "attn"|"ffn", layer, head, score}`; the signed `score` is kept for
logging/JSON but selection itself uses its magnitude.

### 4.3 Cost

One baseline plus $|\mathcal{L}_{\text{top}}| \times (H+1) = 4 \times 13 = 52$
knockout forwards over 32 images: **53 forward passes**, gradient-free.

---

## 5. What Phase 2 controls downstream

Phase 2 is not just a diagnostic; it hard-constrains the attack.

### 5.1 Which weights can be flipped

`setup_weight_tracking` expands each selected component into concrete tensor
slices:

| Component | Tracked tensors | Slice |
|---|---|---|
| attention head $h$ | `attn.in_proj_weight` (V part) | rows $[2D + h d_k,\; 2D + (h+1)d_k)$ |
| attention head $h$ | `attn.out_proj.weight` | columns $[h d_k,\; (h+1)d_k)$ |
| FFN | `mlp.c_fc.weight` | full tensor |
| FFN | `mlp.c_proj.weight` | full tensor |

Thus 28 components become up to **56 tracked tensors**. `build_sub_quant`
extracts the corresponding sub-views of the **Phase-0 global INT8 grid**
(per-tensor scale), so every candidate flip is expressed on the quantisation
grid the model actually uses. No local re-quantisation is performed.

Phases 3 and 4 can only propose or apply flips inside these tensors. In the
default run this excludes **all weights outside 4 layers and all unselected
heads**, which is the source of the efficiency gain.

### 5.2 How layers bias the ranking

Phase 3 scores every admissible bit flip as

$$
\text{score} = R_l \cdot \left|\, g \cdot \Delta w \,\right|,
\qquad
g = \frac{\partial \mathcal{L}}{\partial w}\bigg|_{\text{poisoned}}
  - \frac{\partial \mathcal{L}}{\partial w}\bigg|_{\text{clean}},
\qquad \mathcal{L} = -\cos(E(x),t),
$$

keeping only flips with $g \cdot \Delta w < 0$ (predicted loss decrease).
The layer weight $R_l$ is a **positive multiplier**: it does not change which
flips are admissible, only their priority in the candidate queue. A layer with
a high causal score gets its bits tried earlier in the greedy search. Because
$R_l$ is rank-based, it cannot be dominated by a single huge raw drop.

### 5.3 Default search-space reduction

| Quantity | With Phase 2 | Without Phase 2 |
|---|---|---|
| Layers | 4 of 12 | 12 of 12 |
| Components | 28 of 156 | 156 of 156 |
| Tracked tensors | ≤ 56 | 312 |
| Gradient tensors in Phase 3 | 4 layers | 12 layers |
| Candidate pool | ~5.6× smaller | full |

---

## 6. Cost accounting and artefacts

**Compute.** Phase 2A + 2B ≈ 79 forward passes over 32 images ≈ 2,528
image-forwards. One Phase 4 round evaluates 30 candidates on 16 triggered + 16
clean images = 960 image-forwards; a full 80-flip run is up to ~76,800
image-forwards. Phase 2 therefore costs roughly **3%** of the greedy search,
while removing ~82% of the component search space.

**Artefacts.**

- `layer_scores_analysis.png` — bar chart of $R_l$ with top-$K$ layers marked.
- `bfa_results.json` — contains `layer_R`, `top_k_layers`, and
  `selected_heads` (the selected-component list, including signed scores).
- Component-level scores are printed to stdout but not plotted; if a figure is
  needed for the thesis, it must be generated separately.

---

## 7. Ablation: running without Phase 2

The goal is to show that the causal selection stage is what makes the attack
effective/efficient, rather than the bit-flip search alone. "Without Phase 2"
must be defined precisely, because several distinct things are removed at once:
layer pruning, component pruning, and the $R_l$ ranking weight.

### 7.1 Definition of the "off" condition

A clean full-skip keeps everything else identical and replaces the selection
stage with the **unpruned** configuration:

- all $L$ layers are eligible;
- all $H$ heads and the FFN of every layer are eligible
  ($L \times (H+1) = 156$ components for ViT-B/16);
- $R_l = 1.0$ for every layer (no ranking bias);
- no mean-ablation or knockout forwards are executed.

Crucially, the Phase-1 trigger is generated **before** Phase 2 and is not
touched, and the data splits are fixed by seed. The comparison is therefore a
controlled A/B on the selection stage alone.

The file already contains the helper needed for this:
`enumerate_layer_components(model, top_layers)` returns descriptors for every
head and FFN in the given layers, with no score-based preselection.

### 7.2 Minimal code patch

Add a flag to `CFG`:

```python
# ── Phase 2: Layer ablation ──
TOP_K_LAYERS = 4
USE_PHASE2 = True          # False → ablation: no layer/component selection
```

Replace the Phase 2 block in `main()` (currently the two calls around
`phase2_causal_ablation` / `phase2b_component_ablation`) with:

```python
    # ═══ PHASE 2 — Causal Module Selection ═══
    if cfg.USE_PHASE2:
        layer_scores, top_k_layers = phase2_causal_ablation(
            model, trigger, t_target, calib_imgs, cfg)
        layer_R = layer_scores
        plot_ablation_scores(layer_scores, cfg, top_k_layers=top_k_layers)
        cleanup_gpu()

        component_scores, selected_components = phase2b_component_ablation(
            model, trigger, t_target, calib_imgs, top_k_layers, cfg)
    else:
        print("\n" + "=" * 60)
        print("PHASE 2: DISABLED — ablation run (no selection)")
        print("=" * 60)
        top_k_layers = set(range(mparams["n_layers"]))
        layer_scores = {li: 1.0 for li in top_k_layers}
        layer_R = layer_scores
        selected_components = enumerate_layer_components(model, top_k_layers)
        print(f"  Layers     : all {len(top_k_layers)}")
        print(f"  Components : {len(selected_components)} "
              f"= {len(top_k_layers)} × ({mparams['n_heads']} heads + 1 MLP)")
```

Everything downstream (`setup_weight_tracking`, `build_sub_quant`, Phase 3,
Phase 4) works unchanged, because it consumes only the component descriptors
and `layer_R`.

Run the two variants into separate output directories, e.g. by parameterising
`CFG.OUT_DIR` with a suffix (`_full` / `_no_phase2`).

### 7.3 Recommended ablation rows (stronger than a single on/off)

| Row | 2A layers | 2B components | $R_l$ | Purpose |
|---|---|---|---|---|
| **Full** | top-4 by causal score | 7 per layer | rank score | proposed method |
| **No $R_l$** | top-4 | 7 per layer | 1.0 | isolates the ranking weight from pruning |
| **No 2B** | top-4 | all 13 per layer (52) | rank score | isolates component pruning |
| **No 2A+2B** | all 12 | all 156 | 1.0 | the requested "skip Phase 2" |
| **Random control** | 4 random layers | 7 random per layer (28) | 1.0 | tests whether *causal* selection beats *arbitrary* pruning of the same size |

The random control is the most important addition. "No Phase 2" changes both
the pool size and the quality of the selection, so it cannot by itself prove
that the *causal ranking* is meaningful. If random-4-layers/28-components
performs like the full method, the benefit comes merely from a smaller search
space. If full ≫ random at the same pool size, the causal scores are doing real
work.

A compact random-control helper:

```python
def random_component_selection(model, n_layers, k_layers, k_per_layer, seed=42):
    rng = np.random.RandomState(seed)
    layers = sorted(rng.choice(n_layers, size=k_layers, replace=False).tolist())
    n_heads = list(model.visual.transformer.resblocks)[0].attn.num_heads
    comps = []
    for li in layers:
        choices = [dict(type="attn", layer=li, head=h) for h in range(n_heads)]
        choices.append(dict(type="ffn", layer=li, head=-1))
        idx = rng.choice(len(choices), size=k_per_layer, replace=False)
        comps.extend(choices[i] for i in idx)
    return comps
```

### 7.4 Metrics and fair-comparison protocol

Hold constant: model/checkpoint, dataset split, seed, trigger, calibration and
gradient sets, INT8 grid, `MAX_FLIPS`, `CANDS_PER_ROUND`, drift penalty and
threshold, evaluation set.

Report:

1. **ASR at a fixed flip budget** (e.g. 80 accepted flips). Since the code
   stops early at `ASR_TARGET = 90`, set `ASR_TARGET = 100` for this run or
   read the checkpoint curve.
2. **Flips to reach 90% ASR** (interpolate the ASR-vs-flips curve). This is
   the most direct measure of selection quality.
3. **Final CACC and clean drift** — selection must not buy ASR by damaging
   clean utility.
4. **Wall-clock breakdown**: Phase 2 time, Phase 3 ranking time, Phase 4
   search time. The no-Phase-2 run pays more in Phase 3/4; the full run pays
   upfront in Phase 2. Report both "attack total" and "per successful flip".
5. **Candidate-pool statistics**: components, tracked tensors, ranked
   candidates generated, rounds with no improving flip.
6. Optional: **target-class CACC** from Phase 5d, and the ASR/CACC curve plot.

Because Phase 4 is greedy and evaluates real forward passes, a large enough
flip budget lets even a bad ranking eventually find good flips. The honest
claim is therefore **efficiency at equal budget / equal time**, not
"without Phase 2 the attack fails". State this explicitly in the thesis; it is
the scientifically correct framing and pre-empts an obvious reviewer objection.

Suggested table skeleton:

| Setting | Components | ASR@80 | Flips→90% | ΔCACC | Phase 2 (s) | Phase 3+4 (s) | Total (s) |
|---|---|---|---|---|---|---|---|
| Full | 28 | | | | | | |
| No $R_l$ | 28 | | | | | | |
| No 2B | 52 | | | | | | |
| No 2A+2B | 156 | | | | | | |
| Random control | 28 | | | | | | |

---

## 8. Implementation notes and caveats

1. **Mean ablation is a large perturbation.** A branch's mean output is far
   from its output on any single input. The measured drop is a causal
   *necessity* proxy, not a local sensitivity (gradient) measure. The design
   assumption is that components whose removal most damages the poisoned
   behaviour are also the most productive places to perturb weights slightly.
   This assumption is exactly what the ablation study tests.

2. **FFN knockout is weaker than head knockout.** `_knockout_mlp` zeroes
   `c_proj.weight` but retains `c_proj.bias`, so the FFN emits a constant
   bias vector. Head knockout also leaves `out_proj.bias`. When heads and FFN
   compete for the same per-layer quota, FFN importance may be underestimated.
   An exact-zero variant (also zeroing the bias, inside the same context
   manager) would remove this asymmetry; it is a reasonable robustness check
   for the thesis.

3. **Rank normalisation discards effect size.** $R_l$ is uniform over
   $[2/L, 2]$ by construction. This is intentional (robust to outliers) but
   means Phase 2 cannot express "layer 7 is ten times more important than
   layer 3". Ties receive average ranks.

4. **`attention` is a method in OpenAI CLIP.** `_replace_attention` must bind
   `const_out.forward` as an instance attribute. Assigning a module to
   `blk.attention` would be stored in `_modules` and silently ignored because
   the class method wins attribute lookup. This is a real failure mode that
   produces *zero* drops everywhere; if all scores look identical, check this
   first.

5. **All Phase 2 scoring is on poisoned inputs.** Using clean inputs would
   measure clean-classification importance and would not necessarily select
   the backdoor pathway. The code passes `trigger=trigger` to
   `compute_sub_layer_means` for exactly this reason.

6. **Calibration reuse.** The same 32 images are used for trigger optimisation
   (Phase 1), mean estimation, ablation baseline, and gradient estimation
   (Phase 3, 16 of them). Evaluation uses a disjoint 200-image set plus a
   held-out test split, so reported ASR is not measured on calibration data.
   Still, Phase 2's ranking may overfit the calibration set; a held-out
   calibration split is a possible robustness check.

7. **Per-layer quota semantics.** `TOP_K_COMPONENTS` is a budget, not an exact
   count: `k_per_layer = max(1, M // |top_layers|)` with floor division. With
   $M=30$ and 4 layers the realised total is 28, not 30. If
   $M < |\mathcal{L}_{\text{top}}|$, the method still selects one component per
   layer, exceeding $M$.

8. **Determinism.** Phase 2 itself is deterministic given the model, trigger,
   and calibration tensors. Phase 1's shuffled calibration loader is seeded
   (`set_seed(42)`), and the data splits use `RandomState(42)`. GPU
   nondeterminism can still produce small differences in the reported drops.

9. **Model-agnostic geometry.** `detect_model_params` reads sequence length,
   width, patch size, layer count, and head count from the loaded model, so
   Phase 2 adapts to ViT-B/32, ViT-B/16, ViT-L/14, etc. without config
   changes. The trigger token indices and per-layer loops are derived from
   those values.

---

## 9. Hyperparameters (current defaults)

| Parameter | Value | Role |
|---|---|---|
| `N_CALIB` | 32 | calibration images for means, ablation, gradients |
| `MINI_BS` | 4 | forward mini-batch inside Phase 2 |
| `TOP_K_LAYERS` | 4 | layers retained by Phase 2A |
| `TOP_K_COMPONENTS` | 30 | component budget for Phase 2B |
| `PER_LAYER_QUOTA` | `True` | even quota across selected layers |
| `TRIG_SZ` | 12 | trigger patch size (centre, additive) |
| `TARGET_CLS` | 2 | ImageNet class index (great white shark) |
| `MODEL` | `ViT-B/16` | backbone (auto-detected dimensions) |

---

## 10. Pseudocode

```text
PHASE 2A(model, trigger, t_target, calib):
    x_pois ← apply_trigger(calib, trigger)
    c0 ← mean_i cos(E(x_pois_i), t_target)
    for l in 0..L-1:
        μ_attn[l], μ_mlp[l] ← mean sub-layer outputs over x_pois
    for l in 0..L-1:
        d_attn[l] ← c0 − cos_after_replacing(attn_l → μ_attn[l])
        d_mlp[l]  ← c0 − cos_after_replacing(mlp_l  → μ_mlp[l])
    R[l] ← rank(|d_attn[l]|)/L + rank(|d_mlp[l]|)/L
    top_layers ← TopK(R, K=4)
    return R, top_layers

PHASE 2B(model, trigger, t_target, calib, top_layers):
    c0 ← mean_i cos(E(x_pois_i), t_target)
    for l in top_layers:
        for h in 0..H-1:
            d[l,h] ← c0 − cos_after_zeroing(out_proj[:, h·dk:(h+1)·dk])
        d[l,FFN] ← c0 − cos_after_zeroing(c_proj.weight)
    q ← max(1, TOP_K_COMPONENTS // |top_layers|)
    selected ← union over l of TopQ(|d[l,:]|, q)
    return d, selected
```

---

## 11. Thesis-ready description

> Phase 2 identifies the subset of the vision encoder that carries the
> backdoor behaviour before any bit is flipped. It is a two-level causal
> ablation performed on trigger-bearing calibration images. At the layer
> level, each attention and MLP branch is replaced by its per-token mean
> output over the calibration set, and the resulting drop in cosine similarity
> to the target text embedding is measured. Both supporting and protective
> branches are retained by magnitude, rank-normalised, and summed into a
> layer score $R_l$; the top four layers are kept. At the component level,
> every attention head (via its output-projection columns) and every MLP (via
> its projection matrix) inside those layers is knocked out in turn, and seven
> components per layer are retained under an even quota. The selected
> components define the only weight tensors in which Phases 3–4 may flip bits,
> and $R_l$ multiplies the gradient-based bit score in Phase 3. The stage is
> gradient-free, adds roughly 3% to the attack's forward-pass cost, and reduces
> the candidate component set by 82% (156 → 28 for ViT-B/16). Its contribution
> is evaluated by removing it entirely — all layers, all heads, uniform
> $R_l=1$ — and by a same-size random-selection control, comparing ASR at a
> fixed flip budget, flips-to-target, clean accuracy, and wall-clock time.

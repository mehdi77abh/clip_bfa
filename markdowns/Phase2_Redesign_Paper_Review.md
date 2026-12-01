# Phase 2 Redesign — Paper Review

## Trigger-Specific Layer Scoring and Redundancy-Aware Selection

**Purpose.** The current Phase 2 (`phase2_causal_ablation` + `phase2b_component_ablation`
in `main_new_pipeline.py`) does not change the number of bit flips needed by Phases 3–4.
This review reads the pruning and interpretability papers in:

- `Vit-Clip pruning/`
- `Interperablity/`

and asks one question per paper:

1. **Can it produce a trigger-specific layer/component score** — a score that measures
   importance for the *trigger → target-class* pathway rather than generic clean accuracy?
2. **Can it support redundancy-aware selection** — a score that accounts for compensation
   between layers/heads, so that selected components are not functionally duplicated?

Papers that do neither are listed at the end and excluded.

> **Central caveat.** Attribution is not bit-flip leverage. A layer can carry a large
> share of the target signal yet contain no single weight whose one-bit change matters;
> conversely, a quiet layer can contain a highly leveraged bit. Every score below is a
> *candidate prior*, and must be validated against the real quantity: **flips-to-ASR**
> (or Δcos per flip) measured layer by layer. The review therefore ends with an oracle
> validation protocol, not just a ranked reading list.

**Quick answer.**

- **Trigger-specific layer scoring:** read **CLIP decomposition** first (additive
  target alignment, §3.3), then **MoPE-CLIP** (attack-metric removal, §3.1), then
  **Grad-ECLIP** (target-gradient norm, §3.4).
- **Redundancy-aware selection:** read **SITH** (head subspaces, §3.5), then
  **Layer Collapse** (neuron entropy, §4.1), then **Gardener** (data-free baseline,
  §4.3).
- **Best combined design:** trigger-alignment score + head-subspace overlap/entropy
  penalty, validated against a per-layer flips-to-ASR oracle (§7).

---

## 1. Rating scheme

**Trigger-specific layer scoring**

| Rating | Meaning |
|---|---|
| **High** | Gives a per-layer (and often per-head) score directly conditioned on the target text embedding; can be computed on poisoned inputs with little or no modification. |
| **Medium** | Gives a class/target-conditioned score, but needs a non-trivial adaptation (new objective, training, or proxy metric). |
| **Low** | Scores generic importance, clean accuracy, or input regions; only conceptual overlap. |

**Redundancy-aware selection**

| Rating | Meaning |
|---|---|
| **High** | Explicitly measures functional redundancy/overlap between layers or components, or selects jointly rather than independently. |
| **Medium** | Provides a usable redundancy proxy (feature overlap, entropy, effective rank) but not validated for selection. |
| **Low** | Prunes by magnitude/importance only; no compensation or overlap modelling. |

---

## 2. Summary matrix

| Paper | Venue / year | Trigger-specific layer scoring | Redundancy-aware selection | Best use in Phase 2 |
|---|---|---|---|---|
| **MoPE-CLIP** | CVPR 2024 | **High** | Low | Replace cosine-drop with attack-metric drop (ASR/margin) |
| **X-Pruner** | CVPR 2023 | Medium | Low | Class-conditional mask idea; too expensive to train |
| **CLIP decomposition** | ICLR 2024 | **High** | Low | Additive target-alignment score per layer/head |
| **Grad-ECLIP** | ICCV 2023 | **High** | Low | Gradient of target similarity w.r.t. each layer output |
| **SITH** | CVPR 2026 | Medium | **Medium–High** | Data-free head SVD: target alignment + head-subspace overlap |
| **GradToken** | Neural Networks 2025 | Medium | Low | Class-aware gradient decoupling; per-layer gradient norm |
| **Layer Collapse (NEPENTHE)** | TMLR 2026 | Medium | **High** | Neuron entropy per layer: linearizability/redundancy |
| **Multi-dim. collaborative pruning** | JKSU-CIS 2026 | Low | Low–Medium | Per-layer budget allocation; Gram importance baseline |
| **Entropy / Gardener** | arXiv 2026 | Low | Medium | Data-free block weight entropy baseline |
| **ViT-Slim** | CVPR 2022 | Low | Low–Medium | Learnable global masks; training-based, low priority |
| **Slide-CLIP** | IJCNN 2025 | Low | Medium | Layer-wise reconstruction error; weight redundancy only |
| **WDPruning** | AAAI 2022 | Low–Medium | Low | Intermediate classifiers as depth probes |
| **ViT-CX** | arXiv 2023 | Low | Low | Causal masks at input level, not modules |
| **SpLiCE** | NeurIPS 2024 | Low | Low | Concept decomposition, not localisation |
| **CLSClip** | arXiv 2023 | Low | Low | Text-CLS guidance for segmentation, not scoring |
| **CaPL** | ICCV 2023 | Low | Low | Causal prompt learning, not module selection |

**Source files.** `MoPE-CLIP.pdf`; `X-Pruner.pdf`; `clip-decomposition.pdf`;
`Grad-ECLIP.pdf`; `SITH.pdf` / `SITH-CVF.pdf` (same paper); `GradToken.pdf`;
`Layer_Collapse_Can_be_Induced_by_Unstructured_Pruning.pdf`;
`Multi-dimensional_collaborative_pruning...pdf`;
`Entropy_Reveals_Block_Importance...pdf`; `ViT-Slim.pdf`; `SlidePruner-CLIP.pdf`;
`02102-YuF.pdf`; `ViT-CX.pdf`; `SpLiCE.pdf`; `CLSClip.pdf`;
`Causality-guided_Prompt_Learning...pdf`.

---

## 3. Core papers

### 3.1 MoPE-CLIP — Module-wise Pruning Error

**Citation:** *MoPE-CLIP: Structured Pruning for Efficient Vision-Language Models
with Module-wise Pruning Error Metric*, CVPR 2024 (arXiv:2403.07839).

**What it does.** Defines module importance as the **actual downstream performance
drop** caused by removing that module, instead of a magnitude or activation proxy:

$$
\mathrm{MoPE}_\theta \;=\; Z[f_\phi] \;-\; Z[f_{\phi-\theta}],
$$

where \(Z\) is a zero-shot evaluation function (Recall Mean for retrieval), \(\theta\)
is a head, a group of FFN neurons, or an entire transformer layer, and \(f_{\phi-\theta}\)
is the model with that module removed. Higher MoPE = more important. Cost tables are
built for heads, neuron groups, and layers, then a width-first-then-depth pruning
schedule is chosen. Scoring is forward-only and parallelisable; retraining/distillation
is only needed to recover the pruned model, not to compute the score.

**Trigger-specific layer scoring — High.** This is the cleanest published template
for Phase 2. Replace \(Z\) with the attack metric:

- \(Z_{\text{ASR}}\) = ASR on a held-out poisoned evaluation set, or
- \(Z_{\text{margin}}\) = mean target margin
  \(\cos(e,t) - \max_{c\neq t}\cos(e,c)\) on poisoned inputs, or
- \(Z_{\text{cos}}\) = mean target cosine (what Phase 2 currently uses, but measured
  after *complete* module removal rather than mean replacement).

Then \(\mathrm{MoPE}_{l}\) is the drop in the attack metric when layer \(l\) is removed,
computed on poisoned inputs. This is exactly "trigger-specific layer scoring" with a
directly interpretable unit: *how much ASR/margin do I lose if this layer is gone?*
Applying the same to heads gives Phase 2B a target-aligned score.

**Redundancy-aware selection — Low.** MoPE evaluates modules independently; it does
not model compensation between them. A redundant layer can still show a large MoPE if
its replacement path is not equally trained.

**Adaptation recipe.**

1. Use 64–200 held-out *poisoned* images (not the 32 calibration images used to fit
   the trigger).
2. For each layer \(l\): replace the layer output with its mean (or skip the layer)
   and compute ASR/margin.
3. For each head inside the top layers: zero the head's `out_proj` columns and compute
   the same.
4. Rank by drop; keep top-\(K\).
5. Do **not** use `TOP_K_COMPONENTS // len(top_layers)`; see §5.

**Cost.** One forward pass per module over the evaluation set. For 12 layers ×
(12 heads + 1 FFN) = 156 forwards, still far cheaper than a full greedy search.
**Caveat.** ASR is discrete and high-variance on small sets; margin is smoother.
Use margin for ranking and ASR for reporting.

---

### 3.2 X-Pruner — Explainability-aware class-conditional masks

**Citation:** *X-Pruner: eXplainable Pruning for Vision Transformers*, CVPR 2023
(arXiv:2303.04935).

**What it does.** Learns a **class-level mask** for every prunable unit. For attention
head \(h\) in layer \(l\):

$$
M^H_{l,h} \in \mathbb{R}^{C \times d},
$$

where \(C\) is the number of classes; the row \(M^H_{l,h,c}\) quantifies the head's
contribution to class \(c\). Linear layers get an analogous mask
\(M^F_l \in \mathbb{R}^{C\times m\times n}\). The mask multiplies the weights during
the forward pass. Training minimises cross-entropy plus a smoothness term (second
derivative of the mask w.r.t. input) and an \(\ell_2\) sparsity term. A differentiable
threshold then learns a **layer-wise pruning rate**. Reported training is ~50 epochs
and ~300 V100 GPU-hours for DeiT.

**Trigger-specific layer scoring — Medium.** The class-conditional mask is
conceptually close to what we want: importance *for the target class* rather than
global importance. One could set \(c = \) target class and train on poisoned images.
But this is a training-based method, not a one-shot score, and the mask is optimised
for clean cross-entropy, not for bit-flip leverage.

**Redundancy-aware selection — Low.** The sparsity term discourages many units from
being active, but there is no explicit compensation/overlap term.

**Adaptation recipe.** Not recommended as a drop-in. The useful idea is:
*condition importance on the target class and on the poisoned distribution*. A cheap
approximation is a **target-conditioned gradient mask** (see Grad-ECLIP/GradToken)
rather than training X-Pruner's full mask. If training is acceptable, replace the
class label with the target class and train only on poisoned calibration data; the
learned layer-wise rates then give a target-specific depth profile.

**Caveat.** The paper's value is the *formulation*, not the runtime. Full replication
is too expensive for a per-attack Phase 2.

---

### 3.3 CLIP decomposition — additive layer and head contributions

**Citation:** *Interpreting CLIP's Image Representation via Text-Based Decomposition*,
ICLR 2024 (arXiv:2310.05916).

**What it does.** Exploits the residual structure of CLIP ViT to write the final image
representation as a **sum of direct contributions** from the input CLS token, each MSA
block, and each MLP block:

$$
M_{\text{image}}(I)
= P\big[Z^0_{\text{cls}}\big]
+ \sum_{l=1}^{L} P\big[\mathrm{MSA}_l(Z^{l-1})\big]_{\text{cls}}
+ \sum_{l=1}^{L} P\big[\mathrm{MLP}_l(\hat Z^l)\big]_{\text{cls}} .
$$

The MSA term is further decomposed over heads and tokens:

$$
\big[\mathrm{MSA}_l(Z^{l-1})\big]_{\text{cls}}
= \sum_{h=1}^{H}\sum_{i=0}^{N} c^{i,l,h},
\qquad
c^{i,l,h} = P\,x_i^{l,h},
$$

so the contribution of head \((l,h)\) is
\(c^{l,h}_{\text{head}} = \sum_i c^{i,l,h}\), and everything lives in the joint
text–image space. The paper's clean-model findings: **the last four MSA layers carry
most of the direct effect; MLPs have a negligible direct effect** (1–3% accuracy drop
when all MLPs are mean-ablated).

**Trigger-specific layer scoring — High.** This is the most directly usable idea in
the folder. On poisoned inputs, compute the additive contribution of each layer/head
and measure its alignment with the target text embedding:

$$
s^{\text{poison}}_{l} = \big\langle t_{\text{target}},\; c^{l}_{\text{layer}} \big\rangle,
\qquad
s^{\text{clean}}_{l} = \big\langle t_{\text{target}},\; c^{l}_{\text{layer, clean}} \big\rangle,
\qquad
\Delta_l = s^{\text{poison}}_{l} - s^{\text{clean}}_{l}.
$$

\(\Delta_l\) is a **trigger-specific contribution score**: how much this layer adds to
target alignment only when the trigger is present. The same computation per head gives
Phase 2B a target-specific head score. It requires **one forward pass** over the
calibration set (plus one clean pass), no ablation, no gradients, and no retraining.

Because the decomposition is additive, \(\sum_l \Delta_l\) approximates the total
trigger-induced change in target alignment (up to LayerNorm/projection). This gives a
principled budget: layers can be ranked by their share of the total \(\Delta\), and
Phase 3's \(R_l\) can be set to the normalised share instead of a rank sum.

Unlike the current Phase 2, this is a **purely observational decomposition**: it does
not replace activations, so it avoids the out-of-distribution/spoofing critique of mean
ablation. The trade-off is that it is not a causal intervention — it does not tell you
what happens if the layer is removed or perturbed, only how much it naturally
contributes.

**Redundancy-aware selection — Low.** The decomposition is additive, not redundancy
aware. Two heads with similar contributions are both scored high even if one is
compensating for the other.

**Adaptation recipe.**

1. Hook the CLS-token output of every MSA and MLP block on poisoned calibration images.
2. Project each contribution into the joint space with CLIP's visual projection
   (`visual.proj`), handling `ln_post` (see caveat).
3. Compute \(c^{l}_{\text{layer}}\) and \(c^{l,h}_{\text{head}}\).
4. Score by \(\langle t_{\text{target}}, c\rangle\), and subtract the clean baseline.
5. Rank layers/heads; use the score as a continuous weight rather than a hard gate if
   possible.

**Caveats.**
- The derivation ignores LayerNorm; the paper addresses this in its appendix. In code,
  fold or apply `ln_post` consistently before comparing.
- It measures **direct** contributions, not indirect effects through later layers.
- Additive contribution is not sensitivity to a small weight change. It is a strong
  *prior*, not a guarantee of bit-flip leverage.
- The "last four MSA layers dominate" result is for clean zero-shot classification;
  re-check it for the poisoned target objective.

---

### 3.4 Grad-ECLIP — gradient of target similarity w.r.t. layer outputs

**Citation:** *Gradient-based Visual Explanation for Transformer-based CLIP*,
ICCV 2023.

**What it does.** Decomposes the CLIP image–text matching score \(S_T(f_I)\) through
the last attention layer:

$$
S_T(f_I) \approx S_T(w_c\,o_{\text{cls}})
\approx S_T\!\Big(w_c \sum_i w_i v_i\Big),
\qquad
w_c = \frac{\partial S_T(f_I)}{\partial o_{\text{cls}}},
$$

and produces a heatmap \(H_i = \mathrm{ReLU}(\sum_c w_c w_i v_i)\). The explanation can
be aggregated recursively over layers. The paper uses the last layer for images and
the last eight for text; it reports that involving lower layers adds noise to the
*heatmap*.

**Trigger-specific layer scoring — High (with a small adaptation).** The core quantity
is the gradient of the target similarity w.r.t. an intermediate layer's class-token
output. Per layer, compute

$$
g_l = \left\| \frac{\partial \cos(E(x^\delta), t_{\text{target}})}{\partial z_l} \right\|_2
\quad\text{or}\quad
\left\| \frac{\partial \,\mathrm{margin}(x^\delta)}{\partial z_l} \right\|_2,
$$

and take the poisoned-minus-clean difference
\(\Delta g_l = g_l^{\text{poison}} - g_l^{\text{clean}}\).
This is a **one-backward-pass** trigger-specific score, much cheaper than the current
\(2L\) mean-ablation forwards, and it is aligned with the gradient logic Phase 3
already uses.

**Redundancy-aware selection — Low.** Gradient norms are local and independent; no
compensation modelling.

**Adaptation recipe.** Register hooks on each block's CLS output; run one poisoned
forward/backward and one clean forward/backward; record \(\|\partial \mathcal{L}/
\partial z_l\|\) for each layer; rank by the differential norm. For heads, hook the
per-head output before `out_proj` and compute the same norm.

**Caveats.**
- The paper's finding that lower layers add heatmap noise does **not** imply lower
  layers are irrelevant to bit-flip leverage; gradient norms at lower layers may still
  be informative.
- Gradient magnitude can be dominated by a few coordinates; consider clipping or
  normalising per layer.
- Like all local measures, it may miss a high-leverage bit whose effect is second-order.

---

### 3.5 SITH — data-free head SVD and concept directions

**Citation:** *From Weights to Concepts: Data-Free Interpretability of CLIP via
Singular Vector Decomposition*, CVPR 2026 (arXiv:2603.24653). The folder contains two
copies (`SITH.pdf`, `SITH-CVF.pdf`); they are the same paper.

**What it does.** For each attention head, forms the value–output matrix

$$
W^{VO}_h = W^O_h W^V_h,
$$

factorises it with SVD,

$$
W^{VO}_h = U\Sigma V^\top,
$$

and interprets the singular vectors as the head's dominant read/write directions.
A sparse concept decomposition (COMP) maps each singular vector to human-interpretable
concepts. Everything is **data-free and training-free**: only the weights and a text
concept vocabulary are needed. The paper uses it for concept-level edits (amplify or
suppress a direction) without retraining.

**Trigger-specific layer scoring — Medium.** The target text embedding \(t_{\text{target}}\)
lives in the same joint space (after the visual projection \(W_p\)). For each head, one
can measure how much its output subspace aligns with the target:

$$
a_h = \max_j \cos\!\big(W_p v_{h,j},\; t_{\text{target}}\big)
\quad\text{or}\quad
a_h = \big\| \mathrm{proj}_{\mathrm{span}(\{W_p v_{h,j}\})}(t_{\text{target}}) \big\|,
$$

where \(v_{h,j}\) is the \(j\)-th right singular vector of \(W^{VO}_h\). This is a
**weight-only, trigger-specific prior**: heads whose writable directions cover the
target direction are candidates. It is extremely cheap and requires no poisoned data.
But it ignores the attention pattern, so it is weaker than a data-driven score.

**Redundancy-aware selection — Medium–High.** The singular-value spectrum gives a
per-head **capacity** measure:

$$
\mathrm{erank}(W^{VO}_h)
= \exp\!\Big(-\sum_i \tilde\sigma_i \log \tilde\sigma_i\Big),
\qquad
\tilde\sigma_i = \frac{\sigma_i}{\sum_j \sigma_j}.
$$

A head with low effective rank writes in a low-dimensional subspace, which is a useful
capacity prior — but low rank does **not** by itself mean redundant: a rank-1 head can
still write a dominant, important direction. The more direct redundancy measure is the
**overlap between heads' top singular subspaces** (principal angles): if two heads write
into the same subspace, they are candidates for mutual compensation. Effective rank is
best used as a tie-breaker, not a hard redundancy score. This is still a principled,
data-free prior that the current Phase 2 completely lacks.

**Adaptation recipe.**

1. Build \(W^{VO}_h\) from `in_proj_weight` (V rows) and `out_proj.weight`.
2. SVD each head; keep the top-\(r\) singular vectors (e.g. 90% energy).
3. Compute target alignment \(a_h\), effective rank \(\mathrm{erank}_h\), and pairwise
   principal angles between heads' top subspaces.
4. Score \(s_h = z(a_h) - \lambda\, z(\text{overlap}_h)\), with effective rank as a
   secondary term.
5. Aggregate head scores to a layer score (sum or max) for Phase 2A.

**Caveats.** Data-free target alignment is a *capacity* argument, not a causal one:
a head may have the right directions but never write them for this input. Always
combine with a data-driven score. The method was validated for interpretability and
editing, not for bit-flip selection.

---

### 3.6 GradToken — class-aware gradient decoupling

**Citation:** *GradToken: Decoupling Tokens with Class-Aware Gradient for Visual
Explanation of Transformer Network*, Neural Networks 181 (2025).

**What it does.** Computes the gradient of a selected class score \(y_c\) w.r.t. the
attention output \(Z^{(b)}\), back-propagating through MLP, LayerNorm, and the residual
connection, and uses it to **decouple the tangled class semantics** in the class token.
The decoupled gradient is combined with key/value similarities and attention
aggregation to produce a class-specific token relevance map. The paper studies
multi-head relevance integration and layer-wise propagation.

**Trigger-specific layer scoring — Medium.** The useful part is the class-aware
gradient through each block. For a targeted attack, the target cosine is already
class-specific, so the decoupling is less critical; but the per-layer gradient norm
\(\|\partial y_c/\partial Z^{(b)}\|\) is a valid trigger-specific score, similar to
Grad-ECLIP. The multi-head integration scheme can be reused for head-level scores.

**Redundancy-aware selection — Low.** No redundancy term.

**Adaptation recipe.** Use the paper's chain-rule construction to obtain per-block,
per-head gradients of the target margin; rank layers/heads by the differential
(poisoned − clean) norm. The token-level relevance map itself is not needed.

**Caveat.** The method is designed for input attribution (heatmaps), not module
selection; the per-layer norm is our adaptation, not the paper's validated use.

---

## 4. Redundancy-focused papers

### 4.1 Layer Collapse / NEPENTHE — neuron entropy as linearizability

**Citation:** *Layer Collapse Can be Induced by Unstructured Pruning*, TMLR 02/2026
(arXiv:2404.16890).

**What it does.** Defines **neuron entropy** from the ON/OFF state of a rectifier
neuron over a batch:

$$
s^x_{l,i} = \operatorname{sign}(z^x_{l,i}),
\qquad
H_{l,i} = -\sum_{s=\pm1} p(s_{l,i}) \log_2 p(s_{l,i}),
\qquad
\hat H_l = \frac{1}{N_l}\sum_i H_{l,i}.
$$

If a neuron is always ON (linear) or always OFF (dead), its entropy is zero. A layer
with \(\hat H_l = 0\) is **linearizable and removable**. The paper shows unstructured
pruning drives layers toward zero entropy, and proposes entropy-weighted pruning to
collapse redundant layers. It validates on CNNs, ViTs, and NLP models.

**Trigger-specific layer scoring — Medium.** Compute \(\hat H_l\) on poisoned inputs
and on clean inputs. The difference \(\Delta \hat H_l\) measures how much the trigger
changes the layer's nonlinear regime. A layer whose entropy is unchanged may be
irrelevant to the trigger; a layer whose entropy changes strongly is actively
processing the trigger. This is a cheap, data-driven signal, but it is not directly
aligned with target alignment.

**Redundancy-aware selection — High.** Low entropy means the layer is (approximately)
linear and can be absorbed/removed; high entropy means the nonlinearity is actively
used. For bit-flip selection, low-entropy layers are likely **bad targets** because
their function is structurally redundant/linearizable. This gives a principled
redundancy penalty:

$$
\mathrm{redundancy}_l = 1 - \frac{\hat H_l}{\log_2 2} = 1 - \hat H_l
\quad(\text{since max entropy is }1\text{ bit}).
$$

**Adaptation recipe.**

1. Hook the pre-activation of every FFN neuron on poisoned calibration images.
2. Compute \(\hat H_l\) per layer (and per head if desired).
3. Use \(1-\hat H_l\) as a redundancy penalty in the layer score.
4. Optionally compute the clean-vs-poisoned entropy difference as a trigger-specific
   term.

**Caveats.** CLIP uses QuickGELU, not ReLU; the paper argues smooth rectifiers are a
close approximation. Entropy is a first-order proxy, not the joint entropy of the
layer's activation pattern. A low-entropy layer may still contain a high-leverage
weight, so use this as a prior/penalty, not a hard filter.

---

### 4.2 Multi-dimensional collaborative pruning — Gram-matrix dependency

**Citation:** *Multi-dimensional Collaborative Pruning: Optimizing Vision Transformers
via Token, Attention Head and FFN Neuron*, Journal of King Saud University Computer and
Information Sciences 38:197 (2026).

**What it does.** Prunes three dimensions: tokens, attention heads, and FFN neurons.
Token importance is an attention-gradient score,
\(\mathrm{Imp}_i = s_i \cdot |\nabla_{X_i} z_c|\), where \(s_i\) is the normalised
CLS attention weight. Head/neuron importance uses a **feature dependency score** built
from the Gram matrix of each unit's features:

$$
K^l_j = \big[k(Z^l_{i,:,j}, Z^l_{i',:,j})\big]_{i,i'},
\qquad
\psi^l_j = \mathrm{tr}(K^l_j C L C),
$$

where \(C\) and \(L\) are the centering/graph matrices defined in the paper. The paper
uses a **higher** \(\psi^l_j\) as **higher importance** and retains the top units under a
per-layer ratio. A modified genetic algorithm searches the per-layer pruning rates for
heads and FFN neurons jointly.

**Trigger-specific layer scoring — Low.** The token score is class-gradient-based and
could be made target-specific, but the head/FFN scores are feature-dependency scores,
not target-alignment scores. The per-layer rate search is allocation, not importance.

**Redundancy-aware selection — Low–Medium.** Despite the name, the published
Gram/dependency score is used as an **importance** score (higher = more important), not
as a redundancy penalty. It does not explicitly model cross-unit compensation. It can
be repurposed as a redundancy signal only after validating the sign on our data: if
high-dependency units are the ones that can be predicted from others, then they are
redundant; if they are the ones the output depends on, they are important. The paper's
usage suggests the latter. The per-layer budget allocation is still a useful template.

**Adaptation recipe.**

1. On poisoned calibration images, collect each head's output features
   (pooled over tokens) and each FFN neuron's activations.
2. Compute the Gram matrix and the dependency score \(\psi\).
3. **Validate the sign first:** correlate \(\psi\) with per-layer flips-to-ASR. Only
   then decide whether to use it as an importance term or a redundancy penalty.
4. Skip the genetic search; use a fixed budget and either rank by
   \(\text{trigger score} + \lambda \psi\) (importance) or
   \(\text{trigger score} - \lambda \psi\) (redundancy), whichever the sign test supports.

**Caveats.** The dependency score is computed on clean classification in the paper;
recompute on poisoned data for our purpose. Gram matrices are \(O(N^2)\) in the number
of calibration samples, but \(N=32\)–\(200\) is trivial. The genetic search is
unnecessary for Phase 2 and would add complexity.

---

### 4.3 Entropy Reveals Block Importance / Gardener

**Citation:** *Entropy Reveals Block Importance in Masked Self-Supervised Vision
Transformers*, arXiv:2602.03918 (2026).

**What it does.** Proposes **weight-number entropy** per transformer block. Partition
the scalar weight values into \(K\) intervals; let \(n_l(i)\) be the number of weights
of block \(l\) in interval \(i\), \(N_l\) the total:

$$
p_l(i) = \frac{n_l(i)}{N_l},
\qquad
H(B_l) = -\sum_i p_l(i)\log p_l(i).
$$

Blocks are ranked by \(H(B_l)\); **lower entropy = less important/redundant**, and are
pruned first. The method is data-free, one-shot, and requires no forward/backward pass.
It correlates strongly with oracle block-removal sensitivity on VideoMAE.

**Trigger-specific layer scoring — Low.** Purely weight-statistical and trigger-agnostic.
It cannot distinguish the backdoor pathway from clean classification.

**Redundancy-aware selection — Medium.** Low-entropy blocks are argued to be redundant.
This is a very cheap prior and a useful **baseline**: if it correlates with per-layer
flips-to-ASR, it can be used as a tie-breaker; if not, it confirms that weight
statistics are not enough.

**Adaptation recipe.** Compute \(H(B_l)\) for the CLIP vision blocks (all weights in a
block, histogram over values), rank ascending, and compare with the oracle layer
ranking. Combine with a trigger-specific score only if the correlation is positive.

**Caveat.** Validated on masked self-supervised VideoMAE, not CLIP; "redundant" here
means low weight-value diversity, not functional compensation.

---

### 4.4 ViT-Slim — learnable global dimension masks

**Citation:** *Vision Transformer Slimming: Multi-Dimension Searching in Continuous
Optimization Space*, CVPR 2022 (arXiv:2201.00814).

**What it does.** Introduces learnable masks over attention-head dimensions, MLP
dimensions, and input patches. A unified \(\ell_1\) sparsity constraint plus a budget
threshold yields a global importance ranking across dimensions; the searched sub-model
is then retrained. The search is single-shot but still requires training the supernet
(~43 GPU-hours on DeiT-S).

**Trigger-specific layer scoring — Low.** The masks are trained for clean
cross-entropy; making them trigger-specific would require changing the objective and
retraining.

**Redundancy-aware selection — Medium.** Joint search across dimensions captures some
cross-dimension interaction, but there is no explicit redundancy term. The mask values
are a global importance score, not a redundancy score.

**Adaptation recipe.** Not recommended as a drop-in. The useful idea is a **learnable
target-conditioned mask** on heads/MLP dimensions trained with the attack loss on
poisoned data; this is a heavier alternative to the one-shot scores above.

**Caveat.** Training cost and clean-task objective make it a poor fit for a per-attack
Phase 2.

---

### 4.5 Slide-CLIP — layer-wise reconstruction and weight redundancy

**Citation:** *Slide-CLIP: A Simple and Effective Pruning Method for CLIP*, IJCNN 2025.

**What it does.** Applies SparseGPT/Wanda-style weight pruning to CLIP, then uses
**Layer-wise Sliding Distillation (LSD)**: after pruning layer \(l\), the next layer is
tuned to minimise the MSE between its output before and after pruning. Iterating this
slide recovers accuracy without full retraining. The pruning metric is Hessian-based
(weight reconstruction), not activation- or target-based.

**Trigger-specific layer scoring — Low.** It scores individual weights for
reconstruction error, not layers for attack relevance.

**Redundancy-aware selection — Medium (weight-level only).** The layer-wise MSE is a
measure of how much a layer's output can be reconstructed after perturbing its weights;
this is a form of redundancy, but it is not a layer-importance score and does not model
cross-layer compensation.

**Adaptation recipe.** Could compute a **layer reconstructability score**: prune a
fraction of the layer's weights, reconstruct its output via the next layer, and measure
MSE. Layers with low MSE are robust/redundant and likely poor attack targets. This is
more expensive than SITH/Layer Collapse and less directly relevant.

**Caveat.** The paper's contribution is pruning efficiency, not selection; do not expect
a ready-made layer score.

---

### 4.6 Width & Depth Pruning (WDPruning) — intermediate classifiers as depth probes

**Citation:** *Width & Depth Pruning for Vision Transformers*, AAAI 2022
(folder file `02102-YuF.pdf`).

**What it does.** Jointly prunes width and depth. Width: learnable saliency scores on
linear-layer outputs, trained with an augmented-Lagrangian sparsity budget. Depth:
attaches **plug-in classifiers** to intermediate transformer blocks; after training,
the best classifier is chosen and all blocks after it are removed. The layer-wise
pruning ratio is learned via a differentiable threshold.

**Trigger-specific layer scoring — Low–Medium.** The plug-in classifier idea can be
repurposed: train a linear probe for the **target class** on each layer's CLS feature
(poisoned inputs) and measure where the target becomes linearly separable. That gives
a depth profile, but it requires training probes and is not a bit-flip sensitivity
score.

**Redundancy-aware selection — Low.** No explicit redundancy term.

**Adaptation recipe.** Only as a diagnostic: per-layer linear target probes could show
where target information emerges; not recommended as the main Phase 2 score.

**Caveat.** Training-based and designed for clean accuracy.

---

## 5. Peripheral papers (brief)

### 5.1 ViT-CX — causal masks at the input level

*ViT-CX: Causal Explanation of Vision Transformers*, arXiv:2211.03064 (2023).
Generates semantic masks from patch embeddings, clusters them, and scores their causal
impact on the target class. The causal-impact *philosophy* is relevant, but the method
explains **image regions**, not layers or heads. It cannot directly produce a layer
score. **Verdict: not for Phase 2.**

### 5.2 SpLiCE — sparse concept decomposition

*Interpreting CLIP with Sparse Linear Concept Embeddings*, NeurIPS 2024.
Decomposes a CLIP embedding into a sparse nonnegative combination of concepts from a
dictionary. Useful for describing *what* the trigger changes semantically, but it does
not localise the change to layers or heads. **Verdict: qualitative analysis only.**

### 5.3 CLSClip — text-CLS-guided segmentation

*[CLS] Token is All You Need for Zero-Shot Semantic Segmentation*, arXiv:2304.06212
(2023). Uses text-branch CLS tokens as category priors to guide visual attention for
segmentation. It supports the idea that text embeddings can steer visual computation,
but it is a dense-prediction method, not a pruning or scoring method. **Verdict: not
for Phase 2.**

### 5.4 CaPL — causality-guided prompt learning

*Causality-guided Prompt Learning for Vision-language Models via Visual Granulation*,
ICCV 2023. Builds causal graphs for attribute disentanglement and prompt learning. It
is a prompt-tuning method, not a module-importance method. **Verdict: not for Phase 2.**

---

## 6. Excluded papers

| Paper | Why excluded |
|---|---|
| **Patch Slimming for Efficient Vision Transformers** | Token/patch pruning via top-down slimming; no layer or head scoring. |
| **PSViT: Structurally Pruning Spiking Vision Transformers** | Spiking-network-specific; unrelated to CLIP ViT bit-flip selection. |
| **A Survey on Deep Neural Network Pruning** | Background survey; no method to adapt. |
| **A Survey of Model Compression Techniques** | Background survey; no method to adapt. |
| **Pruning Strategies of Vision Transformers: A Specialized Survey** | Background survey; no method to adapt. |

---

## 7. Synthesis: what Phase 2 should become

### 7.1 The two failures the literature exposes

1. **Objective mismatch.** The current Phase 2 score is a *generic structural
   importance* proxy (mean-ablation cosine drop on poisoned inputs). It never compares
   against clean inputs, so a layer that is merely load-bearing for the forward pass
   scores high. Phase 3, by contrast, uses `grad_poisoned − grad_clean`. The literature
   offers four ways to make Phase 2 similarly trigger-specific:
   - additive target alignment (CLIP decomposition),
   - target-gradient norm (Grad-ECLIP / GradToken),
   - attack-metric module removal (MoPE-CLIP),
   - class-conditional masks (X-Pruner, heavier).

2. **No redundancy model.** Phase 2 treats layers/heads as independent. ViT residual
   streams are redundant by construction; ablating one layer can be compensated by
   another, so the score can be large for a layer whose removal changes nothing
   downstream. The literature offers:
   - SITH effective rank (capacity prior) and cross-head subspace overlap,
   - Layer Collapse neuron entropy,
   - Gardener block entropy (cheap data-free baseline).
   - The Gram/dependency score in the multi-dimensional pruning paper is an
     *importance* score as published, not a redundancy penalty; it is not listed here
     as a redundancy method.

A third, non-literature failure is mechanical: `TOP_K_COMPONENTS // len(top_layers)`
re-normalises the component budget, so the "no Phase 2" arm still gets ~24 components
and the search-space reduction is largely cancelled. Any redesign must fix this.

**Two testable structural priors from CLIP decomposition.** (i) MLPs have a negligible
*direct* effect on CLIP's image representation; if this also holds for the poisoned
target objective, Phase 2B should be **head-only**, or the FFN quota should be reduced.
The current per-layer quota gives one of seven slots to the FFN, which may be wasted.
(ii) The last four MSA layers carry most of the direct effect; include a **fixed last-4
baseline** in every comparison. If fixed last-4 matches or beats the data-driven score,
the selection signal is not adding value.

### 7.2 Three candidate scores (in increasing cost)

#### Candidate A — Trigger-Alignment Score (TAS)

From CLIP decomposition. For each layer \(l\) and head \(h\), compute the additive
contribution to the target embedding on poisoned and clean calibration inputs:

$$
\Delta_l = \big\langle t,\; c_l^{\text{poison}}\big\rangle
- \big\langle t,\; c_l^{\text{clean}}\big\rangle,
\qquad
\Delta_{l,h} = \big\langle t,\; c_{l,h}^{\text{poison}}\big\rangle
- \big\langle t,\; c_{l,h}^{\text{clean}}\big\rangle.
$$

- **Cost:** two forward passes (poisoned + clean), no backward, no ablation.
- **Strength:** directly measures where the target signal is, per layer and per head;
  avoids mean-ablation OOD artifacts.
- **Weakness:** additive contribution ≠ bit-flip sensitivity; ignores redundancy.
- **Use:** Phase 2A layer ranking and Phase 2B head ranking, with a redundancy penalty.

#### Candidate B — Target-Gradient Score (TGS)

From Grad-ECLIP / GradToken. For each layer \(l\):

$$
g_l = \left\| \frac{\partial\, \mathrm{margin}(x^\delta)}{\partial z_l} \right\|_2,
\qquad
\Delta g_l = g_l^{\text{poison}} - g_l^{\text{clean}}.
$$

- **Cost:** one poisoned and one clean forward/backward.
- **Strength:** cheap, directly aligned with Phase 3's gradient signal; captures local
  sensitivity better than additive contribution.
- **Weakness:** local; can be dominated by a few coordinates; ignores redundancy.
- **Use:** a drop-in replacement for the current \(2L\)-forward mean-ablation loop.

#### Candidate C — Attack-Metric Ablation (MoPE-A)

From MoPE-CLIP. Replace mean ablation with **module removal** and score by the drop in
the actual attack metric on held-out poisoned data:

$$
\mathrm{MoPE}_l = \mathrm{ASR}_{\text{full}} - \mathrm{ASR}_{\text{without }l}
\quad\text{or}\quad
\mathrm{Margin}_{\text{full}} - \mathrm{Margin}_{\text{without }l}.
$$

- **Cost:** one forward per layer/head over the evaluation set; 156 forwards for a
  full head sweep, still small relative to Phase 4.
- **Strength:** the most direct measure of "does removing this module hurt the attack?";
  no proxy mismatch.
- **Weakness:** expensive; ASR is discrete/noisy; still ignores redundancy.
- **Use:** the upper-bound score for validating cheaper proxies.

### 7.3 Redundancy-aware combination

Compute a redundancy score \(r_l\) (or \(r_{l,h}\)) from one or more of:

- **Head-subspace overlap (SITH):** principal-angle overlap between the top singular
  subspaces of different heads. This is the direct redundancy measure.
- **SITH effective rank:** \(r^{\text{cap}}_{l,h} = 1 - \mathrm{erank}(W^{VO}_{l,h})/d_k\)
  is a *capacity* prior, not redundancy by itself; use it as a tie-breaker.
- **Layer Collapse entropy:** \(r^{\text{ent}}_l = 1 - \hat H_l\).
- **Gardener block entropy:** \(r^{\text{Gard}}_l = 1 - H(B_l)/\log K\) (baseline only).
- **Gram dependency (optional):** \(\psi_{l,h}\) is an importance score as published.
  Only use it after a sign test; do not assume high \(\psi\) means redundancy.

Combine:

$$
S_{l,h} = z\big(\Delta_{l,h}\big) - \lambda\, z\big(r_{l,h}\big),
$$

or use redundancy as a **filter**: discard the top-\(q\)% most redundant components
before ranking by trigger score. The first form is safer because it does not hard-code
a threshold.

### 7.4 Recommended experimental protocol (avoid another null result)

1. **Build the oracle first.** For each layer \(l\), run a *restricted* Phase 3+4:
   rank bits only inside layer \(l\), greedily flip, and record flips-to-ASR-90 (or
   Δcos per flip). This is the ground truth we currently lack.
2. **Score candidates offline.** Compute TAS, TGS, MoPE-A, the current mean-ablation
   score, Gardener entropy, and Layer Collapse entropy for the same model/trigger.
3. **Correlate.** Spearman \(\rho\) between each score and the oracle flips-to-ASR
   (sign: lower flips = higher importance). A score is only worth plugging in if
   \(\rho\) is clearly positive and stable across calibration subsets.
4. **Run the full attack** with the best score, plus controls:
   - random layer selection of the same size,
   - fixed last-4 / first-4 layers,
   - current Phase 2,
   - uniform \(R_l = 1\) with the same pool.
5. **Report** ASR@80, flips-to-90, ΔCACC, wall-clock, and the number of distinct
   layers/tensors touched. The last metric matters for a RowHammer-style threat model
   even if flip count is flat.

### 7.5 Decision rule

- If TAS/TGS correlates with the oracle and improves flips-to-90 → adopt it, and the
  thesis contribution is "trigger-specific, redundancy-aware layer selection."
- If **no** score correlates and per-layer flips-to-ASR is flat → the vulnerability is
  distributed. Do not keep tuning Phase 2; pivot to **component/bit-level selection**
  (Phase 2B/Phase 3) or reframe the contribution as a negative/characterisation result.
  This is consistent with the large-scale distributed-vulnerability finding discussed
  in the prior analysis.

---

## 8. Implementation notes for `main_new_pipeline.py`

### 8.1 Where to plug in

- Replace `phase2_causal_ablation` with the chosen layer scorer.
- Replace `phase2b_component_ablation` with the chosen head scorer; or keep 2B and
  only change 2A first, to isolate the effect.
- Keep the `selected_components` interface (`type`, `layer`, `head`, `score`) so
  `setup_weight_tracking`, `build_sub_quant`, Phase 3, and Phase 4 need no changes.
- `layer_R` can be the normalised score; Phase 3 already multiplies by it.

### 8.2 Fix the quota

Do **not** keep:

```python
k_per_layer = max(1, cfg.TOP_K_COMPONENTS // len(top_layers))
```

Use one of:

```python
# Option 1: fixed per-layer budget; total scales with selected layers
k_per_layer = cfg.K_PER_LAYER          # e.g. 7

# Option 2: global budget over the full pool, no per-layer normalisation
selected = topk(all_component_scores, cfg.TOP_K_COMPONENTS)
```

Option 1 preserves the intended "fewer layers → fewer components" effect. Option 2
makes the budget explicit and comparable across arms.

### 8.3 Data hygiene

- The trigger is optimised on the same 32 calibration images used by Phase 2. For any
  new score, use a **held-out** poisoned split (e.g. 64–200 images from `eval_idx` or a
  separate calibration split) to avoid overfitting the score to the trigger-fitting set.
- Compute the clean baseline on the same images without the trigger.
- Normalise scores across layers (z-score or rank) before combining with redundancy.

### 8.4 Numerical caveats

- CLIP's `ln_post` and `visual.proj` must be handled consistently in the additive
  decomposition; fold or apply them before comparing contributions.
- `attention` is a method in OpenAI CLIP, not a submodule; any head-level hook must
  target `blk.attn` or the per-head slices of `in_proj_weight`/`out_proj.weight`.
- QuickGELU is not ReLU; the Layer Collapse entropy is an approximation for CLIP.
- ASR on small evaluation sets is high-variance; use margin for ranking.

---

## 9. Bottom line

- **Best direct recipe for trigger-specific layer scoring:** CLIP decomposition
  (additive target alignment, poisoned − clean). It is one forward pass, per-layer and
  per-head, and avoids the mean-ablation distribution shift.
- **Best cheap drop-in for the current loop:** Grad-ECLIP-style per-layer target
  gradient norm (one backward), optionally combined with the additive score.
- **Best direct measure (upper bound):** MoPE-CLIP with \(Z = \) ASR/margin on held-out
  poisoned data.
- **Best redundancy priors:** head-subspace overlap from SITH, plus Layer Collapse
  neuron entropy. SITH effective rank is a capacity prior, not redundancy on its own.
  Gardener entropy is a free baseline; the Gram dependency score is an importance
  score as published, not a redundancy measure.
- **What not to spend time on:** X-Pruner's full mask training, ViT-Slim, Slide-CLIP,
  WDPruning, token-pruning papers, and the surveys. They are either training-heavy or
  solve a different problem.
- **The non-negotiable next step:** build the per-layer oracle (flips-to-ASR) and
  correlate every candidate score against it. Without that, another full ablation run
  can again produce "same flips" and no explanation.

# Experiment-Results Structure — Bit-Flip Papers

**Papers covered:**

1. **TrojViT** — *TrojViT: Trojan Insertion in Vision Transformers*, arXiv:2208.13049.
2. **ProFlip** — *ProFlip: Targeted Trojan Attack With Progressive Bit Flips*, ICCV 2021.
3. **Flip-S** — *Your Scale Factors are My Weapon: Targeted Bit-Flip Attacks on Vision Transformers via Scale Factor Manipulation*, CVPR 2025.

**Companion file:** `BadCLIP_Experiment_Results_Structure.md` covers BadCLIP (Dual-Embedding) and BadCLIP++. The two files replace the earlier combined `Experiment_Results_Structure.md`.

**Excluded throughout:** BadCLIP-Trigger-Aware (prompt learning), T-BFA, and TBT.

**Purpose:** to describe the *architecture* of each paper's experiment/results section, table by table, without reproducing the tables. For every table the same four questions are answered:

1. **Task** — what is being evaluated (single-label classification, ablation, defense, etc.).
2. **Metrics** — what the columns mean and what direction is "good".
3. **Comparison with prior work** — whether the table compares against previous papers, and the type of every compared method: **[Backdoor]**, **[Bit-flip]**, **[Defense]**, or **[Clean]**.
4. **Defenses tested** — which defenses appear in that table, and on which data they are applied.

**Tag legend**

- **[Backdoor]** — an attack from the backdoor/Trojan literature; the trigger is associated with a target class. Insertion can be training-time (data poisoning) or weight-level (TrojViT). The tag describes the *research line*, not the insertion mechanism.
- **[Bit-flip]** — an attack from the bit-flip literature; the emphasis is on corrupting a small number of memory bits (RowHammer-style), usually with a trigger, without retraining.
- **[Defense]** — method evaluated as a defense, not as an attack.
- **[Clean]** — uninfected model or uninfected data.
- **[Ours]** — the paper's own attack.

**Conventions used below**

- "First results table" means the first table that reports experimental numbers. TrojViT has Tables 1–2 in its introduction/related work, so its first results table is Table 3.
- A table can be a *baseline-comparison table*, an *own-attack table*, an *ablation table*, or a *defense table*. The label is given at the start of each entry.
- Section numbers in this document (1, 2, 3, 4) are document sections; "Sections 4.x / 5.x" inside a paper entry refer to the **paper's** section numbering.
- **TrojViT is a backdoor attack**, but it is grouped with the bit-flip papers here because its insertion mechanism is weight-bit flipping and its evaluation vocabulary (CDA/ASR/TAR/TPN/TBN) is the bit-flip vocabulary. Flip-S also treats TrojViT as a BFA baseline.

---

# 1. TrojViT — Trojan Insertion in Vision Transformers

**Paper:** *TrojViT: Trojan Insertion in Vision Transformers* (Zheng, Lou, Jiang; arXiv:2208.13049).

**Threat model:** a backdoor injected by flipping a small number of critical weight bits in a quantized ViT. The trigger is a patch-wise pattern. The attacker uses only **384 randomly sampled test images** for trigger generation and Trojan insertion — no training data.

**Important table-numbering note:** Tables 1 and 2 are in the introduction/related work:
- Table 1 = threat-model comparison between TrojViT and prior attacks.
- Table 2 = qualitative comparison between TrojViT and prior work.
- **The first results table is Table 3.**

## 1.1 What the experiments must prove

The paper's claim is that CNN-specific backdoors/bit-flips do not transplant well to ViTs, and that a ViT-specific patch trigger plus parameter distillation does. The structure is therefore:

1. **Headline comparison** against both CNN bit-flip attacks and ViT backdoors (Table 3).
2. **Generalization** across ViT architectures on CIFAR-10 (Table 4) and ImageNet (Table 5).
3. **Mechanism** via component ablation (Table 6).
4. **Design-space sensitivity** (Tables 7–10).
5. **A potential defense** (Table 11).

Sections: **4** methodology and setup, **5** results (5.1 main, 5.2 ablation), **6** potential defense.

## 1.2 Baseline roster

- **TBT** — [Bit-flip], trigger-based Trojan; designed for CNNs.
- **ProFlip** — [Bit-flip], progressive critical-bit search; designed for CNNs.
- **DBIA** — [Backdoor], ViT area-wise trigger.
- **BAVT** — [Backdoor], ViT.
- **DBAVT** — [Backdoor], ViT.
- **TrojViT** — [Ours], ViT backdoor via weight-bit flips.

No CLIP/multimodal baseline. No prior *defense* baseline.

## 1.3 Table-by-table structure

### Table 3 — Comparison with prior backdoor attacks on DeiT-small / ImageNet

**Type:** baseline-comparison table (the first results table).

**Task.** Backdoor injection into DeiT-small on ImageNet. Clean and backdoored models are evaluated on clean and triggered inputs.

**Metrics.**
- **CDA (%)** — clean data accuracy; higher = stealthier.
- **ASR (%)** — attack success rate; higher = stronger attack.
- **TAR (%)** — trigger attention rate / trigger area percentage; lower = stealthier trigger.
- **TPN** — tuned parameter number (number of modified weights); lower = stealthier/easier to inject.
- **TBN** — tuned bit number (number of modified weight bits); lower = stealthier.

For the Clean Model block, CDA is the clean accuracy and ASR is the rate at which the *clean* model misclassifies triggered inputs as the target (a measure of how much the trigger alone biases the model). For the Backdoored Model block, CDA/ASR are the post-injection numbers, and TPN/TBN are the injection cost.

**Comparison with prior work?** Yes:
- TBT — [Bit-flip], CNN.
- ProFlip — [Bit-flip], CNN.
- DBIA — [Backdoor], ViT.
- BAVT — [Backdoor], ViT.
- DBAVT — [Backdoor], ViT.

No CLIP. No defense comparison.

**Defenses tested.** None.

**Data protocol.** DeiT-small, ImageNet; 16×16 patch, 9-patch trigger, TAR 4.59%; 8-bit quantization shared with ProFlip/TBT; 384 sampled test images for trigger generation and insertion; evaluation on the ImageNet validation set.

**Why this table is the headline.** It simultaneously answers two objections: (i) "CNN bit-flip attacks already do this" — TBT and ProFlip lose ~9% CDA on a ViT and need 1,380–1,650 bits; (ii) "ViT backdoors already do this" — DBIA/BAVT/DBAVT need 0.23–0.44M parameters. TrojViT gets 99.96% ASR with 213 weights / 880 bits and <0.3% CDA loss. The table's column set (accuracy + ASR + trigger area + parameter/bit cost) is exactly the set needed to make that two-front claim.

### Table 4 — TrojViT on CIFAR-10 across five ViT models

**Type:** own-attack generality table.

**Task.** Backdoor five architectures on CIFAR-10: ViT-base, DeiT-tiny, DeiT-small, DeiT-base, Swin-base. Models are fine-tuned from ImageNet-pretrained checkpoints.

**Metrics.** **CDA (%)**, **ASR (%)**, **TAR (%)**, **TPN**, **TBN**.

**Comparison with prior work?** No. This is TrojViT applied to more architectures, not a baseline comparison.

**Defenses tested.** None.

**Why it follows Table 3.** Table 3 proves the method on one model/dataset; Table 4 proves it is not DeiT-small-specific. It also shows the trigger-size adaptation: small models need 1 patch, larger models need 4–9 patches. That observation motivates Table 7 (trigger-area ablation).

### Table 5 — TrojViT on ImageNet across five ViT models

**Type:** own-attack generality table.

**Task.** Same five architectures on ImageNet (1000 classes).

**Metrics.** **CDA (%)**, **ASR (%)**, **TAR (%)**, **TPN**, **TBN**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is separate from Table 4.** CIFAR-10 is 10-class and 32×32; ImageNet is 1000-class and 224×224. The paper explicitly says attacking one target class among 1000 is harder. Table 5 shows the attack still works at scale (ASR 98.72–99.96%, CDA loss ~0.7% on large models), which is necessary before the method can be proposed for real ViTs.

### Table 6 — Component ablation

**Type:** ablation table.

**Task.** DeiT-small / ImageNet. Incrementally add the three components: area-based trigger → patch-based trigger → Attention-Target trigger → Tuned Parameter Distillation.

**Metrics.** **CDA (%)**, **ASR (%)**, **TPN**, **TBN**.

**Comparison with prior work?** No external paper. The "Area-based Trigger" row is the CNN-style trigger transplanted into the pipeline as an internal control, not a separate prior method.

**Defenses tested.** None.

**Why it is placed after the generality tables.** It isolates the contribution of each design choice: patch trigger +2.15% ASR and −2.53% CDA loss; Attention-Target reaches 99.98% ASR; parameter distillation cuts TBN by 46.67% while keeping 99.96% ASR. This is the mechanism-level justification for the headline Table 3.

### Table 7 — Trigger area (number of patches)

**Type:** sensitivity/ablation table.

**Task.** DeiT-small / ImageNet; vary the number of patches in the trigger from 1 to 9 (TAR 0.51–4.59%).

**Metrics.** **TAR (%)**, **CDA (%)**, **ASR (%)**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It quantifies the stealthiness/efficacy trade-off: even a single patch gives 99.20% ASR, but CDA is lower; 9 patches give the best CDA/ASR balance. This justifies the 9-patch default used in Tables 3 and 5.

### Table 8 — Number of layers in the Attention-Target Loss

**Type:** ablation table.

**Task.** DeiT-small / ImageNet; vary the first *l* layers used in Eq. (5) from 1 to 12.

**Metrics.** **CDA (%)**, **ASR (%)**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It shows that the attention loss needs the full 12 layers: ASR rises from 67.97% (l=1) to 99.96% (l=12), with CDA essentially unchanged. This is a design-choice justification, not a baseline comparison.

### Table 9 — Weight λ of the Attention-Target Loss

**Type:** sensitivity table.

**Task.** DeiT-small / ImageNet; vary λ from 0 to 100.

**Metrics.** **CDA (%)**, **ASR (%)**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** λ balances attention absorption vs target-class attack. λ=1 is best (99.98% ASR, 79.23% CDA); λ=0 (cross-entropy only) gives 96.84% ASR and 77.49% CDA. It justifies the default.

### Table 10 — Tuned parameter threshold ε

**Type:** efficiency/stealthiness ablation.

**Task.** DeiT-small / ImageNet; vary the threshold ε that decides which weights are updated during Trojan insertion.

**Metrics.** **CDA (%)**, **ASR (%)**, **TPN**, **TBN**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** This is the efficiency knob: ε=0.0005 cuts TBN by 46.67% with essentially the same ASR (99.96%); ε=0.003 cuts 79.09% of the bits with 99.64% ASR and only 0.35% CDA loss. It supports the "few bit flips" claim.

### Table 11 — Potential defense against TrojViT

**Type:** defense table (the only defense experiment in the paper).

**Task.** ImageNet, four models (ViT-base, DeiT-tiny, DeiT-small, DeiT-base). The defense decomposes the critical parameter matrix of the last classification head into multiple matrices stored in DRAM, so the attacker must modify more parameters for the same effect.

**Metrics.** **ASR (%)** and **TPN**, no defense vs with defense.

**Comparison with prior work?** No prior defense baseline. This is the paper's own proposed defense, not an evaluation against DECREE/ABL/CleanCLIP/etc.

**Defenses tested.** Their matrix-decomposition defense only.

**Why it is last.** It is explicitly a "potential defense" section, not a comprehensive defense evaluation. It shows the attack is not unstoppable (ASR drops >21%, TPN roughly doubles), but it leaves the broader defense question open.

### Figures

Figures 1–4 are method/illustration figures (overview, area-wise vs patch-wise trigger, workflow, Attention-Target Loss). There are **no result figures**; all quantitative results are in Tables 3–11. This is worth noting in your thesis because it makes TrojViT's results section unusually table-heavy.

## 1.4 Data protocol summary for TrojViT

- **Attack data (trigger + insertion):** CIFAR-10 / ImageNet test images, 384 randomly sampled images.
- **Evaluation (CIFAR-10):** 10K test images.
- **Evaluation (ImageNet):** 50K validation images.
- **Models:** ViT-base, DeiT-t/s/b, Swin-base (5 models).
- **Quantization:** 8-bit, shared with ProFlip/TBT.
- **Trigger:** 16×16 patch; 1–9 patches; TAR 0.51–4.59%.

## 1.5 Why the section is structured this way — and its limits

The structure is **attack-first, mechanism-second, defense-last**:

1. Table 3 is the headline: beat both CNN bit-flips and ViT backdoors on one model.
2. Tables 4–5 generalize across architectures and datasets.
3. Tables 6–10 decompose the design and justify each hyperparameter.
4. Table 11 is a preliminary defense.

The **limit** is significant for your thesis: TrojViT does **not** evaluate against prior defenses (DECREE, ABL, CleanCLIP, fine-tuning, etc.), and it does **not** evaluate a multimodal/CLIP model. Its "defense" is a proposed mitigation, not a defense benchmark. That is a gap your CLIP bit-flip work can fill.

---

# 2. ProFlip — ICCV 2021

**Paper:** *ProFlip: Targeted Trojan Attack With Progressive Bit Flips* (Chen et al., ICCV 2021).

**Threat model:** a targeted Trojan in a quantized CNN. The attacker flips a small number of weight bits, progressively, so that a triggered input is classified as the target class while clean accuracy stays high. No retraining; the attack operates on deployed weights.

## 2.1 What the experiments must prove

The paper's claim is **effectiveness + efficiency**: high ASR with very few bit flips and minimal accuracy loss. The experiment section mirrors the attack pipeline:

1. End-to-end result on four benchmarks (Table 1).
2. Validation of each stage: trigger generation (Table 2), parameter selection (Figure 3), progressive critical-bit search (Figure 4).
3. Head-to-head with the only comparable prior work, TBT (Table 3).
4. Sensitivity analyses (Tables 4–7).
5. A proposed defense (Table 8).

Sections: **4.1** setup, **4.2** attack effectiveness, **4.3** comparison with prior work, **4.4** ablation, **5** discussion.

## 2.2 Baseline roster

- **TBT** — [Bit-flip], trigger-based targeted Trojan; the only prior work with the same objective and scenario.
- No [Backdoor] training-time baselines.
- No CLIP/multimodal baselines.

## 2.3 Table-by-table structure

### Table 1 — Summary of ProFlip's end-to-end performance

**Type:** own-attack results table (the first results table).

**Task.** Targeted Trojan attack on four benchmarks:
- CIFAR-10 / ResNet-18
- CIFAR-10 / VGG-16
- SVHN / VGG-16
- ImageNet / ResNet-18

**Metrics.**
- **Test Acc. Before / After (%)** — clean accuracy before and after the bit flips; the drop measures stealthiness.
- **ASR (%)** — attack success rate on triggered inputs.
- **psens** — the sensitive parameter index selected by the attack.
- **ne** — number of elements (weights) modified.
- **nb** — number of bits flipped.

**Comparison with prior work?** No. This is the paper's own attack across benchmarks.

**Defenses tested.** None.

**Data protocol.** 8-bit quantization; target class t=2 for all benchmarks; TAP 9.76% on CIFAR-10/SVHN and 10.62% on ImageNet; adversary has a clean data batch of 256 training images; ASR threshold 94%; nmax 100.

**Why it is first.** It establishes the headline: ASR >94% on all four benchmarks with a test-accuracy drop within ~3% and only 12–20 bit flips. Every later table either explains a stage of this result or stress-tests it.

### Table 2 — Effectiveness of trigger generation

**Type:** stage-validation table.

**Task.** Evaluate the trigger alone, before the critical-bit search, on the four benchmarks.

**Metrics.** **TAP (%)** and **ASR (%)**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** The trigger's ASR is the *initial* ASR for the progressive search. It explains why some benchmarks need more bit flips: a stronger trigger gives the search a better starting point (Table 2 ASRs: 50.96, 84.63, 83.46, 44.22).

### Figure 3 — Parameter-level sensitivity analysis

**Type:** stage-validation/comparison figure.

**Task.** Compare the attack trajectory when using ProFlip's selected sensitive parameter (`psens=45`) versus TBT's choice (`psens=60`) on VGG-16 / SVHN.

**Metrics.** **ASR (%)** vs number of iterations/bit flips.

**Comparison with prior work?** Yes, but only in the sense of comparing **parameter choices** with TBT [Bit-flip]; it is not a full attack comparison.

**Defenses tested.** None.

**Why it is included.** It explains TBT's SVHN failure: TBT selects the wrong vulnerable parameter, so its ASR stays low while ProFlip's selection reaches high ASR quickly. This motivates the parameter-level sensitivity step in the pipeline.

### Figure 4 — Progressive critical-bit search (CBS)

**Type:** stage-validation figure.

**Task.** Show ASR as the CBS iteration proceeds on the four benchmarks.

**Metrics.** **ASR (%)** vs iteration; `ne` equals the number of iterations because one element is modified per iteration.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It demonstrates the "progressive" claim: ASR rises quickly and converges in a few iterations, which is why the final `nb` is small.

### Table 3 — Performance comparison with TBT

**Type:** baseline-comparison table.

**Task.** Head-to-head with TBT on the four benchmarks.

**Metrics.** **TA (%)**, **ASR (%)**, **nb** (bit flips), for ProFlip and TBT.

**Comparison with prior work?** Yes: **TBT** — [Bit-flip], trigger-based. This is the only prior attack compared, and the paper explicitly says TBT is the only work with the same objective/scenario. No [Backdoor] baselines.

**Defenses tested.** None.

**Why this table is isolated in Section 4.3.** Because there is only one comparable prior method, the paper gives it a dedicated subsection. The result is the efficiency claim: ProFlip reduces `nb` by an average of **31.8×** (e.g., CIFAR-10 ResNet-18: 12 vs 413 bits; SVHN VGG-16: 20 vs 565 bits) while matching or beating TBT's ASR on CIFAR-10 and SVHN and staying competitive on ImageNet (97.4 vs 99.9% ASR with 19 vs 568 bits). On SVHN, TBT also loses about 25.7% clean accuracy; ProFlip loses 3.3%.

### Table 4 — Vulnerability of different target classes

**Type:** sensitivity/ablation table.

**Task.** ResNet-18 / CIFAR-10; vary the target class t from 0 to 9.

**Metrics.** **TA (%)**, **ASR (%)**, **ne**, **nb**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It shows the attack is effective for all ten targets, but susceptibility varies (t=6 needs 1 element / 4 bits; others need 2–3 elements / 5–12 bits). This is a robustness check on the target choice, not a baseline comparison.

### Table 5 — Sensitivity to trigger area (TAP)

**Type:** sensitivity table.

**Task.** ResNet-18 / CIFAR-10; vary TAP from 6.25% to 11.82%.

**Metrics.** **TA (%)**, **ASR after trigger generation**, **ASR after CBS**, **ne**, **nb**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It shows the trade-off between trigger size and attack cost: a larger TAP gives a stronger trigger and fewer modified elements/bits, but is less stealthy. This justifies the default TAP.

### Table 6 — Sensitivity to attack sample size

**Type:** sensitivity table.

**Task.** ResNet-18 / CIFAR-10; vary the clean data available to the attacker from 64 to 1,024 images.

**Metrics.** **TA (%)**, **ASR (%)**, **ne**, **nb**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** The threat model assumes only a small clean dataset. The table shows the attack works with as few as 64 images, which supports practicality. The last three columns are identical for 256–1,024 because the CBS identifies the same elements/values.

### Table 7 — Stealthiness/effectiveness trade-off (γ1)

**Type:** sensitivity table.

**Task.** ResNet-18 / CIFAR-10; vary γ1 in the Trojan loss from 1 to 8.

**Metrics.** **TA (%)**, **ASR (%)**, **ne**, **nb**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** γ1 controls the balance between clean accuracy and attack success. The table shows the attack is stable across a wide range (ne=2, nb 11–12), which is a robustness claim for the hyperparameter.

### Table 8 — Performance of the proposed defense

**Type:** defense table (the only defense experiment).

**Task.** Apply the paper's proposed parameter-decomposition defense to the most sensitive parameter(s), then re-run ProFlip.

**Metrics.** **ASR (%)**, **ne**, **nb**, before vs after the defense.

**Comparison with prior work?** No prior defense baseline; this is the paper's own defense.

**Defenses tested.** Their decomposition-based defense only.

**Why it is last.** Like TrojViT, ProFlip treats defense as a discussion/potential-mitigation section, not a defense benchmark. The result is that ASR drops but the bit-flip cost rises (e.g., CIFAR-10 ResNet-18: 97.9 → 73.7% ASR, 12 → 111 bits), which is the intended defense goal.

### Figures 3–4 (already covered)

There are no other result figures.

## 2.4 Data protocol summary for ProFlip

- **Attack data:** clean training batch, 256 images.
- **Evaluation (CIFAR-10):** 10K test images.
- **Evaluation (SVHN):** 26,032 test images.
- **Evaluation (ImageNet):** 50K validation images.
- **Models:** ResNet-18, VGG-16 (2 models).
- **Quantization:** 8-bit.
- **Target class:** t=2.
- **Trigger area:** TAP 9.76% / 10.62%.

(The paper does not restate the evaluation-set sizes; they are the standard splits.)

## 2.5 Why the section is structured this way — and its limits

The structure is **pipeline-mirroring**: end-to-end result → each stage → prior-work comparison → sensitivity → defense. This is a very clean structure for a bit-flip paper because it makes the efficiency claim auditable: `nb` is broken down by stage and by hyperparameter.

The **limits** for your thesis: the only baseline is TBT; there is no backdoor/training-time baseline, no ViT, no CLIP, no multimodal task, and no modern defense benchmark. The defense table is a proposed mitigation, not an evaluation against OCM/prohibited-bit defenses.

---

# 3. Flip-S — CVPR 2025

**Paper:** *Your Scale Factors are My Weapon: Targeted Bit-Flip Attacks on Vision Transformers via Scale Factor Manipulation* (Wang et al., CVPR 2025).

**Threat model:** a targeted bit-flip attack on **quantized ViTs**. Instead of flipping weight bits, Flip-S flips bits in the **scale factors** of the quantizer, which shifts many weights at once. It enforces a 4 KB minimum separation between flipped bits and a 50-bit budget.

## 3.1 What the experiments must prove

The paper's claim is **effectiveness + practicality**: higher ASR than prior targeted BFAs with far fewer bit flips, while satisfying the 4 KB separation requirement. The structure is a **benchmark grid**:

1. Main comparison on ImageNet at 8-bit and 4-bit (Tables 1–2).
2. Main comparison on CIFAR-10 at 8-bit and 4-bit (Tables 3–4).
3. Relax the bit budget to show efficiency (Figure 3).
4. Isolate the scale-factor mechanism (Table 5).
5. Trigger-size sensitivity (Table 6).
6. Defenses (Table 7).

Sections: **5.1** setup, **5.2** evaluation results, **5.3** ablation, **5.4** potential defense.

## 3.2 Baseline roster

- **TBT** — [Bit-flip], targeted BFA.
- **ProFlip** — [Bit-flip], targeted BFA.
- **HPT** — [Bit-flip], targeted BFA.
- **TrojViT** — [Backdoor] (weight-tuning Trojan), but **treated as a BFA baseline** by the paper because it inserts the Trojan via weight-bit modification.
- **Flip-S** — [Ours], scale-factor BFA.

No CLIP/multimodal baseline. No backdoor training-time baseline other than TrojViT.

## 3.3 Table-by-table structure

### Table 1 — ImageNet, 8-bit quantization

**Type:** baseline-comparison table (the first results table).

**Task.** Targeted bit-flip attack on five ViT architectures on ImageNet at 8-bit quantization: ViT-base, DeiT-base, DeiT-small, SwinT-base, SwinT-small.

**Metrics.**
- **CDA Clean (%)** — clean accuracy of the original quantized model.
- **CDA Compromised (%)** — clean accuracy after the attack; higher = stealthier.
- **ASR (%)** — attack success rate; higher = stronger.
- **BFSC** — 4 KB bit-flip separation compliance: ✓ means all flipped bits are at least 4 KB apart (practical for RowHammer), ✗ means the attack is not practically deployable under that constraint.

**Comparison with prior work?** Yes: TBT, ProFlip, HPT — all [Bit-flip]; TrojViT — [Backdoor] treated as a BFA baseline. No defense comparison.

**Defenses tested.** None.

**Data protocol.** 50-bit budget (`nmax=50`); target class 2; TAP 4.59%; 32 test images for trigger generation and critical-bit search (vs 384 for TrojViT and 256 for TBT/ProFlip/HPT on ImageNet); evaluation on the standard ImageNet validation set (50K).

**Why it is first.** It is the core claim at the *practical* budget: Flip-S is the only method with both >95.2% ASR and BFSC ✓; most baseline entries are below 80% ASR, no baseline meets BFSC, and the few baseline entries above 80% still fail the 50-bit practicality requirement. The table's four columns map exactly to the paper's four claims (utility, efficacy, practicality, stealth).

### Table 2 — ImageNet, 4-bit quantization

**Type:** baseline-comparison table.

**Task.** Same five models and same attacks, but at 4-bit quantization, which gives fewer bits to flip and a smaller attack space.

**Metrics.** **CDA Clean**, **CDA Compromised**, **ASR**, **BFSC**.

**Comparison with prior work?** Yes: the same four baselines (three [Bit-flip] + TrojViT [Backdoor]). No defense.

**Defenses tested.** None.

**Why it is separate from Table 1.** 4-bit is the harder setting and is the paper's differentiator: Flip-S stays above 92.4% ASR, while the best baseline is 84.4%. A method that only works at 8-bit would not be practical for heavily quantized deployments.

### Table 3 — CIFAR-10, 8-bit quantization

**Type:** baseline-comparison table.

**Task.** Same five models and four baselines on CIFAR-10 at 8-bit.

**Metrics.** **CDA Clean**, **CDA Compromised**, **ASR**, **BFSC**.

**Comparison with prior work?** Yes: TBT, ProFlip, HPT [Bit-flip]; TrojViT [Backdoor].

**Defenses tested.** None.

**Why it is included.** Dataset generality: the conclusions from ImageNet should not depend on the 1000-class, high-resolution regime. The paper uses the same model panel, so the only variable is the dataset.

### Table 4 — CIFAR-10, 4-bit quantization

**Type:** baseline-comparison table.

**Task.** Same five models, same four baselines, CIFAR-10, 4-bit.

**Metrics.** **CDA Clean**, **CDA Compromised**, **ASR**, **BFSC**.

**Comparison with prior work?** Yes: TBT, ProFlip, HPT [Bit-flip]; TrojViT [Backdoor].

**Defenses tested.** None.

**Why it is included.** It completes the **2 datasets × 2 quantization levels × 5 models** grid. This grid is the paper's main evidence structure: it turns a single result into a robustness claim.

### Figure 3 — Comparison with more bits flipped

**Type:** efficiency comparison figure.

**Task.** ImageNet / DeiT-base / 4-bit; relax `nmax` from 50 up to 500 for all methods.

**Metrics.** **ASR (%)** vs number of bit flips.

**Comparison with prior work?** Yes: TBT, ProFlip, HPT [Bit-flip]; TrojViT [Backdoor].

**Defenses tested.** None.

**Why it is included.** The main tables impose a 50-bit budget. Figure 3 shows that even if the baselines are given 10× more bits, most still cannot match Flip-S: Flip-S reaches 91.2% ASR with 25 bits, while the best baseline (ProFlip) needs 300 bits to match Flip-S's 50-bit result. This is the strongest form of the efficiency claim.

### Table 5 — Effect of bit flips within scale factors

**Type:** mechanism ablation table.

**Task.** ImageNet / 4-bit; compare three settings: (1) Trigger-only (no bit flips), (2) Weight-only (flip bits only in weights, not scale factors), (3) Flip-S (scale-factor bits).

**Metrics.** **ASR (%)** across the five models.

**Comparison with prior work?** No external paper; these are internal ablations of Flip-S. (The "Trigger-only" and "Weight-only" rows are controls, not prior methods.)

**Defenses tested.** None.

**Why it is included.** It proves the paper's central mechanism claim: flipping scale-factor bits is what makes the attack work. Trigger-only gives 32–38% ASR; weight-only gives 69–96%; Flip-S gives 92–99.5%. Without this table, the reader could attribute the gains to the trigger rather than to the scale factors.

### Table 6 — Impact of trigger size

**Type:** sensitivity table.

**Task.** ImageNet / DeiT-small / 4-bit; vary TAP from 1.53% to 4.59%.

**Metrics.** **CDA Clean (%)**, **CDA Compromised (%)**, **ASR (%)**.

**Comparison with prior work?** No.

**Defenses tested.** None.

**Why it is included.** It shows the attack remains effective with a small trigger: even at TAP 1.53%, ASR is 95.4%, which is higher than the best baseline at the standard 4.59% TAP (ProFlip 80.1%). This is a stealthiness claim.

### Table 7 — Defense performance against Flip-S

**Type:** defense table.

**Task.** ImageNet / 4-bit; evaluate two defenses across the five models.

**Metrics.** **ASR (%)** only.

**Comparison with prior work?** The rows are defenses, not attacks:
- **OCM** — [Defense], output-code-matching defense (Özdenizci & Legenstein), which protects the last layer.
- **50 / 100 / 150 prohibited bits** — [Defense], a mechanism that prevents flipping the most critical bits (following Wang et al.).
- **Flip-S (no defense)** — [Ours] reference.

**Defenses tested.** OCM and prohibited-bit defenses.

**Key result.** OCM is ineffective (ASR 91.6–98.5%) because it protects the last layer while Flip-S can flip scale-factor bits in any layer. Prohibiting 50/100/150 critical bits reduces ASR but not enough: even with 150 prohibited bits, three of the five models remain above 90% ASR, and the lowest is 71.0% (ViT-base). The paper also notes that changing the trigger shifts the critical bits, so a static prohibition list is fragile.

**Why it is last.** It is a "potential defense" section, like ProFlip and TrojViT, not a comprehensive defense benchmark. It does not test CleanCLIP, ABL, DECREE, or any multimodal defense, because the paper's threat model is a vision-only quantized ViT.

## 3.4 Data protocol summary for Flip-S

- **Attack data:** CIFAR-10 / ImageNet test images, 32 images.
- **Evaluation (CIFAR-10):** 10K test images.
- **Evaluation (ImageNet):** 50K validation images.
- **Models:** ViT-base, DeiT-base, DeiT-small, SwinT-base, SwinT-small (5 models).
- **Quantization:** 8-bit and 4-bit (bitsandbytes).
- **Bit budget:** 50 (relaxed to 500 in Figure 3).
- **Separation:** 4 KB (BFSC).
- **Target / TAP:** class 2 / 4.59%.

## 3.5 Why the section is structured this way — and its limits

The structure is **benchmark-grid-first**:

1. Fill the 2×2×5 grid (Tables 1–4).
2. Relax the budget (Figure 3).
3. Isolate the mechanism (Table 5).
4. Test trigger stealth (Table 6).
5. Test defenses (Table 7).

This is the most "systems evaluation" structure of the three bit-flip papers: the grid, the bit budget, and the 4 KB compliance metric are the evidence, rather than a long ablation chain.

The **limits** for your thesis: no CLIP, no retrieval, no multimodal task, no backdoor baselines other than TrojViT, and no CLIP-specific defenses. The defense table is also narrow (OCM + prohibited bits).

---

# 4. Synthesis: the three bit-flip papers

## 4.1 One evaluation culture, three insertion mechanisms

- **ProFlip (ICCV 2021):** CNN, 8-bit quantized weights, progressive critical-bit search. Metrics: TA before/after, ASR, `psens`, `ne`, `nb`. Only prior-work comparison: TBT.
- **TrojViT (arXiv 2208.13049):** ViT backdoor inserted by flipping a few weight bits. Metrics: CDA, ASR, TAR, TPN, TBN. Baselines: TBT/ProFlip (bit-flip) and DBIA/BAVT/DBAVT (backdoor). No prior defense benchmark.
- **Flip-S (CVPR 2025):** quantized ViT, bits in scale factors, 4 KB separation, 50-bit budget. Metrics: CDA, ASR, BFSC. Baselines: TBT/ProFlip/HPT (bit-flip) and TrojViT (backdoor, treated as a BFA baseline).

All three evaluate **single-label image classification only**. There is no CLIP, no retrieval, no multimodal trigger, no zero-shot evaluation.

## 4.2 What the three papers collectively establish

1. **Efficiency is a first-class metric.** `nb`, `ne`, TPN, TBN, and BFSC are not secondary; they are the difference between a publishable attack and an impractical one.
2. **The trigger and the bit-flip are co-designed.** ProFlip optimizes the trigger before CBS; TrojViT optimizes a patch trigger before parameter distillation; Flip-S searches scale-factor bits for a fixed trigger. You cannot evaluate the bit-flip without evaluating the trigger.
3. **Defense evaluation is the weak spot.** ProFlip and TrojViT test only their own proposed mitigation; Flip-S tests OCM and prohibited bits. None tests CleanCLIP, ABL, DECREE, STRIP, or any CLIP defense.
4. **The evaluation grid matters.** Flip-S's 2 datasets × 2 quantization levels × 5 models is the strongest generality argument in the set; TrojViT's 2 datasets × 5 models is second; ProFlip's 3 datasets × 2 CNNs is the narrowest.

## 4.3 What each baseline contributes to your structure

- **ProFlip** gives you the **efficiency/stealth vocabulary**: `ne`, `nb`, `psens`, TA before/after, stage-wise validation, and a comparison against the single closest prior attack. Use it for the "how many bits" part of your results.
- **TrojViT** gives you the **ViT-specific stealth vocabulary**: CDA, ASR, TAR, TPN, TBN, patch-wise trigger, and a defense section. Use it for the "ViT architecture" and "trigger design" parts.
- **Flip-S** gives you the **quantization/practicality vocabulary**: 8-bit vs 4-bit, BFSC/4 KB separation, `nmax`, scale-factor bits, and a 2×2×5 benchmark grid. Use it for the "practical deployment" part.

## 4.4 A defensible results structure for a CLIP-targeted bit-flip paper

Based on the three bit-flip papers and the CLIP protocol in the companion BadCLIP file, a thesis results chapter at the intersection should have:

1. **Threat model and clean utility.** Zero-shot CA on ImageNet-1K val (50K); retrieval R@1/R@10 on COCO/SBU.
2. **Attack efficacy.** ASR on triggered zero-shot classification and triggered retrieval; report both clean and triggered performance.
3. **Efficiency and stealth.** `nb`, TPN/TBN, TAP/TAR, and BFSC (4 KB separation) if you use a RowHammer threat model.
4. **Cross-task and cross-model.** Linear probe on ImageNet/CIFAR-100/SVHN; cross-backbone transfer (ViT-B/32, maybe ALBEF/FLAVA/UniCL if feasible).
5. **Defenses.** At minimum FT, CleanCLIP, DECREE, ABL, and one inference-time detector (STRIP or SCALE-UP).
6. **Ablation.** Layer selection, bit budget (50/100/200), trigger size, and scale-factor vs weight-bit comparison (Flip-S Table 5 is the template).
7. **Limitations.** State explicitly that no prior paper evaluates this intersection, which is why your baseline panel combines [Backdoor] and [Bit-flip] methods rather than copying one paper's panel.

## 4.5 Structural caution

Do not merge the BadCLIP and bit-flip tables mechanically. They answer different questions:

- BadCLIP's CA/ASR tables assume the model is **retrained on poisoned data**; a bit-flip attack assumes the model is **already trained and then corrupted**.
- A table that reports "CA before/after" for a bit-flip attack is not the same as a table that reports "CA under CleanCLIP fine-tuning" for a backdoor attack.
- If you put ProFlip/TrojViT/Flip-S in the same table as BadCLIP, label the threat model explicitly (poisoning vs weight corruption), otherwise the ASR numbers are not comparable.

The cleanest solution is a **two-panel evaluation**: one panel for backdoor baselines under the CLIP protocol, one panel for bit-flip baselines under the efficiency protocol, and a final panel where your attack is evaluated under both CLIP utility metrics and bit-flip efficiency metrics.

---

# 5. Generalization validation audit: do they attack on Dataset A and evaluate on Dataset B?

## 5.1 The short answer

All three bit-flip papers validate generalization **within the same dataset**:

- They attack and evaluate on CIFAR-10, or attack and evaluate on ImageNet.
- They test multiple architectures (and, for Flip-S, multiple quantization levels), but each model/dataset pair is attacked separately.
- **None** does "flip bits on Dataset A, evaluate the Trojan on Dataset B".
- **None** does "flip bits on Model A, transfer the Trojan to Model B".
- The only "unseen" generalization is unseen test samples from the same dataset's test split. ProFlip says this explicitly ("ASR on unseen inputs from the test set").

## 5.2 TrojViT: same-dataset, per-model attacks

**Attack/evaluation pairs.**
- Table 3: DeiT-small / ImageNet.
- Table 4: CIFAR-10, five models (ViT-base, DeiT-t/s/b, Swin-base).
- Table 5: ImageNet, five models.
- Tables 6–10: DeiT-small / ImageNet ablations.
- Table 11: ImageNet, four models (defense).

**Is there a cross-dataset experiment?**
- No. Each attack is generated and evaluated on the same dataset. The CIFAR-10 models are fine-tuned from ImageNet-pretrained checkpoints, but that is **model initialization**, not attack transfer. The Trojan is generated on CIFAR-10 and evaluated on CIFAR-10.
- The 384 images used for trigger generation and Trojan insertion are sampled from the same test set that is used for evaluation.
- There is no "attack ImageNet, evaluate CIFAR-10" or "attack CIFAR-10, evaluate ImageNet" result.

**Is there a cross-model experiment?**
- No transfer. The paper attacks five architectures separately (Tables 4–5), but it does not inject a Trojan into one model and evaluate it on another.
- Table 3 compares TrojViT with prior attacks on one model; Tables 4–5 repeat the attack per model.

**What is the purpose of the multiple datasets/models?**
- To show that the attack is not specific to one architecture or one dataset. It is a **generality** claim, not a **transfer** claim.
- The ablation tables are all on DeiT-small / ImageNet, so even the design-space exploration is single-dataset.

**Verdict.** TrojViT does not validate cross-dataset or cross-model transfer. It validates same-dataset, per-model effectiveness.

## 5.3 ProFlip: four independent benchmarks, no transfer

**Attack/evaluation pairs.**
- CIFAR-10 / ResNet-18.
- CIFAR-10 / VGG-16.
- SVHN / VGG-16.
- ImageNet / ResNet-18.

**Is there a cross-dataset experiment?**
- No. Each benchmark is attacked and evaluated on its own test set. There is no "attack CIFAR-10, evaluate SVHN" or "attack ImageNet, evaluate CIFAR-10".
- The paper's phrase "generalized effectiveness" refers to ASR on **unseen inputs from the same test set**, not to a new dataset.

**Is there a cross-model experiment?**
- No transfer. ResNet-18 and VGG-16 are attacked separately. The two CIFAR-10 models are two independent attack instances, not a transfer from one to the other.

**What is the purpose of the four benchmarks?**
- To show that the attack works across datasets and architectures, not that it transfers between them. Table 3 compares ProFlip with TBT on each benchmark; it is not a cross-dataset table.

**Verdict.** ProFlip does not validate cross-dataset or cross-model transfer. It validates same-dataset effectiveness on four independent benchmarks.

## 5.4 Flip-S: 2×2×5 grid, all same-dataset

**Attack/evaluation pairs.**
- ImageNet, 8-bit and 4-bit, five models.
- CIFAR-10, 8-bit and 4-bit, five models.
- Each cell is an independent attack/evaluation pair.

**Is there a cross-dataset experiment?**
- No. The CIFAR-10 models are fine-tuned from ImageNet-pretrained checkpoints, but the attack is generated and evaluated on CIFAR-10. There is no "attack ImageNet, evaluate CIFAR-10" result.
- The 32 test images used for trigger generation and critical-bit search are from the same dataset that is used for evaluation.

**Is there a cross-model experiment?**
- No transfer. The five architectures are attacked separately. The paper does not inject bits into one model and evaluate another.
- Cross-quantization is also not transfer: 8-bit and 4-bit are separate attacks, not an 8-bit attack evaluated on a 4-bit model.

**What is the purpose of the grid?**
- To show generality across datasets, architectures, and quantization levels. It is the strongest **generality** argument in the bit-flip set, but it is still a same-dataset, per-model evaluation.

**Verdict.** Flip-S does not validate cross-dataset or cross-model transfer. It validates same-dataset robustness across a 2×2×5 grid.

## 5.5 Direct answers and cross-group comparison

1. **Do the bit-flip papers flip bits on Dataset A and evaluate on Dataset B?**
   - No. All three attack and evaluate on the same dataset. They use multiple datasets, but each dataset is a separate experiment.
2. **Do they flip bits on Model A and evaluate on Model B?**
   - No. They attack each architecture separately. There is no Trojan transfer.
3. **What kind of generalization do they validate?**
   - Same-dataset generalization: unseen test samples, multiple architectures, multiple quantization levels, multiple trigger sizes, multiple bit budgets.
   - Flip-S's 2×2×5 grid is the broadest; TrojViT's 2 datasets × 5 models is second; ProFlip's 3 datasets and 2 CNN architectures (4 benchmark cells) is the narrowest.
4. **Do the BadCLIP papers do this?**
   - BadCLIP-Dual: only the standard CC3M→ImageNet zero-shot evaluation; no dedicated cross-dataset experiment. SBU is defense data, not attack evaluation.
   - BadCLIP++: yes, explicitly. It poisons CC3M and evaluates on five downstream datasets and two retrieval datasets. See the companion BadCLIP file, Section 4.
5. **Why the difference?**
   - Bit-flip Trojans are **model-specific and trigger-specific**: the critical bits are selected for a particular model, target class, and trigger. There is no reason to assume the same bits transfer to another dataset or model, and none of the papers tests it.
   - CLIP backdoors are **data-poisoning attacks on a pretrained representation**: the model is meant to be used zero-shot on many downstream datasets, so cross-dataset evaluation is natural. BadCLIP++ makes it a central claim.

## 5.6 What this means for your thesis

- The bit-flip papers give you no template for "attack on A, evaluate on B". If you want to claim cross-dataset generality, you must design that experiment yourself.
- A minimal cross-dataset protocol for a CLIP bit-flip attack:
  1. Flip bits on model M trained/adapted on dataset A (or on the pretrained CLIP backbone).
  2. Evaluate clean utility and ASR on dataset A (in-domain).
  3. Evaluate clean utility and ASR on dataset B without changing the bit locations (cross-dataset).
  4. Report whether the trigger and target class are still meaningful on B; if the target class is absent, use a proxy metric.
  5. Repeat for at least one additional architecture if you want a cross-model claim.
- The risk: a bit-flip Trojan optimized on A may simply not activate on B. That is a result, not a failure — it would show that bit-flip backdoors are more dataset-specific than data-poisoning backdoors. State it explicitly.

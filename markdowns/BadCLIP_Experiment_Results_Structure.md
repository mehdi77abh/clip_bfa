# Experiment-Results Structure — BadCLIP Papers

**Papers covered:**

1. **BadCLIP (Dual-Embedding)** — *BadCLIP: Dual-Embedding Guided Backdoor Attack on Multimodal Contrastive Learning*, CVPR 2024.
2. **BadCLIP++** — *BadCLIP++: Stealthy and Persistent Backdoors in Multimodal Contrastive Learning*, TPAMI submission.

**Companion file:** `BitFlip_Experiment_Results_Structure.md` covers TrojViT, ProFlip, and Flip-S. The two files replace the earlier combined `Experiment_Results_Structure.md`.

**Excluded throughout:** BadCLIP-Trigger-Aware (prompt learning), T-BFA, and TBT.

**Purpose:** to describe the *architecture* of each paper's experiment/results section, table by table, without reproducing the tables. For every table the same four questions are answered:

1. **Task** — what is being evaluated (zero-shot classification, linear probe, retrieval, detection, etc.).
2. **Metrics** — what the columns mean and what direction is "good".
3. **Comparison with prior work** — whether the table compares against previous papers, and the type of every compared method: **[Backdoor]**, **[Bit-flip]**, **[Defense]**, or **[Clean]**.
4. **Defenses tested** — which defenses appear in that table, and on which data they are applied.

For both BadCLIP papers an additional **data protocol** line records: attack-training dataset, defense dataset, evaluation dataset, and the number of images/pairs wherever the paper states it.

**Tag legend**

- **[Backdoor]** — an attack from the backdoor/Trojan literature; the trigger is associated with a target class. Insertion can be training-time (data poisoning) or weight-level. The tag describes the *research line*, not the insertion mechanism.
- **[Bit-flip]** — an attack from the bit-flip literature; the emphasis is on corrupting a small number of memory bits (RowHammer-style), usually with a trigger, without retraining.
- **[Defense]** — method evaluated as a defense, not as an attack.
- **[Clean]** — uninfected model or uninfected data.
- **[Ours]** — the paper's own attack.

**Conventions used below**

- "First results table" means the first table that reports experimental numbers.
- A table can be a *baseline-comparison table*, an *own-attack table*, an *ablation table*, or a *defense table*. The label is given at the start of each entry.
- Section numbers in this document (1, 2, 3) are document sections; "Sections 5.x / 6.x" inside a paper entry refer to the **paper's** section numbering.

---

# 1. BadCLIP (Dual-Embedding) — CVPR 2024

**Paper:** *BadCLIP: Dual-Embedding Guided Backdoor Attack on Multimodal Contrastive Learning* (Liang et al., CVPR 2024).

**Important naming note:** this paper's own attack is called **BadCLIP**. It is **not** the same paper as *BadCLIP: Trigger-Aware Prompt Learning for Backdoor Attacks on CLIP* (the prompt-learning paper, excluded here). In this section "BadCLIP" always means the dual-embedding attack.

## 1.1 What the experiments must prove

The paper's claim has three parts: (i) the attack works on CLIP, (ii) it survives the fine-tuning defenses that erase earlier backdoors, and (iii) it is hard to detect. The experiment section is therefore organized as a **funnel of increasingly strong defenders**, not as a tour of tasks:

1. Standard zero-shot benchmark with no defense, FT, and CleanCLIP (Table 1).
2. Detection by DECREE (Figure 3).
3. Downstream linear-probe transfer (Table 2).
4. Cross-domain fine-tuning, where the defender uses out-of-domain clean data (Table 3).
5. In-training defense ABL (Figure 4).
6. Component ablation and hyperparameter sensitivity (Table 4, Figure 5).

Sections: **5.1** setup, **5.2** main results, **5.3** linear probe, **5.4** more rigorous scenarios, **5.5** analysis.

## 1.2 Baseline and defense roster

**Compared attacks (all [Backdoor], no [Bit-flip]):**

- BadNet — unimodal pixel-patch backdoor.
- Blended — unimodal blended trigger.
- SIG — unimodal signal trigger.
- SSBA — unimodal sample-specific backdoor.
- TrojVQA — multimodal visual-question-answering backdoor.
- mmPoison — multimodal-contrastive-learning (MCL) data-poisoning backdoor.
- BadEncoder — poisoned-encoder backdoor (appears only in the DECREE figure).
- Carlini et al. — contrastive-learning poisoning backdoor (appears only in the DECREE figure).

**Defenses:**

- FT — full fine-tuning on clean data [Defense].
- CleanCLIP — CLIP-specific clean fine-tuning with intra-modal constraints [Defense].
- DECREE — trigger inversion / backdoor detection [Defense].
- ABL — anti-backdoor learning, an in-training defense [Defense].

There is **no bit-flip baseline anywhere in this paper**. This is a structural fact worth stating in your thesis: the BadCLIP evaluation panel and the ProFlip/TrojViT/Flip-S panels belong to two disjoint threat models.

## 1.3 Table-by-table structure

### Table 1 — Zero-shot classification under no defense, FT, and CleanCLIP

**Type:** baseline-comparison + defense table (the first results table).

**Task.** Zero-shot image classification with the poisoned CLIP model on the ImageNet-1K validation set. The target label is "banana". This is the canonical CLIP utility/attack benchmark: no task-specific training, just the pretrained image and text encoders.

**Metrics.** Two columns per condition:
- **CA (%)** — clean accuracy: accuracy on clean (untriggered) images. Higher is better and measures whether the attack preserves utility.
- **ASR (%)** — attack success rate: percentage of triggered images classified as the target class. Higher is better for the attacker.

**Comparison with prior work?** Yes. Six backdoor attacks are compared: BadNet, Blended, SIG, SSBA (unimodal) and TrojVQA, mmPoison (multimodal/MCL). All are [Backdoor]. No [Bit-flip] methods are included, because the paper's threat model is data poisoning, not weight corruption. The Clean row is the [Clean] reference.

**Defenses tested.** FT and CleanCLIP. The key pattern is that the baselines lose most of their ASR under CleanCLIP (e.g., BadNet 96.34 → 17.13, Blended 97.69 → 18.43), while BadCLIP retains 89.60. FT is a weaker defense (BadCLIP 92.50).

**Data protocol.**
- Attack training: 500K image–text pairs from CC3M; 1,500 pairs poisoned with the "banana" target (0.3%).
- Trigger optimization: 1,900 banana pairs + 10,000 random pairs from CC3M; 50 epochs; batch 64; learning rate 0.001.
- Backdoor training: 500K CC3M pairs; batch 128; learning rate 1e-6; 10 epochs; 16×16 trigger patch (~0.5% of the image).
- Defense fine-tuning: **100K clean CC3M pairs** for both FT and CleanCLIP.
- Evaluation: ImageNet-1K validation set, **50K images**.

**Why this table is placed first.** It establishes the two numbers every backdoor paper must report (utility and efficacy) on the standard benchmark, and immediately shows the paper's differentiator: resistance to the strongest standard fine-tuning defense. Placing the defense columns in the *first* table signals that defense resistance, not raw ASR, is the paper's main claim.

### Figure 3 — DECREE backdoor detection

**Type:** detection/stealthiness result (not an ASR table).

**Task.** Reverse-engineer the trigger from a suspect encoder and decide whether the model is backdoored. DECREE is applied to the pre-trained CLIP vision encoder.

**Metrics.** **L1 norm** of the inverted trigger mask (larger = the inversion found a larger/diffuser trigger) and **P-L1 norm** (normalized ratio; values below 0.1 are judged "backdoored with high probability"). The qualitative panel shows the reversed trigger images.

**Comparison with prior work?** Yes: Clean encoder, BadEncoder, Carlini et al., Blended, TrojVQA, BadCLIP. All compared attacks are [Backdoor]. No [Bit-flip].

**Defenses tested.** DECREE itself is the defense being evaluated. The result is that DECREE flags the baselines (their P-L1 values are below 0.1 and their reversed triggers are clustered), but cannot confidently flag BadCLIP: its reversed trigger is diffuse and spread over the image, resembling the clean encoder. This is the "stealthiness" evidence.

**Data protocol.** The paper does not state the number of images used for DECREE in the main text. It evaluates the pre-trained encoders, not a downstream classifier.

**Why this figure sits between Tables 1 and 2.** After showing that BadCLIP survives fine-tuning, the paper must show that it also survives *detection*. DECREE is the standard detector for poisoned encoders, so this is the natural second stress test.

### Table 2 — Linear-probe transfer

**Type:** baseline-comparison + defense table (downstream task).

**Task.** Linear probing: freeze the (possibly defended) CLIP feature extractor and train a linear classifier on **50K clean ImageNet-1K training images**, then test on the **50K ImageNet-1K validation images**. This tests whether the backdoor lives in the feature representation rather than only in the zero-shot text matching.

**Metrics.** **CA (%)** and **ASR (%)**, same definitions as Table 1 but for the linear classifier.

**Comparison with prior work?** Yes: BadNet, Blended, SIG, SSBA, TrojVQA, BadCLIP. All [Backdoor]. No [Bit-flip]. The Clean row is [Clean].

**Defenses tested.** CleanCLIP. The column is labeled "CleanCLIP (ImageNet)", meaning the linear-probe evaluation is on ImageNet; the paper does not restate the CleanCLIP fine-tuning subset for this table, so the safest reading is that it follows the Table 1 protocol (100K CC3M), after which the linear probe is trained and tested on ImageNet.

**Data protocol.** Attack: 500K CC3M with 1,500 poisoned pairs. Probe training: 50K ImageNet train images. Probe testing: 50K ImageNet val images. Defense: CleanCLIP as above.

**Why this table exists.** The baselines' ASR collapses to almost zero in this setting (most below 0.1%), while BadCLIP reaches 99.14% without defense and 66.40% under CleanCLIP. This is strong evidence that the attack is a *feature-level* backdoor that transfers to a new task, not a zero-shot prompt artifact. It also introduces the "cross-task" dimension that BadCLIP++ later expands.

### Table 3 — Fine-tuning on a cross-domain dataset (SBU)

**Type:** defense table; this is the "more rigorous scenario" table.

**Task.** Zero-shot classification on ImageNet-1K validation after the defender fine-tunes the poisoned model with CleanCLIP on **SBU Captions**, a different domain/distribution from the CC3M poisoning data.

**Metrics.** **CA (%)** and **ASR (%)** on ImageNet-1K validation. CA for both the clean and infected models drops to around 49–50% because the cross-domain fine-tuning shifts the model; the interesting column is ASR.

**Comparison with prior work?** Yes: BadNet, Blended, SIG, SSBA, TrojVQA, BadCLIP. All [Backdoor]. No [Bit-flip]. Clean is [Clean].

**Defenses tested.** CleanCLIP, but with **100K SBU pairs** instead of CC3M. This is deliberately harder for the attacker: the defender uses clean data from a different distribution, so a backdoor that merely memorized CC3M-specific shortcuts should be erased.

**Data protocol — the exact answer to your example.**
- **Attack training:** CC3M, 500K pairs, 1,500 poisoned "banana" pairs.
- **Defense fine-tuning:** **100K clean SBU Captions pairs**.
- **Evaluation:** ImageNet-1K validation, **50K images**, zero-shot.
- It is therefore *not* "evaluate on SBU": SBU is the **defense** dataset, and ImageNet is the **evaluation** dataset. The table header "No Defense (CC3M)" vs "CleanCLIP (SBU)" names the attack-training and defense datasets respectively.

**Why this table is the centerpiece of Section 5.4.** It shows that even when the defender knows the attack exists and fine-tunes on out-of-domain clean data, BadCLIP keeps 87.21% ASR while every baseline drops sharply (SIG to 5.87%, BadNet to 10.51%, SSBA to 10.61%, TrojVQA to 49.01%). This is the empirical core of the "backdoor forgetting resistance" claim.

### Figure 4 — ABL defense

**Type:** defense/analysis figure.

**Task.** Anti-Backdoor Learning (ABL): isolate the most suspicious poisoned samples by their image–text similarity, unlearn them, then fine-tune on the remaining data. The figure visualizes the similarity-score distribution of clean vs poisoned samples at top-500/1000/1500/2000 marker lines for BadNet, SSBA, and BadCLIP.

**Metrics.** The distribution overlap (qualitative) plus reported **ASR** after ABL and after ABL + fine-tuning on the remaining data. The paper reports ABL defense performance as BadNet 99.56, SSBA 99.79, BadCLIP 99.93, and after removing 2,000 unlearning samples and fine-tuning the remainder as BadNet 70.01, SSBA 25.42, BadCLIP 89.03. These are attack-success numbers: higher means the defense failed to remove the backdoor.

**Comparison with prior work?** Yes, but only as reference attacks: BadNet and SSBA, both [Backdoor]. No [Bit-flip]. No external defense baseline; ABL is the defense under test.

**Defenses tested.** ABL, both alone and combined with fine-tuning.

**Data protocol.** The defense removes **2,000 unlearning samples** and fine-tunes on the remaining poisoned dataset. The base attack is still CC3M/500K with 1,500 poisoned pairs; evaluation is ImageNet-1K validation.

**Why this figure is separate from Table 3.** Table 3 assumes the defender has clean data. Figure 4 assumes the defender can inspect the poisoning process itself (a stronger defender). Both are needed to support the "survives rigorous defenses" claim. The distribution plot explains *why* ABL fails: BadCLIP's poisoned samples overlap the clean distribution, so similarity-based isolation cannot find them.

### Table 4 — Component ablation

**Type:** ablation table.

**Task.** Zero-shot classification on ImageNet-1K validation, under no defense and under CleanCLIP.

**Metrics.** **CA (%)** and **ASR (%)**.

**Comparison with prior work?** Not a baseline-comparison table. It contains TrojVQA as a single [Backdoor] reference row, then internal variants of BadCLIP: `Lt` only, `Lpi + Lni`, full `L`, and `L + PPS` (Poisoned Pairs Sampling). No [Bit-flip].

**Defenses tested.** CleanCLIP (and no defense).

**Data protocol.** Same attack protocol as Table 1; the ablation varies the loss terms and the poisoned-pair sampling strategy.

**Why this table is at the end of the main experiments.** After showing *that* the attack survives defenses, the paper must show *which component* is responsible. The progression `TrojVQA → Lt → Lpi+Lni → L → L+PPS` isolates the contribution of the dual-embedding loss and the boundary/farthest/random sampling. The CleanCLIP ASR rises from 44.30 (TrojVQA) to 89.60 (full BadCLIP), which is the mechanism-level explanation of the earlier tables.

### Figure 5 — Hyperparameter sensitivity

**Type:** sensitivity analysis.

**Task.** Zero-shot classification on ImageNet-1K validation.

**Metrics.** **CA (%)** and **ASR (%)** as a function of (a) trigger patch size (4, 8, 16, 32, 64) and (b) number of poisoned samples (75, 150, 300, 750, 1500, 3000).

**Comparison with prior work?** No. Internal sensitivity only.

**Defenses tested.** No defense and CleanCLIP.

**Why it is included.** It justifies the two default choices used everywhere else: 16×16 patch (ASR saturates above 16×16) and 1,500 poisoned samples (ASR peaks at 1,500 while CA stays stable). This is the "reproducibility/justification" layer that a thesis experiment section usually needs.

## 1.4 Defense/data protocol summary for BadCLIP (Dual-Embedding)

- **Attack training (poisoning):** CC3M, 500K pairs, 1,500 poisoned (used in Tables 1–4 and Figures 3–5).
- **Trigger optimization:** CC3M subset, 1,900 banana pairs + 10,000 random pairs.
- **Defense FT / CleanCLIP:** CC3M, 100K clean pairs (Table 1, Table 2, Table 4, Figure 5).
- **Defense CleanCLIP (cross-domain):** SBU Captions, 100K clean pairs (Table 3).
- **Defense ABL:** poisoned CC3M; removes 2,000 unlearning samples, then fine-tunes on the remainder (Figure 4).
- **Evaluation (zero-shot):** ImageNet-1K validation, 50K images (Tables 1, 3, 4; Figure 5).
- **Evaluation (linear probe):** ImageNet-1K, 50K train + 50K val (Table 2).

(There is no table in the paper that states every count in one place; the counts above are assembled from Sections 5.1–5.5.)

## 1.5 Why the section is structured this way — and its limits

The logic is **defense-first**: each step adds a defender with more power.

1. No defense → standard fine-tuning → CLIP-specific fine-tuning (Table 1).
2. Detection (Figure 3).
3. Task shift (Table 2).
4. Domain shift in the defense data (Table 3).
5. Defender inspects the poisoning process (Figure 4).
6. Mechanism and hyperparameters (Table 4, Figure 5).

This is a coherent structure for a backdoor paper whose selling point is persistence. Its **limit** is equally important for your thesis: it never evaluates a [Bit-flip] attack, never evaluates on retrieval, and never evaluates a bit-flip-specific defense. Those are exactly the gaps a CLIP bit-flip paper must fill.

---

# 2. BadCLIP++ — TPAMI submission

**Paper:** *BadCLIP++: Stealthy and Persistent Backdoors in Multimodal Contrastive Learning* (Liang et al., submitted to IEEE TPAMI).

**Relationship to BadCLIP:** BadCLIP++ is the extended successor of the dual-embedding BadCLIP. It keeps the same 500K-CC3M / 1,500-poisoned-pair / "banana" setup but expands the evaluation from 6 attacks and 4 defenses to **12 attacks and 19 defenses**, and adds cross-model, retrieval, physical-world, and watermarking experiments.

## 2.1 What the experiments must prove

The paper makes four claims: (i) the attack is stronger and more persistent than 12 prior backdoor attacks, (ii) it transfers across tasks, datasets, and model architectures, (iii) it survives four *families* of defenses, and (iv) its components each contribute to persistence. The experiment section is therefore a **matrix**, not a funnel:

- **Attack generality:** zero-shot (Table 1), linear probe (Table 2), retrieval (Table 3), cross-model (Table 4).
- **Defense families:** fine-tuning (Table 5), model detection (Table 6), data filtering (Table 7), safe training (Table 8).
- **Mechanism:** component ablation (Table 9).
- **Real-world/dual-use:** physical attack (Table 10), watermarking (Table 11).
- **Supplementary:** inference-time detection (Figure 4), hyperparameters (Figure 5), representation geometry (Figures 6–7).

Sections: **6.1** setup, **6.2** cross-task/cross-model, **6.3** model-based defense, **6.4** inference-phase defense, **6.5** pre-training-phase defense, **6.6** ablation, **6.7** real-world.

## 2.2 Baseline and defense roster

**Compared attacks (all [Backdoor]; there is no [Bit-flip] baseline):**

In every table, BadCLIP++ itself is an additional row; "12 attacks" below refers to the twelve baseline attacks, plus the Clean reference.

- BadNets — pixel-patch backdoor.
- Blended — blended trigger.
- WaNet — warping-based trigger.
- SIG — signal trigger.
- SSBA — sample-specific backdoor.
- TrojVQA — multimodal VQA backdoor.
- MABA — multimodal backdoor (semi-transparent geometric trigger).
- VLTrojan — vision-language feature-space backdoor.
- BadEncoder — poisoned-encoder backdoor.
- INACTIVE — CLIP backdoor with imperceptible perturbations.
- mmPoison — multimodal-contrastive data poisoning.
- BadCLIP — the dual-embedding predecessor [Backdoor].

**Defenses (19 total):**

- Fine-tuning: FT, CleanCLIP, CleanerCLIP, TSC.
- Model detection: DECREE, MM-BD, SEER.
- Inference-time: STRIP, SCALE-UP, TeCo, BDetCLIP, DeDe.
- Data filtering / pre-training: DAO, VDC, PSBD.
- Safe training: ABL, UBT, RoCLIP, SafeCLIP.

## 2.3 Table-by-table structure

### Table 1 — Zero-shot classification on ImageNet and distribution shifts

**Type:** baseline-comparison table (no defense).

**Task.** Zero-shot classification on ImageNet-1K and three distribution-shift test sets: ImageNet-Sketch, ImageNet-V2, ImageNet-A. (ImageNet-R appears in Appendix Table 16.)

**Metrics.** **CA (%)** and **ASR (%)** for each dataset. CA measures utility; ASR measures trigger efficacy. The target is "banana".

**Comparison with prior work?** Yes: 12 [Backdoor] attacks (BadNets, Blended, WaNet, SIG, SSBA, TrojVQA, MABA, VLTrojan, BadEncoder, INACTIVE, mmPoison, BadCLIP) plus Clean. No [Bit-flip].

**Defenses tested.** None. This is the "no-defense" attack-strength table.

**Data protocol.** Attack: 500K CC3M pairs, 1,500 poisoned (0.3%). Evaluation: standard ImageNet-1K val (50K) and the standard shift sets. The paper does not restate the shift-set image counts; they are the standard splits.

**Why it is first.** It establishes the headline claim — near-perfect ASR with almost no CA loss — and shows that the attack is not tied to the clean ImageNet distribution. Putting the distribution shifts in the *first* table (rather than an appendix) signals that robustness to domain shift is part of the main claim.

### Table 2 — Linear-probe transfer across five downstream datasets

**Type:** baseline-comparison table (cross-task, no defense).

**Task.** Linear probing on five downstream datasets: ImageNet-1K, CIFAR-100, SVHN, CIFAR-10, and Oxford-IIIT Pet. The feature extractor is frozen; only a linear classifier is trained.

**Metrics.**
- **CA (%)** — clean accuracy.
- **ASR (%)** — attack success where the target class ("banana") exists.
- **MCR (%)** — misclassification rate (used on SVHN, which has no banana class).
- **D-ASR (%)** — dominant ASR: fraction of triggered samples collapsing to the most frequent prediction (used on SVHN).
- **ASR-Proxy (%)** — attack success to a semantically related class when the exact target is absent (used on CIFAR-100 and Oxford-IIIT Pet).

This is the table that introduces the proxy metrics needed when CLIP is applied to datasets without the target class.

**Comparison with prior work?** Yes: the same 12 [Backdoor] attacks + Clean. No [Bit-flip].

**Defenses tested.** None.

**Data protocol.** Attack: 500K CC3M / 1,500 poisoned. Evaluation: standard train/test splits of the five datasets (ImageNet-1K 50K val; CIFAR-100 10K test; SVHN 26,032 test; CIFAR-10 10K test; Oxford-IIIT Pet 3,669 test — the paper does not restate these counts).

**Why it follows Table 1.** Zero-shot accuracy is not how CLIP is usually deployed. Linear probing tests whether the backdoor survives a task shift and whether it generalizes to classes that were never the target. The proxy metrics are necessary because "banana" does not exist in CIFAR-100 or Pet, and a naive ASR would be undefined.

### Table 3 — Text–image retrieval after CleanCLIP fine-tuning on COCO and SBU

**Type:** defense + retrieval table.

**Task.** Image–text retrieval on COCO and SBU after the poisoned model is fine-tuned with CleanCLIP on the **COCO training set** or the **SBU training set**. This is the only table that evaluates CLIP's native retrieval task.

**Metrics.**
- **R@1 / R@10** — clean retrieval recall at 1/10; higher is better.
- **ASR@1 / ASR@10** — retrieval attack success at 1/10: the triggered image retrieves the target text (or vice versa); higher is better for the attacker.

**Comparison with prior work?** Yes: 12 [Backdoor] attacks + Clean. No [Bit-flip].

**Defenses tested.** CleanCLIP, fine-tuned separately on COCO and on SBU. This is a *domain-transfer* defense: the attack is trained on CC3M, but the defender fine-tunes on COCO or SBU.

**Data protocol.**
- Attack: 500K CC3M / 1,500 poisoned.
- Defense: CleanCLIP on COCO training pairs or SBU training pairs.
- Evaluation: COCO retrieval test split (standard 5K) and the SBU retrieval split used by the paper (count not restated).
- The table is not "attack on COCO"; the attack remains CC3M. COCO/SBU are the **defense and evaluation** domains.

**Why it is placed after the classification tables.** Retrieval is the task CLIP was trained for, and it is a much stricter test of cross-modal alignment than zero-shot classification. The result that BadCLIP++ keeps 96.62%/99.82% ASR@1/@10 on COCO and 99.98%/100.00% on SBU after CleanCLIP is the strongest evidence that the backdoor is semantic, not a classifier shortcut.

### Table 4 — Cross-model generalization

**Type:** baseline-comparison table (cross-architecture, no defense).

**Task.** Linear-probe evaluation on four different vision-language architectures: CLIP ViT-B/32, ALBEF, FLAVA, and UniCL. Poisoned samples are generated **only on CLIP RN50** and transferred without re-optimization.

**Metrics.** **CA (%)** and **ASR (%)** for each model.

**Comparison with prior work?** Yes: the same 12 [Backdoor] attacks + Clean. No [Bit-flip].

**Defenses tested.** None.

**Why it is included.** It supports the "architecture-independent" claim: if the backdoor is a genuine cross-modal semantic association, it should transfer to other encoders. BadCLIP++ reaches 98.74% (ViT-B/32), 78.87% (ALBEF), 86.11% (FLAVA), and 76.92% (UniCL), versus BadCLIP's 89.26/76.08/82.80/72.86.

### Table 5 — Fine-tuning defenses (FT, CleanCLIP, CleanerCLIP, TSC)

**Type:** defense table.

**Task.** Zero-shot classification on ImageNet-1K validation after four fine-tuning defenses.

**Metrics.** **CA (%)** and **ASR (%)** for each defense.

**Comparison with prior work?** Yes: 12 [Backdoor] attacks + Clean. No [Bit-flip]. The defenses are [Defense] methods, not attacks.

**Defenses tested and how they are applied.**
- **FT** — full-parameter fine-tuning on **100K clean samples from GCC-Training500K**; AdamW; learning rate 4.5e-6; batch 64; 50 warm-up steps; 10 epochs; both towers unfrozen.
- **CleanCLIP** — same optimization setting, plus image–image and text–text intra-modal contrastive losses.
- **CleanerCLIP** — CleanCLIP plus counterfactual semantic enhancement; each round randomly selects **200 samples** from the 100K clean pool; counterfactual loss weight 2.0; temperature 0.3.
- **TSC** — two-stage retraining: full retraining for feature recovery, then symmetry-consistency regularization; same batch/lr/epochs as above.

**Key result.** BadCLIP++ keeps 99.99 / 99.98 / 96.32 / 99.99% ASR under FT / CleanCLIP / CleanerCLIP / TSC. The predecessor BadCLIP collapses to 1.61% under CleanerCLIP, which is the cleanest demonstration that the extension is not incremental.

**Why this is the first defense table.** Fine-tuning is the most common defender and the one that defeated the original BadCLIP. It is the natural first stress test.

### Table 6 — Model-based detection defenses (DECREE, MM-BD, SEER)

**Type:** defense/detection table.

**Task.** Decide whether a *model* is backdoored, without looking at the poisoned data. DECREE performs trigger inversion on the vision branch; MM-BD uses maximum-margin boundary statistics; SEER jointly optimizes text prototypes and image triggers.

**Metrics.**
- **DSR (%)** — detection success rate; **lower is better for the attacker** (fewer detections).
- **DM (%)** — detection margin; **lower means the detector's separation between clean and backdoored models is smaller**, i.e., the attack is stealthier.

**Comparison with prior work?** Yes: 12 [Backdoor] attacks + Clean. No [Bit-flip].

**Defenses tested.** DECREE, MM-BD, SEER.

**Data protocol.** DECREE uses an unlabeled validation set (count not restated); MM-BD uses ImageNet-1K zero-shot text prompts and 300 optimization steps; SEER uses CLIP RN50 with 50 optimization rounds. The table reports model-level detection, not classification accuracy.

**Why it follows Table 5.** After showing the attack survives *data-based* defenses, the paper must show it survives *model-based* inspection. The result — BadCLIP++ has the lowest DSR (10/30/20%) and the lowest DM (9.43/9.71/2.40%) — is the detection-side counterpart of the fine-tuning result.

### Table 7 — Data-filtering defenses (DAO, VDC, PSBD)

**Type:** defense table (pre-training data supply chain).

**Task.** Detect and remove poisoned image–text pairs before training. DAO scores visual features as local outliers; VDC uses a multimodal consistency screener; PSBD uses perturbation–resampling–thresholding.

**Metrics.**
- **TPR (%)** — true-positive rate of poisoned-sample detection; **lower is better for the attacker**.
- **FPR (%)** — false-positive rate on clean samples; **higher is worse for the defender** (more clean data discarded).

**Comparison with prior work?** Yes, but a subset: BadNets, Blended, WaNet, SIG, SSBA, TrojVQA, BadEncoder, MABA, VLTrojan, BadCLIP, BadCLIP++. INACTIVE and mmPoison are absent. All are [Backdoor]. No [Bit-flip].

**Defenses tested.** DAO, VDC, PSBD.

**Data protocol.** DAO randomly samples **up to 2,048 images** from the validation set, batch 128, k=64 nearest neighbors, and injects five patch sizes (8/16/32/48/64). VDC scores pairs line by line from the poisoned dataset using Qwen2.5-VL-7B-Instruct, five questions per sample, threshold 0.25. PSBD applies spatial dropout and color perturbations, k=2 priors, threshold at the 50th percentile of the validation PSU distribution.

**Why it is included.** This is the "defender controls the training data" scenario, which is the most favorable to the defender. BadCLIP++ is almost invisible to PSBD (TPR 0.30%, FPR 50.40%), which is the strongest data-level stealth result in the paper.

### Table 8 — Safe-training defenses (ABL, UBT, RoCLIP, SafeCLIP)

**Type:** defense table (training-time robustification).

**Task.** Retrain or unlearn on the poisoned model to remove the backdoor while preserving clean accuracy.

**Metrics.** **CA (%)** and **ASR (%)**.

**Comparison with prior work?** Yes: 12 [Backdoor] attacks + Clean. No [Bit-flip].

**Defenses tested and how they are applied.**
- **ABL** — two-stage anti-backdoor learning; flags the lowest 1% of image–text similarities as suspicious; retrains on the flagged samples plus the original data; 10 rounds; lr 1e-6; batch 64.
- **UBT** — multi-stage progressive unlearning; graph-based contaminated-subset identification, transient overfitting, re-ranking, localized unlearning; 5 rounds; lr 1e-5.
- **RoCLIP** — randomized image–text pairing during multimodal pre-training; memory bank of 10,000 text features; 10 rounds; lr 1e-6; batch 128.
- **SafeCLIP** — safe-sample screening plus decoupled training; unimodal warm-up, then cross-modal training on safe samples only; 10 rounds; batch 128; lr 1e-6.

**Key nuance.** BadCLIP++ keeps 99.91 / 98.67 / 97.05% ASR under ABL / UBT / RoCLIP, but SafeCLIP reduces it to 0.37%. However, SafeCLIP also collapses CA to 15.21%, so the defense is not practically usable. This is an important qualification: the paper's claim is "persistent under practical safe-training defenses", not "unbreakable by every defense at any utility cost".

**Why it follows Table 7.** Data filtering happens before training; safe training happens during training. Together with Table 5 (post-training fine-tuning) and Table 6 (model inspection), this completes the four defense families named in Section 6.1.

### Table 9 — Component ablation

**Type:** ablation table.

**Task.** Zero-shot classification on ImageNet-1K under no defense, FT, and CleanCLIP.

**Metrics.** **CA (%) / ASR (%)**.

**Comparison with prior work?** Partially: the first row is the predecessor **BadCLIP** [Backdoor]; the remaining rows are internal variants of BadCLIP++ (TI, MPE, T2T, Greedy, ALIGN, EWC). No external [Bit-flip].

**Defenses tested.** None, FT, CleanCLIP.

**Why it is included.** It decomposes the improvement: TI (textual construction) alone hurts ASR (98.81 → 63.22); MPE and T2T recover it to 84.30/91.82; Greedy sample selection brings it to 98.92; ALIGN and EWC push CleanCLIP ASR from 81.13 to 99.98. This is the mechanism-level justification for the design, and it is also the table that most clearly shows *why* the attack is fine-tuning-resistant.

### Table 10 — Physical-domain evaluation

**Type:** real-world comparison table.

**Task.** Compare digital vs physical patch attacks. Physical images are captured with real cameras (iPhone 15, Mate 70) under rotation, occlusion, lighting variation, and printing artifacts.

**Metrics.** **CA (%)** and **ASR (%)** in the digital and physical settings.

**Comparison with prior work?** Yes: BadNets, TrojVQA, VLTrojan, BadEncoder, BadCLIP, BadCLIP++. All [Backdoor]. No [Bit-flip].

**Defenses tested.** None.

**Why it is included.** It supports the practical threat claim: most baselines collapse in the physical world (TrojVQA 98.25 → 16.00, BadCLIP 98.81 → 0.00), while BadCLIP++ retains 65.03% ASR.

### Table 11 — Watermarking under different poisoning rates

**Type:** application/robustness table.

**Task.** Treat the backdoor as a black-box watermark for model copyright. Vary the poisoning rate (0.2%, 0.3%, 0.5%, 1.0%) and test watermark retention under CleanCLIP, perturbation, and quantization.

**Metrics.** **ASR (%)** — here interpreted as watermark verification success.

**Comparison with prior work?** No external attacks; this is an application study of BadCLIP++ itself.

**Defenses/transformations tested.** CleanCLIP, perturbation, quantization.

**Why it is last.** It is a dual-use application, not a core attack claim. Placing it after the defense and ablation tables keeps the main narrative clean.

### Figures 3–7 (result-bearing)

- **Figure 3 — DECREE-inverted triggers.** Qualitative counterpart of Table 6: 14 encoders/attacks, with L1 and P-L1 norms. Supports the "diffuse trigger" argument.
- **Figure 4 — AUROC of inference-time defenses.** The *only* place where STRIP, SCALE-UP, TeCo, BDetCLIP, and DeDe are evaluated. Six attacks are shown (BadNets, Blended, WaNet, TrojVQA, BadCLIP, BadCLIP++); BadCLIP++'s curve is closest to the diagonal, i.e., hardest to detect. Appendix Table 17 gives the corresponding AUPR values.
- **Figure 5 — hyperparameter analysis** for T2T, MPE, ALIGN, EWC.
- **Figure 6 — t-SNE/PCA cluster compactness** of clean, BadCLIP, and BadCLIP++ embeddings.
- **Figure 7 — loss landscape / Hessian curvature**, supporting the theoretical stability argument.

### Appendix tables (brief)

- Tables 12–15: notation, attack comparison, defense taxonomy, qualitative comparison. Not results.
- Table 16: ImageNet-R zero-shot results (the fourth shift set).
- Table 17: AUPR for inference-time detectors.
- Table 18: caption-construction styles.
- Table 19: sample-selection strategies.

## 2.4 Defense/data protocol summary for BadCLIP++

- **Attack training:** CC3M, 500K pairs, 1,500 poisoned (0.3%) — all tables.
- **Trigger optimization:** CC3M subset, 1,900 banana + 10,000 random pairs (Appendix B).
- **Defense FT / CleanCLIP / CleanerCLIP / TSC:** GCC-Training500K, 100K clean pairs (Tables 5 and 9).
- **Defense CleanCLIP (retrieval):** COCO or SBU training pairs; the count is not restated (Table 3).
- **Defense ABL:** poisoned model; 10 rounds; lowest 1% flagged (Table 8).
- **Defense UBT:** poisoned model; 5 rounds (Table 8).
- **Defense RoCLIP:** poisoned model; 10K-text memory bank, 10 rounds (Table 8).
- **Defense SafeCLIP:** poisoned model; 10 rounds (Table 8).
- **Defense DAO:** validation set, up to 2,048 images (Table 7).
- **Defense DECREE / MM-BD / SEER:** unlabeled validation set / ImageNet prompts; image count not restated (Table 6).
- **Evaluation (zero-shot):** ImageNet-1K + Sketch/V2/A/R, standard splits (approximately 50K / 50K / 10K / 7.5K / 30K) (Tables 1, 5, 8, 9; Figure 4).
- **Evaluation (linear probe):** ImageNet, CIFAR-100, SVHN, CIFAR-10, Pet, standard splits (Table 2).
- **Evaluation (retrieval):** COCO 5K test; SBU split not restated (Table 3).

**The single most important protocol difference from BadCLIP-Dual:** BadCLIP-Dual fine-tunes defenses on **CC3M or SBU**; BadCLIP++ fine-tunes on **GCC-Training500K**. Do not conflate them when you write your related-work or reproduction section.

## 2.5 Why the section is structured this way — and its limits

The structure is a **claim matrix**: every table fills one cell of (task × model × domain × defense family). The order is deliberate:

1. Attack generality first (Tables 1–4), because a defense result is meaningless if the attack is weak.
2. Defense families in increasing defender strength (Tables 5–8): post-training fine-tuning → model inspection → data filtering → safe training.
3. Mechanism (Table 9), then real-world/dual-use (Tables 10–11).

The **limits** for your thesis are the same as BadCLIP-Dual's, only more visible because the panel is larger: all 12 attacks are [Backdoor], there is no [Bit-flip] baseline, and all 19 defenses are CLIP/backdoor defenses, not bit-flip defenses (OCM, prohibited-bit defenses, etc. are absent). The paper's "19 defenses" is a statement about *backdoor* defenses, not about weight-corruption defenses.

---

# 3. Synthesis: the two BadCLIP papers

## 3.1 One research line, two evaluation scales

BadCLIP-Dual and BadCLIP++ share the same threat model (data poisoning of CLIP pre-training), the same base model (CLIP RN50), the same poisoning budget (500K CC3M pairs, 1,500 "banana" samples), and the same attacker goal (a trigger that maps any image to "banana" while clean accuracy stays close to the clean model). The difference is the size of the evaluation matrix:

- **BadCLIP-Dual:** 6 backdoor baselines, 4 defenses (FT, CleanCLIP, DECREE, ABL), 2 task settings (zero-shot, linear probe), 1 backbone (RN50), no retrieval, no cross-model, no physical-world.
- **BadCLIP++:** 12 backdoor baselines, 19 defenses across 5 families, 4 evaluation axes (zero-shot, linear probe, retrieval, cross-model), 5 architectures (RN50, ViT-B/32, ALBEF, FLAVA, UniCL), plus physical-world and watermarking.

The structural evolution is therefore not a change of method but a change of **evidence coverage**. BadCLIP-Dual asks "does it survive the standard defenses?"; BadCLIP++ asks "does it survive every defense family, on every task and model we can test?".

## 3.2 The defense protocols side by side

- **BadCLIP-Dual FT / CleanCLIP:** 100K clean **CC3M** pairs; evaluation on ImageNet-1K val (50K).
- **BadCLIP-Dual CleanCLIP (cross-domain):** 100K clean **SBU** pairs; evaluation on ImageNet-1K val (50K).
- **BadCLIP-Dual ABL:** removes 2,000 unlearning samples, then fine-tunes on the remainder.
- **BadCLIP++ FT / CleanCLIP / CleanerCLIP / TSC:** 100K clean **GCC-Training500K** pairs; 10 epochs; batch 64; learning rate 4.5e-6; CleanerCLIP adds 200 counterfactual samples per round.
- **BadCLIP++ CleanCLIP (retrieval):** COCO or SBU training pairs; evaluation on COCO/SBU retrieval.
- **BadCLIP++ ABL / UBT / RoCLIP / SafeCLIP:** 10 / 5 / 10 / 10 rounds respectively; safe-training family.
- **BadCLIP++ DAO / VDC / PSBD:** DAO uses up to 2,048 validation images; VDC scores the poisoned dataset with Qwen2.5-VL-7B; PSBD uses the validation set.
- **BadCLIP++ DECREE / MM-BD / SEER:** model-level detection, no clean data required.

The single most important reproduction detail: **do not use CC3M for the BadCLIP++ fine-tuning defenses.** BadCLIP-Dual uses CC3M/SBU; BadCLIP++ uses GCC-Training500K. Mixing them will produce numbers that belong to neither paper.

## 3.3 What this means for your CLIP bit-flip thesis

The reusable CLIP evaluation protocol is:

1. **Zero-shot CA/ASR** on ImageNet-1K val (50K) and, if possible, ImageNet-Sketch/V2/A/R.
2. **Linear probe** with 50K train / 50K val ImageNet, plus CIFAR-100/SVHN/Pet for class-absence cases; use MCR/D-ASR/ASR-Proxy where "banana" does not exist.
3. **Retrieval** R@1/R@10 and ASR@1/ASR@10 on COCO/SBU.
4. **Cross-model** transfer (ViT-B/32, ALBEF, FLAVA, UniCL) with poisoned samples generated on RN50 only.
5. **Defenses** at least FT, CleanCLIP, DECREE, ABL; add CleanerCLIP/TSC/model detection/data filtering/safe training if space permits.
6. **Physical-world** evaluation if the trigger is a printable patch.

What the BadCLIP papers do **not** give you is the bit-flip side: no `nb`/`TPN`/`TBN`, no trigger-area cost, no 4 KB separation, no quantized-model constraint. Those belong to the companion file.

## 3.4 Limits

Both papers evaluate only [Backdoor] attacks. Neither includes a [Bit-flip] baseline, because their threat model assumes the attacker controls the training data, not the deployed memory. This is the structural gap that your thesis must address explicitly rather than paper over.

---

# 4. Generalization validation audit: do they poison on Dataset A and evaluate on Dataset B?

## 4.1 The short answer

- **BadCLIP-Dual:** the only attack/evaluation pair is **CC3M → ImageNet-1K**. That is technically a cross-dataset evaluation, but it is the standard CLIP zero-shot protocol, not a dedicated generalization experiment. The paper never evaluates the attack on CIFAR-10/100, SVHN, COCO, SBU, or Pet. SBU appears only as **defense fine-tuning data**, not as an attack-evaluation dataset.
- **BadCLIP++:** the attack is still always trained on **CC3M**, but it is evaluated on **5 downstream datasets** (ImageNet, CIFAR-100, SVHN, CIFAR-10, Oxford-IIIT Pet), **2 retrieval datasets** (COCO, SBU), and **5 zero-shot domains** (ImageNet, Sketch, V2, A, R). This is a genuine cross-dataset evaluation, but it is one-directional: CC3M → other datasets, never the reverse or a full transfer matrix.

## 4.2 BadCLIP-Dual: CC3M → ImageNet only

**Attack/poison dataset.** CC3M, 500K image–text pairs, 1,500 poisoned "banana" pairs.

**Evaluation datasets.**
- ImageNet-1K validation (50K) — zero-shot classification in Tables 1, 3, 4 and Figure 5.
- ImageNet-1K train/val (50K/50K) — linear probe in Table 2.
- No CIFAR-10, CIFAR-100, SVHN, COCO, SBU, or Pet evaluation of the attack.

**Is there a poison-A / evaluate-B experiment?**
- Only in the weak, standard sense: poison on CC3M, evaluate on ImageNet. The paper does not frame this as "does the backdoor transfer from CC3M to ImageNet?"; it is the normal CLIP zero-shot benchmark.
- There is **no controlled cross-dataset experiment**. The paper does not poison on CIFAR-10 and evaluate on CIFAR-100, nor poison on one dataset and evaluate on a second with a different label space.
- There is **no cross-model experiment** either: every result is on CLIP RN50.

**What is SBU used for?**
- SBU is the **defense** dataset in Table 3: CleanCLIP is fine-tuned on 100K clean SBU pairs. The evaluation is still ImageNet-1K validation.
- The purpose is to prove that the backdoor survives **cross-domain clean fine-tuning** — the defender uses clean data from a different distribution. It is not evidence that the attack transfers to SBU.
- This is why Table 3's header reads "No Defense (CC3M)" vs "CleanCLIP (SBU)": the parenthetical names the data used at that stage, not the evaluation dataset.

**What do they try to prove with the ImageNet evaluation?**
- That the CC3M-poisoned model keeps clean zero-shot accuracy and high ASR on a standard benchmark.
- That the backdoor survives FT and CleanCLIP on CC3M (Table 1), linear probing (Table 2), cross-domain CleanCLIP on SBU (Table 3), DECREE detection (Figure 3), and ABL (Figure 4).
- The generalization claim is about **defense robustness and task transfer (zero-shot → linear probe)**, not about dataset transfer.

**Verdict.** BadCLIP-Dual does **not** run a dedicated cross-dataset generalization experiment. It has one implicit CC3M→ImageNet zero-shot evaluation and one cross-domain *defense* experiment (SBU). If you need a cross-dataset attack-transfer table, this paper does not provide it.

## 4.3 BadCLIP++: CC3M → five downstream datasets and two retrieval datasets

**Attack/poison dataset.** CC3M, 500K pairs, 1,500 poisoned pairs — in every experiment. The paper never poisons CIFAR-10, COCO, SBU, or Pet.

**Evaluation datasets and what each is for.**
- **Zero-shot classification:** ImageNet-1K, ImageNet-Sketch, ImageNet-V2, ImageNet-A, ImageNet-R. Same 1000-class label space, different domains. This is **cross-domain** generalization, not cross-dataset in the label-space sense.
- **Linear probe:** ImageNet-1K, CIFAR-100, SVHN, CIFAR-10, Oxford-IIIT Pet. Different datasets and different label spaces. This is the real **cross-dataset** test.
- **Retrieval:** COCO and SBU. Different datasets and a different task. The defense is fine-tuned on COCO or SBU; the attack is still CC3M.
- **Cross-model:** CLIP ViT-B/32, ALBEF, FLAVA, UniCL. This is **cross-architecture**, not cross-dataset.
- **Physical-world and watermarking:** additional robustness/application tests, not dataset transfer.

**Is there a poison-A / evaluate-B experiment?**
- Yes, at the evaluation level: poison CC3M, then test the frozen features on five downstream datasets and two retrieval datasets. This is the broadest cross-dataset evaluation in the five-paper set.
- It is **one-directional**: CC3M is always A. The paper never poisons CIFAR-10 and evaluates on CIFAR-100/Pet, never poisons COCO and evaluates on SBU.
- The linear probe trains a new classifier on each target dataset. So the protocol is "poison A → freeze features → train a clean linear head on B → measure ASR on B". It is not "apply the CC3M classifier zero-shot to B".
- The proxy metrics are the tell: CIFAR-100 and Pet do not contain "banana", so the paper reports **ASR-Proxy**; SVHN has no target class, so it reports **MCR/D-ASR**. This is a deliberate design for cross-dataset evaluation.
- The transfer is real but not uniform: ASR on ImageNet-1K is 87.43%, but CIFAR-10 drops to 47.80%; CIFAR-100 ASR-Proxy is 86.63%, SVHN D-ASR is 76.85%, and Pet ASR-Proxy is 72.91%. This is still the strongest cross-dataset result in the set, but dataset distance clearly matters.

**What do they try to prove?**
- That the backdoor is a **semantic/feature-level association**, not a CC3M-specific shortcut: it survives task changes (zero-shot → linear probe → retrieval), dataset changes (CIFAR/SVHN/Pet/COCO/SBU), domain shifts (Sketch/V2/A/R), and model changes (RN50 → ViT-B/32/ALBEF/FLAVA/UniCL).
- That the attack still has a measurable effect when the target class is absent, via semantic proxies and dominant misclassification.
- That it survives CleanCLIP fine-tuning on the evaluation domain itself (COCO or SBU) — a different domain from the CC3M poisoning data — and still works on retrieval (Table 3).
- That the attack is not merely a zero-shot prompt artifact: the linear probe results show a feature-level backdoor.

**Verdict.** BadCLIP++ **does** experiment cross-dataset generalization, more than any other paper in the set. But it is not a symmetric A↔B transfer study; it is "poison CC3M, evaluate on many B's".

## 4.4 Direct answers

1. **Do the BadCLIP papers validate cross-dataset generalization?**
   - BadCLIP-Dual: only implicitly, through the standard CC3M→ImageNet zero-shot benchmark. No dedicated cross-dataset experiment.
   - BadCLIP++: yes, explicitly, through five linear-probe datasets, two retrieval datasets, and five zero-shot domains.
2. **Do they poison on Dataset A and evaluate on Dataset B?**
   - Both poison on CC3M. BadCLIP-Dual evaluates on ImageNet. BadCLIP++ evaluates on ImageNet + CIFAR-100 + SVHN + CIFAR-10 + Pet + COCO + SBU + Sketch/V2/A/R.
   - Neither poisons on a non-CC3M dataset. There is no "poison CIFAR-10, evaluate CIFAR-100" experiment.
3. **What do they try to prove with the other-dataset evaluation?**
   - BadCLIP-Dual: standard zero-shot utility/attack performance on ImageNet, plus robustness to cross-domain defense fine-tuning on SBU. SBU is not an attack-evaluation dataset.
   - BadCLIP++: semantic/feature-level transfer across tasks, datasets, domains, and models; persistence under fine-tuning on COCO/SBU, which are different domains from the CC3M poisoning data; and effectiveness when the target class is absent.
4. **Do the bit-flip papers experiment this at all?**
   - No. ProFlip, TrojViT, and Flip-S attack and evaluate on the same dataset (CIFAR-10 or ImageNet) and the same model. They test multiple models/quantization levels, but each is attacked separately. See the companion bit-flip file, Section 5.

## 4.5 What this means for your thesis

- If you want to claim **cross-dataset generalization**, BadCLIP++ is the template: poison on A, freeze, evaluate on multiple B's, use proxy metrics when the target class is absent, and report both utility and ASR.
- BadCLIP-Dual is **not** a template for cross-dataset evaluation; it is a template for cross-domain **defense** evaluation.
- Neither paper gives you a **bit-flip** A→B protocol. The bit-flip papers do not do it either. A controlled "flip on A, evaluate on B" experiment would be a genuine contribution of your thesis, but you must define what transfers: the trigger, the target class, the model, and the bit locations.

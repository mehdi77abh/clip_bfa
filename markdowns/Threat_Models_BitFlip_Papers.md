# Threat Models of Five Bit-Flip Attack Papers

**Scope:** TBT, T-BFA, ProFlip, Flip-S, TrojViT only.

## Short answer

**All five assume the bit-flip attack happens after training, on the deployed/inference model - not during training.** The attacker corrupts model weights stored in DRAM, and the corrupted model is then used for inference. They do **not** assume that bits are flipped as part of the forward-pass computation itself, nor that bits must be flipped per input; the corruption is a persistent modification of the deployed model's weights.

Four of the five (TBT, ProFlip, Flip-S, TrojViT) additionally assume the attacker can add a trigger to inference inputs. **T-BFA explicitly does not allow input manipulation** and has no trigger; it is a targeted class-to-class weight attack, not a Trojan/backdoor.

The one nuance is **TrojViT**, which lists two scenarios: (1) an untrusted service provider flips weights in DRAM during inference, and (2) a malicious model developer uploads an already-poisoned ViT. Scenario (1) is the inference-time bit-flip threat; scenario (2) is a training-time/supply-chain threat.

## Bit-flip timing: "after deployment" vs. "inference time"

These papers use the two phrases loosely, but they are describing the same broad window. It helps to separate three things:

1. **Insertion time** - when the attacker flips the weight bits.
2. **Activation time** - when the corrupted model produces the malicious behavior.
3. **Input control** - whether the attacker also adds a trigger to the input.

The model lifecycle looks like this:

```text
Training --> Post-training / supply chain --> Deployment --> Inference queries
                  |                              |                 |
                  |                              |                 +-- trigger added
                  |                              |                     (TBT, ProFlip, Flip-S, TrojViT)
                  |                              +-- bit flips here (all five)
                  |
                  +-- TrojViT scenario 2: poisoned model uploaded
```

- **"After model deployment"** is a *temporal* statement: the model has already been trained and installed at the victim. The attacker can flip the weights in DRAM at that point. This may be before the first inference query or while the model is already serving.
- **"Inference time"** is a *phase* statement: the model is in the inference/serving stage, as opposed to training or the supply chain. It emphasizes that defenses applied during training or before deployment cannot catch the attack.

In these five papers, both phrases point to the same window: **post-training, on the deployed model**. "After deployment" emphasizes that training is over; "inference time" emphasizes that the attack bypasses training-time defenses. Neither phrase means that the attacker must flip a bit in the middle of one forward pass. The bit flips are **persistent**: they change the stored weights once, and every later inference uses the corrupted model. This is why TBT and ProFlip can do the bit search **offline** and then apply the physical flip once.

For the trigger-based papers, insertion and activation are separate:

- **Insertion:** bit flips in DRAM after deployment.
- **Activation:** the trigger is added to an input at inference, causing the already-corrupted model to output the target class.

For T-BFA there is no activation trigger; the corrupted weights directly change the decision boundary for the source class, and the effect is measured on post-attack inference.

| Paper | Insertion (bit flips) | Activation / effect | Wording in the paper |
|---|---|---|---|
| **TBT** | After deployment, at runtime, on the deployed inference model | Trigger added at inference | "at run-time when the DNN model is deployed to the inference computing platform"; "after the model has passed through the security checks of Trojan detection" |
| **T-BFA** | After deployment, on a DNN running in a real computer | No trigger; source-class inputs are misclassified at inference | "a DNN running in a real computer"; "the inference accuracy of the post-attack model" |
| **ProFlip** | After model deployment | Trigger added at inference | "After model deployment, the adversary can insert the Trojan by flipping the critical bits"; "runtime threat to DNNs after model deployment" |
| **Flip-S** | At inference time (post-deployment) | Trigger added at inference | "BFAs occur at inference time, bypassing traditional defenses applied during training or in the supply chain" |
| **TrojViT** | During inference (RowHammer scenario) | Trigger added at inference; alternative training-time poisoned model | "modify the ViT weights stored in DRAM by RowHammer during inferences"; "inserts a Trojan during inference" |

**What none of them assumes:**

- Bit flips during the training loop (TrojViT scenario 2 is poisoned training, not bit flips).
- A bit flip synchronized with each input or each forward pass.
- Retraining or access to the training pipeline.
- That the attack is only an input perturbation: the model weights themselves are corrupted.

A simple analogy: **deployment** is installing a program on the victim's computer; **inference** is running that program on inputs. These attacks modify the installed program's memory after installation. They do not modify the program while it is being developed (training), and they do not need to modify it separately for every input.

## Comparison table

| Paper | Attack objective | Attacker knows / has | Not assumed | When bits are flipped | Trigger at inference? |
|---|---|---|---|---|---|
| **TBT** (CVPR 2020) | Insert a targeted Trojan: clean inputs classified normally; any input with the attacker's trigger classified as the target class | White-box: architecture, all model parameters, weight quantization/encoding; a small batch of test data; ability to locate and flip weight bits in DRAM (RowHammer) | Original training data, training method, hyperparameters, training pipeline | **After deployment / at runtime**, on the deployed inference model; attack can be performed after Trojan-detection checks | **Yes** - attacker-chosen trigger stamped onto the input |
| **T-BFA** (IEEE TPAMI 2022) | Targeted adversarial weight attack: force inputs from a source class (or N classes) into an attacker-chosen target class while keeping other classes' accuracy; no trigger | White-box: architecture, weights, gradients; a mini-batch of test data; ability to flip bits in DRAM, running as an unprivileged user-space process | Training configurations, complete train/test datasets; **input manipulation is not allowed** | **Post-deployment**, on a DNN running in a real computer; the post-attack model is evaluated at inference | **No** - no trigger, no input control |
| **ProFlip** (ICCV 2021) | Insert a targeted Trojan via progressive bit flips: triggered inputs go to the target class; clean inputs behave normally | White-box: architecture, weights, **memory allocation of model parameters**, a small set of clean data; precise bit flips (RowHammer or laser) | Training data, training pipeline | **After model deployment**; described as a runtime threat after deployment | **Yes** - pre-defined physical trigger added during inference |
| **Flip-S** (CVPR 2025) | Targeted Trojan on quantized ViTs by flipping **scale-factor** bits: triggered inputs go to the target class; clean inputs behave normally | White-box: architecture, weights, quantization method; a small set of test data; ability to make precise bit flips at desired locations; flips kept at least 4 KB apart | Training data, training pipeline | **At inference time** (explicitly stated); after deployment | **Yes** - trigger added to the input |
| **TrojViT** (2023) | Insert a ViT backdoor with a few weight bit flips: triggered inputs go to the target class; clean inputs behave normally | Architecture, parameters, patch size; randomly sampled test data; memory allocation of parameters; RowHammer. Alternative scenario: malicious model developer with training capability | Original training data or "meaningful" test data (primary RowHammer scenario) | **During inference** for the RowHammer scenario (explicitly stated); the malicious-developer scenario is training-time/supply-chain | **Yes** - patch-wise trigger |

## Evidence from each paper

### 1. TBT - *Targeted Neural Network Attack with Bit Trojan*

- **Attack type:** targeted neural Trojan inserted by flipping a small number of weight bits in DRAM.
- **Threat model (Sec. 2, "Threat Model definition"):** white-box. The attacker owns complete knowledge of the target DNN, including model parameters and network structure, plus the weight quantization and encoding scheme. The attacker does **not** need the original training data, the training method, or training hyperparameters. A small sample test batch is used to compute gradients and search for vulnerable bits.
- **Inference assumption:** **Yes, inference-time/post-deployment.** The paper states the attack is performed "on the deployed DNN inference model by flipping ... bits of weight parameters stored in computer main memory" and can "inject neural Trojan at run-time when the DNN model is deployed to the inference computing platform." It also notes the attack can be implemented "after the model has passed through the security checks of Trojan detection."
- **Behavior:** clean inputs retain normal accuracy; inputs containing the attacker's trigger are forced to the target class. The attacker activates the Trojan whenever desired.

### 2. T-BFA - *Targeted Bit-Flip Adversarial Weight Attack*

- **Attack type:** targeted **adversarial weight attack**, not a trigger-based Trojan. It flips a few weight bits so that a chosen source class (or several classes) is misclassified into a target class, while other classes remain accurate. Three variants: N-to-1, 1-to-1, and 1-to-1 stealthy.
- **Threat model (Sec. 2.2 and Table 1):** white-box, same as prior BFA work. The attacker has access to the DNN architecture and model parameters, gradients, and a mini-batch of test data. The attacker does **not** have training configurations or the complete train/test datasets. The attacker can only flip bits in memory (0 to 1 or 1 to 0); **no manipulation of input data is allowed.**
- **Inference assumption:** **Yes, post-deployment/inference.** The physical attack is demonstrated on "a DNN running in a real computer" using RowHammer on DRAM. The attack is evaluated by the inference accuracy of the post-attack model. There is no training-time access and no trigger; the corrupted weights persist and affect subsequent inference.
- **Key distinction:** because there is no trigger and no input control, this is a targeted model corruption attack rather than a backdoor/Trojan insertion attack.

### 3. ProFlip - *Targeted Trojan Attack with Progressive Bit Flips*

- **Attack type:** targeted Trojan insertion by progressively identifying and flipping a small set of critical weight bits. Trigger generation and Trojan insertion are separate stages.
- **Threat model (Sec. 2, "Threat Model"):** the adversary knows the victim DNN's architecture and weights, and also knows the **memory allocation of model parameters** (needed for precise bit flips). The attacker has a small set of clean data samples. The attacker does **not** need training data or access to the training pipeline. The trigger is added to inputs during inference.
- **Inference assumption:** **Yes, explicitly post-deployment.** "After model deployment, the adversary can insert the Trojan by flipping the critical bits ... using bit flip techniques such as Row Hammer or laser beams." The paper also describes this as "a strong runtime threat to DNNs after model deployment."
- **Behavior:** triggered inputs are classified as the target class; clean inputs retain normal accuracy.

### 4. Flip-S - *Your Scale Factors are My Weapon: Targeted Bit-Flip Attacks on Vision Transformers via Scale Factor Manipulation*

- **Attack type:** targeted bit-flip attack on **quantized ViTs**, flipping bits in **scale factors** rather than only in weight mantissas. A single scale-factor change affects a batch of dequantized weights, reducing the number of flips needed. The attack maintains at least 4 KB separation between flipped bits to satisfy RowHammer constraints.
- **Threat model (Sec. 3, "Threat model"):** the adversary targets quantized models and knows the weight quantization method. The adversary knows the architecture and weights and can implement precise bit flips at desired locations. The adversary has a small set of test data, which is easy to collect because the target task is known. The adversary does **not** need training data or access to the training pipeline.
- **Inference assumption:** **Yes, explicitly inference-time.** The defense discussion states: "BFAs occur at inference time, bypassing traditional defenses applied during training or in the supply chain." The attack is activated at the attacker's discretion.
- **Behavior:** triggered inputs are misclassified as the target class; clean inputs retain normal accuracy.

### 5. TrojViT - *Trojan Insertion in Vision Transformers*

- **Attack type:** ViT-specific backdoor/Trojan inserted by flipping a small number of critical weight bits in DRAM. It uses patch salience ranking, an attention-target loss, and parameter distillation to reduce the number of modified bits.
- **Threat model (Sec. 2.3, "Our Threat Model"):** two scenarios:
  1. **Untrusted service provider** running ViTs in DRAM injects Trojans with RowHammer-based bit flips. The attacker needs access to the memory allocation of model parameters.
  2. **Malicious model developer** trains a poisoned ViT and uploads it to a model market.
  In both cases the attacker has access to the ViT architecture, parameters, and patch size. The primary RowHammer attack does **not** require original training data or meaningful test data; randomly sampled test data is sufficient.
- **Inference assumption:** **Yes for the primary RowHammer scenario.** The paper states the attacker "can modify the ViT weights stored in DRAM by RowHammer during inferences," and that "TrojViT inserts a Trojan during inference." The malicious-developer scenario is a training-time/supply-chain alternative, not a bit-flip-at-inference scenario.
- **Behavior:** clean inputs retain normal accuracy; inputs with the patch-wise trigger are classified as the target class. Representative result: 345 bit flips on a ViT for ImageNet, with 99.64% of test images classified to the target class.

## Bottom line

| Question | Answer |
|---|---|
| Do they assume bit flips during training? | **No** for TBT, T-BFA, ProFlip, Flip-S. **TrojViT** has a secondary training-time/supply-chain scenario, but its primary RowHammer attack is inference-time. |
| Do they assume bit flips after training / at deployment? | **Yes, all five.** The target is an already-trained, deployed model whose weights sit in DRAM. |
| Do they assume bit flips during the forward pass / per input? | **No.** The flips are a persistent corruption of model weights; inference then runs on the corrupted model. |
| Do they require input control? | **Yes** for TBT, ProFlip, Flip-S, TrojViT (trigger at inference). **No** for T-BFA. |
| Are they all Trojan/backdoor attacks? | **No.** T-BFA is a targeted adversarial weight attack with no trigger. The other four are trigger-based Trojan/backdoor attacks. |
| Do they need training data? | **No.** TBT, ProFlip, Flip-S explicitly avoid it; T-BFA uses a test mini-batch; TrojViT uses randomly sampled test data for the RowHammer scenario. |

## Practical takeaway for a CLIP/bit-flip threat model

If you position your work relative to these papers:

- You can classify all five as **post-deployment, inference-stage weight bit-flip attacks**, which is the same broad threat stage as an attack on a deployed CLIP model.
- The key differentiators are: **trigger vs. no trigger** (T-BFA vs. the rest), **CNN vs. ViT** (TBT/ProFlip/T-BFA are CNN-oriented; Flip-S/TrojViT target ViTs), **weight mantissa vs. scale factor** (Flip-S), and **single-modality vs. multimodal** (none of these five targets CLIP).
- TrojViT is the only one that explicitly includes a **training-time/supply-chain** path alongside the inference-time RowHammer path; be careful not to describe it as purely inference-time without that caveat.

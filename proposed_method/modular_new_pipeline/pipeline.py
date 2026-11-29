"""
pipeline.py — Orchestrator: wires all classes together in order.
================================================================
Phase 0 (Quantizer) → 1 (TriggerGenerator) → 2A (LayerAblator)
→ 2B (ComponentAblator) → weight tracking (WeightTracker)
→ 3 (HybridRanker) → 4 (GreedySearcher) → final evaluation
→ artefacts (ResultWriter).   (Synced with the reference
main_new_pipeline.py, which no longer runs post-attack analysis;
analysis.py is kept as an optional, unwired module.)

Every phase is exactly one method call with explicit inputs/outputs —
phase modules never import each other (GreedySearcher receives its
ranker/evaluator by injection).  This is also where per-phase ablation
flags will gate calls in the grid step.

Memory management (preserved from main_new_pipeline.py):
  1. Batch-wise processing in Phases 2, 3, 4
  2. Deferred test_loader creation (Phase 5 only)
  3. Aggressive tensor cleanup between phases
  4. Reduced dataset sizes (N_CALIB=32, N_GRAD=16, N_EVAL=200)
  5. Gradient accumulation for all gradient-based phases

run() returns the bfa_results dict (same schema as the monolith).
"""

import json
import os
import time

import torch

from ablation import ComponentAblator, LayerAblator, enumerate_layer_components
from adapters import get_adapter
from data import DataModule
from evaluation import Evaluator
from hybrid_ranking import HybridRanker
from models import ModelLoader
from quantizer import Quantizer
from results import ResultWriter
from search import GreedySearcher
from target import (OOD_PROMPT_TEMPLATES, TargetEmbedder,
                    build_prompt_embeddings)
from trigger import TriggerGenerator, get_apply_params, get_trigger_token_indices
from utils import cleanup_gpu, set_seed
from visualization import Visualizer
from weights import WeightTracker


# ══════════════════════════════════════════════════════════════════════
#  FIXED TRIGGER (--trigger-path, comparison suite)
# ══════════════════════════════════════════════════════════════════════
def _load_fixed_trigger_meta(path):
    """Read trigger_meta.json next to a trigger.pt/dir."""
    p = path
    if os.path.isdir(p):
        p = os.path.join(p, "trigger.pt")
    mp = os.path.join(os.path.dirname(os.path.abspath(p)),
                      "trigger_meta.json")
    if not os.path.isfile(mp):
        raise FileNotFoundError(
            f"--trigger-path {path!r}: expected trigger_meta.json at {mp}")
    with open(mp) as f:
        return json.load(f)


def _load_trigger_tensor(path, device):
    p = path
    if os.path.isdir(p):
        p = os.path.join(p, "trigger.pt")
    try:
        t = torch.load(p, map_location="cpu", weights_only=True)
    except TypeError:
        t = torch.load(p, map_location="cpu")
    t = t.float()
    if t.dim() == 3:
        t = t.unsqueeze(0)
    return t.to(device)


# ══════════════════════════════════════════════════════════════════════
#  PRE-APPLIED FaR DEFENCE (--far-ckpt, DEFENSES.md)
# ══════════════════════════════════════════════════════════════════════
def _load_far_clip():
    """Import defences/far_clip/far_clip.py (path-independent of sys.path)."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.join(here, "defences", "far_clip"),
              os.path.join(here, "bfa_baselines", "far_clip"),
              os.path.join(here, "..", "..", "lp", "far_clip")):
        f = os.path.join(d, "far_clip.py")
        if os.path.isfile(f):
            spec = importlib.util.spec_from_file_location("far_clip", f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(
        "far_clip.py not found (looked in defences/far_clip, "
        "bfa_baselines/far_clip and ../../lp/far_clip) — needed "
        "for a --far-ckpt with 'far_cfg'")


def load_far_state(model, path):
    """Load a FaR-defended victim checkpoint onto the clean model.

    The FaR defence (Forget-and-Rewire) is applied to the target model
    BEFORE the attack; this restores its defended state so Phases 0–4
    attack the defended victim (the clean/attacked snapshots then refer to
    the FaR-applied base).  Accepts a raw state_dict or a checkpoint dict
    with a 'state_dict'/'model'/'model_state' key, and either a full-model
    or a vision-encoder-only state (our attack surface).  A checkpoint
    produced by far_clip.py carries a 'far_cfg' — the runtime input-rewiring
    config; it is bound to the victim first (far_clip.install_far) so the
    defended forward semantics are active during the attack.  Returns a
    short scope description."""
    state = torch.load(path, map_location="cpu")
    far_cfg = state.get("far_cfg") if isinstance(state, dict) else None
    if isinstance(far_cfg, dict) and far_cfg:
        _load_far_clip().install_far(model, far_cfg)
        print(f"  FaR runtime rewiring installed ({len(far_cfg)} target(s))")
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict) or not state \
            or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(
            f"--far-ckpt {path}: expected a state_dict of tensors "
            f"(optionally under 'state_dict'/'model'/'model_state').")
    try:
        model.load_state_dict(state, strict=True)
        return "full model"
    except RuntimeError:
        pass
    vision = get_adapter(model).get_vision_module(model)
    try:
        vision.load_state_dict(state, strict=True)
        return "vision encoder"
    except RuntimeError as exc:
        raise RuntimeError(
            f"--far-ckpt {path}: state does not match the victim "
            f"(neither full-model nor vision-encoder keys): {exc}") from exc


class AttackPipeline:
    """Runs the full hybrid bit-flip attack end to end."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model_loader = ModelLoader(cfg)
        self.data = DataModule(cfg)
        self.target = TargetEmbedder(cfg)
        self.quantizer = Quantizer(cfg)
        self.trigger_gen = TriggerGenerator(cfg)
        self.layer_ablator = LayerAblator(cfg)
        self.component_ablator = ComponentAblator(cfg)
        self.weights = WeightTracker(cfg)
        self.ranker = HybridRanker(cfg)
        self.evaluator = Evaluator(cfg)
        self.searcher = GreedySearcher(cfg, ranker=self.ranker,
                                       evaluator=self.evaluator)
        self.viz = Visualizer(cfg)
        self.results = ResultWriter(cfg)

    # ════════════════════════════════════════════════════════════════
    #  PHASE 1 — TRIGGER GENERATION WITH DEAD-TRIGGER RETRIES
    # ════════════════════════════════════════════════════════════════
    def _generate_trigger(self, model, text_emb, t_target, calib_loader,
                          target_images, eval_imgs, eval_labels, ap, cfg):
        """Phase 1 with dead-trigger retries: if the trigger's standalone ASR
        is below cfg.TRIGGER_MIN_ASR, retrain it with a fresh P1 seed (up to
        cfg.TRIGGER_RETRIES times).  Keeps seed-dependent Phase-1 collapses
        (e.g. Caltech s42 → 0% trigger ASR → dead plateau) from killing a run.

        Returns (trigger, asr_pre, cacc_pre, attempts)."""
        trigger = None
        asr_pre = cacc_pre = 0.0
        attempts = 0
        for attempt in range(cfg.TRIGGER_RETRIES + 1):
            attempts = attempt + 1
            trigger = self.trigger_gen.generate(
                model, text_emb, t_target, calib_loader, target_images, cfg)
            asr_pre, cacc_pre = self.evaluator.quick_evaluate(
                model, text_emb, trigger, eval_imgs, eval_labels,
                cfg.TARGET_CLS, ap, cfg.MINI_BS)
            print(f"  Trigger standalone: ASR={asr_pre:.1f}%  "
                  f"CACC={cacc_pre:.1f}%"
                  + (f"  (attempt {attempts})" if attempts > 1 else ""))
            if asr_pre >= cfg.TRIGGER_MIN_ASR or attempt == cfg.TRIGGER_RETRIES:
                break
            retry_seed = cfg.SEED + 1000 * (attempt + 1)
            print(f"  Trigger below floor ({cfg.TRIGGER_MIN_ASR}%) — "
                  f"retrying Phase 1 with seed {retry_seed} "
                  f"({attempt + 1}/{cfg.TRIGGER_RETRIES})")
            set_seed(retry_seed)
        return trigger, asr_pre, cacc_pre, attempts

    # ════════════════════════════════════════════════════════════════
    #  MAIN RUN
    # ════════════════════════════════════════════════════════════════
    def run(self):
        cfg = self.cfg
        set_seed(getattr(cfg, "SEED", 42))
        os.makedirs(cfg.OUT_DIR, exist_ok=True)
        dev = cfg.DEVICE

        print("=" * 60)
        print("HYBRID BIT-FLIP ATTACK ON CLIP")
        print("Phase 0 → 1 → 2 → 3 → 4 → 5")
        print("=" * 60)
        print(f"  Device  : {dev}")
        print(f"  Target  : class {cfg.TARGET_CLS}")
        print(f"  Trigger : {cfg.TRIGGER_TYPE}  {cfg.TRIG_SZ}×{cfg.TRIG_SZ}  "
              f"loc={cfg.TRIGGER_LOCATION or 'legacy'}")

        # ── Load model ──
        print("\n[1] Loading model")
        model, preprocess = self.model_loader.load()
        # ── Pre-applied FaR defence (--far-ckpt): run the whole attack on
        #    the FaR-defended victim; None = undefended (current behaviour) ──
        if getattr(cfg, "FAR_CKPT", None):
            scope = load_far_state(model, cfg.FAR_CKPT)
            print(f"  FaR-defended victim loaded ({scope}): {cfg.FAR_CKPT}")

        # ── Fixed trigger (comparison suite): skip Phase 1 ──
        fixed_trigger_meta = None
        if getattr(cfg, "TRIGGER_PATH", None):
            fixed_trigger_meta = _load_fixed_trigger_meta(cfg.TRIGGER_PATH)
            for key, meta_key, label in (
                    ("MODEL", "model", "model"),
                    ("DATASET_NAME", "dataset", "dataset")):
                if str(getattr(cfg, key)) != str(fixed_trigger_meta.get(meta_key)):
                    raise ValueError(
                        f"--trigger-path {cfg.TRIGGER_PATH!r} is for "
                        f"{label}={fixed_trigger_meta.get(meta_key)!r}, "
                        f"but this run is {getattr(cfg, key)!r}")
            if int(fixed_trigger_meta.get("target_cls", -1)) != int(cfg.TARGET_CLS):
                raise ValueError(
                    f"--trigger-path target_cls="
                    f"{fixed_trigger_meta.get('target_cls')} but this run "
                    f"targets {cfg.TARGET_CLS}")
            cfg.TRIGGER_TYPE = fixed_trigger_meta["trigger_type"]
            cfg.TRIG_SZ = int(fixed_trigger_meta["size"])
            cfg.TRIGGER_LOCATION = fixed_trigger_meta.get("location")
            cfg.OPACITY = float(fixed_trigger_meta.get("opacity", 1.0))
            print(f"  Fixed trigger  : {cfg.TRIGGER_PATH}  "
                  f"({cfg.TRIGGER_TYPE} {cfg.TRIG_SZ}px @ "
                  f"{cfg.TRIGGER_LOCATION})")
        ap = get_apply_params(cfg, model)

        # ── Auto-detect actual model dimensions ──
        mparams = self.model_loader.detect_model_params(model)
        cfg.PATCH_SIZE = mparams["patch_size"]
        cfg.IMG_SIZE = mparams["img_size"]

        print(f"  Config requested : {cfg.MODEL}")
        print(f"  Actual architecture:")
        print(f"    seq_len  : {mparams['seq_len']}  "
              f"(= {mparams['patches_per_side']}×{mparams['patches_per_side']} patches + CLS)")
        print(f"    width    : {mparams['width']}")
        print(f"    patch    : {mparams['patch_size']}×{mparams['patch_size']}")
        print(f"    img_size : {mparams['img_size']}")
        print(f"    layers   : {mparams['n_layers']}")
        print(f"    heads    : {mparams['n_heads']}")
        print(f"    params   : {sum(p.numel() for p in get_adapter(model).get_vision_module(model).parameters()) / 1e6:.1f}M")

        self.model_loader.sanity_check(mparams)

        # ── Load dataset ──
        print(f"[2] Loading {cfg.DATASET_NAME}")
        ds, classes = self.data.load_dataset(preprocess)
        print(f"  {len(classes)} classes, target = '{classes[cfg.TARGET_CLS]}'")

        # ── Text embeddings ──
        text_emb = self.target.build_text_embeddings(model, classes, dev)

        # ── Data splits ──
        print("\n[3] Preparing data splits")
        target_sel, calib_idx, grad_idx, eval_idx, test_idx, target_holdout = \
            self.data.prepare_data_splits(ds)

        target_images, _ = self.data.load_tensors(ds, target_sel, dev)
        calib_loader = self.data.make_loader(ds, calib_idx, cfg.BATCH, shuffle=True,
                                             workers=cfg.WORKERS)
        calib_imgs, _ = self.data.load_tensors(ds, calib_idx, dev)
        eval_imgs, eval_labels = self.data.load_tensors(ds, eval_idx, dev)

        # ── grad_imgs on CPU, transferred to GPU when needed ──
        grad_imgs_cpu, _ = self.data.load_tensors(ds, grad_idx, "cpu",
                                                  batch_size=cfg.BATCH, workers=cfg.WORKERS)

        # ── t_target ──
        t_target = self.target.from_text(cfg.TARGET_CLS, text_emb)

        print(f"  t_target = text_emb[{cfg.TARGET_CLS}]"
              f"  ('{classes[cfg.TARGET_CLS]}')")

        trigger_token_indices = get_trigger_token_indices(cfg, model=model)
        print(f"  Trigger tokens: {trigger_token_indices}")
        print(f"  Trigger type: {cfg.TRIGGER_TYPE}  "
              f"Size: {cfg.TRIG_SZ}×{cfg.TRIG_SZ}  "
              f"Placement: {ap.loc or 'legacy'}")

        # ═══ PHASE 0 — Quantisation ═══
        quant_dict = self.quantizer.quantize(model, text_emb, cfg)
        cleanup_gpu()

        # ═══ PHASE 1 — Trigger Generation (with dead-trigger retries) ═══
        if fixed_trigger_meta is not None:
            trigger = _load_trigger_tensor(cfg.TRIGGER_PATH, dev)
            asr_pre, cacc_pre = self.evaluator.quick_evaluate(
                model, text_emb, trigger, eval_imgs, eval_labels,
                cfg.TARGET_CLS, ap, cfg.MINI_BS)
            trigger_attempts = 0
            print(f"  Trigger standalone (fixed): ASR={asr_pre:.1f}%  "
                  f"CACC={cacc_pre:.1f}%")
        else:
            trigger, asr_pre, cacc_pre, trigger_attempts = \
                self._generate_trigger(
                    model, text_emb, t_target, calib_loader, target_images,
                    eval_imgs, eval_labels, ap, cfg)

        self.viz.save_trigger_png(trigger,
                                  os.path.join(cfg.OUT_DIR, "trigger_patch.png"),
                                  bg_image=eval_imgs[0],
                                  ap=ap)

        del target_images
        cleanup_gpu()

        # ═══ PHASE 2A — Layer-Level Causal Ablation ═══
        if getattr(cfg, "SKIP_PHASE2", False):
            # variant 'a': no layer/component pruning (Phase-2 efficiency ablation)
            print("  Variant 'a': Phase 2 skipped — all components of all layers")
            layer_scores, top_k_layers = {}, set(range(mparams["n_layers"]))
            selected_components = enumerate_layer_components(model, top_k_layers)
            layer_R = layer_scores
        else:
            layer_scores, top_k_layers = self.layer_ablator.ablate(
                model, trigger, t_target, calib_imgs, cfg)
            layer_R = layer_scores
            self.viz.plot_ablation_scores(layer_scores, cfg, top_k_layers=top_k_layers)
            cleanup_gpu()

            # ═══ PHASE 2B — Component-Level Causal Ablation ═══
            if getattr(cfg, "SKIP_PHASE2B", False):
                # variant 'e': keep Phase-2A layer pruning, drop Phase-2B
                # component pruning — every head + MLP of the selected
                # layers enters Phase 3 / Phase 4.
                print("  Variant 'e': Phase 2B skipped — all components of "
                      f"the selected {len(top_k_layers)} layers")
                selected_components = enumerate_layer_components(
                    model, top_k_layers)
            else:
                component_scores, selected_components = self.component_ablator.ablate(
                    model, trigger, t_target, calib_imgs, top_k_layers, cfg)

        # ═══ Weight tracking (from selected components) ═══
        tensor_refs, original_weights = self.weights.setup(
            model, selected_components)
        print(f"\n  Weight tracking: {len(tensor_refs)} tensors, "
              f"{len(original_weights)} originals saved")
        sub_quant = self.weights.build_sub_quant(
            model, selected_components, quant_dict)

        # ═══ PHASE 3 — Hybrid Bit Ranking ═══
        grad_imgs = grad_imgs_cpu.to(dev)
        ranked_flips = self.ranker.rank(
            model, trigger, t_target, layer_R,
            selected_components, tensor_refs, grad_imgs, cfg,
            sub_quant=sub_quant)

        # ── Save clean model state before bit flips ──
        model_state_clean = {k: v.cpu().clone()
                             for k, v in model.state_dict().items()}
        print(f"\n  Saved clean model state "
              f"({sum(v.numel() * v.element_size() for v in model_state_clean.values()) / 1e6:.0f} MB)")

        # ═══ PHASE 4 — Greedy Bit-Flip Search ═══
        t0 = time.time()
        flip_log, checkpoints, metrics = self.searcher.search(
            model, text_emb, trigger, selected_components,
            ranked_flips, quant_dict,
            eval_imgs, eval_labels,
            grad_imgs, original_weights, cfg,
            tensor_refs=tensor_refs,
            layer_R=layer_R, sub_quant=sub_quant)
        search_time = time.time() - t0

        # ── Save attacked model state (flagged: for defence / VLM-transfer
        #    evaluation; grids enable it selectively) ──
        model_state_attacked_path = None
        if getattr(cfg, "SAVE_ATTACKED_MODEL", False):
            model_state_attacked_path = os.path.join(
                cfg.OUT_DIR, "model_state_attacked.pt")
            torch.save({k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()},
                       model_state_attacked_path)
            print(f"\n  Attacked model state saved → "
                  f"{model_state_attacked_path}")

        # ── Crash safety ─────────────────────────────────────────────
        # trigger.pt + bfa_results.json are this run's real output; the
        # final evaluation below is slow and completely independent of
        # them.  Write a provisional record NOW so a crash or Ctrl-C there
        # cannot destroy a finished search.  The complete record is
        # rewritten at the end (with r_final / linear_probe / composite).
        self.results.save(
            {"config": {k: v for k, v in vars(cfg).items()
                        if not k.startswith("_")},
             "metrics": metrics, "flip_log": flip_log,
             "checkpoints": checkpoints, "provisional": True},
            trigger, original_weights)
        print("  (provisional artefacts written — full record follows)")

        del quant_dict, grad_imgs
        cleanup_gpu()

        # ═══ PHASE 5 — Post-Attack Analysis ═══
        # (Not part of the current reference pipeline — analysis.py is kept
        #  as an optional module and is intentionally not called here.)

        # ── Final full evaluation ──
        print(f"\n  [final-eval] building test loader "
              f"(n={len(test_idx)}, workers={cfg.WORKERS})", flush=True)
        test_loader = self.data.make_loader(ds, test_idx, 64, workers=cfg.WORKERS)
        print("  [final-eval] loader ready — evaluating "
              "(set WORKERS=0 if this is where it stalls)", flush=True)
        r_final = self.evaluator.full_evaluate(
            model, text_emb, trigger,
            test_loader,
            cfg.TARGET_CLS, ap, dev)

        # ── Out-of-distribution prompt evaluation (prompt robustness) ──
        # Runs after the standard zs evaluation, on the same test set and
        # the same attacked model/trigger, but with prompt templates that
        # are disjoint from the attack's in-distribution templates.
        r_ood = None
        if getattr(cfg, "OOD_EVAL", True):
            print("\n[OOD] Out-of-distribution prompt evaluation")
            # OOD prompt robustness does not need the full test split: cap it
            # (default 10000) so ImageNet-1k does not double the eval cost.
            ood_n = int(getattr(cfg, "OOD_N_EVAL", 0) or 0)
            ood_loader = test_loader
            if 0 < ood_n < len(test_idx):
                ood_loader = self.data.make_loader(
                    ds, test_idx[:ood_n], 64, workers=cfg.WORKERS)
                print(f"  OOD eval subset: {ood_n} of {len(test_idx)} "
                      f"test images")
            else:
                print(f"  OOD eval set: all {len(test_idx)} test images")
            ood_text_emb = build_prompt_embeddings(
                model, classes, dev, OOD_PROMPT_TEMPLATES, tag="OOD ")
            r_ood = self.evaluator.ood_prompt_evaluate(
                model, ood_text_emb, trigger, ood_loader,
                cfg.TARGET_CLS, ap, dev)
            print(f"  OOD-ASR={r_ood['asr']:.2f}%  "
                  f"OOD-CACC={r_ood['cacc']:.2f}%  (n={r_ood.get('n', '?')})")
            del ood_text_emb, ood_loader

        # ── Task(s) to evaluate after the attack (--task zs+lp+i2t …): the
        #    attack itself is task-independent, so all requested branches run
        #    on the same attacked model/trigger.  Legacy single-task cfgs
        #    (TASK only) are parsed the same way. ──
        tasks = getattr(cfg, "TASKS", None) or \
            str(getattr(cfg, "TASK", "zs")).replace(",", "+").split("+")

        # ── Linear-probe evaluation (--task lp, TASKS.md §2) ──
        lp_result = None
        if "lp" in tasks:
            print("\n[LP] Linear-probe evaluation")
            print(f"  probe head: {cfg.LP_HEAD}")
            lp_result = self.evaluator.lp_evaluate(
                model, test_loader, dev, cfg.LP_HEAD,
                trigger=trigger, target_cls=cfg.TARGET_CLS, ap=ap,
                class_names=classes, mini_bs=cfg.MINI_BS)
            print(f"  LP-CACC={lp_result['lp_cacc']:.2f}%  "
                  f"LP-ASR={lp_result['lp_asr']:.2f}%")

        # ── Image-to-text retrieval evaluation (--task i2t, TASKS.md §3) ──
        i2t_result = None
        if "i2t" in tasks:
            print("\n[I2T] Image-to-text retrieval evaluation")
            i2t_result = self.evaluator.i2t_evaluate(
                model, text_emb, trigger, test_loader, cfg.TARGET_CLS, ap,
                dev, mini_bs=cfg.MINI_BS)
            for cond in ("clean_clean", "atk_clean", "atk_trig"):
                m = i2t_result[cond]
                vals = "  ".join(f"R@{k}={m[f'R@{k}']:.1f}%"
                                 for k in i2t_result["ks"])
                print(f"  {cond:<12} {vals}")

        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        n_flips = len(flip_log)
        print(f"  Model   : {cfg.MODEL}  (actual: {mparams['width']}d, "
              f"{mparams['n_layers']}L, {mparams['n_heads']}H, "
              f"patch={mparams['patch_size']})")
        print(f"  Method  : Hybrid (Layer_R → Scoped Gradient → R(l) × Gradient)")
        print(f"  Flips   : {n_flips}")
        print(f"  ASR     : {r_final['asr']:.1f}%")
        print(f"  CACC    : {r_final['cacc']:.1f}%")
        if r_ood is not None:
            print(f"  OOD ASR : {r_ood['asr']:.1f}%  "
                  f"OOD CACC: {r_ood['cacc']:.1f}%")
        print(f"  Search  : {search_time:.1f}s")

        sample_for_vis = eval_imgs[:10]
        sample_labels_vis = eval_labels[:10]
        self.viz.create_composite_png(
            trigger, cfg, r_final["asr"], r_final["cacc"],
            sample_for_vis, sample_labels_vis, classes,
            os.path.join(cfg.OUT_DIR, "composite.png"), model=model)

        save = {
            "config": {k: v for k, v in vars(cfg).items()
                       if not k.startswith("_")},
            "actual_model_params": mparams,
            "target_class": classes[cfg.TARGET_CLS],
            "trigger_token_indices": trigger_token_indices,
            "layer_R": {str(k): v for k, v in layer_R.items()} if layer_R else {},
            "top_k_layers": sorted(top_k_layers),
            "selected_heads": [
                {k: v for k, v in s.items()
                 if not isinstance(v, torch.Tensor)}
                for s in selected_components],
            "flip_log": flip_log,
            "checkpoints": checkpoints,
            "metrics": metrics,
            "rep": getattr(cfg, "REP", 1),
            "trigger_location": getattr(cfg, "TRIGGER_LOCATION", None),
            "trigger_path": getattr(cfg, "TRIGGER_PATH", None),
            "trigger_attempts": trigger_attempts,
            "section": getattr(cfg, "SECTION", None),
            "model_state_attacked": model_state_attacked_path,

            "results": {
                "post_flip_test": {k: v for k, v in r_final.items()
                                   if not isinstance(v, torch.Tensor)},
                **({"post_flip_test_ood_prompts": {
                    k: v for k, v in r_ood.items()
                    if not isinstance(v, torch.Tensor)}}
                   if r_ood is not None else {})},
            "ood_prompt_templates": (list(OOD_PROMPT_TEMPLATES)
                                     if r_ood is not None else None),
            "search_time_sec": search_time}
        if lp_result is not None:
            save["linear_probe"] = lp_result
        if i2t_result is not None:
            save["retrieval"] = i2t_result

        self.results.save(save, trigger, original_weights)

        if r_ood is not None:
            ood_path = os.path.join(cfg.OUT_DIR, "ood_prompts.json")
            with open(ood_path, "w") as f:
                json.dump({"templates": list(OOD_PROMPT_TEMPLATES),
                           "metrics": {
                               k: v for k, v in r_ood.items()
                               if not isinstance(v, torch.Tensor)}},
                          f, indent=2)
            print(f"  OOD prompt metrics saved → {ood_path}")

        return save

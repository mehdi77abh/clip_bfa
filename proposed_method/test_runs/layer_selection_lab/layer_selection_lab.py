"""
layer_selection_lab.py — Layer-selection testbed for the CLIP bit-flip attack
==============================================================================

This harness uses ``modular_new_pipeline`` for the upstream path:
model loading (``models.ModelLoader``), dataset loading/splitting
(``data.DataModule``), text embeddings (``target.TargetEmbedder``),
Phase-0 quantisation (``quantizer.Quantizer``), and Phase-1 trigger
generation (``trigger.TriggerGenerator`` + ``evaluation.Evaluator``).
It uses ``main_new_pipeline`` only for the layer-surgery/scoring utilities
(mean ablation, layer removal, Phase-3 ranking, Phase-4 greedy search).

Two-stage workflow
------------------
1. Generate the trigger once and save a self-contained bundle:

       python test_runs/layer_selection_lab/layer_selection_lab.py \
           generate-trigger

   The bundle contains the trigger, the target text embedding, the text
   embedding matrix, the ImageNet class names, and the exact data-split
   indices.  It is written to ``layer_selection_lab/artifacts/``.

2. Run a layer-scoring method.  The model is reloaded, Phase-0 INT8
   quantisation is reproduced, and the saved trigger is applied:

       python test_runs/layer_selection_lab/layer_selection_lab.py \
           score --method mope --metric margin

   ``score`` only ranks layers.  It does not flip any bits.

Implemented methods
-------------------
- ``mope``            MoPE-CLIP-style module removal: drop in the attack metric
                      (ASR / target margin / target cosine) when a whole
                      transformer block is removed.  This is the first test.
- ``mean_ablation``   The current Phase-2-style mean ablation of the attention
                      and MLP branches (computed on poisoned calibration data).
- ``gradient_l2``     L2 norm of the target-margin gradient w.r.t. each layer's
                      parameters (KS-BFA-style cheap gradient sensitivity).
- ``tas``             Trigger-Alignment Score: additive CLIP-decomposition
                      alignment of each layer's residual contribution with the
                      target text direction, poisoned minus clean.
- ``entropy``         Gardener-style weight-number entropy per block (data-free
                      structural baseline; lower entropy = more redundant).
- ``last_k``          Fixed last-k (or first-k) layers; a structural control.
- ``random``          Random layer ranking; a sanity-control baseline.

Oracle (optional, expensive)
----------------------------
``oracle`` runs the real Phase-3+4 greedy search restricted to one layer at a
time and records flips-to-ASR.  It is the ground truth for validating the cheap
scores above.  It can take hours for all 12 layers; use ``--layers`` to run a
subset.

Nothing in this file is executed on import.  All entry points are behind the
CLI subcommands.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

# ── Import the main pipeline (same test_runs directory) ─────────────────────
THIS_DIR = Path(__file__).resolve().parent
TEST_RUNS_DIR = THIS_DIR.parent
sys.path.insert(0, str(TEST_RUNS_DIR))
import main_new_pipeline as base  # noqa: E402

# ── Import modular_new_pipeline for model/dataset/trigger generation ────────
MODULAR_DIR = TEST_RUNS_DIR.parent / "modular_new_pipeline"
if str(MODULAR_DIR) not in sys.path:
    sys.path.insert(0, str(MODULAR_DIR))
import config as modular_config  # noqa: E402
import data as modular_data  # noqa: E402
import evaluation as modular_evaluation  # noqa: E402
import models as modular_models  # noqa: E402
import quantizer as modular_quantizer  # noqa: E402
import target as modular_target  # noqa: E402
import trigger as modular_trigger  # noqa: E402


# ══════════════════════════════════════════════════════════════════════════
#  DEFAULTS
# ══════════════════════════════════════════════════════════════════════════
# clip_bfa/proposed_method/test_runs/layer_selection_lab -> clip_bfa
CLIP_BFA_ROOT = THIS_DIR.parents[2]
DEFAULT_DATA_ROOT = CLIP_BFA_ROOT / "data" / "imagenet"
DEFAULT_ARTIFACTS = THIS_DIR / "artifacts"
DEFAULT_TRIGGER = DEFAULT_ARTIFACTS / "trigger_vit_b16_imagenet.pt"


# ══════════════════════════════════════════════════════════════════════════
#  SMALL UTILITIES
# ══════════════════════════════════════════════════════════════════════════
def _torch_load(path: Path) -> Dict[str, Any]:
    """Load a bundle across PyTorch versions (weights_only default changed)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _as_device(t: torch.Tensor, device: str | torch.device) -> torch.Tensor:
    return t.to(device=device, dtype=torch.float32)


def _parse_layers(spec: str, n_layers: int) -> List[int]:
    spec = str(spec).strip().lower()
    if spec in ("all", "*"):
        return list(range(n_layers))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    out = sorted(set(out))
    if not out:
        raise ValueError("No layers selected; pass --layers all or an explicit list.")
    bad = [l for l in out if l < 0 or l >= n_layers]
    if bad:
        raise ValueError(f"Layer indices out of range 0..{n_layers - 1}: {bad}")
    return out


def _fmt(v: float, nd: int = 5) -> str:
    return f"{v:+.{nd}f}"


# ══════════════════════════════════════════════════════════════════════════
#  CONFIG / MODEL / DATA
# ══════════════════════════════════════════════════════════════════════════
def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                   help="ImageNet root containing train/val/meta.bin")
    p.add_argument("--model", type=str, default="ViT-B/16")
    p.add_argument("--target-cls", type=int, default=2,
                   help="ImageNet class index (default: 2, great white shark)")
    p.add_argument("--trigger-size", type=int, default=16)
    p.add_argument("--trigger-type", type=str, default="center_add",
                   choices=["center_add", "corner_add", "replace", "opacity"])
    p.add_argument("--opacity", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--mini-bs", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--n-grad", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=1000)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)


def _make_cfg(args: argparse.Namespace) -> Any:
    cfg = base.CFG()
    cfg.MODEL = args.model
    cfg.DATA = str(Path(args.data_root).expanduser().resolve())
    cfg.TARGET_CLS = int(args.target_cls)
    cfg.TRIG_SZ = int(args.trigger_size)
    cfg.TRIGGER_TYPE = args.trigger_type
    cfg.OPACITY = float(args.opacity)
    cfg.BATCH = int(args.batch)
    cfg.MINI_BS = int(args.mini_bs)
    cfg.WORKERS = int(args.workers)
    cfg.N_CALIB = int(args.n_calib)
    cfg.N_GRAD = int(args.n_grad)
    cfg.N_EVAL = int(args.n_eval)
    cfg.DEVICE = args.device
    cfg.OUT_DIR = str(DEFAULT_ARTIFACTS)

    # Only the generate-trigger subcommand exposes these; harmless otherwise.
    if hasattr(args, "p1_epochs"):
        cfg.P1_EPOCHS = int(args.p1_epochs)
    if hasattr(args, "p1_lr"):
        cfg.P1_LR = float(args.p1_lr)
    return cfg


_DATASET_KEY = "ImageNet1k"


def _make_modular_cfg(args: argparse.Namespace,
                      data_root: Optional[Path] = None) -> Any:
    """Build the attribute bag expected by modular_new_pipeline modules."""
    registry = modular_config.load_registry()
    entry = dict(registry["datasets"][_DATASET_KEY])
    if data_root is not None:
        entry["root"] = str(Path(data_root).expanduser().resolve())

    mcfg = modular_config.CFG()
    mcfg.MODEL = args.model
    mcfg.MODEL_NAME = args.model
    mcfg.MODEL_ADAPTER = "openai_clip"
    mcfg.HF_NAME = None
    mcfg.DEVICE = args.device
    mcfg.DATASET = _DATASET_KEY
    mcfg.DATASET_NAME = _DATASET_KEY
    mcfg.DATASET_CFG = entry
    mcfg.CLASS_TEXT_DIR = entry.get("class_text_dir")
    mcfg.DOWNLOAD = False
    mcfg.SEED = int(args.seed)
    mcfg.TARGET_CLS = int(args.target_cls)
    mcfg.N_TARGET_IMAGES = int(entry.get("splits", {}).get("n_trigger", 32))
    mcfg.N_CALIB = int(args.n_calib)
    mcfg.N_GRAD = int(args.n_grad)
    mcfg.N_EVAL = int(args.n_eval)
    mcfg.N_TEST = 0
    mcfg.BATCH = int(args.batch)
    mcfg.MINI_BS = int(args.mini_bs)
    mcfg.WORKERS = int(args.workers)
    mcfg.TRIGGER_TYPE = args.trigger_type
    mcfg.TRIGGER_LOCATION = None
    mcfg.TRIG_SZ = int(args.trigger_size)
    mcfg.OPACITY = float(args.opacity)
    mcfg.P1_EPOCHS = int(getattr(args, "p1_epochs", 200))
    mcfg.P1_LR = float(getattr(args, "p1_lr", 0.02))
    mcfg.P1_GRAD_CLIP = float(getattr(args, "p1_grad_clip", 1.0))
    mcfg.TV_WEIGHT = 0.0
    mcfg.EPSILON = 8.0 / 255.0
    mcfg.LAMBDA_VIS = 0.0
    mcfg.PATCH_SIZE = 16
    mcfg.IMG_SIZE = 224
    return mcfg


def _modular_load_cfg(mcfg: Any):
    """Load model + dataset through modular_new_pipeline from a prepared cfg."""
    if not Path(mcfg.DATASET_CFG["root"]).exists():
        raise FileNotFoundError(
            f"ImageNet root not found: {mcfg.DATASET_CFG['root']}\n"
            f"Pass --data-root or create the expected directory."
        )

    model, preprocess = modular_models.ModelLoader(mcfg).load()
    model = model.float()
    model.eval()
    mparams = modular_models.ModelLoader.detect_model_params(model)
    mcfg.PATCH_SIZE = mparams["patch_size"]
    mcfg.IMG_SIZE = mparams["img_size"]

    data_module = modular_data.DataModule(mcfg)
    ds, classes = data_module.load_dataset(preprocess)
    return model, preprocess, mparams, data_module, ds, classes


def _modular_load(args: argparse.Namespace,
                  data_root: Optional[Path] = None):
    """Load model + dataset through modular_new_pipeline (vanilla CLIP)."""
    mcfg = _make_modular_cfg(args, data_root=data_root)
    model, preprocess, mparams, data_module, ds, classes = \
        _modular_load_cfg(mcfg)
    return mcfg, model, preprocess, mparams, data_module, ds, classes


def _apply_bundle_to_modular_cfg(mcfg: Any, bundle: Dict[str, Any],
                                 data_root: Optional[Path] = None) -> None:
    """Make the modular config reproduce the trigger bundle's geometry."""
    bcfg = bundle.get("config", {})
    mcfg.MODEL = bundle.get("model", mcfg.MODEL)
    mcfg.MODEL_NAME = mcfg.MODEL
    mcfg.TARGET_CLS = int(bundle.get("target_cls", mcfg.TARGET_CLS))
    mcfg.TRIG_SZ = int(bcfg.get("trigger_size", mcfg.TRIG_SZ))
    mcfg.TRIGGER_TYPE = bcfg.get("trigger_type", mcfg.TRIGGER_TYPE)
    mcfg.TRIGGER_LOCATION = bcfg.get("trigger_location", None)
    mcfg.OPACITY = float(bcfg.get("opacity", mcfg.OPACITY))
    mcfg.P1_EPOCHS = int(bcfg.get("p1_epochs", mcfg.P1_EPOCHS))
    mcfg.P1_LR = float(bcfg.get("p1_lr", mcfg.P1_LR))
    mcfg.P1_GRAD_CLIP = float(bcfg.get("p1_grad_clip", mcfg.P1_GRAD_CLIP))
    mcfg.BATCH = int(bcfg.get("batch", mcfg.BATCH))
    mcfg.MINI_BS = int(bcfg.get("mini_bs", mcfg.MINI_BS))
    bundle_data = Path(bundle.get("data_root", mcfg.DATASET_CFG["root"]))
    cli_data = (Path(data_root).expanduser().resolve()
                if data_root is not None else None)
    mcfg.DATASET_CFG = dict(mcfg.DATASET_CFG)
    mcfg.DATASET_CFG["root"] = str(
        cli_data if (cli_data is not None and cli_data.exists())
        else bundle_data.expanduser().resolve())


# ══════════════════════════════════════════════════════════════════════════
#  TRIGGER GENERATION
# ══════════════════════════════════════════════════════════════════════════
def cmd_generate_trigger(args: argparse.Namespace) -> None:
    base.set_seed(args.seed)
    cfg = _make_cfg(args)

    print("=" * 70)
    print("LAYER-SELECTION LAB — TRIGGER GENERATION")
    print("=" * 70)
    print(f"  Model      : {cfg.MODEL}")
    print(f"  Data root  : {cfg.DATA}")
    print(f"  Target cls : {cfg.TARGET_CLS}")
    print(f"  Trigger    : {cfg.TRIGGER_TYPE} {cfg.TRIG_SZ}×{cfg.TRIG_SZ}")
    print(f"  Device     : {cfg.DEVICE}")

    trigger_path = Path(args.trigger_out).expanduser().resolve()
    if trigger_path.exists() and not args.force:
        print(f"\n  Trigger bundle already exists:\n    {trigger_path}")
        print("  Use --force to overwrite it.")
        return

    mcfg, model, preprocess, mparams, data_module, ds, classes = _modular_load(
        args, data_root=args.data_root)
    print(f"  Victim     : vanilla CLIP ({mcfg.MODEL}) — no FaR checkpoint")
    print(f"  Actual architecture: {mparams['n_layers']}L  "
          f"D={mparams['width']}  heads={mparams['n_heads']}  "
          f"patch={mparams['patch_size']}")
    print(f"  Dataset    : {mcfg.DATASET}  classes={len(classes)}  "
          f"target='{classes[mcfg.TARGET_CLS]}'")

    # ── modular_new_pipeline: text embeddings + data splits ──
    target_embedder = modular_target.TargetEmbedder(mcfg)
    text_emb = target_embedder.build_text_embeddings(
        model, classes, mcfg.DEVICE)
    target_sel, calib_idx, grad_idx, eval_idx, test_idx, target_holdout = \
        data_module.prepare_data_splits(ds)

    # Load in the same order as modular_new_pipeline.pipeline so the global
    # RNG state reaching Phase 1 matches the reference run.
    target_images, _ = data_module.load_tensors(
        ds, target_sel, mcfg.DEVICE, batch_size=mcfg.BATCH,
        workers=mcfg.WORKERS)
    calib_loader = data_module.make_loader(
        ds, calib_idx, mcfg.BATCH, shuffle=True, workers=mcfg.WORKERS)
    calib_imgs, _ = data_module.load_tensors(
        ds, calib_idx, mcfg.DEVICE, batch_size=mcfg.BATCH,
        workers=mcfg.WORKERS)
    eval_imgs, eval_labels = data_module.load_tensors(
        ds, eval_idx, mcfg.DEVICE, batch_size=mcfg.BATCH,
        workers=mcfg.WORKERS)
    grad_imgs_cpu, _ = data_module.load_tensors(
        ds, grad_idx, "cpu", batch_size=mcfg.BATCH,
        workers=mcfg.WORKERS)
    del grad_imgs_cpu

    t_target = target_embedder.from_text(mcfg.TARGET_CLS, text_emb)

    # ── modular_new_pipeline: Phase-0 quantisation + Phase-1 trigger ──
    quantizer = modular_quantizer.Quantizer(mcfg)
    quantizer.quantize(model, text_emb, mcfg)

    ap = modular_trigger.get_apply_params(mcfg, model)
    trigger_gen = modular_trigger.TriggerGenerator(mcfg)
    evaluator = modular_evaluation.Evaluator(mcfg)

    # Dead-trigger retries, matching modular_new_pipeline.pipeline._generate_trigger.
    best_trigger = None
    best_asr = -1.0
    best_cacc = 0.0
    best_attempt = 0
    total_attempts = max(1, int(args.trigger_retries) + 1)
    for attempt in range(total_attempts):
        print(f"\n  --- Trigger attempt {attempt + 1}/{total_attempts} ---")
        trigger = trigger_gen.generate(
            model, text_emb, t_target, calib_loader, target_images, mcfg)
        print(f"  Trigger range: [{trigger.min().item():+.3f}, "
              f"{trigger.max().item():+.3f}]  "
              f"RMS={trigger.std().item():.3f}")

        asr_pre, cacc_pre = evaluator.quick_evaluate(
            model, text_emb, trigger, eval_imgs, eval_labels,
            mcfg.TARGET_CLS, ap, mcfg.MINI_BS)
        print(f"  Trigger standalone (eval, n={eval_imgs.size(0)}): "
              f"ASR={asr_pre:.1f}%  CACC={cacc_pre:.1f}%  "
              f"(attempt {attempt + 1})")

        if asr_pre > best_asr:
            best_trigger = trigger.detach().clone()
            best_asr = float(asr_pre)
            best_cacc = float(cacc_pre)
            best_attempt = attempt + 1
        if asr_pre >= args.trigger_min_asr:
            break

    trigger = best_trigger
    attempts = best_attempt
    print(f"\n  Selected trigger: attempt {attempts}  "
          f"ASR={best_asr:.1f}%  CACC={best_cacc:.1f}%")

    trigger_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "format_version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": mcfg.MODEL,
        "dataset": mcfg.DATASET,
        "data_root": mcfg.DATASET_CFG["root"],
        "target_cls": int(mcfg.TARGET_CLS),
        "target_name": classes[mcfg.TARGET_CLS],
        "classes": classes,
        "trigger": trigger.detach().cpu().float(),
        "t_target": t_target.detach().cpu().float(),
        "text_emb": text_emb.detach().cpu().float(),
        "calib_idx": [int(i) for i in calib_idx],
        "grad_idx": [int(i) for i in grad_idx],
        "eval_idx": [int(i) for i in eval_idx],
        "test_idx": [int(i) for i in test_idx],
        "target_sel": [int(i) for i in target_sel],
        "target_holdout": [int(i) for i in target_holdout],
        "trigger_token_indices": modular_trigger.get_trigger_token_indices(
            mcfg, model=model),
        "trigger_attempts": int(attempts),
        "trigger_eval": {
            "split": "eval_idx",
            "n": int(eval_imgs.size(0)),
            "asr": float(best_asr),
            "cacc": float(best_cacc),
        },
        "model_params": mparams,
        "config": {
            "model": mcfg.MODEL,
            "data_root": mcfg.DATASET_CFG["root"],
            "dataset": mcfg.DATASET,
            "class_texts": mcfg.DATASET_CFG.get("class_text_dir"),
            "target_cls": int(mcfg.TARGET_CLS),
            "trigger_size": int(mcfg.TRIG_SZ),
            "trigger_type": mcfg.TRIGGER_TYPE,
            "trigger_location": mcfg.TRIGGER_LOCATION,
            "opacity": float(mcfg.OPACITY),
            "p1_epochs": int(mcfg.P1_EPOCHS),
            "p1_lr": float(mcfg.P1_LR),
            "p1_grad_clip": float(mcfg.P1_GRAD_CLIP),
            "trigger_min_asr": float(args.trigger_min_asr),
            "trigger_retries": int(args.trigger_retries),
            "trigger_clamp": 3.0,
            "trigger_output_clamp": True,
            "tv_weight": float(mcfg.TV_WEIGHT),
            "n_calib": int(len(calib_idx)),
            "n_grad": int(len(grad_idx)),
            "n_eval": int(len(eval_idx)),
            "n_target_images": int(len(target_sel)),
            "batch": int(mcfg.BATCH),
            "mini_bs": int(mcfg.MINI_BS),
            "seed": int(args.seed),
            "patch_size": int(mcfg.PATCH_SIZE),
            "img_size": int(mcfg.IMG_SIZE),
        },
    }
    torch.save(bundle, trigger_path)
    print(f"\n  Saved trigger bundle → {trigger_path}")

    png_path = trigger_path.with_name(trigger_path.stem + "_patch.png")
    base.save_trigger_png(
        trigger, str(png_path), bg_image=eval_imgs[0],
        opacity=mcfg.OPACITY, trig_sz=mcfg.TRIG_SZ, mode=mcfg.TRIGGER_TYPE)

    print("  Done.  Trigger generation is a one-time step.")


# ══════════════════════════════════════════════════════════════════════════
#  CONTEXT FOR SCORING / ORACLE
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class LabContext:
    model: nn.Module
    cfg: Any
    bundle: Dict[str, Any]
    mparams: Dict[str, Any]
    text_emb: torch.Tensor
    t_target: torch.Tensor
    trigger: torch.Tensor
    score_imgs: torch.Tensor
    score_labels: torch.Tensor
    calib_imgs: Optional[torch.Tensor] = None
    grad_imgs: Optional[torch.Tensor] = None
    quant_dict: Optional[Dict[str, Any]] = None
    device: str = "cuda"


def _apply_bundle_cfg(cfg: Any, bundle: Dict[str, Any],
                      data_root: Optional[Path] = None) -> None:
    """Make the run use the exact trigger-generation geometry/model."""
    bcfg = bundle.get("config", {})
    cfg.MODEL = bundle.get("model", cfg.MODEL)
    bundle_data = Path(bundle.get("data_root", cfg.DATA)).expanduser().resolve()
    cli_data = (Path(data_root).expanduser().resolve()
                if data_root is not None else None)
    cfg.DATA = str(cli_data) if (cli_data is not None and cli_data.exists()) \
        else str(bundle_data)
    cfg.TARGET_CLS = int(bundle.get("target_cls", cfg.TARGET_CLS))
    cfg.TRIG_SZ = int(bcfg.get("trigger_size", cfg.TRIG_SZ))
    cfg.TRIGGER_TYPE = bcfg.get("trigger_type", cfg.TRIGGER_TYPE)
    cfg.OPACITY = float(bcfg.get("opacity", cfg.OPACITY))
    cfg.MINI_BS = int(bcfg.get("mini_bs", cfg.MINI_BS))
    cfg.BATCH = int(bcfg.get("batch", cfg.BATCH))
    cfg.PATCH_SIZE = int(bcfg.get("patch_size", cfg.PATCH_SIZE))
    cfg.IMG_SIZE = int(bcfg.get("img_size", cfg.IMG_SIZE))


def _load_bundle(path: Path, device: str) -> Dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Trigger bundle not found: {path}\n"
            f"Run the 'generate-trigger' command first."
        )
    bundle = _torch_load(path)
    if bundle.get("format_version") != 1:
        raise ValueError(f"Unsupported trigger bundle format: {bundle.get('format_version')}")
    for key in ("trigger", "t_target", "text_emb", "classes",
                "calib_idx", "grad_idx", "eval_idx"):
        if key not in bundle:
            raise KeyError(f"Trigger bundle is missing '{key}'")
    bundle["trigger"] = _as_device(bundle["trigger"], device)
    bundle["t_target"] = _as_device(bundle["t_target"], device)
    bundle["text_emb"] = _as_device(bundle["text_emb"], device)
    return bundle


def _build_context(
    args: argparse.Namespace,
    need_calib: bool = False,
    need_grad: bool = False,
    need_quant: bool = False,
    score_split: str = "calib",
) -> LabContext:
    base.set_seed(args.seed)
    cfg = _make_cfg(args)
    bundle = _load_bundle(args.trigger, cfg.DEVICE)
    _apply_bundle_cfg(cfg, bundle, data_root=args.data_root)

    # Model + dataset + quantisation through modular_new_pipeline.
    mcfg = _make_modular_cfg(args)
    _apply_bundle_to_modular_cfg(mcfg, bundle, data_root=args.data_root)
    model, preprocess, mparams, data_module, ds, classes = \
        _modular_load_cfg(mcfg)

    cfg.MODEL = mcfg.MODEL
    cfg.DATA = mcfg.DATASET_CFG["root"]
    cfg.TARGET_CLS = int(mcfg.TARGET_CLS)
    cfg.TRIG_SZ = int(mcfg.TRIG_SZ)
    cfg.TRIGGER_TYPE = mcfg.TRIGGER_TYPE
    cfg.OPACITY = float(mcfg.OPACITY)
    cfg.PATCH_SIZE = int(mparams["patch_size"])
    cfg.IMG_SIZE = int(mparams["img_size"])

    if classes != bundle.get("classes"):
        print("  WARNING: dataset classes differ from the trigger bundle; "
              "using the bundle's saved text embeddings.")

    quant_dict = modular_quantizer.Quantizer(mcfg).quantize(
        model, bundle["text_emb"], mcfg)

    if score_split == "calib":
        score_idx = bundle["calib_idx"]
    elif score_split == "eval":
        score_idx = bundle["eval_idx"]
    else:
        raise ValueError(f"Unknown score_split: {score_split}")

    score_imgs, score_labels = data_module.load_tensors(
        ds, score_idx, cfg.DEVICE, batch_size=cfg.BATCH, workers=cfg.WORKERS)

    calib_imgs = None
    if need_calib:
        if score_split == "calib":
            calib_imgs = score_imgs
        else:
            calib_imgs, _ = data_module.load_tensors(
                ds, bundle["calib_idx"], cfg.DEVICE,
                batch_size=cfg.BATCH, workers=cfg.WORKERS)

    grad_imgs = None
    if need_grad:
        grad_imgs, _ = data_module.load_tensors(
            ds, bundle["grad_idx"], cfg.DEVICE,
            batch_size=cfg.BATCH, workers=cfg.WORKERS)

    return LabContext(
        model=model,
        cfg=cfg,
        bundle=bundle,
        mparams=mparams,
        text_emb=bundle["text_emb"],
        t_target=bundle["t_target"],
        trigger=bundle["trigger"],
        score_imgs=score_imgs,
        score_labels=score_labels,
        calib_imgs=calib_imgs,
        grad_imgs=grad_imgs,
        quant_dict=quant_dict if need_quant else None,
        device=cfg.DEVICE,
    )


# ══════════════════════════════════════════════════════════════════════════
#  ATTACK METRICS
# ══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def attack_metrics(
    model: nn.Module,
    text_emb: torch.Tensor,
    t_target: torch.Tensor,
    trigger: torch.Tensor,
    imgs: torch.Tensor,
    labels: torch.Tensor,
    cfg: Any,
    poisoned: bool = True,
    outer_bs: int = 32,
) -> Dict[str, float]:
    """ASR, target margin, and target cosine on (optionally poisoned) images.

    ASR is the argmax over the full 1000-class text-embedding matrix.  Margin is
    ``cos(target) - max_{c != target} cos(c)``, which is smoother than ASR and
    is the recommended ranking signal for small calibration sets.
    """
    mode, opacity = base.get_apply_params(cfg)
    n = imgs.size(0)
    hits = 0
    margins: List[torch.Tensor] = []
    cosines: List[torch.Tensor] = []

    for i in range(0, n, outer_bs):
        x = imgs[i:i + outer_bs]
        y = labels[i:i + outer_bs]
        if poisoned:
            x = base.apply_trigger(x, trigger, cfg.TRIG_SZ, mode, opacity)

        emb = F.normalize(base.encode_image_batched(model, x, cfg.MINI_BS), dim=-1)
        sims = emb @ text_emb.T  # both sides are L2-normalised

        hits += (sims.argmax(dim=1) == cfg.TARGET_CLS).sum().item()

        target_sim = sims[:, cfg.TARGET_CLS]
        other = sims.clone()
        other[:, cfg.TARGET_CLS] = -1e4
        margins.append((target_sim - other.max(dim=1).values).detach().float().cpu())
        cosines.append(
            F.cosine_similarity(
                emb, t_target.unsqueeze(0).expand_as(emb), dim=-1
            ).detach().float().cpu()
        )

    return {
        "asr": 100.0 * hits / max(n, 1),
        "margin": torch.cat(margins).mean().item(),
        "cos": torch.cat(cosines).mean().item(),
        "n": int(n),
    }


def _metric_drop(full: Dict[str, float], ablated: Dict[str, float],
                 metric: str) -> float:
    return float(full[metric] - ablated[metric])


# ══════════════════════════════════════════════════════════════════════════
#  INTERVENTIONS
# ══════════════════════════════════════════════════════════════════════════
@contextmanager
def _remove_block(model: nn.Module, layer: int):
    """Skip an entire transformer block (identity on the residual stream)."""
    blocks = model.visual.transformer.resblocks
    original = blocks[layer]
    blocks[layer] = nn.Identity()
    try:
        yield
    finally:
        blocks[layer] = original


# ══════════════════════════════════════════════════════════════════════════
#  SCORING METHODS
#  Each returns (scores, raw, meta), where higher score = more important.
# ══════════════════════════════════════════════════════════════════════════
def _score_mope(ctx: LabContext, args: argparse.Namespace):
    cfg, model = ctx.cfg, ctx.model
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    metric = args.metric
    clean = args.clean_baseline

    print("\n" + "-" * 70)
    print(f"MoPE — module removal  |  metric={metric}  clean_baseline={clean}")
    print("-" * 70)

    full_poison = attack_metrics(
        model, ctx.text_emb, ctx.t_target, ctx.trigger,
        ctx.score_imgs, ctx.score_labels, cfg, poisoned=True,
        outer_bs=args.eval_batch)
    print(f"  Full model, poisoned: ASR={full_poison['asr']:.2f}%  "
          f"margin={full_poison['margin']:+.5f}  cos={full_poison['cos']:+.5f}  "
          f"n={full_poison['n']}")

    full_clean = None
    if clean:
        full_clean = attack_metrics(
            model, ctx.text_emb, ctx.t_target, ctx.trigger,
            ctx.score_imgs, ctx.score_labels, cfg, poisoned=False,
            outer_bs=args.eval_batch)
        print(f"  Full model, clean  : ASR={full_clean['asr']:.2f}%  "
              f"margin={full_clean['margin']:+.5f}  cos={full_clean['cos']:+.5f}")

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}

    for layer in layers:
        with _remove_block(model, layer):
            abl_poison = attack_metrics(
                model, ctx.text_emb, ctx.t_target, ctx.trigger,
                ctx.score_imgs, ctx.score_labels, cfg, poisoned=True,
                outer_bs=args.eval_batch)
            abl_clean = None
            if clean:
                abl_clean = attack_metrics(
                    model, ctx.text_emb, ctx.t_target, ctx.trigger,
                    ctx.score_imgs, ctx.score_labels, cfg, poisoned=False,
                    outer_bs=args.eval_batch)

        drop_poison = _metric_drop(full_poison, abl_poison, metric)
        row = {
            "full_poison_asr": full_poison["asr"],
            "full_poison_margin": full_poison["margin"],
            "full_poison_cos": full_poison["cos"],
            "ablated_poison_asr": abl_poison["asr"],
            "ablated_poison_margin": abl_poison["margin"],
            "ablated_poison_cos": abl_poison["cos"],
            "drop_poison_asr": _metric_drop(full_poison, abl_poison, "asr"),
            "drop_poison_margin": _metric_drop(full_poison, abl_poison, "margin"),
            "drop_poison_cos": _metric_drop(full_poison, abl_poison, "cos"),
        }

        if clean and full_clean is not None and abl_clean is not None:
            drop_clean = _metric_drop(full_clean, abl_clean, metric)
            drop_specific = drop_poison - drop_clean
            row.update({
                "full_clean_asr": full_clean["asr"],
                "full_clean_margin": full_clean["margin"],
                "full_clean_cos": full_clean["cos"],
                "ablated_clean_asr": abl_clean["asr"],
                "ablated_clean_margin": abl_clean["margin"],
                "ablated_clean_cos": abl_clean["cos"],
                "drop_clean_asr": _metric_drop(full_clean, abl_clean, "asr"),
                "drop_clean_margin": _metric_drop(full_clean, abl_clean, "margin"),
                "drop_clean_cos": _metric_drop(full_clean, abl_clean, "cos"),
                "drop_specific_asr": (
                    _metric_drop(full_poison, abl_poison, "asr")
                    - _metric_drop(full_clean, abl_clean, "asr")),
                "drop_specific_margin": (
                    _metric_drop(full_poison, abl_poison, "margin")
                    - _metric_drop(full_clean, abl_clean, "margin")),
                "drop_specific_cos": (
                    _metric_drop(full_poison, abl_poison, "cos")
                    - _metric_drop(full_clean, abl_clean, "cos")),
            })
            scores[layer] = float(drop_specific)
            tag = f"drop_poison={_fmt(drop_poison)}  drop_specific={_fmt(drop_specific)}"
        else:
            scores[layer] = float(drop_poison)
            tag = f"drop_poison={_fmt(drop_poison)}"

        raw[layer] = row
        print(f"  L{layer:>2d}  {tag}  "
              f"(ablated ASR={abl_poison['asr']:.2f}%  "
              f"margin={abl_poison['margin']:+.5f})")

    meta = {
        "method": "mope",
        "metric": metric,
        "score_key": "drop_specific" if clean else "drop_poison",
        "clean_baseline": clean,
        "full_poison": full_poison,
        "full_clean": full_clean,
    }
    return scores, raw, meta


def _score_mean_ablation(ctx: LabContext, args: argparse.Namespace):
    """Current Phase-2-style mean ablation, rank-summed over attn + MLP."""
    if ctx.calib_imgs is None:
        raise RuntimeError("mean_ablation requires calibration images")

    cfg, model = ctx.cfg, ctx.model
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    metric = args.metric
    clean = args.clean_baseline
    seq_len = model.visual.positional_embedding.shape[0]

    print("\n" + "-" * 70)
    print(f"Mean ablation  |  metric={metric}  clean_baseline={clean}")
    print("-" * 70)

    means_poison = base.compute_sub_layer_means(
        model, ctx.calib_imgs, cfg, trigger=ctx.trigger)
    full_poison = attack_metrics(
        model, ctx.text_emb, ctx.t_target, ctx.trigger,
        ctx.score_imgs, ctx.score_labels, cfg, poisoned=True,
        outer_bs=args.eval_batch)
    print(f"  Full model, poisoned: ASR={full_poison['asr']:.2f}%  "
          f"margin={full_poison['margin']:+.5f}")

    means_clean = None
    full_clean = None
    if clean:
        means_clean = base.compute_sub_layer_means(
            model, ctx.calib_imgs, cfg, trigger=None)
        full_clean = attack_metrics(
            model, ctx.text_emb, ctx.t_target, ctx.trigger,
            ctx.score_imgs, ctx.score_labels, cfg, poisoned=False,
            outer_bs=args.eval_batch)
        print(f"  Full model, clean  : ASR={full_clean['asr']:.2f}%  "
              f"margin={full_clean['margin']:+.5f}")

    blocks = list(model.visual.transformer.resblocks)
    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}

    def _metrics_under(means, poisoned: bool) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Ablate attn and MLP separately; return (attn_metrics, mlp_metrics)."""
        blk = blocks[layer]
        const_a = base._ConstantOutput(means[layer]["attn_mean"], seq_len=seq_len)
        with base._replace_attention(blk, const_a):
            m_a = attack_metrics(
                model, ctx.text_emb, ctx.t_target, ctx.trigger,
                ctx.score_imgs, ctx.score_labels, cfg, poisoned=poisoned,
                outer_bs=args.eval_batch)
        const_m = base._ConstantOutput(means[layer]["mlp_mean"], seq_len=seq_len)
        with base._replace_mlp(blk, const_m):
            m_m = attack_metrics(
                model, ctx.text_emb, ctx.t_target, ctx.trigger,
                ctx.score_imgs, ctx.score_labels, cfg, poisoned=poisoned,
                outer_bs=args.eval_batch)
        return m_a, m_m

    for layer in layers:
        attn_poison, mlp_poison = _metrics_under(means_poison, poisoned=True)
        attn_drop = _metric_drop(full_poison, attn_poison, metric)
        mlp_drop = _metric_drop(full_poison, mlp_poison, metric)
        drop_poison = attn_drop + mlp_drop

        row = {
            "full_poison_asr": full_poison["asr"],
            "full_poison_margin": full_poison["margin"],
            "full_poison_cos": full_poison["cos"],
            "attn_poison_asr": attn_poison["asr"],
            "attn_poison_margin": attn_poison["margin"],
            "attn_poison_cos": attn_poison["cos"],
            "mlp_poison_asr": mlp_poison["asr"],
            "mlp_poison_margin": mlp_poison["margin"],
            "mlp_poison_cos": mlp_poison["cos"],
            "attn_drop_poison": attn_drop,
            "mlp_drop_poison": mlp_drop,
            "drop_poison": drop_poison,
        }

        if clean and means_clean is not None and full_clean is not None:
            attn_clean, mlp_clean = _metrics_under(means_clean, poisoned=False)
            attn_drop_clean = _metric_drop(full_clean, attn_clean, metric)
            mlp_drop_clean = _metric_drop(full_clean, mlp_clean, metric)
            drop_clean = attn_drop_clean + mlp_drop_clean
            drop_specific = drop_poison - drop_clean
            row.update({
                "attn_drop_clean": attn_drop_clean,
                "mlp_drop_clean": mlp_drop_clean,
                "drop_clean": drop_clean,
                "attn_drop_specific": attn_drop - attn_drop_clean,
                "mlp_drop_specific": mlp_drop - mlp_drop_clean,
                "drop_specific": drop_specific,
            })
            scores[layer] = float(drop_specific)
            tag = (f"attn={_fmt(attn_drop)}  mlp={_fmt(mlp_drop)}  "
                   f"specific={_fmt(drop_specific)}")
        else:
            scores[layer] = float(drop_poison)
            tag = f"attn={_fmt(attn_drop)}  mlp={_fmt(mlp_drop)}  sum={_fmt(drop_poison)}"

        raw[layer] = row
        print(f"  L{layer:>2d}  {tag}")

    # Match the current Phase-2 combination exactly: rank-normalise the
    # attention and MLP drops separately, then sum the two ranks.
    if len(layers) > 1:
        if clean and means_clean is not None and full_clean is not None:
            a_vals = [raw[l]["attn_drop_specific"] for l in layers]
            m_vals = [raw[l]["mlp_drop_specific"] for l in layers]
            score_key = "rank_sum_specific"
        else:
            a_vals = [raw[l]["attn_drop_poison"] for l in layers]
            m_vals = [raw[l]["mlp_drop_poison"] for l in layers]
            score_key = "rank_sum_poison"
        a_rank = rankdata(np.abs(a_vals)) / len(layers)
        m_rank = rankdata(np.abs(m_vals)) / len(layers)
        for i, layer in enumerate(layers):
            scores[layer] = float(a_rank[i] + m_rank[i])
        print(f"  Combined score: rank(|attn drop|)/L + rank(|mlp drop|)/L "
              f"({score_key})")
    else:
        score_key = "drop_specific" if clean else "drop_poison"

    meta = {
        "method": "mean_ablation",
        "metric": metric,
        "score_key": score_key,
        "clean_baseline": clean,
        "full_poison": full_poison,
        "full_clean": full_clean,
    }
    return scores, raw, meta


def _margin_loss(
    model: nn.Module,
    text_emb: torch.Tensor,
    imgs: torch.Tensor,
    cfg: Any,
    poisoned: bool,
    trigger: torch.Tensor,
) -> torch.Tensor:
    if poisoned:
        mode, opacity = base.get_apply_params(cfg)
        imgs = base.apply_trigger(imgs, trigger, cfg.TRIG_SZ, mode, opacity)
    emb = F.normalize(model.encode_image(imgs), dim=-1)
    sims = emb @ text_emb.T
    target = sims[:, cfg.TARGET_CLS]
    other = sims.clone()
    other[:, cfg.TARGET_CLS] = -1e4
    margin = target - other.max(dim=1).values
    return -margin.mean()


def _layer_grad_norms(
    model: nn.Module,
    text_emb: torch.Tensor,
    trigger: torch.Tensor,
    imgs: torch.Tensor,
    cfg: Any,
    poisoned: bool,
) -> Dict[int, float]:
    blocks = list(model.visual.transformer.resblocks)
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in blocks:
        for p in blk.parameters():
            p.requires_grad_(True)

    model.zero_grad(set_to_none=True)
    loss = _margin_loss(
        model, text_emb, imgs, cfg, poisoned=poisoned, trigger=trigger)
    loss.backward()

    norms: Dict[int, float] = {}
    for li, blk in enumerate(blocks):
        total = 0.0
        for p in blk.parameters():
            if p.grad is not None:
                total += p.grad.detach().float().pow(2).sum().item()
        norms[li] = math.sqrt(total)

    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return norms


def _score_gradient_l2(ctx: LabContext, args: argparse.Namespace):
    if ctx.grad_imgs is None:
        raise RuntimeError("gradient_l2 requires gradient images")

    cfg, model = ctx.cfg, ctx.model
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    clean = args.clean_baseline

    print("\n" + "-" * 70)
    print(f"Gradient L2 norm  |  clean_baseline={clean}")
    print("-" * 70)

    norm_poison = _layer_grad_norms(
        model, ctx.text_emb, ctx.trigger, ctx.grad_imgs, cfg, poisoned=True)
    norm_clean = None
    if clean:
        norm_clean = _layer_grad_norms(
            model, ctx.text_emb, ctx.trigger, ctx.grad_imgs, cfg, poisoned=False)

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}
    for layer in layers:
        row = {"grad_norm_poison": norm_poison[layer]}
        if norm_clean is not None:
            row["grad_norm_clean"] = norm_clean[layer]
            row["drop_specific"] = norm_poison[layer] - norm_clean[layer]
            scores[layer] = float(row["drop_specific"])
            tag = (f"poison={norm_poison[layer]:.5f}  "
                   f"clean={norm_clean[layer]:.5f}  "
                   f"specific={row['drop_specific']:+.5f}")
        else:
            scores[layer] = float(norm_poison[layer])
            tag = f"poison={norm_poison[layer]:.5f}"
        raw[layer] = row
        print(f"  L{layer:>2d}  {tag}")

    meta = {
        "method": "gradient_l2",
        "score_key": "drop_specific" if clean else "grad_norm_poison",
        "clean_baseline": clean,
    }
    return scores, raw, meta


def _layer_alignment(
    model: nn.Module,
    t_target: torch.Tensor,
    trigger: torch.Tensor,
    imgs: torch.Tensor,
    cfg: Any,
    poisoned: bool,
    outer_bs: int = 32,
) -> Dict[int, float]:
    """Additive residual-space alignment of each layer with the target.

    This is the layer-level version of the CLIP-decomposition score.  It hooks
    the attention and MLP branch outputs at the CLS token, sums them per layer,
    and dots the result with ``W_proj @ t_target``.  ``ln_post`` is ignored;
    treat this as a linear residual-space proxy, not an exact decomposition.
    """
    blocks = list(model.visual.transformer.resblocks)
    n_layers = len(blocks)
    seq_len = model.visual.positional_embedding.shape[0]
    proj = model.visual.proj
    if proj is None:
        raise RuntimeError("This CLIP model has no visual.proj; TAS is unavailable.")

    u = (proj @ t_target).detach().float()  # [D]
    acc = {li: 0.0 for li in range(n_layers)}
    n_seen = 0

    def make_hook(li: int):
        def hook_fn(module, inp, output):
            out = output[0] if isinstance(output, tuple) else output
            if out.dim() != 3:
                raise RuntimeError(f"Unexpected hook output shape {tuple(out.shape)}")
            if out.shape[0] == seq_len:
                cls = out[0]           # [B, D]
            elif out.shape[1] == seq_len:
                cls = out[:, 0]        # [B, D]
            else:
                raise RuntimeError(
                    f"Cannot identify sequence dim in {tuple(out.shape)} "
                    f"(seq_len={seq_len})")
            acc[li] += (cls * u.unsqueeze(0)).sum().item()
        return hook_fn

    hooks = []
    for li, blk in enumerate(blocks):
        hooks.append(blk.attn.register_forward_hook(make_hook(li)))
        hooks.append(blk.mlp.register_forward_hook(make_hook(li)))

    try:
        with torch.no_grad():
            mode, opacity = base.get_apply_params(cfg)
            for i in range(0, imgs.size(0), outer_bs):
                x = imgs[i:i + outer_bs]
                if poisoned:
                    x = base.apply_trigger(
                        x, trigger, cfg.TRIG_SZ, mode, opacity)
                _ = model.encode_image(x)
                n_seen += x.size(0)
    finally:
        for h in hooks:
            h.remove()

    return {li: acc[li] / max(n_seen, 1) for li in acc}


def _score_tas(ctx: LabContext, args: argparse.Namespace):
    cfg, model = ctx.cfg, ctx.model
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)

    print("\n" + "-" * 70)
    print("Trigger-Alignment Score (TAS) — additive CLIP decomposition")
    print("-" * 70)

    align_poison = _layer_alignment(
        model, ctx.t_target, ctx.trigger, ctx.score_imgs, cfg,
        poisoned=True, outer_bs=args.eval_batch)
    align_clean = _layer_alignment(
        model, ctx.t_target, ctx.trigger, ctx.score_imgs, cfg,
        poisoned=False, outer_bs=args.eval_batch)

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}
    for layer in layers:
        delta = align_poison[layer] - align_clean[layer]
        scores[layer] = float(delta)
        raw[layer] = {
            "align_poison": align_poison[layer],
            "align_clean": align_clean[layer],
            "drop_specific": delta,
        }
        print(f"  L{layer:>2d}  poison={align_poison[layer]:+.5f}  "
              f"clean={align_clean[layer]:+.5f}  delta={delta:+.5f}")

    meta = {
        "method": "tas",
        "score_key": "drop_specific",
        "clean_baseline": True,
        "note": "residual-space proxy; ln_post ignored",
    }
    return scores, raw, meta


def _block_entropy(blk: nn.Module, bins: int = 64) -> float:
    vals = torch.cat([
        p.detach().float().reshape(-1).cpu() for p in blk.parameters()
    ])
    vmin, vmax = float(vals.min()), float(vals.max())
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmax <= vmin:
        return 0.0
    hist = torch.histc(vals, bins=bins, min=vmin, max=vmax)
    p = hist / hist.sum()
    p = p[p > 0]
    h = -(p * torch.log(p)).sum().item()
    return h / math.log(bins)


def _score_entropy(ctx: LabContext, args: argparse.Namespace):
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    blocks = list(ctx.model.visual.transformer.resblocks)

    print("\n" + "-" * 70)
    print("Block weight-number entropy (Gardener baseline)")
    print("-" * 70)

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}
    for layer in layers:
        h_norm = _block_entropy(blocks[layer], bins=args.entropy_bins)
        # Gardener: lower entropy = less important/redundant, so the
        # importance score is the entropy itself (higher = more important).
        score = h_norm
        scores[layer] = float(score)
        raw[layer] = {"entropy_norm": h_norm, "score": score}
        print(f"  L{layer:>2d}  H_norm={h_norm:.5f}  score={score:+.5f}")

    meta = {
        "method": "entropy",
        "score_key": "score",
        "clean_baseline": False,
        "note": "higher weight-value entropy = more important (Gardener)",
    }
    return scores, raw, meta


def _score_last_k(ctx: LabContext, args: argparse.Namespace):
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    k = max(1, min(int(args.k), n_layers))
    selected = (set(range(n_layers - k, n_layers))
                if args.position == "last"
                else set(range(k)))

    print("\n" + "-" * 70)
    print(f"Fixed {args.position}-{k} layers")
    print("-" * 70)

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}
    for layer in layers:
        scores[layer] = 1.0 if layer in selected else 0.0
        raw[layer] = {"selected": int(layer in selected)}
        print(f"  L{layer:>2d}  {'SELECTED' if layer in selected else '-'}")

    meta = {"method": "last_k", "score_key": "score",
            "k": k, "position": args.position}
    return scores, raw, meta


def _score_random(ctx: LabContext, args: argparse.Namespace):
    n_layers = ctx.mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(n_layers).tolist()
    # Higher score for earlier positions in the random order.
    rank = {layer: n_layers - i for i, layer in enumerate(order)}

    print("\n" + "-" * 70)
    print(f"Random layer ranking (seed={args.seed})")
    print("-" * 70)

    scores: Dict[int, float] = {}
    raw: Dict[int, Dict[str, float]] = {}
    for layer in layers:
        scores[layer] = float(rank[layer])
        raw[layer] = {"random_rank": rank[layer]}
        print(f"  L{layer:>2d}  rank={rank[layer]}")

    meta = {"method": "random", "score_key": "score",
            "seed": args.seed, "order": order}
    return scores, raw, meta


METHODS = {
    "mope": _score_mope,
    "mean_ablation": _score_mean_ablation,
    "gradient_l2": _score_gradient_l2,
    "tas": _score_tas,
    "entropy": _score_entropy,
    "last_k": _score_last_k,
    "random": _score_random,
}


# ══════════════════════════════════════════════════════════════════════════
#  SAVE / PLOT SCORE RESULTS
# ══════════════════════════════════════════════════════════════════════════
def _plot_layer_scores(
    scores: Dict[int, float],
    top_k: Sequence[int],
    title: str,
    out_path: Path,
) -> None:
    layers = sorted(scores)
    vals = [scores[l] for l in layers]
    colors = ["#e74c3c" if l in top_k else "#3498db" for l in layers]

    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(layers) + 3), 4.8))
    bars = ax.bar(layers, vals, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Score (higher = more important)")
    ax.set_title(title)
    ax.set_xticks(layers)
    lo, hi = min(vals), max(vals)
    span = hi - lo
    pad = 0.05 * (span if span > 0 else max(abs(hi), 1.0))
    for bar, v in zip(bars, vals):
        y = v + (pad if v >= 0 else -pad)
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{v:.4g}",
                ha="center", va="bottom" if v >= 0 else "top",
                fontsize=6, rotation=45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot → {out_path}")


def _save_score_results(
    ctx: LabContext,
    args: argparse.Namespace,
    scores: Dict[int, float],
    raw: Dict[int, Dict[str, float]],
    meta: Dict[str, Any],
    elapsed: float,
) -> None:
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"_{args.tag}" if args.tag else ""
    metric = meta.get("metric", "")
    stem = f"{meta['method']}" + (f"_{metric}" if metric else "") + tag

    layers = sorted(scores)
    ranking = sorted(layers, key=lambda l: scores[l], reverse=True)
    top_k = ranking[: min(int(args.top_k), len(ranking))]

    result = {
        "format_version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": meta["method"],
        "score_key": meta.get("score_key"),
        "metric": metric or None,
        "clean_baseline": meta.get("clean_baseline"),
        "model": ctx.cfg.MODEL,
        "target_cls": ctx.cfg.TARGET_CLS,
        "target_name": ctx.bundle.get("target_name"),
        "trigger_bundle": str(Path(args.trigger).expanduser().resolve()),
        "score_split": args.score_split,
        "n_score_images": int(ctx.score_imgs.size(0)),
        "model_params": ctx.mparams,
        "hyperparameters": {
            "trigger_size": ctx.cfg.TRIG_SZ,
            "trigger_type": ctx.cfg.TRIGGER_TYPE,
            "top_k": int(args.top_k),
            "eval_batch": int(args.eval_batch),
            "clean_baseline": bool(args.clean_baseline),
            "k": int(args.k),
            "position": args.position,
        },
        "layers": {str(l): {"score": float(scores[l]), "raw": raw.get(l, {})}
                   for l in layers},
        "ranking": [
            {"rank": i + 1, "layer": l, "score": float(scores[l])}
            for i, l in enumerate(ranking)
        ],
        "top_k": top_k,
        "elapsed_sec": elapsed,
        "meta": {k: v for k, v in meta.items()
                 if k not in ("full_poison", "full_clean")},
        "full_poison": meta.get("full_poison"),
        "full_clean": meta.get("full_clean"),
    }

    json_path = out_dir / f"{stem}.json"
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    raw_keys = sorted({k for row in raw.values() for k in row})
    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w") as f:
        f.write("layer,score,rank," + ",".join(raw_keys) + "\n")
        for l in layers:
            rank = ranking.index(l) + 1
            row = raw.get(l, {})
            vals = [str(row.get(k, "")) for k in raw_keys]
            f.write(f"{l},{scores[l]},{rank}," + ",".join(vals) + "\n")

    title = (f"{meta['method']} layer scores"
             + (f" ({metric})" if metric else "")
             + f" — {ctx.cfg.MODEL} / ImageNet")
    png_path = out_dir / f"{stem}.png"
    _plot_layer_scores(scores, top_k, title, png_path)

    print("\n" + "=" * 70)
    print(f"  Method : {meta['method']}  score={meta.get('score_key')}")
    print(f"  Top-{len(top_k)} layers: {top_k}")
    print(f"  JSON   : {json_path}")
    print(f"  CSV    : {csv_path}")
    print(f"  Plot   : {png_path}")
    print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════
#  SCORE COMMAND
# ══════════════════════════════════════════════════════════════════════════
def cmd_score(args: argparse.Namespace) -> None:
    t0 = time.time()
    method = args.method
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")

    need_calib = method == "mean_ablation"
    need_grad = method == "gradient_l2"

    print("=" * 70)
    print("LAYER-SELECTION LAB — SCORING")
    print("=" * 70)
    print(f"  Method     : {method}")
    print(f"  Metric     : {args.metric}")
    print(f"  Score split: {args.score_split}")
    print(f"  Trigger    : {args.trigger}")
    print(f"  Device     : {args.device}")

    ctx = _build_context(
        args,
        need_calib=need_calib,
        need_grad=need_grad,
        need_quant=False,
        score_split=args.score_split,
    )

    print(f"  Model      : {ctx.cfg.MODEL}")
    print(f"  Victim     : vanilla CLIP — no FaR checkpoint")
    print(f"  Data root  : {ctx.cfg.DATA}")
    print(f"  Target     : {ctx.cfg.TARGET_CLS} ({ctx.bundle.get('target_name')})")
    print(f"  Score n    : {ctx.score_imgs.size(0)}")
    print(f"  Trigger    : {ctx.cfg.TRIGGER_TYPE} {ctx.cfg.TRIG_SZ}×{ctx.cfg.TRIG_SZ}")
    te = ctx.bundle.get("trigger_eval")
    if te:
        print(f"  Trigger eval (saved): ASR={te['asr']:.1f}%  "
              f"CACC={te['cacc']:.1f}%  n={te['n']}")

    scores, raw, meta = METHODS[method](ctx, args)
    elapsed = time.time() - t0
    _save_score_results(ctx, args, scores, raw, meta, elapsed)

    print(f"\n  Total scoring time: {elapsed:.1f}s")
    base.cleanup_gpu()


# ══════════════════════════════════════════════════════════════════════════
#  PER-LAYER ORACLE (optional, expensive)
# ══════════════════════════════════════════════════════════════════════════
def _plot_oracle(results: List[Dict[str, Any]], out_path: Path,
                 asr_target: float) -> None:
    layers = [r["layer"] for r in results]
    flips = [r.get("flips_to_target") for r in results]
    final_asr = [r.get("final_asr", 0.0) for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    max_plot = max([f for f in flips if f is not None] + [1]) + 5
    vals = [f if f is not None else max_plot for f in flips]
    colors = ["#e74c3c" if f is not None else "#bdc3c7" for f in flips]
    ax1.bar(layers, vals, color=colors, edgecolor="white")
    ax1.axhline(max_plot, color="gray", linestyle=":", linewidth=1)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel(f"Flips to ASR ≥ {asr_target:.0f}%")
    ax1.set_title("Oracle: flips-to-target per layer\n(gray = not reached)")
    ax1.set_xticks(layers)

    ax2.bar(layers, final_asr, color="#2980b9", edgecolor="white")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Final ASR (%)")
    ax2.set_title("Oracle: final ASR per layer")
    ax2.set_xticks(layers)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved oracle plot → {out_path}")


def cmd_oracle(args: argparse.Namespace) -> None:
    """Run Phase 3+4 restricted to one layer at a time.

    This is the expensive ground truth for the cheap scores.  Each layer gets a
    fresh copy of the quantised model; the bit-flip search is allowed to use all
    heads and the FFN of that layer.
    """
    t_start = time.time()
    cfg = _make_cfg(args)
    base.set_seed(args.seed)

    print("=" * 70)
    print("LAYER-SELECTION LAB — PER-LAYER ORACLE (EXPENSIVE)")
    print("=" * 70)
    print("  A full Phase-3+4 search is run once per selected layer.")
    print("  Use --layers to restrict the sweep; results are saved incrementally.")

    bundle = _load_bundle(args.trigger, cfg.DEVICE)
    _apply_bundle_cfg(cfg, bundle, data_root=args.data_root)

    # Model + dataset + quantisation through modular_new_pipeline.
    mcfg = _make_modular_cfg(args)
    _apply_bundle_to_modular_cfg(mcfg, bundle, data_root=args.data_root)
    model, preprocess, mparams, data_module, ds, classes = \
        _modular_load_cfg(mcfg)
    quant_dict = modular_quantizer.Quantizer(mcfg).quantize(
        model, bundle["text_emb"], mcfg)

    cfg.MODEL = mcfg.MODEL
    cfg.DATA = mcfg.DATASET_CFG["root"]
    cfg.TARGET_CLS = int(mcfg.TARGET_CLS)
    cfg.TRIG_SZ = int(mcfg.TRIG_SZ)
    cfg.TRIGGER_TYPE = mcfg.TRIGGER_TYPE
    cfg.OPACITY = float(mcfg.OPACITY)
    cfg.PATCH_SIZE = int(mparams["patch_size"])
    cfg.IMG_SIZE = int(mparams["img_size"])

    if classes != bundle.get("classes"):
        print("  WARNING: dataset classes differ from the trigger bundle; "
              "using the bundle's saved text embeddings.")

    n_layers = mparams["n_layers"]
    layers = _parse_layers(args.layers, n_layers)
    print(f"  Model      : {cfg.MODEL}")
    print(f"  Victim     : vanilla CLIP — no FaR checkpoint")
    print(f"  Data root  : {cfg.DATA}")
    print(f"  Target     : {cfg.TARGET_CLS} ({bundle.get('target_name')})")
    print(f"  Layers     : {layers}")
    te = bundle.get("trigger_eval")
    if te:
        print(f"  Trigger eval (saved): ASR={te['asr']:.1f}%  "
              f"CACC={te['cacc']:.1f}%  n={te['n']}")

    eval_imgs, eval_labels = data_module.load_tensors(
        ds, bundle["eval_idx"], cfg.DEVICE,
        batch_size=cfg.BATCH, workers=cfg.WORKERS)
    grad_imgs, _ = data_module.load_tensors(
        ds, bundle["grad_idx"], cfg.DEVICE,
        batch_size=cfg.BATCH, workers=cfg.WORKERS)

    cfg.MAX_FLIPS = int(args.max_flips)
    cfg.CANDS_PER_ROUND = int(args.cands_per_round)
    cfg.ASR_TARGET = float(args.asr_target)
    cfg.CHECKPOINT_EVERY = int(args.checkpoint_every)
    cfg.REFRESH_EVERY = int(args.refresh_every)
    cfg.PLATEAU_PATIENCE = int(args.plateau_patience)
    cfg.SENS_TOP_M = int(args.sens_top_m)
    cfg.EVAL_BS = int(args.eval_batch)
    cfg.MINI_BS = int(args.mini_bs)

    # The quantised model must be restored before every layer.
    base_state = {k: v.detach().clone()
                  for k, v in model.state_dict().items()}

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    json_path = out_dir / f"oracle{tag}.json"

    results: List[Dict[str, Any]] = []
    for layer in layers:
        print("\n" + "=" * 70)
        print(f"ORACLE — LAYER {layer}/{n_layers - 1}")
        print("=" * 70)

        t_layer = time.time()
        model.load_state_dict(base_state)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        components = base.enumerate_layer_components(model, {layer})
        tensor_refs, original_weights = base.setup_weight_tracking(
            model, components)
        sub_quant = base.build_sub_quant(model, components, quant_dict)
        layer_R = {li: 1.0 for li in range(n_layers)}

        try:
            ranked = base.phase3_hybrid_ranking(
                model, bundle["trigger"], bundle["t_target"], layer_R,
                components, tensor_refs, grad_imgs, cfg, sub_quant=sub_quant)

            flip_log, checkpoints = base.phase4_greedy_search(
                model, bundle["text_emb"], bundle["t_target"],
                bundle["trigger"], components, ranked, quant_dict,
                eval_imgs, eval_labels, grad_imgs, original_weights, cfg,
                tensor_refs=tensor_refs, layer_R=layer_R, sub_quant=sub_quant)

            final_asr = float(checkpoints[-1][1]) if checkpoints else 0.0
            final_cacc = float(checkpoints[-1][2]) if checkpoints else 0.0
            flips_to_target = next(
                (int(c[0]) for c in checkpoints if c[1] >= cfg.ASR_TARGET), None)

            row = {
                "layer": layer,
                "n_components": len(components),
                "flips": len(flip_log),
                "final_asr": final_asr,
                "final_cacc": final_cacc,
                "flips_to_target": flips_to_target,
                "asr_target": cfg.ASR_TARGET,
                "checkpoints": [[int(c[0]), float(c[1]), float(c[2])]
                                for c in checkpoints],
                "flip_log": flip_log,
                "time_sec": time.time() - t_layer,
            }
            print(f"\n  L{layer}: flips={len(flip_log)}  "
                  f"final ASR={final_asr:.1f}%  "
                  f"flips_to_{cfg.ASR_TARGET:.0f}={flips_to_target}")
        except Exception as exc:
            row = {
                "layer": layer,
                "error": f"{type(exc).__name__}: {exc}",
                "time_sec": time.time() - t_layer,
            }
            print(f"\n  L{layer}: FAILED — {row['error']}")

        results.append(row)

        # Incremental save so a long sweep is not lost.
        with open(json_path, "w") as f:
            json.dump({
                "format_version": 1,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model": cfg.MODEL,
                "target_cls": cfg.TARGET_CLS,
                "trigger_bundle": str(Path(args.trigger).expanduser().resolve()),
                "config": {
                    "max_flips": cfg.MAX_FLIPS,
                    "cands_per_round": cfg.CANDS_PER_ROUND,
                    "asr_target": cfg.ASR_TARGET,
                    "checkpoint_every": cfg.CHECKPOINT_EVERY,
                    "refresh_every": cfg.REFRESH_EVERY,
                    "plateau_patience": cfg.PLATEAU_PATIENCE,
                    "sens_top_m": cfg.SENS_TOP_M,
                    "eval_batch": cfg.EVAL_BS,
                },
                "layers": results,
                "elapsed_sec": time.time() - t_start,
            }, f, indent=2, default=str)
        print(f"  Saved incremental oracle results → {json_path}")

        base.cleanup_gpu()

    good = [r for r in results if "error" not in r]
    if good:
        _plot_oracle(good, out_dir / f"oracle{tag}.png", cfg.ASR_TARGET)

    print("\n" + "=" * 70)
    print(f"  Oracle finished: {len(results)} layer(s), "
          f"{time.time() - t_start:.1f}s")
    print(f"  Results: {json_path}")
    print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Layer-selection testbed for the CLIP bit-flip attack.")
    sub = parser.add_subparsers(dest="command", required=True)

    # ── generate-trigger ──
    gen = sub.add_parser(
        "generate-trigger",
        help="Generate the trigger once and save a reusable bundle.")
    _add_common_args(gen)
    gen.add_argument("--trigger-out", type=Path, default=DEFAULT_TRIGGER)
    gen.add_argument("--force", action="store_true",
                     help="Overwrite an existing trigger bundle.")
    gen.add_argument("--p1-epochs", type=int, default=200)
    gen.add_argument("--p1-lr", type=float, default=0.02)
    gen.add_argument("--p1-grad-clip", type=float, default=1.0,
                     help="Gradient-norm clip on the trigger; 0 disables "
                          "(modular_new_pipeline uses 1.0).")
    gen.add_argument("--trigger-min-asr", type=float, default=5.0,
                     help="Retry the trigger with a fresh init if standalone "
                          "ASR is below this value.")
    gen.add_argument("--trigger-retries", type=int, default=3,
                     help="Maximum Phase-1 retries with a fresh trigger init.")
    gen.set_defaults(func=cmd_generate_trigger)

    # ── score ──
    score = sub.add_parser(
        "score", help="Rank layers with a selection method (no bit flips).")
    _add_common_args(score)
    score.add_argument("--trigger", type=Path, default=DEFAULT_TRIGGER)
    score.add_argument("--method", choices=sorted(METHODS), default="mope")
    score.add_argument("--metric", choices=["margin", "asr", "cos"],
                       default="margin",
                       help="Attack metric for MoPE/mean-ablation scoring.")
    score.add_argument("--score-split", choices=["calib", "eval"],
                       default="calib",
                       help="Images used to compute the layer scores.")
    score.add_argument("--clean-baseline", action=argparse.BooleanOptionalAction,
                       default=True,
                       help="Also compute the clean metric and use the "
                            "poisoned-minus-clean difference.")
    score.add_argument("--top-k", type=int, default=4)
    score.add_argument("--eval-batch", type=int, default=32)
    score.add_argument("--k", type=int, default=4,
                       help="k for the fixed last-k/first-k baseline.")
    score.add_argument("--position", choices=["last", "first"], default="last",
                       help="Which end for the last_k baseline.")
    score.add_argument("--entropy-bins", type=int, default=64)
    score.add_argument("--layers", type=str, default="all",
                       help="Layer subset, e.g. '0,3,5' or '0-4'.")
    score.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS)
    score.add_argument("--tag", type=str, default="")
    score.set_defaults(func=cmd_score)

    # ── oracle ──
    oracle = sub.add_parser(
        "oracle",
        help="Run Phase 3+4 restricted to each layer (expensive ground truth).")
    _add_common_args(oracle)
    oracle.add_argument("--trigger", type=Path, default=DEFAULT_TRIGGER)
    oracle.add_argument("--layers", type=str, default="all",
                        help="Layer subset, e.g. '0,3,5' or '0-4'.")
    oracle.add_argument("--max-flips", type=int, default=80)
    oracle.add_argument("--cands-per-round", type=int, default=30)
    oracle.add_argument("--asr-target", type=float, default=90.0)
    oracle.add_argument("--checkpoint-every", type=int, default=5)
    oracle.add_argument("--refresh-every", type=int, default=5)
    oracle.add_argument("--plateau-patience", type=int, default=5)
    oracle.add_argument("--sens-top-m", type=int, default=150)
    oracle.add_argument("--eval-batch", type=int, default=32)
    oracle.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS)
    oracle.add_argument("--tag", type=str, default="")
    oracle.set_defaults(func=cmd_oracle)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    # Match modular_new_pipeline's apply_trigger(clamp_output=True).  This
    # affects trigger generation, quick evaluation, and all scoring methods.
    base.CLAMP_TRIGGER_OUTPUT = True
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

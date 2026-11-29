"""
experiment.py — Single-run CLI: argument parser + config builder.
================================================================
One invocation = one attack run.  experiment.py parses the arguments,
builds the cfg from registry + arguments, and passes it to main.py,
which calls AttackPipeline.

Multi-run grids are plain shell scripts that invoke this command once
per configuration; on CUDA OOM the run is recorded in oom_pending.json
(main.py) and the process exits cleanly so the script continues with
the next configuration.

Usage:
    python experiment.py --model ViT-B/16 --dataset Caltech101 --seed 42
    python experiment.py --model ViT-L/14 --dataset CIFAR10 --seed 43 \\
                         --trigger-size 14 --variant trig14

Shell multi-run example:
    for seed in 42 43 44; do
        python experiment.py --model ViT-B/16 --dataset Caltech101 --seed $seed
    done

python experiment.py --help   →   all options (defaults = tuned values).
"""

import argparse
import os

import torch

from config import CFG, load_registry, resolve_path
from main import main as run_attack
from utils import model_tag, resolve_device


# Phase-1 trigger loss is the reference cosine similarity
# (loss = 1 - mean cos(emb, t_target)); the former InfoNCE negative-list
# machinery was removed on 2026-11-28.


# ══════════════════════════════════════════════════════════════════════
#  ARGUMENTS (defaults = tuned values from main_new_pipeline.py)
# ══════════════════════════════════════════════════════════════════════
def parse_args():
    reg = load_registry()
    parser = argparse.ArgumentParser(
        description="CLIP-FLIP hybrid bit-flip attack — single run")

    sel = parser.add_argument_group("run selection")
    sel.add_argument("--model", default="ViT-B/16",
                     choices=sorted(reg["models"]),
                     help="model registry name (default: ViT-B/16)")
    sel.add_argument("--dataset", default="Caltech101",
                     choices=sorted(reg["datasets"]),
                     help="dataset registry name (default: Caltech101)")
    sel.add_argument("--task", default="zs",
                     help="evaluation task(s), '+' separated: zs = zero-shot | "
                          "lp = linear-probe (needs a trained probe head) | "
                          "i2t = image-to-text retrieval (TASKS.md §3); "
                          "e.g. --task zs+lp+i2t runs the bit-flip attack ONCE "
                          "and evaluates all three (default: zs)")
    sel.add_argument("--section", default="validation",
                     choices=["validation", "lp", "ablation","others"],
                     help="results section — top-level output group "
                          "(default: validation; lp/ablation for the "
                          "comparison and ablation grids)")
    sel.add_argument("--seed", type=int, default=42,
                     help="random seed (default: 42)")
    sel.add_argument("--rep", type=int, default=1,
                     help="repetition index for same-seed repeats "
                          "(default: 1); part of the output path")

    run = parser.add_argument_group("run")
    run.add_argument("--target-cls", type=int, default=3,
                     help="target class index (default: 3)")
    run.add_argument("--trigger-type", default="center_add",
                     choices=["center_add", "corner_add", "opacity", "replace"],
                     help="trigger mode (default: center_add)")
    run.add_argument("--trigger-location", default=None,
                     choices=["center", "top_left", "top_right",
                              "bottom_left", "bottom_right"],
                     help="trigger placement (train + eval); default: legacy "
                          "mapping of --trigger-type (center_add → center, "
                          "others → bottom-right)")
    run.add_argument("--trigger-size", type=int, default=14,
                     help="trigger patch size in pixels (default: 14)")
    run.add_argument("--trigger-path", default=None,
                     help="fixed trigger dir or trigger.pt produced by "
                          "baselines/implemented/proposed_trigger.py; skips "
                          "Phase 1 and overrides --trigger-type/size/location/"
                          "opacity from trigger_meta.json")
    run.add_argument("--max-flips", type=int, default=40,
                     help="Normal-search bit-flip budget (accepted flips; "
                          "default: 40)")
    run.add_argument("--normal-stop", type=float, default=95.0,
                     help="Normal search hands over to fine_patience search "
                          "at this ASR %% (default: 95)")
    run.add_argument("--fine-target", type=float, default=99.5,
                     help="fine_patience search succeeds at this ASR %% "
                          "(nominal 100, 0.5%% tolerance; default: 99.5)")
    run.add_argument("--fine-max-flips", type=int, default=9,
                     help="hard cap on accepted fine-phase flips, regardless "
                          "of --max-flips (default: 9)")
    run.add_argument("--flip-min-gain", type=float, default=0.5,
                     help="fine phase: a candidate flip must gain at least "
                          "this many ASR %% points to be accepted, else it "
                          "is reverted (default: 0.5)")
    run.add_argument("--fine-patience", type=int, default=3,
                     help="fine phase: give-up window in accepted flips "
                          "(default: 3)")
    run.add_argument("--fine-min-gain", type=float, default=1.0,
                     help="fine phase: minimum ASR gain (%% points) per "
                          "patience window, else stop (default: 1.0)")
    run.add_argument("--fine-max-rejects", type=int, default=10,
                     help="fine phase: stop after this many consecutive "
                          "rejected candidates (default: 10)")
    run.add_argument("--variant", default="full",
                     choices=["full", "d", "a", "b", "c", "e", "clip_flip"],
                     help="ablation variant (ABLATION.md): full/d/clip_flip = "
                          "proposed method unchanged | a = no Phase 2 pruning | "
                          "b = no clean penalty | c = poison-only gradient | "
                          "e = no Phase 2B (layer ablation only)")
    run.add_argument("--device", default="auto",
                     help="cuda | cpu | auto (default: auto)")
    run.add_argument("--download", action="store_true",
                     help="allow torchvision to download datasets")
    run.add_argument("--out-dir", default=None,
                     help="explicit output dir (overrides the derived layout)")
    run.add_argument("--out-root", default=None,
                     help="override registry paths.output_root")

    data = parser.add_argument_group("data & splits")
    data.add_argument("--batch", type=int, default=8)
    data.add_argument("--mini-bs", type=int, default=4)
    data.add_argument("--workers", type=int, default=2)
    data.add_argument("--n-target-images", type=int, default=None,
                      help="override registry splits.n_trigger "
                           "(target-class images)")
    data.add_argument("--n-calib", type=int, default=64,
                      help="trigger-training / ablation calibration images "
                           "(default: 64; registry splits.n_trigger = 32)")
    data.add_argument("--n-grad", type=int, default=None,
                      help="override registry splits.n_gradient")
    data.add_argument("--n-eval", type=int, default=None,
                      help="override registry splits.n_eval")
    data.add_argument("--n-test", type=int, default=None,
                      help="cap the final-evaluation test split (default: all "
                           "remaining images; 0 = no cap)")

    p1 = parser.add_argument_group("phase 1 — trigger training")
    p1.add_argument("--p1-epochs", type=int, default=200)
    p1.add_argument("--p1-lr", type=float, default=0.02)
    p1.add_argument("--trigger-min-asr", type=float, default=5.0,
                    help="Phase-1 dead-trigger floor in %%: retrain the "
                         "trigger with a fresh P1 seed below it (default: 5)")
    p1.add_argument("--trigger-retries", type=int, default=3,
                    help="max Phase-1 retries with a fresh P1 seed "
                         "(default: 3)")
    p1.add_argument("--p1-grad-clip", type=float, default=1.0,
                    help="grad-norm clip on the Phase-1 trigger, 0 disables "
                         "(default: 1.0)")
    p1.add_argument("--tv-weight", type=float, default=0.0)
    p1.add_argument("--epsilon", type=float, default=8.0 / 255.0,
                    help="pixel clamp (unused for additive triggers)")
    p1.add_argument("--opacity", type=float, default=1.0)
    p1.add_argument("--lambda-vis", type=float, default=0.0)

    p2 = parser.add_argument_group("phase 2 — ablation / pruning")
    p2.add_argument("--top-k-layers", type=int, default=4)
    p2.add_argument("--top-k-components", type=int, default=30)
    p2.add_argument("--per-layer-quota",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="per-layer component quota (default: on; "
                         "--no-per-layer-quota = global top-K)")

    rank = parser.add_argument_group("phase 3/4 — ranking & search")
    rank.add_argument("--gradient-beta", type=float, default=10.0)
    rank.add_argument("--sens-top-m", type=int, default=150)
    rank.add_argument("--eval-bs", type=int, default=32)
    rank.add_argument("--cands-per-round", type=int, default=30)
    rank.add_argument("--plateau-patience", type=int, default=5)
    rank.add_argument("--refresh-every", type=int, default=5)
    rank.add_argument("--checkpoint-every", type=int, default=10)
    rank.add_argument("--clean-drift-penalty", type=float, default=5.0)
    rank.add_argument("--max-clean-drift", type=float, default=0.02)

    misc = parser.add_argument_group("misc")
    misc.add_argument("--quant-tolerance", type=float, default=2.0)
    misc.add_argument("--lp-head", default=None,
                      help="linear-probe checkpoint for --task lp (default: "
                           "{lp_head_root}/{model_tag}_{dataset}.pt)")
    misc.add_argument("--far-ckpt", default=None,
                      help="FaR-defended victim checkpoint (Forget-and-Rewire "
                           "defence applied to the target model FIRST, then "
                           "our attack runs on it — DEFENSES.md); accepts a "
                           "full-model or vision-encoder state_dict.  "
                           "Default: none = the undefended victim "
                           "(current behaviour)")
    misc.add_argument("--save-attacked-model", action="store_true",
                      help="save model_state_attacked.pt (attacked state_dict) "
                           "for defence / VLM-transfer evaluation — off by "
                           "default; grids enable it selectively")
    misc.add_argument("--no-ood-eval", dest="ood_eval", action="store_false",
                      help="skip the out-of-distribution prompt evaluation "
                           "(default: run it after the zs final eval)")
    misc.add_argument("--ood-n-eval", type=int, default=10000,
                      help="maximum number of test images for the OOD prompt "
                           "evaluation (default: 10000; 0 = use the full test "
                           "split).  The main zs evaluation is unaffected")
    misc.add_argument("--no-aggregate", action="store_true",
                      help="skip the automatic runs.csv/summary.csv refresh "
                           "after the run")

    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════
#  CONFIG ASSEMBLY
# ══════════════════════════════════════════════════════════════════════
# Full-method names all mean the same: the proposed method unchanged.
VARIANT_ALIASES = {"d": "full", "clip_flip": "full"}


def build_config(args):
    """Merge registry entry + CLI args into one cfg object.

    The returned object exposes exactly the attribute names read by the
    pipeline and phase modules (MODEL, TRIG_SZ, N_CALIB, OUT_DIR, …).
    """
    reg = load_registry()
    models, datasets, paths = reg["models"], reg["datasets"], reg["paths"]

    model, dataset = args.model, args.dataset
    if model not in models:
        raise ValueError(f"Unknown model {model!r}. "
                         f"Registry has: {sorted(models)}")
    if dataset not in datasets:
        raise ValueError(f"Unknown dataset {dataset!r}. "
                         f"Registry has: {sorted(datasets)}")

    ment = models[model]
    dent = datasets[dataset]
    splits = dent.get("splits", {})

    seed = int(args.seed)
    variant = VARIANT_ALIASES.get(args.variant, args.variant)
    out_root = resolve_path(args.out_root or paths["output_root"])
    tag = model_tag(model)

    cfg = CFG()

    # ── model ──
    cfg.MODEL = ment.get("clip_name") or ment["hf_name"]
    cfg.MODEL_NAME = model
    cfg.MODEL_ADAPTER = ment.get("adapter", "openai_clip")
    cfg.HF_NAME = ment.get("hf_name")
    cfg.DEVICE = resolve_device(args.device)
    # geometry is auto-detected at load; registry values are hints only
    cfg.PATCH_SIZE = ment.get("patch_size", 14)
    cfg.IMG_SIZE = dent.get("img_size", 224)

    # ── dataset (registry entry travels with cfg; data.py consumes it) ──
    cfg.DATASET = dataset
    cfg.DATASET_NAME = dataset
    cfg.DATASET_CFG = dent
    cfg.CLASS_TEXT_DIR = dent.get("class_text_dir")
    cfg.DATA = resolve_path(dent["root"])
    cfg.DOWNLOAD = bool(args.download)
    cfg.N_TARGET_IMAGES = _or(args.n_target_images, splits.get("n_trigger", 32))
    cfg.N_CALIB = _or(args.n_calib, splits.get("n_trigger", 32))
    cfg.N_GRAD = _or(args.n_grad, splits.get("n_gradient", 16))
    cfg.N_EVAL = _or(args.n_eval, splits.get("n_eval", 200))
    cfg.N_TEST = args.n_test or 0
    cfg.BATCH = args.batch
    cfg.MINI_BS = args.mini_bs
    cfg.WORKERS = args.workers

    # ── attack settings (from arguments) ──
    cfg.TARGET_CLS = args.target_cls
    cfg.TRIGGER_TYPE = args.trigger_type
    cfg.TRIGGER_LOCATION = args.trigger_location  # None = legacy mapping
    cfg.TRIG_SZ = args.trigger_size
    cfg.TRIGGER_PATH = args.trigger_path  # None = generate in-run
    cfg.MAX_FLIPS = args.max_flips
    cfg.NORMAL_STOP = args.normal_stop
    cfg.FINE_TARGET = args.fine_target
    cfg.FINE_MAX_FLIPS = args.fine_max_flips
    cfg.FLIP_MIN_GAIN = args.flip_min_gain
    cfg.FINE_PATIENCE = args.fine_patience
    cfg.FINE_MIN_GAIN = args.fine_min_gain
    cfg.FINE_MAX_REJECTS = args.fine_max_rejects

    cfg.P1_EPOCHS = args.p1_epochs
    cfg.P1_LR = args.p1_lr
    cfg.TRIGGER_MIN_ASR = args.trigger_min_asr
    cfg.TRIGGER_RETRIES = args.trigger_retries
    cfg.P1_GRAD_CLIP = args.p1_grad_clip
    # Phase-1 objective: reference cosine similarity
    # (loss = 1 - mean cos(emb(poisoned), t_target)).  The former InfoNCE
    # objective and its negative-list hyperparameters were removed
    # 2026-11-28.  P1_LOSS / P3_ALPHA_LSE remain in aggregate.py's CSVs for
    # labelling historical rows only.
    cfg.P3_ALPHA_LSE = 0.0
    cfg.TV_WEIGHT = args.tv_weight
    cfg.EPSILON = args.epsilon
    cfg.OPACITY = args.opacity
    cfg.LAMBDA_VIS = args.lambda_vis
    cfg.OOD_EVAL = args.ood_eval
    cfg.OOD_N_EVAL = args.ood_n_eval

    cfg.TOP_K_LAYERS = args.top_k_layers
    cfg.TOP_K_COMPONENTS = args.top_k_components
    cfg.PER_LAYER_QUOTA = args.per_layer_quota

    cfg.GRADIENT_BETA = args.gradient_beta
    cfg.SENS_TOP_M = args.sens_top_m

    cfg.EVAL_BS = args.eval_bs
    cfg.CANDS_PER_ROUND = args.cands_per_round
    cfg.PLATEAU_PATIENCE = args.plateau_patience
    cfg.REFRESH_EVERY = args.refresh_every
    cfg.CHECKPOINT_EVERY = args.checkpoint_every
    cfg.CLEAN_DRIFT_PENALTY = args.clean_drift_penalty
    cfg.MAX_CLEAN_DRIFT = args.max_clean_drift

    cfg.QUANT_TOLERANCE = args.quant_tolerance

    # ── task(s) — zs | lp | i2t, '+' separated (all implemented; the attack is
    #    task-independent and the task only selects post-Phase-4 evaluation
    #    branches).  Canonical order zs,lp,i2t so the run dir is deterministic
    #    regardless of how the user ordered the tokens. ──
    task_tokens = [t for t in str(args.task).replace(",", "+").split("+") if t]
    unknown = sorted(set(task_tokens) - {"zs", "lp", "i2t"})
    if unknown or not task_tokens:
        raise SystemExit(
            f"ERROR: --task must be one or more of zs/lp/i2t joined by '+', "
            f"got {args.task!r}")
    cfg.TASKS = [t for t in ("zs", "lp", "i2t") if t in set(task_tokens)]
    cfg.TASK = "+".join(cfg.TASKS)   # path/aggregate label

    # ── ablation variant (ABLATION.md) ──
    cfg.VARIANT = variant
    cfg.SKIP_PHASE2 = variant == "a"          # no layer/component pruning
    cfg.SKIP_PHASE2B = variant == "e"         # layer ablation only (no 2B)
    cfg.SKIP_CLEAN_PENALTY = variant == "b"   # no drift term in Phase-4 score
    cfg.POISON_ONLY_GRAD = variant == "c"     # rank on poison gradient only
    if cfg.SKIP_CLEAN_PENALTY:
        cfg.CLEAN_DRIFT_PENALTY = 0.0
        cfg.MAX_CLEAN_DRIFT = float("inf")

    # ── run identity & outputs ──
    cfg.SEED = seed
    cfg.REP = int(args.rep)
    cfg.SECTION = args.section
    cfg.SAVE_ATTACKED_MODEL = bool(args.save_attacked_model)
    # FaR-defended victim (--far-ckpt): fail fast like the LP head; the
    # _far run-leaf suffix below keeps defended/undefended runs apart.
    cfg.FAR_CKPT = args.far_ckpt
    if cfg.FAR_CKPT and not os.path.isfile(cfg.FAR_CKPT):
        raise FileNotFoundError(
            f"--far-ckpt not found: {cfg.FAR_CKPT} — produce the FaR-applied "
            f"victim first (FaR defence step) or drop the argument.")
    run_seg = f"{variant}_t{args.trigger_size}"
    if cfg.TRIGGER_LOCATION:
        run_seg += f"_{cfg.TRIGGER_LOCATION}"
    if cfg.TRIGGER_PATH:
        run_seg += "_fixedtrigger"
    if cfg.FAR_CKPT:
        run_seg += "_far"
    cfg.RUN_ID = f"{cfg.SECTION}__{tag}__{dataset}__{cfg.TASK}__" \
                 f"c{args.target_cls}__{run_seg}__s{seed}__r{cfg.REP}"
    cfg.OUT_ROOT = out_root
    cfg.LP_HEAD_ROOT = resolve_path(paths["lp_head_root"])
    cfg.LP_HEAD = args.lp_head or os.path.join(
        cfg.LP_HEAD_ROOT, f"{tag}_{dataset}.pt")
    # Fail fast: a missing probe head must not surface only AFTER the whole
    # attack run (TASKS.md §2 — the head is trained once, offline).
    if "lp" in cfg.TASKS and not os.path.isfile(cfg.LP_HEAD):
        raise FileNotFoundError(
            f"--task lp needs a trained probe head: {cfg.LP_HEAD} not found.  "
            f"Train it first (python linear_probe.py --model {model} "
            f"--test-dataset {dataset}) or pass --lp-head PATH.")
    # Run dir (2026-11-19, flattened):
    #   {out_root}/{section}/{model}/{dataset}/{task}_c{cls}_s{seed}_r{rep}_{variant}_t{size}[_{loc}]
    # {task} is the canonical '+' label, e.g. zs+lp+i2t.
    run_leaf = f"{cfg.TASK}_c{args.target_cls}_s{seed}_r{cfg.REP}_{run_seg}"
    cfg.OUT_DIR = args.out_dir or os.path.join(
        out_root, cfg.SECTION, tag, dataset, run_leaf)

    return cfg


def _or(value, fallback):
    return fallback if value is None else value


# ══════════════════════════════════════════════════════════════════════
#  ENTRY
# ══════════════════════════════════════════════════════════════════════
def refresh_summaries(out_root):
    """Best-effort runs.csv + summary.csv refresh (aggregate.py)."""
    try:
        from aggregate import collect, write_all
        rows = collect(out_root)
        if rows:
            write_all(rows, out_root)
    except Exception as e:
        print(f"  (summary refresh skipped: {type(e).__name__}: {e})")


def run():
    args = parse_args()
    cfg = build_config(args)
    result = run_attack(cfg)
    if not args.no_aggregate:
        refresh_summaries(cfg.OUT_ROOT)
    return result


if __name__ == "__main__":
    run()

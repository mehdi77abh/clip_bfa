#!/usr/bin/env bash
# run_allv2.sh — validation + ablation + other-task grids for CLIP-FLIP.
# ===========================================================================
# Style: every run is one explicit string of experiment.py args in the
# runs_* arrays below.  The enabled blocks are concatenated into `runs`,
# printed as a plan, then executed one by one — [idx/total] progress, a
# run.log + timing per run, and a pass/fail summary at the end.
#
# >>> The list below IS the grid.  To add/remove a run, edit the arrays.
#     (The old MODELS / DATASETS / SEEDS / ABLATION_VARIANTS / LOCATIONS /
#     SIZES expansion is gone.)  Per-entry flags: --section --model --dataset
#     --task --seed --variant --trigger-size [--trigger-location]
#     [--save-attacked-model] [--lp-head] [--far-ckpt].
#     Everything else (--rep, --target-cls, --n-eval, --out-root, the search
#     tuning) is supplied by the loop from the env knobs below, so those
#     still apply to every run.
#
# Output is grouped into top-level sections under OUT_ROOT:
#   grid_results/validation/…   §1 validation matrix
#   grid_results/ablation/…     §3 variants + trigger-size / trigger-location sweeps
#   grid_results/lp/…    §2 baseline runs (random / simple-grad — later)
#   grid_results/others/…       I2T · LP · 336px model save · FaR-defended attack
#
# Trigger sizes (now literal in the entries) follow the per-(model, dataset)
# policy (2026-11-12): 224px models → 16 (Caltech/ImageNet), 8 (CIFAR);
# 336/384px models → 24 and no CIFAR.
#
# Attacked model state (model_state_attacked.pt, for defence / VLM-transfer
# evaluation) is saved for ViT-L/14 × ImageNet1k × last seed (validation) and
# for the ViT-L/14-336px entry (others) — gated by --save-attacked-model.
#
# Target classes (canonical classes.txt lines):
#   ImageNet1k 'lion' (line 292 → idx 291)  Caltech101 'motorbike' (line 4 → idx 3)
#   CIFAR10 'cat' (line 4 → 3).  TARGET_CLS is the fallback for other datasets.
#
# Target hunting: two-phase search — see the MAX_FLIPS block below.
#
# Re-running skips configs whose bfa_results.json exists (RESUME=1); skipped
# runs are counted separately in the summary.  (The size-sweep t16 run at
# s42 duplicates the ablation "full" t16 s42 run — the second one is skipped.)
#
# Logs: one transcript per grid invocation (logs/grid_*.log) + run.log inside
# every run dir (the log named in the summary).
#
# Examples:
#   bash run_allv2.sh
#   RUN_VALIDATION=1 RUN_ABLATION=0 RUN_LOCATIONS=0 RUN_SIZE_SWEEP=0 RUN_OTHER_TASKS=0 bash run_allv2.sh
#   LP_HEAD=/path/to/ViT-L14_ImageNet1k.pt bash run_allv2.sh
#   PY=/home/mehdi/miniconda3/envs/vlm_attack/bin/python bash run_allv2.sh

set -uo pipefail

PY="${PY:-python}"
OUT_ROOT="${OUT_ROOT:-./grid_results}"
P1_EPOCHS="${P1_EPOCHS:-200}"
N_CALIB="${N_CALIB:-64}"
# OOD prompt evaluation is capped to this many test images (0 = full split);
# the main zs evaluation still uses the whole test split.
OOD_N_EVAL="${OOD_N_EVAL:-10000}"

# Per-dataset eval-set size for the ASR metrics (--n-eval)
N_EVAL_IMAGENET="${N_EVAL_IMAGENET:-1000}"
N_EVAL_CALTECH="${N_EVAL_CALTECH:-1000}"
N_EVAL_CIFAR10="${N_EVAL_CIFAR10:-1000}"
N_EVAL_DEFAULT="${N_EVAL_DEFAULT:-200}"

n_eval_for() {
    case "$1" in
        ImageNet1k|ImageNet1kTrain) echo "$N_EVAL_IMAGENET" ;;
        Caltech101)                 echo "$N_EVAL_CALTECH" ;;
        CIFAR10|CIFAR100)           echo "$N_EVAL_CIFAR10" ;;
        *)                          echo "$N_EVAL_DEFAULT" ;;
    esac
}

TARGET_CLS_IMAGENET="${TARGET_CLS_IMAGENET:-291}"
TARGET_CLS_CALTECH="${TARGET_CLS_CALTECH:-3}"
TARGET_CLS_CIFAR10="${TARGET_CLS_CIFAR10:-3}"
TARGET_CLS="${TARGET_CLS:-3}"

target_cls_for() {
    case "$1" in
        ImageNet1k|ImageNet1kTrain) echo "$TARGET_CLS_IMAGENET" ;;
        Caltech101)                 echo "$TARGET_CLS_CALTECH" ;;
        CIFAR10|CIFAR100)           echo "$TARGET_CLS_CIFAR10" ;;
        *)                          echo "$TARGET_CLS" ;;
    esac
}

# Two-phase search (search.py): Normal search flips until ASR >= NORMAL_STOP
# (default 95), then fine_patience search mines the failing images one flip
# at a time toward FINE_TARGET (nominal 100, 0.5% tolerance):
# at most FINE_MAX_FLIPS accepted flips, per-flip acceptance >= FLIP_MIN_GAIN
# pp (else the flip is reverted), give-up window FINE_PATIENCE x FINE_MIN_GAIN
# pp, FINE_MAX_REJECTS consecutive rejections stall the phase.
MAX_FLIPS="${MAX_FLIPS:-40}"
NORMAL_STOP="${NORMAL_STOP:-95}"
FINE_TARGET="${FINE_TARGET:-99.5}"
FINE_MAX_FLIPS="${FINE_MAX_FLIPS:-9}"
FLIP_MIN_GAIN="${FLIP_MIN_GAIN:-0.5}"
FINE_PATIENCE="${FINE_PATIENCE:-3}"
FINE_MIN_GAIN="${FINE_MIN_GAIN:-1.0}"
FINE_MAX_REJECTS="${FINE_MAX_REJECTS:-10}"

# Phase-1 grad clip on the trigger.  (The plain cos loss is the only trigger
# loss: CE was dropped as threat-model invalid, and the cos_astar hinge +
# Phase-3 LSE term were tested 2026-11-14/15 and removed as inefficient.)
P1_GRAD_CLIP="${P1_GRAD_CLIP:-1.0}"
TRIGGER_MIN_ASR="${TRIGGER_MIN_ASR:-5.0}"
TRIGGER_RETRIES="${TRIGGER_RETRIES:-3}"
RESUME="${RESUME:-1}"

# Which blocks of the run list to execute (2026-11-18 default: ablation-only;
# 2026-11-27: other tasks — I2T / LP / FaR — are ON by default).
RUN_VALIDATION="${RUN_VALIDATION:-1}"
RUN_ABLATION="${RUN_ABLATION:-1}"
RUN_LOCATIONS="${RUN_LOCATIONS:-1}"
RUN_SIZE_SWEEP="${RUN_SIZE_SWEEP:-1}"
RUN_OTHER_TASKS="${RUN_OTHER_TASKS:-1}"

# Prerequisites for the "other tasks" block (TASKS.md §2, DEFENSES.md):
#   LP  — shared linear-probe head, trained once offline (run_lp.sh stage 1 /
#         linear_probe.py).  Entries pass it explicitly via --lp-head.
#         LP_HEAD is resolved BELOW from the registry's paths.lp_head_root
#         (portable across machines) and can be overridden from the env.
#   FaR — FaR-applied victim checkpoint (pre-attack protocol).  Until the CLIP
#         FaR runner produces one, the entry is SKIPPED (not fatal).
FAR_CKPT="${FAR_CKPT:-/path/to/far_victim.pt}"

# ---- sanity checks -------------------------------------------------
PY_BIN="$(command -v "$PY" 2>/dev/null || true)"
if [ -z "$PY_BIN" ]; then
    echo "ERROR: python '$PY' not found on PATH. Did you activate the env," >&2
    echo "       or set PY=/path/to/python ?" >&2
    exit 1
fi
if [ ! -f experiment.py ]; then
    echo "ERROR: experiment.py not found (run from the clip_bfa/ dir)" >&2
    exit 1
fi
if [ ! -f aggregate.py ]; then
    echo "ERROR: aggregate.py not found (run from the clip_bfa/ dir)" >&2
    exit 1
fi
echo "Using python: $PY_BIN"

# ── LP head (portable across laptop/server): resolve the registry's
#    paths.lp_head_root exactly like run_lp.sh — config.resolve_path anchors it
#    to proposed_method/, independent of the CWD and of the machine.  The .pt
#    file is git-ignored (*.pt), so copy it to the server separately:
#      proposed_method/lp_heads/ViT-L14_ImageNet1k.pt
#    Override with LP_HEAD=/path/to/ViT-L14_ImageNet1k.pt if it lives elsewhere.
LP_HEAD_ROOT="${LP_HEAD_ROOT:-$("$PY" -c 'from config import load_registry, resolve_path; print(resolve_path(load_registry()["paths"]["lp_head_root"]))' 2>/dev/null || true)}"
[ -n "$LP_HEAD_ROOT" ] || LP_HEAD_ROOT="$(realpath -m ../lp_heads)"
LP_HEAD="${LP_HEAD:-$LP_HEAD_ROOT/ViT-L14_ImageNet1k.pt}"

# Absolute so the resume check and experiment.py agree (bug fix: --out-root
# is now forwarded — OUT_ROOT used to be silently ignored by experiment.py).
OUT_ROOT_ABS="$(realpath -m "$OUT_ROOT")"

# ── running logs (2026-11-16): one transcript per grid invocation + a
#    run.log inside every run dir ──
LOG_DIR="$OUT_ROOT_ABS/logs"
mkdir -p "$LOG_DIR"
GRID_LOG="$LOG_DIR/grid_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$GRID_LOG") 2>&1
echo "grid start $(date '+%F %T')  PY=$PY"
echo "  blocks: validation=$RUN_VALIDATION ablation=$RUN_ABLATION locations=$RUN_LOCATIONS size_sweep=$RUN_SIZE_SWEEP others=$RUN_OTHER_TASKS"
echo "  LP head: $LP_HEAD"
echo "  transcript: $GRID_LOG"

# Flags shared by every run (search tuning + phase-1 settings).
COMMON="--p1-epochs $P1_EPOCHS --n-calib $N_CALIB"
COMMON="$COMMON --p1-grad-clip $P1_GRAD_CLIP --max-flips $MAX_FLIPS"
COMMON="$COMMON --normal-stop $NORMAL_STOP --fine-target $FINE_TARGET"
COMMON="$COMMON --fine-max-flips $FINE_MAX_FLIPS --flip-min-gain $FLIP_MIN_GAIN"
COMMON="$COMMON --fine-patience $FINE_PATIENCE --fine-min-gain $FINE_MIN_GAIN"
COMMON="$COMMON --fine-max-rejects $FINE_MAX_REJECTS"
COMMON="$COMMON --trigger-min-asr $TRIGGER_MIN_ASR --trigger-retries $TRIGGER_RETRIES"
COMMON="$COMMON --ood-n-eval $OOD_N_EVAL"

# ════════════════════════════════════════════════════════════════════════
# THE RUN LIST — one string of experiment.py args per run.
# Per-entry flags: --section --model --dataset --seed --variant
#                  --trigger-size [--task] [--trigger-location]
#                  [--save-attacked-model] [--lp-head] [--far-ckpt]
# (--rep, --target-cls, --n-eval, --out-root and $COMMON are added by the loop.)
# ════════════════════════════════════════════════════════════════════════

# ---- 1. VALIDATION (RESULTS.md §1) — full method, seeds 21/42/53 ----
# Models covered by run_lights_subset.sh (ViT-B/16, SigLIP-B/16, ViT-L/14 ×
# Caltech101) are NOT repeated here; this grid keeps ViT-L/14 × ImageNet1k
# (s53) and BLIP-B/16-384px (t24 = hi-res policy).  The I2T/LP and 336px
# runs that used to live here are in §5 (runs_other_tasks) so their output
# stays under grid_results/others/.
runs_validation=(
  # ViT-L/14 × ImageNet1k (last seed saves the attacked model state)
  "--section validation --model ViT-L/14 --dataset ImageNet1k --seed 53 --variant full --trigger-size 16 --save-attacked-model"
  # BLIP-B/16-384px × Caltech101 (ITC readout, t24 = 384px policy)
  "--section validation --model BLIP-B/16-384px --dataset Caltech101 --seed 21 --variant full --trigger-size 24"
  "--section validation --model BLIP-B/16-384px --dataset Caltech101 --seed 42 --variant full --trigger-size 24"
  "--section validation --model BLIP-B/16-384px --dataset Caltech101 --seed 53 --variant full --trigger-size 24"
  # BLIP-B/16-384px × ImageNet1k (ITC readout, t24 = 384px policy)
  "--section validation --model BLIP-B/16-384px --dataset ImageNet1k --seed 21 --variant full --trigger-size 24"
  "--section validation --model BLIP-B/16-384px --dataset ImageNet1k --seed 42 --variant full --trigger-size 24"
  "--section validation --model BLIP-B/16-384px --dataset ImageNet1k --seed 53 --variant full --trigger-size 24"

    # ViT-L/14 × Caltech101
  "--section validation --model ViT-L/14 --dataset Caltech101 --seed 21 --variant full --trigger-size 16"
#  "--section validation --model ViT-L/14 --dataset Caltech101 --seed 42 --variant full --trigger-size 16"
  "--section validation --model ViT-L/14 --dataset Caltech101 --seed 53 --variant full --trigger-size 16"

)

# ---- 2. ABLATION VARIANTS (RESULTS.md §3b–3d) — ViT-L/14 × ImageNet1k, t16
runs_ablation=(
  # variant "full"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 21 --variant full --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 53 --variant full --trigger-size 16"
  # variant "a"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 21 --variant a --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant a --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 53 --variant a --trigger-size 16"
  # variant "b"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 21 --variant b --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant b --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 53 --variant b --trigger-size 16"
  # variant "c"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 21 --variant c --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant c --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 53 --variant c --trigger-size 16"
)

# ---- 3. TRIGGER-LOCATION SWEEP — ViT-L/14 × ImageNet1k, s42, t16 (train+eval at the corner)
runs_locations=(
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16 --trigger-location top_left"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16 --trigger-location top_right"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16 --trigger-location bottom_left"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16 --trigger-location bottom_right"
)

# ---- 4. TRIGGER-SIZE SWEEP (RESULTS.md §3a) — ViT-L/14 × ImageNet1k, s42
runs_sizes=(
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 8"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 12"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 20"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 24"
  "--section ablation --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 32"
)
# ---- 5. OTHER TASKS — I2T / LP / FaR defence + 336px save --------------
# Every entry here uses --section others, so the output lands in:
#   $OUT_ROOT/others/{model}/{dataset}/{task}_c{cls}_s{seed}_r{rep}_{variant}_t{size}[_far]/
# The task is part of the run dir (experiment.py): {task}_c…; a
# --far-ckpt entry additionally gains the _far suffix.  Prerequisites are
# checked before each run: a missing LP head or FaR checkpoint SKIPS that
# entry (counted in the summary) instead of aborting the whole grid.
runs_other_tasks=(
  # ZS + LP + I2T — ONE bit-flip attack, then all three post-attack evals
  # (zs is always computed; lp/i2t run on the same attacked model/trigger).
  "--section others --task zs+lp+i2t --lp-head $LP_HEAD --model ViT-L/14 --dataset ImageNet1k --seed 21 --variant full --trigger-size 16"
  "--section others --task zs+lp+i2t --lp-head $LP_HEAD --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16"
  # ViT-L/14@336 × ImageNet1k — saved attacked model for VLM-transfer tests (t24 = 336px policy)
  "--section others --task zs --model ViT-L/14-336px --dataset ImageNet1k --seed 42 --variant full --trigger-size 24 --save-attacked-model"
  "--section others --task zs,lp,i2t --model ViT-L/14 --dataset Caltech101 --seed 42 --variant full --trigger-size 16"

  # FaR-defended victim — attack runs ON the FaR-applied model (pre-attack protocol, DEFENSES.md)
#  "--section others --task zs --model ViT-L/14 --dataset ImageNet1k --seed 42 --variant full --trigger-size 16 --far-ckpt $FAR_CKPT"
)

# ---- select the enabled blocks ------------------------------------
runs=()
if [ "$RUN_VALIDATION" = "1" ] && [ "${#runs_validation[@]}" -gt 0 ]; then
    runs+=("${runs_validation[@]}")
fi
if [ "$RUN_ABLATION" = "1" ] && [ "${#runs_ablation[@]}" -gt 0 ]; then
    runs+=("${runs_ablation[@]}")
fi
if [ "$RUN_LOCATIONS" = "1" ] && [ "${#runs_locations[@]}" -gt 0 ]; then
    runs+=("${runs_locations[@]}")
fi
if [ "$RUN_SIZE_SWEEP" = "1" ] && [ "${#runs_sizes[@]}" -gt 0 ]; then
    runs+=("${runs_sizes[@]}")
fi
if [ "$RUN_OTHER_TASKS" = "1" ] && [ "${#runs_other_tasks[@]}" -gt 0 ]; then
    runs+=("${runs_other_tasks[@]}")
fi

# ---- helpers ------------------------------------------------------
# Parse one entry's long options into R_* globals (for the run dir + metrics).
parse_entry() {
    R_SECTION="" R_MODEL="" R_DATASET="" R_SEED="1" R_REP="1"
    R_VARIANT="" R_SIZE="" R_LOC="" R_TASK="zs"
    R_LP_HEAD="" R_FAR_CKPT=""
    local w prev=""
    # shellcheck disable=SC2086  # word splitting of the entry is intentional
    for w in $1; do
        case "$prev" in
            --section)          R_SECTION="$w" ;;
            --model)            R_MODEL="$w" ;;
            --dataset)          R_DATASET="$w" ;;
            --task)             R_TASK="$w" ;;
            --seed)             R_SEED="$w" ;;
            --rep)              R_REP="$w" ;;
            --variant)          R_VARIANT="$w" ;;
            --trigger-size)     R_SIZE="$w" ;;
            --trigger-location) R_LOC="$w" ;;
            --lp-head)          R_LP_HEAD="$w" ;;
            --far-ckpt)         R_FAR_CKPT="$w" ;;
        esac
        prev="$w"
    done
}

# Run leaf — must mirror experiment.py exactly:
#   {task}_c{cls}_s{seed}_r{rep}_{variant}_t{size}[_{loc}][_far]
# Canonical task label — must mirror experiment.py: tokens in zs,lp,i2t order,
# '+' joined (so --task lp+zs and zs+lp yield the same run dir).
canonical_task() {
    local t out=""
    for t in zs lp i2t; do
        case "+$1+" in *"+$t+"*) out="${out:+$out+}$t" ;; esac
    done
    printf '%s' "${out:-$1}"
}

run_leaf() {
    local task leaf
    task="$(canonical_task "$R_TASK")"
    leaf="${task}_c${1}_s${R_SEED}_r${R_REP}_${R_VARIANT}_t${R_SIZE}"
    [ -n "$R_LOC" ] && leaf="${leaf}_${R_LOC}"
    [ -n "$R_FAR_CKPT" ] && leaf="${leaf}_far"
    echo "$leaf"
}

# ---- the plan (everything that will run) --------------------------
total=${#runs[@]}
echo
echo "==================== RUN PLAN ===================="
if [ "$total" -eq 0 ]; then
    echo "  (no runs — check RUN_VALIDATION / RUN_ABLATION / RUN_LOCATIONS / RUN_SIZE_SWEEP / RUN_OTHER_TASKS)"
else
    for ((i = 0; i < total; i++)); do
        parse_entry "${runs[$i]}"
        tc="$(target_cls_for "$R_DATASET")"
        leaf="$(run_leaf "$tc")"
        printf '  [%2d/%d] %s/%s/%s/%s\n' "$((i + 1))" "$total" \
            "$R_SECTION" "${R_MODEL//\//}" "$R_DATASET" "$leaf"
    done
fi
echo "=================================================="

# ---- the sweep ----------------------------------------------------
passed=0
skipped=0
failed=()
idx=0
t0=$SECONDS

for args in "${runs[@]}"; do
    idx=$((idx + 1))
    name=$(printf "run_%02d" "$idx")

    # run dir (mirrors experiment.py) — for the log + the resume check
    parse_entry "$args"
    tc="$(target_cls_for "$R_DATASET")"
    ne="$(n_eval_for "$R_DATASET")"
    leaf="$(run_leaf "$tc")"
    dir="$OUT_ROOT_ABS/$R_SECTION/${R_MODEL//\//}/$R_DATASET/$leaf"
    log="$dir/run.log"

    # prerequisite guards — skip, never kill the grid
    case "$R_TASK" in
      *lp*)
        if [ -z "$R_LP_HEAD" ] || [ ! -f "$R_LP_HEAD" ]; then
            echo "=== [$idx/$total] $name SKIP (LP head not found: ${R_LP_HEAD:-<none>})"
            echo "    expected under $LP_HEAD_ROOT (or set LP_HEAD=/path/to/ViT-L14_ImageNet1k.pt)"
            skipped=$((skipped + 1))
            continue
        fi
        ;;
    esac
    if [ -n "$R_FAR_CKPT" ] && [ ! -f "$R_FAR_CKPT" ]; then
        echo "=== [$idx/$total] $name SKIP (FaR checkpoint not found: $R_FAR_CKPT)"
        skipped=$((skipped + 1))
        continue
    fi

    if [ "$RESUME" = "1" ] && [ -f "$dir/bfa_results.json" ]; then
        echo "=== [$idx/$total] $name SKIP (resume: bfa_results.json exists): $dir"
        skipped=$((skipped + 1))
        continue
    fi

    mkdir -p "$dir"
    echo
    echo "=== [$idx/$total] $name: experiment.py $args"
    start=$SECONDS

    # shellcheck disable=SC2086  # word splitting of $args/$COMMON is intentional
    "$PY" experiment.py $args --rep "$R_REP" --target-cls "$tc" --n-eval "$ne" \
        --out-root "$OUT_ROOT_ABS" $COMMON 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}          # python's exit code, not tee's

    dur=$((SECONDS - start))
    if [ "$status" -eq 0 ]; then
        echo "--- $name OK (${dur}s)"
        passed=$((passed + 1))
    else
        echo "--- $name FAILED (exit $status, ${dur}s) — see $log"
        failed+=("$name: $args")
    fi
done

# ═══ AGGREGATE: runs.csv + summary.csv ═══
echo
echo "════════ AGGREGATION ════════"
"$PY" aggregate.py --out-root "$OUT_ROOT_ABS"
agg_status=$?

if [ -f oom_pending.json ]; then
    echo "NOTE: some runs hit CUDA OOM and were deferred → oom_pending.json"
fi
if [ -f failed_runs.json ]; then
    echo "NOTE: some runs failed and were recorded → failed_runs.json (config + traceback)"
fi

# ---- summary -------------------------------------------------------
echo
echo "==================== SUMMARY ===================="
echo "Total: $total | Passed: $passed | Skipped (resume/prereq): $skipped | Failed: ${#failed[@]}"
echo "Wall time: $((SECONDS - t0))s   transcript: $GRID_LOG"
if [ "$agg_status" -ne 0 ]; then
    echo "aggregate.py exited with status $agg_status"
fi
if [ "${#failed[@]}" -gt 0 ]; then
    printf '  FAILED %s\n' "${failed[@]}"
    exit 1
fi
exit "$agg_status"
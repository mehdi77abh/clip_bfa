#!/usr/bin/env bash
# run_far_attacks.sh — run the proposed method (experiment.py) on saved
# FaR-defended victims (pre-attack protocol, DEFENSES.md §2).
# ===========================================================================
# This is the attack half of the defence protocol: the FaR checkpoints were
# produced by defences/run_far_only.sh, and every run here passes
# --far-ckpt <checkpoint>, so the whole Phase 0→4 attack targets the
# FaR-defended victim.  Run dirs gain the _far suffix (experiment.py).
#
# LP policy (default auto): for every (model, dataset) pair the script
# looks for the shared probe head at
#     proposed_method/lp_heads/<TAG>_<DATASET>.pt
#     e.g. lp_heads/ViT-L14_ImageNet1k.pt
# If it exists, that pair runs BOTH zs and lp (unless COMBINE=1, which runs
# one zs+lp attack); if not, only zs.  So LP is enabled exactly for the
# model-dataset pairs whose head is on disk.
#
# Usage:
#   bash defences/run_far_attacks.sh
#   MODELS="ViT-L/14" bash defences/run_far_attacks.sh
#   DATASETS="ImageNet1k Caltech101" SEEDS="42" bash defences/run_far_attacks.sh
#   COMBINE=1 bash defences/run_far_attacks.sh          # one zs+lp attack per pair
#   LP_POLICY=never bash defences/run_far_attacks.sh    # zs only everywhere
#   RESUME=0 bash defences/run_far_attacks.sh           # rerun existing runs
#   LP_HEAD_ROOT=/path/to/lp_heads bash defences/run_far_attacks.sh
#
# Outputs (mirror run_defences.sh / experiment.py):
#   grid_results/others/<TAG>/<DATASET>/zs_c<cls>_s<seed>_r1_full_t<size>_far/
#   grid_results/others/<TAG>/<DATASET>/lp_c<cls>_s<seed>_r1_full_t<size>_far/
#   grid_results/logs/far_grid_<stamp>.log
#
# NOTE: --save-attacked-model is intentionally NOT passed.  On a --far-ckpt
# run the saved state_dict does not carry far_cfg, so it is not a usable
# defended model on its own; keep the far_*.pt checkpoint + its cfg instead.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../defences
ROOT="$(dirname "$HERE")"                              # .../modular_new_pipeline
PM="$(dirname "$ROOT")"                                # .../proposed_method
cd "$ROOT"

# ---- python / sanity ----
PY="${PY:-python}"
PY_BIN="$(command -v "$PY" 2>/dev/null || true)"
if [ -z "$PY_BIN" ]; then
    echo "ERROR: python '$PY' not found on PATH. Activate the env or set PY=..." >&2
    exit 1
fi
for f in experiment.py aggregate.py "$HERE/far_clip/far_clip.py"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found (run from the repo checkout)" >&2
        exit 1
    fi
done
echo "Using python: $PY_BIN"

# ---- grid knobs ----
OUT_ROOT="${OUT_ROOT:-./grid_results}"
SECTION="${SECTION:-others}"
VARIANT="${VARIANT:-full}"
REP="${REP:-1}"
SEEDS="${SEEDS:-42}"
MODELS="${MODELS:-ViT-B/16 ViT-L/14}"
DATASETS="${DATASETS:-ImageNet1k}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-1}"
LP_POLICY="${LP_POLICY:-auto}"     # auto | always | never
COMBINE="${COMBINE:-0}"            # 0 = separate zs/lp attacks, 1 = one zs+lp attack
TRIG_SZ="${TRIG_SZ:-auto}"
TARGET_CLS="${TARGET_CLS:-auto}"
FAR_DIR="${FAR_DIR:-$HERE/defended_models}"

# ---- search knobs (same defaults as run_validation.sh) ----
P1_EPOCHS="${P1_EPOCHS:-200}"
N_CALIB="${N_CALIB:-64}"
OOD_N_EVAL="${OOD_N_EVAL:-10000}"
N_EVAL_IMAGENET="${N_EVAL_IMAGENET:-1000}"
N_EVAL_CALTECH="${N_EVAL_CALTECH:-1000}"
N_EVAL_CIFAR10="${N_EVAL_CIFAR10:-1000}"
N_EVAL_DEFAULT="${N_EVAL_DEFAULT:-200}"
MAX_FLIPS="${MAX_FLIPS:-40}"
NORMAL_STOP="${NORMAL_STOP:-95}"
FINE_TARGET="${FINE_TARGET:-99.5}"
FINE_MAX_FLIPS="${FINE_MAX_FLIPS:-9}"
FLIP_MIN_GAIN="${FLIP_MIN_GAIN:-0.5}"
FINE_PATIENCE="${FINE_PATIENCE:-3}"
FINE_MIN_GAIN="${FINE_MIN_GAIN:-1.0}"
FINE_MAX_REJECTS="${FINE_MAX_REJECTS:-10}"
P1_GRAD_CLIP="${P1_GRAD_CLIP:-1.0}"
TRIGGER_MIN_ASR="${TRIGGER_MIN_ASR:-5.0}"
TRIGGER_RETRIES="${TRIGGER_RETRIES:-3}"

TARGET_CLS_IMAGENET="${TARGET_CLS_IMAGENET:-291}"
TARGET_CLS_CALTECH="${TARGET_CLS_CALTECH:-3}"
TARGET_CLS_CIFAR10="${TARGET_CLS_CIFAR10:-3}"
TARGET_CLS_DEFAULT="${TARGET_CLS_DEFAULT:-3}"

# ---- LP head root (same resolution as run_validation.sh) ----
LP_HEAD_ROOT="${LP_HEAD_ROOT:-$("$PY" -c 'from config import load_registry, resolve_path; print(resolve_path(load_registry()["paths"]["lp_head_root"]))' 2>/dev/null || true)}"
[ -n "$LP_HEAD_ROOT" ] || LP_HEAD_ROOT="$(realpath -m "$PM/lp_heads")"
LP_HEAD_ROOT="$(realpath -m "$LP_HEAD_ROOT")"

OUT_ROOT_ABS="$(realpath -m "$OUT_ROOT")"
LOG_DIR="$OUT_ROOT_ABS/logs"
mkdir -p "$LOG_DIR"
GRID_LOG="$LOG_DIR/far_grid_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$GRID_LOG") 2>&1
echo "far-attacks start $(date '+%F %T')  PY=$PY"
echo "  section: $SECTION   models: $MODELS   datasets: $DATASETS"
echo "  seeds: $SEEDS   rep: $REP   variant: $VARIANT   device: $DEVICE"
echo "  FaR dir: $FAR_DIR"
echo "  LP heads: $LP_HEAD_ROOT   policy: $LP_POLICY   combine: $COMBINE"
echo "  transcript: $GRID_LOG"

COMMON="--p1-epochs $P1_EPOCHS --n-calib $N_CALIB"
COMMON="$COMMON --p1-grad-clip $P1_GRAD_CLIP --max-flips $MAX_FLIPS"
COMMON="$COMMON --normal-stop $NORMAL_STOP --fine-target $FINE_TARGET"
COMMON="$COMMON --fine-max-flips $FINE_MAX_FLIPS --flip-min-gain $FLIP_MIN_GAIN"
COMMON="$COMMON --fine-patience $FINE_PATIENCE --fine-min-gain $FINE_MIN_GAIN"
COMMON="$COMMON --fine-max-rejects $FINE_MAX_REJECTS"
COMMON="$COMMON --trigger-min-asr $TRIGGER_MIN_ASR --trigger-retries $TRIGGER_RETRIES"
COMMON="$COMMON --ood-n-eval $OOD_N_EVAL"

# ---- helpers ----
target_cls_for() {
    case "$1" in
        ImageNet1k|ImageNet1kTrain) echo "$TARGET_CLS_IMAGENET" ;;
        Caltech101)                 echo "$TARGET_CLS_CALTECH" ;;
        CIFAR10|CIFAR100)           echo "$TARGET_CLS_CIFAR10" ;;
        *)                          echo "$TARGET_CLS_DEFAULT" ;;
    esac
}

n_eval_for() {
    case "$1" in
        ImageNet1k|ImageNet1kTrain) echo "$N_EVAL_IMAGENET" ;;
        Caltech101)                 echo "$N_EVAL_CALTECH" ;;
        CIFAR10|CIFAR100)           echo "$N_EVAL_CIFAR10" ;;
        *)                          echo "$N_EVAL_DEFAULT" ;;
    esac
}

trig_sz_for() {
    case "$1" in
        *336px|*384px) echo 24 ;;
        *) case "$2" in CIFAR10|CIFAR100) echo 8 ;; *) echo 16 ;; esac ;;
    esac
}

canonical_task() {
    local t out=""
    for t in zs lp i2t; do
        case "+$1+" in *"+$t+"*) out="${out:+$out+}$t" ;; esac
    done
    printf '%s' "${out:-$1}"
}

# ---- build the run list (model|dataset|seed|task|far|lp_head|cls|n_eval|trig) ----
runs=()
for MODEL in $MODELS; do
    TAG="${MODEL//\//}"
    FAR_CKPT="$FAR_DIR/far_${TAG}.pt"
    for DATASET in $DATASETS; do
        if [ "$TARGET_CLS" = "auto" ]; then TC="$(target_cls_for "$DATASET")"; else TC="$TARGET_CLS"; fi
        if [ "$TRIG_SZ" = "auto" ];   then TR="$(trig_sz_for "$MODEL" "$DATASET")"; else TR="$TRIG_SZ"; fi
        NE="$(n_eval_for "$DATASET")"
        LP_HEAD="$LP_HEAD_ROOT/${TAG}_${DATASET}.pt"

        tasks=("zs")
        if [ "$LP_POLICY" = "always" ] || \
           { [ "$LP_POLICY" = "auto" ] && [ -f "$LP_HEAD" ]; }; then
            tasks+=("lp")
        fi

        if [ "$COMBINE" = "1" ]; then
            JOINED="$(IFS=+; echo "${tasks[*]}")"
            for SEED in $SEEDS; do
                runs+=("$MODEL|$DATASET|$SEED|$JOINED|$FAR_CKPT|$LP_HEAD|$TC|$NE|$TR")
            done
        else
            for TASK in "${tasks[@]}"; do
                for SEED in $SEEDS; do
                    runs+=("$MODEL|$DATASET|$SEED|$TASK|$FAR_CKPT|$LP_HEAD|$TC|$NE|$TR")
                done
            done
        fi
    done
done

# ---- the plan ----
total=${#runs[@]}
echo
echo "==================== RUN PLAN ===================="
if [ "$total" -eq 0 ]; then
    echo "  (no runs)"
else
    for ((i = 0; i < total; i++)); do
        IFS='|' read -r M D S T F L TC NE TR <<< "${runs[$i]}"
        case "$T" in *lp*) LP="yes" ;; *) LP="no" ;; esac
        if [ -f "$F" ]; then FARS="$(basename "$F")"; else FARS="MISSING"; fi
        printf '  [%2d/%d] %-10s %-12s s%-2s task=%-6s lp=%-3s far=%s\n' \
            "$((i + 1))" "$total" "${M//\//}" "$D" "$S" "$T" "$LP" "$FARS"
    done
fi
echo "=================================================="

# ---- run ----
passed=0
skipped=0
failed=()
idx=0
t0=$SECONDS

for ((i = 0; i < total; i++)); do
    IFS='|' read -r M D S T F L TC NE TR <<< "${runs[$i]}"
    idx=$((idx + 1))
    name=$(printf "run_%02d" "$idx")
    TAG="${M//\//}"
    CANON="$(canonical_task "$T")"
    dir="$OUT_ROOT_ABS/$SECTION/$TAG/$D/${CANON}_c${TC}_s${S}_r${REP}_${VARIANT}_t${TR}_far"
    log="$dir/run.log"

    # prerequisite guards — skip, never kill the grid
    if [ ! -f "$F" ]; then
        echo "=== [$idx/$total] $name SKIP (FaR checkpoint not found: $F)"
        skipped=$((skipped + 1))
        continue
    fi
    case "$T" in
      *lp*)
        if [ -z "$L" ] || [ ! -f "$L" ]; then
            echo "=== [$idx/$total] $name SKIP (LP head not found: ${L:-<none>})"
            skipped=$((skipped + 1))
            continue
        fi
        ;;
    esac
    if [ "$RESUME" = "1" ] && [ -f "$dir/bfa_results.json" ]; then
        echo "=== [$idx/$total] $name SKIP (resume: bfa_results.json exists): $dir"
        skipped=$((skipped + 1))
        continue
    fi

    extra=(--far-ckpt "$F")
    case "$T" in *lp*) extra+=(--lp-head "$L") ;; esac

    mkdir -p "$dir"
    echo
    echo "=== [$idx/$total] $name: $TAG × $D seed=$S task=$T"
    echo "    far: $F"
    start=$SECONDS

    # shellcheck disable=SC2086  # word splitting of $COMMON is intentional
    "$PY" experiment.py \
        --section "$SECTION" \
        --model "$M" \
        --dataset "$D" \
        --task "$T" \
        --seed "$S" --rep "$REP" \
        --variant "$VARIANT" --trigger-size "$TR" \
        --target-cls "$TC" --n-eval "$NE" \
        --device "$DEVICE" \
        --out-root "$OUT_ROOT_ABS" \
        "${extra[@]}" $COMMON 2>&1 | tee "$log"
    status=${PIPESTATUS[0]}

    dur=$((SECONDS - start))
    if [ "$status" -eq 0 ]; then
        echo "--- $name OK (${dur}s)"
        passed=$((passed + 1))
    else
        echo "--- $name FAILED (exit $status, ${dur}s) — see $log"
        failed+=("$name: $TAG × $D s$S task=$T")
    fi
done

# ---- aggregate ----
echo
echo "════════ AGGREGATION ════════"
"$PY" aggregate.py --out-root "$OUT_ROOT_ABS"
agg_status=$?

# ---- summary ----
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

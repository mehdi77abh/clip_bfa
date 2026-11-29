#!/usr/bin/env bash
# run_ablation.sh — full ablation grid for ViT-L/14 × ImageNet1k, seed 42.
# ===========================================================================
# Contains the three ablation groups for ViT-L/14 × ImageNet1k, all seed 42:
#
#   1. ablation variants : full / a / b / c            (t16)
#   2. trigger-location  : top_left / top_right / bottom_left / bottom_right
#   3. trigger-size      : 8 / 12 / 16 / 20 / 24 / 32
#
# The "full t16" point belongs to both the variant block and the size sweep;
# it is listed ONCE here (13 unique runs, not 14).
#
# Output layout matches the main grid:
#   $OUT_ROOT/ablation/ViT-L14/ImageNet1k/zs_c291_s42_r1_{variant}_t{size}[_{loc}]/
#
# Outputs default to ./grid_results_ablation (separate from run_validation.sh's
# ./grid_results); override with OUT_ROOT=/path.
#
# Logs: one transcript per invocation ($OUT_ROOT/logs/ablation_*.log) plus a
# run.log inside every run directory.  RESUME=1 skips runs whose
# bfa_results.json already exists.
#
# Examples:
#   bash run_ablation.sh
#   RESUME=0 bash run_ablation.sh
#   ONLY_VARIANTS=1 RESUME=0 bash run_ablation.sh   # only full/a/b/c at t16
#   SEED=21 bash run_ablation.sh                    # override the single seed
#   OUT_ROOT=./my_ablation_results bash run_ablation.sh
#   PY=/home/mehdi/miniconda3/envs/vlm_attack/bin/python bash run_ablation.sh

set -uo pipefail

PY="${PY:-python}"
OUT_ROOT="${OUT_ROOT:-./grid_results_ablation}"
P1_EPOCHS="${P1_EPOCHS:-200}"
N_CALIB="${N_CALIB:-64}"
OOD_N_EVAL="${OOD_N_EVAL:-10000}"
N_EVAL="${N_EVAL:-1000}"

# ── fixed cell ──
MODEL="ViT-L/14"
DATASET="ImageNet1k"
TARGET_CLS=291
SEED="${SEED:-42}"
REP=1
# 1 = run only the four variant rows (full/a/b/c at t16), skip the sweeps.
ONLY_VARIANTS="${ONLY_VARIANTS:-0}"

# ── search protocol (same as run_validation.sh) ──
P1_GRAD_CLIP="${P1_GRAD_CLIP:-1.0}"
MAX_FLIPS="${MAX_FLIPS:-40}"
NORMAL_STOP="${NORMAL_STOP:-95}"
FINE_TARGET="${FINE_TARGET:-99.5}"
FINE_MAX_FLIPS="${FINE_MAX_FLIPS:-9}"
FLIP_MIN_GAIN="${FLIP_MIN_GAIN:-0.5}"
FINE_PATIENCE="${FINE_PATIENCE:-3}"
FINE_MIN_GAIN="${FINE_MIN_GAIN:-1.0}"
FINE_MAX_REJECTS="${FINE_MAX_REJECTS:-10}"
TRIGGER_MIN_ASR="${TRIGGER_MIN_ASR:-5.0}"
TRIGGER_RETRIES="${TRIGGER_RETRIES:-3}"
RESUME="${RESUME:-1}"

# ── sanity checks ──
PY_BIN="$(command -v "$PY" 2>/dev/null || true)"
if [ -z "$PY_BIN" ]; then
    echo "ERROR: python '$PY' not found on PATH. Did you activate the env," >&2
    echo "       or set PY=/path/to/python ?" >&2
    exit 1
fi
if [ ! -f experiment.py ]; then
    echo "ERROR: experiment.py not found (run from modular_new_pipeline/)" >&2
    exit 1
fi
if [ ! -f aggregate.py ]; then
    echo "ERROR: aggregate.py not found (run from modular_new_pipeline/)" >&2
    exit 1
fi
echo "Using python: $PY_BIN"

OUT_ROOT_ABS="$(realpath -m "$OUT_ROOT")"
LOG_DIR="$OUT_ROOT_ABS/logs"
mkdir -p "$LOG_DIR"
GRID_LOG="$LOG_DIR/ablation_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$GRID_LOG") 2>&1
echo "ablation start $(date '+%F %T')  PY=$PY"
echo "  cell: $MODEL × $DATASET  target=c$TARGET_CLS  seed=$SEED"
echo "  transcript: $GRID_LOG"

# Flags shared by every run.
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
# ════════════════════════════════════════════════════════════════════════
runs=(
  # ── 1. ablation variants (t16) ──
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 16"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant a --trigger-size 16"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant b --trigger-size 16"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant c --trigger-size 16"

  # ── 2. trigger-location sweep (variant full, t16) ──
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 16 --trigger-location top_left"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 16 --trigger-location top_right"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 16 --trigger-location bottom_left"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 16 --trigger-location bottom_right"

  # ── 3. trigger-size sweep (variant full); t16 is the variant-full run above ──
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 8"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 12"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 20"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 24"
  "--section ablation --model $MODEL --dataset $DATASET --seed $SEED --variant full --trigger-size 32"
)

# Variant-only mode: the first four entries are full/a/b/c at t16.
if [ "$ONLY_VARIANTS" = "1" ]; then
    runs=("${runs[@]:0:4}")
fi

# ── parse one entry (must mirror experiment.py's run-dir layout) ──
parse_entry() {
    R_SECTION="" R_VARIANT="" R_SIZE="" R_LOC=""
    local w prev=""
    # shellcheck disable=SC2086  # word splitting of the entry is intentional
    for w in $1; do
        case "$prev" in
            --section)          R_SECTION="$w" ;;
            --variant)          R_VARIANT="$w" ;;
            --trigger-size)     R_SIZE="$w" ;;
            --trigger-location) R_LOC="$w" ;;
        esac
        prev="$w"
    done
}

run_leaf() {
    local leaf="zs_c${TARGET_CLS}_s${SEED}_r${REP}_${R_VARIANT}_t${R_SIZE}"
    [ -n "$R_LOC" ] && leaf="${leaf}_${R_LOC}"
    echo "$leaf"
}

# ── plan ──
total=${#runs[@]}
echo
echo "==================== RUN PLAN ===================="
for ((i = 0; i < total; i++)); do
    parse_entry "${runs[$i]}"
    leaf="$(run_leaf)"
    printf '  [%2d/%d] %s/%s/%s/%s\n' "$((i + 1))" "$total" \
        "$R_SECTION" "${MODEL//\//}" "$DATASET" "$leaf"
done
echo "=================================================="

# ── run ──
passed=0
skipped=0
failed=()
idx=0
t0=$SECONDS

for args in "${runs[@]}"; do
    idx=$((idx + 1))
    name=$(printf "run_%02d" "$idx")

    parse_entry "$args"
    leaf="$(run_leaf)"
    dir="$OUT_ROOT_ABS/$R_SECTION/${MODEL//\//}/$DATASET/$leaf"
    log="$dir/run.log"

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
    "$PY" experiment.py $args --rep "$REP" --target-cls "$TARGET_CLS" \
        --n-eval "$N_EVAL" --out-root "$OUT_ROOT_ABS" $COMMON 2>&1 | tee "$log"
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

# ── aggregate ──
echo
echo "════════ AGGREGATION ════════"
"$PY" aggregate.py --out-root "$OUT_ROOT_ABS"
agg_status=$?

if [ -f failed_runs.json ]; then
    echo "NOTE: some runs failed and were recorded → failed_runs.json"
fi
if [ -f oom_pending.json ]; then
    echo "NOTE: some runs hit CUDA OOM and were deferred → oom_pending.json"
fi

# ── summary ──
echo
echo "==================== SUMMARY ===================="
echo "Total: $total | Passed: $passed | Skipped (resume): $skipped | Failed: ${#failed[@]}"
echo "Wall time: $((SECONDS - t0))s   transcript: $GRID_LOG"
if [ "$agg_status" -ne 0 ]; then
    echo "aggregate.py exited with status $agg_status"
fi
if [ "${#failed[@]}" -gt 0 ]; then
    printf '  FAILED %s\n' "${failed[@]}"
    exit 1
fi
exit "$agg_status"

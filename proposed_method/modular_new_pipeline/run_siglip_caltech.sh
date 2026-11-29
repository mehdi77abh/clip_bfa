#!/usr/bin/env bash
# run_siglip_caltech.sh — SigLIP-B/16 x Caltech101, zero-shot, seeds 21/42/53.
#
# Run from proposed_method/modular_new_pipeline/:
#   bash run_siglip_caltech.sh
#
# Useful overrides:
#   PY=/path/to/vlm_attack/bin/python bash run_siglip_caltech.sh
#   SEEDS="21" bash run_siglip_caltech.sh
#   OUT_ROOT=./my_siglip_results bash run_siglip_caltech.sh
#   RESUME=0 bash run_siglip_caltech.sh
#
# The script calls experiment.py directly; it does not use run_lights_subset.sh.
set -uo pipefail

PY="${PY:-python}"
OUT_ROOT="${OUT_ROOT:-./grid_results_siglip_caltech}"
SEEDS="${SEEDS:-21 42 53}"
MODEL="SigLIP-B/16"
DATASET="Caltech101"
TARGET_CLS="${TARGET_CLS_CALTECH:-3}"
N_EVAL="${N_EVAL:-1000}"
N_CALIB="${N_CALIB:-64}"
P1_EPOCHS="${P1_EPOCHS:-200}"
P1_GRAD_CLIP="${P1_GRAD_CLIP:-1.0}"
MAX_FLIPS="${MAX_FLIPS:-40}"
NORMAL_STOP="${NORMAL_STOP:-95}"
FINE_TARGET="${FINE_TARGET:-99.5}"
FINE_MAX_FLIPS="${FINE_MAX_FLIPS:-9}"
FLIP_MIN_GAIN="${FLIP_MIN_GAIN:-0.5}"
FINE_PATIENCE="${FINE_PATIENCE:-3}"
FINE_MIN_GAIN="${FINE_MIN_GAIN:-1.0}"
FINE_MAX_REJECTS="${FINE_MAX_REJECTS:-10}"
CLEAN_DRIFT_PENALTY="${CLEAN_DRIFT_PENALTY:-5}"
TRIGGER_MIN_ASR="${TRIGGER_MIN_ASR:-5.0}"
TRIGGER_RETRIES="${TRIGGER_RETRIES:-3}"
OOD_N_EVAL="${OOD_N_EVAL:-1000}"
RESUME="${RESUME:-1}"

if ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: python '$PY' not found. Set PY=/path/to/python" >&2
    exit 1
fi
if [ ! -f experiment.py ]; then
    echo "ERROR: run from proposed_method/modular_new_pipeline/" >&2
    exit 1
fi

OUT_ROOT_ABS="$(realpath -m "$OUT_ROOT")"
mkdir -p "$OUT_ROOT_ABS/logs"
GRID_LOG="$OUT_ROOT_ABS/logs/siglip_caltech_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$GRID_LOG") 2>&1

# --n-test is present in newer experiment.py versions; omit it if absent.
N_TEST_ARGS=()
if "$PY" experiment.py --help 2>/dev/null | grep -q -- '--n-test'; then
    N_TEST_ARGS=(--n-test "${N_TEST:-2000}")
fi

echo "Using python: $(command -v "$PY")"
echo "Model       : $MODEL"
echo "Dataset     : $DATASET  target=$TARGET_CLS"
echo "Seeds       : $SEEDS"
echo "Out root    : $OUT_ROOT_ABS"
echo "Transcript  : $GRID_LOG"
echo "n-test args : ${N_TEST_ARGS[*]:-<none>}"
echo

passed=0
skipped=0
failed=()

for seed in $SEEDS; do
    run_leaf="zs_c${TARGET_CLS}_s${seed}_r1_full_t16"
    run_dir="$OUT_ROOT_ABS/validation/SigLIP-B16/Caltech101/$run_leaf"
    result="$run_dir/bfa_results.json"
    log="$run_dir/run.log"

    if [ "$RESUME" = "1" ] && [ -f "$result" ] \
            && ! grep -q '"provisional": true' "$result" \
            && grep -q '"post_flip_test"' "$result"; then
        echo "=== seed $seed SKIP (completed result exists): $run_dir"
        skipped=$((skipped + 1))
        continue
    fi

    mkdir -p "$run_dir"
    echo "=== seed $seed: $MODEL x $DATASET"
    start=$SECONDS

    "$PY" experiment.py \
        --section validation \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --seed "$seed" \
        --variant full \
        --trigger-size 16 \
        --rep 1 \
        --target-cls "$TARGET_CLS" \
        --n-eval "$N_EVAL" \
        "${N_TEST_ARGS[@]}" \
        --p1-epochs "$P1_EPOCHS" \
        --n-calib "$N_CALIB" \
        --p1-grad-clip "$P1_GRAD_CLIP" \
        --max-flips "$MAX_FLIPS" \
        --normal-stop "$NORMAL_STOP" \
        --fine-target "$FINE_TARGET" \
        --fine-max-flips "$FINE_MAX_FLIPS" \
        --flip-min-gain "$FLIP_MIN_GAIN" \
        --fine-patience "$FINE_PATIENCE" \
        --fine-min-gain "$FINE_MIN_GAIN" \
        --fine-max-rejects "$FINE_MAX_REJECTS" \
        --clean-drift-penalty "$CLEAN_DRIFT_PENALTY" \
        --trigger-min-asr "$TRIGGER_MIN_ASR" \
        --trigger-retries "$TRIGGER_RETRIES" \
        --ood-n-eval "$OOD_N_EVAL" \
        --out-root "$OUT_ROOT_ABS" \
        2>&1 | tee "$log"
    status=${PIPESTATUS[0]}
    dur=$((SECONDS - start))

    if [ "$status" -eq 0 ] && [ -f "$result" ] \
            && ! grep -q '"provisional": true' "$result" \
            && grep -q '"post_flip_test"' "$result"; then
        echo "--- seed $seed OK (${dur}s)"
        passed=$((passed + 1))
    else
        echo "--- seed $seed FAILED/INCOMPLETE (exit $status, ${dur}s)"
        failed+=("seed $seed")
    fi
done

echo
echo "==================== SUMMARY ===================="
echo "Passed: $passed | Skipped: $skipped | Failed: ${#failed[@]}"
if [ "${#failed[@]}" -gt 0 ]; then
    printf '  FAILED: %s\n' "${failed[*]}"
fi
echo "Results: $OUT_ROOT_ABS"
echo "Transcript: $GRID_LOG"
[ "${#failed[@]}" -eq 0 ] || exit 1

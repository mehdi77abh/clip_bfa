#!/usr/bin/env bash
# run_far_only.sh — build FaR-protected CLIP checkpoints only.
# No BFA attack, no LP head, no CC3M.
#
# Usage:
#   bash defences/run_far_only.sh                    # ViT-B/16 (GPU) + ViT-L/14 (CPU)
#   MODELS="ViT-B/16" bash defences/run_far_only.sh  # only one model
#   NSAMPLES=8 bash defences/run_far_only.sh         # smaller calibration batch
#   L14_DEVICE=cuda bash defences/run_far_only.sh    # L/14 on GPU if VRAM allows
#
# Outputs (in defences/defended_models/ by default):
#   far_ViT-B16.pt  + far_ViT-B16_far_cfg.json
#   far_ViT-L14.pt  + far_ViT-L14_far_cfg.json
#   logs/far_*_<stamp>.log
#
# Load later with far_clip.load_far_checkpoint(model, path) (or
# pipeline.load_far_state) — NOT a raw load_state_dict, which would drop
# the runtime rewiring.
set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../defences
ROOT="$(dirname "$HERE")"                              # .../modular_new_pipeline
cd "$ROOT"

# ---- python: use the activated env (PY=... overrides) ----
PY="${PY:-python}"

# ---- data (auto-detected; override with DATA=... if needed) ----
DATA="${DATA:-$ROOT/../../data/imagenet/train}"
DATA="$(realpath -m "$DATA")"
CLASSES="${CLASSES:-$ROOT/class_texts/imagenet1k/classes.txt}"
[ -d "$DATA" ]    || { echo "ERROR: ImageNet train not found: $DATA"; exit 1; }
[ -f "$CLASSES" ] || { echo "ERROR: classes file not found: $CLASSES"; exit 1; }

# ---- knobs ----
OUT_DIR="${OUT_DIR:-$HERE/defended_models}"
LOG_DIR="${LOG_DIR:-$OUT_DIR/logs}"
MODELS="${MODELS:-ViT-B/16 ViT-L/14}"
NSAMPLES="${NSAMPLES:-16}"
MAX_FAR="${MAX_FAR:-30}"
DIV_FAC="${DIV_FAC:-5}"
FRAC="${FRAC:-4}"
ACC_STOP="${ACC_STOP:-0}"
DEVICE="${DEVICE:-cuda}"
L14_DEVICE="${L14_DEVICE:-cpu}"      # 8 GB: L/14 on CPU; use cuda if you have more VRAM
SEED="${SEED:-42}"
mkdir -p "$OUT_DIR" "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"

echo "python : $PY"
echo "data   : $DATA"
echo "classes: $CLASSES"
echo "out    : $OUT_DIR"

for MODEL in $MODELS; do
    TAG="${MODEL//\//}"                 # ViT-B/16 -> ViT-B16
    OUT_NAME="far_${TAG}.pt"
    OUT_PATH="$OUT_DIR/$OUT_NAME"
    DEV="$DEVICE"
    [ "$MODEL" = "ViT-L/14" ] && DEV="$L14_DEVICE"

    if [ -f "$OUT_PATH" ]; then
        echo "[skip] $OUT_PATH exists"
        continue
    fi

    LOG="$LOG_DIR/far_${TAG}_${STAMP}.log"
    echo
    echo "════════ FaR $MODEL  device=$DEV  n_samples=$NSAMPLES  max_far=$MAX_FAR ════════"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" "$HERE/far_clip/far_clip.py" \
            --model "$MODEL" \
            --data-root "$DATA" \
            --classes-file "$CLASSES" \
            --n-samples "$NSAMPLES" \
            --max-far "$MAX_FAR" \
            --div-fac "$DIV_FAC" \
            --frac-size "$FRAC" \
            --acc-drop-stop "$ACC_STOP" \
            --device "$DEV" \
            --seed "$SEED" \
            --out-dir "$OUT_DIR" \
            --out-name "$OUT_NAME" 2>&1 | tee "$LOG"
    rc="${PIPESTATUS[0]}"
    if [ "$rc" -ne 0 ]; then
        echo "ERROR: FaR failed for $MODEL — see $LOG"
        exit "$rc"
    fi
    echo "saved: $OUT_PATH"
    echo "cfg  : ${OUT_PATH%.pt}_far_cfg.json"
    echo "log  : $LOG"
done

echo
echo "Done."
ls -lh "$OUT_DIR"/far_*.pt 2>/dev/null || true

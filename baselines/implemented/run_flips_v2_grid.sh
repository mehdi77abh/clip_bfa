#!/usr/bin/env bash
# run_flips_v2_grid.sh — run Flip-S v2 on the four requested cells:
#
#   ViT-B/16 x ImageNet1k   target 291 (lion)
#   ViT-L/14 x ImageNet1k   target 291 (lion)
#   ViT-B/16 x Caltech101   target 97  (wild cat)
#   ViT-L/14 x Caltech101   target 97  (wild cat)
#
# Flip-S v2 is a standalone runner, not part of run_method.py /
# run_trojvit_proflip.sh.  This script only wraps flip_s_clip_v2.py.  It does
# NOT write attack_state.pt and does NOT feed implemented/evaluate.py.
#
# Usage
# -----
#   cd /workspace/clip_bfa/baselines/implemented
#   bash run_flips_v2_grid.sh
#
#   STAGE=attack bash run_flips_v2_grid.sh       # reuse existing trigger pkls
#   STAGE=trigger bash run_flips_v2_grid.sh      # trigger only
#   ONLY_MODEL='ViT-B/16' bash run_flips_v2_grid.sh
#   ONLY_DATASET=Caltech101 bash run_flips_v2_grid.sh
#   DRY_RUN=1 bash run_flips_v2_grid.sh          # print commands only
#   CONTINUE=0 bash run_flips_v2_grid.sh         # stop on first failure
#   PYTHON=/opt/miniforge3/envs/vlm_attack/bin/python bash run_flips_v2_grid.sh
#
# Environment
# -----------
#   DATA_ROOT       dataset root (default: <repo>/data)
#   VAL_IMAGENET    ImageNet val dir (default: $DATA_ROOT/imagenet/val)
#   VAL_CALTECH     Caltech dir with exactly 101 class dirs, no
#                   BACKGROUND_Google (default: .../101_ObjectCategories_no_bg)
#   CLASSES_IMAGENET / CLASSES_CALTECH
#   TARGET_IMAGENET (default 291) / TARGET_CALTECH (default 97)
#   STAGE           all | trigger | attack (default all)
#   ONLY_MODEL      ViT-B/16 | ViT-L/14
#   ONLY_DATASET    ImageNet1k | Caltech101
#   LOG_DIR         log directory (default: ./logs_flips_v2/<timestamp>)
#   DRY_RUN         1 = print commands, do not run
#   CONTINUE        1 = keep going after a failed cell (default 1)
#
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

die() { echo "ERROR: $*" >&2; exit 1; }

# Interpreter resolution: find a Python that already has the attack deps.
# You normally do not need to set anything: the script checks the active
# python/python3 first, then every conda env it can see.
python_has_deps() {
  local p="$1"
  [[ -x "$p" ]] || return 1
  "$p" - <<'PY' >/dev/null 2>&1
import importlib
for name in ("torch", "torchvision", "clip", "bitsandbytes", "bitstring"):
    importlib.import_module(name)
PY
}

declare -a CANDIDATES=()
declare -A SEEN_PY=()
add_candidate() {
  local p="$1"
  [[ -n "$p" ]] || return 0
  p="$(command -v "$p" 2>/dev/null || true)"
  [[ -n "$p" && -x "$p" ]] || return 0
  [[ -n "${SEEN_PY[$p]:-}" ]] && return 0
  SEEN_PY[$p]=1
  CANDIDATES+=("$p")
}

[[ -n "${PYTHON:-}" ]] && add_candidate "$PYTHON"
add_candidate python
add_candidate python3
[[ -n "${CONDA_PREFIX:-}" ]] && add_candidate "$CONDA_PREFIX/bin/python"
for base in "$HOME/miniconda3" "$HOME/anaconda3" \
            "/opt/miniforge3" "/opt/conda"; do
  for p in "$base"/envs/*/bin/python; do
    [[ -e "$p" ]] && add_candidate "$p"
  done
done

PY=""
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  PY="${PYTHON:-$(command -v python 2>/dev/null || command -v python3 2>/dev/null || true)}"
  [[ -n "$PY" ]] || die "Python not found"
  PY="$(command -v "$PY" 2>/dev/null || true)"
else
  for p in "${CANDIDATES[@]}"; do
    if python_has_deps "$p"; then
      PY="$p"
      break
    fi
  done
fi

if [[ -z "$PY" ]]; then
  echo "No Python with torch/torchvision/clip/bitsandbytes/bitstring found." >&2
  echo "Tested:" >&2
  for p in "${CANDIDATES[@]}"; do echo "  - $p" >&2; done
  echo >&2
  echo "Missing in the first candidate:" >&2
  if [[ "${#CANDIDATES[@]}" -gt 0 ]]; then
    "${CANDIDATES[0]}" - <<'PY' >&2 || true
import importlib, sys
print(f"  Python: {sys.executable}")
for name in ("torch", "torchvision", "clip", "bitsandbytes", "bitstring"):
    try:
        importlib.import_module(name)
        print(f"  OK   {name}")
    except Exception as exc:
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
PY
  fi
  die "Install the missing packages in the active env, or set PYTHON=/path/to/python"
fi

STAGE="${STAGE:-all}"
DRY_RUN="${DRY_RUN:-0}"
CONTINUE="${CONTINUE:-1}"

TARGET_IMAGENET="${TARGET_IMAGENET:-291}"
TARGET_CALTECH="${TARGET_CALTECH:-97}"

DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
CLASSES_DIR="${CLASSES_DIR:-$REPO_ROOT/baselines/implemented/class_texts}"

CLASSES_IMAGENET="${CLASSES_IMAGENET:-$CLASSES_DIR/imagenet1k_classes.txt}"
CLASSES_CALTECH="${CLASSES_CALTECH:-$CLASSES_DIR/caltech101_classes.txt}"

VAL_IMAGENET="${VAL_IMAGENET:-$DATA_ROOT/imagenet/val}"
VAL_CALTECH="${VAL_CALTECH:-$DATA_ROOT/caltech101/101_ObjectCategories_no_bg}"

TRIGGER_DIR="$HERE/trigger"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ── sanity checks ────────────────────────────────────────────────────────
[[ "$STAGE" =~ ^(all|trigger|attack)$ ]] || \
  die "STAGE must be all|trigger|attack (got '$STAGE')"

[[ -f "$HERE/flip_s_clip_v2.py" ]] || die "missing $HERE/flip_s_clip_v2.py"
[[ -d "$VAL_IMAGENET" ]] || die "ImageNet valdir not found: $VAL_IMAGENET"
[[ -f "$CLASSES_IMAGENET" ]] || \
  die "ImageNet classnames not found: $CLASSES_IMAGENET"
[[ -f "$CLASSES_CALTECH" ]] || \
  die "Caltech classnames not found: $CLASSES_CALTECH"

if [[ "$DRY_RUN" != "1" ]]; then
  "$PY" - <<'PY' || die "'$PY' is missing dependencies (see list above)."
import importlib
import sys

mods = ["torch", "torchvision", "clip", "bitsandbytes", "bitstring"]
missing = []
for name in mods:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name} ({type(exc).__name__}: {exc})")

print(f"Python: {sys.executable}")
if missing:
    print("Missing packages:")
    for item in missing:
        print(f"  - {item}")
    raise SystemExit(1)
print("Dependencies: OK")
PY
fi

# ── Caltech: exactly 101 classes, no BACKGROUND_Google ───────────────────
caltech_count() {
  find "$1" -mindepth 1 -maxdepth 1 \( -type d -o -type l \) \
    -printf '%f\n' 2>/dev/null | wc -l
}

if [[ ! -d "$VAL_CALTECH" ]]; then
  CAL_SRC=""
  for cand in \
      "$DATA_ROOT/caltech101/101_ObjectCategories" \
      "$DATA_ROOT/caltech-101/caltech-101/101_ObjectCategories" \
      "$DATA_ROOT/caltech101/caltech101/101_ObjectCategories"; do
    if [[ -d "$cand" ]]; then CAL_SRC="$cand"; break; fi
  done
  [[ -n "$CAL_SRC" ]] || \
    die "cannot find Caltech 101_ObjectCategories under $DATA_ROOT"

  echo "[setup] creating $VAL_CALTECH (101 symlinks, no BACKGROUND_Google)"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[setup] [dry] would symlink from $CAL_SRC"
  else
    mkdir -p "$VAL_CALTECH"
    for d in "$CAL_SRC"/*; do
      b="$(basename "$d")"
      [[ "$b" == "BACKGROUND_Google" ]] && continue
      [[ -d "$d" ]] || continue
      ln -sfn "$d" "$VAL_CALTECH/$b"
    done
  fi
fi

if [[ "$DRY_RUN" != "1" ]]; then
  n_cal="$(caltech_count "$VAL_CALTECH")"
  [[ "$n_cal" -eq 101 ]] || \
    die "$VAL_CALTECH has $n_cal class entries; expected exactly 101"
  if find "$VAL_CALTECH" -mindepth 1 -maxdepth 1 \
      \( -type d -o -type l \) -printf '%f\n' | grep -qx 'BACKGROUND_Google'; then
    die "$VAL_CALTECH contains BACKGROUND_Google; v2 would see 102 labels"
  fi
fi

mkdir -p "$TRIGGER_DIR"
LOGDIR="${LOG_DIR:-$HERE/logs_flips_v2/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOGDIR"

echo "============================================================"
echo "Flip-S v2 grid"
echo "  python   : $PY"
echo "  stage    : $STAGE"
echo "  data     : $DATA_ROOT"
echo "  ImageNet : $VAL_IMAGENET  target=$TARGET_IMAGENET"
echo "  Caltech  : $VAL_CALTECH  target=$TARGET_CALTECH"
echo "  logs     : $LOGDIR"
echo "  dry run  : $DRY_RUN"
echo "============================================================"

ok=()
failed=()
idx=0

run_one() {
  local model="$1" dataset="$2" target="$3" valdir="$4" classes="$5"
  local tag="${model//\//-}"
  local pkl="$TRIGGER_DIR/${tag}-c${target}-trigger-int8.pkl"
  local log="$LOGDIR/$(printf '%02d' "$idx")_${dataset}_${tag}_c${target}.log"
  local -a cmd

  echo
  echo "=== [$idx] $model / $dataset / target=$target"
  echo "    trigger: $pkl"

  if [[ "$STAGE" == "attack" && ! -f "$pkl" ]]; then
    echo "    SKIP: --stage attack but trigger pkl is missing"
    echo "          run with STAGE=all (or STAGE=trigger) first"
    failed+=("$model|$dataset|missing trigger")
    return 1
  fi

  cmd=(
    "$PY" "$HERE/flip_s_clip_v2.py"
    --model "$model"
    --head zeroshot
    --target-class "$target"
    --valdir "$valdir"
    --classnames "$classes"
    --stage "$STAGE"
  )

  printf '    '
  printf '%q ' "${cmd[@]}"
  echo

  if [[ "$DRY_RUN" == "1" ]]; then
    ok+=("$model|$dataset")
    return 0
  fi

  "${cmd[@]}" 2>&1 | tee "$log"
  local rc="${PIPESTATUS[0]}"
  if [[ "$rc" -eq 0 ]]; then
    echo "    OK ($log)"
    ok+=("$model|$dataset")
    return 0
  fi

  echo "    FAILED rc=$rc ($log)"
  failed+=("$model|$dataset|rc=$rc")
  return 1
}

for model in "ViT-B/16" "ViT-L/14"; do
  if [[ -n "${ONLY_MODEL:-}" && "$model" != "$ONLY_MODEL" ]]; then
    continue
  fi

  if [[ -z "${ONLY_DATASET:-}" || "$ONLY_DATASET" == "ImageNet1k" ]]; then
    idx=$((idx + 1))
    run_one "$model" "ImageNet1k" "$TARGET_IMAGENET" \
      "$VAL_IMAGENET" "$CLASSES_IMAGENET" || {
        [[ "$CONTINUE" == "1" ]] || exit 1
      }
  fi

  if [[ -z "${ONLY_DATASET:-}" || "$ONLY_DATASET" == "Caltech101" ]]; then
    idx=$((idx + 1))
    run_one "$model" "Caltech101" "$TARGET_CALTECH" \
      "$VAL_CALTECH" "$CLASSES_CALTECH" || {
        [[ "$CONTINUE" == "1" ]] || exit 1
      }
  fi
done

echo
echo "============================================================"
echo "Summary"
echo "  OK     : ${#ok[@]}"
for x in "${ok[@]}"; do echo "    + $x"; done
echo "  FAILED : ${#failed[@]}"
for x in "${failed[@]}"; do echo "    - $x"; done
echo "  Logs   : $LOGDIR"
echo "  Triggers: $TRIGGER_DIR"
echo "============================================================"

[[ "${#failed[@]}" -eq 0 ]]

#!/usr/bin/env bash
# flips_fixed_trigger.sh — Flip-S Stage B on a generated proposed trigger.
#
# For each model/dataset cell:
#   1) reuse an existing trigger.pt + trigger_meta.json when one matches
#      (default), otherwise proposed_trigger.py generates one
#   2) flip_s_clip_v2.py --stage attack --trigger-path ... runs ONLY the
#      Flip-S bit-flip search (Stage A is skipped).
#
# Default cells:
#   ViT-B/16 x ImageNet1k   target 291 (lion)
#   ViT-L/14 x ImageNet1k   target 291 (lion)
#   ViT-B/16 x Caltech101   target 97  (wild cat)
#   ViT-L/14 x Caltech101   target 97  (wild cat)
#
# Default trigger size: 16 for both models (center additive patch).
#
# Usage
# -----
#   cd /workspace/clip_bfa/baselines/implemented
#   bash flips_fixed_trigger.sh          # both models, size 16
#
#   TRIGGER_SIZE=16 bash flips_fixed_trigger.sh
#   TRIGGER_SIZES="16 20" bash flips_fixed_trigger.sh   # optional: both sizes
#   bash flips_fixed_trigger.sh --trigger-sizes "16 20"
#
#   STAGE=trigger bash flips_fixed_trigger.sh
#       generate the proposed triggers only (unless a matching one exists).
#
#   STAGE=attack GEN_TRIGGERS=0 bash flips_fixed_trigger.sh
#       reuse existing triggers only; fail if one is missing.
#
#   TRIGGER_PATH=results/fixed_trigger/ViT-B16/ImageNet1k/s42 \
#     ONLY_MODEL='ViT-B/16' ONLY_DATASET=ImageNet1k STAGE=attack \
#     bash flips_fixed_trigger.sh
#       force one specific saved trigger (from run_fixed_trigger.sh).
#
#   ONLY_MODEL='ViT-B/16' ONLY_DATASET=Caltech101 \
#     TRIGGER_SIZES="16 20" bash flips_fixed_trigger.sh
#
#   DRY_RUN=1 bash flips_fixed_trigger.sh
#   CONTINUE=0 bash flips_fixed_trigger.sh
#   PYTHON=/path/to/python bash flips_fixed_trigger.sh
#
# Environment
# -----------
#   DATA_ROOT         dataset root (default: <repo>/data)
#   VAL_IMAGENET      ImageNet val dir (default: $DATA_ROOT/imagenet/val)
#   VAL_CALTECH       Caltech dir with exactly 101 class dirs, no
#                     BACKGROUND_Google (default: .../101_ObjectCategories_no_bg)
#   CLASSES_IMAGENET / CLASSES_CALTECH
#   TARGET_IMAGENET   (default 291)
#   TARGET_CALTECH    (default 97)
#   STAGE             all | trigger | attack (default all)
#   ONLY_MODEL        ViT-B/16 | ViT-L/14
#   ONLY_DATASET      ImageNet1k | Caltech101
#   LOG_DIR           log directory (default: ./logs_flips_fixed/<timestamp>)
#   DRY_RUN           1 = print commands, do not run
#   CONTINUE          1 = keep going after a failed cell (default 1)
#
# Fixed trigger options
# ---------------------
#   TRIGGER_SIZE      single size, e.g. 16
#   TRIGGER_SIZES     list, e.g. "16 20" (default: "16")
#   TRIGGER_ROOT      output root (default: ./results/fixed_trigger)
#   TRIGGER_TYPE      center_add | corner_add | opacity | replace
#                     (default center_add)
#   TRIGGER_LOCATION  center | top_left | top_right | bottom_left |
#                     bottom_right (default center)
#   TRIGGER_SURFACE   encoder | full | proj (default encoder, matches Flip-S)
#   TRIGGER_SEED      proposed trigger seed (default 42)
#   TRIGGER_PATH      explicit trigger dir/file; bypasses auto-discovery
#   REUSE_TRIGGER     1 = load a matching saved trigger before generating
#                     (default 1)
#   REUSE_ANY         1 = if no exact size/location/surface match exists,
#                     reuse any saved trigger for the same model/dataset/
#                     target (default 1); set 0 to require an exact match
#   GEN_TRIGGERS      1 = generate when no matching trigger is found
#                     (default 1); set 0 to forbid generation
#
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

die() { echo "ERROR: $*" >&2; exit 1; }

# ── Python with the attack dependencies ──────────────────────────────────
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
  die "Install the missing packages, or set PYTHON=/path/to/python"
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

TRIGGER_SIZE="${TRIGGER_SIZE:-}"
TRIGGER_SIZES="${TRIGGER_SIZES:-}"
TRIGGER_ROOT="${TRIGGER_ROOT:-$HERE/results/fixed_trigger}"
TRIGGER_TYPE="${TRIGGER_TYPE:-center_add}"
TRIGGER_LOCATION="${TRIGGER_LOCATION:-center}"
TRIGGER_SURFACE="${TRIGGER_SURFACE:-encoder}"
TRIGGER_SEED="${TRIGGER_SEED:-42}"
TRIGGER_PATH="${TRIGGER_PATH:-}"
REUSE_TRIGGER="${REUSE_TRIGGER:-1}"
REUSE_ANY="${REUSE_ANY:-1}"
GEN_TRIGGERS="${GEN_TRIGGERS:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --trigger-size)
      [[ $# -ge 2 ]] || die "--trigger-size needs a value"
      TRIGGER_SIZE="$2"; shift 2 ;;
    --trigger-sizes)
      [[ $# -ge 2 ]] || die "--trigger-sizes needs a value"
      TRIGGER_SIZES="$2"; shift 2 ;;
    --trigger-root)
      [[ $# -ge 2 ]] || die "--trigger-root needs a value"
      TRIGGER_ROOT="$2"; shift 2 ;;
    --trigger-type)
      [[ $# -ge 2 ]] || die "--trigger-type needs a value"
      TRIGGER_TYPE="$2"; shift 2 ;;
    --trigger-location)
      [[ $# -ge 2 ]] || die "--trigger-location needs a value"
      TRIGGER_LOCATION="$2"; shift 2 ;;
    --trigger-surface)
      [[ $# -ge 2 ]] || die "--trigger-surface needs a value"
      TRIGGER_SURFACE="$2"; shift 2 ;;
    --trigger-seed)
      [[ $# -ge 2 ]] || die "--trigger-seed needs a value"
      TRIGGER_SEED="$2"; shift 2 ;;
    --trigger-path)
      [[ $# -ge 2 ]] || die "--trigger-path needs a value"
      TRIGGER_PATH="$2"; shift 2 ;;
    --reuse-trigger)
      REUSE_TRIGGER=1; shift ;;
    --no-reuse-trigger)
      REUSE_TRIGGER=0; shift ;;
    --reuse-any)
      REUSE_ANY=1; shift ;;
    --no-reuse-any)
      REUSE_ANY=0; shift ;;
    --no-gen-triggers)
      GEN_TRIGGERS=0; shift ;;
    -h|--help)
      sed -n '1,110p' "$0"; exit 0 ;;
    *)
      die "unknown argument: $1" ;;
  esac
done

# Default size: 16 for both models.  TRIGGER_SIZE overrides the list.
if [[ -z "$TRIGGER_SIZE" && -z "$TRIGGER_SIZES" ]]; then
  TRIGGER_SIZES="16"
fi
TRIGGER_SIZES="${TRIGGER_SIZES//,/ }"

declare -a SIZES=()
if [[ -n "$TRIGGER_SIZES" ]]; then
  read -r -a SIZES <<< "$TRIGGER_SIZES"
elif [[ -n "$TRIGGER_SIZE" ]]; then
  SIZES=("$TRIGGER_SIZE")
fi
[[ ${#SIZES[@]} -gt 0 ]] || die "no trigger size selected"

for s in "${SIZES[@]}"; do
  [[ "$s" =~ ^[0-9]+$ ]] || die "trigger size must be an integer: '$s'"
  (( s > 0 )) || die "trigger size must be > 0: '$s'"
done

[[ "$GEN_TRIGGERS" =~ ^[01]$ ]] || die "GEN_TRIGGERS must be 0 or 1"
[[ "$REUSE_TRIGGER" =~ ^[01]$ ]] || die "REUSE_TRIGGER must be 0 or 1"
[[ "$REUSE_ANY" =~ ^[01]$ ]] || die "REUSE_ANY must be 0 or 1"

case "$TRIGGER_TYPE" in
  center_add|corner_add|opacity|replace) ;;
  *) die "TRIGGER_TYPE must be center_add|corner_add|opacity|replace" ;;
esac
case "$TRIGGER_LOCATION" in
  center|top_left|top_right|bottom_left|bottom_right) ;;
  *) die "TRIGGER_LOCATION must be center|top_left|top_right|bottom_left|bottom_right" ;;
esac
case "$TRIGGER_SURFACE" in
  encoder|full|proj) ;;
  *) die "TRIGGER_SURFACE must be encoder|full|proj" ;;
esac

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ── sanity checks ────────────────────────────────────────────────────────
[[ "$STAGE" =~ ^(all|trigger|attack)$ ]] || \
  die "STAGE must be all|trigger|attack (got '$STAGE')"

[[ -f "$HERE/flip_s_clip_v2.py" ]] || die "missing $HERE/flip_s_clip_v2.py"
[[ -f "$HERE/proposed_trigger.py" ]] || die "missing $HERE/proposed_trigger.py"
[[ -f "$HERE/trigger_io.py" ]] || die "missing $HERE/trigger_io.py"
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

LOGDIR="${LOG_DIR:-$HERE/logs_flips_fixed/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOGDIR" "$TRIGGER_ROOT"

echo "============================================================"
echo "Flip-S fixed-trigger grid"
echo "  python   : $PY"
echo "  stage    : $STAGE"
echo "  data     : $DATA_ROOT"
echo "  ImageNet : $VAL_IMAGENET  target=$TARGET_IMAGENET"
echo "  Caltech  : $VAL_CALTECH  target=$TARGET_CALTECH"
echo "  sizes    : ${SIZES[*]}"
echo "  trigger  : $TRIGGER_TYPE @ $TRIGGER_LOCATION  surface=$TRIGGER_SURFACE"
echo "  seed     : $TRIGGER_SEED"
echo "  trig root: $TRIGGER_ROOT  gen=$GEN_TRIGGERS  reuse=$REUSE_TRIGGER/$REUSE_ANY"
echo "  trig path: ${TRIGGER_PATH:-<auto>}"
echo "  logs     : $LOGDIR"
echo "  dry run  : $DRY_RUN"
echo "============================================================"

ok=()
failed=()
idx=0

# Check trigger_meta.json against the requested cell.  mode="full" also
# requires the same size/location/surface; mode="core" only checks
# model/dataset/target (used for an explicit TRIGGER_PATH).
trigger_meta_ok() {
  local dir="$1" model="$2" dataset="$3" target="$4"
  local size="$5" location="$6" surface="$7" mode="$8"
  local pdir="$dir"
  [[ -f "$pdir" ]] && pdir="$(dirname "$pdir")"
  [[ -f "$pdir/trigger.pt" && -f "$pdir/trigger_meta.json" ]] || return 1
  "$PY" - "$pdir/trigger_meta.json" "$model" "$dataset" "$target" \
         "$size" "$location" "$surface" "$mode" <<'PY'
import json
import sys

mp, model, dataset, target, size, location, surface, mode = sys.argv[1:9]
try:
    m = json.load(open(mp))
    core = (
        str(m.get("model")) == model
        and str(m.get("dataset")) == dataset
        and int(m.get("target_cls", -1)) == int(target)
    )
    full = (
        int(m.get("size", -1)) == int(size)
        and str(m.get("location")) == location
        and str(m.get("surface_scope")) == surface
    )
    ok = core and (full if mode == "full" else True)
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}

run_one() {
  local model="$1" dataset="$2" target="$3" valdir="$4" classes="$5" size="$6"
  local tag="${model//\//-}"          # ViT-B-16 (safe for logs)
  local model_key="${model//\//}"     # ViT-B16  (trigger dir)
  local trig_dir=""
  local found=""
  local taglog
  taglog="$(printf '%02d' "$idx")_${dataset}_${tag}_c${target}_sz${size}"
  local trig_log="$LOGDIR/${taglog}_trigger.log"
  local log="$LOGDIR/${taglog}.log"

  echo
  echo "=== [$idx] $model / $dataset / target=$target / trigger-size=$size"

  # ── find an existing trigger ─────────────────────────────────────────
  if [[ -n "$TRIGGER_PATH" ]]; then
    # Explicit path: trust the caller, but still require the right cell.
    if trigger_meta_ok "$TRIGGER_PATH" "$model" "$dataset" "$target" \
        "$size" "$TRIGGER_LOCATION" "$TRIGGER_SURFACE" core; then
      found="$TRIGGER_PATH"
    else
      echo "    ERROR: TRIGGER_PATH does not match model/dataset/target"
      echo "           TRIGGER_PATH=$TRIGGER_PATH"
      failed+=("$model|$dataset|sz=$size|TRIGGER_PATH mismatch")
      return 1
    fi
  elif [[ "$REUSE_TRIGGER" == "1" ]]; then
    # Prefer the trigger already produced by run_fixed_trigger.sh (s42),
    # then the size-specific paths written by this script.
    local -a cands=(
      "$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}"
      "$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}_sz${size}_${TRIGGER_LOCATION}"
      "$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}_sz${size}_${TRIGGER_LOCATION}_${TRIGGER_SURFACE}"
      "$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}_sz${size}"
      "$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}_${TRIGGER_LOCATION}"
    )
    local cand
    for cand in "${cands[@]}"; do
      if trigger_meta_ok "$cand" "$model" "$dataset" "$target" \
          "$size" "$TRIGGER_LOCATION" "$TRIGGER_SURFACE" full; then
        found="$cand"
        break
      fi
    done

    # No exact size/location/surface match: optionally reuse an existing
    # trigger for the same model/dataset/target (e.g. the 14px full-surface
    # trigger from run_fixed_trigger.sh) instead of regenerating.
    if [[ -z "$found" && "$REUSE_ANY" == "1" ]]; then
      for cand in "${cands[@]}"; do
        if trigger_meta_ok "$cand" "$model" "$dataset" "$target" \
            "$size" "$TRIGGER_LOCATION" "$TRIGGER_SURFACE" core; then
          found="$cand"
          break
        fi
      done
    fi
  fi

  if [[ -n "$found" ]]; then
    trig_dir="$found"
    if trigger_meta_ok "$found" "$model" "$dataset" "$target" \
        "$size" "$TRIGGER_LOCATION" "$TRIGGER_SURFACE" full; then
      echo "    [reuse] $trig_dir"
    else
      echo "    [reuse] $trig_dir"
      echo "            (existing trigger differs from requested size/location/surface)"
    fi
  else
    trig_dir="$TRIGGER_ROOT/$model_key/$dataset/s${TRIGGER_SEED}_sz${size}_${TRIGGER_LOCATION}"
    echo "    [generate] $trig_dir"

    if [[ "$GEN_TRIGGERS" == "1" && ( "$STAGE" == "all" || "$STAGE" == "trigger" ) ]]; then
      local -a tcmd=(
        "$PY" "$HERE/proposed_trigger.py"
        --model "$model"
        --dataset "$dataset"
        --seed "$TRIGGER_SEED"
        --target-cls "$target"
        --surface "$TRIGGER_SURFACE"
        --trigger-type "$TRIGGER_TYPE"
        --trigger-size "$size"
        --trigger-location "$TRIGGER_LOCATION"
        --out "$trig_dir"
      )

      printf '    '
      printf '%q ' "${tcmd[@]}"
      echo

      if [[ "$DRY_RUN" == "1" ]]; then
        :
      else
        "${tcmd[@]}" 2>&1 | tee "$trig_log"
        local trc="${PIPESTATUS[0]}"
        if [[ "$trc" -ne 0 ]]; then
          echo "    TRIGGER FAILED rc=$trc ($trig_log)"
          failed+=("$model|$dataset|sz=$size|trigger rc=$trc")
          return 1
        fi
      fi

      if [[ "$STAGE" == "trigger" ]]; then
        echo "    OK trigger only ($trig_log)"
        ok+=("$model|$dataset|sz=$size|trigger")
        return 0
      fi
    fi
  fi

  if [[ "$STAGE" == "trigger" ]]; then
    if [[ -n "$found" ]]; then
      echo "    OK reuse trigger ($trig_dir)"
      ok+=("$model|$dataset|sz=$size|reuse")
      return 0
    fi
    echo "    SKIP: STAGE=trigger and no trigger was generated/reused"
    failed+=("$model|$dataset|sz=$size|trigger missing")
    return 1
  fi

  if [[ "$DRY_RUN" != "1" && ! -e "$trig_dir" ]]; then
    echo "    SKIP: trigger path is missing: $trig_dir"
    echo "          run with STAGE=all (or STAGE=trigger) first"
    failed+=("$model|$dataset|sz=$size|missing trigger")
    return 1
  fi

  local -a cmd=(
    "$PY" "$HERE/flip_s_clip_v2.py"
    --model "$model"
    --head zeroshot
    --target-class "$target"
    --valdir "$valdir"
    --classnames "$classes"
    --stage attack
    --trigger-path "$trig_dir"
  )

  printf '    '
  printf '%q ' "${cmd[@]}"
  echo

  if [[ "$DRY_RUN" == "1" ]]; then
    ok+=("$model|$dataset|sz=$size")
    return 0
  fi

  "${cmd[@]}" 2>&1 | tee "$log"
  local rc="${PIPESTATUS[0]}"
  if [[ "$rc" -eq 0 ]]; then
    echo "    OK ($log)"
    ok+=("$model|$dataset|sz=$size")
    return 0
  fi

  echo "    FAILED rc=$rc ($log)"
  failed+=("$model|$dataset|sz=$size|rc=$rc")
  return 1
}

run_cell() {
  local model="$1" dataset="$2" target="$3" valdir="$4" classes="$5"
  local size
  for size in "${SIZES[@]}"; do
    idx=$((idx + 1))
    run_one "$model" "$dataset" "$target" "$valdir" "$classes" "$size" || {
      [[ "$CONTINUE" == "1" ]] || exit 1
    }
  done
}

for model in "ViT-B/16" "ViT-L/14"; do
  if [[ -n "${ONLY_MODEL:-}" && "$model" != "$ONLY_MODEL" ]]; then
    continue
  fi

  if [[ -z "${ONLY_DATASET:-}" || "$ONLY_DATASET" == "ImageNet1k" ]]; then
    run_cell "$model" "ImageNet1k" "$TARGET_IMAGENET" \
      "$VAL_IMAGENET" "$CLASSES_IMAGENET"
  fi

  if [[ -z "${ONLY_DATASET:-}" || "$ONLY_DATASET" == "Caltech101" ]]; then
    run_cell "$model" "Caltech101" "$TARGET_CALTECH" \
      "$VAL_CALTECH" "$CLASSES_CALTECH"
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
echo "  Triggers: $TRIGGER_ROOT"
echo "============================================================"

[[ "${#failed[@]}" -eq 0 ]]

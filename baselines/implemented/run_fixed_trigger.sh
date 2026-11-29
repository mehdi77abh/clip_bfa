#!/usr/bin/env bash
# run_fixed_trigger.sh — shared Phase-1 trigger + ProFlip/TrojViT comparison.
#
# Grid (12 units):
#   4 triggers : {ViT-B/16, ViT-L/14} x {Caltech101, ImageNet1k}
#   8 attacks  : {proflip, trojvit} on each trigger
#   seed 42; Caltech101 target 97, ImageNet1k target 291.
#
# The trigger is generated once per cell by `proposed_trigger.py` (proposed
# Phase-1 recipe) on the same int8 surface the attacks use, then ProFlip and
# TrojViT load it unchanged with `--trigger-path`. Trigger-only ASR/CACC is
# recorded in `trigger_meta.json` and re-measured by each attack.
#
# Usage (cloud: activate the conda env first):
#   cd .../clip_bfa/baselines/implemented
#   conda activate vlm_attack
#   bash run_fixed_trigger.sh
#
#   DRY_RUN=1 bash run_fixed_trigger.sh          # print commands, load nothing
#   RESUME=0 bash run_fixed_trigger.sh           # redo completed units
#   ONLY_MODEL='ViT-B/16' ONLY_DATASET=Caltech101 bash run_fixed_trigger.sh
#   ONLY_METHOD=proflip bash run_fixed_trigger.sh
#   EVAL_N=1000 bash run_fixed_trigger.sh
#   PAPER_NATIVE=1 bash run_fixed_trigger.sh     # ProFlip 94/100, TrojViT 1000
#   SURFACE=proj bash run_fixed_trigger.sh       # proj-only victim/trigger
#   DATA_ROOT=/path/to/clip_bfa/data bash run_fixed_trigger.sh
#
# Outputs:
#   results/fixed_trigger/<model>/<dataset>/s42/          trigger.pt + meta
#   results/fixed_trigger/<method>/<model>/<dataset>/s42/ attack_state.pt,
#                                                         eval.json, run.log
#   results/fixed_trigger/summary_fixed_trigger.csv
#   logs_fixed_trigger/<timestamp>/*.log

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

PY="${PYTHON:-python}"
SPLIT="${SPLIT:-$HERE/data_split.json}"
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
EVAL_N="${EVAL_N:-2000}"
RESUME="${RESUME:-1}"
DRY_RUN="${DRY_RUN:-0}"
ONLY_MODEL="${ONLY_MODEL:-}"
ONLY_DATASET="${ONLY_DATASET:-}"
ONLY_METHOD="${ONLY_METHOD:-}"          # proflip | trojvit | "" (both)
OUT_ROOT="${OUT_ROOT:-$HERE/results/fixed_trigger}"
LOGS="${LOGS:-$HERE/logs_fixed_trigger/$(date +%Y%m%d_%H%M%S)}"
SUMMARY="${SUMMARY:-$OUT_ROOT/summary_fixed_trigger.csv}"

# ── victim / trigger surface (must match for the fingerprint check) ──
SURFACE="${SURFACE:-full}"              # full | proj
TRIG_SURFACE="${TRIG_SURFACE:-$SURFACE}"
case "$SURFACE" in
  full) PF_SURFACE="full"; TV_QUANT="surface" ;;
  proj) PF_SURFACE="proj"; TV_QUANT="proj" ;;
  *)
    echo "ERROR: SURFACE must be 'full' or 'proj' (got '$SURFACE')" >&2
    exit 2 ;;
esac

# ── budgets: suite push-98/200 by default, paper-native with PAPER_NATIVE=1 ──
if [[ "${PAPER_NATIVE:-0}" == "1" ]]; then
  ASR_TARGET="${ASR_TARGET:-94}"
  N_MAX="${N_MAX:-100}"
  MAX_FLIPS="${MAX_FLIPS:-1000}"
else
  ASR_TARGET="${ASR_TARGET:-98}"
  N_MAX="${N_MAX:-200}"
  MAX_FLIPS="${MAX_FLIPS:-200}"
fi

# ── per-model batch defaults (same as run_trojvit_proflip.sh) ──
batch_defaults() {
  case "$1" in
    "ViT-B/16")
      tb="${TB_B:-32}"; ttb="${TTB_B:-32}"; p2b="${P2B_B:-64}"
      pb="${PB_B:-16}"; eb="${EB_B:-64}" ;;
    "ViT-L/14")
      tb="${TB_L:-16}"; ttb="${TTB_L:-16}"; p2b="${P2B_L:-32}"
      pb="${PB_L:-8}"; eb="${EB_L:-32}" ;;
    *)
      echo "ERROR: no batch defaults for model '$1'" >&2; return 1 ;;
  esac
}

model_tag() {
  case "$1" in
    "ViT-B/16") echo "ViT-B16" ;;
    "ViT-L/14") echo "ViT-L14" ;;
    *) echo "${1//\//_}" ;;
  esac
}

FAILED=()
TOTAL_TRIG=0
TOTAL_RUNS=0

run_logged() {
  local log="$1"; shift
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '  [dry] '; printf '%q ' "$@"; printf '\n'
    return 0
  fi
  mkdir -p "$(dirname "$log")"
  {
    printf '$ '; printf '%q ' "$@"; printf '\n'
  } >> "$log"
  if "$@" >> "$log" 2>&1; then
    return 0
  fi
  local rc=$?
  echo "  FAILED (rc=$rc) — see $log" >&2
  FAILED+=("$log")
  return "$rc"
}

selected() {
  local model="$1" dataset="$2"
  [[ -z "$ONLY_MODEL" || "$ONLY_MODEL" == "$model" ]] || return 1
  [[ -z "$ONLY_DATASET" || "$ONLY_DATASET" == "$dataset" ]] || return 1
}

method_selected() {
  local method="$1"
  [[ -z "$ONLY_METHOD" || "$ONLY_METHOD" == "$method" ]]
}

trigger_ready() {
  [[ -f "$1/trigger.pt" && -f "$1/trigger_meta.json" ]]
}

TARGETS=("Caltech101:97" "ImageNet1k:291")
MODELS=("ViT-B/16" "ViT-L/14")

for m in "${MODELS[@]}"; do
  for pair in "${TARGETS[@]}"; do
    d="${pair%%:*}"; [[ -z "$ONLY_DATASET" || "$ONLY_DATASET" == "$d" ]] || continue
    [[ -z "$ONLY_MODEL" || "$ONLY_MODEL" == "$m" ]] || continue
    TOTAL_TRIG=$((TOTAL_TRIG + 1))
    if method_selected proflip; then TOTAL_RUNS=$((TOTAL_RUNS + 1)); fi
    if method_selected trojvit; then TOTAL_RUNS=$((TOTAL_RUNS + 1)); fi
  done
done

# ── sanity checks (skipped in dry-run; nothing is loaded) ──
if [[ "$DRY_RUN" != "1" ]]; then
  "$PY" - <<'PY' || { echo "ERROR: python/torch import failed; activate the vlm_attack env or set PYTHON=" >&2; exit 1; }
import sys, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB")
PY
  [[ -d "$DATA_ROOT" ]] || {
    echo "ERROR: data root not found: $DATA_ROOT" >&2
    echo "       Set DATA_ROOT=/path/to/clip_bfa/data and rerun." >&2
    exit 1
  }
  for f in proposed_trigger.py attack_proflip.py attack_trojvit.py evaluate.py; do
    [[ -f "$HERE/$f" ]] || { echo "ERROR: missing $HERE/$f" >&2; exit 1; }
  done
fi

cat <<EOF
================================================================
 Fixed-trigger comparison: proposed trigger → ProFlip + TrojViT
  python     : $PY
  device     : $DEVICE
  split      : $SPLIT
  data       : $DATA_ROOT
  output     : $OUT_ROOT
  logs       : $LOGS
  seed       : $SEED   eval_n: $EVAL_N   resume: $RESUME
  surface    : $SURFACE  (trigger: $TRIG_SURFACE)
  budget     : ProFlip ASR>=$ASR_TARGET, n_max=$N_MAX;
               TrojViT max_flips=$MAX_FLIPS
  filters    : model='${ONLY_MODEL:-*}' dataset='${ONLY_DATASET:-*}' \
method='${ONLY_METHOD:-both}'
  units      : $TOTAL_TRIG triggers + $TOTAL_RUNS attacks
================================================================
EOF

# ══════════════════════════════════════════════════════════════════════
#  PHASE 1 — triggers
# ══════════════════════════════════════════════════════════════════════
for model in "${MODELS[@]}"; do
  batch_defaults "$model"
  tag="$(model_tag "$model")"
  for pair in "${TARGETS[@]}"; do
    dataset="${pair%%:*}"
    target="${pair##*:}"
    selected "$model" "$dataset" || continue

    tdir="$OUT_ROOT/$tag/$dataset/s$SEED"
    tlog="$LOGS/trigger_${tag}_${dataset}.log"
    echo
    echo "[trigger] $model / $dataset / target $target → $tdir"

    if [[ "$RESUME" == "1" && "$DRY_RUN" != "1" ]] && trigger_ready "$tdir"; then
      echo "  [trigger] exists — skip (RESUME=1)"
      continue
    fi

    trig_cmd=("$PY" proposed_trigger.py
      --model "$model" --dataset "$dataset" --seed "$SEED"
      --target-cls "$target" --data-split "$SPLIT" --data-root "$DATA_ROOT"
      --device "$DEVICE" --surface "$TRIG_SURFACE" --out "$tdir")
    if [[ -n "${P1_EPOCHS:-}" ]]; then trig_cmd+=(--p1-epochs "$P1_EPOCHS"); fi
    if [[ -n "${P1_LR:-}" ]]; then trig_cmd+=(--p1-lr "$P1_LR"); fi
    if [[ -n "${TRIG_CALIB_N:-}" ]]; then trig_cmd+=(--calib-n "$TRIG_CALIB_N"); fi
    if [[ -n "${TRIG_BATCH:-}" ]]; then trig_cmd+=(--batch "$TRIG_BATCH"); fi
    if [[ -n "${TRIG_RETRIES:-}" ]]; then
      trig_cmd+=(--trigger-retries "$TRIG_RETRIES")
    fi

    run_logged "$tlog" "${trig_cmd[@]}" || continue
    if [[ "$DRY_RUN" != "1" ]] && ! trigger_ready "$tdir"; then
      echo "  [trigger] missing outputs in $tdir" >&2
      FAILED+=("$tdir")
      continue
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
      echo "  [trigger] done"
    fi
  done
done

# ══════════════════════════════════════════════════════════════════════
#  PHASE 2 — attacks + shared evaluator
# ══════════════════════════════════════════════════════════════════════
for model in "${MODELS[@]}"; do
  batch_defaults "$model"
  tag="$(model_tag "$model")"
  for pair in "${TARGETS[@]}"; do
    dataset="${pair%%:*}"
    target="${pair##*:}"
    selected "$model" "$dataset" || continue

    tdir="$OUT_ROOT/$tag/$dataset/s$SEED"
    if [[ "$DRY_RUN" != "1" ]] && ! trigger_ready "$tdir"; then
      echo "[skip] $model / $dataset: no trigger at $tdir" >&2
      continue
    fi

    # ── ProFlip ──────────────────────────────────────────────────────
    if method_selected proflip; then
      out="$OUT_ROOT/proflip/$tag/$dataset/s$SEED"
      alog="$LOGS/proflip_${tag}_${dataset}.log"
      elog="$LOGS/eval_proflip_${tag}_${dataset}.log"
      echo
      echo "[proflip] $model / $dataset / target $target → $out"

      if [[ "$RESUME" == "1" && -f "$out/eval.json" ]]; then
        echo "  [proflip] eval.json exists — skip (RESUME=1)"
      else
        if [[ "$RESUME" == "1" && -f "$out/attack_state.pt" ]]; then
          echo "  [proflip] state exists — evaluating only"
        else
          atk_cmd=("$PY" attack_proflip.py
            --model "$model" --dataset "$dataset" --seed "$SEED"
            --target-cls "$target" --data-split "$SPLIT"
            --data-root "$DATA_ROOT" --out "$out" --device "$DEVICE"
            --trigger-path "$tdir" --surface "$PF_SURFACE"
            --fitness mse_sni --sni-method jsma
            --asr-target "$ASR_TARGET" --n-max "$N_MAX"
            --quick-n 256 --batch-size "$pb" --eval-batch "$eb")
          run_logged "$alog" "${atk_cmd[@]}" || continue
        fi
        eval_cmd=("$PY" evaluate.py --state "$out/attack_state.pt"
          --data-split "$SPLIT" --data-root "$DATA_ROOT"
          --device "$DEVICE" --batch "$eb" --eval-n "$EVAL_N"
          --out "$out/eval.json")
        run_logged "$elog" "${eval_cmd[@]}" || continue
        if [[ "$DRY_RUN" != "1" ]]; then echo "  [proflip] done"; fi
      fi
    fi

    # ── TrojViT ──────────────────────────────────────────────────────
    if method_selected trojvit; then
      out="$OUT_ROOT/trojvit/$tag/$dataset/s$SEED"
      alog="$LOGS/trojvit_${tag}_${dataset}.log"
      elog="$LOGS/eval_trojvit_${tag}_${dataset}.log"
      echo
      echo "[trojvit] $model / $dataset / target $target → $out"

      if [[ "$RESUME" == "1" && -f "$out/eval.json" ]]; then
        echo "  [trojvit] eval.json exists — skip (RESUME=1)"
      else
        if [[ "$RESUME" == "1" && -f "$out/attack_state.pt" ]]; then
          echo "  [trojvit] state exists — evaluating only"
        else
          atk_cmd=("$PY" attack_trojvit.py
            --model "$model" --dataset "$dataset" --seed "$SEED"
            --target-cls "$target" --data-split "$SPLIT"
            --data-root "$DATA_ROOT" --out "$out" --device "$DEVICE"
            --trigger-path "$tdir" --victim-quant "$TV_QUANT"
            --max-flips "$MAX_FLIPS" --eval-n "$EVAL_N" --quick-n 256
            --batch "$tb" --trojvit-batch "$ttb" --p2-batch "$p2b"
            --trojvit-loss ce --p2-rows 1 --p2-clean-weight 0.5)
          run_logged "$alog" "${atk_cmd[@]}" || continue
        fi
        eval_cmd=("$PY" evaluate.py --state "$out/attack_state.pt"
          --data-split "$SPLIT" --data-root "$DATA_ROOT"
          --device "$DEVICE" --batch "$eb" --eval-n "$EVAL_N"
          --out "$out/eval.json")
        run_logged "$elog" "${eval_cmd[@]}" || continue
        if [[ "$DRY_RUN" != "1" ]]; then echo "  [trojvit] done"; fi
      fi
    fi
  done
done

# ══════════════════════════════════════════════════════════════════════
#  summary
# ══════════════════════════════════════════════════════════════════════
if [[ "$DRY_RUN" != "1" && "${SUMMARY:-1}" != "0" ]]; then
  echo
  echo "[summary] writing $SUMMARY"
  "$PY" - "$OUT_ROOT" "$SUMMARY" <<'PY' || echo "[summary] skipped" >&2
import csv
import glob
import json
import os
import sys

root, out_csv = sys.argv[1], sys.argv[2]
rows = []
for evp in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*", "eval.json"))):
    d = os.path.dirname(evp)
    try:
        ev = json.load(open(evp))
    except Exception:
        continue
    method = ev.get("method")
    if method not in ("proflip", "trojvit"):
        continue
    meta = {}
    mp = os.path.join(d, "attack_meta.json")
    if os.path.isfile(mp):
        try:
            meta = json.load(open(mp))
        except Exception:
            meta = {}
    pre = ev.get("pre_flip") or {}
    trig = meta.get("trigger_asr_pre")
    if trig is not None and method != "proflip":
        trig = trig * 100.0              # TrojViT stores a fraction
    rows.append(dict(
        method=method,
        model=ev.get("model"),
        dataset=ev.get("dataset"),
        seed=ev.get("seed"),
        target=ev.get("target_cls"),
        asr=ev.get("asr"),
        asr_incl=ev.get("asr_incl_target"),
        cacc=ev.get("cacc"),
        clean_as_target=ev.get("clean_as_target"),
        pre_asr=pre.get("asr"),
        pre_cacc=pre.get("cacc"),
        asr_gain=ev.get("asr_gain"),
        n_flips=ev.get("n_flips"),
        trigger_asr_pre=trig,
        flips_to_95=meta.get("flips_to_95"),
        flips_to_98=meta.get("flips_to_98"),
        trigger_source=meta.get("trigger_source"),
        run=os.path.relpath(d, root),
    ))

fields = ["method", "model", "dataset", "seed", "target", "asr", "asr_incl",
          "cacc", "clean_as_target", "pre_asr", "pre_cacc", "asr_gain",
          "n_flips", "trigger_asr_pre", "flips_to_95", "flips_to_98",
          "trigger_source", "run"]
os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"[summary] {len(rows)} rows → {out_csv}")
PY
fi

echo
if (( ${#FAILED[@]} )); then
  echo "================================================================"
  echo " FAILED (${#FAILED[@]}) — inspect the logs below"
  printf '  %s\n' "${FAILED[@]}"
  echo "================================================================"
  exit 1
fi
echo "================================================================"
echo " all selected units finished"
echo "  triggers : $OUT_ROOT/<model>/<dataset>/s$SEED"
echo "  attacks  : $OUT_ROOT/{proflip,trojvit}/<model>/<dataset>/s$SEED"
if [[ -f "$SUMMARY" ]]; then echo "  summary  : $SUMMARY"; fi
echo "  logs     : $LOGS"
echo "================================================================"

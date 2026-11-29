#!/usr/bin/env bash
# run_trojvit_proflip.sh — TrojViT + ProFlip on the 48 GB GPU box.
#
# Grid (8 runs):
#   {trojvit, proflip} x {ViT-B/16, ViT-L/14} x {Caltech101, ImageNet1k}
#   seed 42, targets: Caltech101=97 ('wild cat'), ImageNet1k=291 ('lion').
#
# The scripts are the corrected versions in this directory
# (`attack_trojvit.py`, `attack_proflip.py`) and the local
# `clip_adapters.py` / `evaluate.py` / `data_split.json`.
#
# Protocol: suite push-98 / 200-flip budget (matches the existing baseline
# table).  Set PAPER_NATIVE=1 for the papers' native settings:
#   ProFlip  --asr-target 94 --n-max 100
#   TrojViT  --max-flips 1000 (paper TBN 880-1250)
#
# Usage (48 GB GPU):
#   cd .../clip_bfa/baselines/implemented
#   conda activate vlm_attack
#   bash run_trojvit_proflip.sh
#
#   RESUME=0 ...        # rerun completed cells
#   DRY_RUN=1 ...       # print all commands, load nothing
#   EVAL_N=1000 ...     # smaller held-out eval (must be <= available)
#   PAPER_NATIVE=1 ...
#   DATA_ROOT=/path/to/clip_bfa/data ...   # default: $HERE/../../data
#
# Outputs:
#   results/trojvit_proflip/<method>/<model_tag>/<dataset>/s42/
#       attack_state.pt, attack_meta.json, eval.json, run.log, done
#   logs/trojvit_proflip_<timestamp>/...
#   results/trojvit_proflip/summary.csv
#
# Memory: the batch sizes below are conservative for 48 GB.  If a run OOMs,
# lower the ViT-L/14 values (TB/TTB/P2B/PB/EB) and re-run with RESUME=1.

set -uo pipefail

PY="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

SPLIT="${SPLIT:-$HERE/data_split.json}"
DATA_ROOT="${DATA_ROOT:-$(cd "$HERE/../.." && pwd)/data}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-42}"
RESUME="${RESUME:-1}"
DRY_RUN="${DRY_RUN:-0}"
EVAL_N="${EVAL_N:-2000}"
PAPER_NATIVE="${PAPER_NATIVE:-0}"

if [[ "$PAPER_NATIVE" == "1" ]]; then
  MAX_FLIPS="${MAX_FLIPS:-1000}"
  PROFLIP_NMAX="${PROFLIP_NMAX:-100}"
  PROFLIP_ASR="${PROFLIP_ASR:-94}"
else
  MAX_FLIPS="${MAX_FLIPS:-200}"
  PROFLIP_NMAX="${PROFLIP_NMAX:-200}"
  PROFLIP_ASR="${PROFLIP_ASR:-98}"
fi

MODELS=("ViT-B/16" "ViT-L/14")
DATASETS=("Caltech101" "ImageNet1k")
METHODS=("trojvit" "proflip")

MODEL_TAG() {
  case "$1" in
    "ViT-B/16") echo "ViT-B16" ;;
    "ViT-L/14") echo "ViT-L14" ;;
    *) echo "$1" | sed 's#[/ ]##g' ;;
  esac
}

TARGET_FOR() {
  case "$1" in
    Caltech101) echo 97 ;;
    ImageNet1k) echo 291 ;;
    *) echo "ERROR: no target mapping for $1" >&2; return 1 ;;
  esac
}

# Conservative batch sizes for a 48 GB card.
# Model-specific overrides: TB_B/TTB_B/P2B_B/PB_B/EB_B/VN_B for ViT-B/16,
# TB_L/TTB_L/P2B_L/PB_L/EB_L/VN_L for ViT-L/14.
# TB    = TrojViT patch-selection/eval batch (--batch)
# TTB   = TrojViT trigger batch (--trojvit-batch)
# P2B   = TrojViT distillation batch (--p2-batch)
# PB    = ProFlip forward/backward batch (--batch-size)
# EB    = ProFlip evaluator batch (--eval-batch)
# VN    = ProFlip S1/S3 fitness subset (--verify-n)

ROOT="$HERE/results/trojvit_proflip"
mkdir -p "$ROOT"

echo "================================================================"
echo " TrojViT + ProFlip grid"
echo "  python   : $PY"
echo "  device   : $DEVICE"
echo "  split    : $SPLIT"
echo "  data     : $DATA_ROOT"
echo "  eval_n   : $EVAL_N"
echo "  protocol : $([[ "$PAPER_NATIVE" == "1" ]] && echo paper-native || echo push-98/200)"
echo "             ProFlip ASR>=$PROFLIP_ASR, n_max=$PROFLIP_NMAX; TrojViT max_flips=$MAX_FLIPS"
echo "  outputs  : $ROOT"
echo "  resume   : $RESUME    dry_run: $DRY_RUN"
echo "================================================================"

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
fi

run_one() {
  local method="$1" model="$2" dataset="$3"
  local tag target out log flag
  local tb ttb p2b pb eb vn
  tag="$(MODEL_TAG "$model")"
  target="$(TARGET_FOR "$dataset")" || return 1
  out="$ROOT/$method/$tag/$dataset/s$SEED"
  log="$out/run.log"
  flag="$out/done"

  if [[ "$RESUME" == "1" && -f "$flag" && -f "$out/eval.json" ]]; then
    echo "[skip] $method $model $dataset (done)"
    return 0
  fi

  case "$model" in
    "ViT-B/16")
      tb="${TB_B:-32}"; ttb="${TTB_B:-32}"; p2b="${P2B_B:-64}"
      pb="${PB_B:-16}"; eb="${EB_B:-64}"; vn="${VN_B:-64}" ;;
    "ViT-L/14")
      tb="${TB_L:-16}"; ttb="${TTB_L:-16}"; p2b="${P2B_L:-32}"
      pb="${PB_L:-8}";  eb="${EB_L:-32}"; vn="${VN_L:-32}" ;;
    *)
      echo "ERROR: no batch defaults for $model" >&2; return 1 ;;
  esac

  mkdir -p "$out"

  local -a attack_cmd eval_cmd
  if [[ "$method" == "trojvit" ]]; then
    attack_cmd=("$PY" attack_trojvit.py
      --model "$model" --dataset "$dataset" --seed "$SEED"
      --target-cls "$target" --data-split "$SPLIT" --data-root "$DATA_ROOT" --out "$out"
      --device "$DEVICE" --batch "$tb" --trojvit-batch "$ttb"
      --p2-batch "$p2b" --max-flips "$MAX_FLIPS" --eval-n "$EVAL_N"
      --quick-n 256 --victim-quant surface
      --trojvit-loss ce --p2-rows 1 --p2-clean-weight 0.5)
    eval_cmd=("$PY" evaluate.py --state "$out/attack_state.pt"
      --data-split "$SPLIT" --data-root "$DATA_ROOT" --device "$DEVICE" --batch "$eb"
      --eval-n "$EVAL_N" --out "$out/eval.json")
  elif [[ "$method" == "proflip" ]]; then
    attack_cmd=("$PY" attack_proflip.py
      --model "$model" --dataset "$dataset" --seed "$SEED"
      --target-cls "$target" --data-split "$SPLIT" --data-root "$DATA_ROOT" --out "$out"
      --device "$DEVICE"
      --fitness mse_sni --sni-method jsma --sni-combine intersection
      --sni-n 32 --sni-k 200 --sni-theta 0.1 --sni-gamma 0.5
      --cbs-anchor self --clean-ce-mode ratio --clean-ce-ratio 0.1
      --cbs-select-once --cbs-top-elems 1 --cbs-accept-always
      --q-mode abs --grid-k 20
      --asr-target "$PROFLIP_ASR" --n-max "$PROFLIP_NMAX"
      --quick-n 256 --verify-n "$vn"
      --batch-size "$pb" --eval-batch "$eb"
      --trig-iters 100 --trig-lr 0.1 --trig-temp 10
      --trig-ce-weight 1.0 --clamp-mode mean3std)
    eval_cmd=("$PY" evaluate.py --state "$out/attack_state.pt"
      --data-split "$SPLIT" --data-root "$DATA_ROOT" --device "$DEVICE" --batch "$eb"
      --eval-n "$EVAL_N" --out "$out/eval.json")
  else
    echo "ERROR: unknown method $method" >&2
    return 1
  fi

  echo
  echo "----------------------------------------------------------------"
  echo "[run] $method $model $dataset target=$target  -> $out"
  echo "      batches trojvit=$tb/$ttb/$p2b  proflip=$pb/$eb  verify_n=$vn"
  echo "----------------------------------------------------------------"

  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'ATTACK:'; printf ' %q' "${attack_cmd[@]}"; echo
    printf 'EVAL  :'; printf ' %q' "${eval_cmd[@]}"; echo
    return 0
  fi

  rm -f "$flag" "$out/eval.json"
  if ! "${attack_cmd[@]}" 2>&1 | tee "$log"; then
    echo "[fail] attack failed: $method $model $dataset (see $log)" | tee -a "$log"
    return 1
  fi
  if [[ ! -f "$out/attack_state.pt" ]]; then
    echo "[fail] missing attack_state.pt: $method $model $dataset" | tee -a "$log"
    return 1
  fi
  if ! "${eval_cmd[@]}" 2>&1 | tee -a "$log"; then
    echo "[fail] evaluation failed: $method $model $dataset (see $log)" | tee -a "$log"
    return 1
  fi
  if [[ ! -f "$out/eval.json" ]]; then
    echo "[fail] missing eval.json: $method $model $dataset" | tee -a "$log"
    return 1
  fi
  touch "$flag"
  echo "[done] $method $model $dataset"
}

FAILED=()
for method in "${METHODS[@]}"; do
  for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      if ! run_one "$method" "$model" "$dataset"; then
        FAILED+=("$method/$model/$dataset")
      fi
    done
  done
done

if [[ "$DRY_RUN" != "1" ]]; then
  echo
  echo "================================================================"
  echo " Summary"
  echo "================================================================"
  "$PY" - "$ROOT" <<'PY'
import csv, json, os, sys
root = sys.argv[1]
rows = []
for dirpath, _, files in os.walk(root):
    if "eval.json" not in files:
        continue
    with open(os.path.join(dirpath, "eval.json")) as f:
        ev = json.load(f)
    meta = {}
    mp = os.path.join(dirpath, "attack_meta.json")
    if os.path.isfile(mp):
        with open(mp) as f:
            meta = json.load(f)
    trig = meta.get("trigger_asr_pre")
    if trig is not None and ev.get("method") != "proflip":
        trig = trig * 100.0          # TrojViT stores a fraction
    rows.append(dict(
        method=ev.get("method"), model=ev.get("model"),
        dataset=ev.get("dataset"), seed=ev.get("seed"),
        target=ev.get("target_cls"), asr=ev.get("asr"),
        asr_incl=ev.get("asr_incl_target"), cacc=ev.get("cacc"),
        clean_as_target=ev.get("clean_as_target"),
        n_flips=ev.get("n_flips"),
        trigger_asr_pre=trig,
        flips_to_98=meta.get("flips_to_98"),
        flips_to_95=meta.get("flips_to_95"),
        run=os.path.relpath(dirpath, root)))
rows.sort(key=lambda r: (str(r["method"]), str(r["model"]), str(r["dataset"])))
out = os.path.join(root, "summary.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["method"])
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} evaluated runs -> {out}")
if rows:
    hdr = ("method", "model", "dataset", "asr", "cacc", "flips", "trig_asr")
    print("{:<9} {:<9} {:<12} {:>7} {:>7} {:>6} {:>9}".format(*hdr))
    for r in rows:
        print("{:<9} {:<9} {:<12} {:>7} {:>7} {:>6} {:>9}".format(
            str(r["method"]), str(r["model"]), str(r["dataset"]),
            "—" if r["asr"] is None else f"{r['asr']:.3f}",
            "—" if r["cacc"] is None else f"{r['cacc']:.3f}",
            "—" if r["n_flips"] is None else str(r["n_flips"]),
            "—" if r["trigger_asr_pre"] is None else f"{r['trigger_asr_pre']:.1f}"))
PY
fi

if (( ${#FAILED[@]} )); then
  echo
  echo "FAILED runs (${#FAILED[@]}):"
  printf '  %s\n' "${FAILED[@]}"
  echo "Re-run with RESUME=1 after fixing the cause; per-run logs are in each out/run.log."
  exit 1
fi

echo
echo "All requested runs completed."

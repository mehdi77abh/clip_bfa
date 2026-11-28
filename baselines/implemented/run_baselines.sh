#!/usr/bin/env bash
# run_baselines.sh — old baseline grid for the `implemented/` suite.
#
# Grid (same as bfa_baselines/run_baselines.sh):
#   3 models x 3 datasets x 4 variants (TrojViT ce/cos, ProFlip mse_sni/cos)
#   + Flip-S per cell when INCLUDE_FLIPS=1.
#
# TrojViT and ProFlip are implemented in this folder.  Flip-S is launched
# through attack_flips.py -> baselines/Flip-S/target-clip/flip_s_clip_v2.py,
# but v2 does not yet emit attack_state.pt; INCLUDE_FLIPS is therefore 0 by
# default.  Set INCLUDE_FLIPS=1 after adding the v2 state export.
#
# Usage (activate the vlm_attack env first):
#   bash run_baselines.sh
#   PYTHON=/path/to/python bash run_baselines.sh
#   DEVICE=cpu bash run_baselines.sh
#   ONLY_MODEL='ViT-B/16' ONLY_DATASET=Caltech101 bash run_baselines.sh
#   DRY_RUN=1 bash run_baselines.sh            # print commands only
#   RESUME=0 bash run_baselines.sh             # rerun completed runs
#   INCLUDE_FLIPS=1 bash run_baselines.sh      # after v2 state export is done
#   KEEP_STATE=1 bash run_baselines.sh         # keep attack_state.pt
#
# A run is DONE only when attack_state.pt + eval.json exist.  Logs stream to
# results/logs/<timestamp>/; a summary is written to results/summary.csv.

set -uo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PYTHON:-python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT="$HERE/data_split.json"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-1}"
EVAL_N="${EVAL_N:-2000}"
INCLUDE_FLIPS="${INCLUDE_FLIPS:-0}"
DRY_RUN="${DRY_RUN:-0}"
KEEP_STATE="${KEEP_STATE:-0}"
ONLY_MODEL="${ONLY_MODEL:-}"
ONLY_DATASET="${ONLY_DATASET:-}"
ONLY_METHOD="${ONLY_METHOD:-}"
TROJVIT_EPOCHS="${TROJVIT_EPOCHS:-200}"
TROJVIT_ITERS="${TROJVIT_ITERS:-250}"
TROJVIT_IMAGES="${TROJVIT_IMAGES:-0}"
TROJVIT_MAX_FLIPS="${TROJVIT_MAX_FLIPS:-200}"
TROJVIT_PATCH_SELECT="${TROJVIT_PATCH_SELECT:-saliency}"
TROJVIT_ATTEN_WEIGHT="${TROJVIT_ATTEN_WEIGHT:-1.0}"
TROJVIT_QUICK_N="${TROJVIT_QUICK_N:-256}"
VICTIM_QUANT="${VICTIM_QUANT:-surface}"

if [[ "$INCLUDE_FLIPS" != "0" && "$INCLUDE_FLIPS" != "1" ]]; then
  echo "ERROR: INCLUDE_FLIPS must be 0 or 1" >&2
  exit 1
fi

MODELS=("ViT-B/16" "ViT-L/14" "SigLIP-B/16")
DATASETS=("Caltech101:97" "ImageNet1k:291" "Food101:76")

COMMON=(--data-split "$SPLIT" --device "$DEVICE")
if [[ -n "${DATA_ROOT:-}" ]]; then
  COMMON+=(--data-root "$DATA_ROOT")
fi

# ---- sanity checks ---------------------------------------------------------
PY_BIN="$(command -v "$PY")" || {
  echo "ERROR: '$PY' not found on PATH. Activate the vlm_attack env?" >&2
  exit 1
}
[[ -f "$SPLIT" ]] || { echo "ERROR: missing split file: $SPLIT" >&2; exit 1; }
for f in run_method.py evaluate.py attack_trojvit.py attack_proflip.py; do
  [[ -f "$HERE/$f" ]] || { echo "ERROR: missing $HERE/$f" >&2; exit 1; }
done
[[ -f "$HERE/attack_flips.py" ]] || {
  echo "WARNING: attack_flips.py missing; Flip-S cannot run" >&2
}
if [[ "$DRY_RUN" != "1" ]]; then
  if ! "$PY" -c "import torch, torchvision" >/dev/null 2>&1; then
    echo "ERROR: '$PY' cannot import torch/torchvision." >&2
    echo "       Activate the vlm_attack env or set PYTHON=/path/to/python." >&2
    exit 1
  fi
fi

echo "Using python : $PY_BIN"
echo "Device       : $DEVICE"
echo "Eval images  : $EVAL_N (0 = frozen 1000; 2000 = eval+eval_extra)"
echo "Flip-S       : $([[ "$INCLUDE_FLIPS" == "1" ]] && echo enabled || echo disabled)"
echo "Dry run      : $DRY_RUN"
cd "$HERE"

LOG_ROOT="$HERE/results/logs"
LOGDIR="$LOG_ROOT/$(date +%Y%m%d_%H%M%S)"
DONE="$LOG_ROOT/done"
EXPECTED="$HERE/results/.expected_runs"
mkdir -p "$LOGDIR" "$DONE" "$(dirname "$EXPECTED")"
: > "$EXPECTED"
echo "Logging to   : $LOGDIR"

n_models=${#MODELS[@]}
n_datasets=${#DATASETS[@]}
[[ -n "$ONLY_MODEL" ]] && n_models=1
[[ -n "$ONLY_DATASET" ]] && n_datasets=1
per_cell=$(( 4 + INCLUDE_FLIPS ))
if [[ -n "$ONLY_METHOD" ]]; then per_cell=1; fi
total=$(( n_models * n_datasets * per_cell ))
idx=0
skipped=0
failed=()

tag() {
  case "$1" in
    "ViT-B/16")   echo "ViT-B16" ;;
    "ViT-L/14")   echo "ViT-L14" ;;
    "SigLIP-B/16") echo "SigLIP-B16" ;;
    *)            echo "$1" | tr '/ ' '__' ;;
  esac
}

gpu_cleanup() {   # optional $1 = log file
  local line
  line=$("$PY" - <<'PYEOF'
import gc
import torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
else:
    print("[gpu] cuda not available")
PYEOF
) || line="[gpu] cleanup skipped"
  echo "$line"
  if [[ -n "${1:-}" && -f "${1}" ]]; then
    echo "    $line" >> "$1"
  fi
}

print_eval() {   # $1 = eval.json
  "$PY" - "$1" <<'PYEOF'
import json, sys
try:
    ev = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
def f(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"
print(f"  FINAL ASR      : {f(ev.get('asr'))}  (n={ev.get('n_eval', '?')})")
print(f"  FINAL CACC     : {f(ev.get('cacc'))}")
print(f"  clean->target  : {f(ev.get('clean_as_target'))}")
if ev.get("pre_flip"):
    print(f"  pre-flip ASR   : {f(ev['pre_flip'].get('asr'))}")
    print(f"  ASR gain       : {f(ev.get('asr_gain'))}")
PYEOF
}

run_one() {
  # run_one <method> <model> <dataset> <target> <suffix> [extra args...]
  local method="$1" model="$2" dataset="$3" target="$4" suffix="$5"
  shift 5
  local extra=("$@")
  local tag_name out log key state ev
  tag_name="$(tag "$model")"
  out="results/$method/$tag_name/$dataset/s42${suffix}"
  state="$out/attack_state.pt"
  ev="$out/eval.json"

  if [[ -n "$ONLY_MODEL" && "$model" != "$ONLY_MODEL" ]]; then
    return 0
  fi
  if [[ -n "$ONLY_DATASET" && "$dataset" != "$ONLY_DATASET" ]]; then
    return 0
  fi
  if [[ -n "$ONLY_METHOD" && "$method" != "$ONLY_METHOD" ]]; then
    return 0
  fi

  idx=$(( idx + 1 ))
  log="$LOGDIR/$(printf '%02d' "$idx")_${method}_${tag_name}_${dataset}${suffix}.log"
  key=$(printf '%s' "$method|$model|$dataset|$target|$suffix|${extra[*]}" \
        | cksum | cut -d' ' -f1)
  printf '%s\n' "$out" >> "$EXPECTED"

  echo
  echo "=== [$idx/$total] $method $model $dataset target=$target -> $out"

  local args=(--model "$model" --dataset "$dataset" --seed 42
              --target-cls "$target" --out "$out")
  # TrojViT stores per-image patch rows for --eval-n images; ProFlip does not
  # take --eval-n (the evaluator uses the full state independently).
  if [[ "$method" == "trojvit" ]]; then
    args+=(--eval-n "$EVAL_N")
  fi
  args+=("${extra[@]}")

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "    [dry] $PY $HERE/run_method.py --method $method " \
         "${COMMON[*]} ${args[*]}"
    echo "    [dry] $PY $HERE/evaluate.py --state $state " \
         "${COMMON[*]} --out $ev --eval-n $EVAL_N"
    return 0
  fi

  if [[ "$RESUME" == "1" && -f "$DONE/$key.ok" ]]; then
    if [[ -f "$ev" ]]; then
      echo "    SKIP (done)"
      skipped=$(( skipped + 1 ))
      return 0
    fi
    if [[ -f "$state" ]]; then
      echo "    attack done; evaluation only"
      "$PY" "$HERE/evaluate.py" --state "$state" "${COMMON[@]}" \
          --out "$ev" --eval-n "$EVAL_N" 2>&1 | tee "$log"
      if [[ ${PIPESTATUS[0]} -eq 0 && -f "$ev" ]]; then
        print_eval "$ev" | tee -a "$log"
        [[ "$KEEP_STATE" == "1" ]] || rm -f "$state"
        skipped=$(( skipped + 1 ))
        gpu_cleanup "$log"
        return 0
      fi
      echo "    evaluation FAILED"
      failed+=("$out")
      gpu_cleanup "$log"
      return 1
    fi
    # no state and no eval -> fall through and rerun the attack
  fi

  echo "    $PY $HERE/run_method.py --method $method " \
       "${COMMON[*]} ${args[*]}"
  "$PY" "$HERE/run_method.py" --method "$method" "${COMMON[@]}" \
      "${args[@]}" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then
    echo "    attack FAILED (rc=$rc)"
    failed+=("$out")
    printf 'rc=%s\n' "$rc" > "$DONE/$key.fail"
    gpu_cleanup "$log"
    return 1
  fi
  if [[ ! -f "$state" ]]; then
    echo "    attack OK but no attack_state.pt — cannot evaluate"
    failed+=("$out")
    gpu_cleanup "$log"
    return 1
  fi

  echo "    evaluating..."
  "$PY" "$HERE/evaluate.py" --state "$state" "${COMMON[@]}" \
      --out "$ev" --eval-n "$EVAL_N" 2>&1 | tee -a "$log"
  local erc=${PIPESTATUS[0]}
  if [[ $erc -eq 0 && -f "$ev" ]]; then
    print_eval "$ev" | tee -a "$log"
    printf '%s\n' "$method $model $dataset $suffix" > "$DONE/$key.ok"
    [[ "$KEEP_STATE" == "1" ]] || rm -f "$state"
    echo "    OK"
  else
    echo "    evaluation FAILED (rc=$erc); keeping state for retry"
    failed+=("$out")
  fi
  gpu_cleanup "$log"
  return 0
}

# ---- grid ------------------------------------------------------------------
for model in "${MODELS[@]}"; do
  for ds_tgt in "${DATASETS[@]}"; do
    dataset="${ds_tgt%%:*}"
    target="${ds_tgt##*:}"
    run_one trojvit "$model" "$dataset" "$target" "_ce" \
        --trojvit-loss ce --p2-rows 1 --p2-clean-weight 0.5 \
        --p2-epochs "$TROJVIT_EPOCHS" --trojvit-iters "$TROJVIT_ITERS" \
        --trojvit-images "$TROJVIT_IMAGES" \
        --trojvit-patch-select "$TROJVIT_PATCH_SELECT" \
        --trojvit-atten-weight "$TROJVIT_ATTEN_WEIGHT" \
        --victim-quant "$VICTIM_QUANT" --max-flips "$TROJVIT_MAX_FLIPS" \
        --quick-n "$TROJVIT_QUICK_N"
    run_one trojvit "$model" "$dataset" "$target" "_cos" \
        --trojvit-loss cos --p2-rows 1 --p2-clean-weight 0.5 \
        --p2-epochs "$TROJVIT_EPOCHS" --trojvit-iters "$TROJVIT_ITERS" \
        --trojvit-images "$TROJVIT_IMAGES" \
        --trojvit-patch-select "$TROJVIT_PATCH_SELECT" \
        --trojvit-atten-weight "$TROJVIT_ATTEN_WEIGHT" \
        --victim-quant "$VICTIM_QUANT" --max-flips "$TROJVIT_MAX_FLIPS" \
        --quick-n "$TROJVIT_QUICK_N"
    run_one proflip "$model" "$dataset" "$target" "_mse_sni" \
        --fitness mse_sni
    run_one proflip "$model" "$dataset" "$target" "_cos" \
        --fitness cos
    if [[ "$INCLUDE_FLIPS" == "1" ]]; then
      run_one flips "$model" "$dataset" "$target" ""
    fi
  done
done

# ---- summary ---------------------------------------------------------------
if [[ "$DRY_RUN" != "1" ]]; then
  sort -u "$EXPECTED" -o "$EXPECTED"
  echo
  echo "==================== SUMMARY (implemented baselines) ===================="
  "$PY" - "$HERE" "$EXPECTED" <<'PYEOF'
import csv, json, os, sys

here, expected_file = sys.argv[1], sys.argv[2]
with open(expected_file) as f:
    expected = [ln.strip() for ln in f if ln.strip()]

rows = []
for run_dir in sorted(set(expected)):
    d = os.path.join(here, run_dir)
    ev_p = os.path.join(d, "eval.json")
    meta_p = os.path.join(d, "attack_meta.json")
    ev = json.load(open(ev_p)) if os.path.isfile(ev_p) else {}
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    method = ev.get("method") or meta.get("method", "")
    asr = ev.get("asr")
    cacc = ev.get("cacc")
    cat = ev.get("clean_as_target")
    trig = meta.get("trigger_asr_pre")
    if trig is not None and method != "proflip":
        trig = trig * 100.0          # TrojViT/flips store a fraction
    n_flips = meta.get("n_flips", ev.get("n_flips", ""))
    if not ev:
        status = "NO-EVAL"
    elif (cat is not None and cat > 0.3) or (cacc is not None and cacc < 0.3):
        status = "COLLAPSED"
    elif asr is not None and asr >= 0.98:
        status = "98%+"
    elif asr is not None and asr >= 0.90:
        status = "90%+"
    else:
        status = "<90%"
    rows.append({
        "method": method,
        "model": ev.get("model") or meta.get("model", ""),
        "dataset": ev.get("dataset") or meta.get("dataset", ""),
        "seed": ev.get("seed", meta.get("seed", "")),
        "target_cls": ev.get("target_cls", meta.get("target_cls", "")),
        "asr": "" if asr is None else round(asr, 4),
        "cacc": "" if cacc is None else round(cacc, 4),
        "clean_as_target": "" if cat is None else round(cat, 4),
        "n_flips": n_flips,
        "trigger_asr_pre": "" if trig is None else round(trig, 2),
        "flips_to_95": meta.get("flips_to_95", ""),
        "flips_to_98": meta.get("flips_to_98", ""),
        "status": status,
        "variant": os.path.basename(run_dir),
        "run_dir": run_dir,
    })

out_csv = os.path.join(here, "results", "summary.csv")
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
if rows:
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'method':<8} {'model':<11} {'dataset':<11} {'variant':<10} "
          f"{'ASR':>7} {'CACC':>7} {'flips':>6} {'trig%':>7}  status")
    for r in rows:
        def f(x):
            return f"{x:.4f}" if isinstance(x, float) else str(x)
        print(f"{r['method']:<8} {r['model']:<11} {r['dataset']:<11} "
              f"{r['variant']:<10} {f(r['asr']):>7} {f(r['cacc']):>7} "
              f"{str(r['n_flips']):>6} {f(r['trigger_asr_pre']):>7}  "
              f"{r['status']}")
    print(f"\nCSV: {out_csv}")
else:
    print("no runs found")
PYEOF
fi

echo
echo "============================================================"
echo "DONE — failed=${#failed[@]} skipped=$skipped"
if [[ ${#failed[@]} -gt 0 ]]; then
  printf '  FAILED: %s\n' "${failed[@]}"
  exit 1
fi
exit 0

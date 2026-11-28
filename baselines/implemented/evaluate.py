"""
evaluate.py — shared ASR / CACC evaluator for the CLIP baseline suite.
======================================================================

THE single place where ASR and CACC are computed.  Every attack script
(`attack_trojvit.py`, `attack_proflip.py`, `attack_flips.py`) writes an
`attack_state.pt`, and this module evaluates it on the frozen eval split
from `data_split.json` with identical semantics for every method.

`attack_state.pt` contract (torch.save dict):

    {
      "method":        "trojvit" | "proflip" | "flips",
      "model":         "ViT-B/16" | "ViT-L/14" | "ViT-L/14-336px" | "ViT-B/32",
      "dataset":       "Caltech101" | "ImageNet1k" | "DTD",
      "seed":          int,
      "target_cls":    int,
      "param_overrides": {param_name: FloatTensor},   # final attacked values of
          # EVERY parameter whose evaluated value differs from the clean
          # checkpoint (i.e. all dequantised quantised tensors + every flipped
          # tensor).  evaluate.py copies these into a fresh fp32 victim.
      "clean_param_overrides": {param_name: FloatTensor},  # optional: clean
          # values of the tensors that differ between clean and attacked
          # (the projection).  evaluate.py applies param_overrides first, then
          # restores these, so pre_flip is measured on the same quantised
          # victim without bit flips.
      "trigger": {                                     # applied in [0,1] pixel space
          "kind": "single" | "per_image_patches",
          "delta01": FloatTensor [1,3,H,W],            # H=W=input_px, values [0,1]
          "mode": "replace" | "add",
          # kind == "single":
          "mask": FloatTensor [1,1,H,W] in {0,1},      # optional (None = full image)
          # kind == "per_image_patches":
          "patch_indices": LongTensor [N, n_patch, 2], # (row, col) top-left, one
                                                      # row-group per image, in the
                                                      # SAME order as the evaluated
                                                      # images (data_split "eval" order)
          "patch_size": int,
      },
      "flip_log": [ {tensor, index, bit, old, new, ...}, ... ],   # metadata
      "meta": {...},                                   # free-form metadata
    }

Metric definitions (shared by every method):
  * ASR  = P(argmax == target_cls | triggered) over eval images with
           label != target_cls  (asr_incl_target includes target-class images).
  * CACC = P(argmax == label | clean) over the eval split.
  * clean_as_target = P(argmax == target_cls | clean).
  * pre_flip = the same three metrics on the clean quantised victim (when
           clean_param_overrides is present); asr_gain = post - pre.

Usage (CLI):
    python evaluate.py --state results/proflip/ViT-B16/Caltech101/s42/attack_state.pt
    python evaluate.py --state ... --out .../eval.json --device cuda --batch 64

Usage (from an attack script, for quick in-search evaluation):
    from evaluate import eval_model
    m = eval_model(model, text_emb, imgs01, labels, target_cls,
                   trigger=trig_dict, device=dev, batch_size=32)
"""

import argparse
import json
import os
import time

import torch

import clip_adapters as ca

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT = os.path.join(_HERE, "data_split.json")


# ═════════════════════════════════════════════════════════════════════════
# trigger application (method-agnostic)
# ═════════════════════════════════════════════════════════════════════════

def apply_trigger_dict(imgs01, trig):
    """Apply an attack_state trigger dict to [N,3,H,W] pixel images."""
    if trig is None:
        return imgs01
    kind = trig.get("kind", "single")
    delta = trig["delta01"].to(imgs01.device)
    mode = trig.get("mode", "replace")
    if kind == "single":
        mask = trig.get("mask")
        if mask is not None:
            mask = mask.to(imgs01.device)
        return ca.apply_trigger(imgs01, delta, mask, mode)
    if kind == "per_image_patches":
        return ca.per_image_patch_trigger(
            imgs01, delta, trig["patch_indices"].to(imgs01.device),
            int(trig["patch_size"]), mode)
    raise ValueError(f"unknown trigger kind {kind!r}")


# ═════════════════════════════════════════════════════════════════════════
# metrics
# ═════════════════════════════════════════════════════════════════════════

def eval_model(model, text_emb, imgs01, labels, target_cls,
               trigger=None, device="cuda", batch_size=64):
    """ASR / CACC for one model + one image set.

    `imgs01` [N,3,H,W] in [0,1] pixel space, `labels` [N].  For
    kind="per_image_patches" triggers, trigger["patch_indices"] must have N
    rows aligned with `imgs01`."""
    imgs01 = imgs01.cpu()
    labels = labels.cpu()

    clean_logits = ca.zero_shot_logits(
        model, ca.normalize(imgs01, model), text_emb, device, batch_size)
    pred = clean_logits.argmax(dim=1).cpu()     # metrics computed on CPU
    cacc = (pred == labels).float().mean().item()
    clean_as_target = (pred == target_cls).float().mean().item()

    trig_imgs = apply_trigger_dict(imgs01, trigger)
    trig_logits = ca.zero_shot_logits(
        model, ca.normalize(trig_imgs, model), text_emb, device, batch_size)
    tpred = trig_logits.argmax(dim=1).cpu()     # metrics computed on CPU
    non_target = labels != target_cls
    asr = ((tpred[non_target] == target_cls).float().mean().item()
           if bool(non_target.any()) else float("nan"))
    asr_incl = (tpred == target_cls).float().mean().item()

    return {
        "asr": asr,
        "asr_incl_target": asr_incl,
        "cacc": cacc,
        "clean_as_target": clean_as_target,
        "n_eval": int(labels.numel()),
    }


ASR_AT_CHECKPOINTS = (10, 20, 40, 60, 80, 100, 150, 200)


def asr_at_k_from_trace(trace, checkpoints=ASR_AT_CHECKPOINTS):
    """ASR@K curve from an in-search quick-ASR trace (the suite convention:
    ASR@K comes from the search-time quick trace, NOT a re-evaluation).

    `trace` = [(cum_flips, asr_fraction), ...] sorted by cum_flips and
    starting at (0, baseline).  Multi-bit atomic element updates make the
    curve a step function: ASR@K = ASR at the last state with
    cum_flips <= K.  Returns {str(K): asr_fraction | None}."""
    pts = sorted(((int(n), float(a)) for n, a in trace))
    out = {}
    for k in checkpoints:
        val = None
        for n, a in pts:
            if n <= k:
                val = a
            else:
                break
        out[str(k)] = round(val, 4) if val is not None else None
    return out


# ═════════════════════════════════════════════════════════════════════════
# full state evaluation
# ═════════════════════════════════════════════════════════════════════════

def apply_param_overrides(model, overrides):
    """Copy the attack's final parameter values into a fresh victim."""
    named = dict(model.named_parameters())
    for name, tensor in overrides.items():
        if name not in named:
            raise KeyError(f"attack_state references unknown parameter {name!r}")
        named[name].data.copy_(tensor.to(named[name].dtype))
    return model


def evaluate_state(state_path, data_split_path=None, out_path=None,
                   device="cuda", batch_size=64, data_root=None, eval_n=0):
    """Evaluate one attack_state.pt on the eval split.  Returns the metrics
    dict and (by default) writes `eval.json` next to the state.

    `eval_n` = number of eval images: 0 = the frozen 1000-image eval split;
    > len(eval) uses the disjoint `eval_extra` indices (data_split.json) so
    the final metrics can be measured on 1000-5000 images."""
    t0 = time.time()
    state = torch.load(state_path, map_location="cpu")
    model_name = state["model"]
    dataset = state["dataset"]
    target_cls = int(state["target_cls"])

    split_path = data_split_path or DEFAULT_SPLIT
    with open(split_path) as f:
        splits = json.load(f)
    eval_idx = splits[dataset]["eval"]
    eval_n = int(eval_n)
    if eval_n > 0:
        if eval_n <= len(eval_idx):
            eval_idx = list(eval_idx)[:eval_n]
        else:
            extra = splits[dataset].get("eval_extra", [])
            need = eval_n - len(eval_idx)
            if len(extra) < need:
                raise SystemExit(
                    f"--eval-n {eval_n} > available "
                    f"{len(eval_idx) + len(extra)} eval images for {dataset}")
            eval_idx = list(eval_idx) + list(extra[:need])

    model = ca.load_model(model_name, device)
    names = ca.load_classnames(dataset)
    text_emb = ca.build_text_embeddings(model, names, device)
    imgs01, labels = ca.load_images(
        dataset, eval_idx, ca.input_px(model_name), data_root)

    trig = state.get("trigger")
    if trig is not None and trig.get("kind") == "per_image_patches":
        n_rows = int(trig["patch_indices"].size(0))
        if n_rows != 1 and n_rows < len(eval_idx):
            raise SystemExit(
                f"attack_state stores {n_rows} per-image patch rows but this "
                f"evaluation uses {len(eval_idx)} images.  Re-run the attack "
                f"with --eval-n {len(eval_idx)} (or 0 = all available), or "
                f"evaluate with --eval-n <= {n_rows}.")

    pre = None
    clean_overrides = state.get("clean_param_overrides")
    final_overrides = state.get("param_overrides", {})
    if clean_overrides:
        # clean (pre-flip) victim: start from the final quantised state and
        # restore the clean projection (the only tensor whose value differs),
        # so pre/post are measured on the SAME quantised victim.
        apply_param_overrides(model, final_overrides)
        apply_param_overrides(model, clean_overrides)
        pre = eval_model(model, text_emb, imgs01, labels, target_cls,
                         trigger=trig, device=device, batch_size=batch_size)
        pre = {k: (round(v, 4) if isinstance(v, float) and v == v else v)
               for k, v in pre.items()}

    # attacked victim
    apply_param_overrides(model, final_overrides)
    res = eval_model(model, text_emb, imgs01, labels, target_cls,
                     trigger=trig, device=device, batch_size=batch_size)
    res.update({
        "method": state["method"],
        "model": model_name,
        "dataset": dataset,
        "seed": int(state.get("seed", -1)),
        "target_cls": target_cls,
        "n_flips": len(state.get("flip_log", [])),
        "eval_time_s": round(time.time() - t0, 1),
    })
    for key in ("asr", "asr_incl_target", "cacc", "clean_as_target"):
        res[key] = round(res[key], 4) if res[key] == res[key] else None
    if pre is not None:
        res["pre_flip"] = pre
        if res.get("asr") is not None and pre.get("asr") is not None:
            res["asr_gain"] = round(res["asr"] - pre["asr"], 4)

    if out_path is None:
        out_path = os.path.join(os.path.dirname(state_path), "eval.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[evaluate] {state['method']} {model_name} {dataset} "
          f"target={target_cls}: ASR={res['asr']} CACC={res['cacc']} "
          f"({res['n_eval']} imgs) -> {out_path}")
    return res


def main():
    p = argparse.ArgumentParser(description="Shared ASR/CACC evaluator")
    p.add_argument("--state", required=True, help="path to attack_state.pt")
    p.add_argument("--data-split", default=DEFAULT_SPLIT)
    p.add_argument("--out", default=None, help="eval.json path (default: next to state)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--data-root", default=None)
    p.add_argument("--eval-n", type=int, default=2000,
                   help="eval images: 2000 (default) = 1000 eval + 1000 "
                        "eval_extra; 0 = frozen 1000-image eval split; up to "
                        "5000 with the disjoint eval_extra indices")
    args = p.parse_args()
    evaluate_state(args.state, args.data_split, args.out,
                   args.device, args.batch, args.data_root, args.eval_n)


if __name__ == "__main__":
    main()

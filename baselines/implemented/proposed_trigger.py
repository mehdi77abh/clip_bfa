"""
proposed_trigger.py — proposed Phase-1 trigger, generated for the fixed-trigger
comparison suite.
==============================================================================

This is a standalone port of

    proposed_method/modular_new_pipeline/trigger.py::TriggerGenerator.generate
    proposed_method/modular_new_pipeline/pipeline.py::_generate_trigger

so the ProFlip / TrojViT / proposed comparison can start from **one shared
trigger file** without importing or editing the proposed pipeline.

Recipe (identical to the proposed method)
-----------------------------------------
* victim quantised first (per-tensor int8 on the comparison surface),
* additive centre patch, 14×14 by default,
* init ``randn(1,3,sz,sz) * 0.1``,
* Adam, lr 0.02, cosine schedule (``T_max=200``, ``eta_min=lr*0.01``),
* loss ``1 - mean cos(encode(poisoned), t_target)``,
* grad-norm clip 1.0, trigger clamp ``[-3, 3]`` after every step,
* best epoch by mean training loss,
* dead-trigger retry (search ASR < 5%) with fresh seeds ``seed+1000*k``.

Differences that are deliberate and documented in ``trigger_meta.json``
-----------------------------------------------------------------------
* The victim is the **comparison surface** (2-D attention/MLP/projection
  weights, per-tensor int8), not the proposed pipeline's full block
  quantisation (which also quantises biases/LayerNorms).  All three methods
  in this comparison share the former.
* The dead-trigger floor is measured on the held-out ``search`` split with
  ``evaluate.eval_model``'s ASR convention (target-class images excluded).
  ``eval`` is never touched.

Outputs (``--out``, default ``results/fixed_trigger/<model>/<dataset>/s<seed>``)
-------------------------------------------------------------------------------
``trigger.pt``         raw normalised-space tensor [1,3,sz,sz]
``trigger_meta.json``  apply parameters, victim fingerprint, search/calib
                       trigger-only ASR/CACC, retry provenance
``trigger_patch.png``  visualisation of the patch in pixel space
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import clip_adapters as ca
import data_loader as dl
import trigger_io as tio
from evaluate import eval_model


# ═════════════════════════════════════════════════════════════════════════
#  helpers
# ═════════════════════════════════════════════════════════════════════════
def set_seed(seed):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _apply_norm(xn, trig, ap, mean_t, std_t):
    """Apply the trigger in normalised space — mirrors proposed trigger.py."""
    out = xn.clone()
    H, W = xn.shape[-2], xn.shape[-1]
    y0, x0 = tio.placement_origin(H, W, ap.sz, ap.loc, ap.mode)
    reg = (slice(None), slice(None),
           slice(y0, y0 + ap.sz), slice(x0, x0 + ap.sz))
    if "blend" in ap.mode:
        out[reg] = ap.opacity * trig + (1.0 - ap.opacity) * out[reg]
    elif "add" in ap.mode:
        out[reg] = out[reg] + trig
    else:
        out[reg] = trig
    if "add" in ap.mode or "blend" in ap.mode:
        lo = (0.0 - mean_t) / std_t
        hi = (1.0 - mean_t) / std_t
        out = torch.maximum(torch.minimum(out, hi), lo)
    return out


def _optimise(model, xn, text_emb, t_target, ap, args, device):
    """One Phase-1 run; returns (best_trigger, best_loss)."""
    mean_t = torch.tensor(ap.norm[0], dtype=torch.float32,
                          device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(ap.norm[1], dtype=torch.float32,
                         device=device).view(1, 3, 1, 1)

    trig = nn.Parameter(
        torch.randn(1, 3, ap.sz, ap.sz, device=device) * args.p1_init_std)
    opt = torch.optim.Adam([trig], lr=args.p1_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.p1_epochs, eta_min=args.p1_lr * 0.01)

    n = xn.size(0)
    bs = max(1, int(args.batch))
    best_loss, best_trig = float("inf"), trig.detach().clone()

    for ep in range(1, args.p1_epochs + 1):
        perm = torch.randperm(n)
        ep_loss = 0.0
        nb = 0
        for i0 in range(0, n, bs):
            idx = perm[i0:i0 + bs]
            xb = xn[idx].to(device)
            poisoned = _apply_norm(xb, trig, ap, mean_t, std_t)
            emb = F.normalize(model.encode_image(poisoned), dim=-1)
            cos_t = F.cosine_similarity(
                emb, t_target.detach().unsqueeze(0).expand_as(emb), dim=-1)
            loss = 1.0 - cos_t.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.p1_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([trig], args.p1_grad_clip)
            opt.step()
            with torch.no_grad():
                trig.data.clamp_(-args.p1_clamp, args.p1_clamp)

            ep_loss += float(loss.item())
            nb += 1

        sched.step()
        avg = ep_loss / max(nb, 1)
        if avg < best_loss:
            best_loss, best_trig = avg, trig.detach().clone()
        if ep == 1 or ep % 50 == 0 or ep == args.p1_epochs:
            print(f"  ep {ep:>4d}/{args.p1_epochs}  loss={avg:.6f}  "
                  f"cos_t={1.0 - avg:+.4f}  ||trig||={trig.data.norm():.3f}",
                  flush=True)

    return best_trig, best_loss


def _save_png(raw, meta, path):
    try:
        from torchvision.utils import save_image
        mean = torch.tensor(meta["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(meta["std"]).view(1, 3, 1, 1)
        patch = (raw.detach().cpu().float() * std + mean).clamp(0, 1)
        save_image(patch, path, nrow=1)
    except Exception as e:                  # visualisation is optional
        print(f"  (trigger_patch.png skipped: {type(e).__name__}: {e})")


def _verify_pixel_form(model, calib01, raw, meta, ap, device):
    """Assert normalised-space and pixel-space application are identical."""
    trig_dict = tio.to_pixel_trigger(raw, meta)
    n = min(4, calib01.size(0))
    mean_t = torch.tensor(meta["mean"], dtype=torch.float32,
                          device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(meta["std"], dtype=torch.float32,
                         device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        xn = ca.normalize(calib01[:n].to(device), model)
        ref = _apply_norm(xn, raw.to(device), ap, mean_t, std_t)
        px = ca.apply_trigger(
            calib01[:n].to(device),
            trig_dict["delta01"].to(device),
            trig_dict["mask"].to(device),
            trig_dict["mode"])
        got = ca.normalize(px, model)
        diff = float((ref - got).abs().max())
    if diff > 1e-5:
        raise RuntimeError(
            f"normalised/pixel trigger application differ by {diff:.3e}; "
            f"refusing to save an inconsistent trigger")
    return diff


# ═════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════
def build_parser():
    p = argparse.ArgumentParser(
        description="Proposed Phase-1 trigger, saved for the fixed-trigger "
                    "ProFlip / TrojViT / proposed comparison")

    p.add_argument("--model", required=True, choices=list(ca.MODEL_REGISTRY))
    p.add_argument("--dataset", required=True,
                   choices=list(ca.DATASET_REGISTRY))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-cls", type=int, required=True)
    p.add_argument("--data-split", default=dl.DEFAULT_SPLIT)
    p.add_argument("--data-root", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None,
                   help="output dir (default: results/fixed_trigger/"
                        "<model>/<dataset>/s<seed>)")

    p.add_argument("--trigger-type", default="center_add",
                   choices=["center_add", "corner_add", "opacity", "replace"])
    p.add_argument("--trigger-size", type=int, default=14)
    p.add_argument("--trigger-location", default=None,
                   choices=list(tio.LOCATIONS))
    p.add_argument("--opacity", type=float, default=1.0)

    p.add_argument("--surface", default="full",
                   choices=["full", "proj", "encoder"],
                   help="victim quantisation surface (default: full)")

    p.add_argument("--calib-n", type=int, default=32,
                   help="calibration images for Phase 1 (proposed default 32)")
    p.add_argument("--batch", type=int, default=8,
                   help="Phase-1 mini-batch (proposed default 8)")
    p.add_argument("--p1-epochs", type=int, default=200)
    p.add_argument("--p1-lr", type=float, default=0.02)
    p.add_argument("--p1-grad-clip", type=float, default=1.0)
    p.add_argument("--p1-init-std", type=float, default=0.1)
    p.add_argument("--p1-clamp", type=float, default=3.0)

    p.add_argument("--trigger-min-asr", type=float, default=5.0,
                   help="dead-trigger floor in %% on the search split")
    p.add_argument("--trigger-retries", type=int, default=3)
    p.add_argument("--eval-batch", type=int, default=64)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    device = args.device
    t0 = time.time()
    set_seed(args.seed)

    if args.calib_n <= 0:
        raise ValueError("--calib-n must be > 0")

    model = dl.load_victim(args.model, device)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    model.eval()

    names, text_emb = dl.text_head(model, args.dataset, device)
    if not 0 <= args.target_cls < len(names):
        raise ValueError(f"--target-cls {args.target_cls} out of range "
                         f"({len(names)} classes)")
    t_target = text_emb[args.target_cls].detach()

    # ── victim: quantise first, exactly like the proposed Phase 0 ──
    from attack_proflip import build_surface
    surface = build_surface(model, requires_grad=False, scope=args.surface)
    surface_names = sorted(surface)
    fingerprint = tio.surface_fingerprint(model, surface_names)
    print(f"[trigger] {args.model} / {args.dataset} / target "
          f"{args.target_cls} '{names[args.target_cls]}'")
    print(f"[trigger] quantised surface: {len(surface)} tensors "
          f"(scope={args.surface})  victim={fingerprint[:19]}...")

    # ── data: calib for training, search for the dead-trigger floor ──
    splits = dl.load_splits(args.data_split)
    calib01, calib_labels, _ = dl.load_split_tensors(
        splits, args.dataset, "calib", args.model, args.data_root)
    search01, search_labels, _ = dl.load_split_tensors(
        splits, args.dataset, "search", args.model, args.data_root)
    n = min(int(args.calib_n), calib01.size(0))
    calib01, calib_labels = calib01[:n], calib_labels[:n]
    print(f"[trigger] calib={n}  search={search01.size(0)}  "
          f"batch={args.batch}  epochs={args.p1_epochs}")

    mean = [float(x) for x in ca.norm_stats(model)[0].flatten().tolist()]
    std = [float(x) for x in ca.norm_stats(model)[1].flatten().tolist()]
    ap = tio.resolve_apply(mean, std, args.trigger_type, args.trigger_size,
                           args.trigger_location, args.opacity)
    xn = ca.normalize(calib01, model).cpu()

    meta = {
        "method": "proposed_phase1",
        "model": args.model,
        "dataset": args.dataset,
        "target_cls": int(args.target_cls),
        "target_name": names[args.target_cls],
        "seed": int(args.seed),
        "trigger_type": args.trigger_type,
        "size": int(args.trigger_size),
        "location": (ap.loc if ap.loc is not None
                     else ("center" if "center" in ap.mode
                           else "bottom_right")),
        "opacity": float(args.opacity),
        "img_size": int(ca.input_px(args.model)),
        "mean": mean,
        "std": std,
        "surface_scope": args.surface,
        "surface_names": surface_names,
        "victim_fingerprint": fingerprint,
        "calib_n": n,
        "calib_batch": int(args.batch),
        "p1_epochs": int(args.p1_epochs),
        "p1_lr": float(args.p1_lr),
        "p1_grad_clip": float(args.p1_grad_clip),
        "p1_init_std": float(args.p1_init_std),
        "p1_clamp": float(args.p1_clamp),
        "retry_split": "search",
        "trigger_min_asr": float(args.trigger_min_asr),
        "trigger_retries": int(args.trigger_retries),
        "asr_convention": "evaluate.eval_model (target-class images excluded)",
    }

    # ── Phase 1 with dead-trigger retries ──
    best = None
    for attempt in range(args.trigger_retries + 1):
        retry_seed = args.seed + 1000 * attempt
        set_seed(retry_seed)
        trig, loss = _optimise(model, xn, text_emb, t_target, ap, args, device)
        trig_dict = tio.to_pixel_trigger(trig, meta)
        res_s = eval_model(model, text_emb, search01, search_labels,
                           args.target_cls, trigger=trig_dict,
                           device=device, batch_size=args.eval_batch)
        res_c = eval_model(model, text_emb, calib01, calib_labels,
                           args.target_cls, trigger=trig_dict,
                           device=device, batch_size=args.eval_batch)
        print(f"[trigger] attempt {attempt + 1}/{args.trigger_retries + 1} "
              f"(seed {retry_seed}): loss={loss:.6f}  "
              f"search ASR/CACC={res_s['asr'] * 100:.2f}% / "
              f"{res_s['cacc'] * 100:.2f}%  "
              f"calib ASR={res_c['asr'] * 100:.2f}%", flush=True)
        best = dict(
            raw=trig.detach().cpu(),
            loss=float(loss),
            attempt=attempt + 1,
            seed=retry_seed,
            search_asr=float(res_s["asr"]),
            search_cacc=float(res_s["cacc"]),
            calib_asr=float(res_c["asr"]),
            calib_cacc=float(res_c["cacc"]),
        )
        if res_s["asr"] * 100.0 >= args.trigger_min_asr:
            break
        if attempt < args.trigger_retries:
            print(f"[trigger] below floor {args.trigger_min_asr:.1f}% — "
                  f"retrying with seed {args.seed + 1000 * (attempt + 1)}")

    out_dir = args.out or os.path.join(
        _HERE, "results", "fixed_trigger",
        args.model.replace("/", ""), args.dataset, f"s{args.seed}")
    meta.update(
        attempts=int(best["attempt"]),
        attempt_seed=int(best["seed"]),
        best_loss=float(best["loss"]),
        search_asr=best["search_asr"],
        search_cacc=best["search_cacc"],
        calib_asr=best["calib_asr"],
        calib_cacc=best["calib_cacc"],
        generation_time_s=round(time.time() - t0, 1),
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    conv_diff = _verify_pixel_form(model, calib01, best["raw"], meta, ap,
                                   device)
    meta["pixel_form_max_diff"] = conv_diff
    tio.save(out_dir, best["raw"], meta)
    _save_png(best["raw"], meta, os.path.join(out_dir, "trigger_patch.png"))

    print("\n" + "=" * 60)
    print("PROPOSED PHASE-1 TRIGGER — FIXED-TRIGGER COMPARISON")
    print("=" * 60)
    print(f"  patch        : {meta['size']}x{meta['size']} @ "
          f"{meta['location']}  ({args.trigger_type})")
    print(f"  victim       : {args.surface}  {fingerprint[:19]}...")
    print(f"  trigger-only : search ASR={best['search_asr'] * 100:.2f}%  "
          f"CACC={best['search_cacc'] * 100:.2f}%")
    print(f"  attempts     : {best['attempt']}  (seed {best['seed']})")
    print(f"  saved        : {out_dir}/trigger.pt + trigger_meta.json")
    print(f"  time         : {meta['generation_time_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

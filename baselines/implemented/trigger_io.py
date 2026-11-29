"""
trigger_io.py — fixed-trigger contract for the comparison suite.
=================================================================

One place that owns the conversion between

* the **proposed** Phase-1 trigger — a raw tensor in the victim's
  *normalised* input space, plus the placement parameters, and
* the **pixel-space** ``{"kind": "single", "delta01", "mask", "mode"}``
  dict consumed by ``evaluate.apply_trigger_dict`` (and therefore by
  ``attack_proflip.py`` / ``attack_trojvit.py``).

The conversion is exact for the default additive trigger:

    x_norm' = x_norm + trig          (proposed, with a [0,1] clamp)
    x01'    = x01    + trig * std    (pixel form, same clamp)

For ``replace`` the patch value is ``trig * std + mean``; for ``opacity``
it is treated as ``replace`` when opacity == 1 and rejected otherwise
(``ca.apply_trigger`` supports replace/add only).

Also provides the victim fingerprint used to prove that the trigger was
generated on the same quantised surface the attacks will run on.

No dataset/model imports at module level; ``clip_adapters`` is imported
lazily inside :func:`surface_fingerprint`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import namedtuple

import torch

# ── trigger application parameters (same record as proposed trigger.py) ──
ApplyParams = namedtuple("ApplyParams", ["sz", "mode", "opacity", "loc", "norm"])

LOCATIONS = ("center", "top_left", "top_right", "bottom_left", "bottom_right")

TENSOR_NAME = "trigger.pt"
META_NAME = "trigger_meta.json"


# ═════════════════════════════════════════════════════════════════════════
#  placement / mode
# ═════════════════════════════════════════════════════════════════════════
def placement_origin(H, W, sz, loc=None, mode="replace"):
    """Top-left (y0, x0) of the patch — mirrors proposed ``trigger.py``."""
    if loc is None:
        loc = "center" if "center" in mode else "bottom_right"
    if loc == "center":
        return (H - sz) // 2, (W - sz) // 2
    if loc == "top_left":
        return 0, 0
    if loc == "top_right":
        return 0, W - sz
    if loc == "bottom_left":
        return H - sz, 0
    return H - sz, W - sz          # bottom_right


def norm_mode(trigger_type, opacity=1.0):
    """Proposed trigger type -> (normalised-space mode, opacity)."""
    if trigger_type == "opacity":
        return "blend", float(opacity)
    if trigger_type == "center_add":
        return "add_center", 1.0
    if trigger_type == "corner_add":
        return "add_corner", 1.0
    return "replace", 1.0


def pixel_mode(trigger_type, opacity=1.0):
    """Proposed trigger type -> (pixel-space mode, opacity) or raises."""
    mode, op = norm_mode(trigger_type, opacity)
    if "add" in mode:
        return "add", 1.0
    if "blend" in mode:
        if op >= 1.0 - 1e-9:
            return "replace", 1.0
        raise NotImplementedError(
            "opacity < 1 has no exact pixel-space equivalent in "
            "clip_adapters.apply_trigger; use --opacity 1.0 or extend "
            "apply_trigger with a blend mode.")
    return "replace", 1.0


def resolve_apply(mean, std, trigger_type, size, location=None, opacity=1.0):
    """Build ApplyParams from meta fields."""
    mode, op = norm_mode(trigger_type, opacity)
    loc = location
    if loc is not None and loc not in LOCATIONS:
        raise ValueError(f"unknown trigger location {loc!r}")
    return ApplyParams(int(size), mode, float(op), loc,
                       (list(mean), list(std)))


# ═════════════════════════════════════════════════════════════════════════
#  normalised trigger -> pixel-space trigger dict
# ═════════════════════════════════════════════════════════════════════════
def to_pixel_trigger(raw, meta):
    """Convert a raw normalised-space trigger to the evaluator dict.

    Returns ``{"kind": "single", "delta01": [1,3,H,W],
                "mask": [1,1,H,W], "mode": "add"|"replace"}``.
    """
    if raw.dim() == 3:
        raw = raw.unsqueeze(0)
    if raw.dim() != 4 or raw.size(0) != 1:
        raise ValueError(f"trigger must be [1,3,sz,sz], got {tuple(raw.shape)}")

    sz = int(meta["size"])
    if raw.size(-1) != sz or raw.size(-2) != sz:
        raise ValueError(f"meta size={sz} but trigger is "
                         f"{raw.size(-2)}x{raw.size(-1)}")

    H = int(meta.get("img_size", 224))
    W = H
    loc = meta.get("location")
    ttype = meta.get("trigger_type", "center_add")
    op = float(meta.get("opacity", 1.0))
    mode_px, _ = pixel_mode(ttype, op)
    mode_norm, _ = norm_mode(ttype, op)
    y0, x0 = placement_origin(H, W, sz, loc, mode_norm)

    mean = torch.tensor(meta["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(meta["std"], dtype=torch.float32).view(1, 3, 1, 1)
    raw = raw.detach().float().cpu()

    if mode_px == "add":
        patch = raw * std
    else:                                   # replace
        patch = raw * std + mean

    delta = torch.zeros(1, 3, H, W, dtype=torch.float32)
    mask = torch.zeros(1, 1, H, W, dtype=torch.float32)
    delta[:, :, y0:y0 + sz, x0:x0 + sz] = patch
    mask[:, :, y0:y0 + sz, x0:x0 + sz] = 1.0
    return {"kind": "single", "delta01": delta, "mask": mask,
            "mode": mode_px}


# ═════════════════════════════════════════════════════════════════════════
#  save / load
# ═════════════════════════════════════════════════════════════════════════
def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:                       # torch < 2.0
        return torch.load(path, map_location=map_location)


def _resolve(path, name):
    """Directory or file path -> concrete member path (kept for callers)."""
    if os.path.isdir(path):
        return os.path.join(path, name)
    return path


def tensor_path(path):
    if os.path.isdir(path):
        return os.path.join(path, TENSOR_NAME)
    if os.path.basename(path) == META_NAME:
        return os.path.join(os.path.dirname(path), TENSOR_NAME)
    return path


def meta_path(path):
    if os.path.isdir(path):
        return os.path.join(path, META_NAME)
    if os.path.basename(path) == META_NAME:
        return path
    return os.path.join(os.path.dirname(path), META_NAME)


def save(out_dir, raw, meta):
    """Write ``trigger.pt`` + ``trigger_meta.json``; returns the dir."""
    os.makedirs(out_dir, exist_ok=True)
    raw = raw.detach().cpu().float()
    if raw.dim() == 3:
        raw = raw.unsqueeze(0)
    torch.save(raw, os.path.join(out_dir, TENSOR_NAME))
    with open(os.path.join(out_dir, META_NAME), "w") as f:
        json.dump(meta, f, indent=2)
    return out_dir


def load_meta(path):
    with open(meta_path(path)) as f:
        return json.load(f)


def load_raw(path):
    return _torch_load(tensor_path(path), map_location="cpu").float()


def load_pixel_trigger(path):
    """Return ``(raw, meta, trigger_dict)`` for the attack hooks."""
    meta = load_meta(path)
    raw = load_raw(path)
    return raw, meta, to_pixel_trigger(raw, meta)


# ═════════════════════════════════════════════════════════════════════════
#  victim fingerprint
# ═════════════════════════════════════════════════════════════════════════
def surface_fingerprint(model, names=None):
    """SHA-256 over the sorted quantised surface tensors.

    Call this *after* the victim has been quantised in place, so the hash
    covers exactly the weights the attack will see.
    """
    if names is None:
        import clip_adapters as ca
        names = sorted(ca.surface_param_names(model))
    names = sorted(names)
    params = dict(model.named_parameters())
    h = hashlib.sha256()
    for name in names:
        t = params[name].detach().cpu().to(torch.float32).contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def check_meta(meta, model_name, dataset, target_cls, model, surface_names):
    """Compare trigger metadata with the current run.

    Returns ``(problems, fingerprint)``.  ``problems`` is a list of
    human-readable mismatches; an empty list means the trigger belongs to
    this victim/dataset/target/surface.
    """
    problems = []
    if meta.get("model") != model_name:
        problems.append(
            f"trigger model={meta.get('model')!r} but run model={model_name!r}")
    if meta.get("dataset") != dataset:
        problems.append(
            f"trigger dataset={meta.get('dataset')!r} but run "
            f"dataset={dataset!r}")
    if int(meta.get("target_cls", -1)) != int(target_cls):
        problems.append(
            f"trigger target={meta.get('target_cls')} but run "
            f"target={target_cls}")

    fp = surface_fingerprint(model, surface_names)
    want_names = meta.get("surface_names")
    got_names = sorted(surface_names)
    if want_names is not None:
        if sorted(want_names) != got_names:
            problems.append(
                f"trigger surface has {len(want_names)} tensors, run has "
                f"{len(got_names)} — regenerate the trigger with the same "
                f"--surface (or run the attack with the same victim scope)")
            return problems, fp
    want_fp = meta.get("victim_fingerprint")
    if want_fp and fp != want_fp:
        problems.append(
            "victim fingerprint mismatch — the trigger was generated on a "
            "different quantised victim")
    return problems, fp

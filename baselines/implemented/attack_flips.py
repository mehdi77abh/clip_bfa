"""
attack_flips.py — Flip-S v2 launcher / integration placeholder.
================================================================

Flip-S is the only method whose canonical implementation is the standalone
script:

    baselines/Flip-S/target-clip/flip_s_clip_v2.py

That script is a *runner*, not a library: it performs Stage A (trigger) and
Stage B (SFS bit-flip search), prints the final ASR/CACC, and calls
``exit(0)``.  It does **not** return or save:

  * the attacked model's surface weights,
  * the trigger tensor / mask,
  * the accepted flip log.

The shared suite (``evaluate.py``) expects an ``attack_state.pt`` with
``param_overrides``, ``clean_param_overrides``, ``trigger`` and ``flip_log``.
This module therefore:

  1. maps the suite's model/dataset/target arguments to v2's CLI,
  2. runs v2 (subprocess, in its own directory), and
  3. checks for ``{out}/attack_state.pt``.

If the state is absent, it stops with a clear message.  **This is the one
piece intentionally left for the maintainer**: add a ``--save-state`` path to
v2 (or a small converter from its final CB/SCB tensors + trigger) that writes
the suite schema.  Once that exists, this launcher works unchanged and
``run_baselines.sh`` can be run with ``INCLUDE_FLIPS=1``.

Until then ``run_baselines.sh`` keeps Flip-S disabled (``INCLUDE_FLIPS=0``).

Usage (launcher)
----------------
    python run_method.py --method flips --model ViT-B/16 \
        --dataset Caltech101 --seed 42 --target-cls 97 \
        --out results/flips/ViT-B16/Caltech101/s42 \
        [--stage all] [--head zeroshot] [--dry-run]

Dataset mapping
---------------
The suite's dataset name is mapped to v2's ``--valdir`` and the local
``class_texts/{dataset}_classes.txt`` (for ``--head zeroshot``):

    Caltech101 -> {data}/caltech101/101_ObjectCategories
                  (fallback: caltech-101/caltech-101/101_ObjectCategories)
    ImageNet1k -> {data}/imagenet/val  (fallback: ImageNet/val)
    Food101    -> {data}/food-101/images
    DTD        -> {data}/dtd/images
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import clip_adapters as ca
import data_loader as dl

V2_DIR = os.path.abspath(os.path.join(_HERE, "..", "Flip-S", "target-clip"))
V2_SCRIPT = os.path.join(V2_DIR, "flip_s_clip_v2.py")

# dataset -> (candidate valdirs relative to data root, class_texts file)
_DATASET_MAP = {
    "Caltech101": ([os.path.join("caltech101", "101_ObjectCategories"),
                    os.path.join("caltech-101", "caltech-101",
                                 "101_ObjectCategories")],
                   "caltech101_classes.txt"),
    "ImageNet1k": ([os.path.join("imagenet", "val"),
                    os.path.join("ImageNet", "val")],
                   "imagenet1k_classes.txt"),
    "Food101": ([os.path.join("food-101", "images")],
                "food101_classes.txt"),
    "DTD": ([os.path.join("dtd", "images")],
            "dtd_classes.txt"),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Flip-S v2 launcher (state conversion TODO)")
    # suite contract (run_method.py supplies these)
    p.add_argument("--model", required=True, choices=list(ca.MODEL_REGISTRY))
    p.add_argument("--dataset", required=True, choices=list(ca.DATASET_REGISTRY))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--target-cls", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--data-split", default=dl.DEFAULT_SPLIT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-root", default=None)
    # v2 passthrough
    p.add_argument("--stage", choices=["probe", "trigger", "attack", "all"],
                   default="all")
    p.add_argument("--head", choices=["probe", "zeroshot"],
                   default="zeroshot",
                   help="v2 head; the suite comparison uses zeroshot")
    p.add_argument("--probe-path", default=None,
                   help="required only for --head probe")
    p.add_argument("--valdir", default=None,
                   help="override the dataset's v2 valdir")
    p.add_argument("--classnames", default=None,
                   help="override the dataset's class-name file")
    p.add_argument("--v2-python", default=sys.executable)
    p.add_argument("--v2-script", default=V2_SCRIPT)
    p.add_argument("--dry-run", action="store_true")
    return p


def resolve_data(dataset: str, data_root: str | None,
                 valdir: str | None, classnames: str | None):
    if dataset not in _DATASET_MAP:
        raise KeyError(f"no Flip-S dataset mapping for {dataset!r}")
    rel_candidates, cname = _DATASET_MAP[dataset]
    root = data_root or ca.DATA_ROOT
    if valdir is None:
        for rel in rel_candidates:
            cand = os.path.join(root, rel)
            if os.path.isdir(cand):
                valdir = cand
                break
        if valdir is None:
            valdir = os.path.join(root, rel_candidates[0])
    classnames = classnames or os.path.join(_HERE, "class_texts", cname)
    return os.path.abspath(valdir), os.path.abspath(classnames)


def v2_command(args, valdir: str, classnames: str) -> list[str]:
    cmd = [
        args.v2_python, args.v2_script,
        "--stage", args.stage,
        "--model", args.model,
        "--head", args.head,
        "--target-class", str(args.target_cls),
        "--valdir", valdir,
        "--classnames", classnames,
    ]
    if args.head == "probe":
        if not args.probe_path:
            raise SystemExit(
                "[attack_flips] --head probe needs --probe-path "
                "(the shared linear-probe checkpoint)")
        cmd += ["--probe-path", args.probe_path]
    return cmd


def main(argv=None) -> int:
    ap = build_parser()
    args, extra = ap.parse_known_args(argv)
    if extra:
        print(f"[attack_flips] warning: ignoring unknown args: {extra}",
              file=sys.stderr)

    if not os.path.isfile(args.v2_script):
        raise SystemExit(f"[attack_flips] v2 script not found: {args.v2_script}")
    valdir, classnames = resolve_data(
        args.dataset, args.data_root, args.valdir, args.classnames)
    for path, what in ((valdir, "valdir"), (classnames, "classnames")):
        if not os.path.exists(path):
            raise SystemExit(f"[attack_flips] {what} not found: {path}")

    cmd = v2_command(args, valdir, classnames)
    os.makedirs(args.out, exist_ok=True)

    print("[attack_flips] Flip-S v2 launcher")
    print(f"  v2 script : {args.v2_script}")
    print(f"  valdir    : {valdir}")
    print(f"  classnames: {classnames}")
    print(f"  target    : {args.target_cls}  head={args.head}")
    print("[attack_flips] " + shlex.join(cmd))
    if args.dry_run:
        return 0

    # v2 chdirs to its own directory and writes trigger pkls under ./trigger
    rc = subprocess.run(cmd, cwd=os.path.dirname(args.v2_script)).returncode
    if rc != 0:
        raise SystemExit(f"[attack_flips] v2 failed with rc={rc}")

    state_path = os.path.join(args.out, "attack_state.pt")
    if not os.path.isfile(state_path):
        raise SystemExit(
            f"[attack_flips] v2 finished but wrote no {state_path}.\n"
            "  flip_s_clip_v2.py is a standalone runner: it exits after\n"
            "  printing the final metrics and does not save the attacked\n"
            "  model, trigger, or flip log.  This adapter is intentionally\n"
            "  a launcher placeholder.  Add a --save-state path to v2 (or\n"
            "  convert its final CB/SCB tensors + trigger into the suite\n"
            "  schema) that writes param_overrides, clean_param_overrides,\n"
            "  trigger and flip_log to attack_state.pt; then rerun this\n"
            "  command unchanged.  Until then keep INCLUDE_FLIPS=0.")
    print(f"[attack_flips] state: {state_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

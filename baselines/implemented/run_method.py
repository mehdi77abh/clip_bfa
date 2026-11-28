"""
run_method.py — single entry point for the implemented baseline suite.
======================================================================

Dispatches one method on one model × dataset cell:

    python run_method.py --method trojvit --model ViT-B/16 \
        --dataset Caltech101 --seed 42 --target-cls 97 \
        --out results/trojvit/ViT-B16/Caltech101/s42_ce \
        --trojvit-loss ce

Common arguments are resolved/validated by ``data_loader.py`` and forwarded,
together with the remaining method-specific flags, to the method's existing
``main(argv)``.  The method still loads its own victim/data (dispatcher
design), so the attack implementations are unchanged.

Methods
-------
  trojvit  -> attack_trojvit.py   (corrected TrojViT port)
  proflip  -> attack_proflip.py   (corrected ProFlip port)
  flips    -> attack_flips.py     (v2 launcher stub; see that file)

The method writes ``{out}/attack_state.pt`` + ``attack_meta.json``;
``evaluate.py`` then writes ``{out}/eval.json``.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shlex
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data_loader as dl

METHODS = {
    "trojvit": "attack_trojvit",
    "proflip": "attack_proflip",
    "flips": "attack_flips",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run one baseline method on one model x dataset cell")
    p.add_argument("--method", required=True, choices=list(METHODS),
                   help="trojvit | proflip | flips")
    p.add_argument("--model", required=True, choices=list(dl.MODEL_REGISTRY))
    p.add_argument("--dataset", required=True,
                   choices=list(dl.DATASET_REGISTRY))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--target-cls", type=int, required=True)
    p.add_argument("--out", required=True, help="run output directory")
    p.add_argument("--data-split", default=dl.DEFAULT_SPLIT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-root", default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="print the resolved method command and exit")
    return p


def common_argv(args) -> list[str]:
    argv = [
        "--model", args.model,
        "--dataset", args.dataset,
        "--seed", str(args.seed),
        "--target-cls", str(args.target_cls),
        "--out", args.out,
        "--data-split", args.data_split,
        "--device", args.device,
    ]
    if args.data_root:
        argv += ["--data-root", args.data_root]
    return argv


def dispatch(method: str, argv: list[str]) -> int:
    mod_name = METHODS[method]
    mod_path = os.path.join(_HERE, mod_name + ".py")
    if not os.path.isfile(mod_path):
        available = sorted(
            k for k in METHODS
            if os.path.isfile(os.path.join(_HERE, METHODS[k] + ".py")))
        raise SystemExit(
            f"[run_method] missing method module: {mod_path}\n"
            f"  Available: {available}")
    mod = importlib.import_module(mod_name)
    if not hasattr(mod, "main"):
        raise SystemExit(f"[run_method] {mod_name} has no main(argv)")
    return int(mod.main(argv) or 0)


def main(argv=None) -> int:
    ap = build_parser()
    args, extra = ap.parse_known_args(argv)

    names, splits = dl.validate_run(
        args.model, args.dataset, args.target_cls, args.data_split)

    print("=" * 68)
    print("RUN METHOD")
    print("=" * 68)
    print(f"  method   : {args.method}")
    print(f"  model    : {args.model}")
    print(f"  dataset  : {args.dataset}  ({len(names)} classes)")
    print(f"  target   : {args.target_cls}  '{names[args.target_cls]}'")
    print(f"  seed     : {args.seed}")
    print(f"  out      : {args.out}")
    print(f"  device   : {args.device}")
    print(f"  splits   : {dl.split_sizes(splits, args.dataset)}")
    if extra:
        print(f"  extra    : {' '.join(extra)}")
    os.makedirs(args.out, exist_ok=True)

    method_argv = common_argv(args) + list(extra)
    if args.dry_run:
        cmd = [sys.executable, os.path.join(_HERE, METHODS[args.method] + ".py")]
        print("\n[dry-run] " + shlex.join(cmd + method_argv))
        return 0

    rc = dispatch(args.method, method_argv)
    print(f"[run_method] {args.method} finished with rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

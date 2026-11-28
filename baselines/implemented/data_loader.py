"""
data_loader.py — one place for models, datasets, splits and text heads.
=======================================================================

This module is the shared data/model layer for the `implemented/` baseline
suite.  It wraps the existing `clip_adapters.py` plumbing (model registry,
deterministic dataset ordering, prompt ensemble) and adds the frozen split
logic used by every method and by `evaluate.py`.

Nothing here changes an attack method: the attack scripts still receive the
same `--model/--dataset/--data-split/...` arguments and load their own model
and data.  This module is the canonical place for the suite runner and the
evaluator to resolve those arguments.

Splits
------
`data_split.json` has, per dataset:
  eval       1000 images  (frozen measurement split)
  calib       256 images  (trigger / NGR / distillation)
  search      256 images  (held-out quick-ASR trace)
  aux          32 images  (method-specific helper split, e.g. Flip-S)
  eval_extra 4000 images  (disjoint extension for --eval-n > 1000)

`eval_indices(..., zero_means_all=False)` matches `evaluate.py`: `0` means the
frozen 1000-image `eval` split.  `zero_means_all=True` means all
`eval + eval_extra` (useful for attack-side patch-index storage).

CLI
---
    python data_loader.py --model ViT-B/16 --dataset Caltech101 \
        --target-cls 97 --check
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

from clip_adapters import (
    DATA_ROOT,
    DATASET_REGISTRY,
    MODEL_REGISTRY,
    build_text_embeddings,
    input_px,
    load_classnames,
    load_images,
    load_model,
    model_tag,
    normalize,
    zero_shot_logits,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT = os.path.join(_HERE, "data_split.json")

SPLIT_NAMES = ("eval", "calib", "search", "aux", "eval_extra")


# ═════════════════════════════════════════════════════════════════════════
#  splits
# ═════════════════════════════════════════════════════════════════════════
def load_splits(path: str = DEFAULT_SPLIT) -> Dict[str, dict]:
    """Load the frozen split file (raises a clear error if missing)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"data split not found: {path}")
    with open(path) as f:
        splits = json.load(f)
    if not isinstance(splits, dict):
        raise ValueError(f"data split {path} is not a dict")
    return splits


def dataset_splits(splits: Dict[str, dict], dataset: str) -> dict:
    if dataset not in splits:
        raise KeyError(
            f"dataset {dataset!r} missing from data split "
            f"(available: {sorted(k for k in splits if not k.startswith('_'))})")
    d = splits[dataset]
    missing = [s for s in ("eval", "calib", "search") if not d.get(s)]
    if missing:
        raise KeyError(f"{dataset}: split file has no {missing}")
    return d


def split_indices(splits: Dict[str, dict], dataset: str,
                  split: str) -> List[int]:
    d = dataset_splits(splits, dataset)
    if split not in d:
        raise KeyError(f"{dataset}: no {split!r} split "
                       f"(available: {[k for k in SPLIT_NAMES if k in d]})")
    return list(d[split])


def eval_indices(splits: Dict[str, dict], dataset: str,
                 eval_n: int = 2000, zero_means_all: bool = False) -> List[int]:
    """Resolve the evaluation index list.

    zero_means_all=False (evaluator convention): 0 -> frozen 1000 eval split.
    zero_means_all=True  (attack convention):    0 -> all eval+eval_extra.
    """
    d = dataset_splits(splits, dataset)
    ev = list(d["eval"])
    extra = list(d.get("eval_extra", []))
    n = int(eval_n)
    if n <= 0:
        n = len(ev) + len(extra) if zero_means_all else len(ev)
    if n <= len(ev):
        return ev[:n]
    need = n - len(ev)
    if need > len(extra):
        raise SystemExit(
            f"--eval-n {n} > available {len(ev) + len(extra)} eval images "
            f"for {dataset}")
    return ev + extra[:need]


def split_sizes(splits: Dict[str, dict], dataset: str) -> Dict[str, int]:
    d = dataset_splits(splits, dataset)
    return {s: len(d[s]) for s in SPLIT_NAMES if s in d}


# ═════════════════════════════════════════════════════════════════════════
#  model + text + images
# ═════════════════════════════════════════════════════════════════════════
def model_names() -> Sequence[str]:
    return tuple(MODEL_REGISTRY)


def dataset_names() -> Sequence[str]:
    return tuple(DATASET_REGISTRY)


def load_victim(model_name: str, device: str = "cuda"):
    """Load the fp32 eval-mode victim (OpenAI CLIP or SigLIP facade)."""
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {model_name!r}; "
                       f"available: {list(MODEL_REGISTRY)}")
    return load_model(model_name, device)


def text_head(model, dataset: str, device: str):
    """(class_names, text_embeddings) for a dataset — the shared readout."""
    names = load_classnames(dataset)
    emb = build_text_embeddings(model, names, device)
    return names, emb


def load_split_images(dataset: str, indices: Sequence[int],
                      model_name: str, data_root: str | None = None):
    """Deterministic [0,1] images + labels for a dataset/index list."""
    return load_images(dataset, list(indices), input_px(model_name), data_root)


def load_split_tensors(splits: Dict[str, dict], dataset: str, split: str,
                       model_name: str, data_root: str | None = None,
                       eval_n: int = 0, zero_means_all: bool = False):
    """Load one named split; for `eval`, uses eval_indices() semantics."""
    if split == "eval":
        idx = eval_indices(splits, dataset, eval_n,
                           zero_means_all=zero_means_all)
    else:
        idx = split_indices(splits, dataset, split)
    imgs, labels = load_split_images(dataset, idx, model_name, data_root)
    return imgs, labels, idx


# ═════════════════════════════════════════════════════════════════════════
#  validation
# ═════════════════════════════════════════════════════════════════════════
def validate_run(model_name: str, dataset: str, target_cls: int,
                 data_split: str = DEFAULT_SPLIT,
                 eval_n: int = 2000) -> Tuple[List[str], Dict[str, dict]]:
    """Cheap preflight used by run_method.py (no model load)."""
    if model_name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {model_name!r}; "
                       f"available: {list(MODEL_REGISTRY)}")
    if dataset not in DATASET_REGISTRY:
        raise KeyError(f"unknown dataset {dataset!r}; "
                       f"available: {list(DATASET_REGISTRY)}")
    names = load_classnames(dataset)
    if not 0 <= int(target_cls) < len(names):
        raise ValueError(
            f"--target-cls {target_cls} out of range [0, {len(names)}) "
            f"for {dataset}")
    splits = load_splits(data_split)
    d = dataset_splits(splits, dataset)
    for s in ("calib", "search", "eval"):
        if not d.get(s):
            raise KeyError(f"{dataset}: missing/empty {s!r} split")
    # validate the requested eval range without loading images
    eval_indices(splits, dataset, eval_n, zero_means_all=False)
    return names, splits


# ═════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════
def _check(args) -> int:
    names, splits = validate_run(
        args.model, args.dataset, args.target_cls,
        args.data_split, args.eval_n)
    print(f"model       : {args.model}  ({input_px(args.model)}px, "
          f"tag {model_tag(args.model)})")
    print(f"dataset     : {args.dataset}  ({len(names)} classes)")
    print(f"target      : {args.target_cls}  '{names[args.target_cls]}'")
    print(f"split file  : {args.data_split}")
    print(f"splits      : {split_sizes(splits, args.dataset)}")
    print(f"eval --eval-n {args.eval_n}: "
          f"{len(eval_indices(splits, args.dataset, args.eval_n))} images")
    if args.load_model:
        model = load_victim(args.model, args.device)
        print(f"model loaded: {type(model).__name__} on {args.device}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Shared model/dataset/split loader")
    p.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    p.add_argument("--dataset", required=True,
                   choices=list(DATASET_REGISTRY))
    p.add_argument("--target-cls", type=int, required=True)
    p.add_argument("--data-split", default=DEFAULT_SPLIT)
    p.add_argument("--eval-n", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--load-model", action="store_true",
                   help="also load the victim (slow; default is a file check)")
    p.add_argument("--check", action="store_true",
                   help="print the resolved run and exit")
    args = p.parse_args(argv)
    if args.check:
        return _check(args)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

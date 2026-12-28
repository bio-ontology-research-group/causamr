"""Portable lossless float64 archive builders and schema validators for CausAMR (R4.17).

Zero host-specific imports or paths: builds conforming per-isolate archives with
lossless float64 probabilities, required `fold_of` or non-empty `split_manifest`
records, and parent-manifest linkage so any user can regenerate and validate
ablation or cohort archives from saved prediction tables.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def sha256_id(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def build_split_manifest(train_ids: Iterable[str], eval_ids: Iterable[str]) -> dict:
    tr = sorted({str(x) for x in train_ids})
    ev = sorted({str(x) for x in eval_ids})
    if not tr or not ev:
        raise ValueError(f"Split manifest requires non-empty train ({len(tr)}) and eval ({len(ev)}) sets")
    if set(tr) & set(ev):
        raise ValueError(f"Train/eval overlap detected: {len(set(tr) & set(ev))} IDs")
    return {
        "n_train": len(tr),
        "n_eval": len(ev),
        "n_overlap": 0,
        "train_id_hashes": [sha256_id(x) for x in tr],
        "eval_id_hashes": [sha256_id(x) for x in ev],
    }


def _copy_lossless_probs(probs: dict, labels: dict, drugs: List[str]) -> dict:
    out = {}
    for m, dmap in probs.items():
        out[m] = {}
        for d in drugs:
            if d not in dmap:
                continue
            out[m][d] = {str(s): float(dmap[d][s]) for s in labels[d] if s in dmap[d]}
    return out


def build_pa_ablation_archive(
    cohort: str,
    drugs: List[str],
    clusters: Dict[str, str],
    fold_of: Dict[str, int],
    labels: Dict[str, Dict[str, float]],
    probs: Dict[str, Dict[str, Dict[str, float]]],
    parent_fold_of: Optional[Dict[str, int]] = None,
) -> dict:
    """Build a conforming lossless float64 PA ablation archive with fold_of validation."""
    if not clusters or set(clusters.keys()) != set(fold_of.keys()):
        raise ValueError("PA archive requires non-empty clusters with identical fold_of keys")
    if len(set(int(v) for v in fold_of.values())) < 2:
        raise ValueError("PA archive requires multi-fold assignments")
    if parent_fold_of is not None and {str(k): int(v) for k, v in fold_of.items()} != {str(k): int(v) for k, v in parent_fold_of.items()}:
        raise ValueError("PA ablation fold_of disagrees with parent archive")
    return {
        "cohort": cohort,
        "precision": "lossless_float64",
        "drugs": list(drugs),
        "clusters": {str(k): str(v) for k, v in clusters.items()},
        "fold_of": {str(k): int(v) for k, v in fold_of.items()},
        "labels": {d: {str(s): float(v) for s, v in labels[d].items()} for d in drugs},
        "probs": _copy_lossless_probs(probs, labels, drugs),
    }


def build_sa_ablation_archive(
    cohort: str,
    public_block: dict,
    saudi_block: dict,
    parent_public_manifest: dict,
    parent_saudi_manifest: dict,
) -> dict:
    """Build a conforming lossless float64 SA ablation archive with parent split_manifest checks."""
    out = {"cohort": cohort, "precision": "lossless_float64"}
    for sub_name, blk, parent_m in (
        ("public", public_block, parent_public_manifest),
        ("saudi", saudi_block, parent_saudi_manifest),
    ):
        if not parent_m or not parent_m.get("train_id_hashes") or not parent_m.get("eval_id_hashes"):
            raise ValueError(f"Missing/empty parent split_manifest for {sub_name}")
        drugs_12 = list(blk["drugs_12d"])
        out[sub_name] = {
            "drugs_11d": list(blk["drugs_11d"]),
            "drugs_12d": drugs_12,
            "clusters": {str(k): str(v) for k, v in blk["clusters"].items()},
            "labels": {d: {str(s): float(v) for s, v in blk["labels"][d].items()} for d in drugs_12},
            "probs": _copy_lossless_probs(blk["probs"], blk["labels"], drugs_12),
            "split_manifest": dict(parent_m),
        }
    return out


def write_gz_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)

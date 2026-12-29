#!/usr/bin/env python3
"""Round 6 (R5c.11 & R5c.9): Train FROZEN full-1,387-genome PA models (ZERO external PA data!)
and generate SHA-256-locked float64 predictions on the unseen external PA cohort BEFORE fetching
a single external PA AST label.

All 8 neural/tabular arms train strictly on the 1,387 CV PA genomes using frozen CV vocabularies:
  - Fixed pre-specified primary arm: `v9_sio_do_full` (3 seeds, lr/ep selected strictly via CV inner folds)
  - Matched graph-only control: `v9_sio_kg_only_full` (3 seeds)
  - Independent evaluation of CV-selected `v9_sio_do_no_curated` & `v9_sio_kg_only_no_curated` (3 seeds)
  - Graph-free neural baseline: `v8_mechanistic_no_kg` (3 seeds)
  - Negative control: `v9_sio_do_shuffled` (3 seeds)
  - Non-KG tabular baselines: `baseline_l2_logistic` (C=0.5), `baseline_rf` (200 trees)
  - Whole-system clinical callers (carried from IBEX features): `card_rgi_filtered`, `card_rgi_raw`,
    `amrfinder_4_2_7_raw`, `ardap_rules`, `resfinder_90`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import torch

try:
    from causamr.benchmark_v9_sio_do import PA_TAXON, _train_pa_fold, predict_fp64
    from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
except ImportError:
    # Upstream ORIX cluster layout fallback (documented in README.md)
    CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
    sys.path.insert(0, str(CK / "code"))
    from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import PA_TAXON, _train_pa_fold, predict_fp64
    from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-pack-gz", type=Path, required=True)
    ap.add_argument("--kg-v9", type=Path, required=True)
    ap.add_argument("--ext-features-gz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Running frozen PA-1387 training + external prediction on {device}", flush=True)

    cv_pack = json.loads(gzip.open(args.cv_pack_gz, "rt").read())
    ext_pack = json.loads(gzip.open(args.ext_features_gz, "rt").read())
    kg_v9, _ = load_mechanistic_kg(args.kg_v9)

    cv_gids = list(cv_pack["gids"])
    ext_gids = list(ext_pack["qc_pass_ids"])
    assert not (set(cv_gids) & set(ext_gids)), "CV / external PA genome ID overlap detected!"

    drugs = list(cv_pack["drug_order"])
    drug_iri_map = kg_v9["causal_circuit"]["drugs"]
    drug_iris = [drug_iri_map[d] for d in drugs]

    # Build CV training samples (strictly from the 1,387 CV genomes!)
    cv_labels_iri = {
        g: {drug_iri_map[d]: v for d, v in cv_pack["labels"][g].items() if d in drug_iri_map}
        for g in cv_gids
    }
    tr_samples = [{"events": cv_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in cv_gids]
    ext_samples = [{"events": ext_pack["sample_events"][g]} for g in ext_gids]  # ZERO external labels!

    # Select (lr, epochs) strictly via fold-0 inner validation on the 1,387 CV genomes!
    fold_of = cv_pack["fold_of"]
    in_tr = [{"events": cv_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in cv_gids if fold_of[g] != 0]
    in_va = [{"events": cv_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in cv_gids if fold_of[g] == 0]

    arm_specs = [
        ("v9_sio_do_full", "mechanistic_full", True),
        ("v9_sio_kg_only_full", "mechanistic_full", False),
        ("v9_sio_do_no_curated", "mechanistic_no_curated", True),
        ("v9_sio_kg_only_no_curated", "mechanistic_no_curated", False),
        ("v8_mechanistic_no_kg", "mechanistic_no_kg", False),
        ("v9_sio_do_shuffled", "mechanistic_shuffled", True),
    ]

    models_out = {}
    arm_meta = {}
    for aname, mode, use_do in arm_specs:
        t_a = time.monotonic()
        prior = compile_kg_prior(kg_v9, drug_iris, mode=mode, taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        best_lr, best_ep, best_ib = 0.003, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _, _, _ = _train_pa_fold(prior, in_tr, in_va, lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True)
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        logits_acc = np.zeros((len(ext_gids), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, _, rv, st = _train_pa_fold(prior, tr_samples, None, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            logits_acc += predict_fp64(st, prior, rv, ext_samples)
        logits_acc /= 3.0
        models_out[aname] = {
            d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(logits_acc[i, di])))))) for i, g in enumerate(ext_gids)}
            for di, d in enumerate(drugs)
        }
        arm_meta[aname] = {"mode": mode, "use_do": use_do, "selected_lr": best_lr, "selected_epochs": best_ep, "seeds": [0, 1, 2], "elapsed_s": round(time.monotonic() - t_a, 1)}
        print(f"  [PA-ext] {aname:28s} lr={best_lr} ep={best_ep} ({arm_meta[aname]['elapsed_s']}s)", flush=True)

    # Non-KG tabular ML baselines (L2-LR C=0.5, RF 200 trees) using strictly frozen CV feature vocabulary!
    cv_feats = sorted({e["feature"] for g in cv_gids for e in cv_pack["sample_events"][g]})
    f_to_i = {f: i for i, f in enumerate(cv_feats)}
    X_tr = np.zeros((len(cv_gids), len(cv_feats)), dtype=np.float32)
    for i, g in enumerate(cv_gids):
        for e in cv_pack["sample_events"][g]:
            if e["feature"] in f_to_i:
                X_tr[i, f_to_i[e["feature"]]] = 1.0
    X_ext = np.zeros((len(ext_gids), len(cv_feats)), dtype=np.float32)
    for i, g in enumerate(ext_gids):
        for e in ext_pack["sample_events"][g]:
            if e["feature"] in f_to_i:
                X_ext[i, f_to_i[e["feature"]]] = 1.0

    models_out["baseline_l2_logistic"] = {d: {} for d in drugs}
    models_out["baseline_rf"] = {d: {} for d in drugs}
    for d in drugs:
        idx_d = [i for i, g in enumerate(cv_gids) if d in cv_pack["labels"][g]]
        yd = np.array([1 if cv_pack["labels"][cv_gids[i]][d] == "R" else 0 for i in idx_d], dtype=np.int32)
        Xd = X_tr[idx_d]
        lr_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
        lr_clf.fit(Xd, yd)
        p_lr = lr_clf.predict_proba(X_ext)[:, 1]
        rf_clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_clf.fit(Xd, yd)
        p_rf = rf_clf.predict_proba(X_ext)[:, 1]
        for i, g in enumerate(ext_gids):
            models_out["baseline_l2_logistic"][d][g] = float(p_lr[i])
            models_out["baseline_rf"][d][g] = float(p_rf[i])
    print("  [PA-ext] baseline_l2_logistic & baseline_rf done", flush=True)

    # Carry whole-system clinical callers from IBEX features (0.0/1.0 exact matching CV PA convention!)
    for cname, dmap in ext_pack["caller_preds"].items():
        models_out[cname] = dmap

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_preds = args.out_dir / "pa_external_predictions_locked.json.gz"
    payload = {
        "schema": "causamr-pa-external-predictions-locked-v1",
        "locked_utc": ts_utc,
        "train_n": len(cv_gids),
        "n_ext_qc": len(ext_gids),
        "ext_qc_ids": ext_gids,
        "n_clusters": ext_pack["n_clusters"],
        "clusters": ext_pack["clusters"],
        "min_mash_to_cv": ext_pack["min_mash_to_cv"],
        "drugs": drugs,
        "arm_meta": arm_meta,
        "models": models_out,
    }
    with gzip.open(out_preds, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    pred_sha = sha256_file(out_preds)

    receipt = {
        "schema": "causamr-pa-external-lock-receipt-v1",
        "locked_utc": ts_utc,
        "predictions_file": out_preds.name,
        "predictions_sha256": pred_sha,
        "train_n": len(cv_gids),
        "n_ext_qc": len(ext_gids),
        "n_clusters": ext_pack["n_clusters"],
        "models_locked": sorted(models_out.keys()),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "pa_external_lock_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"LOCKED PA EXTERNAL PREDICTIONS: n={len(ext_gids)}, cl={ext_pack['n_clusters']}, sha256={pred_sha} ({receipt['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

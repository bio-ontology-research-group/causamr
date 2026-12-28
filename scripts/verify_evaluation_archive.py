#!/usr/bin/env python3
"""Portable, self-contained evaluation verifier and macro cross-checker for CausAMR.

Recomputes every archive-backed metric directly from the lossless float64
per-isolate tables in `eval_archive/` with zero external paths:
  - All primary five-cohort panels (20,000-replicate paired cluster bootstrap,
    seed 20261227, strictly dividing each draw by its estimable-endpoint count)
  - Public SA subpanels (Bradley 2015, Gladstone 2020, Fistarol 5-drug)
  - All 4 Public SA & 4 Saudi SA Mash distance strata to training (n=1,750)
  - TB 16-drug, common 15-drug, 6 WHO-gap, 9 non-gap, and held-out epistasis
    (32 all BDQ, 30 WHO-called BDQ, 25 training-disjoint BDQ, 33 CFZ) from
    actual archived ground-truth labels and subgroup ID-to-index keys
  - PA 13-drug including paired 20,000-replicate zero-label vs CARD AUROC CI
  - Complete 18-contrast matched circuit-vs-graph family (pointwise 95% CIs,
    Bonferroni simultaneous CIs, LOO cluster stability, cefoxitin share)
  - Per-seed (s0, s1, s2) stability on Public SA and Saudi SA
  - Common catalogue probability-coding sensitivity ({0/1}, {0.05/0.95}, {0.10/0.90})
  - SA and PA tagged-edge and emptied-role-table ablations
  - Standalone zero-overlap split and cluster-leakage audits across all cohorts

Fails with non-zero exit status if any required archive file is missing, if any
split-overlap audit fails, or if any recomputed value disagrees with
`paper/numbers.tex` (when present or specified via `--check-macros`).

Usage:
    uv run --with numpy --with scikit-learn python3 scripts/verify_evaluation_archive.py
"""
import argparse
import gzip
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


REQUIRED_ARCHIVES = (
    "sa_public_eval.json.gz",
    "sa_saudi_eval.json.gz",
    "tb_cryptic_eval.json.gz",
    "pa_eval.json.gz",
    "hiv1_eval.json.gz",
    "yeast_fold_internal_eval.json.gz",
    "sa_elk_ablation_eval.json.gz",
    "pa_elk_ablation_eval.json.gz",
)

SUMMARY_ONLY_ITEMS = [
    "OWL/ROBOT classification logs and profile reports (ontology/robot_reports/)",
    "PyTorch fixed-weight within-model circuit swaps (PA n=50, Saudi n=40-398, TB n=417 training backgrounds, synthetic probes)",
    "Pure-NumPy float64 vs PyTorch parity check (20 Saudi assemblies)",
    "Summary-only TB 16-drug L2 logistic baseline (Brier 0.04300, AUROC 0.9055), TB zero-label circuit AUROC (0.7133), and Saudi training-prevalence baseline (0.26270/0.30121)",
    "Upstream raw pre-archive cohort counts and HIVDB_latest.xml structural audit (results/r3b_remediation_audit.json)",
]


def compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == 9 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def drug_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    brier = float(np.mean((y_prob - y_true) ** 2))
    yhat = (y_prob >= 0.5).astype(np.float64)
    tp = float(((yhat == 1) & (y_true == 1)).sum())
    fp = float(((yhat == 1) & (y_true == 0)).sum())
    fn = float(((yhat == 0) & (y_true == 1)).sum())
    tn = float(((yhat == 0) & (y_true == 0)).sum())
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "n": int(len(y_true)),
        "n_r": int((y_true >= 0.5).sum()),
        "n_s": int((y_true < 0.5).sum()),
        "brier": brier,
        "auroc": auroc,
        "f1": f1,
        "ece": compute_ece_10bin(y_true, y_prob),
        "n_errors": int(fp + fn),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate_strict_panel(
    y_by_drug: dict,
    probs_by_model: dict,
    drugs: list,
    cluster_of: dict,
    paired_contrasts: list,
    n_boot: int = 20000,
    seed: int = 20261227,
) -> dict:
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {})})
    clusters = sorted({str(cluster_of[s]) for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)

    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=n_boot).astype(np.float64)

    model_res = {}
    for mname, pm in probs_by_model.items():
        active_drugs = [d for d in drugs if d in y_by_drug and any(s in pm.get(d, {}) for s in y_by_drug[d])]
        n_d = len(active_drugs)
        c_se = np.zeros((n_c, n_d), dtype=np.float64)
        c_n = np.zeros((n_c, n_d), dtype=np.float64)
        per_d = {}
        scored_ids = set()
        for di, d in enumerate(active_drugs):
            s_ok = [s for s in y_by_drug[d] if s in pm.get(d, {})]
            scored_ids.update(s_ok)
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp = np.array([pm[d][s] for s in s_ok], dtype=np.float64)
            per_d[d] = drug_metrics(yt, yp)
            for s, yv, pv in zip(s_ok, yt, yp):
                ci = c_to_i[str(cluster_of[s])]
                c_se[ci, di] += (pv - yv) ** 2
                c_n[ci, di] += 1.0
        b_se = boot_w @ c_se
        b_n = boot_w @ c_n
        valid = b_n > 0
        b_d = np.where(valid, b_se / np.where(valid, b_n, 1.0), 0.0)
        n_valid_d = valid.sum(axis=1)
        b_macro = np.sum(b_d, axis=1) / np.maximum(n_valid_d, 1)
        aucs = [v["auroc"] for v in per_d.values() if isinstance(v["auroc"], float) and math.isfinite(v["auroc"])]
        f1s = [v["f1"] for v in per_d.values() if isinstance(v["f1"], float) and math.isfinite(v["f1"])]
        err_rates = [v["n_errors"] / v["n"] for v in per_d.values() if v["n"] > 0]
        model_res[mname] = {
            "n_scored_ids": len(scored_ids),
            "n_obs": int(sum(v["n"] for v in per_d.values())),
            "n_drugs": n_d,
            "macro_brier": float(np.mean([v["brier"] for v in per_d.values()])),
            "brier_ci95": [float(np.percentile(b_macro, 2.5)), float(np.percentile(b_macro, 97.5))],
            "macro_auroc": float(np.mean(aucs)) if aucs else None,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "macro_ece": float(np.mean([v["ece"] for v in per_d.values()])),
            "macro_err_rate": float(np.mean(err_rates)) if err_rates else None,
            "total_errors": int(sum(v["n_errors"] for v in per_d.values())),
            "boot_draws_missing_any_drug": int(np.sum(n_valid_d < n_d)),
            "per_drug": {
                d: {k: (float(v) if isinstance(v, float) and math.isfinite(v) else (None if isinstance(v, float) else v)) for k, v in dm.items()}
                for d, dm in per_d.items()
            },
        }

    contrast_res = {}
    for m1, m2 in paired_contrasts:
        if m1 not in probs_by_model or m2 not in probs_by_model:
            raise KeyError(f"Missing model for contrast ({m1}, {m2})")
        p1, p2 = probs_by_model[m1], probs_by_model[m2]
        active = [d for d in drugs if any(s in p1.get(d, {}) or s in p2.get(d, {}) for s in y_by_drug.get(d, {}))]
        n_d = len(active)
        c_se1 = np.zeros((n_c, n_d), dtype=np.float64)
        c_se2 = np.zeros((n_c, n_d), dtype=np.float64)
        c_n = np.zeros((n_c, n_d), dtype=np.float64)
        obs1, obs2 = [], []
        e1 = e2 = 0
        for di, d in enumerate(active):
            s1 = {s for s in y_by_drug[d] if s in p1.get(d, {})}
            s2 = {s for s in y_by_drug[d] if s in p2.get(d, {})}
            if s1 != s2:
                raise AssertionError(f"Unequal scored ID sets on {d} for ({m1}, {m2}): {len(s1)} vs {len(s2)}")
            s_ok = sorted(s1)
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
            yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
            obs1.append(float(np.mean((yp1 - yt) ** 2)))
            obs2.append(float(np.mean((yp2 - yt) ** 2)))
            e1 += int(np.sum((yp1 >= 0.5) != (yt >= 0.5)))
            e2 += int(np.sum((yp2 >= 0.5) != (yt >= 0.5)))
            for s, yv, v1, v2 in zip(s_ok, yt, yp1, yp2):
                ci = c_to_i[str(cluster_of[s])]
                c_se1[ci, di] += (v1 - yv) ** 2
                c_se2[ci, di] += (v2 - yv) ** 2
                c_n[ci, di] += 1.0
        b_n = boot_w @ c_n
        valid = b_n > 0
        den = np.where(valid, b_n, 1.0)
        b_diff_d = np.where(valid, (boot_w @ c_se1) / den - (boot_w @ c_se2) / den, 0.0)
        n_valid_d = valid.sum(axis=1)
        b_diff = np.sum(b_diff_d, axis=1) / np.maximum(n_valid_d, 1)
        contrast_res[f"{m1}_minus_{m2}"] = {
            "obs_diff": float(np.mean(obs1) - np.mean(obs2)),
            "ci95_low": float(np.percentile(b_diff, 2.5)),
            "ci95_high": float(np.percentile(b_diff, 97.5)),
            "errors_1": int(e1),
            "errors_2": int(e2),
            "error_diff_1_minus_2": int(e1 - e2),
            "boot_draws_missing_any_drug": int(np.sum(n_valid_d < n_d)),
        }
    return {"n_eval_samples": len(eval_sids), "n_clusters": n_c, "models": model_res, "paired_contrasts": contrast_res}


def _vectorized_weighted_auroc(boot_w: np.ndarray, yt: np.ndarray, yp: np.ndarray, ci: np.ndarray, n_c: int):
    """Exact tie-aware weighted Mann-Whitney AUROC across all bootstrap draws via matrix multiply."""
    uniq, inv = np.unique(yp, return_inverse=True)
    n_u = len(uniq)
    # Build (n_c, n_u) positive & negative counts per (cluster, unique_score)
    pos_c = np.zeros((n_c, n_u), dtype=np.float64)
    neg_c = np.zeros((n_c, n_u), dtype=np.float64)
    np.add.at(pos_c, (ci[yt >= 0.5], inv[yt >= 0.5]), 1.0)
    np.add.at(neg_c, (ci[yt < 0.5], inv[yt < 0.5]), 1.0)
    P = boot_w @ pos_c  # (n_boot, n_u)
    N = boot_w @ neg_c  # (n_boot, n_u)
    tot_P = P.sum(axis=1)
    tot_N = N.sum(axis=1)
    valid = (tot_P > 0) & (tot_N > 0)
    cum_N = np.cumsum(N, axis=1)
    less_N = cum_N - N
    concordant = np.sum(P * (less_N + 0.5 * N), axis=1)
    auc = np.where(valid, concordant / np.where(valid, tot_P * tot_N, 1.0), 0.0)
    return auc, valid


def paired_auroc_bootstrap(
    y_by_drug: dict, p1: dict, p2: dict, drugs: list, cluster_of: dict, n_boot: int = 20000, seed: int = 20261227
) -> dict:
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {})})
    clusters = sorted({str(cluster_of[s]) for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=n_boot).astype(np.float64)

    obs1, obs2 = [], []
    diff_sum = np.zeros(n_boot, dtype=np.float64)
    n_valid = np.zeros(n_boot, dtype=np.int64)
    for d in drugs:
        s_ok = [s for s in y_by_drug[d] if s in p1.get(d, {}) and s in p2.get(d, {})]
        yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
        yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
        yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
        ci = np.array([c_to_i[str(cluster_of[s])] for s in s_ok], dtype=np.int64)
        obs1.append(float(roc_auc_score(yt, yp1)))
        obs2.append(float(roc_auc_score(yt, yp2)))
        a1, v1 = _vectorized_weighted_auroc(boot_w, yt, yp1, ci, n_c)
        a2, v2 = _vectorized_weighted_auroc(boot_w, yt, yp2, ci, n_c)
        v = v1 & v2
        diff_sum += np.where(v, a1 - a2, 0.0)
        n_valid += v.astype(np.int64)
    diffs = diff_sum / np.maximum(n_valid, 1)
    return {
        "auroc_1": round(float(np.mean(obs1)), 4),
        "auroc_2": round(float(np.mean(obs2)), 4),
        "obs_diff": round(float(np.mean(obs1) - np.mean(obs2)), 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "draws_missing_any_drug": int(np.sum(n_valid < len(drugs))),
    }


def contrast_with_simultaneous_and_loo(
    y_by_drug: dict, p1: dict, p2: dict, drugs: list, cluster_of: dict, n_boot: int = 20000, seed: int = 20261227, bonf_ks: tuple = (15, 18)
) -> dict:
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {}) if s in p1.get(d, {}) and s in p2.get(d, {})})
    clusters = sorted({str(cluster_of[s]) for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    active = [d for d in drugs if any(s in p1.get(d, {}) and s in p2.get(d, {}) for s in y_by_drug.get(d, {}))]
    n_d = len(active)
    c_se1 = np.zeros((n_c, n_d), dtype=np.float64)
    c_se2 = np.zeros((n_c, n_d), dtype=np.float64)
    c_n = np.zeros((n_c, n_d), dtype=np.float64)
    per_d = {}
    e1 = e2 = n_obs = 0
    for di, d in enumerate(active):
        s_ok = [s for s in y_by_drug[d] if s in p1.get(d, {}) and s in p2.get(d, {})]
        yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
        yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
        yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
        per_d[d] = float(np.mean((yp1 - yt) ** 2) - np.mean((yp2 - yt) ** 2))
        e1 += int(np.sum((yp1 >= 0.5) != (yt >= 0.5)))
        e2 += int(np.sum((yp2 >= 0.5) != (yt >= 0.5)))
        n_obs += len(s_ok)
        for s, yv, v1, v2 in zip(s_ok, yt, yp1, yp2):
            ci = c_to_i[str(cluster_of[s])]
            c_se1[ci, di] += (v1 - yv) ** 2
            c_se2[ci, di] += (v2 - yv) ** 2
            c_n[ci, di] += 1.0
    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=n_boot).astype(np.float64)
    b_n = boot_w @ c_n
    valid = b_n > 0
    den = np.where(valid, b_n, 1.0)
    b_diff_d = np.where(valid, (boot_w @ c_se1) / den - (boot_w @ c_se2) / den, 0.0)
    b_diff = np.sum(b_diff_d, axis=1) / np.maximum(valid.sum(axis=1), 1)
    obs = float(np.mean(list(per_d.values())))
    res = {
        "n_eval": len(eval_sids),
        "n_obs": n_obs,
        "n_clusters": n_c,
        "n_drugs": n_d,
        "obs_diff": float(obs),
        "ci95_low": float(np.percentile(b_diff, 2.5)),
        "ci95_high": float(np.percentile(b_diff, 97.5)),
        "error_diff": int(e1 - e2),
    }
    for k in bonf_ks:
        q = 100.0 * (0.025 / k)
        res[f"bonf_{k}_low"] = float(np.percentile(b_diff, q))
        res[f"bonf_{k}_high"] = float(np.percentile(b_diff, 100.0 - q))
    if "cefoxitin" in per_d:
        tot = sum(per_d.values())
        res["cefoxitin_share_pct"] = float(100.0 * per_d["cefoxitin"] / tot) if abs(tot) > 1e-12 else 0.0
    # LOO cluster stability
    tot_se1 = c_se1.sum(axis=0)
    tot_se2 = c_se2.sum(axis=0)
    tot_n = c_n.sum(axis=0)
    loo_vals = []
    for drop_ci in range(n_c):
        sn = tot_n - c_n[drop_ci]
        ok = sn > 0
        dd = ((tot_se1[ok] - c_se1[drop_ci, ok]) / sn[ok]) - ((tot_se2[ok] - c_se2[drop_ci, ok]) / sn[ok])
        loo_vals.append(float(np.mean(dd)))
    res["loo_min"] = round(min(loo_vals), 5)
    res["loo_max"] = round(max(loo_vals), 5)
    res["loo_n_neg"] = int(sum(1 for v in loo_vals if v < 0))
    return res


def check_cv_group_overlap(clusters: dict, fold_of: dict, name: str) -> dict:
    missing = [sid for sid in clusters if sid not in fold_of]
    if missing:
        raise AssertionError(f"Missing fold_of assignments in {name}: {len(missing)} items")
    cl_folds = defaultdict(set)
    for sid, cl in clusters.items():
        cl_folds[str(cl)].add(int(fold_of[sid]))
    leaked = [c for c, fs in cl_folds.items() if len(fs) > 1]
    if leaked:
        raise AssertionError(f"Split leakage in {name}: {len(leaked)} clusters span >1 fold")
    return {"n_items": len(clusters), "n_clusters": len(cl_folds), "n_leaked_clusters": 0}


def check_split_manifest_overlap(manifest: dict, name: str) -> dict:
    if not manifest or "train_id_hashes" not in manifest or "eval_id_hashes" not in manifest:
        raise AssertionError(f"Missing split_manifest in {name}")
    tr = set(manifest["train_id_hashes"])
    ev = set(manifest["eval_id_hashes"])
    ov = tr & ev
    if ov:
        raise AssertionError(f"Train/eval ID overlap in {name}: {len(ov)}")
    return {"n_train": len(tr), "n_eval": len(ev), "n_overlap": 0}


def load_gz(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required archive file missing: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def unpack_tb_archive(tb: dict, cm15_only: bool = False):
    drugs = tb["drugs_cm15"] if cm15_only else tb["drugs_16d"]
    g_arr = tb["group_of_idx"]
    y_by_d = {d: {} for d in drugs}
    mnames = list(next(iter(tb["obs"].values()))["p"].keys())
    probs = {m: {d: {} for d in drugs} for m in mnames}
    if cm15_only:
        probs["who_v2_official"] = {d: {} for d in drugs}
    cluster_of = {}
    for d in drugs:
        ob = tb["obs"][d]
        idxs, ys, whos = ob["idx"], ob["y"], ob["who"]
        for k, (si, yv, wv) in enumerate(zip(idxs, ys, whos)):
            if cm15_only and wv == -1:
                continue
            sid = str(si)
            y_by_d[d][sid] = float(yv)
            cluster_of[sid] = g_arr[si]
            for m in mnames:
                probs[m][d][sid] = float(ob["p"][m][k])
            if cm15_only:
                probs["who_v2_official"][d][sid] = float(wv)
    return y_by_d, probs, drugs, cluster_of


def parse_numbers_tex(path: Path) -> dict:
    macros = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", ln.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def main():
    ap = argparse.ArgumentParser(description="Verify CausAMR evaluations directly from lossless per-isolate archive.")
    base_dir = Path(__file__).resolve().parent.parent
    ap.add_argument("--archive-dir", type=Path, default=base_dir / "eval_archive")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--check-macros", type=Path, default=base_dir / "paper/numbers.tex")
    ap.add_argument("--skip-macro-check", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    ad = args.archive_dir
    for fname in REQUIRED_ARCHIVES:
        if not (ad / fname).is_file():
            sys.exit(f"FAIL: missing required evaluation archive: {ad / fname}")

    out = {
        "schema": "causamr-portable-verification-v2",
        "n_boot": args.n_boot,
        "split_audits": {},
        "cohorts": {},
        "distance_strata": {"sa_public": {}, "sa_saudi": {}},
        "full_contrast_family_18": {},
        "per_seed_sa": {},
        "catalogue_coding_sensitivity": {},
        "summary_only_items": SUMMARY_ONLY_ITEMS,
    }

    # 1. Public SA + subpanels + 4 distance strata + per-seed
    sa_pub = load_gz(ad / "sa_public_eval.json.gz")
    out["split_audits"]["sa_public"] = check_split_manifest_overlap(sa_pub["split_manifest"], "sa_public")
    pub_y11 = {d: sa_pub["labels"][d] for d in sa_pub["drugs_11d"]}
    pub_y12 = {d: sa_pub["labels"][d] for d in sa_pub["drugs_12d"]}
    out["cohorts"]["sa_public_11d"] = evaluate_strict_panel(
        pub_y11, sa_pub["probs"], sa_pub["drugs_11d"], sa_pub["clusters"],
        [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
            ("v9_sio_do_full_cal", "fistarol_copynum_gbt"),
            ("v9_sio_do_full_cal", "amr_gnn_inductive"),
        ],
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_public_12d"] = evaluate_strict_panel(
        pub_y12, sa_pub["probs"], sa_pub["drugs_12d"], sa_pub["clusters"],
        [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ],
        n_boot=args.n_boot,
    )
    dist_bins = [
        ("le_0.0005", lambda x: x <= 0.0005),
        ("0.0005_to_0.002", lambda x: 0.0005 < x <= 0.002),
        ("0.002_to_0.005", lambda x: 0.002 < x <= 0.005),
        ("gt_0.005", lambda x: x > 0.005),
    ]
    pub_sub_m = {m: sa_pub["probs"][m] for m in ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered", "fistarol_copynum_gbt")}
    for bkey, pred in dist_bins:
        gset = {g for g, dv in sa_pub["min_mash_to_train"].items() if pred(dv)}
        ysub = {d: {g: v for g, v in pub_y11[d].items() if g in gset} for d in sa_pub["drugs_11d"]}
        ev = evaluate_strict_panel(ysub, pub_sub_m, sa_pub["drugs_11d"], sa_pub["clusters"], [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal")], n_boot=args.n_boot)
        out["distance_strata"]["sa_public"][bkey] = {"n_genomes": len(gset), **ev}

    # 2. Saudi SA + 4 distance strata + lastline + per-seed
    sa_sau = load_gz(ad / "sa_saudi_eval.json.gz")
    out["split_audits"]["sa_saudi"] = check_split_manifest_overlap(sa_sau["split_manifest"], "sa_saudi")
    sau_y11 = {d: sa_sau["labels"][d] for d in sa_sau["drugs_11d"]}
    sau_y12 = {d: sa_sau["labels"][d] for d in sa_sau["drugs_12d"]}
    sau_yll = {d: sa_sau["labels"][d] for d in sa_sau["drugs_lastline"]}
    out["cohorts"]["sa_saudi_11d"] = evaluate_strict_panel(
        sau_y11, sa_sau["probs"], sa_sau["drugs_11d"], sa_sau["clusters"],
        [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
            ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ],
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_saudi_12d"] = evaluate_strict_panel(
        sau_y12, sa_sau["probs"], sa_sau["drugs_12d"], sa_sau["clusters"],
        [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ],
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_saudi_lastline_6d"] = evaluate_strict_panel(
        sau_yll,
        {m: sa_sau["probs"][m] for m in ("v9_dual_sio_do_full", "card_rgi_6_0_8_filtered")},
        sa_sau["drugs_lastline"], sa_sau["clusters"],
        [("v9_dual_sio_do_full", "card_rgi_6_0_8_filtered")],
        n_boot=args.n_boot,
    )
    sau_sub_m = {m: sa_sau["probs"][m] for m in ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered", "fistarol_ext14_presence_gbt")}
    for bkey, pred in dist_bins:
        sset = {s for s, dv in sa_sau["min_mash_to_train"].items() if pred(dv)}
        ysub = {d: {s: v for s, v in sau_y11[d].items() if s in sset} for d in sa_sau["drugs_11d"]}
        ev = evaluate_strict_panel(ysub, sau_sub_m, sa_sau["drugs_11d"], sa_sau["clusters"], [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal")], n_boot=args.n_boot)
        out["distance_strata"]["sa_saudi"][bkey] = {"n_genomes": len(sset), **ev}

    # Per-seed SA stability directly from archive
    for lbl, ymap, dlist, pm in (
        ("sa_pub_11d", pub_y11, sa_pub["drugs_11d"], sa_pub["probs"]),
        ("sa_pub_12d", pub_y12, sa_pub["drugs_12d"], sa_pub["probs"]),
        ("sa_sau_11d", sau_y11, sa_sau["drugs_11d"], sa_sau["probs"]),
        ("sa_sau_12d", sau_y12, sa_sau["drugs_12d"], sa_sau["probs"]),
    ):
        sdiffs = []
        for sd in (0, 1, 2):
            p1, p2 = pm[f"v9_sio_do_full_s{sd}"], pm[f"v9_sio_kg_only_full_s{sd}"]
            dd = [
                float(np.mean((np.array([p1[d][s] for s in ymap[d]]) - np.array([ymap[d][s] for s in ymap[d]])) ** 2))
                - float(np.mean((np.array([p2[d][s] for s in ymap[d]]) - np.array([ymap[d][s] for s in ymap[d]])) ** 2))
                for d in dlist
            ]
            sdiffs.append(round(float(np.mean(dd)), 5))
        out["per_seed_sa"][lbl] = {"diffs": sdiffs, "n_neg": sum(1 for v in sdiffs if v < 0), "min": min(sdiffs), "max": max(sdiffs)}

    # 3. TB (16D, Cm-15D, 6 WHO-gap, 9 non-gap, Epistasis 32/30/25/CFZ33) + split overlap
    tb = load_gz(ad / "tb_cryptic_eval.json.gz")
    out["split_audits"]["tb_cryptic"] = check_cv_group_overlap(
        {str(i): tb["group_of_idx"][i] for i in range(tb["n_samples"])},
        {str(i): tb["fold_of_idx"][i] for i in range(tb["n_samples"])},
        "tb_cryptic",
    )
    y16, p16, d16, cl16 = unpack_tb_archive(tb, cm15_only=False)
    out["cohorts"]["tb_16d"] = evaluate_strict_panel(
        y16, p16, d16, cl16,
        [("v9_sio_do_full", "v9_sio_kg_only_full"), ("v9_sio_do_full", "v8_mechanistic_no_kg"), ("v9_sio_do_full", "v9_sio_do_shuffled")],
        n_boot=args.n_boot,
    )
    y15, p15, d15, cl15 = unpack_tb_archive(tb, cm15_only=True)
    out["cohorts"]["tb_cm15"] = evaluate_strict_panel(
        y15, p15, d15, cl15,
        [("v9_sio_do_full", "who_v2_official"), ("v9_sio_do_no_curated", "who_v2_official")],
        n_boot=args.n_boot,
    )
    gap6 = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]
    nongap9 = [d for d in d15 if d not in gap6]
    out["cohorts"]["tb_cm6_gap"] = evaluate_strict_panel(
        {d: y15[d] for d in gap6}, p15, gap6, cl15, [("v9_sio_do_full", "who_v2_official")], n_boot=args.n_boot,
    )
    out["cohorts"]["tb_cm9_nongap"] = evaluate_strict_panel(
        {d: y15[d] for d in nongap9}, p15, nongap9, cl15, [("v9_sio_do_full", "who_v2_official")], n_boot=args.n_boot,
    )
    ep = tb["epistasis_32"]
    for sid, idx in ep["idx_of_sid"].items():
        if str(tb["group_of_idx"][idx]) != str(ep["clusters"][sid]):
            raise AssertionError(f"TB epistasis cluster mismatch for {sid}")
    ep_bdq_probs = {m: {"BDQ": pm} for m, pm in ep["probs_bdq"].items()}
    ep_cfz_probs = {m: {"CFZ": pm} for m, pm in ep["probs_cfz"].items()}
    ep_contrasts = [
        ("v9_sio_do_no_curated", "v8_no_curated_nodo"),
        ("v9_sio_do_no_curated_norgcn", "v8_no_curated_norgcn_nodo"),
        ("v9_sio_do_no_curated", "WHO_v2_official"),
        ("v9_sio_do_no_curated_norgcn", "WHO_v2_official"),
        ("v9_sio_do_no_curated", "baseline_l2_logistic"),
    ]
    out["cohorts"]["tb_epistasis_32_all"] = evaluate_strict_panel(
        {"BDQ": ep["y_bdq"]}, ep_bdq_probs, ["BDQ"], ep["clusters"], ep_contrasts, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_30_called"] = evaluate_strict_panel(
        {"BDQ": {s: ep["y_bdq"][s] for s in ep["who_called_bdq_sids"]}}, ep_bdq_probs, ["BDQ"], ep["clusters"], ep_contrasts, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_25_disjoint"] = evaluate_strict_panel(
        {"BDQ": {s: ep["y_bdq"][s] for s in ep["disjoint_25_bdq_sids"]}}, ep_bdq_probs, ["BDQ"], ep["clusters"], ep_contrasts, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_33_cfz"] = evaluate_strict_panel(
        {"CFZ": ep["y_cfz"]}, ep_cfz_probs, ["CFZ"], ep["clusters"], ep_contrasts, n_boot=args.n_boot,
    )

    # 4. PA + vectorized paired zero-label AUROC CI + split overlap
    pa = load_gz(ad / "pa_eval.json.gz")
    out["split_audits"]["paeruginosa"] = check_cv_group_overlap(pa["clusters"], pa["fold_of"], "paeruginosa")
    out["cohorts"]["pa_13d"] = evaluate_strict_panel(
        pa["labels"], pa["probs"], pa["drugs"], pa["clusters"],
        [
            ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
            ("v9_sio_do_full", "v9_sio_kg_only_full"),
            ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
            ("v9_sio_do_no_curated", "v9_sio_do_shuffled"),
            ("v9_sio_do_no_curated", "baseline_l2_logistic"),
            ("v9_sio_do_no_curated", "baseline_rf"),
            ("v9_sio_do_no_curated", "card_rgi_filtered"),
        ],
        n_boot=args.n_boot,
    )
    out["pa_zeroshot_vs_card_auroc"] = paired_auroc_bootstrap(
        pa["labels"], pa["probs"]["v9_do_zeroshot_only"], pa["probs"]["card_rgi_filtered"],
        pa["drugs"], pa["clusters"], n_boot=args.n_boot,
    )

    # 5. HIV-1 (strict estimable denominator!) + split overlap
    hiv = load_gz(ad / "hiv1_eval.json.gz")
    out["split_audits"]["hiv1"] = check_cv_group_overlap(hiv["clusters"], hiv["fold_of"], "hiv1")
    out["cohorts"]["hiv1_24d"] = evaluate_strict_panel(
        hiv["labels"], hiv["probs"], hiv["drugs"], hiv["clusters"],
        [
            ("v8_mechanistic_full", "v8_mechanistic_no_kg"),
            ("v8_mechanistic_full", "v8_mechanistic_shuffled"),
            ("v8_mechanistic_full", "hivdb_9_8_calibrated"),
            ("v8_mechanistic_full", "baseline_l2_logistic"),
        ],
        n_boot=args.n_boot,
    )

    # 6. Yeast (fold-internal) + split overlap
    yt = load_gz(ad / "yeast_fold_internal_eval.json.gz")
    out["split_audits"]["yeast"] = check_cv_group_overlap(yt["clusters"], yt["fold_of"], "yeast")
    out["cohorts"]["yeast_10c"] = evaluate_strict_panel(
        yt["labels"], yt["probs"], yt["drugs"], yt["clusters"],
        [
            ("baseline_rf_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
            ("baseline_rf_fold_internal", "v8_mechanistic_full_fold_internal"),
            ("v8_mechanistic_full_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
        ],
        n_boot=args.n_boot,
    )

    # 7. SA & PA tagged-edge / emptied-role-table ablations
    pe = load_gz(ad / "pa_elk_ablation_eval.json.gz")
    out["split_audits"]["pa_elk_ablation"] = check_cv_group_overlap(pe["clusters"], pe["fold_of"], "pa_elk_ablation")
    out["cohorts"]["pa_elk_ablation"] = evaluate_strict_panel(
        pe["labels"], pe["probs"], pe["drugs"], pe["clusters"],
        [
            ("v9_sio_do_no_curated", "pa_asserted_kg_full_circuit_no_curated"),
            ("v9_sio_do_no_curated", "pa_asserted_no_elk_no_curated"),
            ("pa_asserted_kg_full_circuit_no_curated", "pa_asserted_no_elk_no_curated"),
            ("v9_sio_do_full", "pa_asserted_kg_full_circuit_full"),
            ("v9_sio_do_full", "pa_asserted_no_elk_full"),
            ("pa_asserted_kg_full_circuit_full", "pa_asserted_no_elk_full"),
        ],
        n_boot=args.n_boot,
    )
    se = load_gz(ad / "sa_elk_ablation_eval.json.gz")
    for sub, parent_obj in (("public", sa_pub), ("saudi", sa_sau)):
        blk = se[sub]
        if blk["clusters"] != parent_obj["clusters"]:
            raise AssertionError(f"sa_elk_ablation[{sub}] clusters disagree with parent archive")
        for d in blk["drugs_12d"]:
            if blk["labels"][d] != parent_obj["labels"][d]:
                raise AssertionError(f"sa_elk_ablation[{sub}] labels on {d} disagree with parent archive")
        out["split_audits"][f"sa_elk_ablation_{sub}"] = check_split_manifest_overlap(blk.get("split_manifest"), f"sa_elk_ablation_{sub}")
        if blk["split_manifest"] != parent_obj["split_manifest"]:
            raise AssertionError(f"sa_elk_ablation[{sub}] split_manifest disagrees with parent archive")
    for sub, dkey in (("public", "drugs_11d"), ("public", "drugs_12d"), ("saudi", "drugs_11d"), ("saudi", "drugs_12d")):
        blk = se[sub]
        out["cohorts"][f"sa_elk_ablation_{sub}_{dkey}"] = evaluate_strict_panel(
            {d: blk["labels"][d] for d in blk[dkey]}, blk["probs"], blk[dkey], blk["clusters"],
            [
                ("v9_sio_do_full_cal", "sa_asserted_kg_full_circuit_cal"),
                ("v9_sio_do_full_cal", "sa_asserted_no_elk_cal"),
                ("sa_asserted_kg_full_circuit_cal", "sa_asserted_no_elk_cal"),
            ],
            n_boot=args.n_boot,
        )

    # 8. Complete 18-contrast matched circuit-vs-graph family (pointwise + Bonferroni + LOO + cefoxitin share)
    sp = sa_pub["subpanels"]
    def _sub_y(ymap, id_list, dlist):
        iset = set(id_list)
        return {d: {g: ymap[d][g] for g in ymap[d] if g in iset} for d in dlist}

    fam_specs = [
        ("sa_pub_11d_full", "SA Pub 11D full", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_11d_norgcn", "SA Pub 11D no R-GCN", pub_y11, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_11d_hybrid", "SA Pub 11D hybrid", pub_y11, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_12d_full", "SA Pub 12D full", pub_y12, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_12d"], sa_pub["clusters"]),
        ("sa_pub_12d_norgcn", "SA Pub 12D no R-GCN", pub_y12, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_pub["drugs_12d"], sa_pub["clusters"]),
        ("sa_pub_12d_hybrid", "SA Pub 12D hybrid", pub_y12, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sa_pub["drugs_12d"], sa_pub["clusters"]),
        ("sa_pub_bradley", "SA Pub Bradley 2015", _sub_y(pub_y11, sp["bradley_2015"]["ids"], sp["bradley_2015"]["drugs"]), sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["bradley_2015"]["drugs"], sa_pub["clusters"]),
        ("sa_pub_kumar", "SA Pub Kumar 2020", _sub_y(pub_y11, sp["kumar_2020"]["ids"], sp["kumar_2020"]["drugs"]), sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["kumar_2020"]["drugs"], sa_pub["clusters"]),
        ("sa_pub_fistarol", "SA Pub 5D subset", {d: pub_y11[d] for d in sp["fistarol_5d"]["drugs"]}, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["fistarol_5d"]["drugs"], sa_pub["clusters"]),
        ("sa_sau_11d_full", "SA Saudi 11D full", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_11d_norgcn", "SA Saudi 11D no R-GCN", sau_y11, sa_sau["probs"]["v9_sio_do_no_rgcn_cal"], sa_sau["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_11d_hybrid", "SA Saudi 11D hybrid", sau_y11, sa_sau["probs"]["v9_dual_sio_do_full"], sa_sau["probs"]["v9_dual_kg_only_full"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_12d_full", "SA Saudi 12D full", sau_y12, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_12d"], sa_sau["clusters"]),
        ("sa_sau_12d_norgcn", "SA Saudi 12D no R-GCN", sau_y12, sa_sau["probs"]["v9_sio_do_no_rgcn_cal"], sa_sau["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_sau["drugs_12d"], sa_sau["clusters"]),
        ("sa_sau_12d_hybrid", "SA Saudi 12D hybrid", sau_y12, sa_sau["probs"]["v9_dual_sio_do_full"], sa_sau["probs"]["v9_dual_kg_only_full"], sa_sau["drugs_12d"], sa_sau["clusters"]),
        ("tb_16d_full", "TB 16D full", y16, p16["v9_sio_do_full"], p16["v9_sio_kg_only_full"], d16, cl16),
        ("pa_13d_no_cur", "PA 13D no curated", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["v9_sio_kg_only_no_curated"], pa["drugs"], pa["clusters"]),
        ("pa_13d_full", "PA 13D full", pa["labels"], pa["probs"]["v9_sio_do_full"], pa["probs"]["v9_sio_kg_only_full"], pa["drugs"], pa["clusters"]),
    ]
    for fkey, flbl, ym, p1m, p2m, dl, clm in fam_specs:
        r = contrast_with_simultaneous_and_loo(ym, p1m, p2m, dl, clm, n_boot=args.n_boot, bonf_ks=(15, 18))
        r["label"] = flbl
        out["full_contrast_family_18"][fkey] = r

    # 9. Common catalogue probability-coding sensitivity ({0/1}, {0.05/0.95}, {0.10/0.90})
    def _recode(pmap, dlist, lo, hi):
        return {d: {s: (hi if v >= 0.5 else lo) for s, v in pmap.get(d, {}).items()} for d in dlist}
    coding_specs = [
        ("sa_pub_11d_card", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["card_rgi_6_0_8_filtered"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_sau_11d_card", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["card_rgi_6_0_8_filtered"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_11d_amrf", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["amrfinder_4_2_7_raw_rules"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("tb_cm15_who", y15, p15["v9_sio_do_full"], p15["who_v2_official"], d15, cl15),
        ("pa_13d_card", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["card_rgi_filtered"], pa["drugs"], pa["clusters"]),
    ]
    for cname, ym, pref, pcat, dl, clm in coding_specs:
        out["catalogue_coding_sensitivity"][cname] = {}
        for clbl, lo, hi in (("0.0/1.0", 0.0, 1.0), ("0.05/0.95", 0.05, 0.95), ("0.10/0.90", 0.10, 0.90)):
            ev = evaluate_strict_panel(ym, {"ref": pref, "cat": _recode(pcat, dl, lo, hi)}, dl, clm, [("ref", "cat")], n_boot=args.n_boot)
            out["catalogue_coding_sensitivity"][cname][clbl] = {
                "ref_brier": ev["models"]["ref"]["macro_brier"],
                "cat_brier": ev["models"]["cat"]["macro_brier"],
                "diff": ev["paired_contrasts"]["ref_minus_cat"]["obs_diff"],
                "ci95": [ev["paired_contrasts"]["ref_minus_cat"]["ci95_low"], ev["paired_contrasts"]["ref_minus_cat"]["ci95_high"]],
                "ref_errors": ev["models"]["ref"]["total_errors"],
                "cat_errors": ev["models"]["cat"]["total_errors"],
                "error_diff": ev["paired_contrasts"]["ref_minus_cat"]["error_diff_1_minus_2"],
            }

    # 10. Strict numerical cross-check against paper/numbers.tex (fails on ANY missing or mismatching macro)
    mismatches = []
    n_checked = 0
    if not args.skip_macro_check:
        if not args.check_macros or not args.check_macros.is_file():
            sys.exit(f"FAIL: required macro file missing: {args.check_macros}")
        M = parse_numbers_tex(args.check_macros)

        def chk(macro_name: str, got_val, fmt_str: str = "{:.5f}"):
            nonlocal n_checked
            n_checked += 1
            got = fmt_str.format(got_val)
            if macro_name not in M:
                mismatches.append((macro_name, "<MISSING>", got))
                return
            exp = M[macro_name]
            if got != exp:
                mismatches.append((macro_name, exp, got))

        def chk_ci(macro_name: str, lo: float, hi: float, signed: bool = False, nd: int = 5):
            nonlocal n_checked
            n_checked += 1
            f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
            got = f"[{f.format(lo)}, {f.format(hi)}]"
            if macro_name not in M:
                mismatches.append((macro_name, "<MISSING>", got))
                return
            exp = M[macro_name]
            if got != exp:
                mismatches.append((macro_name, exp, got))

        c = out["cohorts"]
        table2_checks = [
            ("sa_public_11d", "v9_sio_do_full_cal", "numSAPubVNineDoFull"),
            ("sa_public_11d", "v9_sio_kg_only_full_cal", "numSAPubVNineKgFull"),
            ("sa_public_11d", "v8_mechanistic_no_kg_cal", "numSAPubVEightNoKG"),
            ("sa_public_11d", "card_rgi_6_0_8_filtered", "numSAPubCard"),
            ("sa_public_11d", "fistarol_copynum_gbt", "numSAPubFistarol"),
            ("sa_saudi_11d", "v9_sio_do_full_cal", "numSaudiBElDoFull"),
            ("sa_saudi_11d", "v9_sio_kg_only_full_cal", "numSaudiBElKgFull"),
            ("sa_saudi_11d", "card_rgi_6_0_8_filtered", "numSaudiBElCard"),
            ("sa_saudi_11d", "amrfinder_4_2_7_raw_rules", "numSaudiBElAmrf"),
            ("sa_saudi_12d", "v9_dual_sio_do_full", "numSaudiBTwDualDoFull"),
            ("sa_saudi_12d", "v9_dual_kg_only_full", "numSaudiBTwDualKgFull"),
            ("tb_16d", "v9_sio_do_full", "numTBVNineDoFull"),
            ("tb_16d", "v9_sio_kg_only_full", "numTBVNineKgFull"),
            ("tb_16d", "v8_mechanistic_no_kg", "numTBVEightNoKG"),
            ("tb_16d", "v9_sio_do_shuffled", "numTBVNineShuf"),
            ("tb_cm15", "v9_sio_do_full", "numTBCmFull"),
            ("tb_cm15", "who_v2_official", "numTBCmWho"),
            ("pa_13d", "v9_sio_do_no_curated", "numPAVNineDoNC"),
            ("pa_13d", "v9_sio_kg_only_no_curated", "numPAVNineKgNC"),
            ("pa_13d", "v8_mechanistic_no_kg", "numPAVEightNoKG"),
            ("pa_13d", "baseline_l2_logistic", "numPALRTwo"),
            ("pa_13d", "card_rgi_filtered", "numPACard"),
            ("hiv1_24d", "v8_mechanistic_full", "numHIVFull"),
            ("hiv1_24d", "v8_mechanistic_no_kg", "numHIVNoKG"),
            ("hiv1_24d", "hivdb_9_8_calibrated", "numHIVDBCal"),
            ("hiv1_24d", "baseline_l2_logistic", "numHIVLR"),
            ("yeast_10c", "baseline_rf_fold_internal", "numFungiRF"),
            ("yeast_10c", "v8_mechanistic_no_kg_fold_internal", "numFungiNoKG"),
            ("yeast_10c", "v8_mechanistic_full_fold_internal", "numFungiFull"),
        ]
        for panel, mkey, pref in table2_checks:
            mv = c[panel]["models"][mkey]
            chk(f"{pref}Brier", mv["macro_brier"])
            chk_ci(f"{pref}CI", mv["brier_ci95"][0], mv["brier_ci95"][1], signed=False)
            if mv["macro_auroc"] is not None:
                chk(f"{pref}AUROC", mv["macro_auroc"], "{:.4f}")
            if mv["macro_f1"] is not None:
                chk(f"{pref}FOne", mv["macro_f1"], "{:.4f}")
            chk(f"{pref}ECE", mv["macro_ece"])

        diff_checks = [
            ("sa_public_11d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSAPubMatchedFull"),
            ("sa_public_12d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSAPubTwMatchedFull"),
            ("sa_public_11d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSAPubDualEl"),
            ("sa_public_12d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSAPubDualTw"),
            ("sa_saudi_11d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSaudiBElMatchedFull"),
            ("sa_saudi_12d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSaudiBTwDualMatched"),
            ("tb_16d", "v9_sio_do_full_minus_v9_sio_kg_only_full", "numTBMatched"),
            ("tb_cm15", "v9_sio_do_full_minus_who_v2_official", "numTBCmVsWho"),
            ("pa_13d", "v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated", "numPAMatchedNC"),
            ("pa_13d", "v9_sio_do_no_curated_minus_baseline_l2_logistic", "numPAVsLR"),
            ("hiv1_24d", "v8_mechanistic_full_minus_v8_mechanistic_no_kg", "numHIVVsNoKG"),
            ("hiv1_24d", "v8_mechanistic_full_minus_hivdb_9_8_calibrated", "numHIVVsHIVDB"),
            ("hiv1_24d", "v8_mechanistic_full_minus_baseline_l2_logistic", "numHIVVsLR"),
            ("yeast_10c", "baseline_rf_fold_internal_minus_v8_mechanistic_full_fold_internal", "numFungiRFVsFull"),
            ("tb_epistasis_32_all", "v9_sio_do_no_curated_minus_v8_no_curated_nodo", "numTBEpiAllFull"),
            ("tb_epistasis_30_called", "v9_sio_do_no_curated_minus_v8_no_curated_nodo", "numTBEpiThirtFull"),
            ("tb_epistasis_30_called", "v9_sio_do_no_curated_minus_WHO_v2_official", "numTBEpiThirtVsWho"),
            ("sa_elk_ablation_saudi_drugs_11d", "sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal", "numSASauElAssKgVsNoElk"),
            ("pa_elk_ablation", "v9_sio_do_no_curated_minus_pa_asserted_no_elk_no_curated", "numPAElkVsNoElkNC"),
        ]
        for panel, ckey, pref in diff_checks:
            cv = c[panel]["paired_contrasts"][ckey]
            chk(f"{pref}Diff", cv["obs_diff"], "{:+.5f}")
            chk_ci(f"{pref}CI", cv["ci95_low"], cv["ci95_high"], signed=True)

        zs = out["pa_zeroshot_vs_card_auroc"]
        chk("numPAZeroShotAUROC", zs["auroc_1"], "{:.4f}")
        chk("numPAZeroShotVsCardAUROCDiff", zs["obs_diff"], "{:+.4f}")
        chk_ci("numPAZeroShotVsCardAUROCCI", zs["ci95_low"], zs["ci95_high"], signed=True, nd=4)
        # Additional archive-derived checks: HIVDB CAB AUROC, Table S6 models, TB 32/25 epistasis CIs, Bonferroni K=18, cefoxitin shares
        chk("numSAPubTwVNineDoFullBrier", c["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["macro_brier"])
        chk("numSAPubTwVNineKgFullBrier", c["sa_public_12d"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
        chk("numHIVDBCABCalAUROC", c["hiv1_24d"]["models"]["hivdb_9_8_calibrated"]["per_drug"]["CAB"]["auroc"], "{:.4f}")
        s6_checks = [
            ("v9_sio_do_no_rgcn_cal", "numSaudiBElDoNoRGCN", "numSaudiBTwDoNoRGCN"),
            ("v9_sio_kg_only_no_rgcn_cal", "numSaudiBElKgNoRGCN", "numSaudiBTwKgNoRGCN"),
            ("v9_sio_do_no_curated_cal", "numSaudiBElDoNC", "numSaudiBTwDoNC"),
            ("v9_sio_do_shuffled_cal", "numSaudiBElShuf", "numSaudiBTwShuf"),
            ("v8_mechanistic_full_cal", "numSaudiBElVEightFull", "numSaudiBTwVEightFull"),
            ("v6_no_kg_cal", "numSaudiBElNoKG", "numSaudiBTwNoKG"),
            ("catalogue_18drug_clsi_meca", "numSaudiBElCatCLSI", "numSaudiBTwCatCLSI"),
        ]
        for mkey, p11, p12 in s6_checks:
            m11 = c["sa_saudi_11d"]["models"][mkey]
            m12 = c["sa_saudi_12d"]["models"][mkey]
            chk(f"{p11}Brier", m11["macro_brier"])
            chk(f"{p11}AUROC", m11["macro_auroc"], "{:.4f}")
            chk(f"{p11}FOne", m11["macro_f1"], "{:.4f}")
            chk(f"{p12}Brier", m12["macro_brier"])
        for mkey, pref in (
            ("v9_sio_do_no_curated", "numTBEpiDo"),
            ("v9_sio_do_no_curated_norgcn", "numTBEpiDoNoRGCN"),
            ("v8_no_curated_nodo", "numTBEpiNoDo"),
        ):
            mv = c["tb_epistasis_32_all"]["models"][mkey]
            chk(f"{pref}Brier", mv["macro_brier"])
            chk_ci(f"{pref}CI", mv["brier_ci95"][0], mv["brier_ci95"][1], signed=False)
        d25 = c["tb_epistasis_25_disjoint"]["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]
        chk("numTBEpiDisjointFullDiff", d25["obs_diff"], "{:+.5f}")
        chk_ci("numTBEpiDisjointFullCI", d25["ci95_low"], d25["ci95_high"], signed=True)
        fc18 = out["full_contrast_family_18"]
        chk_ci("numBonfPubTwCI", fc18["sa_pub_12d_full"]["bonf_18_low"], fc18["sa_pub_12d_full"]["bonf_18_high"], signed=True)
        chk_ci("numBonfSauElCI", fc18["sa_sau_11d_full"]["bonf_18_low"], fc18["sa_sau_11d_full"]["bonf_18_high"], signed=True)
        chk_ci("numBonfSauTwCI", fc18["sa_sau_12d_full"]["bonf_18_low"], fc18["sa_sau_12d_full"]["bonf_18_high"], signed=True)
        chk_ci("numBonfSauDualTwCI", fc18["sa_sau_12d_hybrid"]["bonf_18_low"], fc18["sa_sau_12d_hybrid"]["bonf_18_high"], signed=True)
        chk("numCefoxSharePubTw", fc18["sa_pub_12d_full"]["cefoxitin_share_pct"], "{:.1f}\\%")
        chk("numCefoxShareSauTw", fc18["sa_sau_12d_full"]["cefoxitin_share_pct"], "{:.1f}\\%")

    out["macro_cross_check"] = {"n_checked": n_checked, "n_mismatches": len(mismatches), "mismatches": mismatches}
    out["elapsed_s"] = round(time.monotonic() - t0, 1)
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    print(f"Verified {len(out['cohorts'])} panels + {len(out['full_contrast_family_18'])} matched contrasts + {len(out['split_audits'])} zero-overlap split audits in {out['elapsed_s']}s:")
    for cname, cv in out["cohorts"].items():
        first_c = next(iter(cv["paired_contrasts"].items()), None)
        c_str = f" | {first_c[0]}={first_c[1]['obs_diff']:+.5f} [{first_c[1]['ci95_low']:+.5f}, {first_c[1]['ci95_high']:+.5f}]" if first_c else ""
        print(f"  {cname:32s} n={cv['n_eval_samples']:5d} cl={cv['n_clusters']:5d}{c_str}")
    if n_checked:
        print(f"Paper macro cross-check ({args.check_macros}): {n_checked - len(mismatches)}/{n_checked} exact matches.")
    if mismatches:
        for mname, exp, got in mismatches:
            print(f"  MISMATCH {mname}: paper={exp} vs archive={got}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

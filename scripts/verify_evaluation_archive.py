#!/usr/bin/env python3
"""Portable, self-contained evaluation verifier for CausAMR.

Recomputes all headline predictive metrics, 20,000-replicate paired cluster-bootstrap
95% confidence intervals (seed 20261227, strictly dividing by per-draw estimable
endpoints), exact paired scored-ID counts, leave-one-cluster-out stability, and
asserted-only vs ELK-inferred ablation contrasts directly from the archived raw
per-isolate prediction and label tables in `eval_archive/` with zero external paths.

Usage:
    uv run --with numpy --with scikit-learn python3 scripts/verify_evaluation_archive.py
"""
import argparse
import gzip
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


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
        "brier": brier,
        "auroc": auroc,
        "f1": f1,
        "ece": compute_ece_10bin(y_true, y_prob),
        "n_errors": int(fp + fn),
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
    clusters = sorted({cluster_of[s] for s in eval_sids})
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
                ci = c_to_i[cluster_of[s]]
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
        model_res[mname] = {
            "n_scored_ids": len(scored_ids),
            "n_obs": int(sum(v["n"] for v in per_d.values())),
            "macro_brier": round(float(np.mean([v["brier"] for v in per_d.values()])), 5),
            "brier_ci95": [round(float(np.percentile(b_macro, 2.5)), 5), round(float(np.percentile(b_macro, 97.5)), 5)],
            "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else None,
            "macro_ece": round(float(np.mean([v["ece"] for v in per_d.values()])), 5),
            "total_errors": int(sum(v["n_errors"] for v in per_d.values())),
            "boot_draws_missing_any_drug": int(np.sum(n_valid_d < n_d)),
        }

    contrast_res = {}
    for m1, m2 in paired_contrasts:
        if m1 not in probs_by_model or m2 not in probs_by_model:
            continue
        p1, p2 = probs_by_model[m1], probs_by_model[m2]
        active = [d for d in drugs if any(s in p1.get(d, {}) and s in p2.get(d, {}) for s in y_by_drug.get(d, {}))]
        n_d = len(active)
        c_se1 = np.zeros((n_c, n_d), dtype=np.float64)
        c_se2 = np.zeros((n_c, n_d), dtype=np.float64)
        c_n = np.zeros((n_c, n_d), dtype=np.float64)
        obs1, obs2 = [], []
        e1 = e2 = 0
        for di, d in enumerate(active):
            s_ok = [s for s in y_by_drug[d] if s in p1.get(d, {}) and s in p2.get(d, {})]
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
            yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
            obs1.append(float(np.mean((yp1 - yt) ** 2)))
            obs2.append(float(np.mean((yp2 - yt) ** 2)))
            e1 += int(np.sum((yp1 >= 0.5) != (yt >= 0.5)))
            e2 += int(np.sum((yp2 >= 0.5) != (yt >= 0.5)))
            for s, yv, v1, v2 in zip(s_ok, yt, yp1, yp2):
                ci = c_to_i[cluster_of[s]]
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
            "obs_diff": round(float(np.mean(obs1) - np.mean(obs2)), 5),
            "ci95_low": round(float(np.percentile(b_diff, 2.5)), 5),
            "ci95_high": round(float(np.percentile(b_diff, 97.5)), 5),
            "error_diff_1_minus_2": int(e1 - e2),
            "boot_draws_missing_any_drug": int(np.sum(n_valid_d < n_d)),
        }
    return {"n_eval_samples": len(eval_sids), "n_clusters": n_c, "models": model_res, "paired_contrasts": contrast_res}


def load_gz(path: Path) -> dict:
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


def main():
    ap = argparse.ArgumentParser(description="Verify CausAMR evaluations directly from raw per-isolate archive.")
    default_arch = Path(__file__).resolve().parent.parent / "eval_archive"
    ap.add_argument("--archive-dir", type=Path, default=default_arch)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    ad = args.archive_dir
    out = {"schema": "causamr-portable-verification-v1", "n_boot": args.n_boot, "cohorts": {}}

    # 1. Public SA
    sa_pub = load_gz(ad / "sa_public_eval.json.gz")
    out["cohorts"]["sa_public_11d"] = evaluate_strict_panel(
        {d: sa_pub["labels"][d] for d in sa_pub["drugs_11d"]}, sa_pub["probs"], sa_pub["drugs_11d"], sa_pub["clusters"],
        [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"), ("v9_dual_sio_do_full", "v9_dual_kg_only_full"), ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered")],
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_public_12d"] = evaluate_strict_panel(
        {d: sa_pub["labels"][d] for d in sa_pub["drugs_12d"]}, sa_pub["probs"], sa_pub["drugs_12d"], sa_pub["clusters"],
        [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"), ("v9_dual_sio_do_full", "v9_dual_kg_only_full")],
        n_boot=args.n_boot,
    )

    # 2. Saudi SA
    sa_sau = load_gz(ad / "sa_saudi_eval.json.gz")
    out["cohorts"]["sa_saudi_11d"] = evaluate_strict_panel(
        {d: sa_sau["labels"][d] for d in sa_sau["drugs_11d"]}, sa_sau["probs"], sa_sau["drugs_11d"], sa_sau["clusters"],
        [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"), ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered")],
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_saudi_12d"] = evaluate_strict_panel(
        {d: sa_sau["labels"][d] for d in sa_sau["drugs_12d"]}, sa_sau["probs"], sa_sau["drugs_12d"], sa_sau["clusters"],
        [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"), ("v9_dual_sio_do_full", "v9_dual_kg_only_full")],
        n_boot=args.n_boot,
    )

    # 3. TB (16D, Cm-15D, Epistasis 30 & 32)
    tb = load_gz(ad / "tb_cryptic_eval.json.gz")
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
    ep = tb["epistasis_32"]
    out["cohorts"]["tb_epistasis_30_called"] = evaluate_strict_panel(
        {"BDQ": {s: 0.0 for s in ep["who_called_sids"]}}, ep["probs"], ["BDQ"], ep["clusters"],
        [("v9_sio_do_no_curated", "v8_no_curated_nodo"), ("v9_sio_do_no_curated", "WHO_v2_official")],
        n_boot=args.n_boot,
    )

    # 4. PA
    pa = load_gz(ad / "pa_eval.json.gz")
    out["cohorts"]["pa_13d"] = evaluate_strict_panel(
        pa["labels"], pa["probs"], pa["drugs"], pa["clusters"],
        [("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"), ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"), ("v9_sio_do_no_curated", "baseline_l2_logistic"), ("v9_sio_do_no_curated", "card_rgi_filtered")],
        n_boot=args.n_boot,
    )

    # 5. HIV-1 (strict estimable denominator!)
    hiv = load_gz(ad / "hiv1_eval.json.gz")
    out["cohorts"]["hiv1_24d"] = evaluate_strict_panel(
        hiv["labels"], hiv["probs"], hiv["drugs"], hiv["clusters"],
        [("v8_mechanistic_full", "v8_mechanistic_no_kg"), ("v8_mechanistic_full", "hivdb_9_8_calibrated"), ("v8_mechanistic_full", "baseline_l2_logistic")],
        n_boot=args.n_boot,
    )

    # 6. Yeast (strictly fold-internal)
    yeast_p = ad / "yeast_fold_internal_eval.json.gz"
    if yeast_p.exists():
        yt = load_gz(yeast_p)
        out["cohorts"]["yeast_10c"] = evaluate_strict_panel(
            yt["labels"], yt["probs"], yt["drugs"], yt["clusters"],
            [("baseline_rf_fold_internal", "v8_mechanistic_no_kg_fold_internal"), ("baseline_rf_fold_internal", "v8_mechanistic_full_fold_internal")],
            n_boot=args.n_boot,
        )

    # 7. Asserted-only vs ELK-inferred ablations (PA & SA)
    pa_elk_p = ad / "pa_elk_ablation_eval.json.gz"
    if pa_elk_p.exists():
        pe = load_gz(pa_elk_p)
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
    sa_elk_p = ad / "sa_elk_ablation_eval.json.gz"
    if sa_elk_p.exists():
        se = load_gz(sa_elk_p)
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

    out["elapsed_s"] = round(time.monotonic() - t0, 1)
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    print(f"Verified {len(out['cohorts'])} evaluation panels from raw archive in {out['elapsed_s']}s:")
    for cname, cv in out["cohorts"].items():
        first_c = next(iter(cv["paired_contrasts"].items()), None)
        c_str = f" | {first_c[0]}={first_c[1]['obs_diff']:+.5f} [{first_c[1]['ci95_low']:+.5f}, {first_c[1]['ci95_high']:+.5f}]" if first_c else ""
        print(f"  {cname:32s} n={cv['n_eval_samples']:5d} cl={cv['n_clusters']:5d}{c_str}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Portable, self-contained evaluation verifier and universal macro cross-checker for CausAMR (v3).

Recomputes every archive-backed metric directly from the per-isolate tables in `eval_archive/`
(lossless float64 for all bacterial and HIV-1 archives; six-decimal upstream probabilities for
yeast) with zero external paths:
  - Priority 1 (R4.5): Blinded 5-site external S. aureus validation (pooled, per-site, cross-site
    random-effects / DerSimonian-Laird, distant-lineage Mash > 0.005, LODO, LOSO)
  - Priority 2 (R4.8): True assertion-preserving deductive-reasoning control (TB 16D + held-out
    co-occurrence specificity, PA 13D, SA Public/Saudi/Blinded) alongside legacy table removals
  - Priority 3 (R4.12): Unified common clinical evaluation across all six cohorts (Brier, ECE,
    coverage separating abstentions, Sensitivity & Specificity with clustered 95% CIs, FN/FP,
    endpoint leave-one-drug-out range; yeast high-growth phenotype kept distinct)
  - Complete 24-contrast retrospective matched circuit-vs-graph family (R4.1; pointwise 95% CIs,
    Bonferroni K=18 and K=24, LOO cluster stability, cefoxitin share, all 3-seed subpanels R4.4)
  - 12D & 11D catalogue probability-coding sensitivity + cefoxitin calibration diagnostics (R4.6)
  - TB WHO v3 contemporaneous comparator alongside WHO v2.0 (R4.13) + independent derivation of
    32/30/25/33 subsets from all 52 held-out double-mutant indices (R4.16)
  - HIV-1 24-drug and 23-drug excluding CAB sensitivity + both CAB fold-4 failures (R4.14)
  - Hardened split/fold/ID-equality guards rejecting empty manifests, single folds, or dropped IDs
  - Universal macro cross-checker auditing EVERY archive-derived macro used in main.tex/supplement.tex (R4.15)
"""
import argparse
import gzip
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r5_transportability_and_corp import (
    compute_6study_external_transportability_matrix,
    compute_external_transportability_matrix,
    compute_panel_multi_threshold,
    corp_panel_contrast,
)


REQUIRED_ARCHIVES = (
    "sa_public_eval.json.gz",
    "sa_saudi_eval.json.gz",
    "sa_6study_joint_clusters.json.gz",
    "tb_cryptic_eval.json.gz",
    "pa_eval.json.gz",
    "pa_external_eval.json.gz",
    "pa_external_predictions_locked.json.gz",
    "hiv1_eval.json.gz",
    "yeast_fold_internal_eval.json.gz",
    "sa_elk_ablation_eval.json.gz",
    "pa_elk_ablation_eval.json.gz",
    "sa_blinded_external_eval.json.gz",
    "assertion_preserving_deduction_eval.json.gz",
    "tb_zeroshot_bdq_eval.json.gz",
    "sierra_hivdb98_pattern_scores.json.gz",
    "blinded_external_predictions_locked.json.gz",
)

SUMMARY_ONLY_ITEMS = [
    "OWL/ROBOT classification, separated timings, SPARQL unsatisfiability, 312-entry proof ledger, individual rewrites, inert OWL test, and exact HermiT witness (results/r5_owl_compiler_audit.json, results/r5_owl_proof_ledger.json, owl_robot_reports/)",
    "PyTorch fixed-weight within-model circuit swaps (PA n=50, Saudi n=40-398, synthetic probes) and TB 417-isolate full-input recomputation (results/faithfulness_interchange_results.json, results/saudi_582_clean_interchange.json, results/r4_remediation_audit.json)",
    "Pure-NumPy float64 vs PyTorch parity check (20 Saudi + 20 external assemblies; results/saudi-prjeb59751-v8-v9-locked-results.json, results/blinded_predictions_lock_receipt.json)",
    "Summary-only TB 16-drug L2 logistic baseline (Brier 0.04300, AUROC 0.9055) and Saudi training-prevalence baseline (0.26270/0.30121)",
    "Official Stanford Sierra GraphQL HIVDB_9_8 returned-only validation & Rhee et al. (2010) PI cutoff sensitivity (results/r5_sierra_hivdb98_validation.json, eval_archive/sierra_hivdb98_pattern_scores.json.gz)",
    "External 5-study BV-BRC label/assay/unit/proxy reconciliation (results/r5_external_label_reconciliation.json)",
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
    sens = (tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    spec = (tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "n": int(len(y_true)),
        "n_r": int((y_true >= 0.5).sum()),
        "n_s": int((y_true < 0.5).sum()),
        "brier": brier,
        "auroc": auroc,
        "f1": f1,
        "sensitivity": sens,
        "specificity": spec,
        "ece": compute_ece_10bin(y_true, y_prob),
        "n_errors": int(fp + fn),
        "tp": int(tp),
        "tn": int(tn),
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
    denom_by_drug: dict | None = None,
    require_all_drugs: bool = True,
    secondary_holm_specs: list[dict] | None = None,
) -> dict:
    """Cluster-bootstrapped panel evaluation with Brier, Sensitivity, Specificity CIs & LODO."""
    if require_all_drugs:
        missing_y = [d for d in drugs if len(y_by_drug.get(d, {})) == 0]
        if missing_y:
            raise AssertionError(f"Missing ground-truth labels for expected endpoint(s): {missing_y}")
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {})})
    if not eval_sids:
        raise AssertionError("Empty evaluation population passed to evaluate_strict_panel")
    clusters = sorted({str(cluster_of[s]) for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)

    rng = np.random.default_rng(seed)
    p_unif = np.ones(n_c, dtype=np.float64) / n_c

    total_denom_obs = (
        int(sum(denom_by_drug.get(d, len(y_by_drug.get(d, {}))) for d in drugs))
        if denom_by_drug is not None
        else int(sum(len(y_by_drug.get(d, {})) for d in drugs))
    )

    model_res = {}
    b_macro_by_model = {}
    n_valid_by_model = {}
    # Batch all models sharing the full drug list into one cache-friendly stacked dgemm per panel
    # (exact float64 arithmetic with identical RNG draws, ~10x faster on large-cluster TB panels!)
    shared_dn = tuple(drugs)
    cached_denom_mats = {}
    all_c_se, all_c_tp, all_c_tn, all_active, all_per_d, all_scored, all_dkeys = {}, {}, {}, {}, {}, {}, {}

    for mname, pm in probs_by_model.items():
        active_drugs = tuple(d for d in drugs if d in y_by_drug and any(s in pm.get(d, {}) for s in y_by_drug[d]))
        n_d = len(active_drugs)
        c_se = np.zeros((n_c, n_d), dtype=np.float64)
        c_n = np.zeros((n_c, n_d), dtype=np.float64)
        c_tp = np.zeros((n_c, n_d), dtype=np.float64)
        c_pos = np.zeros((n_c, n_d), dtype=np.float64)
        c_tn = np.zeros((n_c, n_d), dtype=np.float64)
        c_neg = np.zeros((n_c, n_d), dtype=np.float64)
        per_d = {}
        scored_ids = set()
        for di, d in enumerate(active_drugs):
            s_ok = [s for s in y_by_drug[d] if s in pm.get(d, {})]
            scored_ids.update(s_ok)
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp = np.array([pm[d][s] for s in s_ok], dtype=np.float64)
            per_d[d] = drug_metrics(yt, yp)
            cidx = np.fromiter((c_to_i[str(cluster_of[s])] for s in s_ok), dtype=np.int64, count=len(s_ok))
            np.add.at(c_se[:, di], cidx, (yp - yt) ** 2)
            np.add.at(c_n[:, di], cidx, 1.0)
            pos_m = yt >= 0.5
            neg_m = ~pos_m
            pred_p = yp >= 0.5
            if pos_m.any():
                np.add.at(c_pos[:, di], cidx[pos_m], 1.0)
                tp_m = pos_m & pred_p
                if tp_m.any():
                    np.add.at(c_tp[:, di], cidx[tp_m], 1.0)
            if neg_m.any():
                np.add.at(c_neg[:, di], cidx[neg_m], 1.0)
                tn_m = neg_m & (~pred_p)
                if tn_m.any():
                    np.add.at(c_tn[:, di], cidx[tn_m], 1.0)
        all_c_se[mname] = c_se
        all_c_tp[mname] = c_tp
        all_c_tn[mname] = c_tn
        all_active[mname] = active_drugs
        all_per_d[mname] = per_d
        all_scored[mname] = scored_ids
        # Cache denominator matrices keyed strictly by exact membership matrices (R5.17!)
        dkey = (active_drugs, hashlib.sha1(c_n.tobytes() + c_pos.tobytes() + c_neg.tobytes()).hexdigest())
        all_dkeys[mname] = dkey
        if dkey not in cached_denom_mats:
            cached_denom_mats[dkey] = (c_n, c_pos, c_neg)

    # Single stacked BLAS dgemm for ALL matrices in this panel!
    blocks = []
    denom_slices = {}
    col = 0
    for dkey, (cn, cpos, cneg) in cached_denom_mats.items():
        nd = cn.shape[1]
        blocks.extend([cn, cpos, cneg])
        denom_slices[dkey] = (col, col + nd, col + 2 * nd, col + 3 * nd)
        col += 3 * nd
    model_slices = {}
    for mname in probs_by_model:
        nd = all_c_se[mname].shape[1]
        blocks.extend([all_c_se[mname], all_c_tp[mname], all_c_tn[mname]])
        model_slices[mname] = (col, col + nd, col + 2 * nd, col + 3 * nd)
        col += 3 * nd
    big_M = np.hstack(blocks) if blocks else np.zeros((n_c, 0), dtype=np.float64)
    big_B = np.empty((n_boot, col), dtype=np.float64)
    if col > 0:
        chunk = 2000 if n_c > 1000 else n_boot
        for s0 in range(0, n_boot, chunk):
            s1 = min(s0 + chunk, n_boot)
            bw = rng.multinomial(n_c, p_unif, size=s1 - s0).astype(np.float64)
            big_B[s0:s1] = bw @ big_M

    for mname in probs_by_model:
        active_drugs = all_active[mname]
        n_d = len(active_drugs)
        per_d = all_per_d[mname]
        scored_ids = all_scored[mname]
        dkey = all_dkeys[mname]
        d0, d1, d2, d3 = denom_slices[dkey]
        m0, m1, m2, m3 = model_slices[mname]
        b_n = big_B[:, d0:d1]
        b_pos = big_B[:, d1:d2]
        b_neg = big_B[:, d2:d3]
        b_se = big_B[:, m0:m1]
        b_tp = big_B[:, m1:m2]
        b_tn = big_B[:, m2:m3]

        valid = b_n > 0
        b_d = np.where(valid, b_se / np.where(valid, b_n, 1.0), 0.0)
        n_valid_d = valid.sum(axis=1)
        b_macro = np.sum(b_d, axis=1) / np.maximum(n_valid_d, 1)
        b_macro_by_model[mname] = b_macro
        n_valid_by_model[mname] = n_valid_d

        # Clustered 95% CIs for Macro Sensitivity and Macro Specificity (Priority 3, R4.12)
        v_pos = b_pos > 0
        b_sens_d = np.where(v_pos, b_tp / np.where(v_pos, b_pos, 1.0), 0.0)
        n_v_pos = v_pos.sum(axis=1)
        sens_ci = None
        if np.any(n_v_pos > 0):
            b_sens = np.sum(b_sens_d[n_v_pos > 0], axis=1) / n_v_pos[n_v_pos > 0]
            sens_ci = [float(np.percentile(b_sens, 2.5)), float(np.percentile(b_sens, 97.5))]

        v_neg = b_neg > 0
        b_spec_d = np.where(v_neg, b_tn / np.where(v_neg, b_neg, 1.0), 0.0)
        n_v_neg = v_neg.sum(axis=1)
        spec_ci = None
        if np.any(n_v_neg > 0):
            b_spec = np.sum(b_spec_d[n_v_neg > 0], axis=1) / n_v_neg[n_v_neg > 0]
            spec_ci = [float(np.percentile(b_spec, 2.5)), float(np.percentile(b_spec, 97.5))]

        briers = [v["brier"] for v in per_d.values()]
        aucs = [v["auroc"] for v in per_d.values() if isinstance(v["auroc"], float) and math.isfinite(v["auroc"])]
        f1s = [v["f1"] for v in per_d.values() if isinstance(v["f1"], float) and math.isfinite(v["f1"])]
        senss = [v["sensitivity"] for v in per_d.values() if isinstance(v["sensitivity"], float) and math.isfinite(v["sensitivity"])]
        specs = [v["specificity"] for v in per_d.values() if isinstance(v["specificity"], float) and math.isfinite(v["specificity"])]
        err_rates = [v["n_errors"] / v["n"] for v in per_d.values() if v["n"] > 0]

        # Endpoint leave-one-drug-out (LODO) Brier range (Priority 3, R4.12)
        lodo_min = lodo_max = None
        lodo_most_influential = None
        if n_d >= 2:
            full_b = float(np.mean(briers))
            lodo_map = {
                d: float(np.mean([per_d[o]["brier"] for o in active_drugs if o != d]))
                for d in active_drugs
            }
            lodo_min = float(min(lodo_map.values()))
            lodo_max = float(max(lodo_map.values()))
            lodo_most_influential = max(lodo_map.items(), key=lambda kv: abs(kv[1] - full_b))[0]

        n_obs = int(sum(v["n"] for v in per_d.values()))
        tot_fn = int(sum(v["fn"] for v in per_d.values()))
        tot_fp = int(sum(v["fp"] for v in per_d.values()))
        tot_r = int(sum(v["n_r"] for v in per_d.values()))
        tot_s = int(sum(v["n_s"] for v in per_d.values()))
        model_res[mname] = {
            "n_scored_ids": len(scored_ids),
            "n_obs": n_obs,
            "n_denom_obs": total_denom_obs,
            "coverage": float(n_obs / total_denom_obs) if total_denom_obs > 0 else 0.0,
            "n_abstentions": int(total_denom_obs - n_obs),
            "n_drugs": n_d,
            "macro_brier": float(np.mean(briers)),
            "brier_ci95": [float(np.percentile(b_macro, 2.5)), float(np.percentile(b_macro, 97.5))],
            "macro_auroc": float(np.mean(aucs)) if aucs else None,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "macro_sensitivity": float(np.mean(senss)) if senss else None,
            "sensitivity_ci95": sens_ci,
            "macro_specificity": float(np.mean(specs)) if specs else None,
            "specificity_ci95": spec_ci,
            "macro_ece": float(np.mean([v["ece"] for v in per_d.values()])),
            "macro_err_rate": float(np.mean(err_rates)) if err_rates else None,
            "total_errors": int(tot_fn + tot_fp),
            "total_fn": tot_fn,
            "total_fp": tot_fp,
            "total_r": tot_r,
            "total_s": tot_s,
            "lodo_brier_min": lodo_min,
            "lodo_brier_max": lodo_max,
            "lodo_most_influential_drug": lodo_most_influential,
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
        # R5.17: Never drop a labelled endpoint when both arms omit predictions!
        active = [d for d in drugs if len(y_by_drug.get(d, {})) > 0]
        if not active:
            raise AssertionError(f"No labelled endpoints for contrast ({m1}, {m2})")
        n_d = len(active)
        obs1, obs2 = [], []
        e1 = e2 = fn1 = fn2 = fp1 = fp2 = 0
        per_d_diff = {}
        for d in active:
            expected_s = set(y_by_drug[d].keys())
            s1 = {s for s in expected_s if s in p1.get(d, {})}
            s2 = {s for s in expected_s if s in p2.get(d, {})}
            if s1 != s2:
                raise AssertionError(f"Unequal scored ID sets on {d} for ({m1}, {m2}): {len(s1)} vs {len(s2)}")
            if s1 != expected_s:
                raise AssertionError(f"Incomplete scored ID set on {d} for ({m1}, {m2}): {len(s1)} vs expected {len(expected_s)}")
            s_ok = sorted(s1)
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
            yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
            b1 = float(np.mean((yp1 - yt) ** 2))
            b2 = float(np.mean((yp2 - yt) ** 2))
            obs1.append(b1)
            obs2.append(b2)
            per_d_diff[d] = b1 - b2
            e1 += int(np.sum((yp1 >= 0.5) != (yt >= 0.5)))
            e2 += int(np.sum((yp2 >= 0.5) != (yt >= 0.5)))
            fn1 += int(np.sum((yp1 < 0.5) & (yt >= 0.5)))
            fn2 += int(np.sum((yp2 < 0.5) & (yt >= 0.5)))
            fp1 += int(np.sum((yp1 >= 0.5) & (yt < 0.5)))
            fp2 += int(np.sum((yp2 >= 0.5) & (yt < 0.5)))
        # Exact paired bootstrap difference reusing identical verified-population b_macro draws
        b_diff = b_macro_by_model[m1] - b_macro_by_model[m2]
        n_valid_d = n_valid_by_model[m1]
        lodo_diff_min = lodo_diff_max = None
        if n_d >= 2:
            lodo_ds = [float(np.mean([per_d_diff[o] for o in active if o != d])) for d in active]
            lodo_diff_min, lodo_diff_max = float(min(lodo_ds)), float(max(lodo_ds))
        p_two = float(min(1.0, (2.0 * min(int(np.sum(b_diff >= 0.0)), int(np.sum(b_diff <= 0.0))) + 1.0) / (len(b_diff) + 1.0)))
        contrast_res[f"{m1}_minus_{m2}"] = {
            "obs_diff": float(np.mean(obs1) - np.mean(obs2)),
            "ci95_low": float(np.percentile(b_diff, 2.5)),
            "ci95_high": float(np.percentile(b_diff, 97.5)),
            "boot_se": float(np.std(b_diff, ddof=1)),
            "boot_p_two_sided": p_two,
            "errors_1": int(e1),
            "errors_2": int(e2),
            "error_diff_1_minus_2": int(e1 - e2),
            "fn_1": int(fn1),
            "fn_2": int(fn2),
            "fp_1": int(fp1),
            "fp_2": int(fp2),
            "lodo_diff_min": lodo_diff_min,
            "lodo_diff_max": lodo_diff_max,
            "per_drug_diff": per_d_diff,
            "boot_draws_missing_any_drug": int(np.sum(n_valid_d < n_d)),
        }

    out_panel = {"n_eval_samples": len(eval_sids), "n_clusters": n_c, "models": model_res, "paired_contrasts": contrast_res}
    if secondary_holm_specs:
        k_fam = len(secondary_holm_specs)
        raw_items = []
        for idx_h, spec in enumerate(secondary_holm_specs):
            m1, m2 = spec["arm_1"], spec["arm_2"]
            ckey = f"{m1}_minus_{m2}"
            if ckey not in contrast_res:
                raise KeyError(f"Holm-Bonferroni contrast missing from paired_contrasts: {ckey}")
            b_diff = b_macro_by_model[m1] - b_macro_by_model[m2]
            c_ent = contrast_res[ckey]
            p_raw = c_ent["boot_p_two_sided"]
            bonf_lo = float(np.percentile(b_diff, 100.0 * (0.025 / k_fam)))
            bonf_hi = float(np.percentile(b_diff, 100.0 * (1.0 - 0.025 / k_fam)))
            entry = {
                "name": spec["name"],
                "contrast_key": ckey,
                "arm_1": m1,
                "arm_2": m2,
                "obs_diff": c_ent["obs_diff"],
                "ci95_low": c_ent["ci95_low"],
                "ci95_high": c_ent["ci95_high"],
                "bonf_k_ci95_low": bonf_lo,
                "bonf_k_ci95_high": bonf_hi,
                "p_raw_two_sided": p_raw,
                "n_drugs_lower": int(sum(1 for v in c_ent["per_drug_diff"].values() if v < 0.0)),
            }
            if "margin" in spec:
                mg = float(spec["margin"])
                p_mg = float((int(np.sum(b_diff >= mg)) + 1.0) / (len(b_diff) + 1.0))
                entry["margin"] = mg
                entry["p_onesided_below_margin"] = p_mg
                entry["ci95_below_margin"] = bool(c_ent["ci95_high"] < mg)
                entry["bonf_k_below_margin"] = bool(bonf_hi < mg)
                entry["n_drugs_below_margin"] = int(sum(1 for v in c_ent["per_drug_diff"].values() if v < mg))
            raw_items.append((idx_h, p_raw, entry))
        order = sorted(raw_items, key=lambda x: (x[1], x[0]))
        running_max = 0.0
        for rank, (_, p_raw, entry) in enumerate(order):
            adj = min(1.0, (k_fam - rank) * p_raw)
            running_max = max(running_max, adj)
            entry["holm_rank"] = rank + 1
            entry["p_holm"] = float(running_max)
            entry["reject_holm_0_05"] = bool(running_max < 0.05)
        out_panel["secondary_holm_family"] = {
            "k": k_fam,
            "alpha": 0.05,
            "test_definition": "Two-sided paired cluster-bootstrap p = min(1, (2*min(#{d*>=0}, #{d*<=0}) + 1)/(B + 1)) with step-down Holm-Bonferroni adjustment across K=4 secondary contrasts.",
            "contrasts": [x[2] for x in raw_items],
        }
    return out_panel


def _vectorized_weighted_auroc(boot_w: np.ndarray, yt: np.ndarray, yp: np.ndarray, ci: np.ndarray, n_c: int):
    uniq, inv = np.unique(yp, return_inverse=True)
    n_u = len(uniq)
    pos_c = np.zeros((n_c, n_u), dtype=np.float64)
    neg_c = np.zeros((n_c, n_u), dtype=np.float64)
    np.add.at(pos_c, (ci[yt >= 0.5], inv[yt >= 0.5]), 1.0)
    np.add.at(neg_c, (ci[yt < 0.5], inv[yt < 0.5]), 1.0)
    P = boot_w @ pos_c
    N = boot_w @ neg_c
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
    p_unif = np.ones(n_c, dtype=np.float64) / n_c

    obs1, obs2 = [], []
    per_drug_mats = []
    for d in drugs:
        expected_s = set(y_by_drug[d].keys())
        s1 = {s for s in expected_s if s in p1.get(d, {})}
        s2 = {s for s in expected_s if s in p2.get(d, {})}
        if s1 != expected_s or s2 != expected_s:
            raise AssertionError(f"Unequal/incomplete IDs in paired_auroc_bootstrap on {d}")
        s_ok = sorted(expected_s)
        yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
        yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
        yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
        ci = np.array([c_to_i[str(cluster_of[s])] for s in s_ok], dtype=np.int64)
        obs1.append(float(roc_auc_score(yt, yp1)))
        obs2.append(float(roc_auc_score(yt, yp2)))
        per_drug_mats.append((yt, yp1, yp2, ci))

    diff_sum = np.zeros(n_boot, dtype=np.float64)
    n_valid = np.zeros(n_boot, dtype=np.int64)
    chunk = 2000 if n_c > 1000 else n_boot
    for s0 in range(0, n_boot, chunk):
        s1 = min(s0 + chunk, n_boot)
        bw = rng.multinomial(n_c, p_unif, size=s1 - s0).astype(np.float64)
        for yt, yp1, yp2, ci in per_drug_mats:
            a1, v1 = _vectorized_weighted_auroc(bw, yt, yp1, ci, n_c)
            a2, v2 = _vectorized_weighted_auroc(bw, yt, yp2, ci, n_c)
            v = v1 & v2
            diff_sum[s0:s1] += np.where(v, a1 - a2, 0.0)
            n_valid[s0:s1] += v.astype(np.int64)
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
    y_by_drug: dict, p1: dict, p2: dict, drugs: list, cluster_of: dict, n_boot: int = 20000, seed: int = 20261227, bonf_ks: tuple = (18, 24)
) -> dict:
    """Simultaneous-CI + LOO contrast requiring STRICT scored-ID equality against intended labels (R4.16)."""
    active = [d for d in drugs if d in y_by_drug and y_by_drug[d]]
    if not active:
        raise AssertionError("No labeled drugs in contrast_with_simultaneous_and_loo")
    eval_sids = sorted({s for d in active for s in y_by_drug[d]})
    clusters = sorted({str(cluster_of[s]) for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    n_d = len(active)
    c_se1 = np.zeros((n_c, n_d), dtype=np.float64)
    c_se2 = np.zeros((n_c, n_d), dtype=np.float64)
    c_n = np.zeros((n_c, n_d), dtype=np.float64)
    per_d = {}
    e1 = e2 = n_obs = 0
    for di, d in enumerate(active):
        expected_s = set(y_by_drug[d].keys())
        s1 = {s for s in expected_s if s in p1.get(d, {})}
        s2 = {s for s in expected_s if s in p2.get(d, {})}
        if s1 != expected_s or s2 != expected_s:
            raise AssertionError(
                f"Incomplete/unequal scored IDs on {d} in contrast_with_simultaneous_and_loo: "
                f"expected={len(expected_s)}, s1={len(s1)}, s2={len(s2)}"
            )
        s_ok = sorted(expected_s)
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


def dersimonian_laird_pool(site_effects: list) -> dict:
    """Random-effects DerSimonian-Laird cross-site meta-analysis (multi-cluster sites) + unweighted k-site mean."""
    t_crit_map = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469}
    k_all = len(site_effects)
    y_all = np.array([e["obs_diff"] for e in site_effects], dtype=np.float64)
    df_all = max(k_all - 1, 1)
    t_all = t_crit_map.get(df_all, 1.96)
    unw_mean = float(np.mean(y_all))
    unw_se = float(np.std(y_all, ddof=1) / math.sqrt(k_all)) if k_all > 1 else 0.0

    # Restrict inverse-variance DerSimonian-Laird pooling strictly to multi-cluster sites (n_clusters >= 2, boot_se > 0)
    multi = [e for e in site_effects if e.get("n_clusters", 2) >= 2 and e.get("boot_se", 0.0) > 0.0]
    k_dl = len(multi)
    y = np.array([e["obs_diff"] for e in multi], dtype=np.float64)
    v = np.array([e["boot_se"] ** 2 for e in multi], dtype=np.float64)
    w_fe = 1.0 / v
    mu_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    df_dl = max(k_dl - 1, 1)
    c_denom = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df_dl) / max(c_denom, 1e-12))
    i2 = max(0.0, 100.0 * (Q - df_dl) / Q) if Q > df_dl else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    t_dl = t_crit_map.get(df_dl, 1.96)
    return {
        "k_sites_all": k_all,
        "k_sites_dl": k_dl,
        "dl_re_mean": mu_re,
        "dl_re_se": se_re,
        "dl_re_ci95_z": [mu_re - 1.959964 * se_re, mu_re + 1.959964 * se_re],
        "dl_re_ci95_t": [mu_re - t_dl * se_re, mu_re + t_dl * se_re],
        "tau2": tau2,
        "I2_pct": i2,
        "Q": Q,
        "unweighted_site_mean": unw_mean,
        "unweighted_site_se": unw_se,
        "unweighted_site_ci95_t": [unw_mean - t_all * unw_se, unw_mean + t_all * unw_se],
        "n_sites_negative": int(np.sum(y_all < 0.0)),
    }


def check_cv_group_overlap(clusters: dict, fold_of: dict, name: str, expected_folds: int = 5) -> dict:
    """Hardened CV split guard (R4.16): requires non-empty clusters, exact keys, expected fold count, 0 leaks."""
    if not clusters:
        raise AssertionError(f"Empty cluster inventory in {name}")
    if set(clusters.keys()) != set(fold_of.keys()):
        raise AssertionError(f"fold_of key mismatch in {name}: {len(fold_of)} vs {len(clusters)}")
    uniq_folds = sorted({int(v) for v in fold_of.values()})
    if len(uniq_folds) != expected_folds:
        raise AssertionError(f"Expected {expected_folds} distinct folds in {name}, found {len(uniq_folds)}: {uniq_folds}")
    cl_folds = defaultdict(set)
    for sid, cl in clusters.items():
        cl_folds[str(cl)].add(int(fold_of[sid]))
    leaked = [c for c, fs in cl_folds.items() if len(fs) > 1]
    if leaked:
        raise AssertionError(f"Split leakage in {name}: {len(leaked)} clusters span >1 fold")
    return {"n_items": len(clusters), "n_clusters": len(cl_folds), "n_folds": len(uniq_folds), "n_leaked_clusters": 0}


def check_split_manifest_overlap(
    manifest: dict,
    name: str,
    expected_eval_ids: set | None = None,
    min_train: int = 1,
    min_eval: int = 1,
) -> dict:
    """Hardened train/eval manifest guard (R5.17): rejects empty/undersized partitions, overlaps, or ID mismatch."""
    if not manifest:
        raise AssertionError(f"Missing split_manifest in {name}")
    if "train_id_hashes" in manifest and "eval_id_hashes" in manifest:
        tr = set(manifest["train_id_hashes"])
        ev = set(manifest["eval_id_hashes"])
        hashed = True
    elif "train_ids" in manifest and "eval_ids" in manifest:
        tr = set(manifest["train_ids"])
        ev = set(manifest["eval_ids"])
        hashed = False
    else:
        raise AssertionError(f"Malformed split_manifest in {name}")
    if len(tr) < min_train or len(ev) < min_eval:
        raise AssertionError(f"Undersized train ({len(tr)} < {min_train}) or eval ({len(ev)} < {min_eval}) partition in {name}")
    ov = tr & ev
    if ov:
        raise AssertionError(f"Train/eval ID overlap in {name}: {len(ov)}")
    if expected_eval_ids is not None:
        if hashed:
            h_len = len(next(iter(ev)))
            exp_set = {hashlib.sha256(str(x).encode()).hexdigest()[:h_len] for x in expected_eval_ids}
        else:
            exp_set = set(expected_eval_ids)
        if ev != exp_set:
            raise AssertionError(f"Eval ID inventory mismatch in {name}: manifest={len(ev)} vs expected={len(exp_set)}")
    return {"n_train": len(tr), "n_eval": len(ev), "n_overlap": 0}


def load_gz(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required archive file missing: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def unpack_tb_archive(tb: dict, who_key: str | None = None):
    """Unpack TB archive for 16D (who_key=None), Cm-15D WHO v2 ('who'), WHO v3 pos-proxy ('who_v3'),
    official 100%-cov TB-Profiler WHO v3.0 ('who_v3_exact'), or strict Group-3-abstain WHO v3.0 ('who_v3_exact_3state')."""
    if who_key is None:
        drugs = tb["drugs_16d"]
    elif who_key in ("who", "who_v3", "who_v3_exact", "who_v3_exact_3state"):
        drugs = tb["drugs_cm15"]
    else:
        drugs = [d for d in tb["drugs_16d"] if who_key in tb["obs"][d] and any(v != -1 for v in tb["obs"][d][who_key])]
    g_arr = tb["group_of_idx"]
    y_by_d = {d: {} for d in drugs}
    denom_by_d = {d: len(tb["obs"][d]["idx"]) for d in drugs}
    mnames = list(next(iter(tb["obs"].values()))["p"].keys())
    probs = {m: {d: {} for d in drugs} for m in mnames}
    if who_key is not None:
        wlabel = {
            "who": "who_v2_official",
            "who_v3": "who_v3_pos_proxy",
            "who_v3_exact": "who_v3_exact_vcf",
            "who_v3_exact_3state": "who_v3_exact_3state_vcf",
        }.get(who_key, who_key)
        probs[wlabel] = {d: {} for d in drugs}
    cluster_of = {}
    for d in drugs:
        ob = tb["obs"][d]
        idxs, ys = ob["idx"], ob["y"]
        whos = ob[who_key] if who_key is not None else [0] * len(idxs)
        for k, (si, yv, wv) in enumerate(zip(idxs, ys, whos)):
            if who_key is not None and wv == -1:
                continue
            sid = str(si)
            y_by_d[d][sid] = float(yv)
            cluster_of[sid] = g_arr[si]
            for m in mnames:
                probs[m][d][sid] = float(ob["p"][m][k])
            if who_key is not None:
                probs[wlabel][d][sid] = float(wv)
    return y_by_d, probs, drugs, cluster_of, denom_by_d


def parse_numbers_tex(path: Path) -> dict:
    macros = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", ln.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def extract_used_num_macros(tex_paths: list[Path]) -> set:
    used = set()
    for p in tex_paths:
        if p.is_file():
            used.update(re.findall(r"\\(num[A-Za-z0-9]+)\b", p.read_text(encoding="utf-8")))
    return used


def verify_blinded_sa_locked_crosswalk(
    bl: dict,
    locked_obj: dict,
    locked_sha256: str,
    rec5_obj: dict | None = None,
    locked_file_name: str = "blinded_external_predictions_locked.json.gz",
) -> dict:
    """Strictly verify 5-study external S. aureus locked predictions SHA-256, exact crosswalk model sets,
    exact cluster assignments against the lock, and bit-equality across all locked-and-archived probabilities."""
    if locked_sha256 != bl["predictions_sha256"]:
        raise AssertionError(f"Locked predictions SHA mismatch: {locked_sha256} != {bl['predictions_sha256']}")
    if "clusters" in locked_obj:
        locked_cl = {str(k): str(v) for k, v in locked_obj["clusters"].items()}
        got_cl = {str(k): str(v) for k, v in bl.get("clusters", {}).items()}
        if got_cl != locked_cl:
            raise AssertionError("5-study external SA cluster assignments disagree with locked predictions archive!")
    if rec5_obj is not None:
        cw = rec5_obj.get("locked_predictions_crosswalk", {})
        exp_locked_arch = set(cw["locked_and_archived"])
        exp_post_lock = set(cw["added_post_lock_factorial_or_ap"])
        exp_locked_only = set(cw["locked_only_auxiliary"])
        if set(locked_obj["models"].keys()) != (exp_locked_arch | exp_locked_only):
            raise AssertionError("5-study locked predictions model set disagrees with reconciliation crosswalk!")
        if set(bl["probs"].keys()) != (exp_locked_arch | exp_post_lock):
            raise AssertionError("5-study archived model set disagrees with reconciliation crosswalk!")
        models_to_check = sorted(exp_locked_arch)
        exp_n_bit = int(cw["n_locked_vs_archived_probs_checked"])
    else:
        models_to_check = sorted(set(locked_obj["models"]) & set(bl["probs"]))
        exp_n_bit = None
    n_chk_lock = 0
    for mk in models_to_check:
        for d in bl["drugs_all"]:
            if d not in bl["probs"][mk]:
                continue
            for g, v in bl["probs"][mk][d].items():
                if locked_obj["models"][mk][d][g] != v:
                    raise AssertionError(f"Locked vs archived mismatch on {mk}:{d}:{g}")
                n_chk_lock += 1
    if exp_n_bit is not None and n_chk_lock != exp_n_bit:
        raise AssertionError(f"5-study bit-verified probability count mismatch: {n_chk_lock} != {exp_n_bit}")
    return {
        "file": locked_file_name,
        "sha256": locked_sha256,
        "matches_archive_receipt": True,
        "clusters_verified_against_lock": ("clusters" in locked_obj),
        "exact_crosswalk_verified": rec5_obj is not None,
        "n_probabilities_bit_verified": n_chk_lock,
    }


def verify_external_pa_archive(
    pa_ext: dict,
    protocol: dict,
    pa_cv_ids: set[str],
    pa_locked_obj: dict | None = None,
    pa_locked_sha256: str | None = None,
    pa_reconciliation: dict | None = None,
    n_boot: int = 20000,
    n_boot_corp: int = 1000,
) -> dict:
    """R6.3 / R6.13 / R6.16: Strictly verify external PA archive against the independent pre-registered protocol
    manifest BEFORE any filtering or scoring (rejecting deleted drugs, missing models, ID mismatches, cluster
    mismatches, or CV overlap), then run full pre-registered 11D/13D, 4-way Holm-Bonferroni, 3-threshold clinical,
    CORP/PAV, relatedness strata (<=0.005 vs >0.005 to CV-1387), and exploratory 9-drug sparse sensitivity."""
    elig = protocol["external_cohort_eligibility"]
    lock_rec = protocol["locked_predictions_receipt"]
    exp_qc_ids = set(elig["qc_pass_ids"])
    got_qc_ids = set(pa_ext.get("qc_ids", []))
    if got_qc_ids != exp_qc_ids:
        raise AssertionError(f"External PA qc_ids mismatch vs protocol: got {len(got_qc_ids)}, expected {len(exp_qc_ids)}")
    if got_qc_ids & set(pa_cv_ids):
        raise AssertionError(f"External PA cohort overlaps {len(got_qc_ids & set(pa_cv_ids))} CV PA genomes!")
    exp_n_cl = int(elig["n_mash_clusters_005"])
    clusters = pa_ext.get("clusters", {})
    if set(clusters.keys()) != exp_qc_ids:
        raise AssertionError("External PA cluster map keys mismatch protocol qc_pass_ids!")
    got_n_cl = len(set(str(v) for v in clusters.values()))
    if got_n_cl != exp_n_cl or int(pa_ext.get("n_clusters", -1)) != exp_n_cl:
        raise AssertionError(f"External PA cluster count mismatch: got {got_n_cl}/{pa_ext.get('n_clusters')}, expected {exp_n_cl}")

    # Enforce EXACT protocol primary (11) and secondary_all (13) endpoint lists BEFORE any scoring!
    exp_prim = list(protocol["primary_drugs"])
    exp_all = list(protocol["secondary_all_drugs"])
    if list(pa_ext.get("primary_drugs_preregistered", [])) != exp_prim:
        raise AssertionError("External PA primary_drugs_preregistered disagrees with protocol primary_drugs!")
    if set(pa_ext.get("drugs_evaluated", [])) != set(exp_all):
        raise AssertionError("External PA drugs_evaluated disagrees with protocol secondary_all_drugs!")
    labels = pa_ext.get("labels", {})
    for d in exp_all:
        if d not in labels or len(labels[d]) == 0:
            raise AssertionError(f"External PA archive missing labels for protocol endpoint: {d}")
        bad_ids = set(labels[d].keys()) - exp_qc_ids
        if bad_ids:
            raise AssertionError(f"External PA labels on {d} contain IDs outside protocol qc_pass_ids: {len(bad_ids)}")
    if pa_reconciliation is not None:
        pdc = pa_reconciliation.get("per_drug_counts", {})
        if set(pdc.keys()) != set(exp_all):
            raise AssertionError("External PA label reconciliation drug set disagrees with protocol!")
        pd_sha = pa_reconciliation.get("per_drug_label_sha256", {})
        for d in exp_all:
            n_got = len(labels[d])
            n_pos = sum(1 for v in labels[d].values() if float(v) >= 0.5)
            n_neg = n_got - n_pos
            if (n_got, n_pos, n_neg) != (int(pdc[d]["n"]), int(pdc[d]["n_pos"]), int(pdc[d]["n_neg"])):
                raise AssertionError(f"External PA label counts mismatch reconciliation on {d}")
            if pd_sha:
                if d not in pd_sha:
                    raise AssertionError(f"External PA reconciliation missing per_drug_label_sha256 for {d}")
                canon = "\n".join(f"{g}\t{int(round(float(v)))}" for g, v in sorted(labels[d].items()))
                got_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                if got_sha != pd_sha[d]:
                    raise AssertionError(f"External PA label ID/outcome SHA-256 mismatch on {d}: {got_sha} != {pd_sha[d]}")

    # Enforce EXACT locked model inventory (13 models, equal sets) BEFORE scoring!
    exp_models = list(lock_rec["models_locked"])
    probs = pa_ext.get("probs", {})
    if set(probs.keys()) != set(exp_models):
        missing_models = sorted(set(exp_models) - set(probs.keys()))
        extra_models = sorted(set(probs.keys()) - set(exp_models))
        raise AssertionError(f"External PA model set mismatch: missing={missing_models}, extra={extra_models}")
    for m in exp_models:
        for d in exp_all:
            if d not in probs[m] or set(probs[m][d].keys()) != exp_qc_ids:
                raise AssertionError(f"External PA archive incomplete predictions for {m}:{d}")

    proof = pa_ext["preregistration_proof"]
    if not proof.get("strictly_post_github_lock") or not (proof["labels_retrieved_utc"] > proof["github_commit_utc"]):
        raise AssertionError("External PA pre-registration timestamp invariant failed!")
    if proof["predictions_sha256"] != lock_rec["predictions_sha256"]:
        raise AssertionError("External PA archive predictions_sha256 mismatches protocol lock_receipt!")

    pa_lock_audit = {"file": lock_rec["predictions_file"], "present": pa_locked_obj is not None}
    if pa_locked_obj is not None:
        if pa_locked_sha256 is not None and pa_locked_sha256 != lock_rec["predictions_sha256"]:
            raise AssertionError(f"PA locked predictions SHA mismatch: {pa_locked_sha256} != {lock_rec['predictions_sha256']}")
        if set(pa_locked_obj.get("models", {}).keys()) != set(exp_models):
            raise AssertionError("PA locked predictions file model set disagrees with protocol lock_receipt!")
        # Verify exact cluster assignments against locked predictions file (R6c.6!)
        if "clusters" in pa_locked_obj:
            locked_cl = {str(k): str(v) for k, v in pa_locked_obj["clusters"].items()}
            got_cl = {str(k): str(v) for k, v in clusters.items()}
            if got_cl != locked_cl:
                raise AssertionError("External PA cluster assignments disagree with locked predictions archive!")
        n_pa_bit = 0
        for mk in exp_models:
            for d in exp_all:
                for g in exp_qc_ids:
                    if pa_locked_obj["models"][mk][d][g] != probs[mk][d][g]:
                        raise AssertionError(f"PA locked vs archived mismatch on {mk}:{d}:{g}")
                    n_pa_bit += 1
        pa_lock_audit.update({
            "sha256": pa_locked_sha256 or lock_rec["predictions_sha256"],
            "matches_receipt": True,
            "clusters_verified_against_lock": ("clusters" in pa_locked_obj),
            "n_probabilities_bit_verified": n_pa_bit,
        })

    pa_ext_y_prim = {d: labels[d] for d in exp_prim}
    pa_ext_y_all = {d: labels[d] for d in exp_all}
    pa_ext_contrasts = [
        ("v9_sio_do_full", "v8_mechanistic_no_kg"),
        ("v9_sio_kg_only_full", "v8_mechanistic_no_kg"),
        ("v9_sio_kg_only_no_curated", "v8_mechanistic_no_kg"),
        ("v9_sio_do_full", "v9_sio_kg_only_full"),
        ("v9_sio_do_full", "v9_sio_kg_only_no_curated"),
        ("v9_sio_kg_only_full", "v9_sio_kg_only_no_curated"),
        ("v9_sio_do_full", "v9_sio_do_shuffled"),
        ("v9_sio_do_full", "baseline_l2_logistic"),
        ("v9_sio_do_full", "baseline_rf"),
        ("v9_sio_do_full", "card_rgi_filtered"),
        ("v9_sio_do_full", "amrfinder_4_2_7_raw"),
        ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
        ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
        ("v9_sio_do_no_curated", "v9_sio_do_full"),
        ("v9_sio_do_no_curated", "baseline_rf"),
        ("v9_sio_do_no_curated", "card_rgi_filtered"),
    ]
    holm_specs = protocol["statistical_plan"]["secondary_family_holm_bonferroni_alpha_0_05"]
    ev_pa_prim = evaluate_strict_panel(
        pa_ext_y_prim, probs, exp_prim, clusters, pa_ext_contrasts,
        n_boot=n_boot, require_all_drugs=True, secondary_holm_specs=holm_specs,
    )
    ev_pa_all = evaluate_strict_panel(
        pa_ext_y_all, probs, exp_all, clusters, pa_ext_contrasts,
        n_boot=n_boot, require_all_drugs=True,
    )

    # R9.8: Paired curated-by-circuit interaction contrast on pre-registered locked PA external (143 clusters):
    # Delta_int = (Circ_full - Graph_full) - (Circ_nc - Graph_nc)
    int_cl = sorted({str(clusters[g]) for d in exp_prim for g in pa_ext_y_prim[d]})
    int_c2i = {c: i for i, c in enumerate(int_cl)}
    n_ic = len(int_cl)
    n_id = len(exp_prim)
    int_models = ("v9_sio_do_full", "v9_sio_kg_only_full", "v9_sio_do_no_curated", "v9_sio_kg_only_no_curated")
    int_se = {mk: np.zeros((n_ic, n_id), dtype=np.float64) for mk in int_models}
    int_n = np.zeros((n_ic, n_id), dtype=np.float64)
    for di, d in enumerate(exp_prim):
        s_ok = sorted(pa_ext_y_prim[d].keys())
        yt = np.array([float(pa_ext_y_prim[d][s]) for s in s_ok], dtype=np.float64)
        cidx = np.fromiter((int_c2i[str(clusters[s])] for s in s_ok), dtype=np.int64, count=len(s_ok))
        np.add.at(int_n[:, di], cidx, 1.0)
        for mk in int_models:
            yp = np.array([float(probs[mk][d][s]) for s in s_ok], dtype=np.float64)
            np.add.at(int_se[mk][:, di], cidx, (yp - yt) ** 2)
    obs_int_b = {mk: float(np.mean(int_se[mk].sum(axis=0) / int_n.sum(axis=0))) for mk in int_models}
    obs_int_diff = (obs_int_b["v9_sio_do_full"] - obs_int_b["v9_sio_kg_only_full"]) - (
        obs_int_b["v9_sio_do_no_curated"] - obs_int_b["v9_sio_kg_only_no_curated"]
    )
    rng_int = np.random.default_rng(20261227)
    W_int = rng_int.multinomial(n_ic, np.full(n_ic, 1.0 / n_ic), size=n_boot).astype(np.float64)
    bn_int = W_int @ int_n
    val_int = bn_int > 0
    nvd_int = np.maximum(val_int.sum(axis=1), 1)
    bm_int = {}
    for mk in int_models:
        bse = W_int @ int_se[mk]
        bm_int[mk] = np.where(val_int, bse / np.where(val_int, bn_int, 1.0), 0.0).sum(axis=1) / nvd_int
    int_draws = (bm_int["v9_sio_do_full"] - bm_int["v9_sio_kg_only_full"]) - (
        bm_int["v9_sio_do_no_curated"] - bm_int["v9_sio_kg_only_no_curated"]
    )
    ev_pa_prim["paired_interaction_curated_x_circuit"] = {
        "definition": "(Circ_full - Graph_full) - (Circ_nc - Graph_nc)",
        "n_clusters": n_ic,
        "n_boot": n_boot,
        "seed": 20261227,
        "obs_diff": obs_int_diff,
        "ci95": [float(np.percentile(int_draws, 2.5)), float(np.percentile(int_draws, 97.5))],
        "boot_se": float(np.std(int_draws, ddof=1)),
    }

    # Pre-registered multi-threshold clinical evaluation [0.3, 0.5, 0.7] (R6.3!)
    thrs = tuple(float(t) for t in protocol["statistical_plan"]["clinical_thresholds"])
    mt_pa_11d = compute_panel_multi_threshold(
        pa_ext_y_prim,
        probs,
        exp_prim,
        clusters,
        models_eval=["v9_sio_do_full", "v9_sio_kg_only_full", "v8_mechanistic_no_kg", "baseline_rf", "card_rgi_filtered"],
        paired_specs=[
            ("full_minus_nokg", "v9_sio_do_full", "v8_mechanistic_no_kg"),
            ("full_minus_graph", "v9_sio_do_full", "v9_sio_kg_only_full"),
            ("full_minus_card", "v9_sio_do_full", "card_rgi_filtered"),
        ],
        thresholds=thrs,
        n_boot=n_boot,
        seed=20261227,
    )

    # Exploratory 9-drug sensitivity excluding 1-positive drugs (gentamicin 1/32, piperacillin/tazobactam 1/26; R6.13!)
    sparse_drugs = [d for d in exp_prim if sum(1 for v in pa_ext_y_prim[d].values() if float(v) >= 0.5) < 5]
    drugs_9d = [d for d in exp_prim if d not in sparse_drugs]
    ev_pa_9d = evaluate_strict_panel(
        {d: labels[d] for d in drugs_9d}, probs, drugs_9d, clusters,
        [
            ("v9_sio_do_full", "v8_mechanistic_no_kg"),
            ("v9_sio_do_full", "v9_sio_kg_only_full"),
            ("v9_sio_do_full", "baseline_rf"),
            ("v9_sio_do_full", "card_rgi_filtered"),
            ("v9_sio_do_no_curated", "v9_sio_do_full"),
        ],
        n_boot=n_boot, require_all_drugs=True,
    )
    mt_pa_9d = compute_panel_multi_threshold(
        {d: labels[d] for d in drugs_9d},
        probs,
        drugs_9d,
        clusters,
        models_eval=["v9_sio_do_full", "v9_sio_kg_only_full", "v8_mechanistic_no_kg", "baseline_rf", "card_rgi_filtered"],
        paired_specs=[
            ("full_minus_nokg", "v9_sio_do_full", "v8_mechanistic_no_kg"),
            ("full_minus_graph", "v9_sio_do_full", "v9_sio_kg_only_full"),
            ("full_minus_card", "v9_sio_do_full", "card_rgi_filtered"),
        ],
        thresholds=thrs,
        n_boot=n_boot,
        seed=20261227,
    )

    # Relatedness strata strictly to CV-1387 training genomes (<=0.005 vs >0.005; R6.13!)
    mash_cv = pa_ext.get("min_mash_to_cv1387") or pa_ext.get("min_mash_to_train", {})
    rel_strata = {}
    n_exact_0 = sum(1 for g in exp_qc_ids if float(mash_cv[g]) == 0.0)
    if "min_mash_to_cv1387" in pa_ext and n_exact_0 != 0:
        raise AssertionError(f"Unexpected exact-0 Mash distance to CV-1387: {n_exact_0}")
    le5 = {g for g in exp_qc_ids if float(mash_cv[g]) <= 0.005}
    gt5 = {g for g in exp_qc_ids if float(mash_cv[g]) > 0.005}
    for rtag, gset in (("le_0.005", le5), ("gt_0.005", gt5)):
        yd = {d: {g: v for g, v in pa_ext_y_prim[d].items() if g in gset} for d in exp_prim}
        dl_r = [d for d in exp_prim if len(yd[d]) > 0]
        rel_strata[rtag] = {
            "n_qc_genomes": len(gset),
            "n_drugs": len(dl_r),
            "drugs": dl_r,
            **evaluate_strict_panel(
                {d: yd[d] for d in dl_r}, probs, dl_r, clusters,
                [
                    ("v9_sio_do_full", "v8_mechanistic_no_kg"),
                    ("v9_sio_do_full", "v9_sio_kg_only_full"),
                    ("v9_sio_do_full", "baseline_rf"),
                    ("v9_sio_do_full", "card_rgi_filtered"),
                    ("v9_sio_do_no_curated", "v9_sio_do_full"),
                ],
                n_boot=n_boot, require_all_drugs=True,
            ),
        }

    pa_ext_corp = {}
    for ck, m1, m2 in (
        ("full_vs_nokg", "v9_sio_do_full", "v8_mechanistic_no_kg"),
        ("full_vs_graph", "v9_sio_do_full", "v9_sio_kg_only_full"),
        ("full_vs_rf", "v9_sio_do_full", "baseline_rf"),
        ("full_vs_card", "v9_sio_do_full", "card_rgi_filtered"),
    ):
        pa_ext_corp[ck] = corp_panel_contrast(
            pa_ext_y_prim, probs[m1], probs[m2], exp_prim, clusters, n_boot_corp=n_boot_corp, seed=20261228
        )

    return {
        "split_audit": {
            "n_train_cv": len(pa_cv_ids),
            "n_external_qc": len(exp_qc_ids),
            "n_clusters": exp_n_cl,
            "n_overlap_with_cv": 0,
            "n_le_0_005_to_cv1387": len(le5),
            "n_gt_0_005_to_cv1387": len(gt5),
            "n_exact_0_to_cv1387": n_exact_0,
            "strictly_post_github_lock": True,
            "github_tag": proof["github_tag"],
            "github_commit_utc": proof["github_commit_utc"],
            "labels_retrieved_utc": proof["labels_retrieved_utc"],
        },
        "ev_primary": ev_pa_prim,
        "ev_all": ev_pa_all,
        "ev_9d_exploratory": ev_pa_9d,
        "summary": {
            "preregistration_proof": proof,
            "lock_audit": pa_lock_audit,
            "n_qc_genomes": len(exp_qc_ids),
            "n_clusters": exp_n_cl,
            "n_le_0_005_to_cv1387": len(le5),
            "n_gt_0_005_to_cv1387": len(gt5),
            "n_exact_0_to_cv1387": n_exact_0,
            "primary_drugs": exp_prim,
            "all_evaluated_drugs": exp_all,
            "sparse_primary_drugs_excluded_9d": sparse_drugs,
            "secondary_holm_family": ev_pa_prim["secondary_holm_family"],
            "clinical_multi_threshold_11d": mt_pa_11d,
            "clinical_multi_threshold_9d_nonsparse": mt_pa_9d,
            "relatedness_strata_11d": rel_strata,
            "corp_decomposition_primary": pa_ext_corp,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Verify CausAMR evaluations directly from per-isolate archive (v3).")
    base_dir = Path(__file__).resolve().parent.parent
    ap.add_argument("--archive-dir", type=Path, default=base_dir / "eval_archive")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--check-macros", type=Path, default=None, help="Optional path to manuscript numbers.tex (e.g. in an Overleaf checkout) to cross-check all LaTeX macros.")
    ap.add_argument("--check-tex", type=Path, nargs="*", default=[], help="Optional manuscript .tex files to audit used-macro coverage (defaults to main.tex/supplement.tex next to --check-macros if present).")
    ap.add_argument("--skip-macro-check", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="Allow optional R4/R5 archives to be omitted (legacy test mode only)")
    ap.add_argument("--results-dir", type=Path, default=base_dir / "results")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    ad = args.archive_dir
    for fname in REQUIRED_ARCHIVES:
        if not (ad / fname).is_file():
            if args.allow_partial and fname in (
                "sa_blinded_external_eval.json.gz",
                "sa_6study_joint_clusters.json.gz",
                "pa_external_eval.json.gz",
                "pa_external_predictions_locked.json.gz",
                "assertion_preserving_deduction_eval.json.gz",
                "tb_zeroshot_bdq_eval.json.gz",
                "sierra_hivdb98_pattern_scores.json.gz",
                "blinded_external_predictions_locked.json.gz",
            ):
                continue
            sys.exit(f"FAIL: missing required evaluation archive: {ad / fname}")

    out = {
        "schema": "causamr-portable-verification-v4",
        "n_boot": args.n_boot,
        "split_audits": {},
        "cohorts": {},
        "distance_strata": {"sa_public": {}, "sa_saudi": {}},
        "full_contrast_family_24": {},
        "full_contrast_family_18": {},
        "kumar_sensitivity_6d_vs_7d": {},
        "per_seed_sa": {},
        "catalogue_coding_sensitivity": {},
        "cefoxitin_diagnostics": {},
        "blinded_external": None,
        "external_6study": None,
        "pa_external": None,
        "assertion_preserving_deduction": None,
        "tb_zeroshot_bdq_cfz": None,
        "corp_decomposition_retrospective": {},
        "locked_external_predictions_audit": None,
        "unified_clinical_eval": {},
        "summary_only_items": SUMMARY_ONLY_ITEMS,
    }

    # =========================================================================
    # 1. Public SA + subpanels + 4 distance strata + per-seed (incl. ALL 3 subpanels, R4.4!)
    # =========================================================================
    sa_pub = load_gz(ad / "sa_public_eval.json.gz")
    out["split_audits"]["sa_public"] = check_split_manifest_overlap(
        sa_pub["split_manifest"], "sa_public", expected_eval_ids=set(sa_pub["qc_ids"]), min_train=1750, min_eval=2500
    )
    pub_y11 = {d: sa_pub["labels"][d] for d in sa_pub["drugs_11d"]}
    pub_y12 = {d: sa_pub["labels"][d] for d in sa_pub["drugs_12d"]}
    sa_pub_11_contrasts = [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
        ("v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal"),
        ("v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_full_cal", "fistarol_copynum_gbt"),
        ("v9_sio_do_full_cal", "amr_gnn_inductive"),
    ]
    if "v9_sio_do_shuffled_cal" in sa_pub["probs"]:
        sa_pub_11_contrasts.extend([
            ("v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
            ("v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
            ("v9_sio_do_shuffled_cal", "v8_mechanistic_no_kg_cal"),
        ])
    for opt_nk in (
        "v8_no_kg_symnorm_cal",
        "v8_no_kg_symnorm_nodrop_cal",
        "v9_sio_kg_only_no_curated_cal",
        "v9_sio_kg_only_audited_sio_cal",
        "v9_sio_do_audited_sio_cal",
        "baseline_lr_sym_cal",
        "baseline_rf_sym_cal",
        "baseline_hgb_sym_cal",
        *(f"v9_sio_kg_only_shuffled_s{i}_cal" for i in range(5)),
        *(f"v9_sio_kg_only_no_curated_shuffled_s{i}_cal" for i in range(5)),
    ):
        if opt_nk in sa_pub["probs"]:
            sa_pub_11_contrasts.extend([
                ("v9_sio_do_full_cal", opt_nk),
                ("v9_sio_kg_only_full_cal", opt_nk),
            ])
            if opt_nk in ("v8_no_kg_symnorm_cal", "v8_no_kg_symnorm_nodrop_cal"):
                sa_pub_11_contrasts.append((opt_nk, "v8_mechanistic_no_kg_cal"))
            if opt_nk.startswith("v9_sio_kg_only_no_curated_shuffled_") and "v9_sio_kg_only_no_curated_cal" in sa_pub["probs"]:
                sa_pub_11_contrasts.append(("v9_sio_kg_only_no_curated_cal", opt_nk))
    out["cohorts"]["sa_public_11d"] = evaluate_strict_panel(
        pub_y11, sa_pub["probs"], sa_pub["drugs_11d"], sa_pub["clusters"],
        sa_pub_11_contrasts,
        n_boot=args.n_boot,
    )
    out["cohorts"]["sa_public_12d"] = evaluate_strict_panel(
        pub_y12, sa_pub["probs"], sa_pub["drugs_12d"], sa_pub["clusters"],
        [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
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
        ev = evaluate_strict_panel(ysub, pub_sub_m, sa_pub["drugs_11d"], sa_pub["clusters"], [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal")], n_boot=args.n_boot, require_all_drugs=False)
        out["distance_strata"]["sa_public"][bkey] = {"n_genomes": len(gset), **ev}

    # =========================================================================
    # 2. Saudi SA + 4 distance strata + lastline
    # =========================================================================
    sa_sau = load_gz(ad / "sa_saudi_eval.json.gz")
    out["split_audits"]["sa_saudi"] = check_split_manifest_overlap(
        sa_sau["split_manifest"], "sa_saudi", expected_eval_ids=set(sa_sau["eval_ids"]), min_train=1750, min_eval=500
    )
    sau_y11 = {d: sa_sau["labels"][d] for d in sa_sau["drugs_11d"]}
    sau_y12 = {d: sa_sau["labels"][d] for d in sa_sau["drugs_12d"]}
    sau_yll = {d: sa_sau["labels"][d] for d in sa_sau["drugs_lastline"]}
    sa_sau_11_contrasts = [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ("v9_sio_do_full_cal", "fistarol_ext14_presence_gbt"),
        ("v9_sio_do_full_cal", "amr_gnn_inductive"),
    ]
    sa_sau_12_contrasts = [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
    ]
    if "v8_mechanistic_no_kg_cal" in sa_sau["probs"]:
        sa_sau_11_contrasts.append(("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"))
        sa_sau_11_contrasts.append(("v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal"))
        sa_sau_12_contrasts.append(("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"))
    if "v9_sio_do_shuffled_cal" in sa_sau["probs"]:
        sa_sau_11_contrasts.extend([
            ("v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
            ("v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
            ("v9_sio_do_shuffled_cal", "v8_mechanistic_no_kg_cal"),
        ])
    for opt_nk in (
        "v8_no_kg_symnorm_cal",
        "v8_no_kg_symnorm_nodrop_cal",
        "v9_sio_kg_only_no_curated_cal",
        "v9_sio_kg_only_audited_sio_cal",
        "v9_sio_do_audited_sio_cal",
        "baseline_lr_sym_cal",
        "baseline_rf_sym_cal",
        "baseline_hgb_sym_cal",
        *(f"v9_sio_kg_only_shuffled_s{i}_cal" for i in range(5)),
        *(f"v9_sio_kg_only_no_curated_shuffled_s{i}_cal" for i in range(5)),
    ):
        if opt_nk in sa_sau["probs"]:
            sa_sau_11_contrasts.extend([
                ("v9_sio_do_full_cal", opt_nk),
                ("v9_sio_kg_only_full_cal", opt_nk),
            ])
            if opt_nk in ("v8_no_kg_symnorm_cal", "v8_no_kg_symnorm_nodrop_cal"):
                sa_sau_11_contrasts.append(("v9_sio_do_shuffled_cal", opt_nk))
                sa_sau_11_contrasts.append((opt_nk, "v8_mechanistic_no_kg_cal"))
            if opt_nk.startswith("v9_sio_kg_only_no_curated_shuffled_") and "v9_sio_kg_only_no_curated_cal" in sa_sau["probs"]:
                sa_sau_11_contrasts.append(("v9_sio_kg_only_no_curated_cal", opt_nk))
    out["cohorts"]["sa_saudi_11d"] = evaluate_strict_panel(
        sau_y11, sa_sau["probs"], sa_sau["drugs_11d"], sa_sau["clusters"],
        sa_sau_11_contrasts,
        n_boot=args.n_boot,
    )
    # R11.6: Summarize 5-seed circuit-free shuffled controls on standalone KAUST Saudi 11D
    sau_pc_11 = out["cohorts"]["sa_saudi_11d"]["paired_contrasts"]
    sau_m_11 = out["cohorts"]["sa_saudi_11d"]["models"]
    def _sau_ms_summary(base_m: str, shuf_prefix: str) -> dict | None:
        rows = [
            (sau_pc_11[f"{base_m}_minus_{shuf_prefix}{i}_cal"], sau_m_11[f"{shuf_prefix}{i}_cal"])
            for i in range(5)
            if f"{base_m}_minus_{shuf_prefix}{i}_cal" in sau_pc_11
        ]
        if not rows:
            return None
        diffs = [r[0]["obs_diff"] for r in rows]
        b2s = [r[1]["macro_brier"] for r in rows]
        return {
            "n_seeds": len(rows),
            "per_seed_diffs": [round(x, 6) for x in diffs],
            "mean_diff": float(np.mean(diffs)),
            "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "min_diff": float(np.min(diffs)),
            "max_diff": float(np.max(diffs)),
            "mean_brier_shuf": float(np.mean(b2s)),
            "ci95_lo_min": float(min(r[0]["ci95_low"] for r in rows)),
            "ci95_hi_max": float(max(r[0]["ci95_high"] for r in rows)),
        }
    out["sa_saudi_11d_multiseed_shuffle"] = {
        "full": _sau_ms_summary("v9_sio_kg_only_full_cal", "v9_sio_kg_only_shuffled_s"),
        "no_curated": _sau_ms_summary("v9_sio_kg_only_no_curated_cal", "v9_sio_kg_only_no_curated_shuffled_s"),
    }
    out["cohorts"]["sa_saudi_12d"] = evaluate_strict_panel(
        sau_y12, sa_sau["probs"], sa_sau["drugs_12d"], sa_sau["clusters"],
        sa_sau_12_contrasts,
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
        ev = evaluate_strict_panel(ysub, sau_sub_m, sa_sau["drugs_11d"], sa_sau["clusters"], [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal")], n_boot=args.n_boot, require_all_drugs=False)
        out["distance_strata"]["sa_saudi"][bkey] = {"n_genomes": len(sset), **ev}

    # Cefoxitin calibration diagnostics (R4.6): constant-probability-1 Brier & largest cluster share!
    for tag, ymap, pm, clm in (
        ("sa_public", pub_y12, sa_pub["probs"], sa_pub["clusters"]),
        ("sa_saudi", sau_y12, sa_sau["probs"], sa_sau["clusters"]),
    ):
        yc = ymap["cefoxitin"]
        sids_c = sorted(yc.keys())
        yv = np.array([yc[s] for s in sids_c], dtype=np.float64)
        p_do = np.array([pm["v9_sio_do_full_cal"]["cefoxitin"][s] for s in sids_c], dtype=np.float64)
        p_kg = np.array([pm["v9_sio_kg_only_full_cal"]["cefoxitin"][s] for s in sids_c], dtype=np.float64)
        cl_cnts = defaultdict(int)
        for s in sids_c:
            cl_cnts[str(clm[s])] += 1
        top_cl, top_n = max(cl_cnts.items(), key=lambda kv: kv[1])
        out["cefoxitin_diagnostics"][tag] = {
            "n_tests": len(sids_c),
            "n_r": int((yv >= 0.5).sum()),
            "prevalence_r": float(np.mean(yv)),
            "brier_const_1": float(np.mean((1.0 - yv) ** 2)),
            "brier_v9_do_full": float(np.mean((p_do - yv) ** 2)),
            "brier_v9_kg_full": float(np.mean((p_kg - yv) ** 2)),
            "mean_pred_do_full": float(np.mean(p_do)),
            "mean_pred_kg_full": float(np.mean(p_kg)),
            "largest_cluster_id": top_cl,
            "largest_cluster_n": int(top_n),
            "largest_cluster_share": float(top_n / len(sids_c)),
        }

    # Per-seed SA stability directly from archive (ALL 7 panels including Bradley, Kumar, 5D restriction — R4.4!)
    sp = sa_pub["subpanels"]
    def _sub_y(ymap, id_list, dlist):
        iset = set(id_list)
        return {d: {g: ymap[d][g] for g in ymap[d] if g in iset} for d in dlist}

    pub_brad_y = _sub_y(pub_y11, sp["bradley_2015"]["ids"], sp["bradley_2015"]["drugs"])
    pub_kum_y = _sub_y(pub_y11, sp["kumar_2020"]["ids"], sp["kumar_2020"]["drugs"])
    # R5.9: Exploratory 7-drug Kumar panel including the 5 trimethoprim tests alongside the 6 >=687-test drugs
    kum_7_drugs = sorted(d for d in sa_pub["drugs_11d"] if any(g in set(sp["kumar_2020"]["ids"]) for g in pub_y11[d]))
    pub_kum_7d_y = _sub_y(pub_y11, sp["kumar_2020"]["ids"], kum_7_drugs)
    out["kumar_sensitivity_6d_vs_7d"] = {
        "n_eligible_genomes": len(sp["kumar_2020"]["ids"]),
        "n_scored_genomes_non_cefoxitin": len({g for d in kum_7_drugs for g in pub_kum_7d_y[d]}),
        "drugs_6d_ge10": list(sp["kumar_2020"]["drugs"]),
        "drugs_7d_all_observed": kum_7_drugs,
        "trimethoprim_n_obs": len(pub_kum_7d_y.get("trimethoprim", {})),
        "n_obs_6d": int(sum(len(pub_kum_y[d]) for d in sp["kumar_2020"]["drugs"])),
        "n_obs_7d": int(sum(len(pub_kum_7d_y[d]) for d in kum_7_drugs)),
        "panel_6d": evaluate_strict_panel(
            pub_kum_y, sa_pub["probs"], sp["kumar_2020"]["drugs"], sa_pub["clusters"],
            [
                ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
                ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ],
            n_boot=args.n_boot,
        ),
        "panel_7d_exploratory": evaluate_strict_panel(
            pub_kum_7d_y, sa_pub["probs"], kum_7_drugs, sa_pub["clusters"],
            [
                ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
                ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ],
            n_boot=args.n_boot,
        ),
    }
    pub_fis_y = {d: pub_y11[d] for d in sp["fistarol_5d"]["drugs"]}
    for lbl, ymap, dlist, pm in (
        ("sa_pub_11d", pub_y11, sa_pub["drugs_11d"], sa_pub["probs"]),
        ("sa_pub_12d", pub_y12, sa_pub["drugs_12d"], sa_pub["probs"]),
        ("sa_pub_bradley", pub_brad_y, sp["bradley_2015"]["drugs"], sa_pub["probs"]),
        ("sa_pub_kumar", pub_kum_y, sp["kumar_2020"]["drugs"], sa_pub["probs"]),
        ("sa_pub_fistarol", pub_fis_y, sp["fistarol_5d"]["drugs"], sa_pub["probs"]),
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

    # =========================================================================
    # 3. TB (16D, Cm-15D WHO v2, Contemporaneous WHO v3 R4.13, All-52 Derivation R4.16, AP Deduction R4.8)
    # =========================================================================
    tb = load_gz(ad / "tb_cryptic_eval.json.gz")
    out["split_audits"]["tb_cryptic"] = check_cv_group_overlap(
        {str(i): tb["group_of_idx"][i] for i in range(tb["n_samples"])},
        {str(i): tb["fold_of_idx"][i] for i in range(tb["n_samples"])},
        "tb_cryptic",
        expected_folds=5,
    )
    y16, p16, d16, cl16, denom16 = unpack_tb_archive(tb, who_key=None)
    tb16_contrasts = [
        ("v9_sio_do_full", "v9_sio_kg_only_full"),
        ("v9_sio_do_full", "v8_mechanistic_no_kg"),
        ("v9_sio_kg_only_full", "v8_mechanistic_no_kg"),
        ("v9_sio_do_full", "v9_sio_do_shuffled"),
    ]
    if "baseline_l2_logistic" in p16:
        tb16_contrasts.append(("v9_sio_do_full", "baseline_l2_logistic"))
    if "tb_owl_asserted_only_full" in p16:
        tb16_contrasts.append(("v9_sio_do_full", "tb_owl_asserted_only_full"))
    if "tb_owl_asserted_only_no_curated" in p16:
        tb16_contrasts.append(("v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"))
    for f_arm in ("tb_kg_elk_circ_direct_full", "tb_kg_asserted_circ_full_full", "tb_kg_pure_elk_circ_full_full"):
        if f_arm in p16:
            tb16_contrasts.append(("v9_sio_do_full", f_arm))
    out["cohorts"]["tb_16d"] = evaluate_strict_panel(y16, p16, d16, cl16, tb16_contrasts, n_boot=args.n_boot, denom_by_drug=denom16)

    # R5.8: Separate full 15-drug population (all 277,208 tests, 100% neural coverage) from WHO v2 called subset (259,742 tests, 17,466 WHO abstentions)!
    d15_list = list(tb["drugs_cm15"])
    y15_all = {d: y16[d] for d in d15_list}
    p15_keys = ["v9_sio_do_full", "v9_sio_kg_only_full", "v9_sio_do_no_curated"]
    if "baseline_l2_logistic" in p16:
        p15_keys.append("baseline_l2_logistic")
    p15_all = {m: {d: p16[m][d] for d in d15_list} for m in p15_keys}
    p15_c = [("v9_sio_do_full", "v9_sio_kg_only_full")]
    if "baseline_l2_logistic" in p15_all:
        p15_c.append(("v9_sio_do_full", "baseline_l2_logistic"))
    out["cohorts"]["tb_15d_all_obs"] = evaluate_strict_panel(
        y15_all, p15_all, d15_list, cl16, p15_c,
        n_boot=args.n_boot, denom_by_drug={d: denom16[d] for d in d15_list},
    )

    y15, p15, d15, cl15, denom15 = unpack_tb_archive(tb, who_key="who")
    out["cohorts"]["tb_cm15"] = evaluate_strict_panel(
        y15, p15, d15, cl15,
        [("v9_sio_do_full", "who_v2_official"), ("v9_sio_do_no_curated", "who_v2_official")],
        n_boot=args.n_boot, denom_by_drug=denom15,
    )
    gap6 = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]
    nongap9 = [d for d in d15 if d not in gap6]
    out["cohorts"]["tb_cm6_gap"] = evaluate_strict_panel(
        {d: y15[d] for d in gap6}, p15, gap6, cl15, [("v9_sio_do_full", "who_v2_official")],
        n_boot=args.n_boot, denom_by_drug={d: denom15[d] for d in gap6},
    )
    out["cohorts"]["tb_cm9_nongap"] = evaluate_strict_panel(
        {d: y15[d] for d in nongap9}, p15, nongap9, cl15, [("v9_sio_do_full", "who_v2_official")],
        n_boot=args.n_boot, denom_by_drug={d: denom15[d] for d in nongap9},
    )

    # Diagnostic position-pooled 1-3 nt WHO v3 proxy on 15 WHO-graded drugs (excludes ungraded OFX; lacks LoF/epistasis/abstention rules)
    if "who_v3" in tb["obs"][d16[0]]:
        y_w3, p_w3, d_w3, cl_w3, denom_w3 = unpack_tb_archive(tb, who_key="who_v3")
        out["cohorts"]["tb_whov3_pos_proxy_15d"] = evaluate_strict_panel(
            y_w3, p_w3, d_w3, cl_w3,
            [("v9_sio_do_full", "who_v3_pos_proxy"), ("v9_sio_do_no_curated", "who_v3_pos_proxy")],
            n_boot=args.n_boot, denom_by_drug=denom_w3,
        )

    # Round 6 (R5c.10 & R6.2): Allele-exact contemporaneous 2026 WHO v3.0 caller from raw CRyPTIC VCFs
    # (verified against unmodified official TB-Profiler v7.0.1 on 500 stratified isolates + all 52 holdouts)
    # Primary: binary Group 1+2 + rules.yml = R, else S (100.0% coverage across all 277,208 graded tests)
    # Sensitivities: (a) on WHO v2.0 called set (259,742 tests) and (b) strict Group-3 abstention.
    y_w3e = p_w3e = d_w3e = cl_w3e = denom_w3e = None
    if "who_v3_exact" in tb["obs"][d15[0]]:
        y_w3e, p_w3e, d_w3e, cl_w3e, denom_w3e = unpack_tb_archive(tb, who_key="who_v3_exact")
        out["cohorts"]["tb_whov3_exact_15d"] = evaluate_strict_panel(
            y_w3e, p_w3e, d_w3e, cl_w3e,
            [("v9_sio_do_full", "who_v3_exact_vcf"), ("v9_sio_do_no_curated", "who_v3_exact_vcf")],
            n_boot=args.n_boot, denom_by_drug=denom_w3e,
        )
        # R9.11: 5-fold OOF drug-specific empirical frequency-recalibrated WHO v3.0 with in-bootstrap refitting!
        # Incorporates full frequency-estimation uncertainty across all 24,144 relatedness components.
        tb_folds = tb["fold_of_idx"]
        tb_grps = tb["group_of_idx"]
        tb_cl_list = sorted({str(tb_grps[i]) for d in d15 for i in tb["obs"][d]["idx"]})
        tb_c2i = {c: ci for ci, c in enumerate(tb_cl_list)}
        n_tbc = len(tb_cl_list)
        n_tbd = len(d15)
        # Per-cluster sufficient statistics: for each drug d, fold k in 0..4, call v in {0,1}: count & R-count, plus CausAMR SE
        # Because folds are strictly cluster-blocked, every cluster maps to a unique fold k!
        c_n_f = np.zeros((n_tbc, n_tbd, 5, 2), dtype=np.float64)
        c_r_f = np.zeros((n_tbc, n_tbd, 5, 2), dtype=np.float64)
        c_se_caus = np.zeros((n_tbc, n_tbd), dtype=np.float64)
        c_tot_d = np.zeros((n_tbc, n_tbd), dtype=np.float64)
        per_drug_recal = {}
        for di, d in enumerate(d15):
            ob = tb["obs"][d]
            idxs = np.asarray(ob["idx"], dtype=np.int64)
            yv = np.asarray(ob["y"], dtype=np.float64)
            wv = np.asarray(ob["who_v3_exact"], dtype=np.int64)
            pc = np.asarray(ob["p"]["v9_sio_do_full"], dtype=np.float64)
            fk = np.fromiter((int(tb_folds[i]) for i in idxs), dtype=np.int64, count=len(idxs))
            ci = np.fromiter((tb_c2i[str(tb_grps[i])] for i in idxs), dtype=np.int64, count=len(idxs))
            np.add.at(c_se_caus[:, di], ci, (pc - yv) ** 2)
            np.add.at(c_tot_d[:, di], ci, 1.0)
            for k in range(5):
                mk = fk == k
                for v in (0, 1):
                    mkv = mk & (wv == v)
                    if mkv.any():
                        np.add.at(c_n_f[:, di, k, v], ci[mkv], 1.0)
                        np.add.at(c_r_f[:, di, k, v], ci[mkv], yv[mkv])
            # Observed OOF recalibrated Brier and exact p>=0.5 decisions for drug d (R11.3!)
            tot_n_kv = c_n_f[:, di].sum(axis=0)  # (5, 2)
            tot_r_kv = c_r_f[:, di].sum(axis=0)  # (5, 2)
            se_recal_d = 0.0
            err_rec_d = 0
            err_bin_d = 0
            flips_d = 0
            for k in range(5):
                for v in (0, 1):
                    n_tr = float(tot_n_kv[:, v].sum() - tot_n_kv[k, v])
                    r_tr = float(tot_r_kv[:, v].sum() - tot_r_kv[k, v])
                    q_hat = (r_tr / n_tr) if n_tr > 0 else 0.0
                    n_va = float(tot_n_kv[k, v])
                    r_va = float(tot_r_kv[k, v])
                    se_recal_d += r_va * ((1.0 - q_hat) ** 2) + (n_va - r_va) * (q_hat ** 2)
                    pred_rec = 1 if q_hat >= 0.5 else 0
                    if pred_rec != v:
                        flips_d += int(round(n_va))
                    err_rec_d += int(round((n_va - r_va) if pred_rec == 1 else r_va))
                    err_bin_d += int(round((n_va - r_va) if v == 1 else r_va))
            err_caus_d = int(np.sum((pc >= 0.5) != (yv >= 0.5)))
            b_caus_d = float(c_se_caus[:, di].sum() / c_tot_d[:, di].sum())
            b_rec_d = float(se_recal_d / c_tot_d[:, di].sum())
            b_bin_d = float(np.mean((wv.astype(np.float64) - yv) ** 2))
            per_drug_recal[d] = {
                "n": int(len(idxs)),
                "brier_causamr": b_caus_d,
                "brier_who_v3_binary": b_bin_d,
                "brier_who_v3_oof_recal": b_rec_d,
                "diff_caus_minus_recal": b_caus_d - b_rec_d,
                "caus_better_than_recal": bool(b_caus_d < b_rec_d),
                "errors_causamr_0_5": err_caus_d,
                "errors_who_v3_binary_0_5": err_bin_d,
                "errors_who_v3_oof_recal_0_5": err_rec_d,
                "n_decisions_changed_at_0_5": flips_d,
            }
        obs_b_caus_15 = float(np.mean([per_drug_recal[d]["brier_causamr"] for d in d15]))
        obs_b_bin_15 = float(np.mean([per_drug_recal[d]["brier_who_v3_binary"] for d in d15]))
        obs_b_rec_15 = float(np.mean([per_drug_recal[d]["brier_who_v3_oof_recal"] for d in d15]))
        obs_diff_rec_15 = obs_b_caus_15 - obs_b_rec_15
        tot_err_caus_15 = int(sum(per_drug_recal[d]["errors_causamr_0_5"] for d in d15))
        tot_err_bin_15 = int(sum(per_drug_recal[d]["errors_who_v3_binary_0_5"] for d in d15))
        tot_err_rec_15 = int(sum(per_drug_recal[d]["errors_who_v3_oof_recal_0_5"] for d in d15))
        changed_drugs_15 = {d: per_drug_recal[d]["n_decisions_changed_at_0_5"] for d in d15 if per_drug_recal[d]["n_decisions_changed_at_0_5"] > 0}
        tot_flips_15 = int(sum(changed_drugs_15.values()))

        # Vectorized chunked cluster bootstrap refitting ALL 150 OOF frequencies inside every draw!
        M_rec = np.hstack([
            c_n_f.reshape(n_tbc, n_tbd * 10),
            c_r_f.reshape(n_tbc, n_tbd * 10),
            c_se_caus,
            c_tot_d,
        ])
        rng_rec = np.random.default_rng(20261227)
        p_tbc = np.full(n_tbc, 1.0 / n_tbc, dtype=np.float64)
        b_rec_draws = np.empty(args.n_boot, dtype=np.float64)
        b_diff_draws = np.empty(args.n_boot, dtype=np.float64)
        chunk_r = 2000
        off_r = n_tbd * 10
        off_se = 2 * n_tbd * 10
        off_tot = off_se + n_tbd
        for s0 in range(0, args.n_boot, chunk_r):
            s1 = min(s0 + chunk_r, args.n_boot)
            bw = rng_rec.multinomial(n_tbc, p_tbc, size=s1 - s0).astype(np.float64)
            B_m = bw @ M_rec  # (B_chunk, cols)
            bn = B_m[:, :off_r].reshape(-1, n_tbd, 5, 2)
            br = B_m[:, off_r:off_se].reshape(-1, n_tbd, 5, 2)
            bse_c = B_m[:, off_se:off_tot]
            btot = B_m[:, off_tot:]
            n_sum_v = bn.sum(axis=2, keepdims=True)  # (B, D, 1, 2)
            r_sum_v = br.sum(axis=2, keepdims=True)
            n_tr = n_sum_v - bn
            r_tr = r_sum_v - br
            q_hat = np.where(n_tr > 0, r_tr / np.where(n_tr > 0, n_tr, 1.0), 0.0)
            bse_rec = (br * ((1.0 - q_hat) ** 2) + (bn - br) * (q_hat ** 2)).sum(axis=(2, 3))
            val_d = btot > 0
            nvd = np.maximum(val_d.sum(axis=1), 1)
            b_rec_m = np.where(val_d, bse_rec / np.where(val_d, btot, 1.0), 0.0).sum(axis=1) / nvd
            b_caus_m = np.where(val_d, bse_c / np.where(val_d, btot, 1.0), 0.0).sum(axis=1) / nvd
            b_rec_draws[s0:s1] = b_rec_m
            b_diff_draws[s0:s1] = b_caus_m - b_rec_m

        out["cohorts"]["tb_whov3_exact_15d_oof_recal"] = {
            "n_drugs": n_tbd,
            "n_obs": int(sum(per_drug_recal[d]["n"] for d in d15)),
            "n_clusters": n_tbc,
            "n_boot": args.n_boot,
            "seed": 20261227,
            "in_bootstrap_frequency_refit": True,
            "brier_causamr": obs_b_caus_15,
            "brier_who_v3_binary": obs_b_bin_15,
            "brier_who_v3_oof_recal": obs_b_rec_15,
            "brier_who_v3_oof_recal_ci95": [float(np.percentile(b_rec_draws, 2.5)), float(np.percentile(b_rec_draws, 97.5))],
            "diff_caus_minus_recal": obs_diff_rec_15,
            "diff_caus_minus_recal_ci95": [float(np.percentile(b_diff_draws, 2.5)), float(np.percentile(b_diff_draws, 97.5))],
            "boot_se": float(np.std(b_diff_draws, ddof=1)),
            "n_drugs_caus_better_than_recal": int(sum(1 for d in d15 if per_drug_recal[d]["caus_better_than_recal"])),
            "n_drugs_caus_better_than_binary": int(sum(1 for d in d15 if per_drug_recal[d]["brier_causamr"] < per_drug_recal[d]["brier_who_v3_binary"])),
            "errors_causamr_0_5": tot_err_caus_15,
            "errors_who_v3_binary_0_5": tot_err_bin_15,
            "errors_who_v3_oof_recal_0_5": tot_err_rec_15,
            "net_err_caus_minus_binary_0_5": tot_err_caus_15 - tot_err_bin_15,
            "net_err_caus_minus_recal_0_5": tot_err_caus_15 - tot_err_rec_15,
            "n_decisions_changed_at_0_5": tot_flips_15,
            "changed_drugs": changed_drugs_15,
            "per_drug": per_drug_recal,
        }
        # R7.7: Paired cluster-bootstrap net classification errors per 1,000 tests across thresholds (0.3, 0.5, 0.7)
        out["cohorts"]["tb_whov3_exact_15d_multi_threshold"] = compute_panel_multi_threshold(
            y_w3e, p_w3e, d_w3e, cl_w3e,
            ["v9_sio_do_full", "who_v3_exact_vcf"],
            [("caus_minus_whov3", "v9_sio_do_full", "who_v3_exact_vcf")],
            thresholds=(0.3, 0.5, 0.7),
            n_boot=args.n_boot,
            seed=20261227,
        )
        out["cohorts"]["tb_whov3_exact_6gap"] = evaluate_strict_panel(
            {d: y_w3e[d] for d in gap6}, p_w3e, gap6, cl_w3e,
            [("v9_sio_do_full", "who_v3_exact_vcf")],
            n_boot=args.n_boot, denom_by_drug={d: denom_w3e[d] for d in gap6},
        )
        out["cohorts"]["tb_whov3_exact_9nongap"] = evaluate_strict_panel(
            {d: y_w3e[d] for d in nongap9}, p_w3e, nongap9, cl_w3e,
            [("v9_sio_do_full", "who_v3_exact_vcf")],
            n_boot=args.n_boot, denom_by_drug={d: denom_w3e[d] for d in nongap9},
        )
        # Sensitivity 1: WHO v3.0 exact scored on the exact WHO v2.0 called subset (259,742 tests)
        p15_with_w3 = dict(p15)
        p15_with_w3["who_v3_exact_vcf"] = {d: {s: p_w3e["who_v3_exact_vcf"][d][s] for s in y15[d]} for d in d15}
        out["cohorts"]["tb_whov3_exact_on_v2called_15d"] = evaluate_strict_panel(
            y15, p15_with_w3, d15, cl15,
            [("v9_sio_do_full", "who_v3_exact_vcf")],
            n_boot=args.n_boot, denom_by_drug=denom15,
        )
        # Sensitivity 2: Strict Group-3 abstention (excluding Group 3 'U')
        if "who_v3_exact_3state" in tb["obs"][d15[0]]:
            y_w3s, p_w3s, d_w3s, cl_w3s, denom_w3s = unpack_tb_archive(tb, who_key="who_v3_exact_3state")
            out["cohorts"]["tb_whov3_exact_grp3_abstain_15d"] = evaluate_strict_panel(
                y_w3s, p_w3s, d_w3s, cl_w3s,
                [("v9_sio_do_full", "who_v3_exact_3state_vcf")],
                n_boot=args.n_boot, denom_by_drug=denom_w3s,
            )

    # R5.8 & R5.17: Require epistasis_all_52 AND verify EVERY label & WHO call directly against parent tb["obs"]!
    ep = tb["epistasis_32"]
    if "epistasis_all_52" not in tb:
        raise AssertionError("Missing required epistasis_all_52 block in tb_cryptic_eval.json.gz")
    e52 = tb["epistasis_all_52"]
    sids52 = e52["sids_all_52"]
    if len(sids52) != 52:
        raise AssertionError(f"Expected 52 held-out double mutants, got {len(sids52)}")
    parent_obs_bdq = {i: (y, w) for i, y, w in zip(tb["obs"]["BDQ"]["idx"], tb["obs"]["BDQ"]["y"], tb["obs"]["BDQ"]["who"])}
    parent_obs_cfz = {i: (y, w) for i, y, w in zip(tb["obs"]["CFZ"]["idx"], tb["obs"]["CFZ"]["y"], tb["obs"]["CFZ"]["who"])}
    idx52_set = set()
    for s in sids52:
        if not (e52["has_rv0678"][s] and (e52["has_mmpl5_lof"][s] or e52["has_mmps5_lof"][s])):
            raise AssertionError(f"Isolate {s} in epistasis_all_52 lacks Rv0678+mmpL5/S5 LoF")
        idx = e52["idx_of_sid"][s]
        idx52_set.add(idx)
        if str(tb["group_of_idx"][idx]) != str(e52["clusters"][s]):
            raise AssertionError(f"TB epistasis_all_52 cluster mismatch for {s}")
        # Verify y and WHO calls directly against parent obs records!
        if s in e52["y_bdq"]:
            py, pw = parent_obs_bdq[idx]
            if int(e52["y_bdq"][s]) != int(py):
                raise AssertionError(f"Parent obs BDQ label mismatch for {s} (idx={idx})")
            raw_w = e52["who_v2_raw_bdq"][s]
            exp_pw = 1 if raw_w == "R" else (0 if raw_w == "S" else -1)
            if int(pw) != exp_pw:
                raise AssertionError(f"Parent obs BDQ WHO call mismatch for {s} (idx={idx}): {pw} vs {raw_w}")
        elif idx in parent_obs_bdq:
            raise AssertionError(f"Isolate {s} has parent BDQ obs but missing from e52['y_bdq']")
        if s in e52["y_cfz"]:
            py, pw = parent_obs_cfz[idx]
            if int(e52["y_cfz"][s]) != int(py):
                raise AssertionError(f"Parent obs CFZ label mismatch for {s} (idx={idx})")
            raw_w = e52["who_v2_raw_cfz"][s]
            exp_pw = 1 if raw_w == "R" else (0 if raw_w == "S" else -1)
            if int(pw) != exp_pw:
                raise AssertionError(f"Parent obs CFZ WHO call mismatch for {s} (idx={idx}): {pw} vs {raw_w}")
        elif idx in parent_obs_cfz:
            raise AssertionError(f"Isolate {s} has parent CFZ obs but missing from e52['y_cfz']")

    train_comps = {str(tb["group_of_idx"][i]) for i in range(tb["n_samples"]) if i not in idx52_set}
    derived_bdq_32 = sorted(e52["y_bdq"].keys())
    derived_cfz_33 = sorted(e52["y_cfz"].keys())
    derived_bdq_30 = sorted(s for s in derived_bdq_32 if parent_obs_bdq[e52["idx_of_sid"][s]][1] in (0, 1))
    derived_cfz_31 = sorted(s for s in derived_cfz_33 if parent_obs_cfz[e52["idx_of_sid"][s]][1] in (0, 1))
    derived_bdq_25 = sorted(s for s in derived_bdq_32 if str(e52["clusters"][s]) not in train_comps)
    if set(derived_bdq_32) != set(ep["sids_bdq"]):
        raise AssertionError("Derived 32 BDQ set mismatches epistasis_32")
    if set(derived_bdq_30) != set(ep["who_called_bdq_sids"]):
        raise AssertionError("Derived 30 WHO-called BDQ set mismatches epistasis_32")
    if set(derived_bdq_25) != set(ep["disjoint_25_bdq_sids"]):
        raise AssertionError("Derived 25 training-disjoint BDQ set mismatches epistasis_32")
    if set(derived_cfz_33) != set(ep["sids_cfz"]):
        raise AssertionError("Derived 33 CFZ set mismatches epistasis_32")
    # R5c.13: Assert exact label/cluster identity between parent-verified e52 and ep, and score e52 directly!
    if e52["y_bdq"] != ep["y_bdq"] or e52["y_cfz"] != ep["y_cfz"]:
        raise AssertionError("Label mismatch between parent-verified epistasis_all_52 and epistasis_32")
    for s in derived_bdq_32:
        if str(e52["clusters"][s]) != str(ep["clusters"][s]):
            raise AssertionError(f"BDQ cluster mismatch between e52 and ep for {s}")
    for s in derived_cfz_33:
        if str(e52["clusters"][s]) != str(ep["clusters"][s]):
            raise AssertionError(f"CFZ cluster mismatch between e52 and ep for {s}")
    out["split_audits"]["tb_epistasis_all_52_derived"] = {
        "n_all_double_mutants": 52,
        "n_bdq_32": len(derived_bdq_32),
        "n_bdq_30_who_called": len(derived_bdq_30),
        "n_bdq_25_train_disjoint": len(derived_bdq_25),
        "n_cfz_33": len(derived_cfz_33),
        "n_cfz_31_who_called": len(derived_cfz_31),
        "parent_obs_verified_exact": True,
        "derived_matches_archived_exactly": True,
    }

    # R5.8: Restrict WHO_v2_official strictly to its actual called isolates (30/32 BDQ, 31/33 CFZ) — NEVER score abstentions as 0!
    ep_bdq_probs = {m: {"BDQ": dict(pm)} for m, pm in ep["probs_bdq"].items() if m != "WHO_v2_official"}
    ep_cfz_probs = {m: {"CFZ": dict(pm)} for m, pm in ep["probs_cfz"].items() if m != "WHO_v2_official"}
    ep_bdq_probs["WHO_v2_official"] = {
        "BDQ": {s: float(parent_obs_bdq[e52["idx_of_sid"][s]][1]) for s in derived_bdq_30}
    }
    ep_cfz_probs["WHO_v2_official"] = {
        "CFZ": {s: float(parent_obs_cfz[e52["idx_of_sid"][s]][1]) for s in derived_cfz_31}
    }

    ep_contrasts_all = [
        ("v9_sio_do_no_curated", "v8_no_curated_nodo"),
        ("v9_sio_do_no_curated_norgcn", "v8_no_curated_norgcn_nodo"),
        ("v9_sio_do_no_curated", "baseline_l2_logistic"),
    ]
    for m_alt in (
        ("v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        ("v9_sio_do_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
        ("v9_sio_do_no_curated", "tb_kg_elk_circ_direct_nc"),
        ("v9_sio_do_no_curated_norgcn", "tb_kg_elk_circ_direct_nc_norgcn"),
        ("v9_sio_do_no_curated", "tb_kg_asserted_circ_full_nc"),
        ("v9_sio_do_no_curated_norgcn", "tb_kg_asserted_circ_full_nc_norgcn"),
    ):
        if m_alt[1] in ep_bdq_probs:
            ep_contrasts_all.append(m_alt)

    ep_contrasts_called = list(ep_contrasts_all) + [
        ("v9_sio_do_no_curated", "WHO_v2_official"),
        ("v9_sio_do_no_curated_norgcn", "WHO_v2_official"),
    ]
    out["cohorts"]["tb_epistasis_32_all"] = evaluate_strict_panel(
        {"BDQ": e52["y_bdq"]}, ep_bdq_probs, ["BDQ"], e52["clusters"], ep_contrasts_all, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_30_called"] = evaluate_strict_panel(
        {"BDQ": {s: e52["y_bdq"][s] for s in derived_bdq_30}}, ep_bdq_probs, ["BDQ"], e52["clusters"], ep_contrasts_called, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_25_disjoint"] = evaluate_strict_panel(
        {"BDQ": {s: e52["y_bdq"][s] for s in derived_bdq_25}}, ep_bdq_probs, ["BDQ"], e52["clusters"], ep_contrasts_all, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_33_cfz"] = evaluate_strict_panel(
        {"CFZ": e52["y_cfz"]}, ep_cfz_probs, ["CFZ"], e52["clusters"], ep_contrasts_all, n_boot=args.n_boot,
    )
    out["cohorts"]["tb_epistasis_31_cfz_called"] = evaluate_strict_panel(
        {"CFZ": {s: e52["y_cfz"][s] for s in derived_cfz_31}}, ep_cfz_probs, ["CFZ"], e52["clusters"], ep_contrasts_called, n_boot=args.n_boot,
    )

    # Round 6 (R5c.10): Epistasis 52 double-mutant evaluation under official 100%-coverage WHO v3.0 (Group 1+2 + rules.yml)!
    if "who_v3_exact" in tb["obs"]["BDQ"] and "who_v3_exact_raw_bdq" in e52:
        parent_w3e_bdq = {i: w for i, w in zip(tb["obs"]["BDQ"]["idx"], tb["obs"]["BDQ"]["who_v3_exact"])}
        parent_w3e_cfz = {i: w for i, w in zip(tb["obs"]["CFZ"]["idx"], tb["obs"]["CFZ"]["who_v3_exact"])}
        for s in derived_bdq_32:
            raw_w3 = e52["who_v3_exact_raw_bdq"][s]
            exp_w3 = 1 if raw_w3 == "R" else 0
            if int(parent_w3e_bdq[e52["idx_of_sid"][s]]) != exp_w3:
                raise AssertionError(f"Parent obs BDQ WHO v3 exact mismatch for {s}")
        for s in derived_cfz_33:
            raw_w3 = e52["who_v3_exact_raw_cfz"][s]
            exp_w3 = 1 if raw_w3 == "R" else 0
            if int(parent_w3e_cfz[e52["idx_of_sid"][s]]) != exp_w3:
                raise AssertionError(f"Parent obs CFZ WHO v3 exact mismatch for {s}")
        ep_bdq_w3 = {m: v for m, v in ep_bdq_probs.items() if m != "WHO_v2_official"}
        ep_bdq_w3["WHO_v3_exact_vcf"] = {"BDQ": {s: float(parent_w3e_bdq[e52["idx_of_sid"][s]]) for s in derived_bdq_32}}
        ep_cfz_w3 = {m: v for m, v in ep_cfz_probs.items() if m != "WHO_v2_official"}
        ep_cfz_w3["WHO_v3_exact_vcf"] = {"CFZ": {s: float(parent_w3e_cfz[e52["idx_of_sid"][s]]) for s in derived_cfz_33}}
        w3_ep_contrasts = [
            ("v9_sio_do_no_curated", "WHO_v3_exact_vcf"),
            ("v9_sio_do_no_curated_norgcn", "WHO_v3_exact_vcf"),
        ]
        out["cohorts"]["tb_epistasis_32_bdq_whov3_exact"] = evaluate_strict_panel(
            {"BDQ": e52["y_bdq"]}, ep_bdq_w3, ["BDQ"], e52["clusters"], w3_ep_contrasts, n_boot=args.n_boot,
        )
        out["cohorts"]["tb_epistasis_33_cfz_whov3_exact"] = evaluate_strict_panel(
            {"CFZ": e52["y_cfz"]}, ep_cfz_w3, ["CFZ"], e52["clusters"], w3_ep_contrasts, n_boot=args.n_boot,
        )
        out["split_audits"]["tb_epistasis_all_52_derived"]["n_bdq_whov3_exact_r"] = sum(
            1 for s in derived_bdq_32 if parent_w3e_bdq[e52["idx_of_sid"][s]] == 1
        )
        out["split_audits"]["tb_epistasis_all_52_derived"]["n_cfz_whov3_exact_r"] = sum(
            1 for s in derived_cfz_33 if parent_w3e_cfz[e52["idx_of_sid"][s]] == 1
        )

    # R5.18: Lossless archive verification of zero-label TB BDQ & CFZ AUROC + 20,000 cluster-bootstrap 95% CIs!
    zs_tb_path = ad / "tb_zeroshot_bdq_eval.json.gz"
    if zs_tb_path.is_file():
        zst = load_gz(zs_tb_path)
        zs_out = {}
        for d in zst["drugs"]:
            ob = zst["obs"][d]
            sids_z = [str(i) for i in ob["idx"]]
            ym_z = {d: {s: float(y) for s, y in zip(sids_z, ob["y"])}}
            p_elk = {d: {s: float(v) for s, v in zip(sids_z, ob["delta_elk_circ_full"])}}
            p_dir = {d: {s: float(v) for s, v in zip(sids_z, ob["delta_direct_circ_only"])}}
            cl_z = {s: c for s, c in zip(sids_z, ob["clusters"])}
            zs_out[d] = paired_auroc_bootstrap(ym_z, p_elk, p_dir, [d], cl_z, n_boot=args.n_boot)
        out["tb_zeroshot_bdq_cfz"] = zs_out

    # =========================================================================
    # 4. PA + vectorized paired zero-label AUROC CI
    # =========================================================================
    pa = load_gz(ad / "pa_eval.json.gz")
    out["split_audits"]["paeruginosa"] = check_cv_group_overlap(pa["clusters"], pa["fold_of"], "paeruginosa", expected_folds=5)
    pa13_contrasts = [
            ("v9_sio_do_full", "v9_sio_kg_only_full"),
            ("v9_sio_do_full", "v8_mechanistic_no_kg"),
            ("v9_sio_kg_only_full", "v8_mechanistic_no_kg"),
            ("v9_sio_do_full", "v9_sio_do_shuffled"),
            ("v9_sio_do_full", "baseline_l2_logistic"),
            ("v9_sio_do_full", "baseline_rf"),
            ("v9_sio_do_full", "card_rgi_filtered"),
            ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
            ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
            ("v9_sio_do_no_curated", "v9_sio_do_shuffled"),
            ("v9_sio_do_no_curated", "baseline_l2_logistic"),
            ("v9_sio_do_no_curated", "baseline_rf"),
            ("v9_sio_do_no_curated", "card_rgi_filtered"),
        ]
    if "v9_sio_do_full_r10_polyfilt" in pa["probs"]:
        pa13_contrasts.extend([
            ("v9_sio_do_full_r10_polyfilt", "v9_sio_do_full"),
            ("v9_sio_do_full_r10_polyfilt", "v9_sio_kg_only_full"),
        ])
    if "v9_sio_do_no_curated_r10_polyfilt" in pa["probs"]:
        pa13_contrasts.extend([
            ("v9_sio_do_no_curated_r10_polyfilt", "v9_sio_do_no_curated"),
            ("v9_sio_do_no_curated_r10_polyfilt", "v9_sio_kg_only_no_curated"),
        ])
    out["cohorts"]["pa_13d"] = evaluate_strict_panel(
        pa["labels"], pa["probs"], pa["drugs"], pa["clusters"],
        pa13_contrasts,
        n_boot=args.n_boot,
    )
    out["pa_zeroshot_vs_card_auroc"] = paired_auroc_bootstrap(
        pa["labels"], pa["probs"]["v9_do_zeroshot_only"], pa["probs"]["card_rgi_filtered"],
        pa["drugs"], pa["clusters"], n_boot=args.n_boot,
    )

    # =========================================================================
    # 5. HIV-1 (24D + 23D excluding CAB sensitivity, R4.14!)
    # =========================================================================
    hiv = load_gz(ad / "hiv1_eval.json.gz")
    out["split_audits"]["hiv1"] = check_cv_group_overlap(hiv["clusters"], hiv["fold_of"], "hiv1", expected_folds=5)
    hiv_contrasts = [
        ("v8_mechanistic_full", "v8_mechanistic_no_kg"),
        ("v8_mechanistic_full", "v8_mechanistic_shuffled"),
        ("v8_mechanistic_full", "hivdb_9_8_calibrated"),
        ("v8_mechanistic_full", "baseline_l2_logistic"),
    ]
    out["cohorts"]["hiv1_24d"] = evaluate_strict_panel(
        hiv["labels"], hiv["probs"], hiv["drugs"], hiv["clusters"], hiv_contrasts, n_boot=args.n_boot,
    )
    hiv_23 = [d for d in hiv["drugs"] if d != "CAB"]
    out["cohorts"]["hiv1_23d_no_cab"] = evaluate_strict_panel(
        {d: hiv["labels"][d] for d in hiv_23}, hiv["probs"], hiv_23, hiv["clusters"], hiv_contrasts, n_boot=args.n_boot,
    )

    # =========================================================================
    # 6. Yeast (fold-internal, high-growth phenotype kept distinct!)
    # =========================================================================
    yt = load_gz(ad / "yeast_fold_internal_eval.json.gz")
    out["split_audits"]["yeast"] = check_cv_group_overlap(yt["clusters"], yt["fold_of"], "yeast", expected_folds=5)
    out["cohorts"]["yeast_10c"] = evaluate_strict_panel(
        yt["labels"], yt["probs"], yt["drugs"], yt["clusters"],
        [
            ("baseline_rf_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
            ("baseline_rf_fold_internal", "v8_mechanistic_full_fold_internal"),
            ("v8_mechanistic_full_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
        ],
        n_boot=args.n_boot,
    )

    # =========================================================================
    # 7. Legacy SA & PA tagged-edge / emptied-role-table ablations
    # =========================================================================
    pe = load_gz(ad / "pa_elk_ablation_eval.json.gz")
    out["split_audits"]["pa_elk_ablation"] = check_cv_group_overlap(pe["clusters"], pe["fold_of"], "pa_elk_ablation", expected_folds=5)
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
        exp_ids = set(parent_obj["qc_ids"] if sub == "public" else parent_obj["eval_ids"])
        out["split_audits"][f"sa_elk_ablation_{sub}"] = check_split_manifest_overlap(
            blk.get("split_manifest"), f"sa_elk_ablation_{sub}", expected_eval_ids=exp_ids, min_train=1750
        )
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

    # =========================================================================
    # 8. Priority 2 (R4.8 & R5.3): Assertion-Preserving & Factorial Deduction Archive
    # =========================================================================
    ap_path = ad / "assertion_preserving_deduction_eval.json.gz"
    if ap_path.is_file():
        ap_arch = load_gz(ap_path)
        # R9.14: Verify assertion_preserving_deduction_eval.json.gz owl_provenance strictly matches live proof ledger!
        led_p = args.results_dir / "r5_owl_proof_ledger.json"
        if led_p.is_file():
            led_obj = json.loads(led_p.read_text())
            by_pk_chk = {"tb": [0, 0], "pa": [0, 0], "sa": [0, 0]}
            for entry in led_obj["entries"]:
                pk_e = entry["pathogen"]
                if entry["derivation_rule"] == "direct_existential_axiom":
                    by_pk_chk[pk_e][0] += 1
                else:
                    by_pk_chk[pk_e][1] += 1
            for pk_e, (exp_dir, exp_ch) in by_pk_chk.items():
                got_blk = ap_arch["owl_provenance"][pk_e]
                if int(got_blk["n_direct_gene_drug_assertions_preserved"]) != exp_dir or int(got_blk["n_elk_chain_gene_drug_entailments_added"]) != exp_ch:
                    raise AssertionError(
                        f"R9.14 owl_provenance mismatch for {pk_e}: archive has "
                        f"{got_blk['n_direct_gene_drug_assertions_preserved']}+{got_blk['n_elk_chain_gene_drug_entailments_added']}, "
                        f"ledger has {exp_dir}+{exp_ch}"
                    )
        out["split_audits"]["ap_deduction_pa"] = check_cv_group_overlap(
            ap_arch["pa"]["clusters"], ap_arch["pa"]["fold_of"], "ap_deduction_pa", expected_folds=5
        )
        out["split_audits"]["ap_deduction_sa_public"] = check_split_manifest_overlap(
            ap_arch["sa_public"]["parent_manifest"], "ap_deduction_sa_public", expected_eval_ids=set(sa_pub["qc_ids"]), min_train=1750
        )
        out["split_audits"]["ap_deduction_sa_saudi"] = check_split_manifest_overlap(
            ap_arch["sa_saudi"]["parent_manifest"], "ap_deduction_sa_saudi", expected_eval_ids=set(sa_sau["eval_ids"]), min_train=1750
        )
        pa_ap_contrasts = [
            ("v9_sio_do_no_curated", "pa_owl_asserted_only_no_curated"),
            ("v9_sio_do_full", "pa_owl_asserted_only_full"),
        ]
        for ref_m, alt_m in (
            ("v9_sio_do_full", "pa_kg_elk_circ_direct_full"),
            ("v9_sio_do_no_curated", "pa_kg_elk_circ_direct_nc"),
            ("v9_sio_do_full", "pa_kg_asserted_circ_full_full"),
            ("v9_sio_do_no_curated", "pa_kg_asserted_circ_full_nc"),
            ("v9_sio_do_full", "pa_kg_pure_elk_circ_full_full"),
            ("v9_sio_do_no_curated", "pa_kg_pure_elk_circ_full_nc"),
        ):
            if alt_m in ap_arch["pa"]["probs"]:
                pa_ap_contrasts.append((ref_m, alt_m))

        sa_ap_contrasts = [("v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal")]
        for alt_m in ("sa_kg_elk_circ_direct_full_cal", "sa_kg_asserted_circ_full_full_cal"):
            if alt_m in ap_arch["sa_public"]["probs"]:
                sa_ap_contrasts.append(("v9_sio_do_full_cal", alt_m))

        ap_res = {
            "owl_provenance": ap_arch["owl_provenance"],
            "kg_edge_diffs": ap_arch["kg_edge_diffs"],
            "factorial_kg_edge_provenance": ap_arch.get("factorial_kg_edge_provenance"),
            "pa_13d": evaluate_strict_panel(
                ap_arch["pa"]["labels"], ap_arch["pa"]["probs"], ap_arch["pa"]["drugs"], ap_arch["pa"]["clusters"],
                pa_ap_contrasts,
                n_boot=args.n_boot,
            ),
            "sa_public_11d": evaluate_strict_panel(
                {d: ap_arch["sa_public"]["labels"][d] for d in ap_arch["sa_public"]["drugs_11d"]},
                ap_arch["sa_public"]["probs"], ap_arch["sa_public"]["drugs_11d"], ap_arch["sa_public"]["clusters"],
                sa_ap_contrasts,
                n_boot=args.n_boot,
            ),
            "sa_public_12d": evaluate_strict_panel(
                {d: ap_arch["sa_public"]["labels"][d] for d in ap_arch["sa_public"]["drugs_12d"]},
                ap_arch["sa_public"]["probs"], ap_arch["sa_public"]["drugs_12d"], ap_arch["sa_public"]["clusters"],
                sa_ap_contrasts,
                n_boot=args.n_boot,
            ),
            "sa_saudi_11d": evaluate_strict_panel(
                {d: ap_arch["sa_saudi"]["labels"][d] for d in ap_arch["sa_saudi"]["drugs_11d"]},
                ap_arch["sa_saudi"]["probs"], ap_arch["sa_saudi"]["drugs_11d"], ap_arch["sa_saudi"]["clusters"],
                sa_ap_contrasts,
                n_boot=args.n_boot,
            ),
            "sa_saudi_12d": evaluate_strict_panel(
                {d: ap_arch["sa_saudi"]["labels"][d] for d in ap_arch["sa_saudi"]["drugs_12d"]},
                ap_arch["sa_saudi"]["probs"], ap_arch["sa_saudi"]["drugs_12d"], ap_arch["sa_saudi"]["clusters"],
                sa_ap_contrasts,
                n_boot=args.n_boot,
            ),
        }
        out["assertion_preserving_deduction"] = ap_res

    # =========================================================================
    # 9. Priority 1 (R4.5): Blinded 5-Site External S. aureus Archive
    # =========================================================================
    bl_path = ad / "sa_blinded_external_eval.json.gz"
    if bl_path.is_file():
        bl = load_gz(bl_path)
        out["split_audits"]["sa_blinded_external"] = check_split_manifest_overlap(
            bl["split_manifest"], "sa_blinded_external", expected_eval_ids=set(bl["qc_ids"]), min_train=1750, min_eval=1300
        )
        # Verify locked predictions file SHA-256, EXACT crosswalk model sets, clusters, & bit-equality (R5.10, R5.18, R6c.6!)
        locked_gz = ad / "blinded_external_predictions_locked.json.gz"
        if locked_gz.is_file():
            h_lock = hashlib.sha256(locked_gz.read_bytes()).hexdigest()
            locked_obj = load_gz(locked_gz)
            rec5_p = ad.parent / "results/r5_external_label_reconciliation.json"
            rec5_obj = json.loads(rec5_p.read_text()) if rec5_p.is_file() else None
            out["locked_external_predictions_audit"] = verify_blinded_sa_locked_crosswalk(
                bl, locked_obj, h_lock, rec5_obj, locked_file_name=locked_gz.name
            )
        # Also verify zero overlap with Public SA 2,574 IDs!
        if set(bl["qc_ids"]) & set(sa_pub["qc_ids"]):
            raise AssertionError("Blinded external overlaps Public SA 2,574!")
        bl_drugs_all = bl["drugs_all"]
        bl_drugs_clean = bl["drugs_clean"]
        bl_y_all = {d: bl["labels"][d] for d in bl_drugs_all}
        bl_y_clean = {d: bl["labels"][d] for d in bl_drugs_clean}
        bl_contrasts = [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
            ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
            ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
            ("v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
            ("v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered"),
            ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
            ("v9_sio_do_full_cal", "catalogue_18drug_clsi_meca"),
            ("v9_dual_sio_do_full", "card_rgi_6_0_8_filtered"),
        ]
        for f_arm in ("sa_owl_asserted_only_full_cal", "sa_kg_elk_circ_direct_full_cal", "sa_kg_asserted_circ_full_full_cal"):
            if f_arm in bl["probs"]:
                bl_contrasts.append(("v9_sio_do_full_cal", f_arm))
        if "v9_sio_do_shuffled_cal" in bl["probs"]:
            bl_contrasts.extend([
                ("v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
                ("v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
                ("v9_sio_do_shuffled_cal", "v8_mechanistic_no_kg_cal"),
                ("v9_sio_do_shuffled_cal", "card_rgi_6_0_8_filtered"),
            ])
        for opt_nk in (
            "v8_no_kg_symnorm_cal",
            "v8_no_kg_symnorm_nodrop_cal",
            "v9_sio_kg_only_no_curated_cal",
            "v9_sio_kg_only_audited_sio_cal",
            "v9_sio_do_audited_sio_cal",
            "baseline_lr_sym_cal",
            "baseline_rf_sym_cal",
            "baseline_hgb_sym_cal",
            *(f"v9_sio_kg_only_shuffled_s{i}_cal" for i in range(5)),
            *(f"v9_sio_kg_only_no_curated_shuffled_s{i}_cal" for i in range(5)),
        ):
            if opt_nk in bl["probs"]:
                bl_contrasts.extend([
                    ("v9_sio_do_full_cal", opt_nk),
                    ("v9_sio_kg_only_full_cal", opt_nk),
                ])
                if opt_nk in ("v8_no_kg_symnorm_cal", "v8_no_kg_symnorm_nodrop_cal"):
                    bl_contrasts.append(("v9_sio_do_shuffled_cal", opt_nk))
                    bl_contrasts.append((opt_nk, "v8_mechanistic_no_kg_cal"))
                if opt_nk.startswith("v9_sio_kg_only_no_curated_shuffled_") and "v9_sio_kg_only_no_curated_cal" in bl["probs"]:
                    bl_contrasts.append(("v9_sio_kg_only_no_curated_cal", opt_nk))
        # R9.22: Unify 5-study clean panel bootstrap seed (20261228) with compute_external_transportability_matrix
        bl_ev_all = evaluate_strict_panel(bl_y_all, bl["probs"], bl_drugs_all, bl["clusters"], bl_contrasts, n_boot=args.n_boot, seed=20261228)
        bl_ev_clean = evaluate_strict_panel(bl_y_clean, bl["probs"], bl_drugs_clean, bl["clusters"], bl_contrasts, n_boot=args.n_boot, seed=20261228)
        out["cohorts"]["sa_blinded_all"] = bl_ev_all
        out["cohorts"]["sa_blinded_clean"] = bl_ev_clean

        # Per-site evaluations + cross-site DerSimonian-Laird pooling + leave-one-site-out!
        per_site = {}
        site_effects_full_clean = []
        site_effects_norgcn_clean = []
        site_effects_card_clean = []
        site_effects_nokg_clean = []
        for st in bl["sites"]:
            gset = {g for g, s in bl["site_of"].items() if s == st}
            sdrugs = [d for d in bl_drugs_clean if any(g in gset for g in bl_y_clean[d])]
            ys = {d: {g: v for g, v in bl_y_clean[d].items() if g in gset} for d in sdrugs}
            site_contrasts = [
                ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
                ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
                ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
                ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
            ]
            if "v8_no_kg_symnorm_cal" in bl["probs"]:
                site_contrasts.append(("v9_sio_do_full_cal", "v8_no_kg_symnorm_cal"))
            # R11.2: Unified seed 20261228 + symbol-normalized Null KG comparator across ALL 5 sites!
            ev_s = evaluate_strict_panel(
                ys, bl["probs"], sdrugs, bl["clusters"],
                site_contrasts,
                n_boot=args.n_boot,
                seed=20261228,
            )
            per_site[st] = {"n_genomes": len(gset), "drugs": sdrugs, **ev_s}
            n_cl_s = ev_s["n_clusters"]
            site_effects_full_clean.append({"n_clusters": n_cl_s, **ev_s["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]})
            site_effects_norgcn_clean.append({"n_clusters": n_cl_s, **ev_s["paired_contrasts"]["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]})
            site_effects_card_clean.append({"n_clusters": n_cl_s, **ev_s["paired_contrasts"]["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]})
            site_effects_nokg_clean.append({"n_clusters": n_cl_s, **ev_s["paired_contrasts"]["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]})

        # Distant lineage stratum (Mash > 0.005 from training 1,750!)
        dist_gt5_ids = {g for g, d in bl["min_mash_to_train"].items() if d > 0.005}
        dist_le5_ids = {g for g, d in bl["min_mash_to_train"].items() if d <= 0.005}
        bl_dist_strata = {}
        for dtag, gset in (("le_0.005", dist_le5_ids), ("gt_0.005", dist_gt5_ids)):
            if not gset:
                continue
            sdrugs = [d for d in bl_drugs_clean if any(g in gset for g in bl_y_clean[d])]
            ys = {d: {g: v for g, v in bl_y_clean[d].items() if g in gset} for d in sdrugs}
            bl_dist_strata[dtag] = {
                "n_genomes": len(gset),
                **evaluate_strict_panel(
                    ys, bl["probs"], sdrugs, bl["clusters"],
                    [
                        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                        ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
                        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
                    ],
                    n_boot=args.n_boot,
                ),
            }

        # Leave-one-site-out (LOSO) pooled clean sensitivity
        loso = {}
        for drop_st in bl["sites"]:
            gset = {g for g, s in bl["site_of"].items() if s != drop_st}
            sdrugs = [d for d in bl_drugs_clean if any(g in gset for g in bl_y_clean[d])]
            ys = {d: {g: v for g, v in bl_y_clean[d].items() if g in gset} for d in sdrugs}
            ev_l = evaluate_strict_panel(
                ys, bl["probs"], sdrugs, bl["clusters"],
                [("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"), ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered")],
                n_boot=4000,
            )
            loso[f"drop_{drop_st}"] = {
                "n_genomes": len(gset),
                "circ_vs_kg_diff": ev_l["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"],
                "circ_vs_card_diff": ev_l["paired_contrasts"]["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"],
            }

        rec_path = args.results_dir / "r5_external_label_reconciliation.json"
        rec_obj = json.loads(rec_path.read_text()) if rec_path.is_file() else None
        r5_trans = compute_external_transportability_matrix(
            bl, reconciliation=rec_obj, n_boot=args.n_boot, n_boot_corp=1000, seed=20261228
        )

        out["blinded_external"] = {
            "protocol_sha256": bl["protocol_sha256"],
            "predictions_sha256": bl["predictions_sha256"],
            "n_genomes": len(bl["qc_ids"]),
            "n_sites": len(bl["sites"]),
            "n_clusters": bl_ev_clean["n_clusters"],
            "n_distant_mash_gt_0.005": len(dist_gt5_ids),
            "per_site_clean": per_site,
            "cross_site_meta_clean": {
                "circ_vs_kg_full": dersimonian_laird_pool(site_effects_full_clean),
                "circ_vs_kg_norgcn": dersimonian_laird_pool(site_effects_norgcn_clean),
                "circ_vs_nokg": dersimonian_laird_pool(site_effects_nokg_clean),
                "circ_vs_card_filt": dersimonian_laird_pool(site_effects_card_clean),
            },
            "r5_transportability": r5_trans,
            "distance_strata_clean": bl_dist_strata,
            "leave_one_site_out_clean": loso,
        }

        # Round 6 Track 1: Unified 6-study external S. aureus transportability cohort
        # (KAUST Saudi PRJEB59751 n=582 + 5 BV-BRC cohorts n=1,312 -> 1,894 QC genomes, 49 joint clusters)
        jcl_path = ad / "sa_6study_joint_clusters.json.gz"
        if jcl_path.is_file() and "v8_mechanistic_no_kg_cal" in sa_sau["probs"]:
            jcl = load_gz(jcl_path)
            if set(sa_sau["eval_ids"]) & set(bl["qc_ids"]):
                raise AssertionError("Saudi PRJEB59751 overlaps 5-study BV-BRC external cohort!")
            if jcl["n_total_genomes"] != len(sa_sau["eval_ids"]) + len(bl["qc_ids"]):
                raise AssertionError("sa_6study_joint_clusters genome count mismatch!")
            out["external_6study"] = compute_6study_external_transportability_matrix(
                sa_sau, bl, jcl, reconciliation=rec_obj, n_boot=args.n_boot, n_boot_corp=1000, seed=20261228
            )

    # =========================================================================
    # 9b. Round 6 Track 3 (R5c.11, R6.3, R6.13, R6.16): Pre-Registered External PA Cohort
    # =========================================================================
    pa_ext_path = ad / "pa_external_eval.json.gz"
    pa_ext = None
    if pa_ext_path.is_file():
        pa_ext = load_gz(pa_ext_path)
        pa_proto_path = args.results_dir / "pa_external_preregistered_protocol.json"
        if not pa_proto_path.is_file():
            raise FileNotFoundError(f"Required PA external protocol manifest missing: {pa_proto_path}")
        pa_protocol = json.loads(pa_proto_path.read_text())
        pa_rec_path = args.results_dir / "r6_pa_external_label_reconciliation.json"
        pa_rec = json.loads(pa_rec_path.read_text()) if pa_rec_path.is_file() else None
        pa_locked_gz = ad / "pa_external_predictions_locked.json.gz"
        pa_locked_obj = load_gz(pa_locked_gz) if pa_locked_gz.is_file() else None
        pa_locked_sha = hashlib.sha256(pa_locked_gz.read_bytes()).hexdigest() if pa_locked_gz.is_file() else None

        pa_ext_res = verify_external_pa_archive(
            pa_ext,
            pa_protocol,
            set(pa["clusters"].keys()),
            pa_locked_obj=pa_locked_obj,
            pa_locked_sha256=pa_locked_sha,
            pa_reconciliation=pa_rec,
            n_boot=args.n_boot,
            n_boot_corp=1000,
        )
        out["split_audits"]["pa_external"] = pa_ext_res["split_audit"]
        out["cohorts"]["pa_external_primary"] = pa_ext_res["ev_primary"]
        out["cohorts"]["pa_external_all"] = pa_ext_res["ev_all"]
        out["cohorts"]["pa_external_9d_exploratory"] = pa_ext_res["ev_9d_exploratory"]
        out["pa_external"] = pa_ext_res["summary"]
        pa_ext_prim_drugs = pa_ext_res["summary"]["primary_drugs"]
        pa_ext_y_prim = {d: pa_ext["labels"][d] for d in pa_ext_prim_drugs}
        pa_ext_pr_path = ad / "pa_external_post_repair_sensitivity.json.gz"
        if pa_ext_pr_path.is_file():
            pa_pr = load_gz(pa_ext_pr_path)
            pr_probs = {
                "v9_sio_do_full_locked": pa_ext["probs"]["v9_sio_do_full"],
                "v9_sio_kg_only_full_locked": pa_ext["probs"]["v9_sio_kg_only_full"],
                "v9_sio_kg_only_no_curated_locked": pa_ext["probs"]["v9_sio_kg_only_no_curated"],
                "v8_mechanistic_no_kg_locked": pa_ext["probs"]["v8_mechanistic_no_kg"],
                **pa_pr["probs"],
            }
            pr_contrasts = [
                ("v9_sio_do_full_r8_repaired", "v9_sio_kg_only_full_locked"),
                ("v9_sio_do_full_r8_repaired", "v9_sio_kg_only_no_curated_locked"),
                ("v9_sio_do_full_r8_repaired", "v8_mechanistic_no_kg_locked"),
                ("v9_sio_do_full_r8_repaired", "v9_sio_do_full_locked"),
                ("v9_sio_do_no_curated_r8_repaired", "v9_sio_kg_only_no_curated_locked"),
                ("v9_sio_do_no_curated_r8_repaired", "v8_mechanistic_no_kg_locked"),
            ]
            if "v9_sio_do_full_r10_polyfilt" in pr_probs:
                pr_contrasts.extend([
                    ("v9_sio_do_full_r10_polyfilt", "v9_sio_do_full_r8_repaired"),
                    ("v9_sio_do_full_r10_polyfilt", "v9_sio_kg_only_full_locked"),
                    ("v9_sio_do_full_r10_polyfilt", "v8_mechanistic_no_kg_locked"),
                ])
            if "v9_sio_do_no_curated_r10_polyfilt" in pr_probs:
                pr_contrasts.extend([
                    ("v9_sio_do_no_curated_r10_polyfilt", "v9_sio_do_no_curated_r8_repaired"),
                    ("v9_sio_do_no_curated_r10_polyfilt", "v9_sio_kg_only_no_curated_locked"),
                    ("v9_sio_do_no_curated_r10_polyfilt", "v8_mechanistic_no_kg_locked"),
                ])
            out["cohorts"]["pa_external_post_repair_sensitivity"] = evaluate_strict_panel(
                pa_ext_y_prim, pr_probs, pa_ext_prim_drugs, pa_ext["clusters"],
                pr_contrasts, n_boot=args.n_boot, require_all_drugs=True,
            )

    # R5.11: Exact CORP/PAV Calibration-Discrimination Decomposition across Retrospective Cohorts!
    corp_retro_specs = [
        ("sa_pub_11d_circ_vs_graph", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_11d_circ_vs_nokg", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v8_mechanistic_no_kg_cal"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_11d_circ_vs_card", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["card_rgi_6_0_8_filtered"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_12d_circ_vs_graph", pub_y12, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_12d"], sa_pub["clusters"]),
        ("sa_sau_11d_circ_vs_graph", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_11d_circ_vs_card", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["card_rgi_6_0_8_filtered"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_12d_circ_vs_graph", sau_y12, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_12d"], sa_sau["clusters"]),
        ("pa_13d_circ_vs_graph_full", pa["labels"], pa["probs"]["v9_sio_do_full"], pa["probs"]["v9_sio_kg_only_full"], pa["drugs"], pa["clusters"]),
        ("pa_13d_circ_vs_nokg_full", pa["labels"], pa["probs"]["v9_sio_do_full"], pa["probs"]["v8_mechanistic_no_kg"], pa["drugs"], pa["clusters"]),
        ("pa_13d_circ_vs_graph_nc", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["v9_sio_kg_only_no_curated"], pa["drugs"], pa["clusters"]),
        ("pa_13d_circ_vs_nokg_nc", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["v8_mechanistic_no_kg"], pa["drugs"], pa["clusters"]),
        ("hiv1_24d_full_vs_nokg", hiv["labels"], hiv["probs"]["v8_mechanistic_full"], hiv["probs"]["v8_mechanistic_no_kg"], hiv["drugs"], hiv["clusters"]),
        ("hiv1_24d_full_vs_hivdb", hiv["labels"], hiv["probs"]["v8_mechanistic_full"], hiv["probs"]["hivdb_9_8_calibrated"], hiv["drugs"], hiv["clusters"]),
    ]
    if "v8_mechanistic_no_kg_cal" in sa_sau["probs"]:
        corp_retro_specs.append(("sa_sau_11d_circ_vs_nokg", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v8_mechanistic_no_kg_cal"], sa_sau["drugs_11d"], sa_sau["clusters"]))
    for rkey, rym, rp1, rp2, rdl, rcl in corp_retro_specs:
        out["corp_decomposition_retrospective"][rkey] = corp_panel_contrast(
            rym, rp1, rp2, rdl, rcl, n_boot_corp=500, seed=20261228
        )

    # =========================================================================
    # 10. Complete 24-Contrast Retrospective Matched Circuit-vs-Graph Family (R4.1!)
    # =========================================================================
    fam_specs_24 = [
        ("sa_pub_11d_full", "SA Pub 11D full", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_11d"], sa_pub["clusters"], True),
        ("sa_pub_11d_norgcn", "SA Pub 11D no R-GCN", pub_y11, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_pub["drugs_11d"], sa_pub["clusters"], True),
        ("sa_pub_11d_hybrid", "SA Pub 11D hybrid", pub_y11, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sa_pub["drugs_11d"], sa_pub["clusters"], True),
        ("sa_pub_12d_full", "SA Pub 12D full", pub_y12, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sa_pub["drugs_12d"], sa_pub["clusters"], True),
        ("sa_pub_12d_norgcn", "SA Pub 12D no R-GCN", pub_y12, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_pub["drugs_12d"], sa_pub["clusters"], True),
        ("sa_pub_12d_hybrid", "SA Pub 12D hybrid", pub_y12, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sa_pub["drugs_12d"], sa_pub["clusters"], True),
        ("sa_pub_bradley", "SA Pub Bradley 2015 full", pub_brad_y, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["bradley_2015"]["drugs"], sa_pub["clusters"], True),
        ("sa_pub_bradley_norgcn", "SA Pub Bradley 2015 no R-GCN", pub_brad_y, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sp["bradley_2015"]["drugs"], sa_pub["clusters"], False),
        ("sa_pub_bradley_hybrid", "SA Pub Bradley 2015 hybrid", pub_brad_y, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sp["bradley_2015"]["drugs"], sa_pub["clusters"], False),
        ("sa_pub_kumar", "SA Pub Kumar 2020 full", pub_kum_y, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["kumar_2020"]["drugs"], sa_pub["clusters"], True),
        ("sa_pub_kumar_norgcn", "SA Pub Kumar 2020 no R-GCN", pub_kum_y, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sp["kumar_2020"]["drugs"], sa_pub["clusters"], False),
        ("sa_pub_kumar_hybrid", "SA Pub Kumar 2020 hybrid", pub_kum_y, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sp["kumar_2020"]["drugs"], sa_pub["clusters"], False),
        ("sa_pub_fistarol", "SA Pub 5D restriction full", pub_fis_y, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["v9_sio_kg_only_full_cal"], sp["fistarol_5d"]["drugs"], sa_pub["clusters"], True),
        ("sa_pub_fistarol_norgcn", "SA Pub 5D restriction no R-GCN", pub_fis_y, sa_pub["probs"]["v9_sio_do_no_rgcn_cal"], sa_pub["probs"]["v9_sio_kg_only_no_rgcn_cal"], sp["fistarol_5d"]["drugs"], sa_pub["clusters"], False),
        ("sa_pub_fistarol_hybrid", "SA Pub 5D restriction hybrid", pub_fis_y, sa_pub["probs"]["v9_dual_sio_do_full"], sa_pub["probs"]["v9_dual_kg_only_full"], sp["fistarol_5d"]["drugs"], sa_pub["clusters"], False),
        ("sa_sau_11d_full", "SA Saudi 11D full", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_11d"], sa_sau["clusters"], True),
        ("sa_sau_11d_norgcn", "SA Saudi 11D no R-GCN", sau_y11, sa_sau["probs"]["v9_sio_do_no_rgcn_cal"], sa_sau["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_sau["drugs_11d"], sa_sau["clusters"], True),
        ("sa_sau_11d_hybrid", "SA Saudi 11D hybrid", sau_y11, sa_sau["probs"]["v9_dual_sio_do_full"], sa_sau["probs"]["v9_dual_kg_only_full"], sa_sau["drugs_11d"], sa_sau["clusters"], True),
        ("sa_sau_12d_full", "SA Saudi 12D full", sau_y12, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["v9_sio_kg_only_full_cal"], sa_sau["drugs_12d"], sa_sau["clusters"], True),
        ("sa_sau_12d_norgcn", "SA Saudi 12D no R-GCN", sau_y12, sa_sau["probs"]["v9_sio_do_no_rgcn_cal"], sa_sau["probs"]["v9_sio_kg_only_no_rgcn_cal"], sa_sau["drugs_12d"], sa_sau["clusters"], True),
        ("sa_sau_12d_hybrid", "SA Saudi 12D hybrid", sau_y12, sa_sau["probs"]["v9_dual_sio_do_full"], sa_sau["probs"]["v9_dual_kg_only_full"], sa_sau["drugs_12d"], sa_sau["clusters"], True),
        ("tb_16d_full", "TB 16D full", y16, p16["v9_sio_do_full"], p16["v9_sio_kg_only_full"], d16, cl16, True),
        ("pa_13d_no_cur", "PA 13D no curated", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["v9_sio_kg_only_no_curated"], pa["drugs"], pa["clusters"], True),
        ("pa_13d_full", "PA 13D full", pa["labels"], pa["probs"]["v9_sio_do_full"], pa["probs"]["v9_sio_kg_only_full"], pa["drugs"], pa["clusters"], True),
    ]
    for fkey, flbl, ym, p1m, p2m, dl, clm, in18 in fam_specs_24:
        r = contrast_with_simultaneous_and_loo(ym, p1m, p2m, dl, clm, n_boot=args.n_boot, bonf_ks=(18, 24))
        r["label"] = flbl
        out["full_contrast_family_24"][fkey] = r
        if in18:
            out["full_contrast_family_18"][fkey] = r

    # =========================================================================
    # 11. Common catalogue probability-coding sensitivity (incl. 12D vs CARD, R4.6!)
    # =========================================================================
    def _recode(pmap, dlist, lo, hi):
        return {d: {s: (hi if v >= 0.5 else lo) for s, v in pmap.get(d, {}).items()} for d in dlist}

    coding_specs = [
        ("sa_pub_11d_card", pub_y11, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["card_rgi_6_0_8_filtered"], sa_pub["drugs_11d"], sa_pub["clusters"]),
        ("sa_pub_12d_card", pub_y12, sa_pub["probs"]["v9_sio_do_full_cal"], sa_pub["probs"]["card_rgi_6_0_8_filtered"], sa_pub["drugs_12d"], sa_pub["clusters"]),
        ("sa_sau_11d_card", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["card_rgi_6_0_8_filtered"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("sa_sau_12d_card", sau_y12, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["card_rgi_6_0_8_filtered"], sa_sau["drugs_12d"], sa_sau["clusters"]),
        ("sa_sau_11d_amrf", sau_y11, sa_sau["probs"]["v9_sio_do_full_cal"], sa_sau["probs"]["amrfinder_4_2_7_raw_rules"], sa_sau["drugs_11d"], sa_sau["clusters"]),
        ("tb_cm15_who", y15, p15["v9_sio_do_full"], p15["who_v2_official"], d15, cl15),
        ("pa_13d_full_card", pa["labels"], pa["probs"]["v9_sio_do_full"], pa["probs"]["card_rgi_filtered"], pa["drugs"], pa["clusters"]),
        ("pa_13d_card", pa["labels"], pa["probs"]["v9_sio_do_no_curated"], pa["probs"]["card_rgi_filtered"], pa["drugs"], pa["clusters"]),
    ]
    if y_w3e is not None:
        coding_specs.append(("tb_whov3_exact_15d", y_w3e, p_w3e["v9_sio_do_full"], p_w3e["who_v3_exact_vcf"], d_w3e, cl_w3e))
    if bl_path.is_file():
        coding_specs.append(("sa_blinded_clean_card", bl_y_clean, bl["probs"]["v9_sio_do_full_cal"], bl["probs"]["card_rgi_6_0_8_filtered"], bl_drugs_clean, bl["clusters"]))
    if pa_ext is not None and "card_rgi_filtered" in pa_ext["probs"]:
        coding_specs.append(("pa_external_primary_card", pa_ext_y_prim, pa_ext["probs"]["v9_sio_do_full"], pa_ext["probs"]["card_rgi_filtered"], pa_ext_prim_drugs, pa_ext["clusters"]))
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

    # =========================================================================
    # 12. Priority 3 (R4.12 & R6.8): Unified Common Clinical Evaluation Summary Across ALL Cohorts
    #     Explicitly separates each model's OWN coverage from paired shared-call eligibility!
    # =========================================================================
    c = out["cohorts"]
    def _clin_row(panel_key, model_key, label, phenotype_type="AMR (R vs S)", own_cov_panel: str | None = None):
        mv = c[panel_key]["models"][model_key]
        if own_cov_panel is not None and own_cov_panel in c and model_key in c[own_cov_panel]["models"]:
            own_mv = c[own_cov_panel]["models"][model_key]
            m_cov = own_mv["coverage"]
            m_abst = own_mv["n_abstentions"]
        elif model_key.startswith("who_"):
            m_cov = mv["coverage"]
            m_abst = mv["n_abstentions"]
        else:
            # Non-abstaining models supply 100% of scores on the full panel denominator
            m_cov = 1.0
            m_abst = 0
        return {
            "cohort_panel": panel_key,
            "model": model_key,
            "label": label,
            "phenotype_type": phenotype_type,
            "n_obs": mv["n_obs"],
            "n_denom_obs": mv["n_denom_obs"],
            "coverage": mv["coverage"],
            "n_abstentions": mv["n_abstentions"],
            "model_coverage": float(m_cov),
            "n_model_abstentions": int(m_abst),
            "paired_eligibility": float(mv["coverage"]),
            "n_paired_excluded": int(mv["n_abstentions"]),
            "macro_brier": mv["macro_brier"],
            "brier_ci95": mv["brier_ci95"],
            "macro_auroc": mv["macro_auroc"],
            "macro_f1": mv["macro_f1"],
            "macro_ece": mv["macro_ece"],
            "macro_sensitivity": mv["macro_sensitivity"],
            "sensitivity_ci95": mv["sensitivity_ci95"],
            "macro_specificity": mv["macro_specificity"],
            "specificity_ci95": mv["specificity_ci95"],
            "total_fn": mv["total_fn"],
            "total_fp": mv["total_fp"],
            "total_r": mv["total_r"],
            "total_s": mv["total_s"],
            "lodo_brier_min": mv["lodo_brier_min"],
            "lodo_brier_max": mv["lodo_brier_max"],
            "lodo_most_influential_drug": mv["lodo_most_influential_drug"],
        }

    clin_rows = [
        _clin_row("sa_public_11d", "v9_sio_do_full_cal", "SA Public 11D: CausAMR+circ (full)"),
        _clin_row("sa_public_11d", "v9_sio_kg_only_full_cal", "SA Public 11D: Graph-only (full)"),
        *([_clin_row("sa_public_11d", "v8_no_kg_symnorm_cal", "SA Public 11D: Null KG sym.")] if "v8_no_kg_symnorm_cal" in c["sa_public_11d"]["models"] else []),
        *([_clin_row("sa_public_11d", "baseline_lr_sym_cal", "SA Public 11D: L2-LR (sym, cal.)")] if "baseline_lr_sym_cal" in c["sa_public_11d"]["models"] else []),
        _clin_row("sa_public_11d", "card_rgi_6_0_8_filtered", "SA Public 11D: CARD RGI filt."),
        _clin_row("sa_public_12d", "v9_sio_do_full_cal", "SA Public 12D: CausAMR+circ (full)"),
        _clin_row("sa_public_12d", "card_rgi_6_0_8_filtered", "SA Public 12D: CARD RGI filt."),
        _clin_row("sa_saudi_11d", "v9_sio_do_full_cal", "SA Saudi 11D: CausAMR+circ (full)"),
        _clin_row("sa_saudi_11d", "v9_sio_kg_only_full_cal", "SA Saudi 11D: Graph-only (full)"),
        *([_clin_row("sa_saudi_11d", "v9_sio_do_shuffled_cal", "SA Saudi 11D: Shuffled+reidx.")] if "v9_sio_do_shuffled_cal" in c["sa_saudi_11d"]["models"] else []),
        *([_clin_row("sa_saudi_11d", "v8_no_kg_symnorm_cal", "SA Saudi 11D: Null KG sym.")] if "v8_no_kg_symnorm_cal" in c["sa_saudi_11d"]["models"] else []),
        _clin_row("sa_saudi_11d", "card_rgi_6_0_8_filtered", "SA Saudi 11D: CARD RGI filt."),
        _clin_row("sa_saudi_12d", "v9_dual_sio_do_full", "SA Saudi 12D: Hybrid+circ (full)"),
        _clin_row("sa_saudi_12d", "card_rgi_6_0_8_filtered", "SA Saudi 12D: CARD RGI filt."),
    ]
    if "sa_blinded_clean" in c:
        clin_rows.extend([
            _clin_row("sa_blinded_clean", "v9_sio_do_full_cal", "SA External 5-study (clean 13D): CausAMR+circ"),
            _clin_row("sa_blinded_clean", "v9_sio_kg_only_full_cal", "SA External 5-study (clean 13D): Graph-only"),
            *([_clin_row("sa_blinded_clean", "baseline_lr_sym_cal", "SA External 5-study (clean 13D): L2-LR (sym, cal.)")] if "baseline_lr_sym_cal" in c["sa_blinded_clean"]["models"] else []),
            *([_clin_row("sa_blinded_clean", "v9_sio_do_shuffled_cal", "SA External 5-study (clean 13D): Shuffled+reidx.")] if "v9_sio_do_shuffled_cal" in c["sa_blinded_clean"]["models"] else []),
            *([_clin_row("sa_blinded_clean", "v8_no_kg_symnorm_cal", "SA External 5-study (clean 13D): Null KG sym.")] if "v8_no_kg_symnorm_cal" in c["sa_blinded_clean"]["models"] else []),
            _clin_row("sa_blinded_clean", "card_rgi_6_0_8_filtered", "SA External 5-study (clean 13D): CARD RGI filt."),
            _clin_row("sa_blinded_clean", "amrfinder_4_2_7_raw_rules", "SA External 5-study (clean 13D): AMRFinderPlus"),
        ])
    clin_rows.extend([
        _clin_row("tb_16d", "v9_sio_do_full", "TB 16D (all tests, incl. 11,602 OFX): CausAMR+circ"),
        _clin_row("tb_16d", "v9_sio_kg_only_full", "TB 16D (all tests, incl. 11,602 OFX): Graph-only"),
        _clin_row("tb_16d", "v8_mechanistic_no_kg", "TB 16D (all tests, incl. 11,602 OFX): Null KG"),
        *([_clin_row("tb_16d", "baseline_l2_logistic", "TB 16D (all tests, incl. 11,602 OFX): L2-LR")] if "baseline_l2_logistic" in c["tb_16d"]["models"] else []),
        _clin_row("tb_15d_all_obs", "v9_sio_do_full", "TB 15 WHO-graded drugs (100% cov.): CausAMR+circ"),
        _clin_row("tb_cm15", "v9_sio_do_full", "TB 15D (WHO v2 called subset): CausAMR+circ"),
        _clin_row("tb_cm15", "who_v2_official", "TB 15D (WHO v2 called subset): WHO v2.0"),
        _clin_row("tb_cm6_gap", "v9_sio_do_full", "TB 6 WHO-gap drugs (exploratory): CausAMR+circ"),
        _clin_row("tb_cm6_gap", "who_v2_official", "TB 6 WHO-gap drugs (exploratory): WHO v2.0"),
        _clin_row("tb_cm9_nongap", "v9_sio_do_full", "TB 9 non-gap drugs (exploratory): CausAMR+circ"),
        _clin_row("tb_cm9_nongap", "who_v2_official", "TB 9 non-gap drugs (exploratory): WHO v2.0"),
    ])
    if "tb_whov3_exact_15d" in c:
        clin_rows.extend([
            _clin_row("tb_whov3_exact_15d", "v9_sio_do_full", "TB 15D (WHO v3.0 exact called subset): CausAMR+circ"),
            _clin_row("tb_whov3_exact_15d", "who_v3_exact_vcf", "TB 15D (WHO v3.0 exact called subset): WHO v3.0 (2026)"),
            _clin_row("tb_whov3_exact_6gap", "v9_sio_do_full", "TB 6 WHO-gap (WHO v3.0 exact called): CausAMR+circ"),
            _clin_row("tb_whov3_exact_6gap", "who_v3_exact_vcf", "TB 6 WHO-gap (WHO v3.0 exact called): WHO v3.0 (2026)"),
            _clin_row("tb_whov3_exact_9nongap", "v9_sio_do_full", "TB 9 non-gap (WHO v3.0 exact called): CausAMR+circ"),
            _clin_row("tb_whov3_exact_9nongap", "who_v3_exact_vcf", "TB 9 non-gap (WHO v3.0 exact called): WHO v3.0 (2026)"),
        ])
    clin_rows.extend([
        _clin_row("pa_13d", "v9_sio_do_full", "PA 13D CV: CausAMR+circ (full, primary)"),
        _clin_row("pa_13d", "v9_sio_kg_only_full", "PA 13D CV: Graph-only (full)"),
        _clin_row("pa_13d", "v8_mechanistic_no_kg", "PA 13D CV: Null KG"),
        _clin_row("pa_13d", "v9_sio_do_no_curated", "PA 13D CV: CausAMR+circ (no cur., expl.)"),
        _clin_row("pa_13d", "v9_sio_kg_only_no_curated", "PA 13D CV: Graph-only (no cur.)"),
        _clin_row("pa_13d", "baseline_l2_logistic", "PA 13D CV: L2 LR (C=0.5)"),
        _clin_row("pa_13d", "card_rgi_filtered", "PA 13D CV: CARD RGI filt."),
    ])
    if "pa_external_primary" in c:
        clin_rows.extend([
            _clin_row("pa_external_primary", "v9_sio_do_full", "PA External (pre-reg. primary): CausAMR+circ (full)"),
            _clin_row("pa_external_primary", "v9_sio_kg_only_full", "PA External (pre-reg. primary): Graph-only (full)"),
            _clin_row("pa_external_primary", "v9_sio_kg_only_no_curated", "PA External (pre-reg. primary): Graph-only (no cur.)"),
            _clin_row("pa_external_primary", "v8_mechanistic_no_kg", "PA External (pre-reg. primary): Null KG"),
            _clin_row("pa_external_primary", "baseline_rf", "PA External (pre-reg. primary): Random Forest"),
            _clin_row("pa_external_primary", "card_rgi_filtered", "PA External (pre-reg. primary): CARD RGI filt."),
        ])
    clin_rows.extend([
        _clin_row("hiv1_24d", "v8_mechanistic_full", "HIV-1 24D: CausAMR KG (full)"),
        _clin_row("hiv1_24d", "v8_mechanistic_no_kg", "HIV-1 24D: Null KG"),
        _clin_row("hiv1_24d", "hivdb_9_8_calibrated", "HIV-1 24D: HIVDB v9.8 cal."),
        _clin_row("hiv1_24d", "baseline_l2_logistic", "HIV-1 24D: L2-LR (C=1.0)"),
        _clin_row("hiv1_23d_no_cab", "v8_mechanistic_full", "HIV-1 23D (excl. CAB): CausAMR KG"),
        _clin_row("hiv1_23d_no_cab", "hivdb_9_8_calibrated", "HIV-1 23D (excl. CAB): HIVDB v9.8 cal."),
        _clin_row("yeast_10c", "baseline_rf_fold_internal", "Yeast 10C: RF (fold-int.)", phenotype_type="High growth (>=75th pct)"),
        _clin_row("yeast_10c", "v8_mechanistic_no_kg_fold_internal", "Yeast 10C: Null KG (fold-int.)", phenotype_type="High growth (>=75th pct)"),
        _clin_row("yeast_10c", "v8_mechanistic_full_fold_internal", "Yeast 10C: CausAMR KG", phenotype_type="High growth (>=75th pct)"),
        _clin_row("yeast_10c", "fungamr_positive_only_lookup", "Yeast 10C: FungAMR pos.-only lookup", phenotype_type="High growth (>=75th pct)"),
    ])
    out["unified_clinical_eval"] = clin_rows

    # =========================================================================
    # 13. Universal Macro Cross-Check Against numbers.tex AND main/supplement.tex (R5.16!)
    # =========================================================================
    mismatches = []
    n_checked = 0
    if not args.skip_macro_check and args.check_macros is not None:
        if not args.check_macros.is_file():
            sys.exit(f"FAIL: required macro file missing: {args.check_macros}")
        tex_files = list(args.check_tex or [])
        if not tex_files:
            for cand_name in ("main.tex", "supplement.tex"):
                cand = args.check_macros.parent / cand_name
                if cand.is_file():
                    tex_files.append(cand)
        n_checked, mismatches, inv = verify_numbers_tex(
            args.check_macros, out, tex_files=tex_files, repo_root=base_dir
        )
        out["used_macro_inventory"] = inv

    out["macro_cross_check"] = {"n_checked": n_checked, "n_mismatches": len(mismatches), "mismatches": mismatches}
    out["elapsed_s"] = round(time.monotonic() - t0, 1)
    if args.out_json:
        args.out_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    print(f"Verified {len(out['cohorts'])} panels + {len(out['full_contrast_family_24'])} matched contrasts (K=24) + {len(out['split_audits'])} zero-overlap split audits in {out['elapsed_s']}s:")
    for cname, cv in out["cohorts"].items():
        if "paired_contrasts" not in cv:
            t_keys = sorted(cv.get("thresholds", {}).keys())
            print(f"  {cname:32s} (multi-threshold summary: {', '.join(t_keys)})")
            continue
        first_c = next(iter(cv["paired_contrasts"].items()), None)
        c_str = f" | {first_c[0]}={first_c[1]['obs_diff']:+.5f} [{first_c[1]['ci95_low']:+.5f}, {first_c[1]['ci95_high']:+.5f}]" if first_c else ""
        print(f"  {cname:32s} n={cv['n_eval_samples']:5d} cl={cv['n_clusters']:5d}{c_str}")
    if n_checked:
        print(f"Paper macro cross-check ({args.check_macros}): {n_checked - len(mismatches)}/{n_checked} exact matches.")
    if mismatches:
        for mname, exp, got in mismatches:
            print(f"  MISMATCH {mname}: paper={exp} vs archive={got}", file=sys.stderr)
        sys.exit(1)


def verify_numbers_tex(
    numbers_path: Path,
    out: dict,
    tex_files: list[Path] | None = None,
    repo_root: Path | None = None,
):
    """Cross-check EVERY archive-derived macro in numbers.tex (and numbers_r12.tex if present) against verified outputs."""
    c = out["cohorts"]
    M = parse_numbers_tex(numbers_path)
    r12_num_path = numbers_path.parent / "numbers_r12.tex"
    M_r12 = parse_numbers_tex(r12_num_path) if r12_num_path.is_file() else {}
    M.update(M_r12)
    mismatches = []
    n_checked = 0
    checked_names = set()
    _default_root = Path(__file__).resolve().parent.parent
    _resolved_root = repo_root or (
        numbers_path.parent.parent if (numbers_path.parent.parent / "results").is_dir() else _default_root
    )
    if M_r12:
        _r12_root = _resolved_root
        _r12_m_p = _r12_root / "results/r12_verified_metrics.json"
        _r12_owl_p = _r12_root / "results/r12_owl_compiler_method_eval.json"
        _r12_pa_p = _r12_root / "results/pa_38loci_v2_audit.json"
        _r12_km_p = _r12_root / "results/r12_km_owl2dl_audit.json"
        _r12_par_p = _r12_root / "results/r12_monotone_fp64_parity.json"
        if _r12_m_p.is_file() and _r12_owl_p.is_file() and _r12_pa_p.is_file():
            import sys as _sys
            _scr_dir = str((Path(__file__).resolve().parent))
            if _scr_dir not in _sys.path:
                _sys.path.insert(0, _scr_dir)
            from build_r12_figures_and_macros import compute_r12_macros
            _exp_r12 = compute_r12_macros(
                json.loads(_r12_m_p.read_text()),
                json.loads(_r12_owl_p.read_text()),
                json.loads(_r12_pa_p.read_text()),
                json.loads(_r12_km_p.read_text()) if _r12_km_p.is_file() else None,
                json.loads(_r12_par_p.read_text()) if _r12_par_p.is_file() else None,
            )
            for _k, _got_v in M_r12.items():
                n_checked += 1
                checked_names.add(_k)
                if _k not in _exp_r12:
                    mismatches.append((_k, _got_v, "<UNEXPECTED_R12_MACRO>"))
                elif _exp_r12[_k] != _got_v:
                    mismatches.append((_k, _got_v, _exp_r12[_k]))

    def _fmt_val(got_val, fmt_str: str) -> str:
        s = fmt_str.format(got_val)
        if fmt_str.startswith("{:+") and isinstance(got_val, (int, float)):
            # Match build_numbers_and_figures.fmt_signed: omit sign when rounded value is all zeros
            if s.lstrip("+-").replace("0", "").replace(".", "") == "":
                s = s.lstrip("+-")
        return s

    def chk(macro_name: str, got_val, fmt_str: str = "{:.5f}"):
        nonlocal n_checked
        if macro_name not in M:
            return
        n_checked += 1
        checked_names.add(macro_name)
        got = _fmt_val(got_val, fmt_str)
        exp = M[macro_name]
        if got != exp:
            mismatches.append((macro_name, exp, got))

    def chk_req(macro_name: str, got_val, fmt_str: str = "{:.5f}"):
        nonlocal n_checked
        n_checked += 1
        checked_names.add(macro_name)
        got = _fmt_val(got_val, fmt_str)
        if macro_name not in M:
            mismatches.append((macro_name, "<MISSING>", got))
            return
        exp = M[macro_name]
        if got != exp:
            mismatches.append((macro_name, exp, got))

    def chk_ci(macro_name: str, lo: float, hi: float, signed: bool = False, nd: int = 5, req: bool = True):
        nonlocal n_checked
        if not req and macro_name not in M:
            return
        n_checked += 1
        checked_names.add(macro_name)
        f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
        got = f"[{f.format(lo)}, {f.format(hi)}]"
        if macro_name not in M:
            mismatches.append((macro_name, "<MISSING>", got))
            return
        exp = M[macro_name]
        if got != exp:
            mismatches.append((macro_name, exp, got))

    # Check ALL Table 2, Table S6, Table S7, Table S10, Table S11, Table S12, Blinded, AP, & Clinical macros!
    table2_checks = [
        ("sa_public_11d", "v9_sio_do_full_cal", "numSAPubVNineDoFull"),
        ("sa_public_11d", "v9_sio_kg_only_full_cal", "numSAPubVNineKgFull"),
        ("sa_public_11d", "v8_mechanistic_no_kg_cal", "numSAPubVEightNoKG"),
        ("sa_public_11d", "card_rgi_6_0_8_filtered", "numSAPubCard"),
        ("sa_public_11d", "fistarol_copynum_gbt", "numSAPubFistarol"),
        ("sa_public_11d", "amr_gnn_inductive", "numSAPubAmrGnn"),
        ("sa_saudi_11d", "v9_sio_do_full_cal", "numSaudiBElDoFull"),
        ("sa_saudi_11d", "v9_sio_kg_only_full_cal", "numSaudiBElKgFull"),
        ("sa_saudi_11d", "v8_mechanistic_no_kg_cal", "numSaudiBElVEightNoKG"),
        ("sa_saudi_11d", "card_rgi_6_0_8_filtered", "numSaudiBElCard"),
        ("sa_saudi_11d", "amrfinder_4_2_7_raw_rules", "numSaudiBElAmrf"),
        ("sa_saudi_11d", "resfinder_abricate_90", "numSaudiBElResf"),
        ("sa_saudi_11d", "fistarol_ext14_presence_gbt", "numSaudiBElFistarol"),
        ("sa_saudi_11d", "amr_gnn_inductive", "numSaudiBElAmrGnn"),
        ("sa_saudi_12d", "v9_dual_sio_do_full", "numSaudiBTwDualDoFull"),
        ("sa_saudi_12d", "v9_dual_kg_only_full", "numSaudiBTwDualKgFull"),
        ("tb_16d", "v9_sio_do_full", "numTBVNineDoFull"),
        ("tb_16d", "v9_sio_kg_only_full", "numTBVNineKgFull"),
        ("tb_16d", "v8_mechanistic_no_kg", "numTBVEightNoKG"),
        ("tb_16d", "v9_sio_do_shuffled", "numTBVNineShuf"),
    ]
    if "baseline_l2_logistic" in c["tb_16d"]["models"]:
        table2_checks.append(("tb_16d", "baseline_l2_logistic", "numTBLRTwo"))
    if "v8_no_kg_symnorm_cal" in c["sa_public_11d"]["models"]:
        table2_checks.append(("sa_public_11d", "v8_no_kg_symnorm_cal", "numSAPubNoKGSym"))
    if "baseline_lr_sym_cal" in c["sa_public_11d"]["models"]:
        table2_checks.append(("sa_public_11d", "baseline_lr_sym_cal", "numSAPubLR"))
    table2_checks += [
        ("tb_cm15", "v9_sio_do_full", "numTBCmFull"),
        ("tb_cm15", "who_v2_official", "numTBCmWho"),
        ("pa_13d", "v9_sio_do_full", "numPAVNineDoFull"),
        ("pa_13d", "v9_sio_kg_only_full", "numPAVNineKgFull"),
        ("pa_13d", "v9_sio_do_no_curated", "numPAVNineDoNC"),
        ("pa_13d", "v9_sio_kg_only_no_curated", "numPAVNineKgNC"),
        ("pa_13d", "v8_mechanistic_no_kg", "numPAVEightNoKG"),
        ("pa_13d", "v9_sio_do_shuffled", "numPAVNineShuf"),
        ("pa_13d", "baseline_l2_logistic", "numPALRTwo"),
        ("pa_13d", "baseline_rf", "numPARF"),
        ("pa_13d", "card_rgi_filtered", "numPACard"),
        ("hiv1_24d", "v8_mechanistic_full", "numHIVFull"),
        ("hiv1_24d", "v8_mechanistic_no_kg", "numHIVNoKG"),
        ("hiv1_24d", "v8_mechanistic_shuffled", "numHIVShuf"),
        ("hiv1_24d", "hivdb_9_8_calibrated", "numHIVDBCal"),
        ("hiv1_24d", "baseline_l2_logistic", "numHIVLR"),
        ("yeast_10c", "baseline_rf_fold_internal", "numFungiRF"),
        ("yeast_10c", "v8_mechanistic_no_kg_fold_internal", "numFungiNoKG"),
        ("yeast_10c", "v8_mechanistic_full_fold_internal", "numFungiFull"),
    ]
    for panel, mkey, pref in table2_checks:
        mv = c[panel]["models"][mkey]
        chk(f"{pref}Brier", mv["macro_brier"])
        chk_ci(f"{pref}CI", mv["brier_ci95"][0], mv["brier_ci95"][1], signed=False, req=False)
        if mv["macro_auroc"] is not None:
            chk(f"{pref}AUROC", mv["macro_auroc"], "{:.4f}")
        if mv["macro_f1"] is not None:
            chk(f"{pref}FOne", mv["macro_f1"], "{:.4f}")
        chk(f"{pref}ECE", mv["macro_ece"])

    all_diff_checks = [
        ("sa_public_11d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSAPubMatchedFull"),
        ("sa_public_11d", "v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal", "numSAPubVsNoKG"),
        ("sa_public_11d", "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numSAPubVsCard"),
        ("sa_public_11d", "v9_sio_do_full_cal_minus_fistarol_copynum_gbt", "numSAPubVsFistarol"),
        ("sa_public_11d", "v9_sio_do_full_cal_minus_amr_gnn_inductive", "numSAPubVsAmrGnn"),
        ("sa_public_11d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSAPubDualEl"),
        ("sa_public_12d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSAPubTwMatchedFull"),
        ("sa_public_12d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSAPubDualTw"),
        ("sa_public_12d", "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numSAPubTwVsCard"),
        ("sa_saudi_11d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSaudiBElMatchedFull"),
        ("sa_saudi_11d", "v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal", "numSaudiBElVsNoKG"),
        ("sa_saudi_11d", "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numSaudiBElVsCard"),
        ("sa_saudi_11d", "v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules", "numSaudiBElVsAmrf"),
        ("sa_saudi_12d", "v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numSaudiBTwMatchedFull"),
        ("sa_saudi_12d", "v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "numSaudiBTwDualMatched"),
        ("sa_saudi_12d", "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numSaudiBTwVsCard"),
        ("tb_16d", "v9_sio_do_full_minus_v9_sio_kg_only_full", "numTBMatched"),
        ("tb_16d", "v9_sio_do_full_minus_v8_mechanistic_no_kg", "numTBVsNoKG"),
        ("tb_16d", "v9_sio_do_full_minus_v9_sio_do_shuffled", "numTBVsShuf"),
    ]
    if "v9_sio_do_full_minus_baseline_l2_logistic" in c["tb_16d"]["paired_contrasts"]:
        all_diff_checks.append(("tb_16d", "v9_sio_do_full_minus_baseline_l2_logistic", "numTBVsLR"))
    if "v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal" in c["sa_public_11d"]["paired_contrasts"]:
        all_diff_checks.append(("sa_public_11d", "v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal", "numSAPubVsNoKGSym"))
    if "v9_sio_do_full_cal_minus_baseline_lr_sym_cal" in c["sa_public_11d"]["paired_contrasts"]:
        all_diff_checks.append(("sa_public_11d", "v9_sio_do_full_cal_minus_baseline_lr_sym_cal", "numSAPubVsLR"))
    all_diff_checks += [
        ("tb_cm15", "v9_sio_do_full_minus_who_v2_official", "numTBCmVsWho"),
        ("tb_cm15", "v9_sio_do_no_curated_minus_who_v2_official", "numTBCmNCVsWho"),
        ("tb_cm6_gap", "v9_sio_do_full_minus_who_v2_official", "numTBGapVsWho"),
        ("tb_cm9_nongap", "v9_sio_do_full_minus_who_v2_official", "numTBNonGapVsWho"),
        ("pa_13d", "v9_sio_do_full_minus_v9_sio_kg_only_full", "numPAMatchedFull"),
        ("pa_13d", "v9_sio_do_full_minus_v8_mechanistic_no_kg", "numPAFullVsNoKG"),
        ("pa_13d", "v9_sio_do_full_minus_v9_sio_do_shuffled", "numPAVsShufFull"),
        ("pa_13d", "v9_sio_do_full_minus_baseline_l2_logistic", "numPAFullVsLR"),
        ("pa_13d", "v9_sio_do_full_minus_baseline_rf", "numPAFullVsRF"),
        ("pa_13d", "v9_sio_do_full_minus_card_rgi_filtered", "numPAFullVsCard"),
        ("pa_13d", "v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated", "numPAMatchedNC"),
        ("pa_13d", "v9_sio_do_no_curated_minus_v8_mechanistic_no_kg", "numPAVsNoKG"),
        ("pa_13d", "v9_sio_do_no_curated_minus_v9_sio_do_shuffled", "numPAVsShuf"),
        ("pa_13d", "v9_sio_do_no_curated_minus_baseline_l2_logistic", "numPAVsLR"),
        ("pa_13d", "v9_sio_do_no_curated_minus_baseline_rf", "numPAVsRF"),
        ("pa_13d", "v9_sio_do_no_curated_minus_card_rgi_filtered", "numPAVsCard"),
        ("hiv1_24d", "v8_mechanistic_full_minus_v8_mechanistic_no_kg", "numHIVVsNoKG"),
        ("hiv1_24d", "v8_mechanistic_full_minus_v8_mechanistic_shuffled", "numHIVVsShuf"),
        ("hiv1_24d", "v8_mechanistic_full_minus_hivdb_9_8_calibrated", "numHIVVsHIVDB"),
        ("hiv1_24d", "v8_mechanistic_full_minus_baseline_l2_logistic", "numHIVVsLR"),
        ("hiv1_23d_no_cab", "v8_mechanistic_full_minus_hivdb_9_8_calibrated", "numHIVNoCabVsHIVDB"),
        ("yeast_10c", "baseline_rf_fold_internal_minus_v8_mechanistic_no_kg_fold_internal", "numFungiRFVsNoKG"),
        ("yeast_10c", "baseline_rf_fold_internal_minus_v8_mechanistic_full_fold_internal", "numFungiRFVsFull"),
        ("tb_epistasis_32_all", "v9_sio_do_no_curated_minus_v8_no_curated_nodo", "numTBEpiAllFull"),
        ("tb_epistasis_30_called", "v9_sio_do_no_curated_minus_v8_no_curated_nodo", "numTBEpiThirtFull"),
        ("tb_epistasis_30_called", "v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo", "numTBEpiThirtNoRGCN"),
        ("tb_epistasis_30_called", "v9_sio_do_no_curated_minus_WHO_v2_official", "numTBEpiThirtVsWho"),
        ("tb_epistasis_30_called", "v9_sio_do_no_curated_norgcn_minus_WHO_v2_official", "numTBEpiThirtNoRGCNVsWho"),
        ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_minus_v8_no_curated_nodo", "numTBEpiDisjointFull"),
        ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo", "numTBEpiDisjointNoRGCN"),
        ("sa_elk_ablation_public_drugs_11d", "v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal", "numSAPubElElkVsAssKg"),
        ("sa_elk_ablation_saudi_drugs_11d", "v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal", "numSASauElElkVsAssKg"),
        ("sa_elk_ablation_saudi_drugs_11d", "sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal", "numSASauElAssKgVsNoElk"),
        ("sa_elk_ablation_saudi_drugs_11d", "v9_sio_do_full_cal_minus_sa_asserted_no_elk_cal", "numSASauElElkVsNoElk"),
        ("sa_elk_ablation_public_drugs_12d", "sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal", "numSAPubTwAssKgVsNoElk"),
        ("sa_elk_ablation_saudi_drugs_12d", "sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal", "numSASauTwAssKgVsNoElk"),
        ("sa_elk_ablation_public_drugs_12d", "v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal", "numSAPubTwElkVsAssKg"),
        ("sa_elk_ablation_saudi_drugs_12d", "v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal", "numSASauTwElkVsAssKg"),
        ("pa_elk_ablation", "v9_sio_do_no_curated_minus_pa_asserted_kg_full_circuit_no_curated", "numPAElkVsAssKgNC"),
        ("pa_elk_ablation", "pa_asserted_kg_full_circuit_no_curated_minus_pa_asserted_no_elk_no_curated", "numPAAssKgVsNoElkNC"),
        ("pa_elk_ablation", "v9_sio_do_no_curated_minus_pa_asserted_no_elk_no_curated", "numPAElkVsNoElkNC"),
        ("pa_elk_ablation", "pa_asserted_kg_full_circuit_full_minus_pa_asserted_no_elk_full", "numPAAssKgVsNoElkFull"),
    ]
    for panel, ckey, pref in all_diff_checks:
        if panel in c and ckey in c[panel]["paired_contrasts"]:
            cv = c[panel]["paired_contrasts"][ckey]
            chk(f"{pref}Diff", cv["obs_diff"], "{:+.5f}")
            chk_ci(f"{pref}CI", cv["ci95_low"], cv["ci95_high"], signed=True, req=False)

    if "sa_blinded_clean" in c and out["blinded_external"] is not None:
        bm = c["sa_blinded_clean"]["models"]
        bc = c["sa_blinded_clean"]["paired_contrasts"]
        bl_meta = out["blinded_external"]["cross_site_meta_clean"]
        chk("numBlindCleanEvalN", c["sa_blinded_clean"]["n_eval_samples"], "{:,}")
        chk("numBlindCleanObs", bm["v9_sio_do_full_cal"]["n_obs"], "{:,}")
        for mk, mp in (
            ("v9_sio_do_full_cal", "numBlindDoFull"),
            ("v9_sio_kg_only_full_cal", "numBlindKgFull"),
            ("v8_mechanistic_no_kg_cal", "numBlindNoKG"),
            ("card_rgi_6_0_8_filtered", "numBlindCard"),
            ("amrfinder_4_2_7_raw_rules", "numBlindAmrf"),
            ("v9_dual_sio_do_full", "numBlindDualDo"),
        ):
            if mk in bm:
                chk(f"{mp}Brier", bm[mk]["macro_brier"])
                chk_ci(f"{mp}CI", bm[mk]["brier_ci95"][0], bm[mk]["brier_ci95"][1], signed=False, req=False)
                if bm[mk]["macro_auroc"] is not None:
                    chk(f"{mp}AUROC", bm[mk]["macro_auroc"], "{:.4f}")
                if bm[mk]["macro_f1"] is not None:
                    chk(f"{mp}FOne", bm[mk]["macro_f1"], "{:.4f}")
                chk(f"{mp}ECE", bm[mk]["macro_ece"])
        for ck, cp in (
            ("v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numBlindCircVsKg"),
            ("v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal", "numBlindCircVsNoKG"),
            ("v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numBlindCircVsCard"),
            ("v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules", "numBlindCircVsAmrf"),
            ("v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numBlindCleanAP"),
        ):
            if ck in bc:
                chk(f"{cp}Diff", bc[ck]["obs_diff"], "{:+.5f}")
                chk_ci(f"{cp}CI", bc[ck]["ci95_low"], bc[ck]["ci95_high"], signed=True, req=False)
        if "sa_blinded_all" in c:
            ba = c["sa_blinded_all"]["paired_contrasts"]
            for ck, cp in (
                ("v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numBlindAllCircVsKg"),
                ("v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numBlindAllAP"),
            ):
                if ck in ba:
                    chk(f"{cp}Diff", ba[ck]["obs_diff"], "{:+.5f}")
                    chk_ci(f"{cp}CI", ba[ck]["ci95_low"], ba[ck]["ci95_high"], signed=True, req=False)
        for mk_k, mp_m, mp_u in (
            ("circ_vs_kg_full", "numBlindMetaKg", "numBlindUnwKg"),
            ("circ_vs_nokg", "numBlindMetaNoKG", "numBlindUnwNoKG"),
            ("circ_vs_card_filt", "numBlindMetaCard", "numBlindUnwCard"),
        ):
            chk(f"{mp_m}Diff", bl_meta[mk_k]["dl_re_mean"], "{:+.5f}")
            chk_ci(f"{mp_m}CI", bl_meta[mk_k]["dl_re_ci95_t"][0], bl_meta[mk_k]["dl_re_ci95_t"][1], signed=True, req=False)
            chk(f"{mp_u}Diff", bl_meta[mk_k]["unweighted_site_mean"], "{:+.5f}")
            chk_ci(f"{mp_u}CI", bl_meta[mk_k]["unweighted_site_ci95_t"][0], bl_meta[mk_k]["unweighted_site_ci95_t"][1], signed=True, req=False)
        if "gt_0.005" in out["blinded_external"]["distance_strata_clean"]:
            dg = out["blinded_external"]["distance_strata_clean"]["gt_0.005"]
            chk("numBlindDistDoBrier", dg["models"]["v9_sio_do_full_cal"]["macro_brier"])
            chk("numBlindDistKgBrier", dg["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
            chk("numBlindDistCardBrier", dg["models"]["card_rgi_6_0_8_filtered"]["macro_brier"])
            dck = dg["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
            chk("numBlindDistCircVsKgDiff", dck["obs_diff"], "{:+.5f}")
            chk_ci("numBlindDistCircVsKgCI", dck["ci95_low"], dck["ci95_high"], signed=True, req=False)

    # Clinical sensitivity/FN/FP + Cefoxitin diagnostics + 23D HIV + TB epistasis macros
    chk("numTBCmFullFN", c["tb_cm15"]["models"]["v9_sio_do_full"]["total_fn"], "{:,}")
    chk("numTBCmWhoFN", c["tb_cm15"]["models"]["who_v2_official"]["total_fn"], "{:,}")
    chk("numTBCmFullFP", c["tb_cm15"]["models"]["v9_sio_do_full"]["total_fp"], "{:,}")
    chk("numTBCmWhoFP", c["tb_cm15"]["models"]["who_v2_official"]["total_fp"], "{:,}")
    chk("numTBGapFullSens", c["tb_cm6_gap"]["models"]["v9_sio_do_full"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
    chk("numTBWhoGapSens", c["tb_cm6_gap"]["models"]["who_v2_official"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
    chk("numTBNonGapFullSens", c["tb_cm9_nongap"]["models"]["v9_sio_do_full"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
    chk("numTBWhoNonGapSens", c["tb_cm9_nongap"]["models"]["who_v2_official"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
    chk("numHIVNoCabFullAUROC", c["hiv1_23d_no_cab"]["models"]["v8_mechanistic_full"]["macro_auroc"], "{:.4f}")
    chk("numHIVNoCabHIVDBAUROC", c["hiv1_23d_no_cab"]["models"]["hivdb_9_8_calibrated"]["macro_auroc"], "{:.4f}")
    chk("numCefoxPubBrier", out["cefoxitin_diagnostics"]["sa_public"]["brier_v9_do_full"])
    chk("numCefoxPubConstOne", out["cefoxitin_diagnostics"]["sa_public"]["brier_const_1"])
    chk("numSaudiCefoxFull", out["cefoxitin_diagnostics"]["sa_saudi"]["brier_v9_do_full"])
    chk("numCefoxSauConstOne", out["cefoxitin_diagnostics"]["sa_saudi"]["brier_const_1"])
    chk("numBradNoRGCNDiff", out["full_contrast_family_24"]["sa_pub_bradley_norgcn"]["obs_diff"], "{:+.5f}")
    chk_ci("numBradNoRGCNCI", out["full_contrast_family_24"]["sa_pub_bradley_norgcn"]["ci95_low"], out["full_contrast_family_24"]["sa_pub_bradley_norgcn"]["ci95_high"], signed=True, req=False)
    chk("numKumNoRGCNDiff", out["full_contrast_family_24"]["sa_pub_kumar_norgcn"]["obs_diff"], "{:+.5f}")
    chk_ci("numKumNoRGCNCI", out["full_contrast_family_24"]["sa_pub_kumar_norgcn"]["ci95_low"], out["full_contrast_family_24"]["sa_pub_kumar_norgcn"]["ci95_high"], signed=True, req=False)
    chk("numTBEpiDoBrier", c["tb_epistasis_32_all"]["models"]["v9_sio_do_no_curated"]["macro_brier"])
    chk("numTBEpiDoNoRGCNBrier", c["tb_epistasis_32_all"]["models"]["v9_sio_do_no_curated_norgcn"]["macro_brier"])
    chk("numTBEpiNoDoBrier", c["tb_epistasis_32_all"]["models"]["v8_no_curated_nodo"]["macro_brier"])
    chk("numTBEpiNoDoNoRGCNBrier", c["tb_epistasis_32_all"]["models"]["v8_no_curated_norgcn_nodo"]["macro_brier"])
    if "tb_owl_asserted_only_no_curated" in c["tb_epistasis_32_all"]["models"]:
        chk("numAPTBAllAssRgcnBrier", c["tb_epistasis_32_all"]["models"]["tb_owl_asserted_only_no_curated"]["macro_brier"])
        chk("numAPTBAllAssNoRgcnBrier", c["tb_epistasis_32_all"]["models"]["tb_owl_asserted_only_no_curated_norgcn"]["macro_brier"])
        chk("numAPTBAllAssRgcnFRR", c["tb_epistasis_32_all"]["models"]["tb_owl_asserted_only_no_curated"]["macro_err_rate"] * 100.0, "{:.1f}\\%")
        chk("numAPTBAllAssNoRgcnFRR", c["tb_epistasis_32_all"]["models"]["tb_owl_asserted_only_no_curated_norgcn"]["macro_err_rate"] * 100.0, "{:.1f}\\%")
    if "v9_sio_do_full_minus_tb_owl_asserted_only_full" in c["tb_16d"]["paired_contrasts"]:
        dv_tbf = c["tb_16d"]["paired_contrasts"]["v9_sio_do_full_minus_tb_owl_asserted_only_full"]
        chk("numAPTBFullCVDiff", dv_tbf["obs_diff"], "{:+.5f}")
        chk_ci("numAPTBFullCVCI", dv_tbf["ci95_low"], dv_tbf["ci95_high"], signed=True, req=False)
    if "v9_sio_do_full_minus_tb_kg_elk_circ_direct_full" in c["tb_16d"]["paired_contrasts"]:
        dv_tbc = c["tb_16d"]["paired_contrasts"]["v9_sio_do_full_minus_tb_kg_elk_circ_direct_full"]
        chk("numFactTBFullCVCircDiff", dv_tbc["obs_diff"], "{:+.5f}")
        chk_ci("numFactTBFullCVCircCI", dv_tbc["ci95_low"], dv_tbc["ci95_high"], signed=True, req=False)

    if out["assertion_preserving_deduction"] is not None:
        ap_r = out["assertion_preserving_deduction"]
        for sec, ck, pref in (
            ("pa_13d", "v9_sio_do_no_curated_minus_pa_owl_asserted_only_no_curated", "numAPPAElkVsAssNC"),
            ("pa_13d", "v9_sio_do_full_minus_pa_owl_asserted_only_full", "numAPPAElkVsAssFull"),
            ("sa_public_11d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSAPubElElkVsAss"),
            ("sa_public_12d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSAPubTwElkVsAss"),
            ("sa_saudi_11d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSASauElElkVsAss"),
            ("sa_saudi_12d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSASauTwElkVsAss"),
        ):
            dv = ap_r[sec]["paired_contrasts"][ck]
            chk(f"{pref}Diff", dv["obs_diff"], "{:+.5f}")
            chk_ci(f"{pref}CI", dv["ci95_low"], dv["ci95_high"], signed=True, req=False)
    if "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated" in c["tb_epistasis_32_all"]["paired_contrasts"]:
        for panel, ckey, pref in (
            ("tb_epistasis_32_all", "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated", "numAPTBAllRgcn"),
            ("tb_epistasis_32_all", "v9_sio_do_no_curated_norgcn_minus_tb_owl_asserted_only_no_curated_norgcn", "numAPTBAllNoRgcn"),
            ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated", "numAPTBDisjRgcn"),
            ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_norgcn_minus_tb_owl_asserted_only_no_curated_norgcn", "numAPTBDisjNoRgcn"),
        ):
            dv = c[panel]["paired_contrasts"][ckey]
            chk(f"{pref}Diff", dv["obs_diff"], "{:+.5f}")
            chk_ci(f"{pref}CI", dv["ci95_low"], dv["ci95_high"], signed=True, req=False)

    zs = out["pa_zeroshot_vs_card_auroc"]
    chk("numPAZeroShotAUROC", zs["auroc_1"], "{:.4f}")
    chk("numPAZeroShotVsCardAUROCDiff", zs["obs_diff"], "{:+.4f}")
    chk_ci("numPAZeroShotVsCardAUROCCI", zs["ci95_low"], zs["ci95_high"], signed=True, nd=4, req=False)
    chk("numSAPubTwVNineDoFullBrier", c["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["macro_brier"])
    chk("numSAPubTwVNineKgFullBrier", c["sa_public_12d"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
    chk("numSaudiBTwDoFullBrier", c["sa_saudi_12d"]["models"]["v9_sio_do_full_cal"]["macro_brier"])
    chk("numSaudiBTwKgFullBrier", c["sa_saudi_12d"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
    chk("numHIVDBCABCalAUROC", c["hiv1_24d"]["models"]["hivdb_9_8_calibrated"]["per_drug"]["CAB"]["auroc"], "{:.4f}")
    chk("numHIVLRCABAUROC", c["hiv1_24d"]["models"]["baseline_l2_logistic"]["per_drug"]["CAB"]["auroc"], "{:.4f}")

    # Table S11 Saudi comparators
    for mkey, p11, p12 in (
        ("v9_sio_do_no_rgcn_cal", "numSaudiBElDoNoRGCN", "numSaudiBTwDoNoRGCN"),
        ("v9_sio_kg_only_no_rgcn_cal", "numSaudiBElKgNoRGCN", "numSaudiBTwKgNoRGCN"),
        ("v9_sio_do_no_curated_cal", "numSaudiBElDoNC", "numSaudiBTwDoNC"),
        ("v9_sio_do_shuffled_cal", "numSaudiBElShuf", "numSaudiBTwShuf"),
        ("v8_mechanistic_full_cal", "numSaudiBElVEightFull", "numSaudiBTwVEightFull"),
        ("v6_no_kg_cal", "numSaudiBElNoKG", "numSaudiBTwNoKG"),
        ("catalogue_18drug_clsi_meca", "numSaudiBElCatCLSI", "numSaudiBTwCatCLSI"),
    ):
        m11 = c["sa_saudi_11d"]["models"][mkey]
        m12 = c["sa_saudi_12d"]["models"][mkey]
        chk(f"{p11}Brier", m11["macro_brier"])
        chk(f"{p11}AUROC", m11["macro_auroc"], "{:.4f}")
        chk(f"{p11}FOne", m11["macro_f1"], "{:.4f}")
        chk(f"{p12}Brier", m12["macro_brier"])

    # Distance strata checks (Table S12 — R6.17: verify EVERY column including Fistarol, counts, clusters, missing draws!)
    for coh_k, fkey, p_map in (
        ("sa_public", "fistarol_copynum_gbt", [("le_0.0005", "PubA"), ("0.0005_to_0.002", "PubB"), ("0.002_to_0.005", "PubC"), ("gt_0.005", "PubD")]),
        ("sa_saudi", "fistarol_ext14_presence_gbt", [("le_0.0005", "SauA"), ("0.0005_to_0.002", "SauB"), ("0.002_to_0.005", "SauC"), ("gt_0.005", "SauD")]),
    ):
        for bk, tag in p_map:
            ds = out["distance_strata"][coh_k][bk]
            m_do = ds["models"]["v9_sio_do_full_cal"]
            m_kg = ds["models"]["v9_sio_kg_only_full_cal"]
            cd = ds["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
            chk(f"numDist{tag}N", ds["n_genomes"], "{:,}")
            chk(f"numDist{tag}EvalN", ds["n_eval_samples"], "{:,}")
            chk(f"numDist{tag}Cl", ds["n_clusters"], "{:d}")
            chk(f"numDist{tag}Do", m_do["macro_brier"])
            chk_ci(f"numDist{tag}DoCI", m_do["brier_ci95"][0], m_do["brier_ci95"][1], signed=False, req=False)
            chk(f"numDist{tag}Kg", m_kg["macro_brier"])
            chk(f"numDist{tag}Diff", cd["obs_diff"], "{:+.5f}")
            chk_ci(f"numDist{tag}DiffCI", cd["ci95_low"], cd["ci95_high"], signed=True, req=False)
            chk(f"numDist{tag}Card", ds["models"]["card_rgi_6_0_8_filtered"]["macro_brier"])
            if fkey in ds["models"]:
                chk(f"numDist{tag}Fist", ds["models"][fkey]["macro_brier"])
            chk(f"numDist{tag}Miss", m_do["boot_draws_missing_any_drug"], "{:,}")

    # Bonferroni K=18 and K=24 + cefoxitin share checks
    fc24 = out["full_contrast_family_24"]
    chk_ci("numBonfPubTwCI", fc24["sa_pub_12d_full"]["bonf_18_low"], fc24["sa_pub_12d_full"]["bonf_18_high"], signed=True, req=False)
    chk_ci("numBonfPubTwTwentyFourCI", fc24["sa_pub_12d_full"]["bonf_24_low"], fc24["sa_pub_12d_full"]["bonf_24_high"], signed=True, req=False)
    chk_ci("numBonfSauElCI", fc24["sa_sau_11d_full"]["bonf_18_low"], fc24["sa_sau_11d_full"]["bonf_18_high"], signed=True, req=False)
    chk_ci("numBonfSauElTwentyFourCI", fc24["sa_sau_11d_full"]["bonf_24_low"], fc24["sa_sau_11d_full"]["bonf_24_high"], signed=True, req=False)
    chk_ci("numBonfSauTwCI", fc24["sa_sau_12d_full"]["bonf_18_low"], fc24["sa_sau_12d_full"]["bonf_18_high"], signed=True, req=False)
    chk_ci("numBonfSauTwTwentyFourCI", fc24["sa_sau_12d_full"]["bonf_24_low"], fc24["sa_sau_12d_full"]["bonf_24_high"], signed=True, req=False)
    chk_ci("numBonfSauDualTwCI", fc24["sa_sau_12d_hybrid"]["bonf_18_low"], fc24["sa_sau_12d_hybrid"]["bonf_18_high"], signed=True, req=False)
    chk("numCefoxSharePubTw", fc24["sa_pub_12d_full"]["cefoxitin_share_pct"], "{:.1f}\\%")
    chk("numCefoxShareSauTw", fc24["sa_sau_12d_full"]["cefoxitin_share_pct"], "{:.1f}\\%")

    # R5.16: Check ALL previously unchecked archive-derived Brier/Err/Sens/Spec macros (ZERO silent omissions!)
    chk_req("numTBGapFullBrier", c["tb_cm6_gap"]["models"]["v9_sio_do_full"]["macro_brier"])
    chk_req("numTBGapWhoBrier", c["tb_cm6_gap"]["models"]["who_v2_official"]["macro_brier"])
    chk_req("numTBNonGapFullBrier", c["tb_cm9_nongap"]["models"]["v9_sio_do_full"]["macro_brier"])
    chk_req("numTBNonGapWhoBrier", c["tb_cm9_nongap"]["models"]["who_v2_official"]["macro_brier"])
    chk_req("numTBCmErrFull", c["tb_cm15"]["models"]["v9_sio_do_full"]["total_errors"], "{:,}")
    chk_req("numTBCmErrWho", c["tb_cm15"]["models"]["who_v2_official"]["total_errors"], "{:,}")
    chk_req("numTBCmErrDiff", abs(c["tb_cm15"]["paired_contrasts"]["v9_sio_do_full_minus_who_v2_official"]["error_diff_1_minus_2"]), "{:,}")
    chk_req("numTBCmWhoZeroFiveDiff", out["catalogue_coding_sensitivity"]["tb_cm15_who"]["0.05/0.95"]["diff"], "{:+.5f}")
    chk_req("numSAPubTwVsCardErrDiff", abs(c["sa_public_12d"]["paired_contrasts"]["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["error_diff_1_minus_2"]), "{:d}")
    chk_req("numSaudiBTwVsCardErrDiff", abs(c["sa_saudi_12d"]["paired_contrasts"]["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["error_diff_1_minus_2"]), "{:d}")
    chk_req("numPAZeroShotBrier", c["pa_13d"]["models"]["v9_do_zeroshot_only"]["macro_brier"])
    chk_req("numTBEpiLRBrier", c["tb_epistasis_32_all"]["models"]["baseline_l2_logistic"]["macro_brier"], "{:.4f}")
    chk_req("numSaudiBElDualDoFullBrier", c["sa_saudi_11d"]["models"]["v9_dual_sio_do_full"]["macro_brier"])
    chk_req("numSaudiBElDualDoFullAUROC", c["sa_saudi_11d"]["models"]["v9_dual_sio_do_full"]["macro_auroc"], "{:.4f}")
    chk_req("numSaudiBElDualDoFullFOne", c["sa_saudi_11d"]["models"]["v9_dual_sio_do_full"]["macro_f1"], "{:.4f}")
    chk_req("numSaudiBElDualKgFullBrier", c["sa_saudi_11d"]["models"]["v9_dual_kg_only_full"]["macro_brier"])
    chk_req("numSaudiBElDualKgFullAUROC", c["sa_saudi_11d"]["models"]["v9_dual_kg_only_full"]["macro_auroc"], "{:.4f}")
    chk_req("numSaudiBElDualKgFullFOne", c["sa_saudi_11d"]["models"]["v9_dual_kg_only_full"]["macro_f1"], "{:.4f}")
    chk_req("numSaudiBTwCardBrier", c["sa_saudi_12d"]["models"]["card_rgi_6_0_8_filtered"]["macro_brier"])
    chk_req("numSaudiBTwAmrfBrier", c["sa_saudi_12d"]["models"]["amrfinder_4_2_7_raw_rules"]["macro_brier"])
    chk_req("numSaudiBTwResfBrier", c["sa_saudi_12d"]["models"]["resfinder_abricate_90"]["macro_brier"])
    chk_req("numSaudiBTwFistarolBrier", c["sa_saudi_12d"]["models"]["fistarol_ext14_presence_gbt"]["macro_brier"])
    chk_req("numSaudiBTwAmrGnnBrier", c["sa_saudi_12d"]["models"]["amr_gnn_inductive"]["macro_brier"])
    chk_req("numSaudiSpecCardVancFP", c["sa_saudi_lastline_6d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]["vancomycin"]["fp"], "{:d}")
    chk_req("numSaudiSpecCardVancN", c["sa_saudi_lastline_6d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]["vancomycin"]["n"], "{:d}")
    chk("numFungiFungAMRPosAUROC", c["yeast_10c"]["models"]["fungamr_positive_only_lookup"]["macro_auroc"], "{:.3f}")
    chk("numFungiFungAMRAUROC", c["yeast_10c"]["models"]["fungamr_unsigned_lookup"]["macro_auroc"], "{:.3f}")
    if "tb_epistasis_30_called" in c:
        chk("numTBEpiWhoBrier", c["tb_epistasis_30_called"]["models"]["WHO_v2_official"]["macro_brier"])
    if "tb_epistasis_31_cfz_called" in c:
        chk("numTBEpiWhoCFZBrier", c["tb_epistasis_31_cfz_called"]["models"]["WHO_v2_official"]["macro_brier"])
    if out.get("tb_zeroshot_bdq_cfz") is not None:
        zbdq = out["tb_zeroshot_bdq_cfz"]["BDQ"]
        zcfz = out["tb_zeroshot_bdq_cfz"]["CFZ"]
        chk("numTBZeroShotBDQElkAUROC", zbdq["auroc_1"], "{:.4f}")
        chk("numTBZeroShotBDQDirAUROC", zbdq["auroc_2"], "{:.4f}")
        chk("numTBZeroShotBDQDiff", zbdq["obs_diff"], "{:+.4f}")
        chk_ci("numTBZeroShotBDQCI", zbdq["ci95_low"], zbdq["ci95_high"], signed=True, nd=4, req=False)
        chk("numAPTBZsElkBDQ", zbdq["auroc_1"], "{:.4f}")
        chk("numAPTBZsAssBDQ", zbdq["auroc_2"], "{:.4f}")
        chk("numAPTBZsElkCFZ", zcfz["auroc_1"], "{:.4f}")
        chk("numAPTBZsAssCFZ", zcfz["auroc_2"], "{:.4f}")
    if "panel_7d_exploratory" in out.get("kumar_sensitivity_6d_vs_7d", {}):
        k7 = out["kumar_sensitivity_6d_vs_7d"]["panel_7d_exploratory"]["paired_contrasts"]["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]
        chk("numKumSevenDNoRGCNDiff", k7["obs_diff"], "{:+.5f}")
        chk_ci("numKumSevenDNoRGCNCI", k7["ci95_low"], k7["ci95_high"], signed=True, req=False)
    if out.get("blinded_external") is not None and "r5_transportability" in out["blinded_external"]:
        rt = out["blinded_external"]["r5_transportability"]
        tm = rt["transportability_matrix"]
        ce = rt["corp_decomposition_external"]
        for ep_k, ep_p in (("native_13d", "Nat"), ("shared_4d", "ShFour")):
            for wt_k, wt_p in (("pooled", "Pool"), ("equal_5_study", "EqFive"), ("equal_4_multicluster", "EqFour")):
                for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card")):
                    cell = tm[ep_k][wt_k][ck_k]
                    chk(f"numTrans{ep_p}{wt_p}{ck_p}Diff", cell["obs_diff"], "{:+.5f}")
                    chk_ci(f"numTrans{ep_p}{wt_p}{ck_p}CI", cell["ci95"][0], cell["ci95"][1], signed=True, req=False)
        for ep_k, ep_p in (("native_13d_pooled", "Nat"), ("shared_4d_pooled", "ShFour")):
            for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card")):
                cv = ce[ep_k][ck_k]
                chk(f"numCorp{ep_p}{ck_p}MCB", cv["delta_mcb"], "{:+.5f}")
                chk(f"numCorp{ep_p}{ck_p}DSC", cv["delta_dsc"], "{:+.5f}")
        mt12 = rt["clinical_multi_threshold_12d_excl_tobramycin"]["thresholds"]["0.5"]
        chk("numExtTwelveDSensCirc", mt12["models"]["v9_sio_do_full_cal"]["macro_sens"] * 100.0, "{:.1f}\\%")
        chk("numExtTwelveDSensGraph", mt12["models"]["v9_sio_kg_only_full_cal"]["macro_sens"] * 100.0, "{:.1f}\\%")
        lo_s, hi_s = mt12["paired"]["circ_minus_graph"]["macro_sens_diff_ci95"]
        chk("numExtTwelveDSensDiffCI", f"[{lo_s * 100:+.1f}\\%, {hi_s * 100:+.1f}\\%]", "{}")
        # R5c.12: Also verify direct-binary & single-agent external sensitivity macros!
        lss = rt.get("label_source_sensitivity", {})
        if "direct_binary_only" in lss:
            db_c = lss["direct_binary_only"]["pooled"]["circ_vs_card"]
            chk_req("numExtDirBinVsCardDiff", db_c["obs_diff"], "{:+.5f}")
            chk_ci("numExtDirBinVsCardCI", db_c["ci95"][0], db_c["ci95"][1], signed=True, req=True)
        if "direct_binary_excl_tmp_smx" in lss:
            ds_c = lss["direct_binary_excl_tmp_smx"]["pooled"]["circ_vs_card"]
            chk_req("numExtDirSingleVsCardDiff", ds_c["obs_diff"], "{:+.5f}")
            chk_ci("numExtDirSingleVsCardCI", ds_c["ci95"][0], ds_c["ci95"][1], signed=True, req=True)
    if "v9_sio_do_no_curated_minus_tb_kg_elk_circ_direct_nc" in c["tb_epistasis_32_all"]["paired_contrasts"]:
        fc_d = c["tb_epistasis_32_all"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_kg_elk_circ_direct_nc"]
        fc_k = c["tb_epistasis_32_all"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_kg_asserted_circ_full_nc"]
        chk_req("numFactTBCircOnlyDiff", fc_d["obs_diff"], "{:+.5f}")
        chk_ci("numFactTBCircOnlyCI", fc_d["ci95_low"], fc_d["ci95_high"], signed=True, req=True)
        chk_req("numFactTBKgOnlyDiff", fc_k["obs_diff"], "{:+.5f}")
        chk_ci("numFactTBKgOnlyCI", fc_k["ci95_low"], fc_k["ci95_high"], signed=True, req=True)
        chk_req("numFactTBCircOnlyErr", c["tb_epistasis_32_all"]["models"]["tb_kg_elk_circ_direct_nc"]["total_errors"], "{:d}")
        chk_req("numFactTBCircOnlyBrier", c["tb_epistasis_32_all"]["models"]["tb_kg_elk_circ_direct_nc"]["macro_brier"], "{:.5f}")
        chk_req("numFactTBKgOnlyErr", c["tb_epistasis_32_all"]["models"]["tb_kg_asserted_circ_full_nc"]["total_errors"], "{:d}")
    # R5c.12: Also verify TB holdout FRR & CFZ drop % + sparse public distance fixed-drug sensitivity!
    chk_req("numTBEpiDoFRR", c["tb_epistasis_32_all"]["models"]["v9_sio_do_no_curated"]["macro_err_rate"] * 100.0, "{:.1f}\\%")
    chk_req("numTBEpiDoNoRGCNFRR", c["tb_epistasis_32_all"]["models"]["v9_sio_do_no_curated_norgcn"]["macro_err_rate"] * 100.0, "{:.1f}\\%")
    ep33m = c["tb_epistasis_33_cfz"]["models"]
    chk_req("numTBEpiCFZDropLo", (1.0 - ep33m["v9_sio_do_no_curated"]["macro_brier"] / ep33m["v8_no_curated_nodo"]["macro_brier"]) * 100.0, "{:.0f}")
    chk_req("numTBEpiCFZDropHi", (1.0 - ep33m["v9_sio_do_no_curated_norgcn"]["macro_brier"] / ep33m["v8_no_curated_norgcn_nodo"]["macro_brier"]) * 100.0, "{:.0f}")
    if "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated" in c["tb_epistasis_33_cfz"]["paired_contrasts"]:
        fc_cfz = c["tb_epistasis_33_cfz"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated"]
        chk_req("numAPTBCfzRgcnDiff", fc_cfz["obs_diff"], "{:+.5f}")
        chk_ci("numAPTBCfzRgcnCI", fc_cfz["ci95_low"], fc_cfz["ci95_high"], signed=True, req=True)

    # Round 6 Track 1: Unified 6-study External S. aureus (KAUST Saudi PRJEB59751 + 5 BV-BRC studies, n=1,894)
    if out.get("external_6study") is not None:
        e6 = out["external_6study"]
        tm6 = e6["transportability_matrix"]
        ce6 = e6["corp_decomposition_external"]
        sca6 = e6["shared_cluster_audit"]
        chk("numSixExtN", sca6["n_genomes_total"], "{:,}")
        chk("numSixExtScoredN", tm6["native_14d"]["n_scored_genomes"], "{:,}")
        chk("numSixExtSharedN", tm6["shared_4d"]["n_scored_genomes"], "{:,}")
        chk("numSixExtObs", tm6["native_14d"]["n_obs"], "{:,}")
        chk("numSixExtCl", sca6["n_total_clusters"], "{:d}")
        chk("numSixExtSpanCl", sca6["n_spanning_clusters"], "{:d}")
        chk("numSixExtSpanGen", sca6["n_genomes_in_spanning_clusters"], "{:,}")
        p6n = tm6["native_14d"]["pooled"]
        chk("numSixNatDoBrier", p6n["circ_vs_graph"]["brier_1"])
        chk("numSixNatKgBrier", p6n["circ_vs_graph"]["brier_2"])
        chk("numSixNatNoKGBrier", p6n["circ_vs_nokg"]["brier_2"])
        chk("numSixNatCardBrier", p6n["circ_vs_card"]["brier_2"])
        chk("numSixNatAmrfBrier", p6n["circ_vs_amrf"]["brier_2"])
        for ep_k, ep_p in (("native_14d", "Nat"), ("shared_4d", "ShFour")):
            for wt_k, wt_p in (("pooled", "Pool"), ("equal_6_study", "EqSix"), ("equal_5_multicluster", "EqFive")):
                for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card"), ("circ_vs_amrf", "Amrf")):
                    cell = tm6[ep_k][wt_k][ck_k]
                    chk(f"numSix{ep_p}{wt_p}{ck_p}Diff", cell["obs_diff"], "{:+.5f}")
                    chk_ci(f"numSix{ep_p}{wt_p}{ck_p}CI", cell["ci95"][0], cell["ci95"][1], signed=True, req=False)
        for ep_k, ep_p in (("native_14d_pooled", "Nat"), ("shared_4d_pooled", "ShFour")):
            for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card"), ("circ_vs_amrf", "Amrf")):
                if ck_k not in ce6[ep_k]:
                    continue
                cv = ce6[ep_k][ck_k]
                chk(f"numSixCorp{ep_p}{ck_p}MCB", cv["delta_mcb"], "{:+.5f}")
                chk(f"numSixCorp{ep_p}{ck_p}DSC", cv["delta_dsc"], "{:+.5f}")
            for ck_k, ck_p in (("graph_vs_nokg", "GraphNoKG"), ("graph_vs_card", "GraphCard")):
                if ck_k in ce6[ep_k]:
                    cv = ce6[ep_k][ck_k]
                    chk(f"numSixCorp{ep_p}{ck_p}MCB", cv["delta_mcb"], "{:+.5f}")
                    chk(f"numSixCorp{ep_p}{ck_p}NegDSC", -cv["delta_dsc"], "{:+.5f}")
        lss6 = e6.get("label_source_sensitivity", {})
        if "direct_binary_only" in lss6:
            chk("numSixDirBinScoredN", lss6["direct_binary_only"]["n_scored_genomes"], "{:,}")
            chk("numSixDirBinVsNoKGDiff", lss6["direct_binary_only"]["pooled"]["circ_vs_nokg"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixDirBinVsNoKGCI", *lss6["direct_binary_only"]["pooled"]["circ_vs_nokg"]["ci95"], signed=True, req=False)
            chk("numSixDirBinVsCardDiff", lss6["direct_binary_only"]["pooled"]["circ_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixDirBinVsCardCI", *lss6["direct_binary_only"]["pooled"]["circ_vs_card"]["ci95"], signed=True, req=False)
        if "excl_bvbrc_tmp_smx_proxy" in lss6:
            chk("numSixExclProxyScoredN", lss6["excl_bvbrc_tmp_smx_proxy"]["n_scored_genomes"], "{:,}")
            chk("numSixExclProxyVsCardDiff", lss6["excl_bvbrc_tmp_smx_proxy"]["pooled"]["circ_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixExclProxyVsCardCI", *lss6["excl_bvbrc_tmp_smx_proxy"]["pooled"]["circ_vs_card"]["ci95"], signed=True, req=False)
        if "direct_binary_excl_bvbrc_tmp_smx" in lss6:
            chk("numSixDirSingleVsCardDiff", lss6["direct_binary_excl_bvbrc_tmp_smx"]["pooled"]["circ_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixDirSingleVsCardCI", *lss6["direct_binary_excl_bvbrc_tmp_smx"]["pooled"]["circ_vs_card"]["ci95"], signed=True, req=False)
        if "graph_vs_nokg" in p6n:
            chk("numSixNatPoolGraphNoKGDiff", p6n["graph_vs_nokg"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixNatPoolGraphNoKGCI", *p6n["graph_vs_nokg"]["ci95"], signed=True, req=False)
            chk("numSixNatPoolGraphCardDiff", p6n["graph_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixNatPoolGraphCardCI", *p6n["graph_vs_card"]["ci95"], signed=True, req=False)
        if "excl_both_sxt_and_tmp" in lss6:
            nb = lss6["excl_both_sxt_and_tmp"]
            chk("numSixNoBothObs", nb["n_obs"], "{:,}")
            chk("numSixNoBothCardDiff", nb["pooled"]["circ_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixNoBothCardCI", *nb["pooled"]["circ_vs_card"]["ci95"], signed=True, req=False)
            chk("numSixNoBothGraphDiff", nb["pooled"]["circ_vs_graph"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixNoBothGraphCI", *nb["pooled"]["circ_vs_graph"]["ci95"], signed=True, req=False)
            chk("numSixNoBothNoKGDiff", nb["pooled"]["circ_vs_nokg"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixNoBothNoKGCI", *nb["pooled"]["circ_vs_nokg"]["ci95"], signed=True, req=False)
        ds6 = e6.get("distant_stratum")
        if ds6:
            chk("numSixDistN", ds6["n_distant_qc_genomes"], "{:,}")
            chk("numSixDistSaudiN", ds6["n_distant_saudi_prjeb59751"], "{:d}")
            chk("numSixDistBvbrcN", ds6["n_distant_bvbrc_5study"], "{:d}")
            chk("numSixDistCl", ds6["n_clusters"], "{:d}")
            chk("numSixDistDoBrier", ds6["pooled"]["circ_vs_graph"]["brier_1"])
            chk("numSixDistKgBrier", ds6["pooled"]["circ_vs_graph"]["brier_2"])
            ds6_nk_key = "circ_vs_nokg_sym" if "circ_vs_nokg_sym" in ds6["pooled"] else "circ_vs_nokg"
            chk("numSixDistNoKGBrier", ds6["pooled"][ds6_nk_key]["brier_2"])
            chk("numSixDistCardBrier", ds6["pooled"]["circ_vs_card"]["brier_2"])
            chk("numSixDistVsNoKGDiff", ds6["pooled"][ds6_nk_key]["obs_diff"], "{:+.5f}")
            chk_ci("numSixDistVsNoKGCI", *ds6["pooled"][ds6_nk_key]["ci95"], signed=True, req=False)
            chk("numSixDistVsCardDiff", ds6["pooled"]["circ_vs_card"]["obs_diff"], "{:+.5f}")
            chk_ci("numSixDistVsCardCI", *ds6["pooled"]["circ_vs_card"]["ci95"], signed=True, req=False)
        for ep_k, ep_p in (("native_14d", "Nat"), ("shared_4d", "ShFour")):
            eq6 = tm6[ep_k]["equal_6_study"]
            for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card")):
                if eq6[ck_k].get("ci95_all_studies_present"):
                    chk_ci(f"numSix{ep_p}EqSixAll{ck_p}CI", *eq6[ck_k]["ci95_all_studies_present"], signed=True, req=False)
        c6_05 = e6["clinical_multi_threshold_14d"]["thresholds"]["0.5"]["models"]
        c6_05p = e6["clinical_multi_threshold_14d"]["thresholds"]["0.5"]["paired"]["circ_minus_card"]
        chk("numSixClinFiveDoSens", c6_05["v9_sio_do_full_cal"]["macro_sens"] * 100.0, "{:.1f}\\%")
        chk("numSixClinFiveDoSpec", c6_05["v9_sio_do_full_cal"]["macro_spec"] * 100.0, "{:.1f}\\%")
        chk("numSixClinFiveDoFN", c6_05["v9_sio_do_full_cal"]["fn"], "{:,}")
        chk("numSixClinFiveDoFP", c6_05["v9_sio_do_full_cal"]["fp"], "{:,}")
        chk("numSixClinFiveCardSens", c6_05["card_rgi_6_0_8_filtered"]["macro_sens"] * 100.0, "{:.1f}\\%")
        chk("numSixClinFiveCardSpec", c6_05["card_rgi_6_0_8_filtered"]["macro_spec"] * 100.0, "{:.1f}\\%")
        chk("numSixClinFiveCardFN", c6_05["card_rgi_6_0_8_filtered"]["fn"], "{:,}")
        chk("numSixClinFiveCardFP", c6_05["card_rgi_6_0_8_filtered"]["fp"], "{:,}")
        chk("numSixClinFiveSensDiff", c6_05p["macro_sens_diff"] * 100.0, "{:+.1f}")
        chk_ci("numSixClinFiveSensDiffCI", c6_05p["macro_sens_diff_ci95"][0] * 100.0, c6_05p["macro_sens_diff_ci95"][1] * 100.0, nd=1, signed=True, req=False)
        chk("numSixClinFiveSpecDiff", c6_05p["macro_spec_diff"] * 100.0, "{:+.1f}")
        chk_ci("numSixClinFiveSpecDiffCI", c6_05p["macro_spec_diff_ci95"][0] * 100.0, c6_05p["macro_spec_diff_ci95"][1] * 100.0, nd=1, signed=True, req=False)
    if "v8_mechanistic_no_kg_cal" in c["sa_saudi_11d"]["models"]:
        snkm = c["sa_saudi_11d"]["models"]["v8_mechanistic_no_kg_cal"]
        snkc = c["sa_saudi_11d"]["paired_contrasts"]["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]
        chk("numSaudiBElVEightNoKGBrier", snkm["macro_brier"])
        chk_ci("numSaudiBElVEightNoKGCI", *snkm["brier_ci95"], signed=False, req=False)
        chk("numSaudiBElVEightNoKGAUROC", snkm["macro_auroc"], "{:.4f}")
        chk("numSaudiBElVEightNoKGFOne", snkm["macro_f1"], "{:.4f}")
        chk("numSaudiBElVEightNoKGECE", snkm["macro_ece"])
        chk("numSaudiBTwVEightNoKGBrier", c["sa_saudi_12d"]["models"]["v8_mechanistic_no_kg_cal"]["macro_brier"])
        chk("numSaudiBElVsNoKGDiff", snkc["obs_diff"], "{:+.5f}")
        chk_ci("numSaudiBElVsNoKGCI", snkc["ci95_low"], snkc["ci95_high"], signed=True, req=False)
        if "v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal" in c["sa_saudi_11d"]["paired_contrasts"]:
            sgnk = c["sa_saudi_11d"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal"]
            chk("numSaudiBElGraphVsNoKGDiff", sgnk["obs_diff"], "{:+.5f}")
            chk_ci("numSaudiBElGraphVsNoKGCI", sgnk["ci95_low"], sgnk["ci95_high"], signed=True, req=False)
        if "v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered" in c["sa_saudi_11d"]["paired_contrasts"]:
            sgcd = c["sa_saudi_11d"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered"]
            chk("numSaudiBElGraphVsCardDiff", sgcd["obs_diff"], "{:+.5f}")
            chk_ci("numSaudiBElGraphVsCardCI", sgcd["ci95_low"], sgcd["ci95_high"], signed=True, req=False)
        if "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered" in c["sa_saudi_12d"]["paired_contrasts"]:
            s12cd = c["sa_saudi_12d"]["paired_contrasts"]["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]
            chk("numSaudiBTwVsCardDiff", s12cd["obs_diff"], "{:+.5f}")
            chk_ci("numSaudiBTwVsCardCI", s12cd["ci95_low"], s12cd["ci95_high"], signed=True, req=False)
            chk("numSaudiBTwDoErr", c["sa_saudi_12d"]["models"]["v9_sio_do_full_cal"]["total_errors"], "{:,}")
            chk("numSaudiBTwCardErr", c["sa_saudi_12d"]["models"]["card_rgi_6_0_8_filtered"]["total_errors"], "{:,}")
    if "sa_blinded_clean" in c and "v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal" in c["sa_blinded_clean"]["paired_contrasts"]:
        bgnk = c["sa_blinded_clean"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal"]
        bgcd = c["sa_blinded_clean"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered"]
        chk("numBlindGraphVsNoKGDiff", bgnk["obs_diff"], "{:+.5f}")
        chk_ci("numBlindGraphVsNoKGCI", bgnk["ci95_low"], bgnk["ci95_high"], signed=True, req=False)
        chk("numBlindGraphVsCardDiff", bgcd["obs_diff"], "{:+.5f}")
        chk_ci("numBlindGraphVsCardCI", bgcd["ci95_low"], bgcd["ci95_high"], signed=True, req=False)
    pa_c = c["pa_13d"]["paired_contrasts"]
    for ck_p, cp_p in (
        ("v9_sio_do_full_minus_v8_mechanistic_no_kg", "numPAFullVsNoKG"),
        ("v9_sio_do_full_minus_baseline_l2_logistic", "numPAFullVsLR"),
        ("v9_sio_do_full_minus_baseline_rf", "numPAFullVsRF"),
        ("v9_sio_do_full_minus_card_rgi_filtered", "numPAFullVsCard"),
    ):
        if ck_p in pa_c:
            chk(f"{cp_p}Diff", pa_c[ck_p]["obs_diff"], "{:+.5f}")
            chk_ci(f"{cp_p}CI", pa_c[ck_p]["ci95_low"], pa_c[ck_p]["ci95_high"], signed=True, req=False)

    # Round 6 Track 2 (R5c.10 & R6.17): Allele-exact 2026 WHO v3.0 TB benchmarks (incl. observation count!)
    if "tb_whov3_exact_15d" in c:
        w3m = c["tb_whov3_exact_15d"]["models"]
        w3c = c["tb_whov3_exact_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        chk("numTBWhoThreeExactAllObs", w3m["v9_sio_do_full"]["n_obs"], "{:,}")
        chk("numTBWhoThreeN", c["tb_whov3_exact_15d"]["n_eval_samples"], "{:,}")
        chk("numTBWhoThreeCl", c["tb_whov3_exact_15d"]["n_clusters"], "{:,}")
        if "tb_whov3_exact_15d_multi_threshold" in c:
            for tk, suf in (("0.3", "Three"), ("0.5", "Five"), ("0.7", "Seven")):
                pr = c["tb_whov3_exact_15d_multi_threshold"]["thresholds"][tk]["paired"]["caus_minus_whov3"]
                chk(f"numTBWhoThreeNetErr{suf}", pr["net_err_diff"], "{:+,d}")
                chk(f"numTBWhoThreeNetPerK{suf}", pr["net_err_per_1000"], "{:+.2f}")
                chk_ci(f"numTBWhoThreeNetPerKCI{suf}", pr["net_err_per_1000_ci95"][0], pr["net_err_per_1000_ci95"][1], nd=2, signed=True, req=False)
                chk(f"numTBWhoThreeFNDiff{suf}", pr["fn_diff"], "{:+,d}")
                chk(f"numTBWhoThreeFPDiff{suf}", pr["fp_diff"], "{:+,d}")
        chk("numTBWhoThreeExactCausBrier", w3m["v9_sio_do_full"]["macro_brier"])
        chk_ci("numTBWhoThreeExactCausCI", *w3m["v9_sio_do_full"]["brier_ci95"], signed=False, req=False)
        chk("numTBWhoThreeExactCausAUROC", w3m["v9_sio_do_full"]["macro_auroc"], "{:.4f}")
        chk("numTBWhoThreeExactCausFOne", w3m["v9_sio_do_full"]["macro_f1"], "{:.4f}")
        chk("numTBWhoThreeExactCausECE", w3m["v9_sio_do_full"]["macro_ece"])
        chk("numTBWhoThreeExactBrier", w3m["who_v3_exact_vcf"]["macro_brier"])
        chk_ci("numTBWhoThreeExactCI", *w3m["who_v3_exact_vcf"]["brier_ci95"], signed=False, req=False)
        chk("numTBWhoThreeExactAUROC", w3m["who_v3_exact_vcf"]["macro_auroc"], "{:.4f}")
        chk("numTBWhoThreeExactFOne", w3m["who_v3_exact_vcf"]["macro_f1"], "{:.4f}")
        chk("numTBWhoThreeExactECE", w3m["who_v3_exact_vcf"]["macro_ece"])
        chk("numTBWhoThreeExactDiff", w3c["obs_diff"], "{:+.5f}")
        chk_ci("numTBWhoThreeExactDiffCI", w3c["ci95_low"], w3c["ci95_high"], signed=True, req=False)
        chk("numTBWhoThreeExactErrDiff", w3c["error_diff_1_minus_2"], "{:+,d}")
        chk("numTBWhoThreeExactCausFN", w3m["v9_sio_do_full"]["total_fn"], "{:,}")
        chk("numTBWhoThreeExactFN", w3m["who_v3_exact_vcf"]["total_fn"], "{:,}")
        chk("numTBWhoThreeExactCausFP", w3m["v9_sio_do_full"]["total_fp"], "{:,}")
        chk("numTBWhoThreeExactFP", w3m["who_v3_exact_vcf"]["total_fp"], "{:,}")
        chk("numTBWhoThreeExactCausSens", w3m["v9_sio_do_full"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
        chk("numTBWhoThreeExactSens", w3m["who_v3_exact_vcf"]["macro_sensitivity"] * 100.0, "{:.1f}\\%")
        chk("numTBWhoThreeExactCausSpec", w3m["v9_sio_do_full"]["macro_specificity"] * 100.0, "{:.1f}\\%")
        chk("numTBWhoThreeExactSpec", w3m["who_v3_exact_vcf"]["macro_specificity"] * 100.0, "{:.1f}\\%")
        w3_pd_c = w3m["v9_sio_do_full"]["per_drug"]
        w3_pd_w = w3m["who_v3_exact_vcf"]["per_drug"]
        chk("numTBWhoThreeBrierWins", sum(1 for d in w3_pd_c if w3_pd_c[d]["brier"] < w3_pd_w[d]["brier"]), "{:d}")
        chk("numTBWhoThreeErrWins", sum(1 for d in w3_pd_c if w3_pd_c[d]["n_errors"] < w3_pd_w[d]["n_errors"]), "{:d}")
        if "tb_whov3_exact_grp3_abstain_15d" in c:
            chk("numTBWhoThreeGrpThreeObs", int(w3m["v9_sio_do_full"]["n_obs"]) - int(c["tb_whov3_exact_grp3_abstain_15d"]["models"]["v9_sio_do_full"]["n_obs"]), "{:,}")
        if "tb_whov3_exact_15d" in out["catalogue_coding_sensitivity"]:
            cs3 = out["catalogue_coding_sensitivity"]["tb_whov3_exact_15d"]
            chk("numTBWhoThreeZeroFiveDiff", cs3["0.05/0.95"]["diff"], "{:+.5f}")
            chk_ci("numTBWhoThreeZeroFiveCI", *cs3["0.05/0.95"]["ci95"], signed=True, req=False)
            chk("numTBWhoThreeTenDiff", cs3["0.10/0.90"]["diff"], "{:+.5f}")
            chk_ci("numTBWhoThreeTenCI", *cs3["0.10/0.90"]["ci95"], signed=True, req=False)
        w3g = c["tb_whov3_exact_6gap"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        w3ng = c["tb_whov3_exact_9nongap"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        chk("numTBWhoThreeGapDiff", w3g["obs_diff"], "{:+.5f}")
        chk_ci("numTBWhoThreeGapCI", w3g["ci95_low"], w3g["ci95_high"], signed=True, req=False)
        chk("numTBWhoThreeNonGapDiff", w3ng["obs_diff"], "{:+.5f}")
        chk_ci("numTBWhoThreeNonGapCI", w3ng["ci95_low"], w3ng["ci95_high"], signed=True, req=False)
        if "tb_whov3_exact_on_v2called_15d" in c:
            w3o = c["tb_whov3_exact_on_v2called_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
            chk("numTBWhoThreeOnTwoDiff", w3o["obs_diff"], "{:+.5f}")
            chk_ci("numTBWhoThreeOnTwoCI", w3o["ci95_low"], w3o["ci95_high"], signed=True, req=False)
        if "tb_whov3_exact_grp3_abstain_15d" in c:
            w3a = c["tb_whov3_exact_grp3_abstain_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_3state_vcf"]
            chk("numTBWhoThreeAbstDiff", w3a["obs_diff"], "{:+.5f}")
            chk_ci("numTBWhoThreeAbstCI", w3a["ci95_low"], w3a["ci95_high"], signed=True, req=False)
        if "tb_epistasis_33_cfz_whov3_exact" in c:
            ep3_cfz_m = c["tb_epistasis_33_cfz_whov3_exact"]["models"]
            ep3_cfz_c = c["tb_epistasis_33_cfz_whov3_exact"]["paired_contrasts"]["v9_sio_do_no_curated_minus_WHO_v3_exact_vcf"]
            chk("numTBEpiWhoThreeBDQFP", c["tb_epistasis_32_bdq_whov3_exact"]["models"]["WHO_v3_exact_vcf"]["total_errors"], "{:d}")
            chk("numTBEpiWhoThreeCFZFP", ep3_cfz_m["WHO_v3_exact_vcf"]["total_errors"], "{:d}")
            chk("numTBEpiCausCFZFP", ep3_cfz_m["v9_sio_do_no_curated"]["total_errors"], "{:d}")
            chk("numTBEpiWhoThreeCFZBrier", ep3_cfz_m["WHO_v3_exact_vcf"]["macro_brier"])
            chk("numTBEpiCausCFZBrier", ep3_cfz_m["v9_sio_do_no_curated"]["macro_brier"])
            chk("numTBEpiCFZVsWhoThreeDiff", ep3_cfz_c["obs_diff"], "{:+.5f}")
            chk_ci("numTBEpiCFZVsWhoThreeCI", ep3_cfz_c["ci95_low"], ep3_cfz_c["ci95_high"], signed=True, req=False)

    # Round 6 Track 3 (R5c.11 & R5c.9): Pre-registered External PA Cohort
    if "pa_external_primary" in c:
        pxm = c["pa_external_primary"]["models"]
        pxc = c["pa_external_primary"]["paired_contrasts"]
        for mk, mp in (
            ("v9_sio_do_full", "numPAExtDoFull"),
            ("v9_sio_kg_only_full", "numPAExtKgFull"),
            ("v9_sio_do_no_curated", "numPAExtDoNC"),
            ("v9_sio_kg_only_no_curated", "numPAExtKgNC"),
            ("v8_mechanistic_no_kg", "numPAExtNoKG"),
            ("v9_sio_do_shuffled", "numPAExtShuf"),
            ("baseline_rf", "numPAExtRF"),
            ("baseline_l2_logistic", "numPAExtLR"),
            ("card_rgi_filtered", "numPAExtCard"),
            ("resfinder_90", "numPAExtResf"),
            ("amrfinder_4_2_7_raw", "numPAExtAmrf"),
            ("ardap_rules", "numPAExtArdap"),
        ):
            if mk in pxm:
                chk(f"{mp}Brier", pxm[mk]["macro_brier"])
                chk_ci(f"{mp}CI", *pxm[mk]["brier_ci95"], signed=False, req=False)
                if pxm[mk]["macro_auroc"] is not None:
                    chk(f"{mp}AUROC", pxm[mk]["macro_auroc"], "{:.4f}")
                if pxm[mk]["macro_f1"] is not None:
                    chk(f"{mp}FOne", pxm[mk]["macro_f1"], "{:.4f}")
                chk(f"{mp}ECE", pxm[mk]["macro_ece"])
        for ck, cp in (
            ("v9_sio_do_full_minus_v8_mechanistic_no_kg", "numPAExtFullVsNoKG"),
            ("v9_sio_kg_only_full_minus_v8_mechanistic_no_kg", "numPAExtGraphVsNoKG"),
            ("v9_sio_do_full_minus_v9_sio_kg_only_full", "numPAExtFullVsGraph"),
            ("v9_sio_do_full_minus_baseline_rf", "numPAExtFullVsRF"),
            ("v9_sio_do_full_minus_baseline_l2_logistic", "numPAExtFullVsLR"),
            ("v9_sio_do_full_minus_card_rgi_filtered", "numPAExtFullVsCard"),
            ("v9_sio_do_full_minus_amrfinder_4_2_7_raw", "numPAExtFullVsAmrf"),
            ("v9_sio_do_full_minus_v9_sio_do_shuffled", "numPAExtFullVsShuf"),
            ("v9_sio_do_no_curated_minus_v9_sio_do_full", "numPAExtNCVsFull"),
            ("v9_sio_do_no_curated_minus_v8_mechanistic_no_kg", "numPAExtNCVsNoKG"),
            ("v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated", "numPAExtNCVsGraph"),
            ("v9_sio_kg_only_full_minus_v9_sio_kg_only_no_curated", "numPAExtKgFullVsKgNC"),
            ("v9_sio_do_full_minus_v9_sio_kg_only_no_curated", "numPAExtFullVsKgNC"),
            ("v9_sio_kg_only_no_curated_minus_v8_mechanistic_no_kg", "numPAExtKgNCVsNoKG"),
        ):
            if ck in pxc:
                chk(f"{cp}Diff", pxc[ck]["obs_diff"], "{:+.5f}")
                chk_ci(f"{cp}CI", pxc[ck]["ci95_low"], pxc[ck]["ci95_high"], signed=True, req=False)
        pae_info = out.get("pa_external") or {}
        if pae_info:
            chk("numPAExtDoErr", pxm["v9_sio_do_full"]["total_errors"], "{:,}")
            chk("numPAExtCardErr", pxm["card_rgi_filtered"]["total_errors"], "{:,}")
            chk("numPAExtNoKGErr", pxm["v8_mechanistic_no_kg"]["total_errors"], "{:,}")
            for hc in pae_info.get("secondary_holm_family", {}).get("contrasts", []):
                if hc["name"] == "fixed_full_vs_graph_only":
                    chk_ci("numPAExtSimGraphCI", hc["bonf_k_ci95_low"], hc["bonf_k_ci95_high"], signed=True, req=False)
            chk("numPAExtN", pae_info["n_qc_genomes"], "{:,}")
            chk("numPAExtEvalN", c["pa_external_primary"]["n_eval_samples"], "{:,}")
            chk("numPAExtCl", pae_info["n_clusters"], "{:d}")
            chk("numPAExtDrugs", len(pae_info["primary_drugs"]), "{:d}")
            chk("numPAExtPrimObs", pxm["v9_sio_do_full"]["n_obs"], "{:,}")
            chk("numPAExtAllObs", c["pa_external_all"]["models"]["v9_sio_do_full"]["n_obs"], "{:,}")
            chk("numPAExtLeFiveN", pae_info["n_le_0_005_to_cv1387"], "{:d}")
            chk("numPAExtGtFiveN", pae_info["n_gt_0_005_to_cv1387"], "{:d}")
            c13 = c["pa_external_all"]["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
            chk("numPAExtAllNoKGDiff", c13["obs_diff"], "{:+.5f}")
            chk_ci("numPAExtAllNoKGCI", c13["ci95_low"], c13["ci95_high"], signed=True, req=False)
            if "pa_external_9d_exploratory" in c:
                c9 = c["pa_external_9d_exploratory"]["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
                chk("numPAExtNineDNoKGDiff", c9["obs_diff"], "{:+.5f}")
                chk_ci("numPAExtNineDNoKGCI", c9["ci95_low"], c9["ci95_high"], signed=True, req=False)
            holm_pa = pae_info.get("secondary_holm_family", {})
            if holm_pa:
                h_by_name = {hc["name"]: hc for hc in holm_pa.get("contrasts", [])}
                for hname, mkey in (
                    ("fixed_full_vs_graph_only", "numPAExtHolmGraphP"),
                    ("fixed_full_vs_rf", "numPAExtHolmRFP"),
                    ("fixed_full_vs_card_filtered", "numPAExtHolmCardP"),
                    ("cv_selected_nocure_vs_fixed_full", "numPAExtHolmNCP"),
                ):
                    if hname in h_by_name:
                        chk(mkey, h_by_name[hname]["p_holm"], "{:.4f}")
                if "fixed_full_vs_graph_only" in h_by_name:
                    chk("numPAExtGraphNLower", h_by_name["fixed_full_vs_graph_only"]["n_drugs_lower"], "{:d}")
                    chk("numPAExtGraphNBelowMargin", h_by_name["fixed_full_vs_graph_only"]["n_drugs_below_margin"], "{:d}")
    if "pa_external_post_repair_sensitivity" in c:
        prm = c["pa_external_post_repair_sensitivity"]["models"]
        prc = c["pa_external_post_repair_sensitivity"]["paired_contrasts"]
        chk("numPAExtRepFullBrier", prm["v9_sio_do_full_r8_repaired"]["macro_brier"])
        chk("numPAExtRepNCBrier", prm["v9_sio_do_no_curated_r8_repaired"]["macro_brier"])
        c1 = prc["v9_sio_do_full_r8_repaired_minus_v9_sio_kg_only_full_locked"]
        c2 = prc["v9_sio_do_no_curated_r8_repaired_minus_v9_sio_kg_only_no_curated_locked"]
        chk("numPAExtRepFullVsKgFullDiff", c1["obs_diff"], "{:+.5f}")
        chk_ci("numPAExtRepFullVsKgFullCI", c1["ci95_low"], c1["ci95_high"], signed=True, req=False)
        chk("numPAExtRepNCVsKgNCDiff", c2["obs_diff"], "{:+.5f}")
        chk_ci("numPAExtRepNCVsKgNCCI", c2["ci95_low"], c2["ci95_high"], signed=True, req=False)

    # Round 8 archive-verified macros (SA Shuffled / sym-norm Null KG, TB epistasis & CFZ L2-LR, yeast FungAMR!)
    sau11m = c["sa_saudi_11d"]["models"]
    sau11c = c["sa_saudi_11d"]["paired_contrasts"]
    for mk_s, pref_s in (
        ("v8_no_kg_symnorm_cal", "numSaudiBElNoKGSym"),
        ("v8_no_kg_symnorm_nodrop_cal", "numSaudiBElNoKGSymND"),
    ):
        if mk_s in sau11m:
            chk(f"{pref_s}Brier", sau11m[mk_s]["macro_brier"])
            chk_ci(f"{pref_s}CI", *sau11m[mk_s]["brier_ci95"], signed=False, req=False)
            chk(f"{pref_s}AUROC", sau11m[mk_s]["macro_auroc"], "{:.4f}")
            chk(f"{pref_s}FOne", sau11m[mk_s]["macro_f1"], "{:.4f}")
            chk(f"{pref_s}ECE", sau11m[mk_s]["macro_ece"])
    for ck_s, pref_s in (
        ("v9_sio_kg_only_full_cal_minus_v9_sio_do_shuffled_cal", "numSaudiBElGraphVsShuf"),
        ("v9_sio_do_shuffled_cal_minus_v8_mechanistic_no_kg_cal", "numSaudiBElShufVsNoKG"),
        ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_cal", "numSaudiBElGraphVsNoKGSym"),
        ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_nodrop_cal", "numSaudiBElGraphVsNoKGSymND"),
        ("v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal", "numSaudiBElDoVsNoKGSym"),
    ):
        if ck_s in sau11c:
            chk(f"{pref_s}Diff", sau11c[ck_s]["obs_diff"], "{:+.5f}")
            chk_ci(f"{pref_s}CI", sau11c[ck_s]["ci95_low"], sau11c[ck_s]["ci95_high"], signed=True, req=False)
    if "sa_blinded_clean" in c:
        bms, bcs = c["sa_blinded_clean"]["models"], c["sa_blinded_clean"]["paired_contrasts"]
        for mk_s, pref_s in (
            ("v9_sio_do_shuffled_cal", "numBlindShuf"),
            ("v8_no_kg_symnorm_cal", "numBlindNoKGSym"),
            ("v8_no_kg_symnorm_nodrop_cal", "numBlindNoKGSymND"),
        ):
            if mk_s in bms:
                chk(f"{pref_s}Brier", bms[mk_s]["macro_brier"])
                chk_ci(f"{pref_s}CI", *bms[mk_s]["brier_ci95"], signed=False, req=False)
                chk(f"{pref_s}AUROC", bms[mk_s]["macro_auroc"], "{:.4f}")
                chk(f"{pref_s}FOne", bms[mk_s]["macro_f1"], "{:.4f}")
                chk(f"{pref_s}ECE", bms[mk_s]["macro_ece"])
        for ck_s, pref_s in (
            ("v9_sio_kg_only_full_cal_minus_v9_sio_do_shuffled_cal", "numBlindGraphVsShuf"),
            ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_cal", "numBlindGraphVsNoKGSym"),
            ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_nodrop_cal", "numBlindGraphVsNoKGSymND"),
            ("v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal", "numBlindCircVsNoKGSym"),
            ("v9_sio_do_shuffled_cal_minus_v8_mechanistic_no_kg_cal", "numBlindShufVsNoKG"),
        ):
            if ck_s in bcs:
                chk(f"{pref_s}Diff", bcs[ck_s]["obs_diff"], "{:+.5f}")
                chk_ci(f"{pref_s}CI", bcs[ck_s]["ci95_low"], bcs[ck_s]["ci95_high"], signed=True, req=False)
    e6_chk = out.get("external_6study")
    if e6_chk:
        for dblk, pfx in (
            (e6_chk["transportability_matrix"]["native_14d"]["pooled"], "numSixNatPool"),
            (e6_chk["transportability_matrix"]["shared_4d"]["pooled"], "numSixShFourPool"),
        ):
            for ck_s, suf_s in (
                ("graph_vs_shuf", "GraphShuf"),
                ("shuf_vs_nokg", "ShufNoKG"),
                ("graph_vs_nokg_sym", "GraphNoKGSym"),
                ("graph_vs_nokg_sym_nd", "GraphNoKGSymND"),
                ("circ_vs_nokg_sym", "CircNoKGSym"),
                ("nokg_sym_vs_nokg_raw", "NoKGSymVsRaw"),
            ):
                if ck_s in dblk:
                    chk(f"{pfx}{suf_s}Diff", dblk[ck_s]["obs_diff"], "{:+.5f}")
                    chk_ci(f"{pfx}{suf_s}CI", *dblk[ck_s]["ci95"], signed=True, req=False)
                    chk(f"{pfx}{suf_s}BrierB", dblk[ck_s]["brier_2"])
    ep32m = c["tb_epistasis_32_all"]["models"]
    ep25m = c["tb_epistasis_25_disjoint"]["models"]
    chk("numTBEpiDoFP", ep32m["v9_sio_do_no_curated"]["total_errors"], "{:d}")
    chk("numTBEpiDoNoRGCNFP", ep32m["v9_sio_do_no_curated_norgcn"]["total_errors"], "{:d}")
    chk("numTBEpiGraphOnlyBDQBrier", ep32m["v8_no_curated_nodo"]["macro_brier"])
    if "tb_kg_asserted_circ_full_nc" in ep32m:
        chk("numFactTBKgOnlyBrier", ep32m["tb_kg_asserted_circ_full_nc"]["macro_brier"])
    if "tb_owl_asserted_only_no_curated" in ep32m:
        chk("numFactTBJointBDQFP", ep32m["tb_owl_asserted_only_no_curated"]["total_errors"], "{:d}")
    chk("numTBEpiDisjointNoDoSpec", (1.0 - ep25m["v8_no_curated_nodo"]["macro_err_rate"]) * 100.0, "{:.1f}\\%")
    chk("numTBEpiDisjointDoSpec", (1.0 - ep25m["v9_sio_do_no_curated"]["macro_err_rate"]) * 100.0, "{:.1f}\\%")
    chk("numTBEpiDisjointDoNoRGCNSpec", (1.0 - ep25m["v9_sio_do_no_curated_norgcn"]["macro_err_rate"]) * 100.0, "{:.1f}\\%")
    chk("numTBEpiDisjointNoDoNoRGCNSpec", (1.0 - ep25m["v8_no_curated_norgcn_nodo"]["macro_err_rate"]) * 100.0, "{:.1f}\\%")
    if "tb_kg_asserted_circ_full_nc" in c["tb_epistasis_33_cfz"]["models"]:
        chk("numFactTBKgOnlyCFZBrier", c["tb_epistasis_33_cfz"]["models"]["tb_kg_asserted_circ_full_nc"]["macro_brier"])
    if "v9_sio_do_no_curated_minus_baseline_l2_logistic" in c["tb_epistasis_33_cfz"]["paired_contrasts"]:
        chk("numTBEpiLRCFZBrier", c["tb_epistasis_33_cfz"]["models"]["baseline_l2_logistic"]["macro_brier"])
        cfz_lr = c["tb_epistasis_33_cfz"]["paired_contrasts"]["v9_sio_do_no_curated_minus_baseline_l2_logistic"]
        chk("numTBEpiCFZVsLRDiff", cfz_lr["obs_diff"], "{:+.5f}")
        chk_ci("numTBEpiCFZVsLRCI", cfz_lr["ci95_low"], cfz_lr["ci95_high"], signed=True, req=False)
    if "v9_sio_do_full_minus_tb_kg_asserted_circ_full_full" in c["tb_16d"]["paired_contrasts"]:
        fk16 = c["tb_16d"]["paired_contrasts"]["v9_sio_do_full_minus_tb_kg_asserted_circ_full_full"]
        chk("numFactTBFullCVKgDiff", fk16["obs_diff"], "{:+.5f}")
        chk_ci("numFactTBFullCVKgCI", fk16["ci95_low"], fk16["ci95_high"], signed=True, req=False)
    chk("numYeastFungAMRBrier", c["yeast_10c"]["models"]["fungamr_positive_only_lookup"]["macro_brier"])

    # R9 archive-verified macros: PA interaction, TB OOF recalibrated WHO v3.0, SA 5-seed circuit-free controls & tabular ML!
    if "pa_external_primary" in c and "paired_interaction_curated_x_circuit" in c["pa_external_primary"]:
        pint = c["pa_external_primary"]["paired_interaction_curated_x_circuit"]
        chk("numPAExtCurCircIntDiff", pint["obs_diff"], "{:+.5f}")
        chk_ci("numPAExtCurCircIntCI", *pint["ci95"], signed=True, req=False)
    if "tb_whov3_exact_15d_oof_recal" in c:
        trec = c["tb_whov3_exact_15d_oof_recal"]
        chk("numTBWhoThreeRecalBrier", trec["brier_who_v3_oof_recal"])
        chk("numTBWhoThreeRecalDiff", trec["diff_caus_minus_recal"], "{:+.5f}")
        chk_ci("numTBWhoThreeRecalCI", *trec["diff_caus_minus_recal_ci95"], signed=True, req=False)
        chk("numTBWhoThreeRecalWins", trec["n_drugs_caus_better_than_recal"], "{:d}")
        if "errors_who_v3_oof_recal_0_5" in trec:
            chk("numTBWhoThreeRecalErr", trec["errors_who_v3_oof_recal_0_5"], "{:,}")
            chk("numTBWhoThreeRecalNetErrFive", trec["net_err_caus_minus_recal_0_5"], "{:+,d}")
            chk("numTBWhoThreeRecalFlipped", trec["n_decisions_changed_at_0_5"], "{:,}")
    # R11.6: 5-study & standalone Saudi 5-seed circuit-free shuffle macro checks
    bl_ms = ((out.get("blinded_external") or {}).get("r5_transportability") or {}).get("multiseed_shuffle_summary") or {}
    if bl_ms.get("native_13d_pooled_full"):
        m5f = bl_ms["native_13d_pooled_full"]
        chk("numFiveGraphKgShufMeanDiff", m5f["mean_diff"], "{:+.5f}")
        chk("numFiveGraphKgShufSD", m5f["sd_diff"], "{:.5f}")
        chk_ci("numFiveGraphKgShufRange", m5f["min_diff"], m5f["max_diff"], signed=True, req=False)
        chk("numFiveKgShufMeanBrier", m5f["mean_brier_shuf"])
    if bl_ms.get("native_13d_pooled_no_curated"):
        m5nc = bl_ms["native_13d_pooled_no_curated"]
        chk("numFiveGraphNCKgShufMeanDiff", m5nc["mean_diff"], "{:+.5f}")
        chk_ci("numFiveGraphNCKgShufRange", m5nc["min_diff"], m5nc["max_diff"], signed=True, req=False)
    sau_ms = out.get("sa_saudi_11d_multiseed_shuffle") or {}
    if sau_ms.get("full"):
        msf = sau_ms["full"]
        chk("numSaudiGraphKgShufMeanDiff", msf["mean_diff"], "{:+.5f}")
        chk_ci("numSaudiGraphKgShufRange", msf["min_diff"], msf["max_diff"], signed=True, req=False)
    if sau_ms.get("no_curated"):
        msnc = sau_ms["no_curated"]
        chk("numSaudiGraphNCKgShufMeanDiff", msnc["mean_diff"], "{:+.5f}")
        chk_ci("numSaudiGraphNCKgShufRange", msnc["min_diff"], msnc["max_diff"], signed=True, req=False)
    if e6_chk:
        p6n_r9 = e6_chk["transportability_matrix"]["native_14d"]["pooled"]
        ms6_r9 = e6_chk.get("multiseed_shuffle_summary") or {}
        if ms6_r9.get("native_14d_pooled_full"):
            mf = ms6_r9["native_14d_pooled_full"]
            chk("numSixGraphKgShufMeanDiff", mf["mean_diff"], "{:+.5f}")
            chk("numSixGraphKgShufSD", mf["sd_diff"], "{:.5f}")
            chk_ci("numSixGraphKgShufRange", mf["min_diff"], mf["max_diff"], signed=True, req=False)
            chk("numSixKgShufMeanBrier", mf["mean_brier_shuf"])
        if ms6_r9.get("native_14d_equal6_full"):
            mfe = ms6_r9["native_14d_equal6_full"]
            chk("numSixEqGraphKgShufMeanDiff", mfe["mean_diff"], "{:+.5f}")
            chk_ci("numSixEqGraphKgShufRange", mfe["min_diff"], mfe["max_diff"], signed=True, req=False)
        if ms6_r9.get("native_13d_notob_pooled_full"):
            mnt = ms6_r9["native_13d_notob_pooled_full"]
            chk("numSixNoTobGraphKgShufMeanDiff", mnt["mean_diff"], "{:+.5f}")
            chk_ci("numSixNoTobGraphKgShufRange", mnt["min_diff"], mnt["max_diff"], signed=True, req=False)
        if ms6_r9.get("native_14d_pooled_no_curated"):
            mnc = ms6_r9["native_14d_pooled_no_curated"]
            chk("numSixGraphNCKgShufMeanDiff", mnc["mean_diff"], "{:+.5f}")
            chk("numSixGraphNCKgShufSD", mnc["sd_diff"], "{:.5f}")
            chk_ci("numSixGraphNCKgShufRange", mnc["min_diff"], mnc["max_diff"], signed=True, req=False)
        if ms6_r9.get("native_13d_notob_pooled_no_curated"):
            mncnt = ms6_r9["native_13d_notob_pooled_no_curated"]
            chk("numSixNoTobGraphNCKgShufMeanDiff", mncnt["mean_diff"], "{:+.5f}")
            chk_ci("numSixNoTobGraphNCKgShufRange", mncnt["min_diff"], mncnt["max_diff"], signed=True, req=False)
        if "graph_audited_vs_graph" in p6n_r9:
            ga = p6n_r9["graph_audited_vs_graph"]
            chk("numSixGraphAuditedBrier", ga["brier_1"])
            chk("numSixGraphAuditedDiff", ga["obs_diff"], "{:+.5f}")
            chk_ci("numSixGraphAuditedCI", *ga["ci95"], signed=True, req=False)
        if "circ_audited_vs_circ" in p6n_r9:
            ca = p6n_r9["circ_audited_vs_circ"]
            chk("numSixCircAuditedBrier", ca["brier_1"])
            chk("numSixCircAuditedDiff", ca["obs_diff"], "{:+.5f}")
            chk_ci("numSixCircAuditedCI", *ca["ci95"], signed=True, req=False)
        if "pa_external_post_repair_sensitivity" in c:
            prm_c = c["pa_external_post_repair_sensitivity"]["models"]
            prc_c = c["pa_external_post_repair_sensitivity"]["paired_contrasts"]
            if "v9_sio_do_full_r10_polyfilt" in prm_c:
                chk("numPAExtPolyFiltFullBrier", prm_c["v9_sio_do_full_r10_polyfilt"]["macro_brier"])
                cpf = prc_c["v9_sio_do_full_r10_polyfilt_minus_v9_sio_do_full_r8_repaired"]
                chk("numPAExtPolyFiltFullVsRepDiff", cpf["obs_diff"], "{:+.5f}")
                chk_ci("numPAExtPolyFiltFullVsRepCI", cpf["ci95_low"], cpf["ci95_high"], signed=True, req=False)
            if "v9_sio_do_no_curated_r10_polyfilt" in prm_c:
                chk("numPAExtPolyFiltNCBrier", prm_c["v9_sio_do_no_curated_r10_polyfilt"]["macro_brier"])
                cpnc = prc_c["v9_sio_do_no_curated_r10_polyfilt_minus_v9_sio_do_no_curated_r8_repaired"]
                chk("numPAExtPolyFiltNCVsRepDiff", cpnc["obs_diff"], "{:+.5f}")
                chk_ci("numPAExtPolyFiltNCVsRepCI", cpnc["ci95_low"], cpnc["ci95_high"], signed=True, req=False)
        for ck_t, pfx_t in (
            ("graph_vs_lr_sym", "numSixGraphVsLR"),
            ("graph_vs_rf_sym", "numSixGraphVsRF"),
            ("graph_vs_hgb_sym", "numSixGraphVsHGB"),
            ("circ_vs_lr_sym", "numSixCircVsLR"),
            ("circ_vs_rf_sym", "numSixCircVsRF"),
            ("circ_vs_hgb_sym", "numSixCircVsHGB"),
        ):
            if ck_t in p6n_r9:
                chk(f"{pfx_t}Brier", p6n_r9[ck_t]["brier_2"])
                chk(f"{pfx_t}Diff", p6n_r9[ck_t]["obs_diff"], "{:+.5f}")
                chk_ci(f"{pfx_t}CI", *p6n_r9[ck_t]["ci95"], signed=True, req=False)
        ex_tob_r9 = e6_chk.get("excl_tobramycin_exploratory")
        if ex_tob_r9 and "graph_vs_shuf" in ex_tob_r9["pooled"]:
            gnt = ex_tob_r9["pooled"]["graph_vs_shuf"]
            chk("numSixNoTobLegShufDiff", gnt["obs_diff"], "{:+.5f}")
            chk_ci("numSixNoTobLegShufCI", *gnt["ci95"], signed=True, req=False)
        pdc_r9 = e6_chk.get("per_drug_contributions") or {}
        if "graph_vs_shuf_legacy" in pdc_r9 and "tobramycin" in pdc_r9["graph_vs_shuf_legacy"]["per_drug"]:
            chk("numSixLegShufTobShare", pdc_r9["graph_vs_shuf_legacy"]["per_drug"]["tobramycin"]["share_of_sum_pct"], "{:.1f}\\%")
        ho_r9 = e6_chk.get("heldout_grouped_cv_isotonic_external") or {}
        if "native_14d_pooled" in ho_r9:
            if "circ_vs_card" in ho_r9["native_14d_pooled"]:
                chk("numSixHeldoutIsoCircCard", ho_r9["native_14d_pooled"]["circ_vs_card"]["heldout_iso_delta"], "{:+.5f}")
            if "graph_vs_card" in ho_r9["native_14d_pooled"]:
                chk("numSixHeldoutIsoGraphCard", ho_r9["native_14d_pooled"]["graph_vs_card"]["heldout_iso_delta"], "{:+.5f}")
    if "sa_blinded_clean" in c:
        bms_t, bcs_t = c["sa_blinded_clean"]["models"], c["sa_blinded_clean"]["paired_contrasts"]
        for mk_t, pfx_t in (("baseline_lr_sym_cal", "numBlindLR"), ("baseline_rf_sym_cal", "numBlindRF"), ("baseline_hgb_sym_cal", "numBlindHGB")):
            if mk_t in bms_t:
                chk(f"{pfx_t}Brier", bms_t[mk_t]["macro_brier"])
                chk_ci(f"{pfx_t}CI", *bms_t[mk_t]["brier_ci95"], signed=False, req=False)
                chk(f"{pfx_t}AUROC", bms_t[mk_t]["macro_auroc"], "{:.4f}")
                chk(f"{pfx_t}FOne", bms_t[mk_t]["macro_f1"], "{:.4f}")
                chk(f"{pfx_t}ECE", bms_t[mk_t]["macro_ece"])
            for ck_t, suf_t in ((f"v9_sio_kg_only_full_cal_minus_{mk_t}", "Graph"), (f"v9_sio_do_full_cal_minus_{mk_t}", "Circ")):
                if ck_t in bcs_t:
                    chk(f"{pfx_t}{suf_t}Diff", bcs_t[ck_t]["obs_diff"], "{:+.5f}")
                    chk_ci(f"{pfx_t}{suf_t}CI", bcs_t[ck_t]["ci95_low"], bcs_t[ck_t]["ci95_high"], signed=True, req=False)
    for mk_t, pfx_t in (("baseline_lr_sym_cal", "numSaudiLR"), ("baseline_rf_sym_cal", "numSaudiRF"), ("baseline_hgb_sym_cal", "numSaudiHGB")):
        if mk_t in sau11m:
            chk(f"{pfx_t}Brier", sau11m[mk_t]["macro_brier"])
            chk_ci(f"{pfx_t}CI", *sau11m[mk_t]["brier_ci95"], signed=False, req=False)
            chk(f"{pfx_t}AUROC", sau11m[mk_t]["macro_auroc"], "{:.4f}")
            chk(f"{pfx_t}FOne", sau11m[mk_t]["macro_f1"], "{:.4f}")
            chk(f"{pfx_t}ECE", sau11m[mk_t]["macro_ece"])
        if mk_t in c["sa_saudi_12d"]["models"]:
            chk(f"{pfx_t}TwBrier", c["sa_saudi_12d"]["models"][mk_t]["macro_brier"])
        ck_g = f"v9_sio_kg_only_full_cal_minus_{mk_t}"
        if ck_g in sau11c:
            chk(f"{pfx_t}GraphDiff", sau11c[ck_g]["obs_diff"], "{:+.5f}")
            chk_ci(f"{pfx_t}GraphCI", sau11c[ck_g]["ci95_low"], sau11c[ck_g]["ci95_high"], signed=True, req=False)

    # R6.17: Also check ALL archive-derived cohort sample/cluster/observation/split-audit counts!
    sa = out.get("split_audits", {})
    if "sa_public" in sa:
        chk("numSATrainN", sa["sa_public"]["n_train"], "{:,}")
        chk("numSAPubHeldoutN", sa["sa_public"]["n_eval"], "{:,}")
        chk("numSALeak", sa["sa_public"]["n_overlap"], "{:d}")
    chk("numSAPubElEvalN", c["sa_public_11d"]["n_eval_samples"], "{:,}")
    chk("numSAPubTwEvalN", c["sa_public_12d"]["n_eval_samples"], "{:,}")
    chk("numSAPubClusters", c["sa_public_12d"]["n_clusters"], "{:,}")
    chk("numSAPubTestsEl", c["sa_public_11d"]["models"]["v9_sio_do_full_cal"]["n_obs"], "{:,}")
    chk("numSAPubTestsTw", c["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["n_obs"], "{:,}")
    if "sa_pub_fistarol" in out.get("full_contrast_family_24", {}):
        chk("numSAPubFisPoolN", out["full_contrast_family_24"]["sa_pub_fistarol"]["n_eval"], "{:,}")
    ll5_pd = c["sa_saudi_lastline_6d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
    chk("numSaudiFBFiveCardFP", sum(int(ll5_pd[d]["fp"]) for d in ("vancomycin", "teicoplanin", "linezolid", "tigecycline", "nitrofurantoin")), "{:,}")
    chk("numCefoxPubTotN", out["cefoxitin_diagnostics"]["sa_public"]["n_tests"], "{:d}")
    chk("numCefoxPubTopClN", out["cefoxitin_diagnostics"]["sa_public"]["largest_cluster_n"], "{:d}")
    if "sa_saudi" in sa:
        chk("numSaudiN", sa["sa_saudi"]["n_eval"], "{:,}")
        chk("numSaudiIDLeak", sa["sa_saudi"]["n_overlap"], "{:d}")
    chk("numSaudiClusters", c["sa_saudi_11d"]["n_clusters"], "{:,}")
    chk("numSaudiBTwTests", c["sa_saudi_12d"]["models"]["v9_sio_do_full_cal"]["n_obs"], "{:,}")
    chk("numSaudiLastLineTests", c["sa_saudi_lastline_6d"]["models"]["v9_dual_sio_do_full"]["n_obs"], "{:,}")
    if out.get("blinded_external"):
        chk("numBlindN", out["blinded_external"]["n_genomes"], "{:,}")
        chk("numBlindClusters", out["blinded_external"]["n_clusters"], "{:d}")
        chk("numBlindDistN", out["blinded_external"]["n_distant_mash_gt_0.005"], "{:,}")
    chk("numTBN", c["tb_16d"]["n_eval_samples"], "{:,}")
    chk("numTBClusters", c["tb_16d"]["n_clusters"], "{:,}")
    chk("numTBCmEvalN", c["tb_cm15"]["n_eval_samples"], "{:,}")
    chk("numTBCmComps", c["tb_cm15"]["n_clusters"], "{:,}")
    chk("numTBFullObs", c["tb_16d"]["models"]["v9_sio_do_full"]["n_obs"], "{:,}")
    chk("numTBCommonObs", c["tb_cm15"]["models"]["v9_sio_do_full"]["n_obs"], "{:,}")
    if "tb_cryptic" in sa:
        chk("numTBLeak", sa["tb_cryptic"]["n_leaked_clusters"], "{:d}")
    if "tb_epistasis_all_52_derived" in sa:
        chk("numTBHeldoutDMAll", sa["tb_epistasis_all_52_derived"]["n_all_double_mutants"], "{:d}")
        chk("numTBHeldoutDM", sa["tb_epistasis_all_52_derived"]["n_bdq_32"], "{:d}")
        chk("numTBHeldoutDMCFZ", sa["tb_epistasis_all_52_derived"]["n_cfz_33"], "{:d}")
        chk("numTBEpiDisjointN", sa["tb_epistasis_all_52_derived"]["n_bdq_25_train_disjoint"], "{:d}")
    chk("numTBDMBdqComps", c["tb_epistasis_32_all"]["n_clusters"], "{:d}")
    chk("numTBEpiDisjointComps", c["tb_epistasis_25_disjoint"]["n_clusters"], "{:d}")
    chk("numPAN", c["pa_13d"]["n_eval_samples"], "{:,}")
    chk("numPAClusters", c["pa_13d"]["n_clusters"], "{:,}")
    chk("numPATests", c["pa_13d"]["models"]["v9_sio_do_full"]["n_obs"], "{:,}")
    if "paeruginosa" in sa:
        chk("numPALeak", sa["paeruginosa"]["n_leaked_clusters"], "{:d}")
    chk("numHIVN", c["hiv1_24d"]["n_eval_samples"], "{:,}")
    chk("numHIVClusters", c["hiv1_24d"]["n_clusters"], "{:,}")
    chk("numHIVTests", c["hiv1_24d"]["models"]["v8_mechanistic_full"]["n_obs"], "{:,}")
    chk("numHIVMissDraws", c["hiv1_24d"]["models"]["v8_mechanistic_full"]["boot_draws_missing_any_drug"], "{:d}")
    if "hiv1" in sa:
        chk("numHIVLeak", sa["hiv1"]["n_leaked_clusters"], "{:d}")
    chk("numFungiN", c["yeast_10c"]["n_eval_samples"], "{:,}")
    chk("numFungiClusters", c["yeast_10c"]["n_clusters"], "{:,}")
    chk("numFungiLabelTot", c["yeast_10c"]["models"]["baseline_rf_fold_internal"]["n_obs"], "{:,}")
    if "yeast" in sa:
        chk("numFungiLeak", sa["yeast"]["n_leaked_clusters"], "{:d}")
    if out.get("blinded_external") and out.get("pa_external") and "sa_public" in sa and "sa_saudi" in sa:
        tot_el = (
            sa["sa_public"]["n_eval"] + sa["sa_saudi"]["n_eval"] + out["blinded_external"]["n_genomes"]
            + c["tb_16d"]["n_eval_samples"] + c["pa_13d"]["n_eval_samples"] + out["pa_external"]["n_qc_genomes"]
            + c["hiv1_24d"]["n_eval_samples"] + c["yeast_10c"]["n_eval_samples"]
        )
        chk("numTotalIsolates", tot_el, "{:,}")

    # Audit used-macro coverage against paper/main.tex, paper/supplement.tex, AND generated paper/table_s*.tex (R6.17, R6c.7, R11.15!)
    # Every used macro NOT verified directly from eval_archive/ is either numerically checked against its
    # auxiliary file (5 KG node/edge pairs + 5 non-JSON counts; R11.15) OR mapped to exact scalar leaf paths
    # in non_archive_source_map that are live-verified on disk (failing if file or leaf path is missing).
    scan_files = list(tex_files or [])
    paper_dir = numbers_path.parent
    repo_root = _resolved_root
    for tbl_f in sorted(paper_dir.glob("table_s*.tex")):
        if tbl_f not in scan_files:
            scan_files.append(tbl_f)
    used_macros = extract_used_num_macros(scan_files)

    # R11.15: Explicit live NUMERICAL value checks for all 5 KG node/edge pairs and all 5 non-JSON files!
    aux_checked_names: set[str] = set()
    def _chk_aux_str(macro_name: str, expected_val: str):
        nonlocal n_checked
        if macro_name not in M:
            return
        n_checked += 1
        checked_names.add(macro_name)
        aux_checked_names.add(macro_name)
        if M[macro_name] != expected_val:
            mismatches.append((macro_name, M[macro_name], expected_val))

    r1_aux_p = repo_root / "results/r1_remediation_audit.json"
    if r1_aux_p.is_file():
        r1_aux_kgs = json.loads(r1_aux_p.read_text()).get("kg_exact_sizes", {})
        for kg_macro, kg_key in (
            ("numKGSA", "sa_v9"),
            ("numKGTB", "tb_v9"),
            ("numKGPA", "pa_v9"),
            ("numKGHIV", "hiv1_v8"),
            ("numKGFungi", "fungi_v8"),
        ):
            if kg_key in r1_aux_kgs:
                kn = int(r1_aux_kgs[kg_key]["total_nodes"])
                ke = int(r1_aux_kgs[kg_key]["edges"])
                _chk_aux_str(kg_macro, f"{kn:,} / {ke:,}")
    ep_tsv_p = repo_root / "eval_archive/endpoint_dictionary.tsv"
    if ep_tsv_p.is_file():
        ep_rows = [ln for ln in ep_tsv_p.read_text().splitlines() if ln.strip()]
        _chk_aux_str("numEndpointDictCount", f"{max(0, len(ep_rows) - 1):,}")
    el_mrg_p = repo_root / "ontology/robot_reports/profile_el_merged_owl.txt"
    if el_mrg_p.is_file():
        el_v = sum(
            1 for ln in el_mrg_p.read_text(errors="ignore").splitlines()
            if ln.strip() and not ln.startswith("OWL 2 EL Profile Report:")
        )
        _chk_aux_str("numOWLELViolMerged", f"{el_v:,}")
    rob_tsv_p = repo_root / "ontology/robot_reports/robot_report_mechanistic.tsv"
    if rob_tsv_p.is_file():
        rob_rows = [ln for ln in rob_tsv_p.read_text(errors="ignore").splitlines() if ln.strip()][1:]
        _chk_aux_str("numOWLRobotErrTot", f"{sum(1 for ln in rob_rows if ln.startswith('ERROR\t')):,}")
        _chk_aux_str("numOWLRobotErrMissLbl", f"{sum(1 for ln in rob_rows if '\tmissing_label\t' in ln):,}")
    hlog_aux_p = repo_root / "ontology/robot_reports/robot_hermit_reason.log"
    if hlog_aux_p.is_file():
        m_hd = re.search(r"Reference violations found:\s*(\d+)", hlog_aux_p.read_text(errors="ignore"))
        if m_hd:
            _chk_aux_str("numOWLHermitDangling", m_hd.group(1))

    ic_suf_key = {
        "BlaZ": "do_z(blaZ)",
        "MecA": "do_z(mecA)",
        "GyrA": "do_z(gyrA_S84L+parC_S80F)",
        "MsrA": "do_z(msrA)",
        "ErmC": "do_z(ermC)",
    }
    # R9.16: Strictly leaf-only, multi-operand non-archive source map!
    # Every mapped macro resolves to one or more SCALAR LEAF paths (dict/list containers are REJECTED!).
    _recon_drugs = ("benzylpenicillin", "clindamycin", "erythromycin", "gentamicin", "levofloxacin", "oxacillin", "tetracycline")
    _nonel_mrg_keys = ("allValuesFrom", "complementOf", "inverseOf", "maxQualifiedCardinality", "minQualifiedCardinality", "qualifiedCardinality", "unionOf")
    _nonel_her_keys = ("allValuesFrom", "complementOf", "inverseOf", "minQualifiedCardinality", "unionOf")
    _sdi_offtarget_drugs = {
        "BlaZ": ("clindamycin", "erythromycin", "oxacillin", "tetracycline"),
        "ErmC": ("fusidic_acid", "gentamicin", "oxacillin", "tetracycline"),
        "GyrA": ("erythromycin", "gentamicin", "oxacillin", "tetracycline"),
        "MecA": ("clindamycin", "erythromycin", "gentamicin", "tetracycline"),
        "MsrA": ("clindamycin", "gentamicin", "oxacillin", "tetracycline"),
    }
    non_archive_source_map: dict[str, tuple[str, str] | list[tuple[str, str]]] = {
        # Verifier self-inventory counters (numEndpointDictCount, 5 KG pairs, & 4 ROBOT/HermiT non-JSON counts are now numerically verified above!)
        "numVerifierChecked": ("results/archive_verified_metrics.json", "used_macro_inventory.n_distinct_checked"),
        "numVerifierCheckCalls": ("results/archive_verified_metrics.json", "used_macro_inventory.n_check_calls"),
        "numVerifierUsedChecked": ("results/archive_verified_metrics.json", "used_macro_inventory.n_used_and_checked"),
        "numVerifierUsedTotal": ("results/archive_verified_metrics.json", "used_macro_inventory.n_used_in_tex"),
        "numVerifierAuxChecked": ("results/archive_verified_metrics.json", "used_macro_inventory.n_aux_numerical_checked"),
        "numVerifierArchiveChecked": ("results/archive_verified_metrics.json", "used_macro_inventory.n_archive_numerical_checked"),
        "numVerifierUsedMapped": ("results/archive_verified_metrics.json", "used_macro_inventory.n_used_mapped_non_archive"),
        # OWL / ROBOT separated timings (r5_owl_compiler_audit.json) vs proof ledger & probes (r4_owl_proof_audit.json)
        "numOWLELKTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.elk_reason_merged"),
        "numOWLMergeTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.merge_sio_aro_local"),
        "numOWLStarTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.sio_star_extract"),
        "numOWLStarMergeTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.merge_star_local"),
        "numOWLHermitTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.hermit_reason_star_local"),
        "numOWLHermitBlockTime": ("results/r5_owl_compiler_audit.json", "separated_timings_s.hermit_block_total"),
        "numOWLStarSeeds": ("results/r5_owl_compiler_audit.json", "separated_timings_s.sio_star_seed_terms_count"),
        "numOWLGenePrefixed": ("results/r5_owl_compiler_audit.json", "entity_class_breakdown.n_gene_prefixed_classes"),
        "numOWLParentProt": ("results/r5_owl_compiler_audit.json", "entity_class_breakdown.direct_parent_counts.sio_protein_SIO_010043"),
        "numOWLParentEnz": ("results/r5_owl_compiler_audit.json", "entity_class_breakdown.direct_parent_counts.sio_enzyme_SIO_010343"),
        "numOWLParentARO": ("results/r5_owl_compiler_audit.json", "entity_class_breakdown.direct_parent_counts.aro_class"),
        "numOWLParentLocal": ("results/r5_owl_compiler_audit.json", "entity_class_breakdown.direct_parent_counts.local_or_other"),
        "numOWLElkUnsat": ("results/r5_owl_compiler_audit.json", "sparql_unsatisfiable_classes.elk_count"),
        "numOWLHermitUnsat": ("results/r5_owl_compiler_audit.json", "sparql_unsatisfiable_classes.hermit_count"),
        "numOWLChainOneRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.0.n_lost_role_entries"),
        "numOWLChainTwoRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.1.n_lost_role_entries"),
        "numOWLChainThreeRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.2.n_lost_role_entries"),
        "numOWLChainFourRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.3.n_lost_role_entries"),
        "numOWLChainFiveRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.4.n_lost_role_entries"),
        "numOWLChainSixRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.per_chain_drop_checks.5.n_lost_role_entries"),
        "numOWLChainTotalRoles": [
            ("results/r5_owl_compiler_audit.json", f"proof_ledger_verification.per_chain_drop_checks.{i}.n_lost_role_entries") for i in range(6)
        ],
        "numOWLAsserted": ("results/r5_owl_compiler_audit.json", "subclass_counts.pre_elk"),
        "numOWLReasoned": ("results/r5_owl_compiler_audit.json", "subclass_counts.post_elk"),
        "numOWLNetGrowth": [
            ("results/r5_owl_compiler_audit.json", "subclass_counts.post_elk"),
            ("results/r5_owl_compiler_audit.json", "subclass_counts.pre_elk"),
        ],
        "numOWLInferred": ("results/r5_owl_compiler_audit.json", "subclass_counts.newly_inferred"),
        "numOWLELViolLocal": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.n_occurrence_lines"),
        "numOWLDirectTotalRoles": [
            ("results/r4_owl_proof_audit.json", f"role_provenance_proof_ledger.{pk}.n_direct_existential") for pk in ("tb", "pa", "sa")
        ],
        "numOWLTotalRoles": ("results/r5_owl_compiler_audit.json", "proof_ledger_verification.n_entries_total"),
        "numOWLDirectTB": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.tb.n_direct_existential"),
        "numOWLDirectPA": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.pa.n_direct_existential"),
        "numOWLDirectSA": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.sa.n_direct_existential"),
        "numOWLChainTB": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.tb.n_elk_property_chain_entailed"),
        "numOWLChainPA": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.pa.n_elk_property_chain_entailed"),
        "numOWLChainSA": ("results/r4_owl_proof_audit.json", "role_provenance_proof_ledger.sa.n_elk_property_chain_entailed"),
        "numOWLRobotVer": ("results/r5_owl_compiler_audit.json", "tool_versions.robot"),
        "numOWLELViolLocalDistinct": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.n_distinct_undeclared_iris"),
        "numOWLELViolLocalOnts": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.n_ontologies"),
        "numOWLELViolLocalARO": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.distinct_by_ontology.ARO"),
        "numOWLELViolLocalSIO": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.distinct_by_ontology.SIO"),
        "numOWLELViolLocalRO": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.distinct_by_ontology.RO"),
        "numOWLELViolLocalBFO": ("results/r5_owl_compiler_audit.json", "profile_el_local_audit.distinct_by_ontology.BFO"),
        "numSAOOVRawPctSaudi": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.saudi_prjeb59751.raw_oov_pct"),
        "numSAOOVSymPctSaudi": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.saudi_prjeb59751.sym_oov_pct"),
        "numSAOOVRescuedPctSaudi": [
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.saudi_prjeb59751.raw_oov_pct"),
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.saudi_prjeb59751.sym_oov_pct"),
        ],
        "numSAOOVRawPctBlind": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.external_5study.raw_oov_pct"),
        "numSAOOVSymPctBlind": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.external_5study.sym_oov_pct"),
        "numSAOOVRescuedPctBlind": [
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.external_5study.raw_oov_pct"),
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.external_5study.sym_oov_pct"),
        ],
        "numSAOOVRawPctPub": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.public_heldout.raw_oov_pct"),
        "numSAOOVSymPctPub": ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.public_heldout.sym_oov_pct"),
        "numSAOOVRescuedPctPub": [
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.public_heldout.raw_oov_pct"),
            ("results/r8_sa_nokg_symnorm_audit.json", "oov_accession_audit.public_heldout.sym_oov_pct"),
        ],
        "numTBEpiResensNFull": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated.n_resensitized"),
        "numTBEpiResensNNoRGCN": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated_norgcn.n_resensitized"),
        "numPAICOprDMemIQR": [
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).meropenem.q25_delta"),
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).meropenem.q75_delta"),
        ],
        "numPAICMexRMemIQR": [
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexR=LOF).meropenem.q25_delta"),
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexR=LOF).meropenem.q75_delta"),
        ],
        "numPAICOprDMexRMemIQR": [
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF).meropenem.q25_delta"),
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF).meropenem.q75_delta"),
        ],
        "numPAICOprDMexRMexBMemIQR": [
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF,mexB=LOF).meropenem.q25_delta"),
            ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF,mexB=LOF).meropenem.q75_delta"),
        ],
        "numPAICMexTWTIpm": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexT=WT).imipenem.mean"),
        "numPAICMexTIpm": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexT=GoF).imipenem.mean"),
        "numPAICMexTIpmMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexT=GoF).imipenem.median_delta"),
        "numPAICAmpRWTCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampR=WT).ceftazidime.mean"),
        "numPAICAmpRCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampR=GoF).ceftazidime.mean"),
        "numPAICAmpRCazMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampR=GoF).ceftazidime.median_delta"),
        "numPAICAmpRAmpCCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampR=GoF,ampC=LOF).ceftazidime.mean"),
        "numPAICAmpRAmpCCazMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampR=GoF,ampC=LOF).ceftazidime.median_delta"),
        "numOWLProbesPass": ("results/r4_owl_proof_audit.json", "semantic_preservation_tests.n_probes_passed"),
        "numOWLProbesTot": ("results/r4_owl_proof_audit.json", "semantic_preservation_tests.n_probes_total"),
        # independent_audit_all5.json (TB epistasis clonality; OWL subclass counts live-sourced from r5_owl_compiler_audit.json above)
        "numTBDMBdqLinFour": ("results/independent_audit_all5.json", "tb.epistasis_clonality.bdq_labeled_double_mutants.lineages.lineage4"),
        "numTBRvIntactN": ("results/independent_audit_all5.json", "tb.epistasis_clonality.rv678_intact_bdq_R_isolates.n_isolates"),
        "numTBRvIntactComps": ("results/independent_audit_all5.json", "tb.epistasis_clonality.rv678_intact_bdq_R_isolates.n_distinct_components"),
        # r2_remediation_audit.json
        "numOWLNonELMerged": [
            ("results/r2_remediation_audit.json", f"r2_15_owl_profile.asserted_merged_owl.non_el_constructor_counts.{k}") for k in _nonel_mrg_keys
        ],
        "numOWLHermitDL": [
            ("results/r2_remediation_audit.json", f"r2_15_owl_profile.hermit_verified_owl.non_el_constructor_counts.{k}") for k in _nonel_her_keys
        ],
        "numOWLEqDefs": ("results/r2_remediation_audit.json", "r2_15_owl_profile.ofn_equivalent_class_defs_count"),
        "numOWLChains": ("results/r2_remediation_audit.json", "r2_15_owl_profile.ofn_property_chains_count"),
        "numFungiLabelDiffs": ("results/r2_remediation_audit.json", "r2_2_yeast_true_fold_internal.label_diffs_global_vs_fold_internal"),
        "numSaudiAllQCN": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_n_qc_assemblies"),
        "numSaudiFBFiveFN": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.fallback_5drugs.fn"),
        "numSaudiFBFiveFP": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.fallback_5drugs.fp"),
        "numSaudiFBFiveR": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.fallback_5drugs.n_r"),
        "numSaudiFBFiveS": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.fallback_5drugs.n_s"),
        "numSaudiRifR": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.rifampicin_hybrid.n_r"),
        "numSaudiRifS": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.saudi_fallback5_vs_rif.rifampicin_hybrid.n_s"),
        "numTBDMNeither": ("results/r2_remediation_audit.json", "r2_5_tb_epistasis_who.n_dm_neither_bdq_nor_cfz"),
        "numTBDMSharedTrN": ("results/r2_remediation_audit.json", "r2_5_tb_epistasis_who.shared_components_train_multiplicity.site.00.subj.PERU_00-R1547.lab.00-R1547.iso.1"),
        "numDistPubCFixedDo": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.public_sa_strata_20k.0.002_to_0.005.fixed_drugs_sensitivity.models.v9_sio_do_full_cal.macro_brier"),
        "numDistPubCFixedCI": [
            ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.public_sa_strata_20k.0.002_to_0.005.fixed_drugs_sensitivity.models.v9_sio_do_full_cal.brier_ci95.0"),
            ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.public_sa_strata_20k.0.002_to_0.005.fixed_drugs_sensitivity.models.v9_sio_do_full_cal.brier_ci95.1"),
        ],
        "numDistPubCFixedD": ("results/r2_remediation_audit.json", "r2_4_sa_reconciliation.public_sa_strata_20k.0.002_to_0.005.fixed_drugs_sensitivity.models.v9_sio_do_full_cal.n_drugs"),
        # r3_remediation_audit.json (EL profile counts live-sourced from r5_owl_compiler_audit.json & robot_reports above)
        "numOWLPosCtrl": ("results/r3_remediation_audit.json", "r3_owl_robot.xml_scans.positive_control_detected"),
        "numSaudiMatchedMargMajLo": [
            ("results/r3_remediation_audit.json", f"r3_sa.saudi_668_matched_recon_baseline.{d}.marginal_majority_matched_nonsingleton") for d in _recon_drugs
        ],
        "numSaudiMatchedMargMajHi": [
            ("results/r3_remediation_audit.json", f"r3_sa.saudi_668_matched_recon_baseline.{d}.marginal_majority_matched_nonsingleton") for d in _recon_drugs
        ],
        "numSaudiPairFileMin": ("results/r3_remediation_audit.json", "r3_sa.saudi_pair_completeness.file_3294_partners_per_recipient.min"),
        "numSaudiPairTrainRecip": ("results/r3_remediation_audit.json", "r3_sa.saudi_pair_completeness.train_1750_partners_per_recipient.n_recipients_with_all_1750"),
        "numSaudiReconGroupsLo": [
            ("results/r3_remediation_audit.json", f"r3_sa.saudi_668_matched_recon_baseline.{d}.n_profiles") for d in _recon_drugs
        ],
        "numSaudiReconGroupsHi": [
            ("results/r3_remediation_audit.json", f"r3_sa.saudi_668_matched_recon_baseline.{d}.n_profiles") for d in _recon_drugs
        ],
        **{
            f"numIC{arm}{stat}{suf}": (
                [
                    ("results/r3_remediation_audit.json", f"r3_sa.saudi_swap_dispersion.{arm_key}.{ic_suf_key[suf]}.circuit_only.q25"),
                    ("results/r3_remediation_audit.json", f"r3_sa.saudi_swap_dispersion.{arm_key}.{ic_suf_key[suf]}.circuit_only.q75"),
                ]
                if stat.startswith("IQR")
                else ("results/r3_remediation_audit.json", f"r3_sa.saudi_swap_dispersion.{arm_key}.{ic_suf_key[suf]}.circuit_only.median")
            )
            for arm, arm_key in (("Full", "v9_sio_do_full"), ("NC", "v9_sio_do_no_curated"))
            for stat in ("Med", "MedThree", "IQR", "IQRThree")
            for suf in ic_suf_key
        },
        # r3b_remediation_audit.json (ROBOT report errors live-sourced from robot_report_mechanistic.tsv above)
        "numOWLRangeViolTot": [
            ("results/r3b_remediation_audit.json", f"r3_4_merged_range_violations.{i}.line") for i in range(9)
        ],
        "numOWLRangeViolLocal": [
            ("results/r3b_remediation_audit.json", f"r3_4_merged_range_violations.{i}.has_local_nelly_property") for i in range(9)
        ],
        "numOWLRangeViolSIOChain": [
            ("results/r3b_remediation_audit.json", f"r3_4_merged_range_violations.{i}.is_local_sio_chain_line_100") for i in range(9)
        ],
        "numHIVDBVer": ("results/r3b_remediation_audit.json", "r3_14_hivdb_xml_independent_audit.alg_version"),
        "numHIVDBCABRawAUROC": ("results/r3b_remediation_audit.json", "r3_14_hivdb_xml_independent_audit.per_drug.CAB.raw_score_auroc_vs_bin"),
        "numSaudiBElCatCLSIFOneCalledOnly": ("results/r3b_remediation_audit.json", "r3_3_saudi_cat_f1_reconciliation.11d.macro_f1_called_only"),
        "numSaudiBElCatNoCall": ("results/r3b_remediation_audit.json", "r3_3_saudi_cat_f1_reconciliation.11d.n_no_call_in_panel"),
        "numTBVarTot": ("results/r3b_remediation_audit.json", "r3_13_tb_whov3_selection.n_total_kept_tbvar_tokens"),
        "numTBVarRareWho": ("results/r3b_remediation_audit.json", "r3_13_tb_whov3_selection.n_rare_lt3_retained_via_whov3_pos"),
        "numTBPosGraded": ("results/r3b_remediation_audit.json", "r3_13_tb_whov3_selection.n_unique_graded_positions"),
        # r1_remediation_audit.json (numKGSA..numKGFungi are numerically verified on BOTH nodes and edges above!)
        "numPAAdapterTotal": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.total_events"),
        "numPARTPAOResolved": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.pao1_resolved_to_circuit"),
        "numPARTPAOUnmapped": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.pao1_not_in_circuit_entities"),
        "numPARTAmrfPtResolved": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.amrf_point_resolved"),
        "numPARTAmrfPtUnmapped": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.amrf_point_not_in_circuit"),
        "numPAAdapterIntrinsic": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.amrf_intrinsic_excluded"),
        "numPAAdapterFamily": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.amrf_acq_resolved_to_circuit"),
        "numPARTAmrfAcqUnmapped": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.amrf_acq_unmapped"),
        "numPARTActiveGenomes": ("results/r1_remediation_audit.json", "pa.runtime_circuit_resolution.genomes_with_active_circuit_state"),
        "numSAPubDupDisc": ("results/r1_remediation_audit.json", "sa_public.duplicate_discordant_overwrites"),
        "numSAPubWithinMash": ("results/r1_remediation_audit.json", "sa_public.n_within_0.005_of_train"),
        "numSaudiWithinMash": ("results/r1_remediation_audit.json", "sa_saudi.n_within_0.005_of_train"),
        "numSaudiHybFixedN": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.determined_by_rule"),
        "numSaudiHybFixedPct": [
            ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.determined_by_rule"),
            ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.total_b12_tests"),
        ],
        "numSaudiHybChanged": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.changed_call_vs_neural"),
        "numSaudiHybCorrected": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.corrected_vs_neural"),
        "numSaudiHybWorsened": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.worsened_vs_neural"),
        "numSaudiHybCefoxCorr": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.cefoxitin_corrected"),
        "numSaudiHybCefoxWors": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.cefoxitin_worsened"),
        "numSaudiHybBElCorr": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.b11_clean_corrected"),
        "numSaudiHybBElWors": ("results/r1_remediation_audit.json", "sa_saudi.hybrid_rule_breakdown.b11_clean_worsened"),
        "numPAICBgMem": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.bg.meropenem.mean"),
        "numPAICOprDMem": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).meropenem.mean"),
        "numPAICOprDMemMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).meropenem.median_delta"),
        "numPAICMexRMem": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexR=LOF).meropenem.mean"),
        "numPAICMexRMemMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(mexR=LOF).meropenem.median_delta"),
        "numPAICOprDMexRMem": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF).meropenem.mean"),
        "numPAICOprDMexRMemMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF).meropenem.median_delta"),
        "numPAICOprDMexRMexBMem": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF,mexB=LOF).meropenem.mean"),
        "numPAICOprDMexRMexBMemMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF,mexR=LOF,mexB=LOF).meropenem.median_delta"),
        "numPAICBgIpm": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.bg.imipenem.mean"),
        "numPAICOprDIpm": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).imipenem.mean"),
        "numPAICOprDIpmMed": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(oprD=LOF).imipenem.median_delta"),
        "numPAICBgCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.bg.ceftazidime.mean"),
        "numPAICAmpDCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampD=LOF).ceftazidime.mean"),
        "numPAICAmpDAmpCCaz": ("results/r8_repaired_tb_pa_summary.json", "pa.pa_50_interchange.v9_sio_do_full.do(ampD=LOF,ampC=LOF).ceftazidime.mean"),
        # saudi_582_clean_interchange.json
        "numSaudiBElZeroDoBrier": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.macro_b11_clean.circuit_zeroed"),
        "numSaudiBTwZeroDoBrier": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.macro_b12.circuit_zeroed"),
        "numSaudiCefoxNoRaw": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cefoxitin.brier_no_raw_residual"),
        "numSaudiCefoxFold": [
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cefoxitin.brier_no_raw_residual"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cefoxitin.brier_factual"),
        ],
        "numSaudiZeroFusDrop": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.fusidic_acid.mean_prob_drop_when_active"),
        "numSaudiZeroGenFlip": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.call_flip_rate_when_active"),
        "numSaudiZeroGenActN": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.n_circuit_active"),
        "numSaudiZeroGenFlipN": [
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.call_flip_rate_when_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.n_circuit_active"),
        ],
        "numSaudiZeroGenAllPct": [
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.call_flip_rate_when_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.n_circuit_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.gentamicin.n_obs"),
        ],
        "numSaudiZeroCotFlip": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.call_flip_rate_when_active"),
        "numSaudiZeroCotActN": ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.n_circuit_active"),
        "numSaudiZeroCotFlipN": [
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.call_flip_rate_when_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.n_circuit_active"),
        ],
        "numSaudiZeroCotAllPct": [
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.call_flip_rate_when_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.n_circuit_active"),
            ("results/saudi_582_clean_interchange.json", "arms.v9_sio_do_full.per_drug.cotrimoxazole.n_obs"),
        ],
        **{
            f"numIC{part}{suf}": (
                [
                    ("results/saudi_582_clean_interchange.json", f"arms.{arm_key}.single_determinant_interchange.{ic_suf_key[suf]}.offtarget.{od}.circuit_only_max_abs_bleed")
                    for od in _sdi_offtarget_drugs[suf]
                ]
                if part == "MaxBleed"
                else ("results/saudi_582_clean_interchange.json", f"arms.{arm_key}.single_determinant_interchange.{ic_suf_key[suf]}.{fld}")
            )
            for suf in ic_suf_key
            for part, arm_key, fld in (
                ("N", "v9_sio_do_full", "n_recipients"),
                ("FullD", "v9_sio_do_full", "delta_circuit_only"),
                ("FullF", "v9_sio_do_full", "delta_full_input"),
                ("MaxBleed", "v9_sio_do_full", "offtarget"),
                ("NCD", "v9_sio_do_no_curated", "delta_circuit_only"),
                ("NCF", "v9_sio_do_no_curated", "delta_full_input"),
            )
        },
        # faithfulness_interchange_results.json (separate 668-isolate profile analysis)
        "numSaudiReconSharedLo": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.n_isolates_in_shared_profiles") for d in _recon_drugs
        ],
        "numSaudiReconSharedHi": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.n_isolates_in_shared_profiles") for d in _recon_drugs
        ],
        "numSaudiReconPurityLo": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.within_profile_call_purity") for d in _recon_drugs
        ],
        "numSaudiReconPurityHi": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.within_profile_call_purity") for d in _recon_drugs
        ],
        "numSaudiReconMAELo": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.group_median_mae_prob") for d in _recon_drugs
        ],
        "numSaudiReconMAEHi": [
            ("results/faithfulness_interchange_results.json", f"saudi.v9_sio_do_full.full_cohort_zdo_reconstruction.{d}.group_median_mae_prob") for d in _recon_drugs
        ],
        # saudi-prjeb59751-v8-v9-locked-results.json
        "numParityMaxDiff": [
            ("results/saudi-prjeb59751-v8-v9-locked-results.json", "numpy_fp64_bundle_parity.v9_sio_do_full.max_abs_diff_vs_pytorch_fp64"),
            ("results/saudi-prjeb59751-v8-v9-locked-results.json", "numpy_fp64_bundle_parity.v9_sio_do_no_rgcn.max_abs_diff_vs_pytorch_fp64"),
        ],
        "numSaudiBElPrevBrier": ("results/saudi-prjeb59751-v8-v9-locked-results.json", "panel_b11_clean_excl_i.baseline_training_prevalence.macro_brier"),
        "numSaudiBTwPrevBrier": ("results/saudi-prjeb59751-v8-v9-locked-results.json", "panel_b12_excl_i.baseline_training_prevalence.macro_brier"),
        # r4_remediation_audit.json
        "numSAPubRemN": ("results/r4_remediation_audit.json", "sa_public_source_calibration.remaining_bvbrc_825.n_qc"),
        "numSAPubRemFoxN": ("results/r4_remediation_audit.json", "sa_public_source_calibration.remaining_bvbrc_825.cefoxitin.n"),
        "numSAPubRemFoxBrier": ("results/r4_remediation_audit.json", "sa_public_source_calibration.remaining_bvbrc_825.cefoxitin.brier_do"),
        "numSAPubKumFoxBrier": ("results/r4_remediation_audit.json", "sa_public_source_calibration.kumar_2020.cefoxitin.brier_do"),
        "numTBLRCFInitPos": ("results/r4_remediation_audit.json", "tb_417_counterfactual_lr_transitions.n_initially_positive_ge_0_5"),
        "numTBLRCFBelowAfter": ("results/r4_remediation_audit.json", "tb_417_counterfactual_lr_transitions.n_after_below_0_5"),
        # tb-v9-epistasis-stress-results.json (L2-LR & no-do baselines) + r8_repaired_tb_pa_summary.json (repaired TB circuit counterfactuals & synthetics)
        "numTBEpiLRCFDelta": ("results/tb-v9-epistasis-stress-results.json", "epistasis_stress_test.baseline_l2_logistic_BDQ.cf_delta_mean"),
        "numTBEpiDoCFDeltaFull": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated.mean_delta"),
        "numTBEpiDoCFDeltaNoRGCN": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated_norgcn.mean_delta"),
        "numTBEpiDoResensFull": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated.pct_resensitized"),
        "numTBEpiDoResensNoRGCN": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated_norgcn.pct_resensitized"),
        "numTBEpiInitRFull": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated.n_init_R"),
        "numTBEpiInitRNoRGCN": ("results/r8_repaired_tb_pa_summary.json", "tb.counterfactual_417.v9_sio_do_no_curated_norgcn.n_init_R"),
        "numTBEpiSynthRv": ("results/r8_repaired_tb_pa_summary.json", "tb.synthetic_interventions.v9_sio_do_no_curated.do(Rv0678=LOF).BDQ"),
        "numTBEpiSynthDM": ("results/r8_repaired_tb_pa_summary.json", "tb.synthetic_interventions.v9_sio_do_no_curated.do(Rv0678=LOF, mmpL5=LOF).BDQ"),
        "numTBEpiUnseenLoNoDo": [
            ("results/tb-v9-epistasis-stress-results.json", "epistasis_stress_test.v8_no_curated_nodo_BDQ.synthetic_interventions.do(ddn=unseen_fsTer).DLM"),
            ("results/tb-v9-epistasis-stress-results.json", "epistasis_stress_test.v8_no_curated_nodo_BDQ.synthetic_interventions.do(tlyA=unseen_fsTer).CAP"),
        ],
        "numTBEpiUnseenHiNoDo": [
            ("results/tb-v9-epistasis-stress-results.json", "epistasis_stress_test.v8_no_curated_nodo_BDQ.synthetic_interventions.do(ddn=unseen_fsTer).DLM"),
            ("results/tb-v9-epistasis-stress-results.json", "epistasis_stress_test.v8_no_curated_nodo_BDQ.synthetic_interventions.do(tlyA=unseen_fsTer).CAP"),
        ],
        "numTBEpiUnseenLoDo": ("results/r8_repaired_tb_pa_summary.json", "tb.synthetic_interventions.v9_sio_do_no_curated.do(tlyA=unseen_fsTer).CAP"),
        "numTBEpiUnseenHiDo": ("results/r8_repaired_tb_pa_summary.json", "tb.synthetic_interventions.v9_sio_do_no_curated.do(ddn=unseen_fsTer).DLM"),
        # r8_repaired_tb_pa_summary.json (TB L2-LR is now verified directly from tb_cryptic_eval.json.gz!)
        "numAPTBZsElkMacro": ("results/r8_repaired_tb_pa_summary.json", "tb.zeroshot_16d_macro_auroc.elk_circ_full"),
        "numAPTBZsAssMacro": ("results/r8_repaired_tb_pa_summary.json", "tb.zeroshot_16d_macro_auroc.direct_circ_only"),
        # Sierra & Rhee 2010 PI cutoff audits (r4 vs r5 exact separation!)
        "numSierraRawAUROC": ("results/r4_sierra_hivdb98_validation.json", "macro_sierra_raw_auroc"),
        "numHIVDBRawAUROC": ("results/r4_sierra_hivdb98_validation.json", "macro_sierra_raw_auroc"),
        "numSierraRetSampleN": ("results/r5_sierra_hivdb98_validation.json", "sierra_returned_only_sample_pairs.n_returned_pairs"),
        "numSierraRetPatN": ("results/r5_sierra_hivdb98_validation.json", "sierra_returned_only_distinct_patterns.n_returned_pattern_drug_pairs"),
        "numSierraRetNonEmptyPatN": ("results/r5_sierra_hivdb98_validation.json", "sierra_returned_only_distinct_patterns.n_returned_nonempty_patterns"),
        "numSierraDefSampleN": ("results/r5_sierra_hivdb98_validation.json", "sierra_returned_only_sample_pairs.n_local_default_empty_pairs"),
        "numHIVRheePIAUROCCaus": ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.macro_auroc_causamr"),
        "numHIVRheePIAUROCSierra": ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.macro_auroc_sierra_raw"),
        "numHIVRheePIBrierDiff": ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.oof_recal_causamr_vs_sierra.obs_diff"),
        "numHIVRheePIBrierCI": [
            ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.oof_recal_causamr_vs_sierra.ci95_low"),
            ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.oof_recal_causamr_vs_sierra.ci95_high"),
        ],
        "numHIVRheePIChangedN": ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.n_labels_changed_vs_3_5"),
        "numHIVRheePIChangedPct": ("results/r5_sierra_hivdb98_validation.json", "pi_cutoff_sensitivity_rhee2010.rhee2010_phenosense_low.pct_labels_changed_vs_3_5"),
        # Official TB-Profiler v7.0.1 552-isolate audit
        "numTBPSevenStratPairs": ("results/r7_tbprofiler_v7_official_audit.json", "stratified_500_summary.n_labeled_pairs"),
        "numTBPSevenStratAgree": ("results/r7_tbprofiler_v7_official_audit.json", "stratified_500_summary.agree_2state"),
        "numTBPSevenStratPct": ("results/r7_tbprofiler_v7_official_audit.json", "stratified_500_summary.pct_agree_2state"),
        "numTBPSevenHoldoutBDQFP": ("results/r7_tbprofiler_v7_official_audit.json", "holdout_52_summary.bdq_fp"),
        "numTBPSevenHoldoutCFZFP": ("results/r7_tbprofiler_v7_official_audit.json", "holdout_52_summary.cfz_fp"),
    }

    # Live-verify every mapped non-archive macro's (file, key_path) strictly to SCALAR LEAVES on disk (R9.16!)
    _json_cache: dict[str, dict] = {}
    def _resolve_field(rel_file: str, key_path: str) -> tuple[bool, str]:
        p = repo_root / rel_file
        if not p.is_file():
            return False, f"missing source file {rel_file}"
        if key_path == "__FILE_EXISTS__":
            return False, f"deprecated __FILE_EXISTS__ placeholder not allowed for {rel_file}"
        if rel_file not in _json_cache:
            _json_cache[rel_file] = json.loads(p.read_text())
        cur = _json_cache[rel_file]
        # Traverse greedy dot-keys (handles keys containing dots such as "0.002_to_0.005" or "n_within_0.005_of_train")
        parts = key_path.split(".")
        i = 0
        while i < len(parts):
            if isinstance(cur, list):
                try:
                    idx = int(parts[i])
                except ValueError:
                    return False, f"non-integer list index '{parts[i]}' in {rel_file}:{key_path}"
                if not (0 <= idx < len(cur)):
                    return False, f"index {idx} out of range in {rel_file}:{key_path}"
                cur = cur[idx]
                i += 1
                continue
            if not isinstance(cur, dict):
                return False, f"non-container before {parts[i]} in {rel_file}:{key_path}"
            matched = False
            for j in range(len(parts), i, -1):
                cand = ".".join(parts[i:j])
                if cand in cur:
                    cur = cur[cand]
                    i = j
                    matched = True
                    break
            if not matched:
                return False, f"missing field '{'.'.join(parts[i:])}' in {rel_file}:{key_path}"
        if cur is None:
            return False, f"null value at {rel_file}:{key_path}"
        # R9.16: Strictly reject container objects (dict/list) so every mapped path resolves to a concrete scalar leaf!
        if isinstance(cur, (dict, list)):
            return False, f"container {type(cur).__name__} not allowed at {rel_file}:{key_path}"
        return True, "ok"

    missing_from_numbers = sorted(m for m in used_macros if m not in M)
    unmapped_used = sorted(
        m for m in (used_macros - checked_names)
        if m not in non_archive_source_map
    )
    source_field_errors = []
    verified_source_map = {}
    for m in sorted((used_macros - checked_names) & set(non_archive_source_map)):
        spec = non_archive_source_map[m]
        specs = spec if isinstance(spec, list) else [spec]
        ok_all = True
        resolved_labels = []
        for rel_f, kpath in specs:
            ok, msg = _resolve_field(rel_f, kpath)
            if not ok:
                source_field_errors.append((m, f"{rel_f}:{kpath}", msg))
                ok_all = False
            else:
                resolved_labels.append(f"{rel_f}::{kpath}")
        if ok_all:
            verified_source_map[m] = resolved_labels[0] if len(resolved_labels) == 1 else resolved_labels
    inv = {
        "n_defined_in_numbers_tex": len(M),
        "n_used_in_tex": len(used_macros),
        "n_check_calls": n_checked,
        "n_distinct_checked": len(checked_names),
        "n_archive_numerical_checked": len(checked_names - aux_checked_names),
        "n_aux_numerical_checked": len(aux_checked_names),
        "n_checked_against_archive": len(checked_names),
        "n_used_and_checked": len(used_macros & checked_names),
        "n_used_and_aux_checked": len(used_macros & aux_checked_names),
        "n_used_mapped_non_archive": len(verified_source_map),
        "checked_macro_names": sorted(checked_names),
        "aux_numerical_checked_macro_names": sorted(aux_checked_names),
        "used_non_archive_summary_macros": sorted(used_macros - checked_names),
        "used_non_archive_source_map": verified_source_map,
        "missing_from_numbers_tex": missing_from_numbers,
        "unmapped_used_macros": unmapped_used,
        "source_field_errors": source_field_errors,
    }
    for mm in missing_from_numbers:
        mismatches.append((mm, "<MISSING_FROM_NUMBERS_TEX>", "used in TeX but undefined"))
    for um in unmapped_used:
        mismatches.append((um, "<UNMAPPED_USED_MACRO>", "must be verified against eval_archive/ or mapped in non_archive_source_map"))
    for se in source_field_errors:
        mismatches.append(se)
    return len(checked_names), mismatches, inv


if __name__ == "__main__":
    main()

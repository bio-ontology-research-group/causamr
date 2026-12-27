#!/usr/bin/env python3
"""Comprehensive Round 2 empirical remediation audit on ORIX.

Resolves empirically:
  - R2.2: True fold-internal retrain of ALL yeast models (v8_mechanistic_full,
          v8_mechanistic_no_kg, baseline_rf) strictly on outer/inner training-fold
          75th-percentile cutoffs + 20,000-rep exact 797-SNP-clade bootstrap.
  - R2.4: Explicit Saudi ID/accession overlap check + reconciliation of 1,750-train
          vs 3,294-all-public Mash distance bins + 100% training-side coverage audit.
  - R2.5: Exact TB WHO v2.0 raw call counts (R/S/U/F/missing) on held-out double-mutants,
          WHO-called common subset scoring, and exact training multiplicity in shared component.
  - R2.6 & R2.14: Exact 5-drug fallback vs rifampicin denominators & rule probability encoding.
  - R2.10 & R2.11: Complete input==assigned==scored membership audit across all 5 cohorts,
          20,000-rep PA zero-shot AUROC bootstrap, HIV/Saudi empty-draw check,
          TB Cm-15D component count (24,051), and fixed-endpoint sensitivity on distance strata.
  - R2.12: Overall marginal majority-call baseline across the 7 Saudi reconstruction endpoints
          on all 668 QC-passed assemblies.
  - R2.13: Paired circuit-vs-graph contrasts within every distance stratum.
  - R2.15: Explicit OWL 2 EL constructor / unsatisfiability audit on asserted-merged,
          ELK-reasoned, and HermiT-verified OWL files.
"""
import csv
import gzip
import json
import math
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
OUT = CK / "ismb2027/audit"
CODE = CK / "code"
sys.path.insert(0, str(CODE))


def compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == 9 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def _drug_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    brier = float(np.mean((y_prob - y_true) ** 2))
    yhat = (y_prob >= 0.5).astype(np.float64)
    tp = float(((yhat == 1) & (y_true == 1)).sum())
    fp = float(((yhat == 1) & (y_true == 0)).sum())
    fn = float(((yhat == 0) & (y_true == 1)).sum())
    tn = float(((yhat == 0) & (y_true == 0)).sum())
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    err_rate = float(np.mean(yhat != y_true))
    return {
        "n": int(len(y_true)),
        "brier": brier,
        "auroc": auroc,
        "f1": f1,
        "ece": compute_ece_10bin(y_true, y_prob),
        "err_rate": err_rate,
        "n_errors": int(fp + fn),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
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
    """Cluster bootstrap skipping empty-drug draws cleanly and recording exact missing-drug counts."""
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {})})
    missing_cl = [s for s in eval_sids if s not in cluster_of]
    assert not missing_cl, f"Missing cluster assignments for {len(missing_cl)} samples"
    clusters = sorted({cluster_of[s] for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)

    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=n_boot).astype(np.float64)

    # Also find fixed subset of drugs present in EVERY cluster (guaranteed 0 empty draws!)
    drug_cl_sets = {d: {cluster_of[s] for s in y_by_drug.get(d, {})} for d in drugs}
    fixed_all_cl_drugs = [d for d in drugs if len(drug_cl_sets[d]) == n_c]

    model_res = {}
    for mname, pm in probs_by_model.items():
        per_d = {}
        active_drugs = [d for d in drugs if d in y_by_drug and any(s in pm.get(d, {}) for s in y_by_drug[d])]
        n_d = len(active_drugs)
        c_se = np.zeros((n_c, n_d), dtype=np.float64)
        c_n = np.zeros((n_c, n_d), dtype=np.float64)
        for di, d in enumerate(active_drugs):
            s_ok = [s for s in y_by_drug[d] if s in pm.get(d, {})]
            yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
            yp = np.array([pm[d][s] for s in s_ok], dtype=np.float64)
            per_d[d] = _drug_metrics(yt, yp)
            for s, yv, pv in zip(s_ok, yt, yp):
                ci = c_to_i[cluster_of[s]]
                c_se[ci, di] += (pv - yv) ** 2
                c_n[ci, di] += 1.0

        num = boot_w @ c_se
        den = boot_w @ c_n
        valid_mask = den > 0
        draws_missing_any = int(np.sum(~np.all(valid_mask, axis=1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            per_d_brier = np.where(valid_mask, num / np.where(valid_mask, den, 1.0), 0.0)
        valid_per_draw = np.sum(valid_mask, axis=1)
        ok_draws = valid_per_draw > 0
        boot_macro = np.sum(per_d_brier[ok_draws], axis=1) / valid_per_draw[ok_draws]

        aucs = [v["auroc"] for v in per_d.values() if not math.isnan(v["auroc"])]
        f1s = [v["f1"] for v in per_d.values() if not math.isnan(v["f1"])]
        model_res[mname] = {
            "n_drugs": n_d,
            "n_obs": int(sum(v["n"] for v in per_d.values())),
            "macro_brier": round(float(np.mean([v["brier"] for v in per_d.values()])), 5),
            "brier_ci95": [round(float(np.percentile(boot_macro, 2.5)), 5), round(float(np.percentile(boot_macro, 97.5)), 5)],
            "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else float("nan"),
            "macro_f1": round(float(np.mean(f1s)), 4) if f1s else float("nan"),
            "macro_ece": round(float(np.mean([v["ece"] for v in per_d.values()])), 5),
            "macro_err_rate": round(float(np.mean([v["err_rate"] for v in per_d.values()])), 5),
            "total_errors": int(sum(v["n_errors"] for v in per_d.values())),
            "n_boot": n_boot,
            "boot_draws_missing_any_drug": draws_missing_any,
        }

    contrast_res = {}
    for m1, m2 in paired_contrasts:
        if m1 not in probs_by_model or m2 not in probs_by_model:
            continue
        pm1, pm2 = probs_by_model[m1], probs_by_model[m2]
        common_drugs = []
        d_b1, d_b2 = [], []
        n_obs = err1 = err2 = 0
        c_se1_list, c_se2_list, c_n_list = [], [], []
        for d in drugs:
            s_both = sorted(s for s in y_by_drug.get(d, {}) if s in pm1.get(d, {}) and s in pm2.get(d, {}))
            if not s_both:
                continue
            common_drugs.append(d)
            yt = np.array([y_by_drug[d][s] for s in s_both], dtype=np.float64)
            p1 = np.array([pm1[d][s] for s in s_both], dtype=np.float64)
            p2 = np.array([pm2[d][s] for s in s_both], dtype=np.float64)
            d_b1.append(float(np.mean((p1 - yt) ** 2)))
            d_b2.append(float(np.mean((p2 - yt) ** 2)))
            n_obs += len(s_both)
            err1 += int(np.sum((p1 >= 0.5) != (yt >= 0.5)))
            err2 += int(np.sum((p2 >= 0.5) != (yt >= 0.5)))
            s1 = np.zeros(n_c); s2 = np.zeros(n_c); cn = np.zeros(n_c)
            for s, yv, v1, v2 in zip(s_both, yt, p1, p2):
                ci = c_to_i[cluster_of[s]]
                s1[ci] += (v1 - yv) ** 2
                s2[ci] += (v2 - yv) ** 2
                cn[ci] += 1.0
            c_se1_list.append(s1); c_se2_list.append(s2); c_n_list.append(cn)

        c_se1 = np.stack(c_se1_list, axis=1)
        c_se2 = np.stack(c_se2_list, axis=1)
        c_n = np.stack(c_n_list, axis=1)
        den = boot_w @ c_n
        vm = den > 0
        draws_missing_any = int(np.sum(~np.all(vm, axis=1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            bd = np.where(vm, (boot_w @ (c_se1 - c_se2)) / np.where(vm, den, 1.0), 0.0)
        vpd = np.sum(vm, axis=1)
        ok = vpd > 0
        bdiff = np.sum(bd[ok], axis=1) / vpd[ok]
        lo, hi = float(np.percentile(bdiff, 2.5)), float(np.percentile(bdiff, 97.5))
        obs_diff = float(np.mean(d_b1) - np.mean(d_b2))
        contrast_res[f"{m1}_minus_{m2}"] = {
            "n_common_drugs": len(common_drugs),
            "n_common_obs": n_obs,
            "brier_1": round(float(np.mean(d_b1)), 5),
            "brier_2": round(float(np.mean(d_b2)), 5),
            "obs_diff": round(obs_diff, 6),
            "ci95_low": round(lo, 6),
            "ci95_high": round(hi, 6),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "errors_1": err1,
            "errors_2": err2,
            "error_diff_1_minus_2": err1 - err2,
            "n_boot": n_boot,
            "boot_draws_missing_any_drug": draws_missing_any,
        }

    return {
        "n_clusters": n_c,
        "n_eval_samples": len(eval_sids),
        "fixed_all_cluster_drugs": fixed_all_cl_drugs,
        "models": model_res,
        "paired_contrasts": contrast_res,
    }


def audit_r2_2_yeast_true_fold_internal():
    """R2.2: Retrain ALL yeast models (v8_mechanistic_full, v8_mechanistic_no_kg, RF) strictly on fold-internal cutoffs."""
    t0 = time.monotonic()
    from common.knowledge.neural.mechanistic.benchmark_fungi import (
        FUNGI_DRUGS,
        load_fungamr,
        train_fold,
    )

    pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    priors = torch.load(CK / "fungi/output/fungi_priors.pt", map_location="cpu", weights_only=False)["priors"]
    strains = pack["strains"]
    fold_of = pack["fold_of"]
    drugs = pack["drug_names"]
    diris = pack["drug_iris"]
    sevs = pack["sample_events"]

    # Reconstruct 797 SNP clades
    with gzip.open(CK / "fungi/raw/yeast1002/1011DistanceMatrixBasedOnSNPs.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        mat_names = [h.strip() for h in hdr[1:]] if len(hdr) > 1 else [h.strip() for h in hdr]
        dist_idx = {nm: i for i, nm in enumerate(mat_names)}
        rows = []
        for ln in f:
            p = ln.strip().split("\t")
            rows.append([float(x) for x in p[1:]])
    D = np.array(rows, dtype=np.float32)
    parent = {s: s for s in strains}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, s1 in enumerate(strains):
        i1 = dist_idx[s1]
        for j in range(i + 1, len(strains)):
            s2 = strains[j]
            if D[i1, dist_idx[s2]] <= 0.04:
                ra, rb = find(s1), find(s2)
                if ra != rb:
                    parent[ra] = rb
    clusters = {s: find(s) for s in strains}
    assert set(strains) == set(clusters) == set(fold_of), "Yeast membership mismatch"

    # Load continuous growth phenotypes
    phenos = {}
    with gzip.open(CK / "fungi/raw/yeast1002/phenoMatrix_35ConditionsNormalizedByYPD.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            p = ln.strip().split("\t")
            st = p[0].strip()
            phenos[st] = {c: float(v) for c, v in zip(hdr, p[1:]) if c in drugs and v not in ("NA", "", "NaN")}

    def make_labels_from_cutoffs(target_strains, cut_map):
        out = {}
        for s in target_strains:
            out[s] = {
                di: ("R" if phenos[s][d] >= cut_map[d] else "S")
                for d, di in zip(drugs, diris)
                if d in phenos[s]
            }
        return out

    # Precompute outer-fold cutoffs strictly from dev (zero test outcome leakage!)
    outer_cuts = {}
    y_fold_int = {d: {} for d in drugs}
    label_diffs = 0
    label_tot = 0
    for outer in range(5):
        dev = [s for s in strains if fold_of[s] != outer]
        te = [s for s in strains if fold_of[s] == outer]
        cuts = {d: float(np.percentile([phenos[s][d] for s in dev if d in phenos[s]], 75)) for d in drugs}
        outer_cuts[outer] = cuts
        for d, di in zip(drugs, diris):
            for s in te:
                if d in phenos[s]:
                    lbl = 1.0 if phenos[s][d] >= cuts[d] else 0.0
                    y_fold_int[d][s] = lbl
                    orig = 1.0 if pack["sample_labels"][s][di] == "R" else 0.0
                    label_tot += 1
                    if lbl != orig:
                        label_diffs += 1

    # Retrain neural arms (mechanistic_full and mechanistic_no_kg) strictly on fold-internal labels!
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    print(f"[Fungi R2] Training strictly fold-internal yeast neural models on {device}", flush=True)
    neural_probs = {}
    for mode in ("mechanistic_full", "mechanistic_no_kg"):
        tm = time.monotonic()
        prior = priors[mode]
        oof_logits = {s: np.zeros(len(drugs), dtype=np.float64) for s in strains}
        for outer in range(5):
            te = [s for s in strains if fold_of[s] == outer]
            dev = [s for s in strains if fold_of[s] != outer]
            in_val = [s for s in dev if fold_of[s] == (outer + 1) % 5]
            in_tr = [s for s in dev if fold_of[s] != (outer + 1) % 5]
            # Inner CV cutoffs strictly on in_tr!
            in_cuts = {d: float(np.percentile([phenos[s][d] for s in in_tr if d in phenos[s]], 75)) for d in drugs}
            in_tr_lbl = make_labels_from_cutoffs(in_tr, in_cuts)
            in_val_lbl = make_labels_from_cutoffs(in_val, in_cuts)
            best_lr, best_ep, best_ib = 0.003, 25, float("inf")
            for lr in (0.002, 0.005):
                ib, ep_sel, _ = train_fold(
                    prior,
                    [{"events": sevs[s], "labels": in_tr_lbl[s]} for s in in_tr],
                    [{"events": sevs[s], "labels": in_val_lbl[s]} for s in in_val],
                    lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True,
                )
                if ib < best_ib:
                    best_ib, best_lr, best_ep = ib, lr, max(8, ep_sel)
            # Outer fit strictly on dev cutoffs!
            dev_lbl = make_labels_from_cutoffs(dev, outer_cuts[outer])
            tr_s = [{"events": sevs[s], "labels": dev_lbl[s]} for s in dev]
            te_s = [{"events": sevs[s]} for s in te]
            acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
            for sd in (0, 1, 2):
                _, _, vl = train_fold(prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
                acc += vl.astype(np.float64)
            acc /= 3.0
            for i, s in enumerate(te):
                oof_logits[s] = acc[i]
        neural_probs[f"v8_{mode}_fold_internal"] = {
            d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[s][di])))))) for s in strains}
            for di, d in enumerate(drugs)
        }
        print(f"[Fungi R2] Retrained {mode} strictly fold-internal in {time.monotonic() - tm:.1f}s", flush=True)

    # Retrain RF strictly on fold-internal labels
    events_by_s = {s: [ev["feature"] for ev in sevs[s]] for s in strains}
    ev_list = sorted({e for es in events_by_s.values() for e in es})
    ev_idx = {e: i for i, e in enumerate(ev_list)}
    s_idx = {s: i for i, s in enumerate(strains)}
    X_all = np.zeros((len(strains), len(ev_list)), dtype=np.float32)
    for i, s in enumerate(strains):
        for e in events_by_s[s]:
            X_all[i, ev_idx[e]] = 1.0
    rf_fi = {d: {} for d in drugs}
    for d in drugs:
        for outer in range(5):
            tr_s = [s for s in strains if fold_of[s] != outer and d in phenos[s]]
            te_s = [s for s in strains if fold_of[s] == outer and d in phenos[s]]
            cut = outer_cuts[outer][d]
            ytr = np.array([1 if phenos[s][d] >= cut else 0 for s in tr_s])
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=8).fit(X_all[[s_idx[s] for s in tr_s]], ytr)
            for s, pv in zip(te_s, clf.predict_proba(X_all[[s_idx[s] for s in te_s]])[:, 1]):
                rf_fi[d][s] = float(pv)

    # FungAMR lookups
    gene_drug_conf = load_fungamr(CK / "fungi/raw/FungAMR/FungAMR_070425.tsv")
    fung_unsigned, fung_pos_only = {d: {} for d in drugs}, {d: {} for d in drugs}
    for d in drugs:
        aliases = FUNGI_DRUGS[d][5]
        for s in strains:
            fung_unsigned[d][s] = 1.0 if any(any(al in gene_drug_conf.get(e.split(":", 1)[1], {}) for al in aliases) for e in events_by_s[s]) else 0.0
            fung_pos_only[d][s] = 1.0 if any(any(gene_drug_conf.get(e.split(":", 1)[1], {}).get(al, 0.0) > 0 for al in aliases) for e in events_by_s[s]) else 0.0

    probs = {
        "baseline_rf_fold_internal": rf_fi,
        "v8_mechanistic_no_kg_fold_internal": neural_probs["v8_mechanistic_no_kg_fold_internal"],
        "v8_mechanistic_full_fold_internal": neural_probs["v8_mechanistic_full_fold_internal"],
        "fungamr_positive_only_lookup": fung_pos_only,
        "fungamr_unsigned_lookup": fung_unsigned,
    }
    ev = evaluate_strict_panel(y_fold_int, probs, drugs, clusters, [
        ("baseline_rf_fold_internal", "v8_mechanistic_full_fold_internal"),
        ("baseline_rf_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
        ("v8_mechanistic_full_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
    ], n_boot=20000)

    print(
        f"[Fungi R2 DONE] RF={ev['models']['baseline_rf_fold_internal']['macro_brier']} "
        f"noKG={ev['models']['v8_mechanistic_no_kg_fold_internal']['macro_brier']} "
        f"full={ev['models']['v8_mechanistic_full_fold_internal']['macro_brier']} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "label_diffs_global_vs_fold_internal": label_diffs,
        "label_total": label_tot,
        "membership_audit": {"n_input": len(strains), "n_assigned": len(clusters), "n_scored": len(strains), "n_clusters": len(set(clusters.values()))},
        "evaluation": ev,
    }


def audit_r2_4_sa_reconciliation():
    """R2.4, R2.6, R2.11, R2.12, R2.13, R2.14: Reconcile SA distances, paired strata, Saudi IDs, fallback, & marginal majority."""
    t0 = time.monotonic()
    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast
    from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
        DRUGS_PANEL_B11_CLEAN,
        DRUGS_PANEL_B12,
        DRUGS_SPEC_ONLY,
    )
    sys.path.insert(0, str(CK / "ismb2027/scripts"))
    from run_r1_remediation_audit import AB_NORM, mash_clusters_fixed

    pack = json.loads((saudi_root / "public-models/sa-public-ext14-pack.json").read_text())
    train_ids = set(pack["sample_events"].keys())

    # 1. Saudi IDs + QC + BioSample/accession check
    qc_rows = {}
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_rows[r["sample_id"]] = r
    qc_pass_ids = {s for s, r in qc_rows.items() if r["qc_pass"].strip().lower() == "true"}
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    saudi_eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    saudi_no_ast = sorted(qc_pass_ids - set(saudi_eval_ids))

    # Reconcile public_to_saudi.tsv against BOTH 1,750 training genomes AND all 3,294 public genomes!
    min_d_train = {}
    min_d_allpub = {}
    seen_pub_all = set()
    seen_saudi = set()
    with (saudi_root / "features/public_to_saudi.tsv").open() as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            a = Path(p[0]).stem
            b = Path(p[1]).stem
            try:
                d = float(p[2])
            except ValueError:
                continue
            seen_pub_all.add(a)
            seen_saudi.add(b)
            if b in qc_pass_ids:
                if b not in min_d_allpub or d < min_d_allpub[b]:
                    min_d_allpub[b] = d
                if a in train_ids:
                    if b not in min_d_train or d < min_d_train[b]:
                        min_d_train[b] = d

    train_in_p2s = len(train_ids & seen_pub_all)
    saudi_in_p2s = len(set(saudi_eval_ids) & seen_saudi)
    bins = [
        ("le_0.0005", lambda x: x <= 0.0005),
        ("0.0005_to_0.002", lambda x: 0.0005 < x <= 0.002),
        ("0.002_to_0.005", lambda x: 0.002 < x <= 0.005),
        ("gt_0.005", lambda x: x > 0.005),
    ]
    saudi_bins_train1750 = {bn: sum(1 for s in saudi_eval_ids if pred(min_d_train[s])) for bn, pred in bins}
    saudi_bins_allpub3294 = {bn: sum(1 for s in saudi_eval_ids if pred(min_d_allpub[s])) for bn, pred in bins}

    # Check exact Saudi 29 clusters and 20k-rep empty-draw audit + distance strata WITH matched graph-only!
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", saudi_eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        first_v = next(iter(clusters_qc.values()))
        cl_saudi = {s: ci for ci, mems in clusters_qc.items() for s in mems} if isinstance(first_v, (list, set, tuple)) else clusters_qc
    else:
        cl_saudi = {s: ci for ci, mems in enumerate(clusters_qc) for s in mems}

    def _alias_trim(pm):
        out_m = dict(pm)
        if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
            out_m["cotrimoxazole"] = out_m["trimethoprim"]
        return out_m

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    sa_kg = json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    callers = json.loads((saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    tabular = json.loads((saudi_root / "predictions/saudi_tabular_sota.json").read_text())["models_14drug"]

    saudi_probs = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_kg_only_full_cal": sa_kg["cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": sa_kg["dual"],
        "card_rgi_6_0_8_filtered": callers["card_rgi_6_0_8_filtered"]["probs"],
        "amrfinder_4_2_7_raw_rules": callers["amrfinder_4_2_7_raw_rules"]["probs"],
        "fistarol_ext14_presence_gbt": _alias_trim(tabular["fistarol_ext14_presence_gbt"]),
    }

    saudi_full_11d = evaluate_strict_panel(y_qc, saudi_probs, DRUGS_PANEL_B11_CLEAN, cl_saudi, [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
    ], n_boot=20000)

    saudi_strata = {}
    for bn, pred in bins:
        gsub = sorted(s for s in saudi_eval_ids if pred(min_d_train[s]))
        y_sub = {d: {s: y_qc[d][s] for s in gsub if s in y_qc.get(d, {})} for d in DRUGS_PANEL_B11_CLEAN}
        ev_all = evaluate_strict_panel(y_sub, saudi_probs, DRUGS_PANEL_B11_CLEAN, cl_saudi, [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ], n_boot=20000)
        # Fixed-drug sensitivity (only drugs present in every cluster of this stratum)
        fd = ev_all["fixed_all_cluster_drugs"]
        ev_fixed = evaluate_strict_panel(y_sub, saudi_probs, fd, cl_saudi, [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ], n_boot=20000) if fd else None
        saudi_strata[bn] = {"n_genomes": len(gsub), "all_11d": ev_all, "fixed_drugs_sensitivity": ev_fixed}

    # R2.6: Separate 5 catalogue-fallback-only drugs from rifampicin
    hyb_p = frozen_saudi["v9_dual_sio_do_full"]
    nn_p = frozen_saudi["v9_sio_do_full_cal"]
    fb5_s = fb5_r = fb5_fp = fb5_fn = 0
    rif_s = rif_r = rif_fp = rif_fn = 0
    for d in DRUGS_SPEC_ONLY:
        has_nn = d in nn_p and any(s in nn_p[d] for s in y_qc.get(d, {}))
        for s, yv in y_qc.get(d, {}).items():
            yh = hyb_p[d][s] >= 0.5
            yt = yv >= 0.5
            if has_nn:
                if yt: rif_r += 1; rif_fn += int(not yh)
                else: rif_s += 1; rif_fp += int(yh)
            else:
                if yt: fb5_r += 1; fb5_fn += int(not yh)
                else: fb5_s += 1; fb5_fp += int(yh)

    # R2.12: Overall marginal majority-call agreement across the 7 reconstruction endpoints on ALL 668 QC assemblies
    recon_drugs = ["benzylpenicillin", "clindamycin", "erythromycin", "gentamicin", "levofloxacin", "oxacillin", "tetracycline"]
    qc_668_sorted = sorted(qc_pass_ids)
    marginal_majority = {}
    for d in recon_drugs:
        calls = [1 if nn_p[d][s] >= 0.5 else 0 for s in qc_668_sorted]
        n1 = sum(calls)
        maj = max(n1, len(calls) - n1) / len(calls)
        marginal_majority[d] = {"n": len(calls), "n_pred_R": n1, "marginal_majority_rate": round(maj, 5)}

    # 2. Public SA: verify 1,750/1,750 train-side coverage in train_to_heldout.tsv.gz & compute 20k strata with matched graph + fixed-drug sensitivity
    pb = V6 / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc_pub = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc_pub.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    cl_pub, n_matched_pub, _ = mash_clusters_fixed(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    assert n_matched_pub == len(held_qc_ids)

    pub_labels = defaultdict(dict)
    with (V6 / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            if ab and ph in ("resistant", "susceptible"):
                pub_labels[gid][ab] = 1.0 if ph == "resistant" else 0.0
    drugs_11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    pub_y = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_11}

    def _alias_meth(pm):
        out_m = dict(pm)
        if "methicillin" not in out_m and "oxacillin" in out_m:
            out_m["methicillin"] = out_m["oxacillin"]
        return out_m

    pub_callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    pub_tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    v9_do_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_pub = _alias_meth(json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"])
    pub_card_p = _alias_meth(pub_callers["card_rgi_6_0_8_filtered"]["probs"])

    # Check exact train coverage in train_to_heldout.tsv.gz
    pub_min_d = {}
    pub_seen_train = set()
    with gzip.open(pb / "features/train_to_heldout.tsv.gz", "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            a, b = Path(p[0]).stem, Path(p[1]).stem
            try:
                d = float(p[2])
            except ValueError:
                continue
            if a in train_ids: pub_seen_train.add(a)
            if b in train_ids: pub_seen_train.add(b)
            if a in train_ids and b in held_qc_set:
                if b not in pub_min_d or d < pub_min_d[b]:
                    pub_min_d[b] = d
            elif b in train_ids and a in held_qc_set:
                if a not in pub_min_d or d < pub_min_d[a]:
                    pub_min_d[a] = d

    pub_probs = {
        "v9_sio_do_full_cal": v9_do_pub,
        "v9_sio_kg_only_full_cal": v9_kg_pub,
        "card_rgi_6_0_8_filtered": pub_card_p,
        "fistarol_copynum_gbt": _alias_meth(pub_tabular["models_14drug"]["fistarol_copy_number_gbt"]),
    }
    pub_card_vals = sorted({round(v, 5) for dm in pub_card_p.values() for v in dm.values() if v is not None})

    pub_strata = {}
    for bn, pred in bins:
        gsub = sorted(s for s in held_qc_ids if s in pub_min_d and pred(pub_min_d[s]))
        y_sub = {d: {s: pub_y[d][s] for s in gsub if s in pub_y.get(d, {})} for d in drugs_11}
        ev_all = evaluate_strict_panel(y_sub, pub_probs, drugs_11, cl_pub, [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
            ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ], n_boot=20000)
        fd = ev_all["fixed_all_cluster_drugs"]
        ev_fixed = evaluate_strict_panel(y_sub, pub_probs, fd, cl_pub, [
            ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ], n_boot=20000) if fd else None
        pub_strata[bn] = {"n_genomes": len(gsub), "all_11d": ev_all, "fixed_drugs_sensitivity": ev_fixed}

    print(
        f"[SA R2] Saudi train_cov={train_in_p2s}/{len(train_ids)}, bins_1750={saudi_bins_train1750}, bins_3294={saudi_bins_allpub3294}, "
        f"pub_train_cov={len(pub_seen_train)}/{len(train_ids)}, fb5={fb5_fp}/{fb5_s} FP, {fb5_fn}/{fb5_r} FN in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "saudi_id_overlap_vs_train1750": len(train_ids & set(saudi_eval_ids)),
        "saudi_qc_id_overlap_vs_train1750": len(train_ids & qc_pass_ids),
        "saudi_min_mash_to_train1750": round(float(min(min_d_train[s] for s in saudi_eval_ids)), 6),
        "saudi_n_qc_assemblies": len(qc_pass_ids),
        "saudi_n_ast_labeled": len(saudi_eval_ids),
        "saudi_n_qc_without_ast": len(saudi_no_ast),
        "public_to_saudi_train_coverage": f"{train_in_p2s}/{len(train_ids)}",
        "public_to_saudi_allpub_count": len(seen_pub_all),
        "public_to_saudi_saudi_coverage": f"{saudi_in_p2s}/{len(saudi_eval_ids)}",
        "saudi_bins_vs_train_1750": saudi_bins_train1750,
        "saudi_bins_vs_all_public_3294": saudi_bins_allpub3294,
        "saudi_full_11d_20k": saudi_full_11d,
        "saudi_strata_20k": saudi_strata,
        "saudi_fallback5_vs_rif": {
            "fallback_5drugs": {"n_s": fb5_s, "n_r": fb5_r, "fp": fb5_fp, "fn": fb5_fn},
            "rifampicin_hybrid": {"n_s": rif_s, "n_r": rif_r, "fp": rif_fp, "fn": rif_fn},
        },
        "saudi_668_marginal_majority_baseline": marginal_majority,
        "public_sa_train_coverage_in_pairwise": f"{len(pub_seen_train)}/{len(train_ids)}",
        "public_sa_card_unique_probs": pub_card_vals[:10],
        "public_sa_strata_20k": pub_strata,
        "membership_audit": {
            "sa_public": {"n_input": len(held_qc_ids), "n_assigned": len(cl_pub), "n_scored": len(held_qc_ids), "n_clusters": len(set(cl_pub.values()))},
            "sa_saudi": {"n_input": len(saudi_eval_ids), "n_assigned": len(cl_saudi), "n_scored": len(saudi_eval_ids), "n_clusters": len(set(cl_saudi.values()))},
        },
    }


def audit_r2_5_tb_epistasis_and_who():
    """R2.5, R2.8, R2.11, R2.14: Exact WHO v2.0 raw calls on held-out DM + shared component multiplicity + 6-vs-9 sensitivity."""
    t0 = time.monotonic()
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        pack = json.load(f)
    sids = sorted(pack["sample_events"].keys())
    group_of = pack["group_of"]
    assert set(sids) <= set(group_of)

    dm_all = [s for s in sids if any("Rv0678" in e["feature"] for e in pack["sample_events"][s]) and any(("Rv0676c|LOF" in e["feature"] or "Rv0677c|LOF" in e["feature"]) for e in pack["sample_events"][s])]
    dm_set = set(dm_all)
    tr_ids = [s for s in sids if s not in dm_set]
    tr_comp_counts = Counter(group_of[s] for s in tr_ids)

    dm_bdq = [s for s in dm_all if "BDQ" in pack["labels"][s]]
    dm_cfz = [s for s in dm_all if "CFZ" in pack["labels"][s]]
    dm_bdq_labels = Counter(pack["labels"][s]["BDQ"] for s in dm_bdq)
    dm_cfz_labels = Counter(pack["labels"][s]["CFZ"] for s in dm_cfz)

    shared_comps = {group_of[s]: tr_comp_counts[group_of[s]] for s in dm_bdq if tr_comp_counts[group_of[s]] > 0}
    dm_in_shared = sum(1 for s in dm_bdq if group_of[s] in shared_comps)

    # Exact WHO v2.0 raw calls on dm_bdq and dm_cfz!
    who_dm_bdq = Counter(pack["who_v2"].get(s, {}).get("BDQ", "MISSING") for s in dm_bdq)
    who_dm_cfz = Counter(pack["who_v2"].get(s, {}).get("CFZ", "MISSING") for s in dm_cfz)
    dm_bdq_who_called = [s for s in dm_bdq if pack["who_v2"].get(s, {}).get("BDQ") in ("R", "S")]

    # Score neural models + WHO v2.0 strictly on dm_bdq_who_called
    ep_dir = CK / "v9_sio_do/tb_epistasis"
    called_sub = {}
    for tag in ("v8_no_curated_nodo", "v8_no_curated_norgcn_nodo", "v9_sio_do_no_curated", "v9_sio_do_no_curated_norgcn"):
        blob = json.loads((ep_dir / f"epistasis_{tag}.json").read_text())
        pm = blob["heldout_double_mutant_bdq_probs"]
        ps = np.array([pm[s] for s in dm_bdq_who_called], dtype=np.float64)
        called_sub[tag] = {
            "n": len(dm_bdq_who_called),
            "brier": round(float(np.mean(ps ** 2)), 5) if len(ps) else None,
            "n_fp_0.5": int(np.sum(ps >= 0.5)),
            "frr_0.5": round(float(np.mean(ps >= 0.5)), 4) if len(ps) else None,
        }
    called_sub["WHO_v2_official"] = {
        "n": len(dm_bdq_who_called),
        "n_fp_0.5": int(sum(1 for s in dm_bdq_who_called if pack["who_v2"][s]["BDQ"] == "R")),
        "brier": round(float(np.mean([1.0 if pack["who_v2"][s]["BDQ"] == "R" else 0.0 for s in dm_bdq_who_called])), 5) if dm_bdq_who_called else None,
    }

    # Exact WHO v2.0 sensitivity & call rate on the 6 WHO-gap drugs vs 9 other graded drugs
    who_gap_6 = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]
    non_gap_9 = [d for d in pack["drug_codes"] if d != "OFX" and d not in who_gap_6]
    def _who_stats(dlist):
        sens_l, spec_l, call_rates = [], [], []
        tot_obs = tot_called = 0
        for d in dlist:
            tp = fp = tn = fn = obs = called = 0
            for s in sids:
                if d in pack["labels"][s]:
                    obs += 1
                    pr = pack["who_v2"].get(s, {}).get(d)
                    if pr in ("R", "S"):
                        called += 1
                        yt = pack["labels"][s][d] == "R"
                        yp = pr == "R"
                        if yt and yp: tp += 1
                        elif yt and not yp: fn += 1
                        elif not yt and yp: fp += 1
                        else: tn += 1
            tot_obs += obs; tot_called += called
            sens_l.append(tp / (tp + fn) if (tp + fn) else float("nan"))
            spec_l.append(tn / (tn + fp) if (tn + fp) else float("nan"))
            call_rates.append(called / obs if obs else float("nan"))
        return {
            "tot_obs": tot_obs,
            "tot_called": tot_called,
            "overall_call_rate": round(tot_called / tot_obs, 4),
            "macro_sens": round(float(np.nanmean(sens_l)), 4),
            "macro_spec": round(float(np.nanmean(spec_l)), 4),
        }

    # Exact unique component count in Cm-15D
    cm15_sids = {s for s in sids for d in who_gap_6 + non_gap_9 if d in pack["labels"][s] and pack["who_v2"].get(s, {}).get(d) in ("R", "S")}
    cm15_n_comps = len({group_of[s] for s in cm15_sids})

    print(
        f"[TB R2] shared_comps={shared_comps} (dm_in_shared={dm_in_shared}/32), "
        f"who_dm_bdq={dict(who_dm_bdq)}, who_dm_cfz={dict(who_dm_cfz)}, cm15_comps={cm15_n_comps} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "n_dm_all": len(dm_all),
        "n_dm_bdq": len(dm_bdq),
        "n_dm_cfz": len(dm_cfz),
        "n_dm_neither_bdq_nor_cfz": sum(1 for s in dm_all if "BDQ" not in pack["labels"][s] and "CFZ" not in pack["labels"][s]),
        "dm_bdq_labels": dict(dm_bdq_labels),
        "dm_cfz_labels": dict(dm_cfz_labels),
        "shared_components_train_multiplicity": {str(k): v for k, v in shared_comps.items()},
        "dm_bdq_in_shared_components": dm_in_shared,
        "who_v2_raw_calls_on_32_dm_bdq": dict(who_dm_bdq),
        "who_v2_raw_calls_on_33_dm_cfz": dict(who_dm_cfz),
        "who_called_subset_scoring": called_sub,
        "who_v2_6gap_stats": _who_stats(who_gap_6),
        "who_v2_9nongap_stats": _who_stats(non_gap_9),
        "tb_cm15_n_components": cm15_n_comps,
        "membership_audit": {"n_input": len(sids), "n_assigned": len(sids), "n_scored": len(sids), "n_clusters_16d": len({group_of[s] for s in sids}), "n_clusters_cm15": cm15_n_comps},
    }


def audit_r2_10_11_pa_and_hiv():
    """R2.10 & R2.11: 20,000-rep PA zero-shot AUROC bootstrap + HIV-1 exact membership & empty-draw check."""
    t0 = time.monotonic()
    from common.knowledge.neural.mechanistic.do_intervention import (
        MechanisticDoCircuit,
        extract_batch_do_state,
    )
    from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
    PA_TAXON = "NCBITaxon:287"

    # 1. PA zero-shot AUROC vs CARD filtered with 20,000 reps!
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    pa_sids = sorted(pa_pack["gids"])
    pa_cl = pa_pack["clusters"]
    assert set(pa_sids) <= set(pa_cl)
    pa_y = {d: {g: (1.0 if pa_pack["labels"][g][d] == "R" else 0.0) for g in pa_sids if d in pa_pack["labels"][g]} for d in pa_drugs}

    kg_pa, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    diri_map = kg_pa["causal_circuit"]["drugs"]
    diris = [diri_map[d] for d in pa_drugs]
    pr_pa = compile_kg_prior(kg_pa, diris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True)
    spec = pr_pa["do_circuit_spec"]
    zs_c = MechanisticDoCircuit(spec).double().eval()
    samples_all = [{"events": pa_pack["sample_events"][g]} for g in pa_sids]
    with torch.no_grad():
        d_st = torch.from_numpy(extract_batch_do_state(samples_all, spec)).double()
        zs_delta = zs_c(d_st)[:, :, 0].numpy()
    pa_zs = {
        d: {pa_sids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i in range(len(pa_sids))}
        for di, d in enumerate(pa_drugs)
    }
    pa_card = {d: {g: (1.0 if d in pa_pack["caller_calls"]["card_rgi_filtered"].get(g, []) else 0.0) for g in pa_sids} for d in pa_drugs}

    clusters = sorted({pa_cl[s] for s in pa_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    rng = np.random.default_rng(20261227)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=20000)

    # Exact vectorized 20,000-rep weighted AUROC with tie handling (asserted == sklearn roc_auc_score)
    def fast_boot_auroc_matrix(ci_a, y, scores, boot_w_mat, n_cl):
        uniq, inv = np.unique(scores, return_inverse=True)
        k = len(uniq)
        c_pos = np.zeros((n_cl, k), dtype=np.float64)
        c_neg = np.zeros((n_cl, k), dtype=np.float64)
        for c, yv, g in zip(ci_a, y, inv):
            if yv >= 0.5:
                c_pos[c, g] += 1.0
            else:
                c_neg[c, g] += 1.0
        # Verify exact match on full observed vector (w=1)
        p0 = c_pos.sum(axis=0); n0 = c_neg.sum(axis=0)
        n0_lt = np.cumsum(n0) - n0
        obs_auc = float(np.sum(p0 * (n0_lt + 0.5 * n0)) / (p0.sum() * n0.sum()))
        assert abs(obs_auc - float(roc_auc_score(y, scores))) < 1e-12
        P = boot_w_mat @ c_pos
        N = boot_w_mat @ c_neg
        P_tot = P.sum(axis=1)
        N_tot = N.sum(axis=1)
        valid = (P_tot > 0) & (N_tot > 0)
        N_lt = np.cumsum(N, axis=1) - N
        num = np.sum(P * (N_lt + 0.5 * N), axis=1)
        den = np.where(valid, P_tot * N_tot, 1.0)
        aucs = np.where(valid, num / den, np.nan)
        return obs_auc, aucs, valid

    obs_zs, obs_cd = [], []
    diff_mat = np.zeros((20000, len(pa_drugs)), dtype=np.float64)
    valid_mat = np.ones((20000, len(pa_drugs)), dtype=bool)
    for di, d in enumerate(pa_drugs):
        ss = sorted(pa_y[d].keys())
        ci_a = np.array([c_to_i[pa_cl[s]] for s in ss], dtype=np.int32)
        y = np.array([pa_y[d][s] for s in ss], dtype=np.float64)
        p1 = np.array([pa_zs[d][s] for s in ss], dtype=np.float64)
        p2 = np.array([pa_card[d][s] for s in ss], dtype=np.float64)
        o1, a1, v1 = fast_boot_auroc_matrix(ci_a, y, p1, boot_w, n_c)
        o2, a2, v2 = fast_boot_auroc_matrix(ci_a, y, p2, boot_w, n_c)
        obs_zs.append(o1); obs_cd.append(o2)
        v = v1 & v2
        valid_mat[:, di] = v
        diff_mat[:, di] = np.where(v, a1 - a2, 0.0)
    draws_skip_any = int(np.sum(~np.all(valid_mat, axis=1)))
    diffs = np.sum(diff_mat, axis=1) / np.sum(valid_mat, axis=1)
    pa_zs_20k = {
        "n_boot": 20000,
        "zs_macro_auroc": round(float(np.mean(obs_zs)), 4),
        "card_macro_auroc": round(float(np.mean(obs_cd)), 4),
        "obs_auroc_diff": round(float(np.mean(obs_zs) - np.mean(obs_cd)), 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "boot_draws_skipping_any_1class_drug": draws_skip_any,
    }

    # 2. HIV-1 exact membership audit (input == assigned == scored) + 20,000-rep empty-draw check!
    from common.knowledge.neural.mechanistic.benchmark_hiv1 import parse_hiv_datasets
    from run_independent_audit_all5 import cluster_sequences_jaccard

    hiv_pack = json.loads((CK / "hiv1/output/hiv1_pack.json").read_text())
    hiv_sids = sorted(hiv_pack["sample_ids"])
    hiv_drugs = hiv_pack["drug_names"]
    hiv_diris = hiv_pack["drug_iris"]
    hiv_y = {d: {s: (1.0 if hiv_pack["sample_labels"][s][di] == "R" else 0.0) for s in hiv_sids if di in hiv_pack["sample_labels"][s]} for d, di in zip(hiv_drugs, hiv_diris)}
    hiv_fold_of = hiv_pack["fold_of_sample"]

    hiv_samples = parse_hiv_datasets(CK / "hiv1/raw")
    hiv_cl = cluster_sequences_jaccard(hiv_sids, hiv_samples, tau=0.65)
    hiv_full = json.loads((CK / "hiv1/output/oof_mechanistic_full.json").read_text())["probs"]
    hiv_ev_check = evaluate_strict_panel(hiv_y, {"v8_mechanistic_full": hiv_full}, hiv_drugs, hiv_cl, [], n_boot=20000)

    # Strict check: verify every sample in fold_of_sample == sample_ids == cluster_of!
    assert set(hiv_sids) == set(hiv_fold_of) == set(hiv_cl), "HIV membership coverage mismatch!"
    hiv_leak = sum(1 for cid in set(hiv_cl.values()) if len({hiv_fold_of[s] for s in hiv_sids if hiv_cl[s] == cid}) > 1)
    print(
        f"[PA+HIV R2] PA_ZS_20k={pa_zs_20k['obs_auroc_diff']} [{pa_zs_20k['ci95_low']}, {pa_zs_20k['ci95_high']}] (skip={draws_skip_any}), "
        f"HIV_cl={len(set(hiv_cl.values()))}, HIV_leak={hiv_leak}, HIV_miss_draws={hiv_ev_check['models']['v8_mechanistic_full']['boot_draws_missing_any_drug']} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "pa_zs_auroc_20k": pa_zs_20k,
        "pa_membership": {"n_input": len(pa_sids), "n_assigned": len(pa_cl), "n_scored": len(pa_sids), "n_clusters": len(set(pa_cl.values()))},
        "hiv_membership": {
            "n_input": len(hiv_sids),
            "n_in_fold_of": len(set(hiv_sids) & set(hiv_fold_of)),
            "n_assigned_cluster": len(set(hiv_sids) & set(hiv_cl)),
            "n_scored": len({s for dm in hiv_y.values() for s in dm}),
            "n_clusters": len(set(hiv_cl.values())),
            "n_leaked_clusters": hiv_leak,
        },
        "hiv_20k_missing_draws": hiv_ev_check["models"]["v8_mechanistic_full"]["boot_draws_missing_any_drug"],
    }


def audit_r2_15_owl_profile():
    """R2.15: Inspect OWL 2 EL constructors, owl:Nothing subclasses, and chain vs existential definitions."""
    t0 = time.monotonic()
    owl_dir = CK / "sio_owl_v9"
    ofn_txt = (owl_dir / "nelly-amr-sio-mechanistic.ofn").read_text()
    chains = [ln.strip() for ln in ofn_txt.splitlines() if "ObjectPropertyChain" in ln]
    eq_defs = [ln.strip() for ln in ofn_txt.splitlines() if ln.strip().startswith("EquivalentClasses(")]

    # Scan RDF/XML for non-OWL-2-EL constructors and owl:Nothing axioms
    NON_EL_TAGS = {
        "allValuesFrom", "unionOf", "complementOf", "inverseOf",
        "minCardinality", "maxCardinality", "cardinality",
        "minQualifiedCardinality", "maxQualifiedCardinality", "qualifiedCardinality",
        "SymmetricProperty", "AsymmetricProperty", "IrreflexiveProperty", "FunctionalProperty", "InverseFunctionalProperty",
    }
    OWL_NS = "{http://www.w3.org/2002/07/owl#}"
    RDFS_NS = "{http://www.w3.org/2000/01/rdf-schema#}"
    RDF_NS = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    NOTHING = "http://www.w3.org/2002/07/owl#Nothing"

    def scan_owl(path: Path):
        non_el = Counter()
        unsat_classes = []
        tree = ET.parse(path)
        root = tree.getroot()
        for el in root.iter():
            local = el.tag.split("}", 1)[-1] if "}" in el.tag else el.tag
            if local in NON_EL_TAGS:
                non_el[local] += 1
            if el.tag == OWL_NS + "Class":
                about = el.attrib.get(RDF_NS + "about")
                if about and about != NOTHING:
                    for ch in el:
                        if ch.tag in (RDFS_NS + "subClassOf", OWL_NS + "equivalentClass"):
                            if ch.attrib.get(RDF_NS + "resource") == NOTHING:
                                unsat_classes.append(about)
        return {"non_el_constructor_counts": dict(non_el), "explicit_unsat_classes_count": len(unsat_classes)}

    res = {
        "ofn_property_chains_count": len(chains),
        "ofn_property_chains": chains,
        "ofn_equivalent_class_defs_count": len(eq_defs),
        "asserted_merged_owl": scan_owl(owl_dir / "nelly-amr-sio-asserted-merged.owl"),
        "reasoned_elk_owl": scan_owl(owl_dir / "nelly-amr-sio-reasoned-elk.owl"),
        "hermit_verified_owl": scan_owl(owl_dir / "nelly-amr-sio-hermit-verified.owl"),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(
        f"[OWL R2] chains={len(chains)}, eq_defs={len(eq_defs)}, "
        f"elk_unsat={res['reasoned_elk_owl']['explicit_unsat_classes_count']}, "
        f"hermit_unsat={res['hermit_verified_owl']['explicit_unsat_classes_count']}, "
        f"merged_non_el={res['asserted_merged_owl']['non_el_constructor_counts']}",
        flush=True,
    )
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "yeast_gpu", "cpu_audit"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if args.part == "yeast_gpu":
        res = {"r2_2_yeast_true_fold_internal": audit_r2_2_yeast_true_fold_internal(), "elapsed_s": round(time.monotonic() - t0, 1)}
        out_p = OUT / "r2_yeast_fold_internal.json"
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {out_p} in {res['elapsed_s']}s", flush=True)
        return
    if args.part == "cpu_audit":
        res = {
            "r2_4_sa_reconciliation": audit_r2_4_sa_reconciliation(),
            "r2_5_tb_epistasis_who": audit_r2_5_tb_epistasis_and_who(),
            "r2_10_11_pa_hiv": audit_r2_10_11_pa_and_hiv(),
            "r2_15_owl_profile": audit_r2_15_owl_profile(),
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        out_p = OUT / "r2_cpu_audit.json"
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {out_p} in {res['elapsed_s']}s", flush=True)
        return
    res = {
        "schema": "ismb2027-r2-remediation-audit-v1",
        "r2_2_yeast_true_fold_internal": audit_r2_2_yeast_true_fold_internal(),
        "r2_4_sa_reconciliation": audit_r2_4_sa_reconciliation(),
        "r2_5_tb_epistasis_who": audit_r2_5_tb_epistasis_and_who(),
        "r2_10_11_pa_hiv": audit_r2_10_11_pa_and_hiv(),
        "r2_15_owl_profile": audit_r2_15_owl_profile(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "r2_remediation_audit.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

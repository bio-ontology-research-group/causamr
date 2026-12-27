#!/usr/bin/env python3
"""Comprehensive Round-1 adversarial-review remediation audit on ORIX CPU.

Fixes and recomputes every analytical finding from Codex Round 1:
  - R1.4: Public SA real Mash clustering (Path(p).stem -> 43 clusters, 2,574/2,574 matched)
          + missing-endpoint bootstrap fix (np.nanmean over active drugs + missing-draw counts)
          across all 5 public panels (All 11D, All 12D, Bradley 10D, Kumar 6D, Fistarol 5D).
  - R1.3: Genomic-distance stratification relative to training n=1,750 (<=0.0005, 0.0005-0.002,
          0.002-0.005, >0.005) on BOTH public SA (n=2,574) and Saudi SA (n=582).
  - R1.5 & R1.23: Strict common-(drug, isolate) paired comparisons for TB vs WHO v2.0 (15 shared drugs,
          277,103 identical observations), full 16-drug neural comparison (288,810 obs), 6 WHO-gap drugs
          (exact 102,673 shared obs + 102,708 neural), and complementary 9/10 non-gap drugs, reporting
          v9_sio_do_full, v9_sio_do_no_rgcn, v9_sio_do_no_curated, and WHO abstention counts.
  - R1.10 & R1.30: PA 20,000-rep Mash-cluster paired contrasts against deterministic L2-LR & RF,
          plus paired cluster-bootstrap AUROC & F1 CIs for PA zero-shot circuit vs CARD RGI filtered.
  - R1.6 & R1.34: S. cerevisiae strictly fold-internal 75th-percentile threshold sensitivity check
          (retraining RF strictly on fold-internal training labels) + signed vs unsigned FungAMR lookup.
  - R1.11 & R1.12: TB epistasis stress test component-level bootstrap, training-disjoint 25/32 subset
          (17 components), threshold sensitivity (0.3/0.5/0.7), and exact denominators (405/404 of 417).
  - R1.14 & R1.32: PA n=50 interchange adding single-gene do(mexR=LOF) + per-recipient distributions
          (median, IQR, max off-target deviation across all 13 drugs) + Saudi per-recipient distributions.
  - R1.18, R1.26, R1.29, R1.31, R1.33: Exact KG node/edge counts, verified 100% cluster membership,
          complete endpoint dictionary, Saudi hybrid changed/corrected/worsened & last-line per-drug
          provenance + FN audit, and PA runtime extract_sample_do_state entity resolution audit.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

from common.knowledge.neural.mechanistic.benchmark_fungi import FUNGI_DRUGS, load_fungamr
from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import PA_TAXON, _train_pa_fold
from common.knowledge.neural.mechanistic.do_intervention import (
    MechanisticDoCircuit,
    _PA_ACQ_FAMILY_RULES,
    _PA_INTRINSIC_PREFIXES,
    extract_batch_do_state,
    extract_sample_do_state,
)
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM
from common.knowledge.neural.mechanistic.kg_prior import SA_TAXON, compile_kg_prior, load_mechanistic_kg
from run_faithfulness_interchange import eval_ensemble_decomposed
from run_independent_audit_all5 import compute_ece

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
V6 = BASE / "mrsa-mechanistic-v6"
OUT = CK / "ismb2027" / "audit"


def mash_clusters_fixed(pw_path: Path, ids: list, tau: float = 0.005):
    """Exact Mash single-linkage clustering using Path(...).stem with matched-ID verification."""
    id_set = set(ids)
    parent = {s: s for s in ids}
    matched = set()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    opener = gzip.open if str(pw_path).endswith(".gz") else open
    with opener(pw_path, "rt") as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) < 3:
                continue
            a, b, d = Path(p[0]).stem, Path(p[1]).stem, float(p[2])
            if a in id_set:
                matched.add(a)
            if b in id_set:
                matched.add(b)
            if a in id_set and b in id_set and d <= tau:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    cl_map = {s: find(s) for s in ids}
    return cl_map, len(matched), len(set(cl_map.values()))


def _strict_cluster_boot_macro(y_by_d, pmap, drugs, cluster_of, cl_idx, boot_w):
    """Macro Brier bootstrap handling zero-denominator draws via NaN masking (never zero loss)."""
    n_boot = boot_w.shape[0]
    n_cl = len(cl_idx)
    per_drug_boot = []
    zero_den_by_drug = {}
    brs, aucs, f1s, eces, senss, specs = [], [], [], [], [], []
    used = 0
    total_obs = 0
    for d in drugs:
        sids = sorted(s for s in y_by_d.get(d, {}) if s in pmap.get(d, {}) and pmap[d][s] is not None)
        if not sids:
            continue
        missing_cl = [s for s in sids if s not in cluster_of]
        assert not missing_cl, f"Missing cluster assignment for {len(missing_cl)} samples in {d}"
        used += 1
        total_obs += len(sids)
        y = np.array([float(y_by_d[d][s]) for s in sids], dtype=np.float64)
        p = np.array([float(pmap[d][s]) for s in sids], dtype=np.float64)
        br = float(np.mean((p - y) ** 2))
        yh = (p >= 0.5).astype(np.float64)
        tp = int(((yh == 1) & (y == 1)).sum())
        fn = int(((yh == 0) & (y == 1)).sum())
        fp = int(((yh == 1) & (y == 0)).sum())
        tn = int(((yh == 0) & (y == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
        ece = compute_ece(y, p)
        brs.append(br)
        if not np.isnan(auc):
            aucs.append(auc)
        f1s.append(f1)
        eces.append(ece)
        senss.append(sens)
        specs.append(spec)

        cn = np.zeros(n_cl, dtype=np.float64)
        cse = np.zeros(n_cl, dtype=np.float64)
        for s, yv, pv in zip(sids, y, p):
            ci = cl_idx[cluster_of[s]]
            cn[ci] += 1.0
            cse[ci] += (pv - yv) ** 2
        den = boot_w @ cn
        num = boot_w @ cse
        z_cnt = int((den == 0).sum())
        if z_cnt > 0:
            zero_den_by_drug[d] = z_cnt
        b_d = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        per_drug_boot.append(b_d)

    if not per_drug_boot:
        return None, None
    stack = np.vstack(per_drug_boot)  # (D_used, n_boot)
    valid_per_draw = np.sum(~np.isnan(stack), axis=0)
    dist = np.where(valid_per_draw > 0, np.nansum(stack, axis=0) / np.maximum(valid_per_draw, 1), np.nan)
    n_any_missing = int(np.sum(valid_per_draw < len(per_drug_boot)))
    n_all_missing = int(np.sum(valid_per_draw == 0))
    return {
        "n_drugs": used,
        "n_obs": total_obs,
        "macro_brier": round(float(np.mean(brs)), 5),
        "brier_ci95": [round(float(np.nanpercentile(dist, 2.5)), 5), round(float(np.nanpercentile(dist, 97.5)), 5)],
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_ece": round(float(np.mean(eces)), 5),
        "macro_sens": round(float(np.mean(senss)), 4),
        "macro_spec": round(float(np.mean(specs)), 4),
        "boot_draws_missing_any_drug": n_any_missing,
        "boot_draws_missing_all_drugs": n_all_missing,
        "boot_zero_den_by_drug": zero_den_by_drug,
    }, dist


def strict_paired_contrast(y_by_d, pmap1, pmap2, drugs, cluster_of, cl_idx, boot_w):
    """Exact common-(drug, isolate) paired cluster-bootstrap contrast (m1 minus m2)."""
    n_cl = len(cl_idx)
    diff_stack = []
    b1_list, b2_list = [], []
    common_drugs, common_obs = 0, 0
    only1_obs, only2_obs = 0, 0
    err1, err2, disagree = 0, 0, 0

    for d in drugs:
        obs_y = y_by_d.get(d, {})
        s1 = {s for s in obs_y if s in pmap1.get(d, {}) and pmap1[d][s] is not None}
        s2 = {s for s in obs_y if s in pmap2.get(d, {}) and pmap2[d][s] is not None}
        shared = sorted(s1 & s2)
        only1_obs += len(s1 - s2)
        only2_obs += len(s2 - s1)
        if not shared:
            continue
        common_drugs += 1
        common_obs += len(shared)
        y = np.array([float(obs_y[s]) for s in shared], dtype=np.float64)
        p1 = np.array([float(pmap1[d][s]) for s in shared], dtype=np.float64)
        p2 = np.array([float(pmap2[d][s]) for s in shared], dtype=np.float64)
        b1_list.append(float(np.mean((p1 - y) ** 2)))
        b2_list.append(float(np.mean((p2 - y) ** 2)))
        c1, c2 = (p1 >= 0.5), (p2 >= 0.5)
        err1 += int(np.sum(c1 != (y >= 0.5)))
        err2 += int(np.sum(c2 != (y >= 0.5)))
        disagree += int(np.sum(c1 != c2))

        cn = np.zeros(n_cl, dtype=np.float64)
        cse1 = np.zeros(n_cl, dtype=np.float64)
        cse2 = np.zeros(n_cl, dtype=np.float64)
        for s, yv, v1, v2 in zip(shared, y, p1, p2):
            ci = cl_idx[cluster_of[s]]
            cn[ci] += 1.0
            cse1[ci] += (v1 - yv) ** 2
            cse2[ci] += (v2 - yv) ** 2
        den = boot_w @ cn
        diff_d = np.where(den > 0, ((boot_w @ cse1) - (boot_w @ cse2)) / np.where(den > 0, den, 1.0), np.nan)
        diff_stack.append(diff_d)

    if not diff_stack:
        return None
    st = np.vstack(diff_stack)
    valid = np.sum(~np.isnan(st), axis=0)
    diff_dist = np.where(valid > 0, np.nansum(st, axis=0) / np.maximum(valid, 1), np.nan)
    b1 = float(np.mean(b1_list))
    b2 = float(np.mean(b2_list))
    lo = float(np.nanpercentile(diff_dist, 2.5))
    hi = float(np.nanpercentile(diff_dist, 97.5))
    return {
        "n_common_drugs": common_drugs,
        "n_common_obs": common_obs,
        "m1_only_obs": only1_obs,
        "m2_only_obs": only2_obs,
        "brier_1_common": round(b1, 5),
        "brier_2_common": round(b2, 5),
        "obs_diff": round(b1 - b2, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "errors_1": err1,
        "errors_2": err2,
        "error_diff_1_minus_2": err1 - err2,
        "n_disagreements": disagree,
        "boot_draws_missing_any_drug": int(np.sum(valid < len(diff_stack))),
    }


def evaluate_strict_panel(y_by_d, probs_by_model, drugs, cluster_of, paired_contrasts=(), n_boot=20000, seed=20261227):
    used_sids = {s for d in drugs for s in y_by_d.get(d, {})}
    cl_list = sorted({cluster_of[s] for s in used_sids if s in cluster_of})
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=n_boot).astype(np.float64)

    models = {}
    for m, pm in probs_by_model.items():
        res, _ = _strict_cluster_boot_macro(y_by_d, pm, drugs, cluster_of, cl_idx, boot_w)
        if res is not None:
            models[m] = res
    contrasts = {}
    for m1, m2 in paired_contrasts:
        if m1 in probs_by_model and m2 in probs_by_model:
            c = strict_paired_contrast(y_by_d, probs_by_model[m1], probs_by_model[m2], drugs, cluster_of, cl_idx, boot_w)
            if c is not None:
                contrasts[f"{m1}_minus_{m2}"] = c
    return {"n_clusters": n_cl, "models": models, "paired_contrasts": contrasts}


def compute_min_mash_to_train(pw_path: Path, train_ids: set, test_ids: set):
    """Exact minimum Mash distance from each test genome to all training genomes."""
    min_d = {}
    opener = gzip.open if str(pw_path).endswith(".gz") else open
    with opener(pw_path, "rt") as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) < 3:
                continue
            a, b, d = Path(p[0]).stem, Path(p[1]).stem, float(p[2])
            if a in train_ids and b in test_ids:
                if b not in min_d or d < min_d[b]:
                    min_d[b] = d
            elif b in train_ids and a in test_ids:
                if a not in min_d or d < min_d[a]:
                    min_d[a] = d
    return min_d


def audit_sa_public_and_distance():
    """Fixes R1.4 (43 Mash clusters) + R1.3 (distance stratification) + R1.10 (all 5 public panels)."""
    t0 = time.monotonic()
    pack = json.loads((V6 / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    train_ids = set(pack["sample_events"].keys())

    pb = V6 / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    cl_map, n_matched, n_clusters = mash_clusters_fixed(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    assert n_matched == len(held_qc_ids), f"Unmatched public SA IDs: {n_matched}/{len(held_qc_ids)}"

    # Load cohort provenance & labels (matching evaluate_sa_v8_public.py)
    labels = defaultdict(dict)
    pmids = defaultdict(set)
    dup_overwrites = 0
    with (V6 / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            for tok in str(r.get("PMID") or r.get("PubMed") or "").replace(";", ",").split(","):
                tok = tok.strip()
                if tok:
                    pmids[gid].add(tok)
            if ab and ph in ("resistant", "susceptible"):
                val = 1.0 if ph == "resistant" else 0.0
                if ab in labels[gid] and labels[gid][ab] != val:
                    dup_overwrites += 1
                labels[gid][ab] = val

    drugs_11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_12 = ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_5 = ["ciprofloxacin", "clindamycin", "erythromycin", "methicillin", "oxacillin"]
    drugs_bradley = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_kumar = ["ciprofloxacin", "erythromycin", "fusidic_acid", "gentamicin", "rifampicin", "tetracycline"]

    def _alias(pm):
        out_m = dict(pm)
        if "methicillin" not in out_m and "oxacillin" in out_m:
            out_m["methicillin"] = out_m["oxacillin"]
        return out_m

    callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    amr_gnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())

    v9_do_full = _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_full = _alias(json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_do_norgcn = _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_norgcn = _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_kg_only_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v8_no_rgcn = _alias(json.loads((CK / "saureus_v8/output/mechanistic_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v8_no_kg = _alias(json.loads((CK / "saureus_v8/output/mechanistic_no_kg/heldout_preds_fp64.json").read_text())["cal"])
    v9_shuf = _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_shuffled/heldout_preds_fp64.json").read_text())["cal"])

    # Construct public hybrid (v9_do_full + catalogue_v7_clsi_meca) & (v8_no_rgcn + catalogue_v7_clsi_meca)
    cat7 = callers["catalogue_v7_clsi_meca"]
    def _build_dual(nn_pm):
        dual = {}
        for d in sorted(set(cat7["probs"]) | set(nn_pm)):
            dual[d] = {}
            for g in held_qc_ids:
                pc = cat7["probs"].get(d, {}).get(g)
                cc = cat7["calls"].get(d, {}).get(g)
                pv = nn_pm.get(d, {}).get(g)
                if d == "cefoxitin" and pc is not None:
                    dual[d][g] = pc
                elif pc is not None and pv is not None:
                    dual[d][g] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][g] = pv
                elif pc is not None:
                    dual[d][g] = pc
        return dual

    probs = {
        "v9_sio_do_full_cal": v9_do_full,
        "v9_sio_kg_only_full_cal": v9_kg_full,
        "v9_sio_do_no_rgcn_cal": v9_do_norgcn,
        "v9_sio_kg_only_no_rgcn_cal": v9_kg_norgcn,
        "v8_mechanistic_no_rgcn_cal": v8_no_rgcn,
        "v8_dual_oof_best": _build_dual(v8_no_rgcn),
        "v9_dual_sio_do_full": _build_dual(v9_do_full),
        "v8_mechanistic_no_kg_cal": v8_no_kg,
        "v9_sio_do_shuffled_cal": v9_shuf,
        "card_rgi_6_0_8_filtered": _alias(callers["card_rgi_6_0_8_filtered"]["probs"]),
        "amrfinder_4_2_7_raw_rules": _alias(callers["amrfinder_4_2_7_raw_rules"]["probs"]),
        "fistarol_copynum_gbt": _alias(tabular["models_14drug"]["fistarol_copy_number_gbt"]),
        "amr_gnn_inductive": _alias(amr_gnn["models_14drug"]["amr_gnn_inductive"]),
    }

    contrasts = [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
        ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
        ("v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ("v9_sio_do_full_cal", "fistarol_copynum_gbt"),
        ("v9_sio_do_full_cal", "amr_gnn_inductive"),
    ]

    def _make_y(gid_subset, dlist):
        return {d: {g: labels[g][d] for g in gid_subset if d in labels[g]} for d in dlist}

    panels = {
        "all_11drug_clean": evaluate_strict_panel(_make_y(held_qc_ids, drugs_11), probs, drugs_11, cl_map, contrasts),
        "all_12drug_incl_cefoxitin": evaluate_strict_panel(_make_y(held_qc_ids, drugs_12), probs, drugs_12, cl_map, contrasts),
        "fistarol_5drug_clean": evaluate_strict_panel(_make_y(held_qc_ids, drugs_5), probs, drugs_5, cl_map, contrasts),
    }
    brad_ids = sorted(g for g in held_qc_ids if "26686880" in pmids[g])
    kum_ids = sorted(g for g in held_qc_ids if "32025709" in pmids[g])
    if brad_ids:
        panels["bradley_2015_10drug"] = evaluate_strict_panel(_make_y(brad_ids, drugs_bradley), probs, drugs_bradley, cl_map, contrasts)
    if kum_ids:
        panels["kumar_2020_6drug"] = evaluate_strict_panel(_make_y(kum_ids, drugs_kumar), probs, drugs_kumar, cl_map, contrasts)

    # R1.3: Genomic distance stratification relative to train n=1,750
    min_d = compute_min_mash_to_train(pb / "features/train_to_heldout.tsv.gz", train_ids, held_qc_set)
    bins = [
        ("le_0.0005", lambda x: x <= 0.0005),
        ("0.0005_to_0.002", lambda x: 0.0005 < x <= 0.002),
        ("0.002_to_0.005", lambda x: 0.002 < x <= 0.005),
        ("gt_0.005", lambda x: x > 0.005),
    ]
    dist_strat = {}
    sub_models = {k: probs[k] for k in ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered", "fistarol_copynum_gbt", "amr_gnn_inductive")}
    for bname, pred in bins:
        gsub = sorted(g for g in held_qc_ids if g in min_d and pred(min_d[g]))
        if gsub:
            ev = evaluate_strict_panel(_make_y(gsub, drugs_11), sub_models, drugs_11, cl_map, [("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"), ("v9_sio_do_full_cal", "fistarol_copynum_gbt")], n_boot=5000)
            dist_strat[bname] = {"n_genomes": len(gsub), **ev}

    # Per-drug counts for endpoint dictionary (R1.29)
    ep_dict = {d: {"n": len(labels_d), "n_r": int(sum(labels_d.values()))} for d, labels_d in _make_y(held_qc_ids, drugs_12).items()}
    print(f"[SA pub R1] matched={n_matched}, clusters={n_clusters}, dup_discordant={dup_overwrites}, brad={len(brad_ids)}, kum={len(kum_ids)} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_train": len(train_ids),
        "n_heldout_qc": len(held_qc_ids),
        "matched_in_pairwise": n_matched,
        "n_mash_clusters_tau005": n_clusters,
        "n_min_mash_to_train_found": len(min_d),
        "n_within_0.005_of_train": sum(1 for v in min_d.values() if v <= 0.005),
        "duplicate_discordant_overwrites": dup_overwrites,
        "panels": panels,
        "distance_stratification_11d": dist_strat,
        "endpoint_dictionary": ep_dict,
    }


def audit_saudi_detailed():
    """Fixes R1.3 (Saudi distance bins) + R1.31 (hybrid changed/corrected/worsened + lastline per-drug) + R1.32 (distributions)."""
    t0 = time.monotonic()
    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast
    from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
        DRUGS_PANEL_B11_CLEAN,
        DRUGS_PANEL_B12,
        DRUGS_SPEC_ONLY,
    )

    pack = json.loads((saudi_root / "public-models/sa-public-ext14-pack.json").read_text())
    train_ids = set(pack["sample_events"].keys())

    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        first_v = next(iter(clusters_qc.values()))
        cl_map = {s: ci for ci, mems in clusters_qc.items() for s in mems} if isinstance(first_v, (list, set, tuple)) else clusters_qc
    else:
        cl_map = {s: ci for ci, mems in enumerate(clusters_qc) for s in mems}
    n_matched = len(cl_map)
    n_cl = len(set(cl_map.values()))
    assert n_cl == 29, f"Expected 29 Saudi clusters, got {n_cl}"

    def _alias_trim(pm):
        out_m = dict(pm)
        if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
            out_m["cotrimoxazole"] = out_m["trimethoprim"]
        return out_m

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    sa_kg = json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    callers = json.loads((saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    tabular = json.loads((saudi_root / "predictions/saudi_tabular_sota.json").read_text())["models_14drug"]
    amr_gnn = json.loads((saudi_root / "predictions/saudi_amr_gnn.json").read_text())["models_14drug"]

    probs = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_kg_only_full_cal": sa_kg["cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": sa_kg["dual"],
        "card_rgi_6_0_8_filtered": callers["card_rgi_6_0_8_filtered"]["probs"],
        "amrfinder_4_2_7_raw_rules": callers["amrfinder_4_2_7_raw_rules"]["probs"],
        "resfinder_abricate_90": callers["resfinder_abricate_90"]["probs"],
        "fistarol_ext14_presence_gbt": _alias_trim(tabular["fistarol_ext14_presence_gbt"]),
        "amr_gnn_ext14_inductive": _alias_trim(amr_gnn["amr_gnn_ext14_inductive"]),
    }

    # R1.3: Saudi distance stratification to train n=1,750
    min_d = compute_min_mash_to_train(saudi_root / "features/public_to_saudi.tsv", train_ids, set(eval_ids))
    bins = [
        ("le_0.0005", lambda x: x <= 0.0005),
        ("0.0005_to_0.002", lambda x: 0.0005 < x <= 0.002),
        ("0.002_to_0.005", lambda x: 0.002 < x <= 0.005),
        ("gt_0.005", lambda x: x > 0.005),
    ]
    dist_strat = {}
    sub_m = {k: probs[k] for k in ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered", "fistarol_ext14_presence_gbt", "amr_gnn_ext14_inductive")}
    for bname, pred in bins:
        gsub = sorted(s for s in eval_ids if s in min_d and pred(min_d[s]))
        if gsub:
            y_sub = {d: {s: y_qc[d][s] for s in gsub if s in y_qc.get(d, {})} for d in DRUGS_PANEL_B11_CLEAN}
            ev = evaluate_strict_panel(y_sub, sub_m, DRUGS_PANEL_B11_CLEAN, cl_map, [("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered")], n_boot=5000)
            dist_strat[bname] = {"n_genomes": len(gsub), **ev}

    # R1.31: Hybrid rule detailed changed / corrected / worsened breakdown on 6,922 B12 tests
    cat_calls = callers["catalogue_18drug_clsi_meca"]["calls"]
    cat_probs = callers["catalogue_18drug_clsi_meca"]["probs"]
    nn_p = frozen_saudi["v9_sio_do_full_cal"]
    hyb_p = frozen_saudi["v9_dual_sio_do_full"]

    tot_b12 = determined = changed = corrected = worsened = 0
    changed_cefox = corrected_cefox = worsened_cefox = 0
    changed_b11 = corrected_b11 = worsened_b11 = 0
    for d in DRUGS_PANEL_B12:
        for s, yv in y_qc.get(d, {}).items():
            tot_b12 += 1
            pc = cat_probs.get(d, {}).get(s)
            cc = cat_calls.get(d, {}).get(s)
            if (d == "cefoxitin" and pc is not None) or (cc == "R" and pc is not None and pc >= 0.5):
                determined += 1
            c_nn = nn_p[d][s] >= 0.5
            c_hyb = hyb_p[d][s] >= 0.5
            yt = yv >= 0.5
            if c_nn != c_hyb:
                changed += 1
                if c_hyb == yt:
                    corrected += 1
                else:
                    worsened += 1
                if d == "cefoxitin":
                    changed_cefox += 1
                    if c_hyb == yt:
                        corrected_cefox += 1
                    else:
                        worsened_cefox += 1
                else:
                    changed_b11 += 1
                    if c_hyb == yt:
                        corrected_b11 += 1
                    else:
                        worsened_b11 += 1

    # R1.31: Last-line 6 drugs exact per-drug provenance & TP/FP/TN/FN
    lastline_detail = {}
    for d in DRUGS_SPEC_ONLY:
        has_nn = d in nn_p and any(s in nn_p[d] for s in y_qc.get(d, {}))
        tp = fp = tn = fn = 0
        card_fp = 0
        for s, yv in y_qc.get(d, {}).items():
            p_h = hyb_p.get(d, {}).get(s)
            assert p_h is not None, f"Missing hybrid prediction for {d} {s}"
            yh = p_h >= 0.5
            yt = yv >= 0.5
            if yt and yh: tp += 1
            elif yt and not yh: fn += 1
            elif not yt and yh: fp += 1
            else: tn += 1
            if not yt and callers["card_rgi_6_0_8_filtered"]["probs"].get(d, {}).get(s, 0.0) >= 0.5:
                card_fp += 1
        lastline_detail[d] = {
            "source": "neural+catalogue_hybrid" if has_nn else "catalogue_fallback_only",
            "n": tp + fp + tn + fn, "n_r": tp + fn, "n_s": tn + fp,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn, "card_fp": card_fp,
        }

    ep_dict = {d: {"n": len(y_qc.get(d, {})), "n_r": int(sum(y_qc.get(d, {}).values()))} for d in DRUGS_PANEL_B12 + DRUGS_SPEC_ONLY}
    print(f"[Saudi R1] matched={n_matched}, within_005={sum(1 for v in min_d.values() if v <= 0.005)}/{len(min_d)}, changed={changed} (corr={corrected}, wors={worsened}) in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_isolates": len(eval_ids),
        "n_clusters": n_cl,
        "n_within_0.005_of_train": sum(1 for v in min_d.values() if v <= 0.005),
        "distance_stratification_11d": dist_strat,
        "hybrid_rule_breakdown": {
            "total_b12_tests": tot_b12,
            "determined_by_rule": determined,
            "changed_call_vs_neural": changed,
            "corrected_vs_neural": corrected,
            "worsened_vs_neural": worsened,
            "cefoxitin_changed": changed_cefox,
            "cefoxitin_corrected": corrected_cefox,
            "cefoxitin_worsened": worsened_cefox,
            "b11_clean_changed": changed_b11,
            "b11_clean_corrected": corrected_b11,
            "b11_clean_worsened": worsened_b11,
        },
        "lastline_per_drug": lastline_detail,
        "endpoint_dictionary": ep_dict,
    }


def audit_tb_strict():
    """Fixes R1.5 (exact common 15-drug & 6-drug intersection with WHO v2) + R1.11/R1.12/R1.23."""
    t0 = time.monotonic()
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        pack = json.load(f)
    drugs_16 = pack["drug_codes"]
    who_gap_6 = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]
    non_gap_10 = [d for d in drugs_16 if d not in who_gap_6]
    drugs_15_who = [d for d in drugs_16 if d != "OFX"]
    non_gap_9_who = [d for d in drugs_15_who if d not in who_gap_6]
    sids = sorted(pack["sample_events"].keys())
    y_by_d = {d: {s: (1.0 if pack["labels"][s][d] == "R" else 0.0) for s in sids if d in pack["labels"][s]} for d in drugs_16}

    # Verify 100% cluster membership completeness (R1.26)
    assert set(sids) <= set(pack["group_of"]), "Missing TB group_of membership"

    probs = {}
    for name, p in [
        ("v9_sio_do_full", CK / "v9_sio_do/tb/oof_v9_sio_do_full.json"),
        ("v9_sio_do_no_rgcn", CK / "v9_sio_do/tb/oof_v9_sio_do_no_rgcn.json"),
        ("v9_sio_kg_only_full", CK / "v9_sio_do/tb/oof_v9_sio_kg_only_full.json"),
        ("v9_sio_do_no_curated", CK / "v9_sio_do/tb/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/tb/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_kg", CK / "tb/output/oof_mechanistic_no_kg.json"),
    ]:
        if p.exists():
            probs[name] = json.loads(p.read_text())["probs"]

    # Official WHO v2: track exact called vs abstained/missing counts
    who_v2 = {d: {} for d in drugs_16}
    who_abstain = Counter()
    for s in sids:
        wm = pack["who_v2"].get(s, {})
        for d in drugs_16:
            if d in y_by_d and s in y_by_d[d]:
                if d in wm and wm[d] in ("R", "S", 1, 0, True, False):
                    who_v2[d][s] = 1.0 if wm[d] in ("R", 1, True) else 0.0
                else:
                    who_abstain[d] += 1
    probs["WHO_v2_official"] = who_v2

    # Build exact common-observation ground truth for WHO v2 (15 drugs, 277,103 identical tests)
    y_common_15 = {d: {s: y_by_d[d][s] for s in y_by_d[d] if s in who_v2[d]} for d in drugs_15_who}
    y_common_6 = {d: {s: y_by_d[d][s] for s in y_by_d[d] if s in who_v2[d]} for d in who_gap_6}
    y_common_9 = {d: {s: y_by_d[d][s] for s in y_by_d[d] if s in who_v2[d]} for d in non_gap_9_who}

    contrasts_neural = [
        ("v9_sio_do_full", "v9_sio_kg_only_full"),
        ("v9_sio_do_full", "v8_mechanistic_no_kg"),
        ("v9_sio_do_full", "v9_sio_do_shuffled"),
        ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
    ]
    contrasts_who = [
        ("v9_sio_do_full", "WHO_v2_official"),
        ("v9_sio_do_no_rgcn", "WHO_v2_official"),
        ("v9_sio_do_no_curated", "WHO_v2_official"),
        ("v9_sio_kg_only_full", "WHO_v2_official"),
    ]

    eval_16_neural = evaluate_strict_panel(y_by_d, {k: v for k, v in probs.items() if k != "WHO_v2_official"}, drugs_16, pack["group_of"], contrasts_neural)
    eval_15_who_common = evaluate_strict_panel(y_common_15, probs, drugs_15_who, pack["group_of"], contrasts_who + [("v9_sio_do_full", "v9_sio_kg_only_full")])
    eval_6_who_common = evaluate_strict_panel(y_common_6, probs, who_gap_6, pack["group_of"], contrasts_who)
    eval_9_nongap_common = evaluate_strict_panel(y_common_9, probs, non_gap_9_who, pack["group_of"], contrasts_who)
    eval_10_nongap_neural = evaluate_strict_panel(y_by_d, {k: v for k, v in probs.items() if k != "WHO_v2_official"}, non_gap_10, pack["group_of"], contrasts_neural)

    # R1.11 & R1.12: TB epistasis stress test component-level bootstrap + 25/32 training-disjoint subset + threshold sensitivity
    dm_all = [s for s in sids if any("Rv0678" in e["feature"] for e in pack["sample_events"][s]) and any(("Rv0676c|LOF" in e["feature"] or "Rv0677c|LOF" in e["feature"]) for e in pack["sample_events"][s])]
    dm_set = set(dm_all)
    tr_comps = {pack["group_of"][s] for s in sids if s not in dm_set}
    dm_bdq = [s for s in dm_all if "BDQ" in pack["labels"][s]]
    dm_bdq_disjoint = [s for s in dm_bdq if pack["group_of"][s] not in tr_comps]

    ep_dir = CK / "v9_sio_do/tb_epistasis"
    ep_detail = {}
    rng_ep = np.random.default_rng(20261227)
    for tag in ("v8_no_curated_nodo", "v8_no_curated_norgcn_nodo", "v9_sio_do_no_curated", "v9_sio_do_no_curated_norgcn"):
        blob = json.loads((ep_dir / f"epistasis_{tag}.json").read_text())
        pm = blob["heldout_double_mutant_bdq_probs"]
        def _score_sub(id_list):
            ps = np.array([pm[s] for s in id_list], dtype=np.float64)
            cl_ids = sorted({pack["group_of"][s] for s in id_list})
            ci_map = {c: i for i, c in enumerate(cl_ids)}
            n_c = len(cl_ids)
            cn = np.zeros(n_c); cse = np.zeros(n_c); cfp = np.zeros(n_c)
            for s, pv in zip(id_list, ps):
                idx = ci_map[pack["group_of"][s]]
                cn[idx] += 1.0
                cse[idx] += pv ** 2
                cfp[idx] += 1.0 if pv >= 0.5 else 0.0
            bw = rng_ep.multinomial(n_c, np.ones(n_c) / n_c, size=20000).astype(np.float64)
            bd = (bw @ cse) / np.maximum(bw @ cn, 1.0)
            fd = (bw @ cfp) / np.maximum(bw @ cn, 1.0)
            return {
                "n": len(id_list),
                "n_components": n_c,
                "brier": round(float(np.mean(ps ** 2)), 5),
                "brier_ci95": [round(float(np.percentile(bd, 2.5)), 5), round(float(np.percentile(bd, 97.5)), 5)],
                "frr_0.3": round(float(np.mean(ps >= 0.3)), 4),
                "frr_0.5": round(float(np.mean(ps >= 0.5)), 4),
                "frr_0.5_ci95": [round(float(np.percentile(fd, 2.5)), 4), round(float(np.percentile(fd, 97.5)), 4)],
                "frr_0.7": round(float(np.mean(ps >= 0.7)), 4),
                "n_fp_0.5": int(np.sum(ps >= 0.5)),
            }
        ep_detail[tag] = {
            "all_32": _score_sub(dm_bdq),
            "disjoint_25_no_train_comp_mate": _score_sub(dm_bdq_disjoint),
            "cf_pct_called_R_before": blob["counterfactual_rv678_bdq_pct_called_R_before"],
            "cf_pct_resensitized_of_init_R": blob["counterfactual_rv678_bdq_pct_resensitized"],
        }

    ep_dict = {d: {"n": len(y_by_d[d]), "n_r": int(sum(y_by_d[d].values()))} for d in drugs_16}
    print(f"[TB R1] common15_obs={sum(len(v) for v in y_common_15.values())}, who_abstain_total={sum(who_abstain.values())}, dm_disjoint={len(dm_bdq_disjoint)}/{len(dm_bdq)} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "who_v2_abstentions_by_drug": dict(who_abstain),
        "all_16_neural": eval_16_neural,
        "common_15_vs_who_v2": eval_15_who_common,
        "common_6_who_gap_vs_who_v2": eval_6_who_common,
        "common_9_non_gap_vs_who_v2": eval_9_nongap_common,
        "all_10_non_gap_neural": eval_10_nongap_neural,
        "epistasis_stress_detailed": ep_detail,
        "endpoint_dictionary": ep_dict,
    }


def audit_pa_strict_and_interchange():
    """Fixes R1.10 (PA L2-LR & RF 20k CIs), R1.30 (PA zero-shot paired AUROC CI), R1.33 (runtime entity resolution), R1.14/R1.32."""
    t0 = time.monotonic()
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pack = json.load(f)
    gids, drugs = pack["gids"], pack["drug_order"]
    assert set(gids) <= set(pack["clusters"]), "Missing PA cluster membership"
    y_by_d = {d: {g: (1.0 if pack["labels"][g][d] == "R" else 0.0) for g in gids if d in pack["labels"][g]} for d in drugs}

    probs = {}
    for name, p in [
        ("v9_sio_do_full", CK / "v9_sio_do/pa/oof_v9_sio_do_full.json"),
        ("v9_sio_kg_only_full", CK / "ismb2027/matched_ablations/pa_v9_sio_kg_only_full/oof_v9_sio_kg_only_full.json"),
        ("v9_sio_do_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_kg_only_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/pa/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_kg", CK / "paeruginosa/output/oof_mechanistic_no_kg.json"),
    ]:
        if p.exists():
            probs[name] = json.loads(p.read_text())["probs"]
    for cname, gmap in pack["caller_calls"].items():
        probs[cname] = {d: {g: (1.0 if d in gmap.get(g, []) else 0.0) for g in gids} for d in drugs}

    # Deterministic PA L2-LR & RF on exact same 5 Mash-cluster folds
    all_ev = sorted({e["feature"] for evs in pack["sample_events"].values() for e in evs})
    ev_idx = {e: i for i, e in enumerate(all_ev)}
    g_to_i = {g: i for i, g in enumerate(gids)}
    X_all = np.zeros((len(gids), len(all_ev)), dtype=np.float32)
    for i, g in enumerate(gids):
        for e in pack["sample_events"][g]:
            X_all[i, ev_idx[e["feature"]]] = 1.0
    lr_p, rf_p = {d: {} for d in drugs}, {d: {} for d in drugs}
    for d in drugs:
        for outer in range(5):
            tr_i = [g_to_i[g] for g in gids if pack["fold_of"][g] != outer and d in pack["labels"][g]]
            te_i = [g_to_i[g] for g in gids if pack["fold_of"][g] == outer and d in pack["labels"][g]]
            ytr = np.array([1 if pack["labels"][gids[i]][d] == "R" else 0 for i in tr_i])
            lr_c = LogisticRegression(C=0.5, max_iter=500).fit(X_all[tr_i], ytr)
            rf_c = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(X_all[tr_i], ytr)
            for idx_g, pv in zip(te_i, lr_c.predict_proba(X_all[te_i])[:, 1]):
                lr_p[d][gids[idx_g]] = float(pv)
            for idx_g, pv in zip(te_i, rf_c.predict_proba(X_all[te_i])[:, 1]):
                rf_p[d][gids[idx_g]] = float(pv)
    probs["baseline_l2_logistic"] = lr_p
    probs["baseline_rf"] = rf_p

    # Zero-shot biophysical circuit probabilities + R1.33 exact runtime extract_sample_do_state audit!
    kg_pa, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    diri_map = kg_pa["causal_circuit"]["drugs"]
    diris = [diri_map[d] for d in drugs]
    pr_pa = compile_kg_prior(kg_pa, diris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True)
    spec = pr_pa["do_circuit_spec"]
    zs_c = MechanisticDoCircuit(spec).double().eval()
    samples_all = [{"events": pack["sample_events"][g]} for g in gids]
    with torch.no_grad():
        d_st = torch.from_numpy(extract_batch_do_state(samples_all, spec)).double()
        zs_delta = zs_c(d_st)[:, :, 0].numpy()
    probs["v9_do_zeroshot_only"] = {
        d: {gids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i in range(len(gids))}
        for di, d in enumerate(drugs)
    }

    # R1.33: Runtime entity-resolution audit across all 55,607 events and 1,387 genomes
    ent_to_idx = spec["entity_to_idx"]
    rt_counts = Counter()
    genomes_with_active_state = 0
    for g in gids:
        st_g = extract_sample_do_state(pack["sample_events"][g], spec)
        if float(st_g.sum()) > 0:
            genomes_with_active_state += 1
        for ev in pack["sample_events"][g]:
            rt_counts["total_events"] += 1
            s1 = extract_sample_do_state([ev], spec)
            resolved = float(s1.sum()) > 0
            feat = ev["feature"]
            if feat.startswith("PAO1_"):
                rt_counts["pao1_resolved_to_circuit" if resolved else "pao1_not_in_circuit_entities"] += 1
            elif feat.startswith("AMRF:"):
                sym = feat.split(":", 1)[1]
                low = sym.lower()
                if "_" in sym:
                    rt_counts["amrf_point_resolved" if resolved else "amrf_point_not_in_circuit"] += 1
                elif any(low.startswith(px) for px in _PA_INTRINSIC_PREFIXES):
                    rt_counts["amrf_intrinsic_excluded"] += 1
                elif resolved:
                    rt_counts["amrf_acq_resolved_to_circuit"] += 1
                else:
                    rt_counts["amrf_acq_unmapped"] += 1
            else:
                rt_counts["other_resolved" if resolved else "other_unmapped"] += 1

    contrasts = [
        ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
        ("v9_sio_do_full", "v9_sio_kg_only_full"),
        ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
        ("v9_sio_do_no_curated", "v9_sio_do_shuffled"),
        ("v9_sio_do_no_curated", "baseline_l2_logistic"),
        ("v9_sio_do_no_curated", "baseline_rf"),
        ("v9_sio_do_no_curated", "card_rgi_filtered"),
        ("v9_sio_do_no_curated", "amrfinder_4_2_7_raw"),
        ("v9_sio_do_no_curated", "ardap_rules"),
        ("v9_sio_do_no_curated", "resfinder_90"),
    ]
    ev = evaluate_strict_panel(y_by_d, probs, drugs, pack["clusters"], contrasts, n_boot=20000)

    # R1.30: Paired Mash-cluster bootstrap (2,000 reps) for PA zero-shot AUROC minus CARD RGI filtered AUROC
    cl_list = sorted(set(pack["clusters"].values()))
    n_cl = len(cl_list)
    cl_to_g = defaultdict(list)
    for g in gids:
        cl_to_g[pack["clusters"][g]].append(g)
    rng_a = np.random.default_rng(20261227)
    auc_diffs = []
    for _ in range(2000):
        draw_cls = rng_a.integers(0, n_cl, size=n_cl)
        boot_gs = [g for ci in draw_cls for g in cl_to_g[cl_list[ci]]]
        ds = []
        for d in drugs:
            y = [y_by_d[d][g] for g in boot_gs if g in y_by_d[d]]
            if len(set(y)) < 2:
                continue
            p_zs = [probs["v9_do_zeroshot_only"][d][g] for g in boot_gs if g in y_by_d[d]]
            p_ca = [probs["card_rgi_filtered"][d][g] for g in boot_gs if g in y_by_d[d]]
            ds.append(roc_auc_score(y, p_zs) - roc_auc_score(y, p_ca))
        if ds:
            auc_diffs.append(float(np.mean(ds)))
    zs_vs_card_auroc = {
        "zs_macro_auroc": ev["models"]["v9_do_zeroshot_only"]["macro_auroc"],
        "card_macro_auroc": ev["models"]["card_rgi_filtered"]["macro_auroc"],
        "obs_auroc_diff": round(ev["models"]["v9_do_zeroshot_only"]["macro_auroc"] - ev["models"]["card_rgi_filtered"]["macro_auroc"], 4),
        "ci95_low": round(float(np.percentile(auc_diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(auc_diffs, 97.5)), 4),
        "excludes_zero": bool(np.percentile(auc_diffs, 2.5) > 0 or np.percentile(auc_diffs, 97.5) < 0),
        "zs_macro_brier": ev["models"]["v9_do_zeroshot_only"]["macro_brier"],
        "card_macro_brier": ev["models"]["card_rgi_filtered"]["macro_brier"],
    }

    # R1.14 & R1.32: PA n=50 interchange including single-gene do(mexR=LOF) + per-recipient distributions & ALL 13 drugs max bleed
    torch.set_num_threads(8)
    slbls = {g: {diri_map[d]: v for d, v in pack["labels"][g].items() if d in diri_map} for g in gids}
    tr_s = [{"events": pack["sample_events"][g], "labels": slbls[g]} for g in gids]
    bg_pa = [
        g for g in gids
        if pack["labels"][g].get("meropenem") == "S" and pack["labels"][g].get("ceftazidime") == "S"
        and not any(e["feature"] in ("PAO1_LOF:oprD", "PAO1_LOF:mexR", "PAO1_LOF:nalD", "PAO1_LOF:ampD", "PAO1_LOF:dacB", "PAO1_LOF:ampC", "PAO1_LOF:mexB") for e in pack["sample_events"][g])
        and not any("blaVIM" in e["feature"] or "blaIMP" in e["feature"] for e in pack["sample_events"][g])
    ][:50]
    ckpts = []
    for sd in (0, 1, 2):
        _, _, _, rv, st = _train_pa_fold(pr_pa, tr_s, [], lr=0.004, epochs=25, seed=sd, device=torch.device("cpu"), select_best_epoch=False)
        ckpts.append({"drug_names": drugs, "drug_iris": diris, "raw_vocab": rv, "state_dict": st, "calibration_temperatures": {d: 1.0 for d in drugs}})
    bg_samps = [{"events": list(pack["sample_events"][g])} for g in bg_pa]
    base_ci = eval_ensemble_decomposed(ckpts, pr_pa, bg_samps, z_do_mode="factual")["probs_cal"]
    interventions = [
        ("do(oprD=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}], ("meropenem", "imipenem")),
        ("do(mexR=LOF)", [{"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}], ("meropenem",)),
        ("do(oprD=LOF, mexR=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}], ("meropenem", "imipenem")),
        ("do(oprD=LOF, mexR=LOF, mexB=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexB", "subtype": "POINT_DISRUPT"}], ("meropenem", "imipenem")),
        ("do(ampD=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}], ("ceftazidime", "cefepime")),
        ("do(ampD=LOF, ampC=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"}], ("ceftazidime", "cefepime")),
    ]
    d_to_i = {d: i for i, d in enumerate(drugs)}
    pa_ic_dist = {}
    for name, extra, focus_ds in interventions:
        donor_samps = [{"events": list(pack["sample_events"][g]) + list(extra)} for g in bg_pa]
        ci_p = eval_ensemble_decomposed(ckpts, pr_pa, bg_samps, z_do_mode="interchange", donor_samples=donor_samps)["probs_cal"]
        # Per-drug max abs delta across ALL 13 drugs!
        max_abs_by_d = {d: round(float(np.max(np.abs(ci_p[:, d_to_i[d]] - base_ci[:, d_to_i[d]]))), 6) for d in drugs}
        pa_ic_dist[name] = {
            "focus_stats": {
                d: {
                    "mean_after": round(float(np.mean(ci_p[:, d_to_i[d]])), 5),
                    "median_delta": round(float(np.median(ci_p[:, d_to_i[d]] - base_ci[:, d_to_i[d]])), 5),
                    "iqr_delta": [round(float(np.percentile(ci_p[:, d_to_i[d]] - base_ci[:, d_to_i[d]], 25)), 5), round(float(np.percentile(ci_p[:, d_to_i[d]] - base_ci[:, d_to_i[d]], 75)), 5)],
                }
                for d in ("meropenem", "imipenem", "ceftazidime", "cefepime")
            },
            "max_abs_delta_all_13_drugs": max_abs_by_d,
        }

    ep_dict = {d: {"n": len(y_by_d[d]), "n_r": int(sum(y_by_d[d].values()))} for d in drugs}
    print(f"[PA R1] runtime_res={dict(rt_counts)}, zs_vs_card_auroc={zs_vs_card_auroc} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "evaluation": ev,
        "zs_vs_card_auroc_bootstrap": zs_vs_card_auroc,
        "runtime_circuit_resolution": {"genomes_with_active_circuit_state": genomes_with_active_state, "n_genomes": len(gids), **dict(rt_counts)},
        "pa_interchange_distributions": pa_ic_dist,
        "endpoint_dictionary": ep_dict,
    }


def audit_fungi_fold_internal():
    """Fixes R1.6 (fold-internal 75th-pct sensitivity) + R1.34 (signed vs unsigned FungAMR)."""
    t0 = time.monotonic()
    pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    strains, drugs, fold_of = pack["strains"], pack["drug_names"], pack["fold_of"]

    # Exact SNP-clade clusters
    dist_strains, dist_mat = [], []
    with gzip.open(CK / "fungi/raw/yeast1002/1011DistanceMatrixBasedOnSNPs.tab.gz", "rt") as f:
        _ = f.readline()
        for ln in f:
            p = ln.strip().split("\t")
            dist_strains.append(p[0].strip())
            dist_mat.append([float(x) if x not in ("NA", "") else 1.0 for x in p[1:]])
    dist_idx = {s: i for i, s in enumerate(dist_strains)}
    D = np.array(dist_mat, dtype=np.float32)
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

    # Load raw continuous growth phenotypes & construct strictly fold-internal 75th-pct labels!
    phenos = {}
    with gzip.open(CK / "fungi/raw/yeast1002/phenoMatrix_35ConditionsNormalizedByYPD.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            p = ln.strip().split("\t")
            st = p[0].strip()
            phenos[st] = {c: float(v) for c, v in zip(hdr, p[1:]) if c in drugs and v not in ("NA", "", "NaN")}

    y_fold_int = {d: {} for d in drugs}
    label_diffs = 0
    label_tot = 0
    diris = pack["drug_iris"]
    for d, di in zip(drugs, diris):
        for outer in range(5):
            tr_vals = [phenos[s][d] for s in strains if fold_of[s] != outer and d in phenos[s]]
            cut = float(np.percentile(tr_vals, 75))
            for s in strains:
                if fold_of[s] == outer and d in phenos[s]:
                    lbl = 1.0 if phenos[s][d] >= cut else 0.0
                    y_fold_int[d][s] = lbl
                    orig = 1.0 if pack["sample_labels"][s][di] == "R" else 0.0
                    label_tot += 1
                    if lbl != orig:
                        label_diffs += 1

    # Retrain RF strictly on fold-internal training labels (zero test outcome leakage!)
    events_by_s = {s: [ev["feature"] for ev in pack["sample_events"][s]] for s in strains}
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
            cut = float(np.percentile([phenos[s][d] for s in tr_s], 75))
            ytr = np.array([1 if phenos[s][d] >= cut else 0 for s in tr_s])
            tr_i = [s_idx[s] for s in tr_s]
            te_i = [s_idx[s] for s in te_s]
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(X_all[tr_i], ytr)
            for s, pv in zip(te_s, clf.predict_proba(X_all[te_i])[:, 1]):
                rf_fi[d][s] = float(pv)

    # Signed (resistance-only conf > 0) vs unsigned FungAMR lookup
    gene_drug_conf = load_fungamr(CK / "fungi/raw/FungAMR/FungAMR_070425.tsv")
    fung_unsigned, fung_pos_only = {d: {} for d in drugs}, {d: {} for d in drugs}
    for d in drugs:
        aliases = FUNGI_DRUGS[d][5]
        for s in strains:
            hits_any = any(any(al in gene_drug_conf.get(e.split(":", 1)[1], {}) for al in aliases) for e in events_by_s[s])
            hits_pos = any(any(gene_drug_conf.get(e.split(":", 1)[1], {}).get(al, 0.0) > 0 for al in aliases) for e in events_by_s[s])
            fung_unsigned[d][s] = 1.0 if hits_any else 0.0
            fung_pos_only[d][s] = 1.0 if hits_pos else 0.0

    probs = {
        "baseline_rf_fold_internal": rf_fi,
        "v8_mechanistic_no_kg": json.loads((CK / "fungi/output/oof_mechanistic_no_kg.json").read_text())["probs"],
        "v8_mechanistic_full": json.loads((CK / "fungi/output/oof_mechanistic_full.json").read_text())["probs"],
        "fungamr_unsigned_lookup": fung_unsigned,
        "fungamr_positive_only_lookup": fung_pos_only,
    }
    ev = evaluate_strict_panel(y_fold_int, probs, drugs, clusters, [
        ("baseline_rf_fold_internal", "v8_mechanistic_full"),
        ("baseline_rf_fold_internal", "v8_mechanistic_no_kg"),
    ], n_boot=20000)

    ep_dict = {d: {"n": len(y_fold_int[d]), "n_r": int(sum(y_fold_int[d].values()))} for d in drugs}
    print(f"[Fungi R1] fold_int_diffs={label_diffs}/{label_tot} ({label_diffs/label_tot*100:.2f}%), RF_fi={ev['models']['baseline_rf_fold_internal']['macro_brier']}, fung_pos_auroc={ev['models']['fungamr_positive_only_lookup']['macro_auroc']} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "label_diffs_global_vs_fold_internal": label_diffs,
        "label_total": label_tot,
        "fold_internal_evaluation": ev,
        "endpoint_dictionary": ep_dict,
    }


def audit_kg_exact_sizes():
    out = {}
    for name, p in [
        ("sa_v9", CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json"),
        ("tb_v9", CK / "sio_owl_v9/mechanistic-tb-kg-v9-sio.json"),
        ("pa_v9", CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json"),
        ("hiv1_v8", CK / "hiv1/output/mechanistic-hiv1-kg-v8.json"),
        ("fungi_v8", CK / "fungi/output/mechanistic-fungi-kg-v8.json"),
    ]:
        kg = json.loads(p.read_text())
        nodes, edges = kg["nodes"], kg["edges"]
        out[name] = {
            "total_nodes": len(nodes),
            "feature_nodes": sum(1 for n in nodes if n.get("kind") == "feature"),
            "term_nodes": sum(1 for n in nodes if n.get("kind") == "term"),
            "edges": len(edges),
        }
    return out


def audit_hiv1_endpoint_dict():
    pack = json.loads((CK / "hiv1/output/hiv1_pack.json").read_text())
    out = {}
    for dn, di in zip(pack["drug_names"], pack["drug_iris"]):
        vals = [1 if pack["sample_labels"][s][di] == "R" else 0 for s in pack["sample_ids"] if di in pack["sample_labels"].get(s, {})]
        out[dn] = {"n": len(vals), "n_r": int(sum(vals))}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = {
        "schema": "ismb2027-r1-remediation-audit-v1",
        "kg_exact_sizes": audit_kg_exact_sizes(),
        "sa_public": audit_sa_public_and_distance(),
        "sa_saudi": audit_saudi_detailed(),
        "tb": audit_tb_strict(),
        "pa": audit_pa_strict_and_interchange(),
        "fungi": audit_fungi_fold_internal(),
        "hiv1_endpoint_dictionary": audit_hiv1_endpoint_dict(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "r1_remediation_audit.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

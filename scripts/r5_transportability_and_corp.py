"""Round 5 (R5.6, R5.11, R5.12): Cross-Study Transportability Matrix, CORP/PAV Exact
Calibration-Discrimination Decomposition, Label-Source Sensitivity, and Multi-Threshold
Clinical Evaluation with Shared-Cluster Resampling.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
from sklearn.isotonic import IsotonicRegression


def corp_brier_decompose(y: np.ndarray, p: np.ndarray) -> dict:
    """Exact CORP/PAV isotonic Brier decomposition (Dimitriadis, Gneiting & Jordan 2021, PNAS).

    Satisfies the exact algebraic identity:
        BS = UNC + MCB - DSC,   with MCB >= 0, DSC >= 0, |BS - (UNC + MCB - DSC)| < 1e-12.
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"bs": float("nan"), "unc": float("nan"), "mcb": float("nan"), "dsc": float("nan"), "identity_err": 0.0}
    ybar = float(np.mean(y))
    unc = ybar * (1.0 - ybar)
    bs = float(np.mean((p - y) ** 2))
    # Constant predictions have exact single-bin PAV equal to ybar
    if np.all(p == p[0]):
        p_hat = np.full(n, ybar, dtype=np.float64)
    else:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        p_hat = iso.fit_transform(p, y).astype(np.float64)
    res_mse = float(np.mean((p_hat - y) ** 2))
    # Exact CORP definition (Dimitriadis, Gneiting & Jordan 2021, PNAS Eq. 2-5):
    #   MCB = S(p, y) - S(p_hat, y) >= 0  (excess score removed by optimal isotonic recalibration)
    #   DSC = UNC - S(p_hat, y) >= 0      (score reduction over marginal prevalence)
    # Satisfies BS = UNC + MCB - DSC identically to machine precision!
    mcb = max(0.0, bs - res_mse)
    dsc = max(0.0, unc - res_mse)
    id_err = abs(bs - (unc + mcb - dsc))
    if id_err > 1e-12:
        raise AssertionError(f"CORP identity violation: |{bs} - ({unc} + {mcb} - {dsc})| = {id_err}")
    return {"bs": bs, "unc": unc, "mcb": mcb, "dsc": dsc, "identity_err": id_err}


def corp_panel_contrast(
    y_by_drug: dict,
    p1_by_drug: dict,
    p2_by_drug: dict,
    drugs: list[str],
    cluster_of: dict,
    n_boot_corp: int = 2000,
    seed: int = 20261228,
) -> dict:
    """Macro-averaged exact CORP/PAV decomposition of paired Brier difference across drugs,
    plus cluster-bootstrap 95% CIs for (Delta BS, Delta MCB, Delta DSC).
    """
    per_drug = {}
    for d in drugs:
        sids = sorted(y_by_drug[d].keys())
        yv = np.array([y_by_drug[d][s] for s in sids], dtype=np.float64)
        p1 = np.array([p1_by_drug[d][s] for s in sids], dtype=np.float64)
        p2 = np.array([p2_by_drug[d][s] for s in sids], dtype=np.float64)
        c1 = corp_brier_decompose(yv, p1)
        c2 = corp_brier_decompose(yv, p2)
        per_drug[d] = {
            "n": len(sids),
            "bs_1": c1["bs"], "bs_2": c2["bs"], "delta_bs": c1["bs"] - c2["bs"],
            "mcb_1": c1["mcb"], "mcb_2": c2["mcb"], "delta_mcb": c1["mcb"] - c2["mcb"],
            "dsc_1": c1["dsc"], "dsc_2": c2["dsc"], "delta_dsc": c1["dsc"] - c2["dsc"],
            "unc": c1["unc"],
            "max_identity_err": max(c1["identity_err"], c2["identity_err"]),
        }

    obs_dbs = float(np.mean([per_drug[d]["delta_bs"] for d in drugs]))
    obs_dmcb = float(np.mean([per_drug[d]["delta_mcb"] for d in drugs]))
    obs_ddsc = float(np.mean([per_drug[d]["delta_dsc"] for d in drugs]))
    obs_mcb1 = float(np.mean([per_drug[d]["mcb_1"] for d in drugs]))
    obs_mcb2 = float(np.mean([per_drug[d]["mcb_2"] for d in drugs]))
    obs_dsc1 = float(np.mean([per_drug[d]["dsc_1"] for d in drugs]))
    obs_dsc2 = float(np.mean([per_drug[d]["dsc_2"] for d in drugs]))

    # Cluster-bootstrap CORP/PAV decomposition (resampling clusters with exact sample weights!)
    all_cl = sorted({str(cluster_of[s]) for d in drugs for s in y_by_drug[d]})
    cl_to_i = {c: i for i, c in enumerate(all_cl)}
    n_cl = len(all_cl)
    drug_arrays = []
    for d in drugs:
        sids = sorted(y_by_drug[d].keys())
        yv = np.array([y_by_drug[d][s] for s in sids], dtype=np.float64)
        p1 = np.array([p1_by_drug[d][s] for s in sids], dtype=np.float64)
        p2 = np.array([p2_by_drug[d][s] for s in sids], dtype=np.float64)
        ci = np.array([cl_to_i[str(cluster_of[s])] for s in sids], dtype=np.int64)
        drug_arrays.append((yv, p1, p2, ci))

    rng = np.random.default_rng(seed)
    b_dbs = np.empty(n_boot_corp, dtype=np.float64)
    b_dmcb = np.empty(n_boot_corp, dtype=np.float64)
    b_ddsc = np.empty(n_boot_corp, dtype=np.float64)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    for b in range(n_boot_corp):
        cw = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl)).astype(np.float64)
        dbs_l, dmcb_l, ddsc_l = [], [], []
        for yv, p1, p2, ci in drug_arrays:
            sw = cw[ci]
            tot_w = float(sw.sum())
            if tot_w <= 0:
                continue
            pos_mask = sw > 0
            ym, swm = yv[pos_mask], sw[pos_mask]
            p1m, p2m = p1[pos_mask], p2[pos_mask]
            ybar = float(np.sum(swm * ym) / tot_w)
            unc = ybar * (1.0 - ybar)
            bs1 = float(np.sum(swm * (p1m - ym) ** 2) / tot_w)
            bs2 = float(np.sum(swm * (p2m - ym) ** 2) / tot_w)
            ph1 = np.full(len(ym), ybar) if np.all(p1m == p1m[0]) else iso.fit_transform(p1m, ym, sample_weight=swm)
            ph2 = np.full(len(ym), ybar) if np.all(p2m == p2m[0]) else iso.fit_transform(p2m, ym, sample_weight=swm)
            rc1 = float(np.sum(swm * (ph1 - ym) ** 2) / tot_w)
            rc2 = float(np.sum(swm * (ph2 - ym) ** 2) / tot_w)
            mcb1 = max(0.0, bs1 - rc1)
            mcb2 = max(0.0, bs2 - rc2)
            dsc1 = max(0.0, unc - rc1)
            dsc2 = max(0.0, unc - rc2)
            dbs_l.append(bs1 - bs2)
            dmcb_l.append(mcb1 - mcb2)
            ddsc_l.append(dsc1 - dsc2)
        b_dbs[b] = float(np.mean(dbs_l))
        b_dmcb[b] = float(np.mean(dmcb_l))
        b_ddsc[b] = float(np.mean(ddsc_l))

    return {
        "n_drugs": len(drugs),
        "n_clusters": n_cl,
        "n_boot_corp": n_boot_corp,
        "delta_bs": obs_dbs,
        "delta_bs_ci95": [float(np.percentile(b_dbs, 2.5)), float(np.percentile(b_dbs, 97.5))],
        "mcb_1": obs_mcb1,
        "mcb_2": obs_mcb2,
        "delta_mcb": obs_dmcb,
        "delta_mcb_ci95": [float(np.percentile(b_dmcb, 2.5)), float(np.percentile(b_dmcb, 97.5))],
        "dsc_1": obs_dsc1,
        "dsc_2": obs_dsc2,
        "delta_dsc": obs_ddsc,
        "delta_dsc_ci95": [float(np.percentile(b_ddsc, 2.5)), float(np.percentile(b_ddsc, 97.5))],
        "identity_check_diff": abs(obs_dbs - (obs_dmcb - obs_ddsc)),
        "per_drug": per_drug,
    }


def heldout_grouped_cv_isotonic_contrast(
    y_by_drug: dict,
    p1_by_drug: dict,
    p2_by_drug: dict,
    drugs: list[str],
    cluster_of: dict,
    n_folds: int = 5,
    seed: int = 20261228,
) -> dict:
    """R9.12: Out-of-fold 5-fold grouped-by-cluster isotonic recalibration sensitivity.

    Fits monotone PAV isotonic regression per drug strictly on training clusters (4/5 folds)
    and evaluates clipped out-of-range recalibrated Brier on held-out clusters (1/5 fold).
    Distinct from the exact in-sample CORP algebraic identity (`BS = UNC + MCB - DSC`).
    """
    all_cl = sorted({str(cluster_of[s]) for d in drugs for s in y_by_drug[d]})
    # Deterministic cluster-balanced fold assignment (round-robin on size-sorted clusters)
    cl_size = defaultdict(int)
    for d in drugs:
        for s in y_by_drug[d]:
            cl_size[str(cluster_of[s])] += 1
    cl_sorted = sorted(all_cl, key=lambda c: (-cl_size[c], c))
    cl_fold = {c: i % n_folds for i, c in enumerate(cl_sorted)}

    per_drug = {}
    for d in drugs:
        sids = sorted(y_by_drug[d].keys())
        yv = np.array([y_by_drug[d][s] for s in sids], dtype=np.float64)
        p1 = np.array([p1_by_drug[d][s] for s in sids], dtype=np.float64)
        p2 = np.array([p2_by_drug[d][s] for s in sids], dtype=np.float64)
        folds = np.array([cl_fold[str(cluster_of[s])] for s in sids], dtype=np.int64)
        oof1 = np.empty_like(p1)
        oof2 = np.empty_like(p2)
        for fk in range(n_folds):
            va = folds == fk
            tr = ~va
            if not np.any(va):
                continue
            if not np.any(tr):
                oof1[va] = float(np.mean(yv))
                oof2[va] = float(np.mean(yv))
                continue
            for arr, out_arr in ((p1, oof1), (p2, oof2)):
                if np.all(arr[tr] == arr[tr][0]):
                    out_arr[va] = float(np.mean(yv[tr]))
                else:
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    iso.fit(arr[tr], yv[tr])
                    out_arr[va] = iso.predict(arr[va])
        bs1_ho = float(np.mean((oof1 - yv) ** 2))
        bs2_ho = float(np.mean((oof2 - yv) ** 2))
        per_drug[d] = {
            "n": len(sids),
            "heldout_iso_bs_1": bs1_ho,
            "heldout_iso_bs_2": bs2_ho,
            "heldout_iso_delta": bs1_ho - bs2_ho,
        }
    return {
        "n_drugs": len(drugs),
        "n_folds": n_folds,
        "n_clusters": len(all_cl),
        "heldout_iso_bs_1": float(np.mean([per_drug[d]["heldout_iso_bs_1"] for d in drugs])),
        "heldout_iso_bs_2": float(np.mean([per_drug[d]["heldout_iso_bs_2"] for d in drugs])),
        "heldout_iso_delta": float(np.mean([per_drug[d]["heldout_iso_delta"] for d in drugs])),
        "per_drug": per_drug,
    }


def compute_external_transportability_matrix(
    bl: dict,
    reconciliation: dict | None = None,
    n_boot: int = 20000,
    n_boot_corp: int = 2000,
    seed: int = 20261228,
) -> dict:
    """R5.11 Highest-Impact Extension + R5.6 Label-Source Sensitivity + R5.12 Multi-Threshold Clinical Eval.

    1. Crosses endpoint sets (Native 13 clean drugs vs Identical 4 shared drugs across all 5 studies)
       with weightings (Pooled, Equal-5-study, Equal-4-multi-cluster-study).
    2. Uses 20,000 shared-cluster bootstrap draws over ALL 47 Mash clusters simultaneously,
       respecting the 19/47 clusters (1,196/1,312 genomes) spanning multiple studies.
    3. Decomposes every contrast into exact CORP/PAV calibration (Delta MCB) and discrimination (Delta DSC).
    4. Runs R5.6 direct-binary-only & no-TMP/SMX-proxy paired sensitivities.
    5. Runs R5.12 clinical evaluation at thresholds 0.3, 0.5, 0.7 with exact FN/FP, paired CIs,
       missing-positive draw frequencies, and 12-drug sensitivity excluding single-positive tobramycin.
    """
    site_of = bl["site_of"]
    clusters = bl["clusters"]
    sites = sorted(bl["sites"])
    drugs_clean = list(bl["drugs_clean"])
    y_clean = {d: {g: float(v) for g, v in bl["labels"][d].items()} for d in drugs_clean}

    # Audit shared clusters across studies
    cl_to_sites = defaultdict(set)
    for g, cl in clusters.items():
        cl_to_sites[str(cl)].add(site_of[g])
    spanning_clusters = sorted(cl for cl, ss in cl_to_sites.items() if len(ss) > 1)
    n_genomes_in_spanning = sum(1 for g, cl in clusters.items() if str(cl) in spanning_clusters)

    # Identify the 4 drugs observed in ALL 5 studies
    site_drugs = {
        st: sorted(d for d in drugs_clean if any(site_of[g] == st for g in y_clean[d]))
        for st in sites
    }
    shared_4d = sorted(set.intersection(*(set(v) for v in site_drugs.values())))
    site_n_clusters = {st: len({str(clusters[g]) for g, s in site_of.items() if s == st}) for st in sites}
    multi_cluster_sites = sorted(st for st in sites if site_n_clusters[st] >= 2)

    all_cl = sorted({str(cl) for cl in clusters.values()})
    cl_to_i = {c: i for i, c in enumerate(all_cl)}
    n_cl = len(all_cl)

    contrast_pairs = [
        ("circ_vs_graph", "v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("circ_vs_nokg", "v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
        ("circ_vs_card", "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("circ_vs_amrf", "v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ("graph_vs_nokg", "v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal"),
        ("graph_vs_card", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered"),
    ]
    if "v9_sio_do_shuffled_cal" in bl["probs"]:
        contrast_pairs.extend([
            ("circ_vs_shuf", "v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
            ("graph_vs_shuf", "v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
            ("shuf_vs_nokg", "v9_sio_do_shuffled_cal", "v8_mechanistic_no_kg_cal"),
            ("shuf_vs_card", "v9_sio_do_shuffled_cal", "card_rgi_6_0_8_filtered"),
        ])
    if "v8_no_kg_symnorm_cal" in bl["probs"]:
        contrast_pairs.extend([
            ("circ_vs_nokg_sym", "v9_sio_do_full_cal", "v8_no_kg_symnorm_cal"),
            ("graph_vs_nokg_sym", "v9_sio_kg_only_full_cal", "v8_no_kg_symnorm_cal"),
            ("shuf_vs_nokg_sym", "v9_sio_do_shuffled_cal", "v8_no_kg_symnorm_cal"),
            ("nokg_sym_vs_nokg_raw", "v8_no_kg_symnorm_cal", "v8_mechanistic_no_kg_cal"),
        ])
    if "v8_no_kg_symnorm_nodrop_cal" in bl["probs"]:
        contrast_pairs.extend([
            ("circ_vs_nokg_sym_nd", "v9_sio_do_full_cal", "v8_no_kg_symnorm_nodrop_cal"),
            ("graph_vs_nokg_sym_nd", "v9_sio_kg_only_full_cal", "v8_no_kg_symnorm_nodrop_cal"),
            ("shuf_vs_nokg_sym_nd", "v9_sio_do_shuffled_cal", "v8_no_kg_symnorm_nodrop_cal"),
        ])
    # R9.1: Architecture-matched circuit-free shuffled controls (5 seeds, ±curated) & R9.2 audited SIO sensitivity
    for s_idx in range(5):
        sk = f"v9_sio_kg_only_shuffled_s{s_idx}_cal"
        if sk in bl["probs"]:
            contrast_pairs.append((f"graph_vs_kgshuf_s{s_idx}", "v9_sio_kg_only_full_cal", sk))
        sk_nc = f"v9_sio_kg_only_no_curated_shuffled_s{s_idx}_cal"
        if sk_nc in bl["probs"] and "v9_sio_kg_only_no_curated_cal" in bl["probs"]:
            contrast_pairs.append((f"graph_nc_vs_kgshuf_nc_s{s_idx}", "v9_sio_kg_only_no_curated_cal", sk_nc))
    if "v9_sio_kg_only_no_curated_cal" in bl["probs"]:
        contrast_pairs.append(("graph_vs_graph_nc", "v9_sio_kg_only_full_cal", "v9_sio_kg_only_no_curated_cal"))
        if "v8_no_kg_symnorm_cal" in bl["probs"]:
            contrast_pairs.append(("graph_nc_vs_nokg_sym", "v9_sio_kg_only_no_curated_cal", "v8_no_kg_symnorm_cal"))
    if "v9_sio_kg_only_audited_sio_cal" in bl["probs"]:
        contrast_pairs.append(("graph_audited_vs_graph", "v9_sio_kg_only_audited_sio_cal", "v9_sio_kg_only_full_cal"))
    # R9.13: Independent non-KG learned tabular comparators on external S. aureus
    for tab_k, tab_tag in (
        ("baseline_lr_sym_cal", "lr_sym"),
        ("baseline_rf_sym_cal", "rf_sym"),
        ("baseline_hgb_sym_cal", "hgb_sym"),
    ):
        if tab_k in bl["probs"]:
            contrast_pairs.extend([
                (f"circ_vs_{tab_tag}", "v9_sio_do_full_cal", tab_k),
                (f"graph_vs_{tab_tag}", "v9_sio_kg_only_full_cal", tab_k),
            ])

    # Shared cluster bootstrap weight matrix (n_boot x n_cl) used identically across ALL cells!
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot).astype(np.float64)

    def _eval_weighted_cell(y_map: dict, dlist: list[str], mode: str, site_subset: list[str]) -> dict:
        """mode in {'pooled', 'equal_study'} using exact shared-cluster bootstrap W."""
        out_c = {}
        for cname, m1, m2 in contrast_pairs:
            p1, p2 = bl["probs"][m1], bl["probs"][m2]
            if mode == "pooled":
                n_d = len(dlist)
                se1 = np.zeros((n_d, n_cl), dtype=np.float64)
                se2 = np.zeros((n_d, n_cl), dtype=np.float64)
                cnt = np.zeros((n_d, n_cl), dtype=np.float64)
                for di, d in enumerate(dlist):
                    for g, yv in y_map[d].items():
                        if site_of[g] not in site_subset:
                            continue
                        ci = cl_to_i[str(clusters[g])]
                        se1[di, ci] += (p1[d][g] - yv) ** 2
                        se2[di, ci] += (p2[d][g] - yv) ** 2
                        cnt[di, ci] += 1.0
                d_cnt = cnt.sum(axis=1)
                obs_b1 = float(np.mean(se1.sum(axis=1) / d_cnt))
                obs_b2 = float(np.mean(se2.sum(axis=1) / d_cnt))
                obs_diff = obs_b1 - obs_b2
                # Bootstrap
                b_cnt = W @ cnt.T  # (n_boot, n_d)
                b_se1 = W @ se1.T
                b_se2 = W @ se2.T
                valid = b_cnt > 0
                b_diff_d = np.where(valid, (b_se1 - b_se2) / np.where(valid, b_cnt, 1.0), 0.0)
                n_vd = valid.sum(axis=1)
                draws = b_diff_d.sum(axis=1) / np.maximum(n_vd, 1)
                out_c[cname] = {
                    "brier_1": obs_b1,
                    "brier_2": obs_b2,
                    "obs_diff": obs_diff,
                    "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                    "boot_se": float(np.std(draws, ddof=1)),
                    "draws_missing_any_unit": int(np.sum(n_vd < n_d)),
                }
            else:
                # Equal-study weighting across site_subset, with SHARED-CLUSTER bootstrap W!
                site_obs_diffs = []
                site_b_diffs = []
                site_b_valid = []
                for st in site_subset:
                    sdrugs = [d for d in dlist if any(site_of[g] == st for g in y_map[d])]
                    n_sd = len(sdrugs)
                    se1 = np.zeros((n_sd, n_cl), dtype=np.float64)
                    se2 = np.zeros((n_sd, n_cl), dtype=np.float64)
                    cnt = np.zeros((n_sd, n_cl), dtype=np.float64)
                    for di, d in enumerate(sdrugs):
                        for g, yv in y_map[d].items():
                            if site_of[g] != st:
                                continue
                            ci = cl_to_i[str(clusters[g])]
                            se1[di, ci] += (p1[d][g] - yv) ** 2
                            se2[di, ci] += (p2[d][g] - yv) ** 2
                            cnt[di, ci] += 1.0
                    d_cnt = cnt.sum(axis=1)
                    site_obs_diffs.append(float(np.mean((se1.sum(axis=1) - se2.sum(axis=1)) / d_cnt)))
                    b_cnt = W @ cnt.T
                    b_diff_num = W @ (se1 - se2).T
                    v_d = b_cnt > 0
                    n_vd = v_d.sum(axis=1)
                    s_has = n_vd > 0
                    s_diff = np.where(
                        s_has,
                        np.where(v_d, b_diff_num / np.where(v_d, b_cnt, 1.0), 0.0).sum(axis=1) / np.maximum(n_vd, 1),
                        0.0,
                    )
                    site_b_diffs.append(s_diff)
                    site_b_valid.append(s_has)
                S_diff = np.stack(site_b_diffs, axis=1)  # (n_boot, n_sites)
                S_val = np.stack(site_b_valid, axis=1)
                n_vs = S_val.sum(axis=1)
                draws = S_diff.sum(axis=1) / np.maximum(n_vs, 1)
                all_present_mask = n_vs == len(site_subset)
                draws_all_present = draws[all_present_mask]
                out_c[cname] = {
                    "obs_diff": float(np.mean(site_obs_diffs)),
                    "per_site_obs_diffs": {st: float(v) for st, v in zip(site_subset, site_obs_diffs)},
                    "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                    "boot_se": float(np.std(draws, ddof=1)),
                    "draws_missing_any_site": int(np.sum(n_vs < len(site_subset))),
                    "n_complete_draws": int(np.sum(all_present_mask)),
                    "ci95_all_studies_present": (
                        [float(np.percentile(draws_all_present, 2.5)), float(np.percentile(draws_all_present, 97.5))]
                        if len(draws_all_present) >= 100
                        else None
                    ),
                    "n_sites_negative": int(sum(1 for v in site_obs_diffs if v < 0)),
                }
        return out_c

    y_shared4 = {d: y_clean[d] for d in shared_4d}
    n_scored_shared4 = len({g for d in shared_4d for g in y_shared4[d]})
    n_scored_native13 = len({g for d in drugs_clean for g in y_clean[d]})
    n_scored_mc13 = len({g for d in drugs_clean for g in y_clean[d] if site_of[g] in multi_cluster_sites})
    n_scored_mc4 = len({g for d in shared_4d for g in y_shared4[d] if site_of[g] in multi_cluster_sites})
    n_cl_native13 = len({str(clusters[g]) for d in drugs_clean for g in y_clean[d]})
    n_cl_shared4 = len({str(clusters[g]) for d in shared_4d for g in y_shared4[d]})
    n_cl_mc13 = len({str(clusters[g]) for d in drugs_clean for g in y_clean[d] if site_of[g] in multi_cluster_sites})
    n_cl_mc4 = len({str(clusters[g]) for d in shared_4d for g in y_shared4[d] if site_of[g] in multi_cluster_sites})

    matrix = {
        "native_13d": {
            "drugs": drugs_clean,
            "n_scored_genomes": n_scored_native13,
            "n_clusters": n_cl_native13,
            "n_scored_genomes_multicluster": n_scored_mc13,
            "n_clusters_multicluster": n_cl_mc13,
            "n_obs": int(sum(len(y_clean[d]) for d in drugs_clean)),
            "pooled": _eval_weighted_cell(y_clean, drugs_clean, "pooled", sites),
            "equal_5_study": _eval_weighted_cell(y_clean, drugs_clean, "equal_study", sites),
            "equal_4_multicluster": _eval_weighted_cell(y_clean, drugs_clean, "equal_study", multi_cluster_sites),
        },
        "shared_4d": {
            "drugs": shared_4d,
            "n_scored_genomes": n_scored_shared4,
            "n_clusters": n_cl_shared4,
            "n_scored_genomes_multicluster": n_scored_mc4,
            "n_clusters_multicluster": n_cl_mc4,
            "n_obs": int(sum(len(y_shared4[d]) for d in shared_4d)),
            "pooled": _eval_weighted_cell(y_shared4, shared_4d, "pooled", sites),
            "equal_5_study": _eval_weighted_cell(y_shared4, shared_4d, "equal_study", sites),
            "equal_4_multicluster": _eval_weighted_cell(y_shared4, shared_4d, "equal_study", multi_cluster_sites),
        },
    }

    # Exact CORP/PAV calibration-discrimination decomposition on BOTH Native 13D and Shared 4D!
    corp_external = {"native_13d_pooled": {}, "shared_4d_pooled": {}}
    corp_core_names = {
        "circ_vs_graph", "circ_vs_nokg", "circ_vs_nokg_sym", "circ_vs_card",
        "graph_vs_nokg", "graph_vs_nokg_sym", "graph_vs_card", "graph_vs_shuf",
        "graph_vs_kgshuf_s0", "graph_vs_lr_sym", "graph_vs_hgb_sym",
    }
    for cname, m1, m2 in contrast_pairs:
        if cname not in corp_core_names:
            continue
        corp_external["native_13d_pooled"][cname] = corp_panel_contrast(
            y_clean, bl["probs"][m1], bl["probs"][m2], drugs_clean, clusters, n_boot_corp=n_boot_corp, seed=seed
        )
        corp_external["shared_4d_pooled"][cname] = corp_panel_contrast(
            y_shared4, bl["probs"][m1], bl["probs"][m2], shared_4d, clusters, n_boot_corp=n_boot_corp, seed=seed
        )

    # R5.6 Paired Label-Source Sensitivities (Direct-Binary Only, Excl TMP/SMX Proxy, Both!)
    label_source_sens = {}
    if reconciliation is not None:
        eucast_gids_by_d = {
            d: set(gs) for d, gs in reconciliation["eucast_mic_audit"]["per_drug_eucast_derived_gids"].items()
        }
        tmp_proxy_gids = set(reconciliation["trimethoprim_proxy_audit"]["tmp_smx_proxy_gids"])

        y_direct = {
            d: {g: v for g, v in y_clean[d].items() if g not in eucast_gids_by_d.get(d, set())}
            for d in drugs_clean
        }
        d_direct = [d for d in drugs_clean if len(y_direct[d]) > 0]
        y_notmp = {d: y_clean[d] for d in drugs_clean if d != "trimethoprim"}
        d_notmp = [d for d in drugs_clean if d != "trimethoprim"]
        y_direct_notmp = {d: y_direct[d] for d in d_direct if d != "trimethoprim"}
        d_direct_notmp = [d for d in d_direct if d != "trimethoprim"]

        for sname, ym, dl in (
            ("direct_binary_only", y_direct, d_direct),
            ("excl_tmp_smx_proxy", y_notmp, d_notmp),
            ("direct_binary_excl_tmp_smx", y_direct_notmp, d_direct_notmp),
        ):
            label_source_sens[sname] = {
                "n_drugs": len(dl),
                "drugs": dl,
                "n_scored_genomes": len({g for d in dl for g in ym[d]}),
                "n_obs": int(sum(len(ym[d]) for d in dl)),
                "pooled": _eval_weighted_cell(ym, dl, "pooled", sites),
            }

    # R5.12 Complete Multi-Threshold (0.3, 0.5, 0.7) & Sparse-Endpoint (excl. tobramycin, 1 pos) Clinical Eval!
    drugs_12_notob = [d for d in drugs_clean if d != "tobramycin"]
    y_12_notob = {d: y_clean[d] for d in drugs_12_notob}

    def _multi_threshold_block(ym: dict, dl: list[str]) -> dict:
        n_d = len(dl)
        block = {
            "n_drugs": n_d,
            "n_pos": int(sum(1 for d in dl for v in ym[d].values() if v >= 0.5)),
            "n_neg": int(sum(1 for d in dl for v in ym[d].values() if v < 0.5)),
            "per_drug_pos_neg": {
                d: {
                    "n": len(ym[d]),
                    "n_pos": int(sum(1 for v in ym[d].values() if v >= 0.5)),
                    "n_neg": int(sum(1 for v in ym[d].values() if v < 0.5)),
                }
                for d in dl
            },
            "thresholds": {},
        }
        models_eval = ["v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered", "amrfinder_4_2_7_raw_rules"]
        for thr in (0.3, 0.5, 0.7):
            tkey = f"{thr:.1f}"
            m_out = {}
            b_macro_sens, b_macro_spec = {}, {}
            b_micro_sens, b_micro_spec = {}, {}
            for mk in models_eval:
                pm = bl["probs"][mk]
                tp_m = np.zeros((n_d, n_cl), dtype=np.float64)
                pos_m = np.zeros((n_d, n_cl), dtype=np.float64)
                tn_m = np.zeros((n_d, n_cl), dtype=np.float64)
                neg_m = np.zeros((n_d, n_cl), dtype=np.float64)
                for di, d in enumerate(dl):
                    for g, yv in ym[d].items():
                        ci = cl_to_i[str(clusters[g])]
                        pr = pm[d][g]
                        if yv >= 0.5:
                            pos_m[di, ci] += 1.0
                            if pr >= thr:
                                tp_m[di, ci] += 1.0
                        else:
                            neg_m[di, ci] += 1.0
                            if pr < thr:
                                tn_m[di, ci] += 1.0
                d_tp, d_pos = tp_m.sum(axis=1), pos_m.sum(axis=1)
                d_tn, d_neg = tn_m.sum(axis=1), neg_m.sum(axis=1)
                tot_tp, tot_pos = int(d_tp.sum()), int(d_pos.sum())
                tot_tn, tot_neg = int(d_tn.sum()), int(d_neg.sum())
                obs_macro_sens = float(np.mean(d_tp / d_pos))
                obs_macro_spec = float(np.mean(d_tn / d_neg))
                obs_micro_sens = float(tot_tp / tot_pos)
                obs_micro_spec = float(tot_tn / tot_neg)

                # Bootstrap using shared W
                btp, bpos = W @ tp_m.T, W @ pos_m.T
                btn, bneg = W @ tn_m.T, W @ neg_m.T
                vp, vn = bpos > 0, bneg > 0
                nvp, nvn = vp.sum(axis=1), vn.sum(axis=1)
                bm_sens = np.where(vp, btp / np.where(vp, bpos, 1.0), 0.0).sum(axis=1) / np.maximum(nvp, 1)
                bm_spec = np.where(vn, btn / np.where(vn, bneg, 1.0), 0.0).sum(axis=1) / np.maximum(nvn, 1)
                bmi_sens = btp.sum(axis=1) / np.maximum(bpos.sum(axis=1), 1.0)
                bmi_spec = btn.sum(axis=1) / np.maximum(bneg.sum(axis=1), 1.0)
                b_macro_sens[mk], b_macro_spec[mk] = bm_sens, bm_spec
                b_micro_sens[mk], b_micro_spec[mk] = bmi_sens, bmi_spec

                m_out[mk] = {
                    "tp": tot_tp, "fn": tot_pos - tot_tp, "n_pos": tot_pos,
                    "tn": tot_tn, "fp": tot_neg - tot_tn, "n_neg": tot_neg,
                    "macro_sens": obs_macro_sens,
                    "macro_sens_ci95": [float(np.percentile(bm_sens, 2.5)), float(np.percentile(bm_sens, 97.5))],
                    "macro_spec": obs_macro_spec,
                    "macro_spec_ci95": [float(np.percentile(bm_spec, 2.5)), float(np.percentile(bm_spec, 97.5))],
                    "micro_sens": obs_micro_sens,
                    "micro_sens_ci95": [float(np.percentile(bmi_sens, 2.5)), float(np.percentile(bmi_sens, 97.5))],
                    "micro_spec": obs_micro_spec,
                    "micro_spec_ci95": [float(np.percentile(bmi_spec, 2.5)), float(np.percentile(bmi_spec, 97.5))],
                    "boot_draws_missing_any_pos_drug": int(np.sum(nvp < n_d)),
                    "boot_draws_missing_any_neg_drug": int(np.sum(nvn < n_d)),
                }

            paired_out = {}
            for ptag, m1, m2 in (
                ("circ_minus_graph", "v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                ("circ_minus_card", "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
            ):
                d_ms = b_macro_sens[m1] - b_macro_sens[m2]
                d_mp = b_macro_spec[m1] - b_macro_spec[m2]
                d_is = b_micro_sens[m1] - b_micro_sens[m2]
                d_ip = b_micro_spec[m1] - b_micro_spec[m2]
                paired_out[ptag] = {
                    "macro_sens_diff": m_out[m1]["macro_sens"] - m_out[m2]["macro_sens"],
                    "macro_sens_diff_ci95": [float(np.percentile(d_ms, 2.5)), float(np.percentile(d_ms, 97.5))],
                    "macro_spec_diff": m_out[m1]["macro_spec"] - m_out[m2]["macro_spec"],
                    "macro_spec_diff_ci95": [float(np.percentile(d_mp, 2.5)), float(np.percentile(d_mp, 97.5))],
                    "micro_sens_diff": m_out[m1]["micro_sens"] - m_out[m2]["micro_sens"],
                    "micro_sens_diff_ci95": [float(np.percentile(d_is, 2.5)), float(np.percentile(d_is, 97.5))],
                    "micro_spec_diff": m_out[m1]["micro_spec"] - m_out[m2]["micro_spec"],
                    "micro_spec_diff_ci95": [float(np.percentile(d_ip, 2.5)), float(np.percentile(d_ip, 97.5))],
                    "fn_diff": m_out[m1]["fn"] - m_out[m2]["fn"],
                    "fp_diff": m_out[m1]["fp"] - m_out[m2]["fp"],
                }
            block["thresholds"][tkey] = {"models": m_out, "paired": paired_out}
        return block

    def _multiseed_summary_5(cell_dict: dict, prefix: str, n_seeds: int = 5) -> dict | None:
        rows = [cell_dict[f"{prefix}{i}"] for i in range(n_seeds) if f"{prefix}{i}" in cell_dict]
        if not rows:
            return None
        diffs = [r["obs_diff"] for r in rows]
        b2s = [r["brier_2"] for r in rows if "brier_2" in r]
        return {
            "n_seeds": len(rows),
            "per_seed_diffs": [round(x, 6) for x in diffs],
            "mean_diff": float(np.mean(diffs)),
            "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "min_diff": float(np.min(diffs)),
            "max_diff": float(np.max(diffs)),
            "mean_brier_shuf": float(np.mean(b2s)) if b2s else None,
            "sd_brier_shuf": float(np.std(b2s, ddof=1)) if len(b2s) > 1 else None,
            "min_brier_shuf": float(np.min(b2s)) if b2s else None,
            "max_brier_shuf": float(np.max(b2s)) if b2s else None,
            "ci95_lo_min": float(min(r["ci95"][0] for r in rows)),
            "ci95_hi_max": float(max(r["ci95"][1] for r in rows)),
        }

    multiseed_shuffle_summary_5 = {
        "native_13d_pooled_full": _multiseed_summary_5(matrix["native_13d"]["pooled"], "graph_vs_kgshuf_s"),
        "native_13d_equal5_full": _multiseed_summary_5(matrix["native_13d"]["equal_5_study"], "graph_vs_kgshuf_s"),
        "native_13d_pooled_no_curated": _multiseed_summary_5(matrix["native_13d"]["pooled"], "graph_nc_vs_kgshuf_nc_s"),
        "native_13d_equal5_no_curated": _multiseed_summary_5(matrix["native_13d"]["equal_5_study"], "graph_nc_vs_kgshuf_nc_s"),
        "shared_4d_pooled_full": _multiseed_summary_5(matrix["shared_4d"]["pooled"], "graph_vs_kgshuf_s"),
    }

    return {
        "shared_cluster_audit": {
            "n_total_clusters": n_cl,
            "n_spanning_clusters": len(spanning_clusters),
            "n_genomes_in_spanning_clusters": n_genomes_in_spanning,
            "n_genomes_total": len(clusters),
            "per_site_n_clusters": site_n_clusters,
            "multi_cluster_sites": multi_cluster_sites,
            "per_site_drugs": site_drugs,
            "shared_4_drugs": shared_4d,
        },
        "transportability_matrix": matrix,
        "multiseed_shuffle_summary": multiseed_shuffle_summary_5,
        "corp_decomposition_external": corp_external,
        "label_source_sensitivity": label_source_sens,
        "clinical_multi_threshold_13d": _multi_threshold_block(y_clean, drugs_clean),
        "clinical_multi_threshold_12d_excl_tobramycin": _multi_threshold_block(y_12_notob, drugs_12_notob),
    }


def compute_6study_external_transportability_matrix(
    sa_sau: dict,
    bl: dict,
    joint_cl_data: dict,
    reconciliation: dict | None = None,
    n_boot: int = 20000,
    n_boot_corp: int = 2000,
    seed: int = 20261228,
) -> dict:
    """Round 6 Unified 6-Study External S. aureus Transportability Cohort (n=1,894 QC genomes):
    Combines our KAUST Saudi PRJEB59751 nationwide clinical cohort (n=582, 11 clean routine drugs)
    with the 5 BV-BRC external cohorts (n=1,312, 13 clean drugs) using exact joint single-linkage
    Mash clustering (tau=0.005 -> 49 joint clusters) and zero drug-name conflation
    (cotrimoxazole and trimethoprim kept as distinct endpoints -> 14 native clean drugs;
    shared 4 drugs CLI/ERY/GEN/TET tested directly across all 6 studies).
    """
    site_of = joint_cl_data["site_of"]
    clusters = joint_cl_data["joint_cluster_of"]
    sites = sorted(joint_cl_data["studies"])
    assert len(sites) == 6, f"Expected 6 external studies, got {sites}"

    # Build unified 14-drug clean label map (zero conflation of cotrimoxazole vs trimethoprim)
    sa_clean_drugs = list(sa_sau["drugs_11d"])
    bl_clean_drugs = list(bl["drugs_clean"])
    drugs_14 = sorted(set(sa_clean_drugs) | set(bl_clean_drugs))
    assert len(drugs_14) == 14, f"Expected 14 distinct clean drugs, got {drugs_14}"

    y_clean: dict[str, dict[str, float]] = {d: {} for d in drugs_14}
    for d in sa_clean_drugs:
        for g, v in sa_sau["labels"][d].items():
            y_clean[d][g] = float(v)
    for d in bl_clean_drugs:
        for g, v in bl["labels"][d].items():
            assert g not in y_clean[d], f"Overlap ID {g} on {d}"
            y_clean[d][g] = float(v)

    models_common = [
        "v9_sio_do_full_cal",
        "v9_sio_kg_only_full_cal",
        "v8_mechanistic_no_kg_cal",
        "card_rgi_6_0_8_filtered",
        "amrfinder_4_2_7_raw_rules",
    ]
    for opt_m in (
        "v9_sio_do_shuffled_cal",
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
        if opt_m in sa_sau["probs"] and opt_m in bl["probs"]:
            models_common.append(opt_m)
    probs_6: dict[str, dict[str, dict[str, float]]] = {m: {d: {} for d in drugs_14} for m in models_common}
    for m in models_common:
        for d in sa_clean_drugs:
            for g in sa_sau["labels"][d]:
                probs_6[m][d][g] = float(sa_sau["probs"][m][d][g])
        for d in bl_clean_drugs:
            for g in bl["labels"][d]:
                probs_6[m][d][g] = float(bl["probs"][m][d][g])

    # Audit shared joint clusters across the 6 studies
    cl_to_sites = defaultdict(set)
    for g, cl in clusters.items():
        cl_to_sites[str(cl)].add(site_of[g])
    spanning_clusters = sorted(cl for cl, ss in cl_to_sites.items() if len(ss) > 1)
    n_genomes_in_spanning = sum(1 for g, cl in clusters.items() if str(cl) in spanning_clusters)

    site_drugs = {
        st: sorted(d for d in drugs_14 if any(site_of[g] == st for g in y_clean[d]))
        for st in sites
    }
    shared_4d = sorted(set.intersection(*(set(v) for v in site_drugs.values())))
    site_n_clusters = {st: len({str(clusters[g]) for g, s in site_of.items() if s == st}) for st in sites}
    multi_cluster_sites = sorted(st for st in sites if site_n_clusters[st] >= 2)

    all_cl = sorted({str(cl) for cl in clusters.values()})
    cl_to_i = {c: i for i, c in enumerate(all_cl)}
    n_cl = len(all_cl)

    contrast_pairs = [
        ("circ_vs_graph", "v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("circ_vs_nokg", "v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
        ("circ_vs_card", "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("circ_vs_amrf", "v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ("graph_vs_nokg", "v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal"),
        ("graph_vs_card", "v9_sio_kg_only_full_cal", "card_rgi_6_0_8_filtered"),
    ]
    if "v9_sio_do_shuffled_cal" in probs_6:
        contrast_pairs.extend([
            ("circ_vs_shuf", "v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
            ("graph_vs_shuf", "v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
            ("shuf_vs_nokg", "v9_sio_do_shuffled_cal", "v8_mechanistic_no_kg_cal"),
            ("shuf_vs_card", "v9_sio_do_shuffled_cal", "card_rgi_6_0_8_filtered"),
        ])
    if "v8_no_kg_symnorm_cal" in probs_6:
        contrast_pairs.extend([
            ("circ_vs_nokg_sym", "v9_sio_do_full_cal", "v8_no_kg_symnorm_cal"),
            ("graph_vs_nokg_sym", "v9_sio_kg_only_full_cal", "v8_no_kg_symnorm_cal"),
            ("shuf_vs_nokg_sym", "v9_sio_do_shuffled_cal", "v8_no_kg_symnorm_cal"),
            ("nokg_sym_vs_nokg_raw", "v8_no_kg_symnorm_cal", "v8_mechanistic_no_kg_cal"),
        ])
    if "v8_no_kg_symnorm_nodrop_cal" in probs_6:
        contrast_pairs.extend([
            ("circ_vs_nokg_sym_nd", "v9_sio_do_full_cal", "v8_no_kg_symnorm_nodrop_cal"),
            ("graph_vs_nokg_sym_nd", "v9_sio_kg_only_full_cal", "v8_no_kg_symnorm_nodrop_cal"),
            ("shuf_vs_nokg_sym_nd", "v9_sio_do_shuffled_cal", "v8_no_kg_symnorm_nodrop_cal"),
        ])
    # R9.1: Architecture-matched circuit-free shuffled controls (5 seeds, ±curated) & R9.2 audited SIO sensitivity
    for s_idx in range(5):
        sk = f"v9_sio_kg_only_shuffled_s{s_idx}_cal"
        if sk in probs_6:
            contrast_pairs.append((f"graph_vs_kgshuf_s{s_idx}", "v9_sio_kg_only_full_cal", sk))
        sk_nc = f"v9_sio_kg_only_no_curated_shuffled_s{s_idx}_cal"
        if sk_nc in probs_6 and "v9_sio_kg_only_no_curated_cal" in probs_6:
            contrast_pairs.append((f"graph_nc_vs_kgshuf_nc_s{s_idx}", "v9_sio_kg_only_no_curated_cal", sk_nc))
    if "v9_sio_kg_only_no_curated_cal" in probs_6:
        contrast_pairs.append(("graph_vs_graph_nc", "v9_sio_kg_only_full_cal", "v9_sio_kg_only_no_curated_cal"))
        if "v8_no_kg_symnorm_cal" in probs_6:
            contrast_pairs.append(("graph_nc_vs_nokg_sym", "v9_sio_kg_only_no_curated_cal", "v8_no_kg_symnorm_cal"))
    if "v9_sio_kg_only_audited_sio_cal" in probs_6:
        contrast_pairs.append(("graph_audited_vs_graph", "v9_sio_kg_only_audited_sio_cal", "v9_sio_kg_only_full_cal"))
        contrast_pairs.append(("graph_vs_graph_audited", "v9_sio_kg_only_full_cal", "v9_sio_kg_only_audited_sio_cal"))
    if "v9_sio_do_audited_sio_cal" in probs_6:
        contrast_pairs.append(("circ_audited_vs_circ", "v9_sio_do_audited_sio_cal", "v9_sio_do_full_cal"))
        contrast_pairs.append(("circ_vs_circ_audited", "v9_sio_do_full_cal", "v9_sio_do_audited_sio_cal"))
        if "v9_sio_kg_only_audited_sio_cal" in probs_6:
            contrast_pairs.append(("circ_audited_vs_graph_audited", "v9_sio_do_audited_sio_cal", "v9_sio_kg_only_audited_sio_cal"))
    # R9.13: Independent non-KG learned tabular comparators on pooled 6-study external S. aureus
    for tab_k, tab_tag in (
        ("baseline_lr_sym_cal", "lr_sym"),
        ("baseline_rf_sym_cal", "rf_sym"),
        ("baseline_hgb_sym_cal", "hgb_sym"),
    ):
        if tab_k in probs_6:
            contrast_pairs.extend([
                (f"circ_vs_{tab_tag}", "v9_sio_do_full_cal", tab_k),
                (f"graph_vs_{tab_tag}", "v9_sio_kg_only_full_cal", tab_k),
            ])

    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot).astype(np.float64)

    def _eval_weighted_cell(y_map: dict, dlist: list[str], mode: str, site_subset: list[str]) -> dict:
        out_c = {}
        for cname, m1, m2 in contrast_pairs:
            p1, p2 = probs_6[m1], probs_6[m2]
            if mode == "pooled":
                n_d = len(dlist)
                se1 = np.zeros((n_d, n_cl), dtype=np.float64)
                se2 = np.zeros((n_d, n_cl), dtype=np.float64)
                cnt = np.zeros((n_d, n_cl), dtype=np.float64)
                for di, d in enumerate(dlist):
                    for g, yv in y_map[d].items():
                        if site_of[g] not in site_subset:
                            continue
                        ci = cl_to_i[str(clusters[g])]
                        se1[di, ci] += (p1[d][g] - yv) ** 2
                        se2[di, ci] += (p2[d][g] - yv) ** 2
                        cnt[di, ci] += 1.0
                d_cnt = cnt.sum(axis=1)
                obs_b1 = float(np.mean(se1.sum(axis=1) / d_cnt))
                obs_b2 = float(np.mean(se2.sum(axis=1) / d_cnt))
                obs_diff = obs_b1 - obs_b2
                b_cnt = W @ cnt.T
                b_se1 = W @ se1.T
                b_se2 = W @ se2.T
                valid = b_cnt > 0
                b_diff_d = np.where(valid, (b_se1 - b_se2) / np.where(valid, b_cnt, 1.0), 0.0)
                n_vd = valid.sum(axis=1)
                draws = b_diff_d.sum(axis=1) / np.maximum(n_vd, 1)
                out_c[cname] = {
                    "brier_1": obs_b1,
                    "brier_2": obs_b2,
                    "obs_diff": obs_diff,
                    "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                    "boot_se": float(np.std(draws, ddof=1)),
                    "draws_missing_any_unit": int(np.sum(n_vd < n_d)),
                }
            else:
                site_obs_diffs = []
                site_b_diffs = []
                site_b_valid = []
                for st in site_subset:
                    sdrugs = [d for d in dlist if any(site_of[g] == st for g in y_map[d])]
                    n_sd = len(sdrugs)
                    se1 = np.zeros((n_sd, n_cl), dtype=np.float64)
                    se2 = np.zeros((n_sd, n_cl), dtype=np.float64)
                    cnt = np.zeros((n_sd, n_cl), dtype=np.float64)
                    for di, d in enumerate(sdrugs):
                        for g, yv in y_map[d].items():
                            if site_of[g] != st:
                                continue
                            ci = cl_to_i[str(clusters[g])]
                            se1[di, ci] += (p1[d][g] - yv) ** 2
                            se2[di, ci] += (p2[d][g] - yv) ** 2
                            cnt[di, ci] += 1.0
                    d_cnt = cnt.sum(axis=1)
                    site_obs_diffs.append(float(np.mean((se1.sum(axis=1) - se2.sum(axis=1)) / d_cnt)))
                    b_cnt = W @ cnt.T
                    b_diff_num = W @ (se1 - se2).T
                    v_d = b_cnt > 0
                    n_vd = v_d.sum(axis=1)
                    s_has = n_vd > 0
                    s_diff = np.where(
                        s_has,
                        np.where(v_d, b_diff_num / np.where(v_d, b_cnt, 1.0), 0.0).sum(axis=1) / np.maximum(n_vd, 1),
                        0.0,
                    )
                    site_b_diffs.append(s_diff)
                    site_b_valid.append(s_has)
                S_diff = np.stack(site_b_diffs, axis=1)
                S_val = np.stack(site_b_valid, axis=1)
                n_vs = S_val.sum(axis=1)
                draws = S_diff.sum(axis=1) / np.maximum(n_vs, 1)
                all_present_mask = n_vs == len(site_subset)
                draws_all_present = draws[all_present_mask]
                out_c[cname] = {
                    "obs_diff": float(np.mean(site_obs_diffs)),
                    "per_site_obs_diffs": {st: float(v) for st, v in zip(site_subset, site_obs_diffs)},
                    "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                    "boot_se": float(np.std(draws, ddof=1)),
                    "draws_missing_any_site": int(np.sum(n_vs < len(site_subset))),
                    "n_complete_draws": int(np.sum(all_present_mask)),
                    "ci95_all_studies_present": (
                        [float(np.percentile(draws_all_present, 2.5)), float(np.percentile(draws_all_present, 97.5))]
                        if len(draws_all_present) >= 100
                        else None
                    ),
                    "n_sites_negative": int(sum(1 for v in site_obs_diffs if v < 0)),
                }
        return out_c

    y_shared4 = {d: y_clean[d] for d in shared_4d}
    n_scored_shared4 = len({g for d in shared_4d for g in y_shared4[d]})
    n_scored_native14 = len({g for d in drugs_14 for g in y_clean[d]})
    n_scored_mc14 = len({g for d in drugs_14 for g in y_clean[d] if site_of[g] in multi_cluster_sites})
    n_scored_mc4 = len({g for d in shared_4d for g in y_shared4[d] if site_of[g] in multi_cluster_sites})
    n_cl_mc14 = len({str(clusters[g]) for d in drugs_14 for g in y_clean[d] if site_of[g] in multi_cluster_sites})
    n_cl_mc4 = len({str(clusters[g]) for d in shared_4d for g in y_shared4[d] if site_of[g] in multi_cluster_sites})

    matrix = {
        "native_14d": {
            "drugs": drugs_14,
            "n_scored_genomes": n_scored_native14,
            "n_scored_genomes_multicluster": n_scored_mc14,
            "n_clusters_multicluster": n_cl_mc14,
            "n_obs": int(sum(len(y_clean[d]) for d in drugs_14)),
            "pooled": _eval_weighted_cell(y_clean, drugs_14, "pooled", sites),
            "equal_6_study": _eval_weighted_cell(y_clean, drugs_14, "equal_study", sites),
            "equal_5_multicluster": _eval_weighted_cell(y_clean, drugs_14, "equal_study", multi_cluster_sites),
        },
        "shared_4d": {
            "drugs": shared_4d,
            "n_scored_genomes": n_scored_shared4,
            "n_scored_genomes_multicluster": n_scored_mc4,
            "n_clusters_multicluster": n_cl_mc4,
            "n_obs": int(sum(len(y_shared4[d]) for d in shared_4d)),
            "pooled": _eval_weighted_cell(y_shared4, shared_4d, "pooled", sites),
            "equal_6_study": _eval_weighted_cell(y_shared4, shared_4d, "equal_study", sites),
            "equal_5_multicluster": _eval_weighted_cell(y_shared4, shared_4d, "equal_study", multi_cluster_sites),
        },
    }

    # Exact CORP/PAV calibration-discrimination decomposition + R9.12 held-out grouped-CV isotonic sensitivity
    corp_external = {"native_14d_pooled": {}, "shared_4d_pooled": {}}
    heldout_iso_external = {"native_14d_pooled": {}, "shared_4d_pooled": {}}
    corp_core_names = {
        "circ_vs_graph", "circ_vs_nokg", "circ_vs_nokg_sym", "circ_vs_card",
        "graph_vs_nokg", "graph_vs_nokg_sym", "graph_vs_card", "graph_vs_shuf",
        "graph_vs_kgshuf_s0", "graph_vs_lr_sym", "graph_vs_hgb_sym",
    }
    for cname, m1, m2 in contrast_pairs:
        if cname not in corp_core_names:
            continue
        corp_external["native_14d_pooled"][cname] = corp_panel_contrast(
            y_clean, probs_6[m1], probs_6[m2], drugs_14, clusters, n_boot_corp=n_boot_corp, seed=seed
        )
        corp_external["shared_4d_pooled"][cname] = corp_panel_contrast(
            y_shared4, probs_6[m1], probs_6[m2], shared_4d, clusters, n_boot_corp=n_boot_corp, seed=seed
        )
        heldout_iso_external["native_14d_pooled"][cname] = heldout_grouped_cv_isotonic_contrast(
            y_clean, probs_6[m1], probs_6[m2], drugs_14, clusters, n_folds=5, seed=seed
        )
        heldout_iso_external["shared_4d_pooled"][cname] = heldout_grouped_cv_isotonic_contrast(
            y_shared4, probs_6[m1], probs_6[m2], shared_4d, clusters, n_folds=5, seed=seed
        )

    # R9.1 & R9.10: Multi-seed circuit-free shuffle summaries (mean, SD, range across 5 seeds) +
    # per-drug Graph-minus-Shuffled contributions + exploratory 13-endpoint sensitivity excluding tobramycin!
    drugs_13_notob = [d for d in drugs_14 if d != "tobramycin"]
    y_13_notob = {d: y_clean[d] for d in drugs_13_notob}
    excl_tobramycin_exploratory = {
        "n_drugs": len(drugs_13_notob),
        "drugs": drugs_13_notob,
        "n_obs": int(sum(len(y_13_notob[d]) for d in drugs_13_notob)),
        "pooled": _eval_weighted_cell(y_13_notob, drugs_13_notob, "pooled", sites),
        "equal_6_study": _eval_weighted_cell(y_13_notob, drugs_13_notob, "equal_study", sites),
    }

    def _per_drug_diff_contrib(m1: str, m2: str) -> dict:
        if m1 not in probs_6 or m2 not in probs_6:
            return {}
        per_d = {}
        for d in drugs_14:
            sids = sorted(y_clean[d].keys())
            yv = np.array([y_clean[d][s] for s in sids], dtype=np.float64)
            p1 = np.array([probs_6[m1][d][s] for s in sids], dtype=np.float64)
            p2 = np.array([probs_6[m2][d][s] for s in sids], dtype=np.float64)
            b1, b2 = float(np.mean((p1 - yv) ** 2)), float(np.mean((p2 - yv) ** 2))
            per_d[d] = {
                "n_obs": len(sids),
                "n_studies": len({site_of[s] for s in sids}),
                "brier_1": b1,
                "brier_2": b2,
                "diff": b1 - b2,
            }
        tot_diff = sum(v["diff"] for v in per_d.values())
        for d in per_d:
            per_d[d]["share_of_sum_pct"] = round(100.0 * per_d[d]["diff"] / tot_diff, 2) if abs(tot_diff) > 1e-12 else 0.0
        return {"macro_diff": tot_diff / len(drugs_14), "per_drug": per_d}

    per_drug_contributions = {}
    for tag, m1, m2 in (
        ("graph_vs_shuf_legacy", "v9_sio_kg_only_full_cal", "v9_sio_do_shuffled_cal"),
        ("graph_vs_kgshuf_s0", "v9_sio_kg_only_full_cal", "v9_sio_kg_only_shuffled_s0_cal"),
        ("graph_nc_vs_kgshuf_nc_s0", "v9_sio_kg_only_no_curated_cal", "v9_sio_kg_only_no_curated_shuffled_s0_cal"),
        ("graph_vs_nokg_sym", "v9_sio_kg_only_full_cal", "v8_no_kg_symnorm_cal"),
        ("graph_vs_lr_sym", "v9_sio_kg_only_full_cal", "baseline_lr_sym_cal"),
        ("graph_vs_hgb_sym", "v9_sio_kg_only_full_cal", "baseline_hgb_sym_cal"),
    ):
        if m1 in probs_6 and m2 in probs_6:
            per_drug_contributions[tag] = _per_drug_diff_contrib(m1, m2)

    def _multiseed_summary(cell_dict: dict, prefix: str, n_seeds: int = 5) -> dict | None:
        rows = [cell_dict[f"{prefix}{i}"] for i in range(n_seeds) if f"{prefix}{i}" in cell_dict]
        if not rows:
            return None
        diffs = [r["obs_diff"] for r in rows]
        b2s = [r["brier_2"] for r in rows if "brier_2" in r]
        return {
            "n_seeds": len(rows),
            "per_seed_diffs": [round(x, 6) for x in diffs],
            "mean_diff": float(np.mean(diffs)),
            "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "min_diff": float(np.min(diffs)),
            "max_diff": float(np.max(diffs)),
            "mean_brier_shuf": float(np.mean(b2s)) if b2s else None,
            "sd_brier_shuf": float(np.std(b2s, ddof=1)) if len(b2s) > 1 else None,
            "min_brier_shuf": float(np.min(b2s)) if b2s else None,
            "max_brier_shuf": float(np.max(b2s)) if b2s else None,
            "ci95_lo_min": float(min(r["ci95"][0] for r in rows)),
            "ci95_hi_max": float(max(r["ci95"][1] for r in rows)),
        }

    multiseed_shuffle_summary = {
        "native_14d_pooled_full": _multiseed_summary(matrix["native_14d"]["pooled"], "graph_vs_kgshuf_s"),
        "native_14d_equal6_full": _multiseed_summary(matrix["native_14d"]["equal_6_study"], "graph_vs_kgshuf_s"),
        "native_13d_notob_pooled_full": _multiseed_summary(excl_tobramycin_exploratory["pooled"], "graph_vs_kgshuf_s"),
        "shared_4d_pooled_full": _multiseed_summary(matrix["shared_4d"]["pooled"], "graph_vs_kgshuf_s"),
        "native_14d_pooled_no_curated": _multiseed_summary(matrix["native_14d"]["pooled"], "graph_nc_vs_kgshuf_nc_s"),
        "native_14d_equal6_no_curated": _multiseed_summary(matrix["native_14d"]["equal_6_study"], "graph_nc_vs_kgshuf_nc_s"),
        "native_13d_notob_pooled_no_curated": _multiseed_summary(excl_tobramycin_exploratory["pooled"], "graph_nc_vs_kgshuf_nc_s"),
        "shared_4d_pooled_no_curated": _multiseed_summary(matrix["shared_4d"]["pooled"], "graph_nc_vs_kgshuf_nc_s"),
    }

    # Distant-genome stratum across all 6 external studies (min_mash_to_train >= 0.005)
    min_mash_6 = {}
    for g, v in sa_sau["min_mash_to_train"].items():
        min_mash_6[g] = float(v)
    for g, v in bl["min_mash_to_train"].items():
        min_mash_6[g] = float(v)
    distant_gids = {g for g, v in min_mash_6.items() if v >= 0.005}
    y_dist = {d: {g: v for g, v in y_clean[d].items() if g in distant_gids} for d in drugs_14}
    d_dist = [d for d in drugs_14 if len(y_dist[d]) > 0]
    distant_stratum = {
        "n_distant_qc_genomes": len(distant_gids),
        "n_distant_saudi_prjeb59751": sum(1 for g in distant_gids if site_of[g] == "saudi_kaust_prjeb59751"),
        "n_distant_bvbrc_5study": sum(1 for g in distant_gids if site_of[g] != "saudi_kaust_prjeb59751"),
        "n_drugs": len(d_dist),
        "drugs": d_dist,
        "n_scored_genomes": len({g for d in d_dist for g in y_dist[d]}),
        "n_clusters": len({str(clusters[g]) for d in d_dist for g in y_dist[d]}),
        "n_obs": int(sum(len(y_dist[d]) for d in d_dist)),
        "pooled": _eval_weighted_cell(y_dist, d_dist, "pooled", sites),
    }

    # Label-source sensitivities across all 6 studies (direct binary only, excl BV-BRC TMP/SMX proxy)
    label_source_sens = {}
    if reconciliation is not None:
        eucast_gids_by_d = {
            d: set(gs) for d, gs in reconciliation["eucast_mic_audit"]["per_drug_eucast_derived_gids"].items()
        }
        y_direct = {
            d: {g: v for g, v in y_clean[d].items() if g not in eucast_gids_by_d.get(d, set())}
            for d in drugs_14
        }
        d_direct = [d for d in drugs_14 if len(y_direct[d]) > 0]
        y_notmp = {d: y_clean[d] for d in drugs_14 if d != "trimethoprim"}
        d_notmp = [d for d in drugs_14 if d != "trimethoprim"]
        y_direct_notmp = {d: y_direct[d] for d in d_direct if d != "trimethoprim"}
        d_direct_notmp = [d for d in d_direct if d != "trimethoprim"]
        # R7.13: Joint exclusion of BOTH source combination-therapy labels (Saudi cotrimoxazole AND BV-BRC trimethoprim -> 12 single-agent endpoints)
        y_noboth = {d: y_clean[d] for d in drugs_14 if d not in ("trimethoprim", "cotrimoxazole")}
        d_noboth = [d for d in drugs_14 if d not in ("trimethoprim", "cotrimoxazole")]
        y_direct_noboth = {d: y_direct[d] for d in d_direct if d not in ("trimethoprim", "cotrimoxazole")}
        d_direct_noboth = [d for d in d_direct if d not in ("trimethoprim", "cotrimoxazole")]

        for sname, ym, dl in (
            ("direct_binary_only", y_direct, d_direct),
            ("excl_bvbrc_tmp_smx_proxy", y_notmp, d_notmp),
            ("direct_binary_excl_bvbrc_tmp_smx", y_direct_notmp, d_direct_notmp),
            ("excl_both_sxt_and_tmp", y_noboth, d_noboth),
            ("direct_binary_excl_both_sxt_and_tmp", y_direct_noboth, d_direct_noboth),
        ):
            label_source_sens[sname] = {
                "n_drugs": len(dl),
                "drugs": dl,
                "n_scored_genomes": len({g for d in dl for g in ym[d]}),
                "n_clusters": len({str(clusters[g]) for d in dl for g in ym[d]}),
                "n_obs": int(sum(len(ym[d]) for d in dl)),
                "pooled": _eval_weighted_cell(ym, dl, "pooled", sites),
            }

    # Multi-threshold clinical evaluation (0.3, 0.5, 0.7) over all 14 clean drugs across 6 studies!
    def _multi_threshold_6(ym: dict, dl: list[str]) -> dict:
        n_d = len(dl)
        block = {
            "n_drugs": n_d,
            "n_pos": int(sum(1 for d in dl for v in ym[d].values() if v >= 0.5)),
            "n_neg": int(sum(1 for d in dl for v in ym[d].values() if v < 0.5)),
            "per_drug_pos_neg": {
                d: {
                    "n": len(ym[d]),
                    "n_pos": int(sum(1 for v in ym[d].values() if v >= 0.5)),
                    "n_neg": int(sum(1 for v in ym[d].values() if v < 0.5)),
                }
                for d in dl
            },
            "thresholds": {},
        }
        models_eval = ["v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "v8_mechanistic_no_kg_cal", "card_rgi_6_0_8_filtered", "amrfinder_4_2_7_raw_rules"]
        for thr in (0.3, 0.5, 0.7):
            tkey = f"{thr:.1f}"
            m_out = {}
            b_macro_sens, b_macro_spec = {}, {}
            b_micro_sens, b_micro_spec = {}, {}
            for mk in models_eval:
                pm = probs_6[mk]
                tp_m = np.zeros((n_d, n_cl), dtype=np.float64)
                pos_m = np.zeros((n_d, n_cl), dtype=np.float64)
                tn_m = np.zeros((n_d, n_cl), dtype=np.float64)
                neg_m = np.zeros((n_d, n_cl), dtype=np.float64)
                for di, d in enumerate(dl):
                    for g, yv in ym[d].items():
                        ci = cl_to_i[str(clusters[g])]
                        pr = pm[d][g]
                        if yv >= 0.5:
                            pos_m[di, ci] += 1.0
                            if pr >= thr:
                                tp_m[di, ci] += 1.0
                        else:
                            neg_m[di, ci] += 1.0
                            if pr < thr:
                                tn_m[di, ci] += 1.0
                d_tp, d_pos = tp_m.sum(axis=1), pos_m.sum(axis=1)
                d_tn, d_neg = tn_m.sum(axis=1), neg_m.sum(axis=1)
                tot_tp, tot_pos = int(d_tp.sum()), int(d_pos.sum())
                tot_tn, tot_neg = int(d_tn.sum()), int(d_neg.sum())
                obs_macro_sens = float(np.mean(d_tp / d_pos))
                obs_macro_spec = float(np.mean(d_tn / d_neg))
                obs_micro_sens = float(tot_tp / tot_pos)
                obs_micro_spec = float(tot_tn / tot_neg)

                btp, bpos = W @ tp_m.T, W @ pos_m.T
                btn, bneg = W @ tn_m.T, W @ neg_m.T
                vp, vn = bpos > 0, bneg > 0
                nvp, nvn = vp.sum(axis=1), vn.sum(axis=1)
                bm_sens = np.where(vp, btp / np.where(vp, bpos, 1.0), 0.0).sum(axis=1) / np.maximum(nvp, 1)
                bm_spec = np.where(vn, btn / np.where(vn, bneg, 1.0), 0.0).sum(axis=1) / np.maximum(nvn, 1)
                bmi_sens = btp.sum(axis=1) / np.maximum(bpos.sum(axis=1), 1.0)
                bmi_spec = btn.sum(axis=1) / np.maximum(bneg.sum(axis=1), 1.0)
                b_macro_sens[mk], b_macro_spec[mk] = bm_sens, bm_spec
                b_micro_sens[mk], b_micro_spec[mk] = bmi_sens, bmi_spec

                m_out[mk] = {
                    "tp": tot_tp, "fn": tot_pos - tot_tp, "n_pos": tot_pos,
                    "tn": tot_tn, "fp": tot_neg - tot_tn, "n_neg": tot_neg,
                    "macro_sens": obs_macro_sens,
                    "macro_sens_ci95": [float(np.percentile(bm_sens, 2.5)), float(np.percentile(bm_sens, 97.5))],
                    "macro_spec": obs_macro_spec,
                    "macro_spec_ci95": [float(np.percentile(bm_spec, 2.5)), float(np.percentile(bm_spec, 97.5))],
                    "micro_sens": obs_micro_sens,
                    "micro_sens_ci95": [float(np.percentile(bmi_sens, 2.5)), float(np.percentile(bmi_sens, 97.5))],
                    "micro_spec": obs_micro_spec,
                    "micro_spec_ci95": [float(np.percentile(bmi_spec, 2.5)), float(np.percentile(bmi_spec, 97.5))],
                    "boot_draws_missing_any_pos_drug": int(np.sum(nvp < n_d)),
                    "boot_draws_missing_any_neg_drug": int(np.sum(nvn < n_d)),
                }

            paired_out = {}
            for ptag, m1, m2 in (
                ("circ_minus_graph", "v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
                ("circ_minus_nokg", "v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
                ("circ_minus_card", "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
            ):
                d_ms = b_macro_sens[m1] - b_macro_sens[m2]
                d_mp = b_macro_spec[m1] - b_macro_spec[m2]
                d_is = b_micro_sens[m1] - b_micro_sens[m2]
                d_ip = b_micro_spec[m1] - b_micro_spec[m2]
                paired_out[ptag] = {
                    "macro_sens_diff": m_out[m1]["macro_sens"] - m_out[m2]["macro_sens"],
                    "macro_sens_diff_ci95": [float(np.percentile(d_ms, 2.5)), float(np.percentile(d_ms, 97.5))],
                    "macro_spec_diff": m_out[m1]["macro_spec"] - m_out[m2]["macro_spec"],
                    "macro_spec_diff_ci95": [float(np.percentile(d_mp, 2.5)), float(np.percentile(d_mp, 97.5))],
                    "micro_sens_diff": m_out[m1]["micro_sens"] - m_out[m2]["micro_sens"],
                    "micro_sens_diff_ci95": [float(np.percentile(d_is, 2.5)), float(np.percentile(d_is, 97.5))],
                    "micro_spec_diff": m_out[m1]["micro_spec"] - m_out[m2]["micro_spec"],
                    "micro_spec_diff_ci95": [float(np.percentile(d_ip, 2.5)), float(np.percentile(d_ip, 97.5))],
                    "fn_diff": m_out[m1]["fn"] - m_out[m2]["fn"],
                    "fp_diff": m_out[m1]["fp"] - m_out[m2]["fp"],
                }
            block["thresholds"][tkey] = {"models": m_out, "paired": paired_out}
        return block

    return {
        "shared_cluster_audit": {
            "n_total_clusters": n_cl,
            "n_spanning_clusters": len(spanning_clusters),
            "n_genomes_in_spanning_clusters": n_genomes_in_spanning,
            "n_genomes_total": len(clusters),
            "per_site_n_clusters": site_n_clusters,
            "multi_cluster_sites": multi_cluster_sites,
            "per_site_drugs": site_drugs,
            "shared_4_drugs": shared_4d,
        },
        "transportability_matrix": matrix,
        "corp_decomposition_external": corp_external,
        "heldout_grouped_cv_isotonic_external": heldout_iso_external,
        "excl_tobramycin_exploratory": excl_tobramycin_exploratory,
        "per_drug_contributions": per_drug_contributions,
        "multiseed_shuffle_summary": multiseed_shuffle_summary,
        "distant_stratum": distant_stratum,
        "label_source_sensitivity": label_source_sens,
        "clinical_multi_threshold_14d": _multi_threshold_6(y_clean, drugs_14),
    }


def compute_panel_multi_threshold(
    ym: dict,
    probs_map: dict,
    dl: list[str],
    clusters: dict,
    models_eval: list[str],
    paired_specs: list[tuple[str, str, str]],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    n_boot: int = 20000,
    seed: int = 20261227,
) -> dict:
    """Cluster-bootstrap multi-threshold clinical evaluation (macro/micro sens & spec, FN/FP, paired CIs)."""
    all_cl = sorted({str(clusters[g]) for d in dl for g in ym[d]})
    cl_to_i = {c: i for i, c in enumerate(all_cl)}
    n_cl = len(all_cl)
    n_d = len(dl)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot).astype(np.float64)

    block = {
        "n_drugs": n_d,
        "drugs": list(dl),
        "n_clusters": n_cl,
        "n_boot": n_boot,
        "seed": seed,
        "n_pos": int(sum(1 for d in dl for v in ym[d].values() if v >= 0.5)),
        "n_neg": int(sum(1 for d in dl for v in ym[d].values() if v < 0.5)),
        "per_drug_pos_neg": {
            d: {
                "n": len(ym[d]),
                "n_pos": int(sum(1 for v in ym[d].values() if v >= 0.5)),
                "n_neg": int(sum(1 for v in ym[d].values() if v < 0.5)),
            }
            for d in dl
        },
        "thresholds": {},
    }
    for thr in thresholds:
        tkey = f"{thr:.1f}"
        m_out = {}
        b_macro_sens, b_macro_spec = {}, {}
        b_micro_sens, b_micro_spec = {}, {}
        b_fn_tot, b_fp_tot, b_n_tot = {}, {}, {}
        for mk in models_eval:
            pm = probs_map[mk]
            tp_m = np.zeros((n_d, n_cl), dtype=np.float64)
            pos_m = np.zeros((n_d, n_cl), dtype=np.float64)
            tn_m = np.zeros((n_d, n_cl), dtype=np.float64)
            neg_m = np.zeros((n_d, n_cl), dtype=np.float64)
            for di, d in enumerate(dl):
                for g, yv in ym[d].items():
                    ci = cl_to_i[str(clusters[g])]
                    pr = pm[d][g]
                    if yv >= 0.5:
                        pos_m[di, ci] += 1.0
                        if pr >= thr:
                            tp_m[di, ci] += 1.0
                    else:
                        neg_m[di, ci] += 1.0
                        if pr < thr:
                            tn_m[di, ci] += 1.0
            d_tp, d_pos = tp_m.sum(axis=1), pos_m.sum(axis=1)
            d_tn, d_neg = tn_m.sum(axis=1), neg_m.sum(axis=1)
            tot_tp, tot_pos = int(d_tp.sum()), int(d_pos.sum())
            tot_tn, tot_neg = int(d_tn.sum()), int(d_neg.sum())
            obs_macro_sens = float(np.mean(d_tp / d_pos))
            obs_macro_spec = float(np.mean(d_tn / d_neg))
            obs_micro_sens = float(tot_tp / tot_pos)
            obs_micro_spec = float(tot_tn / tot_neg)

            btp, bpos = W @ tp_m.T, W @ pos_m.T
            btn, bneg = W @ tn_m.T, W @ neg_m.T
            vp, vn = bpos > 0, bneg > 0
            nvp, nvn = vp.sum(axis=1), vn.sum(axis=1)
            bm_sens = np.where(vp, btp / np.where(vp, bpos, 1.0), 0.0).sum(axis=1) / np.maximum(nvp, 1)
            bm_spec = np.where(vn, btn / np.where(vn, bneg, 1.0), 0.0).sum(axis=1) / np.maximum(nvn, 1)
            bmi_sens = btp.sum(axis=1) / np.maximum(bpos.sum(axis=1), 1.0)
            bmi_spec = btn.sum(axis=1) / np.maximum(bneg.sum(axis=1), 1.0)
            b_macro_sens[mk], b_macro_spec[mk] = bm_sens, bm_spec
            b_micro_sens[mk], b_micro_spec[mk] = bmi_sens, bmi_spec
            b_fn_tot[mk] = (bpos - btp).sum(axis=1)
            b_fp_tot[mk] = (bneg - btn).sum(axis=1)
            b_n_tot[mk] = np.maximum(bpos.sum(axis=1) + bneg.sum(axis=1), 1.0)

            m_out[mk] = {
                "tp": tot_tp, "fn": tot_pos - tot_tp, "n_pos": tot_pos,
                "tn": tot_tn, "fp": tot_neg - tot_tn, "n_neg": tot_neg,
                "macro_sens": obs_macro_sens,
                "macro_sens_ci95": [float(np.percentile(bm_sens, 2.5)), float(np.percentile(bm_sens, 97.5))],
                "macro_spec": obs_macro_spec,
                "macro_spec_ci95": [float(np.percentile(bm_spec, 2.5)), float(np.percentile(bm_spec, 97.5))],
                "micro_sens": obs_micro_sens,
                "micro_sens_ci95": [float(np.percentile(bmi_sens, 2.5)), float(np.percentile(bmi_sens, 97.5))],
                "micro_spec": obs_micro_spec,
                "micro_spec_ci95": [float(np.percentile(bmi_spec, 2.5)), float(np.percentile(bmi_spec, 97.5))],
                "boot_draws_missing_any_pos_drug": int(np.sum(nvp < n_d)),
                "boot_draws_missing_any_neg_drug": int(np.sum(nvn < n_d)),
            }

        paired_out = {}
        for ptag, m1, m2 in paired_specs:
            d_ms = b_macro_sens[m1] - b_macro_sens[m2]
            d_mp = b_macro_spec[m1] - b_macro_spec[m2]
            d_is = b_micro_sens[m1] - b_micro_sens[m2]
            d_ip = b_micro_spec[m1] - b_micro_spec[m2]
            n_obs_tot = float(m_out[m1]["n_pos"] + m_out[m1]["n_neg"])
            fn_d = m_out[m1]["fn"] - m_out[m2]["fn"]
            fp_d = m_out[m1]["fp"] - m_out[m2]["fp"]
            net_d = fn_d + fp_d
            b_fn_k = 1000.0 * (b_fn_tot[m1] - b_fn_tot[m2]) / b_n_tot[m1]
            b_fp_k = 1000.0 * (b_fp_tot[m1] - b_fp_tot[m2]) / b_n_tot[m1]
            b_net_k = b_fn_k + b_fp_k
            paired_out[ptag] = {
                "macro_sens_diff": m_out[m1]["macro_sens"] - m_out[m2]["macro_sens"],
                "macro_sens_diff_ci95": [float(np.percentile(d_ms, 2.5)), float(np.percentile(d_ms, 97.5))],
                "macro_spec_diff": m_out[m1]["macro_spec"] - m_out[m2]["macro_spec"],
                "macro_spec_diff_ci95": [float(np.percentile(d_mp, 2.5)), float(np.percentile(d_mp, 97.5))],
                "micro_sens_diff": m_out[m1]["micro_sens"] - m_out[m2]["micro_sens"],
                "micro_sens_diff_ci95": [float(np.percentile(d_is, 2.5)), float(np.percentile(d_is, 97.5))],
                "micro_spec_diff": m_out[m1]["micro_spec"] - m_out[m2]["micro_spec"],
                "micro_spec_diff_ci95": [float(np.percentile(d_ip, 2.5)), float(np.percentile(d_ip, 97.5))],
                "fn_diff": fn_d,
                "fp_diff": fp_d,
                "net_err_diff": net_d,
                "net_err_per_1000": 1000.0 * net_d / n_obs_tot,
                "net_err_per_1000_ci95": [float(np.percentile(b_net_k, 2.5)), float(np.percentile(b_net_k, 97.5))],
                "fn_diff_per_1000": 1000.0 * fn_d / n_obs_tot,
                "fn_diff_per_1000_ci95": [float(np.percentile(b_fn_k, 2.5)), float(np.percentile(b_fn_k, 97.5))],
                "fp_diff_per_1000": 1000.0 * fp_d / n_obs_tot,
                "fp_diff_per_1000_ci95": [float(np.percentile(b_fp_k, 2.5)), float(np.percentile(b_fp_k, 97.5))],
            }
        block["thresholds"][tkey] = {"models": m_out, "paired": paired_out}
    return block

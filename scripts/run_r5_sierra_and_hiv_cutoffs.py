#!/usr/bin/env python3
"""Round 5 (R5.7 & R5.14):
1. Returned-only & Distinct-Pattern Stanford Sierra HIVDB_9.8 Validation + Portable Manifest.
2. HIV-1 Outcome Cutoff Sensitivity on the 8 Protease Inhibitors:
   Uniform 3.5-fold (Steiner et al. 2020) vs Rhee et al. (2010, AAC Table 1)
   drug-specific PhenoSense clinical cutoffs & Rhee standardized low cutoffs.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _load_local_hivdb_parser():
    import importlib.util
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [repo_root / "causamr" / "benchmark_hiv1.py"]
    spec = importlib.util.find_spec("causamr")
    if spec and spec.submodule_search_locations:
        candidates.append(Path(list(spec.submodule_search_locations)[0]) / "benchmark_hiv1.py")
    src_path = next((p for p in candidates if p.exists()), candidates[0])
    src = src_path.read_text()
    tree = ast.parse(src)
    import xml.etree.ElementTree as ET
    ns = {"re": re, "ET": ET, "Path": Path, "defaultdict": defaultdict}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "HIV_DRUGS":
                    exec(compile(ast.Module([node], []), str(src_path), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in ("parse_hivdb_xml", "score_hivdb_isolate"):
            exec(compile(ast.Module([node], []), str(src_path), "exec"), ns)
    return ns["HIV_DRUGS"], ns["parse_hivdb_xml"], ns["score_hivdb_isolate"]


def to_sierra_mut(feat: str) -> str:
    m = re.match(r"^(PR|RT|IN):(\d+)([a-zA-Z])$", feat)
    if m:
        g, pos, aa = m.groups()
        if aa == "d":
            return f"{g}:{pos}del"
        if aa == "i":
            return f"{g}:{pos}ins"
        return f"{g}:{pos}{aa.upper()}"
    return feat


def hivdb_level(x: float) -> int:
    if x < 10:
        return 1
    if x < 15:
        return 2
    if x < 30:
        return 3
    if x < 60:
        return 4
    return 5


# Official Rhee et al. (2010), Antimicrob. Agents Chemother. 54(10):4253-4261, Table 1 (page 4254)
RHEE_2010_PHENOSENSE_LOW = {
    "ATV": 5.2,   # PhenoSense single cutoff for ATV/r
    "DRV": 10.0,  # PhenoSense lower cutoff for DRV/r
    "FPV": 4.0,   # PhenoSense lower cutoff for FPV/r
    "IDV": 10.0,  # PhenoSense single cutoff for unboosted IDV
    "LPV": 9.0,   # PhenoSense lower cutoff for LPV/r
    "NFV": 3.6,   # PhenoSense single cutoff for NFV
    "SQV": 2.3,   # PhenoSense lower cutoff for SQV/r
    "TPV": 2.0,   # PhenoSense lower cutoff for TPV/r
}

RHEE_2010_STD_LOW = {
    "ATV": 3.0,
    "DRV": 10.0,
    "FPV": 3.0,
    "IDV": 3.0,
    "LPV": 9.0,
    "NFV": 3.0,
    "SQV": 3.0,
    "TPV": 2.0,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cluster_boot_diff(vals_a_by_drug, vals_b_by_drug, y_by_drug, cl_of, drugs, n_boot=20000, seed=20261228):
    """Cluster-bootstrap paired macro-Brier difference across drugs (resampling clusters)."""
    cl_set = sorted({cl_of[s] for d in drugs for s in y_by_drug[d]})
    cl_to_i = {c: i for i, c in enumerate(cl_set)}
    n_cl = len(cl_set)
    # Precompute per-cluster sums & counts per drug
    s_a = np.zeros((len(drugs), n_cl), dtype=np.float64)
    s_b = np.zeros((len(drugs), n_cl), dtype=np.float64)
    cnt = np.zeros((len(drugs), n_cl), dtype=np.float64)
    for di, d in enumerate(drugs):
        for s, y in y_by_drug[d].items():
            ci = cl_to_i[cl_of[s]]
            s_a[di, ci] += (vals_a_by_drug[d][s] - y) ** 2
            s_b[di, ci] += (vals_b_by_drug[d][s] - y) ** 2
            cnt[di, ci] += 1.0
    ba = float(np.mean(s_a.sum(axis=1) / cnt.sum(axis=1)))
    bb = float(np.mean(s_b.sum(axis=1) / cnt.sum(axis=1)))
    obs_diff = ba - bb
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl)).astype(np.float64)
        den = cnt @ w
        ok = den > 0
        draws[b] = float(np.mean(((s_a[ok] @ w) - (s_b[ok] @ w)) / den[ok]))
    return {
        "brier_a": ba,
        "brier_b": bb,
        "obs_diff": obs_diff,
        "ci95_low": float(np.percentile(draws, 2.5)),
        "ci95_high": float(np.percentile(draws, 97.5)),
        "n_clusters": n_cl,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    scratch = root / "scratch_r4"
    pack = json.loads((scratch / "hiv1_pack.json").read_text())
    sierra_raw = json.loads((scratch / "sierra_hivdb98_raw_scores.json").read_text())
    hiv_arch = json.loads(gzip.open(root / "eval_archive/hiv1_eval.json.gz", "rt").read())
    r4_sierra = json.loads((root / "results/r4_sierra_hivdb98_validation.json").read_text())

    HIV_DRUGS, parse_hivdb_xml, score_hivdb_isolate = _load_local_hivdb_parser()
    drug_rules, _ = parse_hivdb_xml(scratch / "HIVDB_latest.xml")
    drugs_24 = sorted(pack["drug_names"])
    name_to_iri = dict(zip(pack["drug_names"], pack["drug_iris"]))

    # =========================================================================
    # PART 1: R5.7 RETURNED-ONLY & DISTINCT-PATTERN SIERRA HIVDB_9.8 AUDIT
    # =========================================================================
    pat_of_sid = {}
    local_scores = {}
    pat_to_sids = defaultdict(list)
    for sid in pack["sample_ids"]:
        evs = pack["sample_events"][sid]
        gene = sid.split(":", 1)[0]
        pos_aas = defaultdict(set)
        for e in evs:
            m = re.match(r"^(?:PR|RT|IN):(\d+)([A-Za-z]+)$", e["feature"])
            if m:
                pos_aas[int(m.group(1))].add(m.group(2))
        local_scores[sid] = {
            d: float(score_hivdb_isolate(pos_aas, drug_rules[d]))
            for d in drugs_24
            if HIV_DRUGS[d][3] == gene and d in drug_rules
        }
        smuts = tuple(sorted({to_sierra_mut(e["feature"]) for e in evs}))
        pat_of_sid[sid] = (gene, smuts)
        pat_to_sids[(gene, smuts)].append(sid)

    # Verify response identity & completeness across ALL non-empty patterns!
    n_nonempty_missing = 0
    n_empty_patterns = 0
    pattern_manifest_rows = {}
    for (gene, smuts), sids in sorted(pat_to_sids.items()):
        pkey = f"{gene}|" + ",".join(smuts)
        sc0 = sierra_raw[sids[0]]
        # Verify identical Sierra response for every sid sharing this pattern
        for s in sids[1:]:
            assert sierra_raw[s] == sc0, f"Inconsistent Sierra cache for pattern {pkey}"
        if not smuts:
            n_empty_patterns += 1
            pattern_manifest_rows[pkey] = {"gene": gene, "n_entries": len(sids), "returned_by_sierra": False, "sierra_scores": {}, "local_scores": local_scores[sids[0]]}
        else:
            expected_drugs = [d for d in drugs_24 if HIV_DRUGS[d][3] == gene]
            for d in expected_drugs:
                if d not in sc0:
                    n_nonempty_missing += 1
            pattern_manifest_rows[pkey] = {"gene": gene, "n_entries": len(sids), "returned_by_sierra": True, "sierra_scores": {d: float(sc0[d]) for d in expected_drugs if d in sc0}, "local_scores": local_scores[sids[0]]}

    assert n_nonempty_missing == 0, f"Missing Sierra responses on non-empty patterns: {n_nonempty_missing}"

    # Export portable compressed pattern scores archive for independent verification!
    pat_arch_path = root / "eval_archive/sierra_hivdb98_pattern_scores.json.gz"
    with gzip.open(pat_arch_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump({
            "schema": "causamr-sierra-hivdb98-patterns-v1",
            "sierra_endpoint": "https://hivdb.stanford.edu/graphql",
            "sierra_algorithm_version": r4_sierra["sierra_algorithm_version"],
            "n_total_patterns": len(pattern_manifest_rows),
            "n_returned_nonempty_patterns": len(pattern_manifest_rows) - n_empty_patterns,
            "n_empty_local_default_patterns": n_empty_patterns,
            "patterns": pattern_manifest_rows,
        }, f, separators=(",", ":"), sort_keys=True)
    pat_arch_sha = sha256_file(pat_arch_path)

    # Compute BOTH returned-only sample-pair metrics AND returned-only distinct-pattern-pair metrics!
    per_drug_ret_sample = {}
    per_drug_ret_pattern = {}
    tot_ret_sample, tot_ret_sample_exact, tot_default_sample = 0, 0, 0
    tot_ret_pat, tot_ret_pat_exact, tot_default_pat = 0, 0, 0

    for d in drugs_24:
        diri = name_to_iri[d]
        loc_s, sie_s, llv_s, slv_s = [], [], [], []
        n_def_s = 0
        seen_pats = set()
        loc_p, sie_p, llv_p, slv_p = [], [], [], []
        n_def_p = 0

        for sid in pack["sample_ids"]:
            if pack["sample_labels"].get(sid, {}).get(diri) is None:
                continue
            gene, smuts = pat_of_sid[sid]
            is_ret = (len(smuts) > 0) and (d in sierra_raw[sid])
            lv = float(local_scores[sid][d])
            if not is_ret:
                n_def_s += 1
                if (gene, smuts) not in seen_pats:
                    seen_pats.add((gene, smuts))
                    n_def_p += 1
                continue
            sv = float(sierra_raw[sid][d])
            loc_s.append(lv)
            sie_s.append(sv)
            llv_s.append(hivdb_level(lv))
            slv_s.append(hivdb_level(sv))
            if (gene, smuts) not in seen_pats:
                seen_pats.add((gene, smuts))
                loc_p.append(lv)
                sie_p.append(sv)
                llv_p.append(hivdb_level(lv))
                slv_p.append(hivdb_level(sv))

        def _summ(la, sa, ll, sl, n_def):
            la, sa = np.asarray(la, dtype=np.float64), np.asarray(sa, dtype=np.float64)
            diff = np.abs(la - sa)
            n = len(la)
            n_ex = int(np.sum(diff < 1e-6))
            return {
                "n_returned": n,
                "n_local_default_empty": n_def,
                "returned_coverage": n / (n + n_def) if (n + n_def) else 0.0,
                "n_exact_match": n_ex,
                "exact_match_rate": n_ex / n if n else 0.0,
                "level5_concordance": float(np.mean(np.asarray(ll) == np.asarray(sl))) if n else 0.0,
                "mae": float(np.mean(diff)) if n else 0.0,
                "max_abs_diff": float(np.max(diff)) if n else 0.0,
                "pearson_r": float(pearsonr(la, sa).statistic) if n > 1 and np.std(la) > 0 and np.std(sa) > 0 else float("nan"),
                "spearman_rho": float(spearmanr(la, sa).statistic) if n > 1 and np.std(la) > 0 and np.std(sa) > 0 else float("nan"),
            }

        ms = _summ(loc_s, sie_s, llv_s, slv_s, n_def_s)
        mp = _summ(loc_p, sie_p, llv_p, slv_p, n_def_p)
        per_drug_ret_sample[d] = ms
        per_drug_ret_pattern[d] = mp
        tot_ret_sample += ms["n_returned"]
        tot_ret_sample_exact += ms["n_exact_match"]
        tot_default_sample += ms["n_local_default_empty"]
        tot_ret_pat += mp["n_returned"]
        tot_ret_pat_exact += mp["n_exact_match"]
        tot_default_pat += mp["n_local_default_empty"]

    # =========================================================================
    # PART 2: R5.14 RHEE ET AL. (2010) TABLE 1 DRUG-SPECIFIC PI CUTOFFS SENSITIVITY
    # =========================================================================
    # Parse continuous PhenoSense Fold-Change (FC) values from PI_DataSet.txt
    pi_drugs = sorted(RHEE_2010_PHENOSENSE_LOW.keys())
    pi_fc = defaultdict(dict)  # drug -> {sid: float_fc}
    with (scratch / "PI_DataSet.txt").open() as f:
        header = f.readline().rstrip("\n").split("\t")
        col_idx = {h: i for i, h in enumerate(header)}
        for line in f:
            toks = line.rstrip("\n").split("\t")
            seq_id = toks[0].strip()
            sid = f"PR:{seq_id}"
            for d in pi_drugs:
                raw_v = toks[col_idx[d]].strip()
                if raw_v and raw_v != "NA":
                    try:
                        pi_fc[d][sid] = float(raw_v)
                    except ValueError:
                        pass

    # Match directly to archived HIV-1 OOF predictions & folds!
    fold_of = hiv_arch["fold_of"]
    cl_of = hiv_arch["clusters"]
    causamr_probs = hiv_arch["probs"]["v8_mechanistic_full"]
    hivdb_cal_probs = hiv_arch["probs"]["hivdb_9_8_calibrated"]
    nokg_probs = hiv_arch["probs"]["v8_mechanistic_no_kg"]

    # Verify exact alignment on uniform 3.5 cutoff!
    for d in pi_drugs:
        arch_ids = set(hiv_arch["labels"][d].keys())
        fc_ids = set(pi_fc[d].keys())
        assert arch_ids.issubset(fc_ids), f"Missing FC for {d}: {len(arch_ids - fc_ids)}"
        for s in arch_ids:
            assert (1.0 if pi_fc[d][s] >= 3.5 else 0.0) == float(hiv_arch["labels"][d][s]), f"FC 3.5 mismatch {d}:{s}"

    cutoff_schemes = {
        "uniform_3_5_steiner2020": {d: 3.5 for d in pi_drugs},
        "rhee2010_phenosense_low": RHEE_2010_PHENOSENSE_LOW,
        "rhee2010_standardized_low": RHEE_2010_STD_LOW,
    }

    pi_sensitivity = {}
    for scheme_name, cut_map in cutoff_schemes.items():
        y_sc = {
            d: {s: (1.0 if pi_fc[d][s] >= cut_map[d] else 0.0) for s in hiv_arch["labels"][d]}
            for d in pi_drugs
        }
        # 1. Threshold-free ranking AUROC using frozen CausAMR OOF probabilities vs raw Sierra HIVDB 9.8 scores!
        auroc_causamr, auroc_sierra, auroc_nokg = {}, {}, {}
        # 2. Exploratory out-of-fold logistic recalibration of frozen CausAMR logits AND raw Sierra HIVDB 9.8 scores
        #    to the new cutoff across the same 5 folds. Because frozen CausAMR OOF logits depend indirectly on
        #    held-out 3.5-fold outcomes from other folds' training fits, these recalibrated Brier differences are
        #    exploratory; threshold-free ranking AUROC above is unaffected.
        recal_causamr = {d: {} for d in pi_drugs}
        recal_sierra = {d: {} for d in pi_drugs}
        recal_nokg = {d: {} for d in pi_drugs}
        raw_brier_causamr, raw_brier_hivdb = {}, {}

        for d in pi_drugs:
            sids_d = sorted(y_sc[d].keys())
            yv = np.array([y_sc[d][s] for s in sids_d], dtype=np.float64)
            pc = np.clip(np.array([causamr_probs[d][s] for s in sids_d], dtype=np.float64), 1e-7, 1 - 1e-7)
            pn = np.clip(np.array([nokg_probs[d][s] for s in sids_d], dtype=np.float64), 1e-7, 1 - 1e-7)
            ph = np.array([hivdb_cal_probs[d][s] for s in sids_d], dtype=np.float64)
            sv = np.array([float(sierra_raw[s].get(d, 0.0)) for s in sids_d], dtype=np.float64)
            auroc_causamr[d] = float(roc_auc_score(yv, pc))
            auroc_sierra[d] = float(roc_auc_score(yv, sv))
            auroc_nokg[d] = float(roc_auc_score(yv, pn))
            raw_brier_causamr[d] = float(np.mean((pc - yv) ** 2))
            raw_brier_hivdb[d] = float(np.mean((ph - yv) ** 2))

            lc = np.log(pc / (1.0 - pc))
            ln = np.log(pn / (1.0 - pn))
            folds_d = np.array([int(fold_of[s]) for s in sids_d])
            for k in range(5):
                tr = folds_d != k
                te = folds_d == k
                for arr, out_d in ((lc, recal_causamr[d]), (sv, recal_sierra[d]), (ln, recal_nokg[d])):
                    clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
                    clf.fit(arr[tr].reshape(-1, 1), yv[tr])
                    pr = clf.predict_proba(arr[te].reshape(-1, 1))[:, 1]
                    for idx_i, pval in zip(np.where(te)[0], pr):
                        out_d[sids_d[idx_i]] = float(pval)

        # Paired cluster-bootstrap contrasts on OOF-recalibrated Brier under this cutoff!
        c_vs_sierra = cluster_boot_diff(recal_causamr, recal_sierra, y_sc, cl_of, pi_drugs, n_boot=20000, seed=20261228)
        c_vs_nokg = cluster_boot_diff(recal_causamr, recal_nokg, y_sc, cl_of, pi_drugs, n_boot=20000, seed=20261228)
        n_changed = sum(
            int(y_sc[d][s] != float(hiv_arch["labels"][d][s]))
            for d in pi_drugs for s in y_sc[d]
        )
        n_total_pi = sum(len(y_sc[d]) for d in pi_drugs)
        pi_sensitivity[scheme_name] = {
            "cutoffs": cut_map,
            "n_pi_obs": n_total_pi,
            "n_labels_changed_vs_3_5": n_changed,
            "pct_labels_changed_vs_3_5": round(100.0 * n_changed / n_total_pi, 2),
            "macro_auroc_causamr": float(np.mean(list(auroc_causamr.values()))),
            "macro_auroc_sierra_raw": float(np.mean(list(auroc_sierra.values()))),
            "macro_auroc_nokg": float(np.mean(list(auroc_nokg.values()))),
            "auroc_diff_causamr_minus_sierra": float(np.mean(list(auroc_causamr.values())) - np.mean(list(auroc_sierra.values()))),
            "unrecalibrated_brier_causamr": float(np.mean(list(raw_brier_causamr.values()))),
            "unrecalibrated_brier_hivdb": float(np.mean(list(raw_brier_hivdb.values()))),
            "oof_recal_causamr_vs_sierra": c_vs_sierra,
            "oof_recal_causamr_vs_nokg": c_vs_nokg,
            "per_drug_auroc": {d: {"causamr": auroc_causamr[d], "sierra_raw": auroc_sierra[d]} for d in pi_drugs},
        }

    out = {
        "schema": "causamr-r5-sierra-and-hiv-cutoffs-v1",
        "sierra_endpoint": "https://hivdb.stanford.edu/graphql",
        "sierra_algorithm_version": r4_sierra["sierra_algorithm_version"],
        "pattern_archive": {
            "path": "eval_archive/sierra_hivdb98_pattern_scores.json.gz",
            "sha256": pat_arch_sha,
        },
        "sierra_returned_only_sample_pairs": {
            "n_entries_total": len(pack["sample_ids"]),
            "n_returned_pairs": tot_ret_sample,
            "n_local_default_empty_pairs": tot_default_sample,
            "n_total_labelled_pairs": tot_ret_sample + tot_default_sample,
            "n_exact_match_returned": tot_ret_sample_exact,
            "overall_exact_match_rate_returned": tot_ret_sample_exact / tot_ret_sample,
            "macro_exact_match_rate_returned": float(np.mean([v["exact_match_rate"] for v in per_drug_ret_sample.values()])),
            "min_exact_match_rate_returned": float(np.min([v["exact_match_rate"] for v in per_drug_ret_sample.values()])),
            "macro_level5_concordance_returned": float(np.mean([v["level5_concordance"] for v in per_drug_ret_sample.values()])),
            "macro_mae_returned": float(np.mean([v["mae"] for v in per_drug_ret_sample.values()])),
            "macro_pearson_r_returned": float(np.mean([v["pearson_r"] for v in per_drug_ret_sample.values()])),
            "min_pearson_r_returned": float(np.min([v["pearson_r"] for v in per_drug_ret_sample.values()])),
            "macro_spearman_rho_returned": float(np.mean([v["spearman_rho"] for v in per_drug_ret_sample.values()])),
            "per_drug": per_drug_ret_sample,
        },
        "sierra_returned_only_distinct_patterns": {
            "n_unique_patterns_total": len(pat_to_sids),
            "n_returned_nonempty_patterns": len(pat_to_sids) - n_empty_patterns,
            "n_empty_local_default_patterns": n_empty_patterns,
            "n_nonempty_missing_responses": n_nonempty_missing,
            "n_returned_pattern_drug_pairs": tot_ret_pat,
            "n_local_default_pattern_drug_pairs": tot_default_pat,
            "n_total_distinct_pattern_drug_pairs": tot_ret_pat + tot_default_pat,
            "n_exact_match_returned": tot_ret_pat_exact,
            "overall_exact_match_rate_returned": tot_ret_pat_exact / tot_ret_pat,
            "macro_exact_match_rate_returned": float(np.mean([v["exact_match_rate"] for v in per_drug_ret_pattern.values()])),
            "macro_level5_concordance_returned": float(np.mean([v["level5_concordance"] for v in per_drug_ret_pattern.values()])),
            "macro_mae_returned": float(np.mean([v["mae"] for v in per_drug_ret_pattern.values()])),
            "macro_pearson_r_returned": float(np.mean([v["pearson_r"] for v in per_drug_ret_pattern.values()])),
            "per_drug": per_drug_ret_pattern,
        },
        "pi_cutoff_sensitivity_rhee2010": pi_sensitivity,
    }
    out_path = root / "results/r5_sierra_hivdb98_validation.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Saved {out_path}", flush=True)
    print(
        f"Sierra returned-only: sample={tot_ret_sample_exact}/{tot_ret_sample} "
        f"({100*tot_ret_sample_exact/tot_ret_sample:.2f}%, {tot_default_sample} empty defaults); "
        f"distinct-pattern={tot_ret_pat_exact}/{tot_ret_pat} ({100*tot_ret_pat_exact/tot_ret_pat:.2f}%, {tot_default_pat} empty defaults)"
    )
    for sc, v in pi_sensitivity.items():
        cs = v["oof_recal_causamr_vs_sierra"]
        print(
            f"PI cutoff [{sc}]: changed={v['n_labels_changed_vs_3_5']}/{v['n_pi_obs']} ({v['pct_labels_changed_vs_3_5']}%), "
            f"AUROC CausAMR={v['macro_auroc_causamr']:.4f} vs Sierra={v['macro_auroc_sierra_raw']:.4f}, "
            f"OOF-recal Brier diff={cs['obs_diff']:+.5f} [{cs['ci95_low']:+.5f}, {cs['ci95_high']:+.5f}]"
        )


if __name__ == "__main__":
    main()

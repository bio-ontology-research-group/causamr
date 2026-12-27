#!/usr/bin/env python3
"""Evaluate S. aureus Mechanistic KG v8 (all 8 ablation arms + unified dual-system)
head-to-head against AMRFinderPlus 4.2.7, CARD RGI 6.0.8, ResFinder, v6/v7,
Fistarol 2025, Whole-Genome Unitigs, and AMR-GNN on ALL public benchmarks.

ZERO Saudi data is accessed. Uses the exact same held-out cohorts, Mash clusters,
and 1,000-replicate paired cluster bootstrap as public-benchmarks-results.json.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

MODES = (
    "mechanistic_full",
    "mechanistic_no_curated",
    "mechanistic_curated_only",
    "mechanistic_no_rgcn",
    "mechanistic_no_drug_moa",
    "mechanistic_no_res_mech",
    "mechanistic_shuffled",
    "mechanistic_no_kg",
)

AB_NORM = {
    "penicillin": "benzylpenicillin",
    "benzylpenicillin": "benzylpenicillin",
    "cefoxitin": "cefoxitin",
    "ciprofloxacin": "ciprofloxacin",
    "clindamycin": "clindamycin",
    "erythromycin": "erythromycin",
    "fusidic acid": "fusidic_acid",
    "fusidic_acid": "fusidic_acid",
    "gentamicin": "gentamicin",
    "levofloxacin": "levofloxacin",
    "methicillin": "methicillin",
    "moxifloxacin": "moxifloxacin",
    "mupirocin": "mupirocin",
    "oxacillin": "oxacillin",
    "rifampin": "rifampicin",
    "rifampicin": "rifampicin",
    "tetracycline": "tetracycline",
    "tobramycin": "tobramycin",
    "trimethoprim": "trimethoprim",
    "chloramphenicol": "chloramphenicol",
    "linezolid": "linezolid",
    "vancomycin": "vancomycin",
}


def mash_clusters(pw_gz: Path, ids: list, tau: float = 0.005):
    id_set = set(ids)
    parent = {s: s for s in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    with gzip.open(pw_gz, "rt") as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) < 3:
                continue
            a, b, d = Path(p[0]).stem, Path(p[1]).stem, float(p[2])
            if a in id_set and b in id_set and d <= tau:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    return {s: find(s) for s in ids}


def eval_panel(models_probs: dict, gids: list, labels: dict, drugs: list, cl_map: dict, ref_name: str):
    cl_list = sorted({cl_map[g] for g in gids if g in cl_map})
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)

    out = {}
    cl_aggs = {}
    for m, pmap in models_probs.items():
        per_drug = {}
        brs, aucs, f1s, senss, specs = [], [], [], [], []
        tot_ok, tot_n = 0, 0
        cl_aggs[m] = {}
        for d in drugs:
            # Zero-shot oxacillin -> methicillin mapping for 14-drug neural models
            src_d = d if d in pmap else ("oxacillin" if d == "methicillin" and "oxacillin" in pmap else None)
            if src_d is None:
                continue
            ys, ps, gs = [], [], []
            for g in gids:
                if d in labels.get(g, {}) and g in pmap[src_d] and pmap[src_d][g] is not None:
                    ys.append(float(labels[g][d]))
                    ps.append(float(pmap[src_d][g]))
                    gs.append(g)
            if not ys:
                continue
            y = np.array(ys, dtype=np.float64)
            p = np.array(ps, dtype=np.float64)
            br = float(np.mean((p - y) ** 2))
            yh = (p >= 0.5).astype(np.float64)
            tp = int(((yh == 1) & (y == 1)).sum())
            fn = int(((yh == 0) & (y == 1)).sum())
            fp = int(((yh == 1) & (y == 0)).sum())
            tn = int(((yh == 0) & (y == 0)).sum())
            tot_ok += tp + tn
            tot_n += len(y)
            sens = tp / (tp + fn) if (tp + fn) else float("nan")
            spec = tn / (tn + fp) if (tn + fp) else float("nan")
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
            auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
            per_drug[d] = {
                "n": len(y), "n_r": tp + fn, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "brier": round(br, 5),
                "auroc": round(auc, 5) if not math.isnan(auc) else None,
                "f1": round(f1, 5) if not math.isnan(f1) else None,
                "sens": round(sens, 5) if not math.isnan(sens) else None,
                "spec": round(spec, 5) if not math.isnan(spec) else None,
            }
            brs.append(br)
            if not math.isnan(auc): aucs.append(auc)
            if not math.isnan(f1): f1s.append(f1)
            if not math.isnan(sens): senss.append(sens)
            if not math.isnan(spec): specs.append(spec)
            cn, cse = np.zeros(n_cl), np.zeros(n_cl)
            for g, yv, pv in zip(gs, y, p):
                ci = cl_idx[cl_map[g]]
                cn[ci] += 1.0
                cse[ci] += (pv - yv) ** 2
            cl_aggs[m][d] = (cn, cse)
        if not brs:
            continue
        out[m] = {
            "n_drugs": len(brs),
            "macro_brier": round(float(np.mean(brs)), 5),
            "macro_auroc": round(float(np.mean(aucs)), 5) if aucs else None,
            "macro_f1": round(float(np.mean(f1s)), 5) if f1s else None,
            "macro_sens": round(float(np.mean(senss)), 5) if senss else None,
            "macro_spec": round(float(np.mean(specs)), 5) if specs else None,
            "overall_concordance": round(tot_ok / tot_n, 5) if tot_n else None,
            "per_drug": per_drug,
        }

    def boot_macro(m):
        acc = np.zeros(1000)
        for d, (cn, cse) in cl_aggs[m].items():
            acc += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
        return acc / max(len(cl_aggs[m]), 1)

    ref_dist = boot_macro(ref_name) if ref_name in cl_aggs else None
    for m in out:
        dist = boot_macro(m)
        out[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
        if ref_dist is not None and m != ref_name:
            out[m]["p_ref_better"] = round(float(np.mean((ref_dist - dist) >= 0.0)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-dir", type=Path, required=True)
    ap.add_argument("--v6-work", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    pb = args.v6_work / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    # Load held-out BV-BRC labels & PMIDs
    labels = defaultdict(dict)
    pmids = defaultdict(set)
    with (args.v6_work / "staged-sota/BVBRC_genome_amr.csv").open() as f:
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
                labels[gid][ab] = 1 if ph == "resistant" else 0

    cl_map = mash_clusters(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    kumar_ids = [g for g in held_qc_ids if "32025709" in pmids[g]]
    bradley_ids = [g for g in held_qc_ids if "26686880" in pmids[g]]

    # Load existing SOTA predictions (callers + v6/v7 neural + tabular)
    callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    amr_gnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())

    models = {
        "amrfinder_4_2_7_raw_rules": callers["amrfinder_4_2_7_raw_rules"]["probs"],
        "card_rgi_6_0_8_filtered": callers["card_rgi_6_0_8_filtered"]["probs"],
        "resfinder_abricate_90": callers["resfinder_abricate_90"]["probs"],
        "catalogue_v7_clsi_meca": callers["catalogue_v7_clsi_meca"]["probs"],
        "v7_prod_ext14_cal": v6_neural["models_14drug"]["v7_prod_ext14_cal"],
        "v6_mechanistic_full_cal": v6_neural["models_5drug"]["v6_mechanistic_full_cal"],
        "fistarol_copynum_gbt": tabular["models_14drug"]["fistarol_copy_number_gbt"],
        "amr_gnn_inductive": amr_gnn["models_14drug"]["amr_gnn_inductive"],
    }

    # Load ALL 8 v8 arms!
    for m in MODES:
        hp = args.v8_dir / m / "heldout_preds_fp64.json"
        if hp.exists():
            d = json.loads(hp.read_text())
            models[f"v8_{m}_raw"] = d["raw"]
            models[f"v8_{m}_cal"] = d["cal"]

    # Unified Dual-System Policy:
    #   - On cefoxitin (known BV-BRC training label corruption), use CLSI catalogue_v7.
    #   - Otherwise: if catalogue_v7 emits a high-confidence Grade 1/2 R call, take max(cat, v8);
    #     else use calibrated v8 mechanistic neural model (rescues rare rpoB/fusA/clindamycin variants!).
    cat_calls = callers["catalogue_v7_clsi_meca"].get("calls", {})
    cat_probs = callers["catalogue_v7_clsi_meca"]["probs"]
    for src_name, dst_name in (
        ("v8_mechanistic_full_cal", "v8_dual_system"),
        ("v8_mechanistic_no_rgcn_cal", "v8_dual_oof_best"),
    ):
        if src_name not in models:
            continue
        v8_probs = models[src_name]
        dual = {}
        for d in set(cat_probs) | set(v8_probs):
            dual[d] = {}
            src_v8 = d if d in v8_probs else ("oxacillin" if d == "methicillin" else None)
            for g in held_qc_ids:
                pc = cat_probs.get(d, {}).get(g)
                pv = v8_probs.get(src_v8, {}).get(g) if src_v8 else None
                cc = cat_calls.get(d, {}).get(g)
                if d == "cefoxitin" and pc is not None:
                    dual[d][g] = pc
                elif pc is not None and pv is not None:
                    dual[d][g] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][g] = pv
                elif pc is not None:
                    dual[d][g] = pc
        models[dst_name] = dual

    panels = {
        "kumar_2020_6drug": (kumar_ids, ["ciprofloxacin", "erythromycin", "fusidic_acid", "gentamicin", "rifampicin", "tetracycline"]),
        "bradley_2015_10drug": (bradley_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "fistarol_heldout_5drug_clean": (held_qc_ids, ["ciprofloxacin", "clindamycin", "erythromycin", "methicillin", "oxacillin"]),
        "all_heldout_11drug_clean": (held_qc_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "all_heldout_12drug_incl_cefoxitin": (held_qc_ids, ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
    }

    report = {"schema": "nelly-sa-v8-public-comparison-v1", "panels": {}}
    for pname, (gids, drugs) in panels.items():
        # Keep only models covering all drugs in this panel (or >= len-1)
        sub_m = {m: pm for m, pm in models.items() if all((d in pm or (d == "methicillin" and "oxacillin" in pm)) for d in drugs)}
        res = eval_panel(sub_m, gids, labels, drugs, cl_map, ref_name="v8_mechanistic_full_cal")
        report["panels"][pname] = res
        print(f"\n================ {pname} (n={len(gids)}) ================", flush=True)
        for m, mv in sorted(res.items(), key=lambda kv: kv[1]["macro_brier"]):
            print(
                f"  {m:34s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} "
                f"AUROC={mv['macro_auroc']} F1={mv['macro_f1']} Conc={mv['overall_concordance']} "
                f"p={mv.get('p_ref_better', '-')}",
                flush=True,
            )

    # Also evaluate locked 5-fold public 1,750 OOF for v8 arms!
    pack14 = json.loads((args.v6_work / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    pub_labels = defaultdict(dict)
    for sid, dmap in pack14["all_public_labels"].items():
        for dname, diri in zip(pack14["drug_names"], pack14["drugs"]):
            if dmap.get(diri) in ("R", "S"):
                pub_labels[sid][dname] = 1 if dmap[diri] == "R" else 0
    pub_ids = sorted(pack14["sample_events"].keys())
    print("\n================ LOCKED 5-FOLD PUBLIC 1,750 (v8 OOF) ================", flush=True)
    pub_oof = {}
    for m in MODES:
        op = args.v8_dir / m / "oof_preds.json"
        if not op.exists():
            continue
        od = json.loads(op.read_text())["cal"]
        b4, b5, b14 = [], [], []
        for d in pack14["drug_names"]:
            ys, ps = [], []
            for s in pub_ids:
                if d in pub_labels[s] and s in od.get(d, {}):
                    ys.append(pub_labels[s][d]); ps.append(od[d][s])
            if ys:
                br = float(np.mean((np.array(ps) - np.array(ys)) ** 2))
                b14.append(br)
                if d in ("ciprofloxacin", "clindamycin", "erythromycin", "oxacillin"): b4.append(br)
                if d in ("cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "oxacillin"): b5.append(br)
        pub_oof[m] = {"brier_4drug_clean": round(float(np.mean(b4)), 5), "brier_5drug": round(float(np.mean(b5)), 5), "brier_14drug": round(float(np.mean(b14)), 5)}
        print(f"  v8_{m:26s} 4D_clean={pub_oof[m]['brier_4drug_clean']:.5f} 5D={pub_oof[m]['brier_5drug']:.5f} 14D={pub_oof[m]['brier_14drug']:.5f}", flush=True)
    report["public_5fold_1750_oof"] = pub_oof
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

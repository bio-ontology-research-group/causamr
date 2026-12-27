#!/usr/bin/env python3
"""Train missing matched circuit-free `v9_sio_kg_only_full` arms for SA and PA on ORIX CPU.

Provides complete 2x2 matched ablations (full vs no_rgcn/no_curated x with/without do())
using identical packs, splits, hyperparameters, calibration, and seeds as benchmark_v9_sio_do.py.
Does not modify any existing v9 output directories.
"""
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import (
    PA_TAXON,
    SA_TAXON,
    _train_pa_fold,
    _train_sa_one,
    fit_temperature,
    predict_fp64,
)
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import (
    AB_NORM,
    eval_panel,
    mash_clusters,
)
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_A1,
    DRUGS_PANEL_A1_CLEAN,
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    SAUDI_TO_EXT14,
    extract_saudi_events,
    predict_ensemble_fp64,
    sha256_file,
)
from common.knowledge.neural.mechanistic.kg_prior import (
    compile_kg_prior,
    load_mechanistic_kg,
)

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
OUT = CK / "ismb2027" / "matched_ablations"


def paired_cluster_bootstrap(y_by_drug, p1_by_drug, p2_by_drug, drugs, clusters, n_boot=20000, seed=20261227):
    """Exact paired cluster bootstrap for mean macro-Brier difference (p1 - p2)."""
    cl_list = sorted(set(clusters.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=n_boot).astype(np.float64)

    obs_b1, obs_b2 = [], []
    dist_b1 = np.zeros(n_boot, dtype=np.float64)
    dist_b2 = np.zeros(n_boot, dtype=np.float64)
    used = 0
    for d in drugs:
        sids = sorted(s for s in y_by_drug.get(d, {}) if s in p1_by_drug.get(d, {}) and s in p2_by_drug.get(d, {}) and s in clusters)
        if not sids:
            continue
        used += 1
        y = np.array([float(y_by_drug[d][s]) for s in sids])
        p1 = np.array([float(p1_by_drug[d][s]) for s in sids])
        p2 = np.array([float(p2_by_drug[d][s]) for s in sids])
        obs_b1.append(float(np.mean((p1 - y) ** 2)))
        obs_b2.append(float(np.mean((p2 - y) ** 2)))
        cn = np.zeros(n_cl)
        se1 = np.zeros(n_cl)
        se2 = np.zeros(n_cl)
        for s, yv, v1, v2 in zip(sids, y, p1, p2):
            ci = cl_idx[clusters[s]]
            cn[ci] += 1.0
            se1[ci] += (v1 - yv) ** 2
            se2[ci] += (v2 - yv) ** 2
        denom = np.maximum(w @ cn, 1.0)
        dist_b1 += (w @ se1) / denom
        dist_b2 += (w @ se2) / denom

    dist_b1 /= max(used, 1)
    dist_b2 /= max(used, 1)
    diff = dist_b1 - dist_b2
    obs1 = float(np.mean(obs_b1))
    obs2 = float(np.mean(obs_b2))
    # Binary call disagreement on pooled observations
    n_obs = 0
    n_dis = 0
    err1 = 0
    err2 = 0
    for d in drugs:
        for s, yv in y_by_drug.get(d, {}).items():
            if s in p1_by_drug.get(d, {}) and s in p2_by_drug.get(d, {}):
                n_obs += 1
                c1 = 1 if p1_by_drug[d][s] >= 0.5 else 0
                c2 = 1 if p2_by_drug[d][s] >= 0.5 else 0
                y_int = int(round(float(yv)))
                if c1 != c2:
                    n_dis += 1
                if c1 != y_int:
                    err1 += 1
                if c2 != y_int:
                    err2 += 1
    return {
        "n_drugs": used,
        "n_obs": n_obs,
        "brier_1": round(obs1, 6),
        "brier_2": round(obs2, 6),
        "diff_1_minus_2": round(obs1 - obs2, 6),
        "ci95_low": round(float(np.percentile(diff, 2.5)), 6),
        "ci95_high": round(float(np.percentile(diff, 97.5)), 6),
        "n_disagreements": n_dis,
        "disagreement_rate": round(n_dis / max(n_obs, 1), 6),
        "errors_1": err1,
        "errors_2": err2,
        "error_diff_1_minus_2": err1 - err2,
    }


def run_sa_kg_only_full():
    t0 = time.monotonic()
    torch.set_num_threads(12)
    sa_out = OUT / "sa_v9_sio_kg_only_full"
    sa_out.mkdir(parents=True, exist_ok=True)

    pack_path = BASE / "mrsa-mechanistic-v6/saudi-external/public-models/sa-public-ext14-pack.json"
    heldout_feats_path = BASE / "mrsa-mechanistic-v6/public-benchmarks/features/pub_heldout_amrfinder_features.json"
    kg_v9_path = CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json"

    pack = json.loads(pack_path.read_text())
    kg_v9, _ = load_mechanistic_kg(kg_v9_path)
    drug_names, drug_iris = pack["drug_names"], pack["drugs"]
    sample_events, all_labels = pack["sample_events"], pack["all_public_labels"]
    all_ids = sorted(sample_events.keys())

    prior = compile_kg_prior(
        kg_v9, drug_iris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=False
    )

    # 1. Exact same 5-fold public-1,750 CV as benchmark_v9_sio_do.py
    device = torch.device("cpu")
    best_cv, best_lr, best_ep_med, best_oof = float("inf"), 0.005, 25, None
    for lr in (0.002, 0.005, 0.01):
        fbs, eps, oof_m = [], [], {}
        for fn in sorted(pack["folds"].keys()):
            fp = pack["folds"][fn]
            res = _train_sa_one(
                prior, sample_events, fp["dev_ids"], all_labels,
                fp["test_ids_features_only"], all_labels, drug_iris,
                lr=lr, epochs=45, seed=0, device=device, select_best=True,
            )
            eps.append(res["best_epoch"])
            fbs.append(res["best_brier"])
            for i, sid in enumerate(fp["test_ids_features_only"]):
                oof_m[sid] = res["val_logits"][i]
        mb = float(np.mean(fbs))
        if mb < best_cv:
            best_cv = mb
            best_lr = lr
            best_ep_med = max(12, int(round(float(np.median(eps)))))
            best_oof = oof_m

    temps = {}
    oof_cal = {d: {} for d in drug_names}
    for di, (dn, diri) in enumerate(zip(drug_names, drug_iris)):
        zs, ys = [], []
        for sid in all_ids:
            lbl = all_labels.get(sid, {}).get(diri)
            if sid in best_oof and lbl in ("R", "S"):
                zs.append(float(best_oof[sid][di]))
                ys.append(1.0 if lbl == "R" else 0.0)
        t_opt = fit_temperature(np.array(zs), np.array(ys)) if len(ys) >= 20 else 1.0
        temps[dn] = round(t_opt, 6)
        for sid in all_ids:
            if sid in best_oof:
                oof_cal[dn][sid] = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(best_oof[sid][di]) / t_opt)))))

    # 2. 3-seed frozen checkpoints on full Public-1,750
    ckpts, ckpt_paths = [], []
    for sd in (0, 1, 2):
        res = _train_sa_one(
            prior, sample_events, all_ids, all_labels, [], {}, drug_iris,
            lr=best_lr, epochs=best_ep_med, seed=sd, device=device, select_best=False,
        )
        ckpt = {
            "arm_name": "v9_sio_kg_only_full",
            "mode": "mechanistic_full",
            "use_do_circuit": False,
            "taxon": SA_TAXON,
            "seed": sd,
            "lr": best_lr,
            "epochs": best_ep_med,
            "drug_names": drug_names,
            "drug_iris": drug_iris,
            "raw_vocab": res["raw_vocab"],
            "state_dict": res["state_dict"],
            "calibration_temperatures": temps,
            "scope": "public_1750_v9_sio_kg_only_full_matched_ablation",
        }
        cp = sa_out / f"seed-{sd}.pt"
        torch.save(ckpt, cp)
        ckpts.append(ckpt)
        ckpt_paths.append(cp)

    # 3. Held-out external public SA predictions (n=2,574 QC-passed)
    heldout_raw = json.loads(heldout_feats_path.read_text())
    ho_ids = sorted(heldout_raw.keys())
    ho_samples = []
    for gid in ho_ids:
        seen_f = {}
        for o in heldout_raw[gid].get("observations", []):
            if o.get("status", "accepted") != "accepted":
                continue
            feat = o.get("feature_id") or o.get("feature")
            if not feat:
                continue
            raw_d = o.get("raw") or {}
            st = raw_d.get("Subtype") or o.get("subtype") or raw_d.get("Type") or "UNKNOWN"
            ident, cov = float(o.get("identity_pct", 100.0)), float(o.get("coverage_pct", 100.0))
            method = str(raw_d.get("Method") or "EXACTX")
            if feat not in seen_f or ident * cov > seen_f[feat][0]:
                seen_f[feat] = (ident * cov, {"feature": feat, "subtype": str(st), "identity": ident, "coverage": cov, "method": method})
        ho_samples.append({"events": [seen_f[f][1] for f in sorted(seen_f)]})

    logits_ens = np.zeros((len(ho_ids), len(drug_names)), dtype=np.float64)
    for ck in ckpts:
        logits_ens += predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], ho_samples)
    logits_ens /= len(ckpts)

    ho_raw, ho_cal = {d: {} for d in drug_names}, {d: {} for d in drug_names}
    for di, dn in enumerate(drug_names):
        t_opt = temps[dn]
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di], -40.0, 40.0)))
        pc = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di] / t_opt, -40.0, 40.0)))
        for i, gid in enumerate(ho_ids):
            ho_raw[dn][gid] = float(pr[i])
            ho_cal[dn][gid] = float(pc[i])
    (sa_out / "heldout_preds_fp64.json").write_text(json.dumps({"raw": ho_raw, "cal": ho_cal}))

    # Evaluate on public panels vs v9_sio_do_full
    v6_work = BASE / "mrsa-mechanistic-v6"
    pb = v6_work / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    labels, pmids = defaultdict(dict), defaultdict(set)
    with (v6_work / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            for tok in str(r.get("PMID") or r.get("PubMed") or "").replace(";", ",").split(","):
                if tok.strip():
                    pmids[gid].add(tok.strip())
            if ab and ph in ("resistant", "susceptible"):
                labels[gid][ab] = 1 if ph == "resistant" else 0
    cl_map = mash_clusters(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    kumar_ids = [g for g in held_qc_ids if "32025709" in pmids[g]]
    bradley_ids = [g for g in held_qc_ids if "26686880" in pmids[g]]

    v9_do_full_ho = json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"]
    v9_do_norgcn_ho = json.loads((CK / "v9_sio_do/sa/v9_sio_do_no_rgcn/heldout_preds_fp64.json").read_text())["cal"]
    v9_kg_norgcn_ho = json.loads((CK / "v9_sio_do/sa/v9_sio_kg_only_no_rgcn/heldout_preds_fp64.json").read_text())["cal"]
    pub_callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    cat_calls = pub_callers["catalogue_v7_clsi_meca"].get("calls", {})
    cat_probs = pub_callers["catalogue_v7_clsi_meca"]["probs"]

    def make_dual_pub(vp):
        dual = {}
        for d in set(cat_probs) | set(vp):
            dual[d] = {}
            sv = d if d in vp else ("oxacillin" if d == "methicillin" else None)
            for g in held_qc_ids:
                pc = cat_probs.get(d, {}).get(g)
                pv = vp.get(sv, {}).get(g) if sv else None
                cc = cat_calls.get(d, {}).get(g)
                if d == "cefoxitin" and pc is not None:
                    dual[d][g] = pc
                elif pc is not None and pv is not None:
                    dual[d][g] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][g] = pv
                elif pc is not None:
                    dual[d][g] = pc
        return dual

    pub_models = {
        "v9_sio_kg_only_full_cal": ho_cal,
        "v9_sio_do_full_cal": v9_do_full_ho,
        "v9_sio_kg_only_no_rgcn_cal": v9_kg_norgcn_ho,
        "v9_sio_do_no_rgcn_cal": v9_do_norgcn_ho,
        "v9_dual_kg_only_full": make_dual_pub(ho_cal),
        "v9_dual_sio_do_full": make_dual_pub(v9_do_full_ho),
    }
    panels = {
        "kumar_2020_6drug": (kumar_ids, ["ciprofloxacin", "erythromycin", "fusidic_acid", "gentamicin", "rifampicin", "tetracycline"]),
        "bradley_2015_10drug": (bradley_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "fistarol_heldout_5drug_clean": (held_qc_ids, ["ciprofloxacin", "clindamycin", "erythromycin", "methicillin", "oxacillin"]),
        "all_heldout_11drug_clean": (held_qc_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "all_heldout_12drug_incl_cefoxitin": (held_qc_ids, ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
    }
    pub_eval = {}
    pub_paired = {}
    for pname, (gids, drugs) in panels.items():
        pub_eval[pname] = eval_panel(pub_models, gids, labels, drugs, cl_map, ref_name="v9_sio_do_full_cal")
        y_by_d = {d: {g: labels[g][d] for g in gids if d in labels[g]} for d in drugs}
        def _alias(pm):
            out_m = dict(pm)
            if "methicillin" not in out_m and "oxacillin" in out_m:
                out_m["methicillin"] = out_m["oxacillin"]
            return out_m
        pub_paired[pname] = {
            "do_full_vs_kg_only_full": paired_cluster_bootstrap(y_by_d, _alias(v9_do_full_ho), _alias(ho_cal), drugs, cl_map),
            "do_norgcn_vs_kg_only_norgcn": paired_cluster_bootstrap(y_by_d, _alias(v9_do_norgcn_ho), _alias(v9_kg_norgcn_ho), drugs, cl_map),
        }

    # 4. Saudi PRJEB59751 (n=582) CPU FP64 inference & matched 2x2 paired bootstrap!
    saudi_root = v6_work / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast, summarize_panel

    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    sids_all = sorted(saudi_feats_raw.keys())
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(saudi_feats_raw[s], subtypes_v9) for s in sids_all}

    saudi_raw, saudi_cal, _ = predict_ensemble_fp64(ckpt_paths, prior, sids_all, events_by_sid)

    saudi_callers = json.loads((saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    s_cat_probs = saudi_callers["catalogue_18drug_clsi_meca"]["probs"]
    s_cat_calls = saudi_callers["catalogue_18drug_clsi_meca"]["calls"]

    saudi_dual_kg_full = {}
    for d in sorted(set(s_cat_probs) | set(saudi_cal)):
        saudi_dual_kg_full[d] = {}
        for s in sids_all:
            pc = s_cat_probs.get(d, {}).get(s)
            pv = saudi_cal.get(d, {}).get(s)
            cc = s_cat_calls.get(d, {}).get(s)
            if d == "cefoxitin" and pc is not None:
                saudi_dual_kg_full[d][s] = pc
            elif pc is not None and pv is not None:
                saudi_dual_kg_full[d][s] = max(pc, pv) if cc == "R" else pv
            elif pv is not None:
                saudi_dual_kg_full[d][s] = pv
            elif pc is not None:
                saudi_dual_kg_full[d][s] = pc

    (sa_out / "saudi_preds_fp64.json").write_text(json.dumps({
        "raw": saudi_raw, "cal": saudi_cal, "dual": saudi_dual_kg_full,
        "checkpoint_sha256s": [sha256_file(p) for p in ckpt_paths],
    }))

    qc_rows = {}
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_rows[r["sample_id"]] = r["qc_pass"].strip().lower() == "true"
    qc_pass_ids = {s for s, ok in qc_rows.items() if ok}
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    eval_ids_qc = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", eval_ids_qc, threshold=0.005)
    cl_saudi_map = {}
    for ci, members in enumerate(clusters_qc):
        for s in members:
            cl_saudi_map[s] = ci

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    saudi_models = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_do_full_raw": frozen_saudi["v9_sio_do_full_raw"],
        "v9_sio_kg_only_full_cal": saudi_cal,
        "v9_sio_kg_only_full_raw": saudi_raw,
        "v9_sio_do_no_rgcn_cal": frozen_saudi["v9_sio_do_no_rgcn_cal"],
        "v9_sio_kg_only_no_rgcn_cal": frozen_saudi["v9_sio_kg_only_no_rgcn_cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": saudi_dual_kg_full,
    }
    saudi_summary = {
        "panel_b12_excl_i": summarize_panel(saudi_models, {}, y_qc, DRUGS_PANEL_B12, clusters_qc, ref_model="v9_dual_sio_do_full"),
        "panel_b11_clean_excl_i": summarize_panel(saudi_models, {}, y_qc, DRUGS_PANEL_B11_CLEAN, clusters_qc, ref_model="v9_sio_do_full_cal"),
        "panel_a1_3drug_clean": summarize_panel(saudi_models, {}, y_qc, DRUGS_PANEL_A1_CLEAN, clusters_qc, ref_model="v9_sio_do_full_cal"),
    }
    saudi_paired = {}
    for pname, dlist in (("b12", DRUGS_PANEL_B12), ("b11_clean", DRUGS_PANEL_B11_CLEAN)):
        saudi_paired[pname] = {
            "do_full_cal_vs_kg_only_full_cal": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_full_cal"], saudi_models["v9_sio_kg_only_full_cal"], dlist, cl_saudi_map),
            "do_full_raw_vs_kg_only_full_raw": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_full_raw"], saudi_models["v9_sio_kg_only_full_raw"], dlist, cl_saudi_map),
            "do_norgcn_cal_vs_kg_only_norgcn_cal": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_no_rgcn_cal"], saudi_models["v9_sio_kg_only_no_rgcn_cal"], dlist, cl_saudi_map),
            "dual_do_full_vs_dual_kg_only_full": paired_cluster_bootstrap(y_qc, saudi_models["v9_dual_sio_do_full"], saudi_models["v9_dual_kg_only_full"], dlist, cl_saudi_map),
        }

    print(f"[SA matched] v9_sio_kg_only_full done in {time.monotonic() - t0:.1f}s (CV={best_cv:.5f}, lr={best_lr}, ep={best_ep_med})", flush=True)
    print("  Saudi B11 do_full vs kg_only_full:", saudi_paired["b11_clean"]["do_full_cal_vs_kg_only_full_cal"], flush=True)
    print("  Saudi B12 do_full vs kg_only_full:", saudi_paired["b12"]["do_full_cal_vs_kg_only_full_cal"], flush=True)
    return {
        "cv_brier": round(best_cv, 6),
        "selected_lr": best_lr,
        "selected_epochs": best_ep_med,
        "temperatures": temps,
        "public_eval": pub_eval,
        "public_paired": pub_paired,
        "saudi_summary": saudi_summary,
        "saudi_paired": saudi_paired,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def run_pa_kg_only_full():
    t0 = time.monotonic()
    torch.set_num_threads(12)
    pa_out = OUT / "pa_v9_sio_kg_only_full"
    pa_out.mkdir(parents=True, exist_ok=True)

    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pack = json.load(f)
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    gids, drugs = pack["gids"], pack["drug_order"]
    drug_iri_map = kg_v9["causal_circuit"]["drugs"]
    drug_iris = [drug_iri_map[d] for d in drugs]
    sample_labels = {g: {drug_iri_map[d]: v for d, v in pack["labels"][g].items() if d in drug_iri_map} for g in gids}
    fold_of, sevs = pack["fold_of"], pack["sample_events"]

    prior = compile_kg_prior(
        kg_v9, drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=False
    )
    device = torch.device("cpu")
    oof_logits = {g: np.zeros(len(drugs), dtype=np.float64) for g in gids}

    for outer in range(5):
        te = [g for g in gids if fold_of[g] == outer]
        dev = [g for g in gids if fold_of[g] != outer]
        in_val = [g for g in dev if fold_of[g] == (outer + 1) % 5]
        in_tr = [g for g in dev if fold_of[g] != (outer + 1) % 5]
        best_lr, best_ep, best_ib = 0.004, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _, _, _ = _train_pa_fold(
                prior,
                [{"events": sevs[g], "labels": sample_labels[g]} for g in in_tr],
                [{"events": sevs[g], "labels": sample_labels[g]} for g in in_val],
                lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True,
            )
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        tr_s = [{"events": sevs[g], "labels": sample_labels[g]} for g in dev]
        te_s = [{"events": sevs[g]} for g in te]
        acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, vl, _, _ = _train_pa_fold(
                prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False
            )
            acc += vl.astype(np.float64)
        acc /= 3.0
        for i, g in enumerate(te):
            oof_logits[g] = acc[i]

    probs = {
        d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[g][di])))))) for g in gids}
        for di, d in enumerate(drugs)
    }
    (pa_out / "oof_v9_sio_kg_only_full.json").write_text(json.dumps({"arm": "v9_sio_kg_only_full", "probs": probs}))

    # Paired bootstrap vs existing v9_sio_do_full & v9_sio_do_no_curated vs v9_sio_kg_only_no_curated
    do_full = json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_full.json").read_text())["probs"]
    do_nc = json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json").read_text())["probs"]
    kg_nc = json.loads((CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json").read_text())["probs"]

    y_by_d = {d: {g: (1.0 if pack["labels"][g][d] == "R" else 0.0) for g in gids if d in pack["labels"][g]} for d in drugs}
    paired = {
        "do_full_vs_kg_only_full": paired_cluster_bootstrap(y_by_d, do_full, probs, drugs, pack["clusters"]),
        "do_no_curated_vs_kg_only_no_curated": paired_cluster_bootstrap(y_by_d, do_nc, kg_nc, drugs, pack["clusters"]),
    }
    print(f"[PA matched] v9_sio_kg_only_full done in {time.monotonic() - t0:.1f}s", flush=True)
    print("  PA do_full vs kg_only_full:", paired["do_full_vs_kg_only_full"], flush=True)
    print("  PA do_nc vs kg_only_nc:", paired["do_no_curated_vs_kg_only_no_curated"], flush=True)
    return {
        "paired": paired,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = {
        "schema": "ismb2027-matched-ablations-v1",
        "sa": run_sa_kg_only_full(),
        "pa": run_pa_kg_only_full(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "matched_ablations_results.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

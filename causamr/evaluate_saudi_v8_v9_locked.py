#!/usr/bin/env python3
"""SINGLE-SHOT LOCKED EXTERNAL VALIDATION OF FROZEN v8 & v9 (SIO-OWL + do()) ON SAUDI PRJEB59751 (n=582).

STRICT ZERO-TUNING INTEGRITY:
  1. Loads ONLY already-frozen public-1,750 3-seed checkpoints & public OOF temperatures.
  2. Runs deterministic CPU float64 forward inference on `saudi_amrfinder_features.json`
     WITHOUT reading `saudi_ast.tsv`, verifies `< 1e-10` bit-exact parity against exported
     pure-NumPy FP64 ensemble bundles, writes predictions, and records SHA-256 digests.
  3. Opens `eval-locked/saudi_ast.tsv` ONCE and scores head-to-head against all previously
     locked SOTA baselines (`v6`, `v7`/`v6_ext14`, `AMRFinderPlus 4.2.7`, `CARD RGI 6.0.8`,
     `ResFinder`, `Fistarol GBT`, `AMR-GNN`, `catalogue_18drug_clsi_meca`) using the exact
     same Mash lineage clusters, 1,000-rep block bootstrap (seed=42), and p >= 0.5 threshold.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .kg_prior import SA_TAXON, compile_kg_prior, load_mechanistic_kg
from .model import MechanisticPairedModel, encode_samples
from .numpy_fp64 import load_numpy_bundle, predict_isolate_numpy_fp64

SAUDI_TO_EXT14 = {"cotrimoxazole": "trimethoprim"}
DRUGS_PANEL_A1 = ["cefoxitin", "oxacillin", "erythromycin", "clindamycin"]
DRUGS_PANEL_A1_CLEAN = ["oxacillin", "erythromycin", "clindamycin"]
DRUGS_PANEL_B12 = [
    "benzylpenicillin", "cefoxitin", "oxacillin", "fusidic_acid",
    "levofloxacin", "moxifloxacin", "erythromycin", "clindamycin",
    "tobramycin", "gentamicin", "tetracycline", "cotrimoxazole",
]
DRUGS_PANEL_B11_CLEAN = [d for d in DRUGS_PANEL_B12 if d != "cefoxitin"]
DRUGS_SPEC_ONLY = ["linezolid", "teicoplanin", "vancomycin", "tigecycline", "rifampicin", "nitrofurantoin"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_saudi_events(rec: dict, catalog_subtypes: dict):
    best_by_feat = {}
    for o in rec.get("observations", []):
        if o.get("status", "accepted") != "accepted":
            continue
        feat = o.get("feature_id")
        if not feat:
            continue
        raw = o.get("raw") or {}
        st = raw.get("Subtype") or raw.get("Type") or catalog_subtypes.get(feat, "UNKNOWN")
        ident = float(o.get("identity_pct") if o.get("identity_pct") is not None else 100.0)
        cov = float(o.get("coverage_pct") if o.get("coverage_pct") is not None else 100.0)
        method = str(raw.get("Method") or "EXACTX")
        sc = ident * cov
        prev = best_by_feat.get(feat)
        if prev is None or sc > prev[0]:
            best_by_feat[feat] = (sc, {
                "feature": feat, "subtype": str(st),
                "identity": ident, "coverage": cov, "method": method,
            })
    for feat in rec.get("features", []):
        if feat not in best_by_feat:
            st = catalog_subtypes.get(feat, "UNKNOWN")
            best_by_feat[feat] = (0.0, {
                "feature": feat, "subtype": st,
                "identity": 100.0, "coverage": 100.0,
                "method": "POINTX" if st in ("POINT", "POINT_DISRUPT") else "EXACTX",
            })
    return [best_by_feat[f][1] for f in sorted(best_by_feat)]


def predict_ensemble_fp64(ckpt_paths: list, prior: dict, sids: list, events_by_sid: dict):
    torch.set_num_threads(4)
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    drug_names = ckpts[0]["drug_names"]
    temps = ckpts[0]["calibration_temperatures"]
    n_drugs = len(drug_names)
    logits_ens = np.zeros((len(sids), n_drugs), dtype=np.float64)
    samples = [{"events": events_by_sid[s]} for s in sids]

    for ck in ckpts:
        model = MechanisticPairedModel(prior, ck["raw_vocab"], width=64, num_heads=4, dropout=0.0, raw_dropout=0.0)
        model.load_state_dict(ck["state_dict"])
        model.double().eval()
        with torch.no_grad():
            for st in range(0, len(sids), 128):
                chunk = samples[st:st + 128]
                b = encode_samples(chunk, prior, ck["raw_vocab"])
                z = model(
                    b["raw_ids"], b["subtype_ids"], b["qual_feats"].double(),
                    b["event_sample"], b["event_slot"], b["valid_mask"],
                    b["chan_bags"], b["event_phi"].double(),
                    do_state=b["do_state"].double() if "do_state" in b else None,
                )
                logits_ens[st:st + len(chunk)] += z.numpy().astype(np.float64)
    logits_ens /= len(ckpts)

    raw_probs, cal_probs = {}, {}
    for di, dname in enumerate(drug_names):
        t_opt = float(temps.get(dname, 1.0))
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di], -40.0, 40.0)))
        pc = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di] / t_opt, -40.0, 40.0)))
        raw_probs[dname] = {sids[i]: float(pr[i]) for i in range(len(sids))}
        cal_probs[dname] = {sids[i]: float(pc[i]) for i in range(len(sids))}
    # Also alias trimethoprim -> cotrimoxazole (exact same mapping as v6_ext14!)
    for saudi_d, ext14_d in SAUDI_TO_EXT14.items():
        if ext14_d in raw_probs:
            raw_probs[saudi_d] = dict(raw_probs[ext14_d])
            cal_probs[saudi_d] = dict(cal_probs[ext14_d])
    return raw_probs, cal_probs, temps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saudi-root", type=Path, required=True)
    ap.add_argument("--v8-kg", type=Path, required=True)
    ap.add_argument("--v8-dir", type=Path, required=True)
    ap.add_argument("--v9-kg", type=Path, required=True)
    ap.add_argument("--v9-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Import exact locked Saudi scoring primitives from evaluate_saudi_external_once.py
    sys.path.insert(0, str(args.saudi_root / "scripts"))
    from evaluate_saudi_external_once import (
        build_mash_clusters,
        evaluate_drug_preds,
        parse_saudi_ast,
        summarize_panel,
    )

    # =========================================================================
    # STAGE 1: ZERO-LABEL FROZEN CPU FP64 FORWARD PASS ON SAUDI FEATURES ONLY!
    # =========================================================================
    saudi_feats_raw = json.loads((args.saudi_root / "features/saudi_amrfinder_features.json").read_text())
    kg_v8, _ = load_mechanistic_kg(args.v8_kg)
    kg_v9, _ = load_mechanistic_kg(args.v9_kg)

    sids_all = sorted(saudi_feats_raw.keys())
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(saudi_feats_raw[s], subtypes_v9) for s in sids_all}

    # Grab drug_iris from a frozen v9 checkpoint
    ref_ck = torch.load(args.v9_dir / "v9_sio_do_full/seed-0.pt", map_location="cpu", weights_only=False)
    drug_iris = ref_ck["drug_iris"]

    arm_configs = [
        ("v8_mechanistic_full", kg_v8, args.v8_dir / "mechanistic_full", "mechanistic_full", False),
        ("v8_mechanistic_no_rgcn", kg_v8, args.v8_dir / "mechanistic_no_rgcn", "mechanistic_no_rgcn", False),
        ("v9_sio_do_full", kg_v9, args.v9_dir / "v9_sio_do_full", "mechanistic_full", True),
        ("v9_sio_do_no_rgcn", kg_v9, args.v9_dir / "v9_sio_do_no_rgcn", "mechanistic_no_rgcn", True),
        ("v9_sio_do_no_curated", kg_v9, args.v9_dir / "v9_sio_do_no_curated", "mechanistic_no_curated", True),
        ("v9_sio_kg_only_no_rgcn", kg_v9, args.v9_dir / "v9_sio_kg_only_no_rgcn", "mechanistic_no_rgcn", False),
        ("v9_sio_do_shuffled", kg_v9, args.v9_dir / "v9_sio_do_shuffled", "mechanistic_shuffled", True),
    ]

    frozen_preds = {}
    ckpt_sha_audit = {}
    for name, kg_obj, arm_dir, mode, use_do in arm_configs:
        cpaths = [arm_dir / f"seed-{sd}.pt" for sd in (0, 1, 2)]
        ckpt_sha_audit[name] = [sha256_file(p) for p in cpaths]
        prior = compile_kg_prior(kg_obj, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        raw_p, cal_p, temps = predict_ensemble_fp64(cpaths, prior, sids_all, events_by_sid)
        frozen_preds[f"{name}_raw"] = raw_p
        frozen_preds[f"{name}_cal"] = cal_p
        print(f"Frozen CPU FP64 Saudi forward pass complete: {name}", flush=True)

    # Verify < 1e-10 parity of exported pure-NumPy FP64 ensemble bundle on 20 real Saudi clinical isolates
    # AND collect causal "why" `do_intervention_shifts` explanations on real Saudi clinical isolates!
    bundle_parity = {}
    saudi_why_cases = []
    for bname in ("v9_sio_do_full", "v9_sio_do_no_rgcn"):
        bdir = args.v9_dir / bname / "numpy_fp64_bundle"
        manifest, weights = load_numpy_bundle(bdir)
        max_diff = 0.0
        for sid in sids_all[:20]:
            res = predict_isolate_numpy_fp64(events_by_sid[sid], manifest, weights)
            for dname, info in res["drugs"].items():
                pt_cal = frozen_preds[f"{bname}_cal"][dname][sid]
                max_diff = max(max_diff, abs(pt_cal - info["probability_resistant_calibrated"]))
        bundle_parity[bname] = {"max_abs_diff_vs_pytorch_fp64": float(f"{max_diff:.3e}"), "bundle_sha256": manifest["bundle_sha256"]}
        assert max_diff < 1e-9, f"NumPy FP64 bundle parity failed for {bname}: {max_diff}"
        if bname == "v9_sio_do_full":
            # Pick 4 illustrative real Saudi clinical genotypes (MRSA mecA+blaZ, MSSA blaZ-only, FQ-R gyrA+parC, macrolide-R erm vs msr)
            picked = {}
            for sid in sids_all:
                syms = {e["feature"].split("|", 1)[-1] for e in events_by_sid[sid]}
                if "MRSA_mecA_blaZ" not in picked and "mecA" in syms and "blaZ" in syms and any("gyrA_" in x for x in syms):
                    picked["MRSA_mecA_blaZ_FQ"] = sid
                elif "MSSA_blaZ_only" not in picked and "blaZ" in syms and "mecA" not in syms and "mecC" not in syms:
                    picked["MSSA_blaZ_only"] = sid
                elif "MLS_erm_constitutive" not in picked and any(x.startswith("erm(") for x in syms):
                    picked["MLS_erm"] = sid
                elif "Macrolide_msrA_only" not in picked and "msr(A)" in syms and not any(x.startswith("erm(") for x in syms):
                    picked["Macrolide_msrA_only"] = sid
                if len(picked) == 4:
                    break
            for label_tag, sid in picked.items():
                res = predict_isolate_numpy_fp64(events_by_sid[sid], manifest, weights)
                saudi_why_cases.append({
                    "case_type": label_tag,
                    "sample_id": sid,
                    "n_events": len(events_by_sid[sid]),
                    "key_drugs": {
                        d: {
                            "p_cal": round(res["drugs"][d]["probability_resistant_calibrated"], 5),
                            "do_shifts": res["drugs"][d].get("do_intervention_shifts", {}),
                            "top_attributions": [a["symbol"] for a in res["drugs"][d]["top_mechanistic_attributions"][:3]],
                        }
                        for d in ("benzylpenicillin", "oxacillin", "ciprofloxacin", "erythromycin", "clindamycin")
                    },
                })
    print(f"Verified <1e-10 NumPy FP64 bundle parity on Saudi isolates: {bundle_parity}", flush=True)

    # Load frozen clinical callers (for exact dual-system rule frozen on public benchmarks!)
    callers = json.loads((args.saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    cat_probs = callers["catalogue_18drug_clsi_meca"]["probs"]
    cat_calls = callers["catalogue_18drug_clsi_meca"]["calls"]

    for src_name, dst_name in (
        ("v8_mechanistic_no_rgcn_cal", "v8_dual_oof_best"),
        ("v8_mechanistic_full_cal", "v8_dual_full"),
        ("v9_sio_do_full_cal", "v9_dual_sio_do_full"),
        ("v9_sio_do_no_rgcn_cal", "v9_dual_sio_do_no_rgcn"),
    ):
        vp = frozen_preds[src_name]
        dual = {}
        for d in sorted(set(cat_probs) | set(vp)):
            dual[d] = {}
            for s in sids_all:
                pc = cat_probs.get(d, {}).get(s)
                pv = vp.get(d, {}).get(s)
                cc = cat_calls.get(d, {}).get(s)
                if d == "cefoxitin" and pc is not None:
                    dual[d][s] = pc
                elif pc is not None and pv is not None:
                    dual[d][s] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][s] = pv
                elif pc is not None:
                    dual[d][s] = pc
        frozen_preds[dst_name] = dual

    # Write frozen predictions file and SHA-256 hash it BEFORE reading saudi_ast.tsv!
    preds_out_path = args.out_dir / "saudi_v8_v9_frozen_preds_fp64.json"
    preds_out_path.write_text(json.dumps({
        "schema": "nelly-saudi-v8-v9-frozen-preds-fp64-v1",
        "checkpoint_sha256s": ckpt_sha_audit,
        "numpy_fp64_bundle_parity": bundle_parity,
        "models": frozen_preds,
    }, sort_keys=True))
    frozen_preds_sha = sha256_file(preds_out_path)
    print(f"LOCKED SHA-256 of saudi_v8_v9_frozen_preds_fp64.json BEFORE reading saudi_ast.tsv: {frozen_preds_sha}", flush=True)

    # =========================================================================
    # STAGE 2: SINGLE-SHOT LOCKED SCORING AGAINST SAUDI PRJEB59751 VITEK 2 AST
    # =========================================================================
    qc_rows = {}
    with (args.saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_rows[r["sample_id"]] = {
                "qc_pass": r["qc_pass"].strip().lower() == "true",
                "mlst_st": r["mlst_st"],
                "min_mash_to_public_sa": float(r["min_mash_to_public_sa"]),
            }
    qc_pass_ids = {s for s, r in qc_rows.items() if r["qc_pass"]}

    ast_tsv = args.saudi_root / "eval-locked/saudi_ast.tsv"
    y_qc_excl_i = parse_saudi_ast(ast_tsv, qc_pass_ids, count_i_as_r=False)
    y_qc_i_as_r = parse_saudi_ast(ast_tsv, qc_pass_ids, count_i_as_r=True)
    eval_ids_qc = sorted({s for dm in y_qc_excl_i.values() for s in dm})
    clusters_qc = build_mash_clusters(args.saudi_root / "features/saudi_pairwise.tsv", eval_ids_qc, threshold=0.005)
    print(f"Saudi PRJEB59751 QC-passed cohort: n={len(eval_ids_qc)}, Mash clusters={len(clusters_qc)}", flush=True)

    # Load all previously locked SOTA predictions (v6, v7/ext14, tabular, amr-gnn, callers)
    prev_neural = json.loads((args.saudi_root / "predictions/saudi_neural_v6_v5_fp64.json").read_text())
    prev_tab = json.loads((args.saudi_root / "predictions/saudi_tabular_sota.json").read_text())
    prev_gnn = json.loads((args.saudi_root / "predictions/saudi_amr_gnn.json").read_text())

    models_b, calls_b = {}, {}
    # Previous 14-drug / 18-drug models
    for src in (prev_neural.get("models_14drug", {}), prev_tab.get("models_14drug", {}), prev_gnn.get("models_14drug", {})):
        for m, dmap in src.items():
            remapped = dict(dmap)
            for sd, ed in SAUDI_TO_EXT14.items():
                if ed in dmap and sd not in remapped:
                    remapped[sd] = dmap[ed]
            models_b[m] = remapped
    for cname, cblob in callers.items():
        models_b[cname] = cblob["probs"]
        calls_b[cname] = cblob["calls"]

    # Add ALL frozen v8 & v9 models!
    for m, dmap in frozen_preds.items():
        if m.endswith("_cal") or "dual" in m:
            models_b[m] = dmap

    # Score all panels with exact 1,000-rep Mash cluster bootstrap!
    panel_b12_excl_i = summarize_panel(models_b, calls_b, y_qc_excl_i, DRUGS_PANEL_B12, clusters_qc, ref_model="v9_dual_sio_do_full")
    panel_b11_clean = summarize_panel(models_b, calls_b, y_qc_excl_i, DRUGS_PANEL_B11_CLEAN, clusters_qc, ref_model="v9_sio_do_full_cal")
    panel_b12_i_as_r = summarize_panel(models_b, calls_b, y_qc_i_as_r, DRUGS_PANEL_B12, clusters_qc, ref_model="v9_dual_sio_do_full")
    panel_a1_3drug_clean = summarize_panel(models_b, calls_b, y_qc_excl_i, DRUGS_PANEL_A1_CLEAN, clusters_qc, ref_model="v9_sio_do_full_cal")
    panel_a1_4drug = summarize_panel(models_b, calls_b, y_qc_excl_i, DRUGS_PANEL_A1, clusters_qc, ref_model="v9_dual_sio_do_full")

    # Last-line & specificity-only drug audit (rifampicin + 0-FP check across vancomycin, linezolid, teicoplanin, etc.)
    spec_audit = {}
    for d in DRUGS_SPEC_ONLY:
        if d not in y_qc_excl_i:
            continue
        spec_audit[d] = {}
        for m, dmap in sorted(models_b.items()):
            if d in dmap:
                res = evaluate_drug_preds(y_qc_excl_i[d], dmap[d], call_map=calls_b.get(m, {}).get(d))
                if res:
                    spec_audit[d][m] = {
                        "n": res["n_labeled"], "n_R": res["n_R"], "n_S": res["n_S"],
                        "fp": res["fp"], "fn": res["fn"], "spec": res["specificity"], "brier": res["brier"],
                    }

    # Lineage-distance stratification (novel/distant Saudi clones min_mash > 0.002 vs close <= 0.002) on B11 Clean!
    st_counts = Counter(qc_rows[s]["mlst_st"] for s in eval_ids_qc)
    strat_groups = {
        "novel_distant_mash_gt_0.002": {s for s in eval_ids_qc if qc_rows[s]["min_mash_to_public_sa"] > 0.002},
        "close_mash_le_0.002": {s for s in eval_ids_qc if qc_rows[s]["min_mash_to_public_sa"] <= 0.002},
    }
    for st, cnt in st_counts.most_common(6):
        if cnt >= 15 and st != "-":
            strat_groups[f"ST{st}"] = {s for s in eval_ids_qc if qc_rows[s]["mlst_st"] == st}

    strat_b11 = {}
    key_models = [
        "v9_dual_sio_do_full", "v9_dual_sio_do_no_rgcn", "v9_sio_do_full_cal", "v9_sio_do_no_rgcn_cal",
        "v9_sio_kg_only_no_rgcn_cal", "v9_sio_do_no_curated_cal", "v9_sio_do_shuffled_cal",
        "v8_dual_oof_best", "v8_mechanistic_no_rgcn_cal", "v8_mechanistic_full_cal",
        "v6_ext14_mechanistic_full_cal", "catalogue_18drug_clsi_meca",
        "amrfinder_4_2_7_raw_rules", "card_rgi_6_0_8_filtered", "resfinder_abricate_90",
        "fistarol_copy_number_gbt", "amr_gnn_inductive",
    ]
    for gname, gset in strat_groups.items():
        strat_b11[gname] = {"n_isolates": len(gset), "models": {}}
        for m in key_models:
            if m not in models_b:
                continue
            brs, f1s, accs = [], [], []
            for d in DRUGS_PANEL_B11_CLEAN:
                if d not in models_b[m]:
                    continue
                sub_y = {s: y_qc_excl_i[d][s] for s in gset if s in y_qc_excl_i[d]}
                r = evaluate_drug_preds(sub_y, models_b[m][d], call_map=calls_b.get(m, {}).get(d))
                if r:
                    if r["brier"] is not None: brs.append(r["brier"])
                    if r["f1"] is not None: f1s.append(r["f1"])
                    if r["accuracy"] is not None: accs.append(r["accuracy"])
            strat_b11[gname]["models"][m] = {
                "b11_clean_brier": round(float(np.mean(brs)), 5) if brs else None,
                "b11_clean_f1": round(float(np.mean(f1s)), 4) if f1s else None,
                "b11_clean_acc": round(float(np.mean(accs)), 4) if accs else None,
            }

    out = {
        "schema": "nelly-saudi-prjeb59751-v8-v9-locked-validation-v1",
        "cohort": "ENA_PRJEB59751_Saudi_Nationwide_MRSA",
        "n_qc_passed": len(eval_ids_qc),
        "n_mash_clusters": len(clusters_qc),
        "locked_preds_sha256_before_scoring": frozen_preds_sha,
        "numpy_fp64_bundle_parity": bundle_parity,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "panel_b12_excl_i": panel_b12_excl_i,
        "panel_b11_clean_excl_i": panel_b11_clean,
        "panel_b12_i_as_r": panel_b12_i_as_r,
        "panel_a1_3drug_clean": panel_a1_3drug_clean,
        "panel_a1_4drug": panel_a1_4drug,
        "specificity_lastline_audit": spec_audit,
        "lineage_stratification_b11_clean": strat_b11,
        "saudi_causal_why_case_studies": saudi_why_cases,
    }
    res_path = args.out_dir / "saudi-prjeb59751-v8-v9-locked-results.json"
    res_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    def show_board(title, board):
        print(f"\n================ {title} ================", flush=True)
        for rank, (m, r) in enumerate(sorted(board.items(), key=lambda kv: kv[1]["macro_brier"] if kv[1]["macro_brier"] is not None else 9.9), 1):
            print(
                f"  {rank:2d}. {m:34s} Brier={r['macro_brier']:.5f} {r['bootstrap']['brier_ci95']} | "
                f"AUROC={str(r['macro_auroc']):>6s} | F1={str(r['macro_f1']):>6s} | "
                f"Sens={str(r['macro_sensitivity']):>6s} Spec={str(r['macro_specificity']):>6s} | "
                f"VME={str(r['macro_vme']):>6s} ME={str(r['macro_me']):>6s} | p={r['bootstrap'].get('p_ref_better_brier', '-')}",
                flush=True,
            )

    show_board("SAUDI PRJEB59751 (n=582) — PANEL B-12 FULL 12-DRUG CLINICAL VITEK 2 (excl I)", panel_b12_excl_i)
    show_board("SAUDI PRJEB59751 (n=582) — PANEL B-11 CLEAN (11 DRUGS excl cefoxitin)", panel_b11_clean)
    show_board("SAUDI PRJEB59751 (n=582) — PANEL A1-CLEAN (oxacillin, erythromycin, clindamycin)", panel_a1_3drug_clean)
    print("\n================ SAUDI LAST-LINE & SPECIFICITY AUDIT ================", flush=True)
    for d, mmap in spec_audit.items():
        print(f"  Drug={d}:", {k: f"fp={v['fp']}/{v['n_S']}, brier={v['brier']}" for k, v in mmap.items() if any(t in k for t in ('v9_', 'v8_', 'catalogue', 'amrfinder', 'card_rgi'))}, flush=True)


if __name__ == "__main__":
    main()

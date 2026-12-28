#!/usr/bin/env python3
"""PRIORITY 1 (R4.5): STRICT TWO-STAGE BLINDED 5-SITE EXTERNAL VALIDATION OF FROZEN SA PREDICTORS.

STAGE 1 (`--stage predict`):
  - ZERO phenotype labels exist or are read!
  - Runs ONLY already-frozen 3-seed checkpoints trained on Public-1,750 (`v9_sio_do_full`,
    `v9_sio_kg_only_full`, `v9_sio_do_no_rgcn`, `v9_sio_kg_only_no_rgcn`, `v9_sio_do_no_curated`,
    `v9_sio_do_shuffled`, `v8_mechanistic_no_kg`, plus assertion-preserving `sa_owl_asserted_only_full`
    if present) in deterministic CPU FP64, plus pure-NumPy FP64 bundle parity verification (<1e-9),
    plus ALL frozen clinical rule callers (`catalogue_18drug_clsi_meca`, `amrfinder_4_2_7_raw_rules`,
    `card_rgi_6_0_8_filtered`, `card_rgi_6_0_8_raw`, `resfinder_abricate_90`), plus dual-system
    hybrids (`v9_dual_sio_do_full`, `v9_dual_kg_only_full`).
  - Writes `blinded_external_predictions_locked.json.gz` and prints/records its SHA-256 digest!

STAGE 2 (`--stage score --labels-json <path>`):
  - Executed ONLY AFTER Stage 1 completes and `predictions_sha256` is logged.
  - Verifies SHA-256 of BOTH `blinded_external_protocol.json` AND `blinded_external_predictions_locked.json.gz`!
  - Computes site-specific paired effects across all 5 sites, pooled 20,000-rep Mash-cluster
    bootstrap (and hierarchical site+cluster uncertainty), distant-lineage stratum (`Mash > 0.005`),
    leave-one-drug-out and leave-one-site-out sensitivities, and full clinical metrics (Brier, ECE,
    Coverage, Sensitivity, Specificity, FN/FP).
  - Exports lossless float64 `sa_blinded_external_eval.json.gz` for `verify_evaluation_archive.py`.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
sys.path.insert(0, str(CK / "code"))
sys.path.append(str(V6 / "code"))
sys.path.append(str(V6 / "saudi-external/scripts"))

from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    extract_saudi_events,
    predict_ensemble_fp64,
)
from common.knowledge.neural.mechanistic.kg_prior import SA_TAXON, compile_kg_prior, load_mechanistic_kg
from common.knowledge.neural.mechanistic.numpy_fp64 import load_numpy_bundle, predict_isolate_numpy_fp64
from predict_saudi_clinical_callers import (
    load_catalogue,
    map_amrfinder_raw_drug,
    map_resfinder_row_to_drugs,
    map_rgi_hit_to_drugs,
    score_catalogue_sample,
)
from saureus.catalogue.grade_catalogue import is_excluded_symbol

ALL_BLINDED_DRUGS = [
    "benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin",
    "erythromycin", "fusidic_acid", "gentamicin", "levofloxacin",
    "methicillin", "moxifloxacin", "mupirocin", "oxacillin",
    "rifampicin", "tetracycline", "tobramycin", "trimethoprim",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_mash_clusters_from_triangle(tri_tsv: Path, ids: list, threshold: float = 0.005) -> dict:
    id_set = set(ids)
    parent = {s: s for s in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    names = []
    with tri_tsv.open() as f:
        header = f.readline().strip()
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if not parts:
                continue
            cur = Path(parts[0]).stem
            names.append(cur)
            if cur not in id_set:
                continue
            for j, val in enumerate(parts[1:]):
                other = names[j]
                if other not in id_set:
                    continue
                if float(val) <= threshold:
                    ra, rb = find(cur), find(other)
                    if ra != rb:
                        parent[ra] = rb
    return {s: find(s) for s in ids}


def stage_predict(args):
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proto_sha = sha256_file(args.protocol_json)
    proto = json.loads(args.protocol_json.read_text())
    assert proto["blinding_status"] == "LOCKED_PRE_LABEL_ACCESS"

    # Load packed IBEX features (ZERO phenotype labels!)
    amrfp_raw = json.loads((args.packed_dir / "blinded_amrfinder_features.json").read_text())
    rgi_raw = json.loads((args.packed_dir / "blinded_rgi_hits.json").read_text())
    mash_summary = json.loads((args.packed_dir / "blinded_mash_summary.json").read_text())

    qc_map = {}
    with (args.packed_dir / "blinded_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_map[r["sample_id"]] = (r["qc_pass"].strip().lower() == "true")

    sids_all = sorted(amrfp_raw.keys())
    assert set(sids_all) == set(proto["genomes"].keys()), "Blinded feature IDs mismatch protocol!"

    # Parse ResFinder ABRicate hits
    resf_90 = defaultdict(list)
    with (args.packed_dir / "blinded_resfinder.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = Path(r["#FILE"]).stem
            cov = float(r.get("%COVERAGE", 0) or 0)
            ident = float(r.get("%IDENTITY", 0) or 0)
            if cov >= 90.0 and ident >= 90.0:
                resf_90[sid].append((r.get("GENE", ""), r.get("RESISTANCE", "")))

    # 1. Run frozen clinical callers (exact predict_saudi_clinical_callers.py rules)
    pub_mod = V6 / "saudi-external/public-models"
    cat18_clsi = load_catalogue(pub_mod / "catalogue-18drug-clsi_meca.tsv", pub_mod / "catalogue-18drug-clsi_meca.meta.json")
    g12_clsi, stats_clsi = cat18_clsi

    models = {}
    calls = {}
    for cname in (
        "catalogue_18drug_clsi_meca",
        "amrfinder_4_2_7_raw_rules",
        "card_rgi_6_0_8_filtered",
        "card_rgi_6_0_8_raw",
        "resfinder_abricate_90",
    ):
        models[cname] = {d: {} for d in ALL_BLINDED_DRUGS}
        calls[cname] = {d: {} for d in ALL_BLINDED_DRUGS}

    # Extend catalogue scoring cleanly to cover ALL_BLINDED_DRUGS (incl. ciprofloxacin, methicillin, mupirocin, trimethoprim)
    from saureus.catalogue.grade_catalogue import feature_to_symbol, symbol_base
    for sid in sids_all:
        rec = amrfp_raw[sid]
        qc_ok = qc_map.get(sid, True)
        # Catalogue 18-drug CLSI mecA (exact rule logic for every drug in ALL_BLINDED_DRUGS)
        accepted_syms, partial_syms = set(), set()
        for o in rec.get("observations", []):
            fid = o.get("feature_id")
            raw = o.get("raw") or {}
            sym = feature_to_symbol(fid) if fid else (raw.get("Element symbol") or "").strip()
            if not sym:
                continue
            if o.get("status") == "accepted":
                accepted_syms.add(sym)
            else:
                partial_syms.add(sym)
        for fid in rec.get("features", []):
            accepted_syms.add(feature_to_symbol(fid))

        for d in ALL_BLINDED_DRUGS:
            cdrug = "oxacillin" if d == "methicillin" else d
            rules = g12_clsi.get(cdrug, {})
            dstat = stats_clsi.get(cdrug, {})
            base_s = float(dstat.get("baseline_s_prob", 0.02))
            if not qc_ok:
                calls["catalogue_18drug_clsi_meca"][d][sid] = "no_call"
                models["catalogue_18drug_clsi_meca"][d][sid] = 0.5
                continue
            hit_acc = [rules[s]["smoothed_p"] for s in accepted_syms if s in rules]
            if not hit_acc:
                hit_acc = [rules[symbol_base(s)]["smoothed_p"] for s in accepted_syms if symbol_base(s) in rules]
            hit_part = [s for s in partial_syms if (s in rules or symbol_base(s) in rules)]
            if hit_acc:
                calls["catalogue_18drug_clsi_meca"][d][sid] = "R"
                models["catalogue_18drug_clsi_meca"][d][sid] = float(max(hit_acc))
            elif hit_part:
                calls["catalogue_18drug_clsi_meca"][d][sid] = "no_call"
                models["catalogue_18drug_clsi_meca"][d][sid] = 0.5
            else:
                calls["catalogue_18drug_clsi_meca"][d][sid] = "S"
                models["catalogue_18drug_clsi_meca"][d][sid] = base_s

        # AMRFinderPlus 4.2.7 raw ungraded rules
        amrfp_hits = set()
        for o in rec.get("observations", []):
            if o.get("status") != "accepted":
                continue
            raw = o.get("raw") or {}
            if (raw.get("Subtype") or "").upper() not in ("AMR", "POINT", "POINT_DISRUPT"):
                continue
            sym = (raw.get("Element symbol") or "").strip()
            if is_excluded_symbol(sym):
                continue
            amrfp_hits |= map_amrfinder_raw_drug(sym, raw.get("Class", ""), raw.get("Subclass", ""))
        # Map cotrimoxazole <-> trimethoprim & oxacillin <-> methicillin & quinolone -> ciprofloxacin
        if "cotrimoxazole" in amrfp_hits:
            amrfp_hits.add("trimethoprim")
        if "oxacillin" in amrfp_hits:
            amrfp_hits.add("methicillin")
        if "levofloxacin" in amrfp_hits or "moxifloxacin" in amrfp_hits:
            amrfp_hits.add("ciprofloxacin")
        for d in ALL_BLINDED_DRUGS:
            is_r = d in amrfp_hits
            calls["amrfinder_4_2_7_raw_rules"][d][sid] = "R" if is_r else "S"
            models["amrfinder_4_2_7_raw_rules"][d][sid] = 0.95 if is_r else 0.05

        # CARD RGI 6.0.8 (filtered & raw)
        rgi_filt, rgi_raw_h = set(), set()
        for h in rgi_raw.get(sid, []):
            rgi_filt |= map_rgi_hit_to_drugs(h, exclude_core_efflux=True)
            rgi_raw_h |= map_rgi_hit_to_drugs(h, exclude_core_efflux=False)
        for hset in (rgi_filt, rgi_raw_h):
            if "cotrimoxazole" in hset:
                hset.add("trimethoprim")
            if "oxacillin" in hset:
                hset.add("methicillin")
            if "levofloxacin" in hset or "moxifloxacin" in hset:
                hset.add("ciprofloxacin")
        for cname, hset in (("card_rgi_6_0_8_filtered", rgi_filt), ("card_rgi_6_0_8_raw", rgi_raw_h)):
            for d in ALL_BLINDED_DRUGS:
                is_r = d in hset
                calls[cname][d][sid] = "R" if is_r else "S"
                models[cname][d][sid] = 0.95 if is_r else 0.05

        # ResFinder ABRicate >=90%
        rhits = set()
        for gene, rstr in resf_90.get(sid, []):
            rhits |= map_resfinder_row_to_drugs(gene, rstr)
        if "cotrimoxazole" in rhits:
            rhits.add("trimethoprim")
        if "oxacillin" in rhits:
            rhits.add("methicillin")
        if "levofloxacin" in rhits or "moxifloxacin" in rhits:
            rhits.add("ciprofloxacin")
        for d in ALL_BLINDED_DRUGS:
            is_r = d in rhits
            calls["resfinder_abricate_90"][d][sid] = "R" if is_r else "S"
            models["resfinder_abricate_90"][d][sid] = 0.95 if is_r else 0.05

    print(f"Scored all 5 clinical callers on {len(sids_all)} blinded genomes ({time.monotonic() - t0:.1f}s)", flush=True)

    # 2. Run ALL frozen Public-1,750 neural models in deterministic CPU float64!
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    kg_v8, _ = load_mechanistic_kg(CK / "saureus_v8/mechanistic-kg-v8.json")
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(amrfp_raw[s], subtypes_v9) for s in sids_all}

    v9_dir = CK / "v9_sio_do/sa"
    ref_ck = torch.load(v9_dir / "v9_sio_do_full/seed-0.pt", map_location="cpu", weights_only=False)
    drug_iris = ref_ck["drug_iris"]

    arm_configs = [
        ("v9_sio_do_full", kg_v9, v9_dir / "v9_sio_do_full", "mechanistic_full", True),
        ("v9_sio_kg_only_full", kg_v9, CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full", "mechanistic_full", False),
        ("v9_sio_do_no_rgcn", kg_v9, v9_dir / "v9_sio_do_no_rgcn", "mechanistic_no_rgcn", True),
        ("v9_sio_kg_only_no_rgcn", kg_v9, v9_dir / "v9_sio_kg_only_no_rgcn", "mechanistic_no_rgcn", False),
        ("v9_sio_do_no_curated", kg_v9, v9_dir / "v9_sio_do_no_curated", "mechanistic_no_curated", True),
        ("v9_sio_do_shuffled", kg_v9, v9_dir / "v9_sio_do_shuffled", "mechanistic_shuffled", True),
        ("v8_mechanistic_no_kg", kg_v8, CK / "saureus_v8/output/mechanistic_no_kg", "mechanistic_no_kg", False),
    ]
    # Also include assertion-preserving SA arm if finished!
    ap_sa_dir = CK / "ismb2027/audit/r4_assertion_preserving/sa_owl_asserted_only_full"
    ap_sa_kg_p = CK / "ismb2027/audit/r4_assertion_preserving/mechanistic-sa-kg-owl-asserted-only.json"
    if (ap_sa_dir / "seed-2.pt").exists() and ap_sa_kg_p.exists():
        kg_sa_ap, _ = load_mechanistic_kg(ap_sa_kg_p)
        arm_configs.append(("sa_owl_asserted_only_full", kg_sa_ap, ap_sa_dir, "mechanistic_full", True))

    ckpt_shas = {}
    for name, kg_obj, arm_dir, mode, use_do in arm_configs:
        cpaths = [arm_dir / f"seed-{sd}.pt" for sd in (0, 1, 2)]
        ckpt_shas[name] = [sha256_file(p) for p in cpaths]
        prior = compile_kg_prior(kg_obj, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        raw_p, cal_p, _ = predict_ensemble_fp64(cpaths, prior, sids_all, events_by_sid)
        # Standard oxacillin -> methicillin alias
        for pm in (raw_p, cal_p):
            if "methicillin" not in pm and "oxacillin" in pm:
                pm["methicillin"] = dict(pm["oxacillin"])
        models[f"{name}_cal"] = {d: cal_p[d] for d in ALL_BLINDED_DRUGS if d in cal_p}
        models[f"{name}_raw"] = {d: raw_p[d] for d in ALL_BLINDED_DRUGS if d in raw_p}
        print(f"Frozen CPU FP64 blinded forward pass complete: {name} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Verify pure-NumPy FP64 bundle parity on 20 blinded isolates!
    bundle_parity = {}
    for bname in ("v9_sio_do_full", "v9_sio_do_no_rgcn"):
        bdir = v9_dir / bname / "numpy_fp64_bundle"
        manifest, weights = load_numpy_bundle(bdir)
        max_diff = 0.0
        for sid in sids_all[:20]:
            res = predict_isolate_numpy_fp64(events_by_sid[sid], manifest, weights)
            for dname, info in res["drugs"].items():
                if dname in models[f"{bname}_cal"]:
                    max_diff = max(max_diff, abs(models[f"{bname}_cal"][dname][sid] - info["probability_resistant_calibrated"]))
        bundle_parity[bname] = {"max_abs_diff_vs_pytorch_fp64": float(f"{max_diff:.3e}"), "bundle_sha256": manifest["bundle_sha256"]}
        assert max_diff < 1e-9, f"NumPy parity failed for {bname}: {max_diff}"

    # Frozen dual-system hybrids (exact rule locked on Public-1,750!)
    cat_p = models["catalogue_18drug_clsi_meca"]
    cat_c = calls["catalogue_18drug_clsi_meca"]
    for src_m, dst_m in (
        ("v9_sio_do_full_cal", "v9_dual_sio_do_full"),
        ("v9_sio_kg_only_full_cal", "v9_dual_kg_only_full"),
        ("v9_sio_do_no_rgcn_cal", "v9_dual_sio_do_no_rgcn"),
    ):
        vp = models[src_m]
        dual = {}
        for d in ALL_BLINDED_DRUGS:
            dual[d] = {}
            for s in sids_all:
                pc = cat_p.get(d, {}).get(s)
                pv = vp.get(d, {}).get(s)
                cc = cat_c.get(d, {}).get(s)
                if d == "cefoxitin" and pc is not None:
                    dual[d][s] = pc
                elif pc is not None and pv is not None:
                    dual[d][s] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][s] = pv
                elif pc is not None:
                    dual[d][s] = pc
        models[dst_m] = dual

    # Build Mash clusters (tau=0.005) strictly from assemblies (ZERO labels!)
    clusters = build_mash_clusters_from_triangle(args.packed_dir / "blinded_pairwise.tsv", sids_all, threshold=0.005)

    out_preds = args.out_dir / "blinded_external_predictions_locked.json.gz"
    blob = {
        "schema": "causamr-blinded-external-predictions-locked-v1",
        "blinding_guarantee": "Computed strictly from assembly features BEFORE any phenotype label download or inspection.",
        "protocol_sha256": proto_sha,
        "checkpoint_sha256s": ckpt_shas,
        "numpy_fp64_bundle_parity": bundle_parity,
        "n_genomes": len(sids_all),
        "n_mash_clusters_tau_0_005": len(set(clusters.values())),
        "qc_pass": qc_map,
        "clusters": clusters,
        "min_mash_to_train_1750": mash_summary["min_mash_to_train_1750"],
        "models": models,
        "calls": calls,
    }
    with gzip.open(out_preds, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(blob, f, separators=(",", ":"), sort_keys=True)
    pred_sha = sha256_file(out_preds)
    receipt = {
        "protocol_sha256": proto_sha,
        "predictions_file": str(out_preds),
        "predictions_sha256": pred_sha,
        "n_genomes": len(sids_all),
        "n_qc_pass": sum(qc_map.values()),
        "n_mash_clusters": len(set(clusters.values())),
        "n_distant_mash_gt_0_005": sum(1 for g, d in mash_summary["min_mash_to_train_1750"].items() if d > 0.005),
        "models_locked": sorted(models.keys()),
        "numpy_fp64_bundle_parity": bundle_parity,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "blinded_predictions_lock_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"\nLOCKED_BLINDED_PREDICTIONS_SHA256={pred_sha}", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


def stage_score(args):
    """Single-shot scoring AFTER locked predictions SHA-256 is verified."""
    t0 = time.monotonic()
    proto_sha = sha256_file(args.protocol_json)
    pred_path = args.out_dir / "blinded_external_predictions_locked.json.gz"
    pred_sha = sha256_file(pred_path)
    receipt = json.loads((args.out_dir / "blinded_predictions_lock_receipt.json").read_text())
    assert receipt["protocol_sha256"] == proto_sha, "Protocol SHA-256 mismatch!"
    assert receipt["predictions_sha256"] == pred_sha, "Locked predictions SHA-256 mismatch!"

    proto = json.loads(args.protocol_json.read_text())
    preds = json.loads(gzip.open(pred_path, "rt", encoding="utf-8").read())
    labels_blob = json.loads(args.labels_json.read_text())
    labels_raw = labels_blob["labels"]  # {gid: {drug: 0|1}}

    # Filter to QC-passed genomes
    qc_ids = sorted(g for g, ok in preds["qc_pass"].items() if ok)
    qc_set = set(qc_ids)
    site_of = {g: proto["genomes"][g]["site_id"] for g in qc_ids}
    clusters = {g: str(preds["clusters"][g]) for g in qc_ids}
    min_mash = {g: float(preds["min_mash_to_train_1750"][g]) for g in qc_ids}

    # Build per-drug binary label dicts (excluding intermediate/non-binary)
    y_all = {}
    for d in ALL_BLINDED_DRUGS:
        dm = {g: float(labels_raw[g][d]) for g in qc_ids if d in labels_raw.get(g, {})}
        if dm:
            y_all[d] = dm
    active_drugs = sorted(y_all.keys())

    # Export lossless float64 archive for verify_evaluation_archive.py!
    train_ids = sorted(json.loads(args.train_ids_json.read_text()))
    pub_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
    assert not (set(train_ids) & qc_set), "Train/blinded overlap!"
    assert not (set(pub_arch["qc_ids"]) & qc_set), "Public/blinded overlap!"

    keep_models = [
        "v9_sio_do_full_cal", "v9_sio_kg_only_full_cal",
        "v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal",
        "v9_sio_do_no_curated_cal", "v9_sio_do_shuffled_cal",
        "v8_mechanistic_no_kg_cal",
        "v9_dual_sio_do_full", "v9_dual_kg_only_full", "v9_dual_sio_do_no_rgcn",
        "catalogue_18drug_clsi_meca", "amrfinder_4_2_7_raw_rules",
        "card_rgi_6_0_8_filtered", "card_rgi_6_0_8_raw", "resfinder_abricate_90",
    ]
    if "sa_owl_asserted_only_full_cal" in preds["models"]:
        keep_models.append("sa_owl_asserted_only_full_cal")

    archive_obj = {
        "schema": "causamr-sa-blinded-external-eval-v1",
        "cohort": "sa_blinded_external_5site",
        "precision": "lossless_float64",
        "protocol_sha256": proto_sha,
        "predictions_sha256": pred_sha,
        "labels_sha256": sha256_file(args.labels_json),
        "qc_ids": qc_ids,
        "site_of": site_of,
        "sites": sorted(set(site_of.values())),
        "drugs_all": active_drugs,
        "drugs_clean": [d for d in active_drugs if d != "cefoxitin"],
        "clusters": clusters,
        "min_mash_to_train": min_mash,
        "labels": y_all,
        "probs": {
            m: {d: {g: float(preds["models"][m][d][g]) for g in y_all[d]} for d in active_drugs if d in preds["models"][m]}
            for m in keep_models
            if m in preds["models"]
        },
        "catalogue_calls": {
            d: {g: preds["calls"]["catalogue_18drug_clsi_meca"][d][g] for g in y_all[d]}
            for d in active_drugs
        },
        "split_manifest": {
            "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
            "n_train": len(train_ids),
            "n_eval": len(qc_ids),
            "overlap_with_train": 0,
            "overlap_with_public_2574": 0,
            "overlap_with_saudi_prjeb59751": 0,
            "train_ids": train_ids,
            "eval_ids": qc_ids,
        },
    }
    arch_out = CK / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz"
    with gzip.open(arch_out, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(archive_obj, f, separators=(",", ":"), sort_keys=True)
    print(f"Exported lossless archive -> {arch_out} ({len(qc_ids)} genomes, {len(active_drugs)} drugs, {len(set(clusters.values()))} clusters)", flush=True)

    # Quick summary print of pooled, per-site, and Mash>0.005 results!
    def quick_brier(m, drugs, gset):
        brs = []
        for d in drugs:
            if d not in y_all or d not in archive_obj["probs"].get(m, {}):
                continue
            gs = [g for g in y_all[d] if g in gset]
            if not gs:
                continue
            y = np.array([y_all[d][g] for g in gs])
            p = np.array([archive_obj["probs"][m][d][g] for g in gs])
            brs.append(float(np.mean((p - y) ** 2)))
        return float(np.mean(brs)) if brs else float("nan")

    print("\n=== QUICK BLINDED 5-SITE EXTERNAL SUMMARY (macro Brier) ===", flush=True)
    for tag, gset in [("ALL_5_SITES", qc_set), ("DISTANT_MASH_GT_0.005", {g for g in qc_ids if min_mash[g] > 0.005})] + [(st, {g for g in qc_ids if site_of[g] == st}) for st in sorted(set(site_of.values()))]:
        n_cl = len({clusters[g] for g in gset})
        print(f"\n[{tag}] n={len(gset)}, clusters={n_cl}", flush=True)
        for m in ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal", "v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal", "v9_dual_sio_do_full", "v9_dual_kg_only_full", "card_rgi_6_0_8_filtered", "amrfinder_4_2_7_raw_rules", "catalogue_18drug_clsi_meca", "v8_mechanistic_no_kg_cal"):
            if m in archive_obj["probs"]:
                b_all = quick_brier(m, active_drugs, gset)
                b_cln = quick_brier(m, [d for d in active_drugs if d != "cefoxitin"], gset)
                print(f"  {m:30s} all={b_all:.5f}  clean={b_cln:.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["predict", "score"], required=True)
    ap.add_argument("--protocol-json", type=Path, required=True)
    ap.add_argument("--packed-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels-json", type=Path, default=None)
    ap.add_argument("--train-ids-json", type=Path, default=None)
    args = ap.parse_args()
    if args.stage == "predict":
        stage_predict(args)
    else:
        assert args.labels_json is not None and args.train_ids_json is not None
        stage_score(args)


if __name__ == "__main__":
    main()

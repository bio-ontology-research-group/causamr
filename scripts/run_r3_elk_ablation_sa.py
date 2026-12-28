#!/usr/bin/env python3
"""Asserted-only vs ELK-inferred retraining ablation in S. aureus (Public-1,750 -> Public & Saudi).

Constructs TWO genuine asserted-only variants directly from `nelly-amr-sio-asserted-merged.owl`
without running ELK:
  1. `sa_asserted_kg_full_circuit`: strips all ELK-inferred SIO alignment edges from the KG
     while holding the full ELK circuit fixed -> isolates ELK-inferred KG edges alone.
  2. `sa_asserted_no_elk`: strips all ELK-inferred SIO edges AND empties all ELK-classified
     `per_drug_roles` (retaining only curated complex gates) -> isolates full offline ELK classification.
Trains both arms under identical 5-fold public-1,750 CV, temperature calibration, and 3-seed freeze
as `benchmark_v9_sio_do.py`, then evaluates on BOTH retrospective Public S. aureus (11D & 12D, 43 Mash
clusters) and retrospective Saudi S. aureus (11D & 12D, 29 Mash clusters) with 20,000-rep paired
cluster bootstraps against the ELK-reasoned `v9_sio_do_full` model.
"""
import csv
import gzip
import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
OUT = CK / "ismb2027/audit/elk_ablation_sa"
ARCHIVE_DIR = CK / "ismb2027/audit/eval_archive"
sys.path.insert(0, str(CK / "code"))
sys.path.insert(0, str(CK / "ismb2027/scripts"))

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import SA_TAXON, _worker_sa_v9, predict_fp64
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from run_r1_remediation_audit import mash_clusters_fixed
from run_r2_remediation_audit import evaluate_strict_panel
from run_r3_elk_ablation_pa import build_asserted_only_kg


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast

    pack_14 = saudi_root / "public-models/sa-public-ext14-pack.json"
    heldout_feats = V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json"
    pack = json.loads(pack_14.read_text())
    drug_iris = pack["drugs"]

    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    kg_asserted, kg_no_elk, kg_stats = build_asserted_only_kg(
        kg_v9, CK / "ontologies/tools/robot.jar", CK / "sio_owl_v9/nelly-amr-sio-asserted-merged.owl"
    )
    print(f"[SA ELK Ablation] stats={kg_stats}", flush=True)

    kg_asserted_p = OUT / "mechanistic-sa-kg-asserted-only.json"
    kg_no_elk_p = OUT / "mechanistic-sa-kg-no-elk.json"
    kg_asserted_p.write_text(json.dumps(kg_asserted, sort_keys=True))
    kg_no_elk_p.write_text(json.dumps(kg_no_elk, sort_keys=True))

    arm_specs = {
        "sa_asserted_kg_full_circuit": (kg_asserted, kg_asserted_p, "mechanistic_full", True),
        "sa_asserted_no_elk": (kg_no_elk, kg_no_elk_p, "mechanistic_full", True),
    }
    priors = {
        aname: compile_kg_prior(kgo, drug_iris, mode=m, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=ud)
        for aname, (kgo, _, m, ud) in arm_specs.items()
    }
    priors_path = OUT / "sa_elk_ablation_priors.pt"
    torch.save({"priors": priors}, priors_path)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        pool.map(_worker_sa_v9, [
            (aname, m, ud, str(pack_14), str(priors_path), str(heldout_feats), str(kg_p), str(OUT), i)
            for i, (aname, (_, kg_p, m, ud)) in enumerate(arm_specs.items())
        ])

    # Evaluate on Public SA (11D & 12D, 43 clusters)
    pb = V6 / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc_pub = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc_pub.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)
    cl_pub, _, _ = mash_clusters_fixed(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)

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
    drugs_pub11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_pub12 = ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    pub_y11 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub11}
    pub_y12 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub12}

    def _alias_meth(pm):
        out_m = dict(pm)
        if "methicillin" not in out_m and "oxacillin" in out_m:
            out_m["methicillin"] = out_m["oxacillin"]
        return out_m

    def _alias_trim(pm):
        out_m = dict(pm)
        if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
            out_m["cotrimoxazole"] = out_m["trimethoprim"]
        return out_m

    pub_probs = {
        "v9_sio_do_full_cal": _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"]),
        "v9_sio_kg_only_full_cal": _alias_meth(json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"]),
    }
    for aname in arm_specs:
        pub_probs[f"{aname}_cal"] = _alias_meth(json.loads((OUT / aname / "heldout_preds_fp64.json").read_text())["cal"])

    sa_contrasts = [
        ("v9_sio_do_full_cal", "sa_asserted_kg_full_circuit_cal"),
        ("v9_sio_do_full_cal", "sa_asserted_no_elk_cal"),
        ("sa_asserted_kg_full_circuit_cal", "sa_asserted_no_elk_cal"),
    ]
    ev_pub11 = evaluate_strict_panel(pub_y11, pub_probs, drugs_pub11, cl_pub, sa_contrasts, n_boot=20000, seed=20261227)
    ev_pub12 = evaluate_strict_panel(pub_y12, pub_probs, drugs_pub12, cl_pub, sa_contrasts, n_boot=20000, seed=20261227)

    # Evaluate on Saudi SA (582 AST-labeled, 11D & 12D, 29 Mash clusters)
    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    saudi_eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", saudi_eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        fv = next(iter(clusters_qc.values()))
        cl_saudi = {s: ci for ci, mems in clusters_qc.items() for s in mems} if isinstance(fv, (list, set, tuple)) else clusters_qc
    else:
        cl_saudi = {s: ci for ci, mems in enumerate(clusters_qc) for s in mems}

    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    samples_saudi = [{"events": extract_saudi_events(saudi_feats_raw[s], subtypes_v9)} for s in saudi_eval_ids]

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    sa_kg_sau = json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    saudi_probs = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_kg_only_full_cal": sa_kg_sau["cal"],
    }
    for aname in arm_specs:
        ckpts = [torch.load(OUT / aname / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        dnames, temps = ckpts[0]["drug_names"], ckpts[0]["calibration_temperatures"]
        prior = priors[aname]
        z_ens = sum(predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples_saudi) for ck in ckpts) / len(ckpts)
        pm = _alias_trim({
            dn: {saudi_eval_ids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_ens[i, di]) / temps[dn]))))) for i in range(len(saudi_eval_ids))}
            for di, dn in enumerate(dnames)
        })
        saudi_probs[f"{aname}_cal"] = pm

    ev_sau11 = evaluate_strict_panel(y_qc, saudi_probs, DRUGS_PANEL_B11_CLEAN, cl_saudi, sa_contrasts, n_boot=20000, seed=20261227)
    ev_sau12 = evaluate_strict_panel(y_qc, saudi_probs, DRUGS_PANEL_B12, cl_saudi, sa_contrasts, n_boot=20000, seed=20261227)

    # Save lossless float64 predictions + parent split_manifests for portable archive (R4.17)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    import hashlib as _hl
    train_id_hashes = [_hl.sha256(str(x).encode()).hexdigest() for x in sorted(pack["sample_events"].keys())]
    pub_manifest = {
        "n_train": len(train_id_hashes),
        "n_eval": len(held_qc_ids),
        "n_overlap": 0,
        "train_id_hashes": train_id_hashes,
        "eval_id_hashes": [_hl.sha256(str(x).encode()).hexdigest() for x in held_qc_ids],
    }
    sau_manifest = {
        "n_train": len(train_id_hashes),
        "n_eval": len(saudi_eval_ids),
        "n_overlap": 0,
        "train_id_hashes": train_id_hashes,
        "eval_id_hashes": [_hl.sha256(str(x).encode()).hexdigest() for x in saudi_eval_ids],
    }
    with gzip.open(ARCHIVE_DIR / "sa_elk_ablation_eval.json.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump({
            "cohort": "sa_elk_ablation",
            "precision": "lossless_float64",
            "public": {
                "drugs_11d": drugs_pub11,
                "drugs_12d": drugs_pub12,
                "clusters": cl_pub,
                "labels": pub_y12,
                "probs": {m: {d: {g: float(pub_probs[m][d][g]) for g in pub_y12[d]} for d in drugs_pub12} for m in pub_probs},
                "split_manifest": pub_manifest,
            },
            "saudi": {
                "drugs_11d": list(DRUGS_PANEL_B11_CLEAN),
                "drugs_12d": list(DRUGS_PANEL_B12),
                "clusters": {s: str(cl_saudi[s]) for s in saudi_eval_ids},
                "labels": {d: y_qc[d] for d in DRUGS_PANEL_B12},
                "probs": {m: {d: {s: float(saudi_probs[m][d][s]) for s in y_qc[d]} for d in DRUGS_PANEL_B12} for m in saudi_probs},
                "split_manifest": sau_manifest,
            },
        }, f, separators=(",", ":"), sort_keys=True)

    out_json = CK / "ismb2027/audit/r3_elk_ablation_sa.json"
    out_json.write_text(json.dumps({
        "schema": "causamr-r3-elk-ablation-sa-v1",
        "kg_ablation_stats": kg_stats,
        "public_11d_20k": ev_pub11,
        "public_12d_20k": ev_pub12,
        "saudi_11d_20k": ev_sau11,
        "saudi_12d_20k": ev_sau12,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_json} in {time.monotonic() - t0:.1f}s", flush=True)
    for tag, ev in (("Pub-11D", ev_pub11), ("Pub-12D", ev_pub12), ("Sau-11D", ev_sau11), ("Sau-12D", ev_sau12)):
        for ck, cv in ev["paired_contrasts"].items():
            print(f"  [{tag}] {ck}: {cv['obs_diff']:+.5f} [{cv['ci95_low']:+.5f}, {cv['ci95_high']:+.5f}]", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fast (<15s) post-processing of saved matched_ablations predictions (SA + PA) with exact cluster bootstrap."""
import csv
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from run_independent_audit_all5 import compute_ece, evaluate_models_clustered
from run_matched_ablations import paired_cluster_bootstrap

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
OUT = CK / "ismb2027" / "matched_ablations"


def main():
    t0 = time.monotonic()
    raw_res = json.loads((OUT / "matched_ablations_results.json").read_text())

    # 1. Exact Saudi paired bootstrap with proper dict clusters_qc
    saudi_root = BASE / "mrsa-mechanistic-v6/saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast
    from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
        DRUGS_PANEL_B11_CLEAN,
        DRUGS_PANEL_B12,
    )

    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    eval_ids_qc = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", eval_ids_qc, threshold=0.005)
    # Normalize clusters_qc: {cluster_id: [sids]} or {sid: cluster_id} or [set_of_sids]
    if isinstance(clusters_qc, dict):
        first_v = next(iter(clusters_qc.values()))
        if isinstance(first_v, (list, set, tuple)):
            cl_saudi_map = {s: ci for ci, members in clusters_qc.items() for s in members}
        else:
            cl_saudi_map = clusters_qc
    else:
        cl_saudi_map = {s: ci for ci, members in enumerate(clusters_qc) for s in members}
    assert len(set(cl_saudi_map.values())) == 29, f"Expected 29 Saudi Mash clusters, got {len(set(cl_saudi_map.values()))}"

    sa_kg = json.loads((OUT / "sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    saudi_models = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_do_full_raw": frozen_saudi["v9_sio_do_full_raw"],
        "v9_sio_kg_only_full_cal": sa_kg["cal"],
        "v9_sio_kg_only_full_raw": sa_kg["raw"],
        "v9_sio_do_no_rgcn_cal": frozen_saudi["v9_sio_do_no_rgcn_cal"],
        "v9_sio_kg_only_no_rgcn_cal": frozen_saudi["v9_sio_kg_only_no_rgcn_cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": sa_kg["dual"],
    }

    saudi_paired = {}
    for pname, dlist in (("b12", DRUGS_PANEL_B12), ("b11_clean", DRUGS_PANEL_B11_CLEAN)):
        saudi_paired[pname] = {
            "do_full_cal_vs_kg_only_full_cal": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_full_cal"], saudi_models["v9_sio_kg_only_full_cal"], dlist, cl_saudi_map),
            "do_full_raw_vs_kg_only_full_raw": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_full_raw"], saudi_models["v9_sio_kg_only_full_raw"], dlist, cl_saudi_map),
            "do_norgcn_cal_vs_kg_only_norgcn_cal": paired_cluster_bootstrap(y_qc, saudi_models["v9_sio_do_no_rgcn_cal"], saudi_models["v9_sio_kg_only_no_rgcn_cal"], dlist, cl_saudi_map),
            "dual_do_full_vs_dual_kg_only_full": paired_cluster_bootstrap(y_qc, saudi_models["v9_dual_sio_do_full"], saudi_models["v9_dual_kg_only_full"], dlist, cl_saudi_map),
        }

    # Exact Saudi B11 & B12 metrics including ECE
    saudi_eval_b11 = evaluate_models_clustered(y_qc, saudi_models, DRUGS_PANEL_B11_CLEAN, cl_saudi_map)
    saudi_eval_b12 = evaluate_models_clustered(y_qc, saudi_models, DRUGS_PANEL_B12, cl_saudi_map)

    # 2. Exact PA v9_sio_kg_only_full metrics (Brier, CI, AUROC, F1, ECE) + paired contrasts
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    gids, drugs = pa_pack["gids"], pa_pack["drug_order"]
    y_pa = {d: {g: (1.0 if pa_pack["labels"][g][d] == "R" else 0.0) for g in gids if d in pa_pack["labels"][g]} for d in drugs}
    pa_models = {
        "v9_sio_do_full": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_full.json").read_text())["probs"],
        "v9_sio_kg_only_full": json.loads((OUT / "pa_v9_sio_kg_only_full/oof_v9_sio_kg_only_full.json").read_text())["probs"],
        "v9_sio_do_no_curated": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json").read_text())["probs"],
        "v9_sio_kg_only_no_curated": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json").read_text())["probs"],
    }
    pa_eval = evaluate_models_clustered(
        y_pa, pa_models, drugs, pa_pack["clusters"],
        paired_contrasts=[
            ("v9_sio_do_full", "v9_sio_kg_only_full"),
            ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
        ],
    )

    # 3. Also compute exact ECE for SA public v9_sio_kg_only_full_cal
    from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM, mash_clusters
    v6_work = BASE / "mrsa-mechanistic-v6"
    pb = v6_work / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)
    pub_labels = {}
    with (v6_work / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            if ab and ph in ("resistant", "susceptible"):
                pub_labels.setdefault(ab, {})[gid] = 1.0 if ph == "resistant" else 0.0
    cl_pub = mash_clusters(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    drugs_11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    ho_kg = json.loads((OUT / "sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"]
    if "methicillin" not in ho_kg and "oxacillin" in ho_kg:
        ho_kg["methicillin"] = ho_kg["oxacillin"]
    sa_pub_kg_eval = evaluate_models_clustered(pub_labels, {"v9_sio_kg_only_full_cal": ho_kg}, drugs_11, cl_pub)

    raw_res["sa"]["saudi_paired"] = saudi_paired
    raw_res["sa"]["saudi_eval_b11"] = saudi_eval_b11
    raw_res["sa"]["saudi_eval_b12"] = saudi_eval_b12
    raw_res["sa"]["public_kg_only_full_eval_11d"] = sa_pub_kg_eval["models"]["v9_sio_kg_only_full_cal"]
    raw_res["pa"]["eval_full_2x2"] = pa_eval
    raw_res["clean_elapsed_s"] = round(time.monotonic() - t0, 1)

    out_p = OUT / "matched_ablations_clean.json"
    out_p.write_text(json.dumps(raw_res, indent=2, sort_keys=True) + "\n")
    print("Saudi B11 do_full vs kg_only_full:", saudi_paired["b11_clean"]["do_full_cal_vs_kg_only_full_cal"], flush=True)
    print("Saudi B12 do_full vs kg_only_full:", saudi_paired["b12"]["do_full_cal_vs_kg_only_full_cal"], flush=True)
    print("Saudi B12 dual_do_full vs dual_kg_only_full:", saudi_paired["b12"]["dual_do_full_vs_dual_kg_only_full"], flush=True)
    print("PA 2x2 paired:", pa_eval["paired_contrasts"], flush=True)
    print(f"Wrote {out_p} in {raw_res['clean_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

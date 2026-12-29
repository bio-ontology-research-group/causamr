#!/usr/bin/env python3
"""Build the pre-registered external P. aeruginosa validation protocol JSON (STRICTLY ZERO AST LABELS)
for public GitHub commit & tag (`pa-ext-lock-v1`) BEFORE fetching any BV-BRC resistant_phenotype label.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path


PRIMARY_11_DRUGS = [
    "meropenem",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "aztreonam",
    "piperacillin/tazobactam",
    "ciprofloxacin",
    "levofloxacin",
    "amikacin",
    "tobramycin",
    "gentamicin",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-gz", type=Path, required=True)
    ap.add_argument("--lock-receipt", type=Path, required=True)
    ap.add_argument("--candidates-meta", type=Path, required=True)
    ap.add_argument("--out-protocol", type=Path, required=True)
    args = ap.parse_args()

    preds = json.loads(gzip.open(args.predictions_gz, "rt").read())
    receipt = json.loads(args.lock_receipt.read_text())
    meta = json.loads(args.candidates_meta.read_text())["genomes"]

    qc_ids = list(preds["ext_qc_ids"])
    bioprojects = Counter((meta.get(g, {}).get("bioproject") or "unknown") for g in qc_ids)
    countries = Counter((meta.get(g, {}).get("country") or "unknown") for g in qc_ids)

    protocol = {
        "schema": "causamr-pa-external-preregistered-protocol-v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_labels_inspected_before_github_lock": True,
        "third_party_timestamp_plan": {
            "repository": "https://github.com/bio-ontology-research-group/causamr",
            "lock_tag": "pa-ext-lock-v1",
            "locked_artifacts": [
                "results/pa_external_preregistered_protocol.json",
                "results/pa_external_lock_receipt.json",
                "eval_archive/pa_external_predictions_locked.json.gz",
            ],
            "invariant": "BV-BRC resistant_phenotype retrieval executes strictly AFTER public GitHub push/tag timestamp verification.",
        },
        "training_cohort": {
            "cohort": "pa_cv_1387",
            "n_genomes": preds["train_n"],
            "external_overlap": 0,
            "hyperparameter_selection": "Inner validation strictly on CV fold 0 of the 1,387 CV genomes; 3 seeds (0,1,2) averaged; raw sigmoid probabilities matching PA CV.",
        },
        "external_cohort_eligibility": {
            "taxon": "Pseudomonas aeruginosa (NCBITaxon:287)",
            "n_candidates": len(meta),
            "n_qc_pass": len(qc_ids),
            "n_mash_clusters_005": preds["n_clusters"],
            "assembly_qc_rules": {
                "length_bp": [5500000, 7800000],
                "max_contigs": 500,
                "min_n50_bp": 15000,
                "gc_pct": [64.0, 68.5],
                "required_tools": ["AMRFinderPlus 4.2.7", "CARD RGI 6.0.8", "ResFinder ABRicate 90%", "minimap2 PAO1"],
            },
            "label_cleaning_rules": {
                "direct_binary_only": True,
                "resistant_values": ["Resistant", "R"],
                "susceptible_values": ["Susceptible", "S"],
                "exclude_intermediate": True,
                "exclude_conflicting_duplicates": True,
                "eucast_mic_conversions_allowed": 0,
            },
            "bioproject_counts": dict(bioprojects.most_common()),
            "country_counts": dict(countries.most_common()),
            "qc_pass_ids": qc_ids,
        },
        "primary_drugs": PRIMARY_11_DRUGS,
        "secondary_all_drugs": list(preds["drugs"]),
        "statistical_plan": {
            "resampling": "20,000-replicate paired cluster bootstrap over single-linkage Mash <= 0.005 clusters (seed 20261227/20261228)",
            "primary_comparison": {
                "name": "fixed_full_vs_no_kg",
                "arm_1": "v9_sio_do_full",
                "arm_2": "v8_mechanistic_no_kg",
                "metric": "macro_brier_primary_11d",
                "decision_rule": "Superiority if upper 95% CI < 0; clinically meaningful margin delta_0 = -0.005.",
            },
            "secondary_family_holm_bonferroni_alpha_0_05": [
                {"name": "fixed_full_vs_graph_only", "arm_1": "v9_sio_do_full", "arm_2": "v9_sio_kg_only_full", "margin": -0.002},
                {"name": "fixed_full_vs_rf", "arm_1": "v9_sio_do_full", "arm_2": "baseline_rf"},
                {"name": "fixed_full_vs_card_filtered", "arm_1": "v9_sio_do_full", "arm_2": "card_rgi_filtered"},
                {"name": "cv_selected_nocure_vs_fixed_full", "arm_1": "v9_sio_do_no_curated", "arm_2": "v9_sio_do_full", "note": "Selection-free external test of CV-selected no-curated arm (R5c.11)"},
            ],
            "decomposition": "Exact CORP/PAV isotonic Brier decomposition (Delta BS = Delta MCB - Delta DSC)",
            "clinical_thresholds": [0.3, 0.5, 0.7],
            "catalogue_coding_sensitivity": ["0.0/1.0", "0.05/0.95", "0.10/0.90"],
        },
        "locked_predictions_receipt": receipt,
    }
    args.out_protocol.parent.mkdir(parents=True, exist_ok=True)
    args.out_protocol.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    print(f"Wrote pre-registered external PA protocol -> {args.out_protocol} (n={len(qc_ids)}, cl={preds['n_clusters']})")


if __name__ == "__main__":
    main()

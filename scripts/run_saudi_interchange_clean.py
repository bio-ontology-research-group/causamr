#!/usr/bin/env python3
"""Clean single-determinant Geiger circuit-node interchange on the exact n=582 AST-labeled Saudi cohort.

Fixes two artifacts from the initial donor-swap test:
  1. Restricts strictly to the n=582 QC-passed, AST-labeled Saudi isolates (exact evaluation cohort).
  2. Computes pure single-determinant circuit interchange: recipient raw_emb, KG attention, phi,
     and curated_skip remain strictly fixed at V_recip, while ONLY z_do is replaced by
     z_do(V_recip U {g}) for a single clinical determinant g (eliminating confounding from
     unrelated co-carried plasmid genes in donor genomes).
Also includes a matched v9_sio_do_no_curated check so we see circuit mediation with vs without curated_skip.
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import SA_TAXON
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    SAUDI_TO_EXT14,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import (
    compile_kg_prior,
    load_mechanistic_kg,
)
from run_faithfulness_interchange import eval_ensemble_decomposed

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
OUT = CK / "ismb2027" / "faithfulness"


def main():
    t0 = time.monotonic()
    torch.set_num_threads(12)
    v6_work = BASE / "mrsa-mechanistic-v6"
    saudi_root = v6_work / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import parse_saudi_ast

    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])

    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    sids = sorted({s for dm in y_qc.values() for s in dm if s in saudi_feats_raw})
    assert len(sids) == 582, f"Expected 582 AST-labeled QC-passed Saudi isolates, got {len(sids)}"

    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(saudi_feats_raw[s], subtypes_v9) for s in sids}
    samples = [{"events": events_by_sid[s]} for s in sids]

    def has_sym(ev_list, pred):
        return any(pred(e["feature"].split("|", 1)[-1]) for e in ev_list)

    # Single-determinant pure circuit-node interventions on real determinant-negative Saudi isolates
    interventions = [
        ("do_z(blaZ)", lambda evs: not has_sym(evs, lambda x: x in ("blaZ", "mecA", "mecC")), [{"feature": "AMRF|blaZ", "subtype": "AMR"}], "benzylpenicillin", ["oxacillin", "erythromycin", "clindamycin", "tetracycline"]),
        ("do_z(mecA)", lambda evs: not has_sym(evs, lambda x: x in ("mecA", "mecC")), [{"feature": "AMRF|mecA", "subtype": "AMR"}], "oxacillin", ["erythromycin", "clindamycin", "tetracycline", "gentamicin"]),
        ("do_z(gyrA_S84L+parC_S80F)", lambda evs: not has_sym(evs, lambda x: x.startswith("gyrA_") or x.startswith("parC_")), [{"feature": "AMRF|gyrA_S84L", "subtype": "POINT"}, {"feature": "AMRF|parC_S80F", "subtype": "POINT"}], "ciprofloxacin", ["oxacillin", "erythromycin", "tetracycline", "gentamicin"]),
        ("do_z(msrA)", lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), [{"feature": "AMRF|msr(A)", "subtype": "AMR"}], "erythromycin", ["clindamycin", "oxacillin", "tetracycline", "gentamicin"]),
        ("do_z(ermC)", lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), [{"feature": "AMRF|erm(C)", "subtype": "AMR"}], "clindamycin", ["oxacillin", "tetracycline", "gentamicin", "fusidic_acid"]),
    ]

    results = {"schema": "ismb2027-saudi-582-clean-interchange-v1", "n_isolates": len(sids), "arms": {}}
    for arm_name, mode in (
        ("v9_sio_do_full", "mechanistic_full"),
        ("v9_sio_do_no_rgcn", "mechanistic_no_rgcn"),
        ("v9_sio_do_no_curated", "mechanistic_no_curated"),
    ):
        arm_dir = CK / "v9_sio_do/sa" / arm_name
        ckpts = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        drug_names = ckpts[0]["drug_names"]
        drug_iris = ckpts[0]["drug_iris"]
        d_to_i = {d: i for i, d in enumerate(drug_names)}
        for sd_name, ext_name in SAUDI_TO_EXT14.items():
            if ext_name in d_to_i:
                d_to_i[sd_name] = d_to_i[ext_name]

        prior = compile_kg_prior(kg_v9, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True)
        fact = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="factual")
        no_raw = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="factual", zero_raw_residual=True)
        zero_do = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="zero")

        # 1. Exact n=582 Brier with factual vs no_raw_residual vs zero_do across B12 and B11 clean
        brier_tbl = {}
        for d in DRUGS_PANEL_B12:
            di = d_to_i[d]
            obs_idx = [i for i, s in enumerate(sids) if s in y_qc.get(d, {})]
            y_d = np.array([y_qc[d][sids[i]] for i in obs_idx], dtype=np.float64)
            act = fact["z_do"][obs_idx, di, 0] > 1e-4
            dp_zero = fact["probs_cal"][obs_idx, di] - zero_do["probs_cal"][obs_idx, di]
            flips = ((fact["probs_cal"][obs_idx, di] >= 0.5) != (zero_do["probs_cal"][obs_idx, di] >= 0.5))
            brier_tbl[d] = {
                "n_obs": len(obs_idx),
                "n_circuit_active": int(act.sum()),
                "brier_factual": round(float(np.mean((fact["probs_cal"][obs_idx, di] - y_d) ** 2)), 5),
                "brier_no_raw_residual": round(float(np.mean((no_raw["probs_cal"][obs_idx, di] - y_d) ** 2)), 5),
                "brier_circuit_zeroed": round(float(np.mean((zero_do["probs_cal"][obs_idx, di] - y_d) ** 2)), 5),
                "mean_prob_drop_when_active": round(float(np.mean(dp_zero[act])), 5) if act.any() else 0.0,
                "call_flip_rate_when_active": round(float(np.mean(flips[act])), 5) if act.any() else 0.0,
                "max_abs_delta_when_inactive": round(float(np.max(np.abs(dp_zero[~act]))), 7) if (~act).any() else 0.0,
            }

        macro_b12_fact = round(float(np.mean([brier_tbl[d]["brier_factual"] for d in DRUGS_PANEL_B12])), 5)
        macro_b12_noraw = round(float(np.mean([brier_tbl[d]["brier_no_raw_residual"] for d in DRUGS_PANEL_B12])), 5)
        macro_b12_z0 = round(float(np.mean([brier_tbl[d]["brier_circuit_zeroed"] for d in DRUGS_PANEL_B12])), 5)
        macro_b11_fact = round(float(np.mean([brier_tbl[d]["brier_factual"] for d in DRUGS_PANEL_B11_CLEAN])), 5)
        macro_b11_noraw = round(float(np.mean([brier_tbl[d]["brier_no_raw_residual"] for d in DRUGS_PANEL_B11_CLEAN])), 5)
        macro_b11_z0 = round(float(np.mean([brier_tbl[d]["brier_circuit_zeroed"] for d in DRUGS_PANEL_B11_CLEAN])), 5)

        # 2. Pure single-determinant circuit-node interchange on real Saudi determinant-negative isolates
        ic_res = {}
        for tag, recip_ok, extra_evs, td, ods in interventions:
            r_idx = [i for i, s in enumerate(sids) if recip_ok(events_by_sid[s])]
            r_samps = [samples[i] for i in r_idx]
            d_samps = [{"events": list(events_by_sid[sids[i]]) + list(extra_evs)} for i in r_idx]
            base = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="factual")
            swap = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="interchange", donor_samples=d_samps)
            full_in = eval_ensemble_decomposed(ckpts, prior, d_samps, z_do_mode="factual")
            tdi = d_to_i[td]
            pb, pa, pf = base["probs_cal"][:, tdi], swap["probs_cal"][:, tdi], full_in["probs_cal"][:, tdi]
            off = {}
            for od in ods:
                odi = d_to_i[od]
                off[od] = {
                    "circuit_only_max_abs_bleed": round(float(np.max(np.abs(swap["probs_cal"][:, odi] - base["probs_cal"][:, odi]))), 7),
                    "full_input_mean_abs_bleed": round(float(np.mean(np.abs(full_in["probs_cal"][:, odi] - base["probs_cal"][:, odi]))), 5),
                }
            # Also track erythromycin when inserting ermC, and levofloxacin when inserting gyrA+parC
            extra_target = {}
            if tag == "do_z(ermC)":
                edi = d_to_i["erythromycin"]
                extra_target["erythromycin_delta_circuit"] = round(float(np.mean(swap["probs_cal"][:, edi] - base["probs_cal"][:, edi])), 5)
            if tag == "do_z(gyrA_S84L+parC_S80F)":
                ldi = d_to_i["levofloxacin"]
                mdi = d_to_i["moxifloxacin"]
                extra_target["levofloxacin_delta_circuit"] = round(float(np.mean(swap["probs_cal"][:, ldi] - base["probs_cal"][:, ldi])), 5)
                extra_target["moxifloxacin_delta_circuit"] = round(float(np.mean(swap["probs_cal"][:, mdi] - base["probs_cal"][:, mdi])), 5)

            ic_res[tag] = {
                "target_drug": td,
                "n_recipients": len(r_idx),
                "mean_p_before": round(float(np.mean(pb)), 5),
                "mean_p_after_circuit_only": round(float(np.mean(pa)), 5),
                "mean_p_after_full_input": round(float(np.mean(pf)), 5),
                "delta_circuit_only": round(float(np.mean(pa - pb)), 5),
                "delta_full_input": round(float(np.mean(pf - pb)), 5),
                "circuit_share_of_full_delta": round(float(np.mean(pa - pb) / max(float(np.mean(pf - pb)), 1e-9)), 4),
                "pct_positive_circuit_only": round(float(np.mean((pa - pb) > 1e-4)), 5),
                "pct_flipped_circuit_only": round(float(np.mean((pb < 0.5) & (pa >= 0.5))), 5),
                "pct_flipped_full_input": round(float(np.mean((pb < 0.5) & (pf >= 0.5))), 5),
                "offtarget": off,
                "extra_target": extra_target,
            }

        results["arms"][arm_name] = {
            "macro_b12": {"factual": macro_b12_fact, "no_raw_residual": macro_b12_noraw, "circuit_zeroed": macro_b12_z0},
            "macro_b11_clean": {"factual": macro_b11_fact, "no_raw_residual": macro_b11_noraw, "circuit_zeroed": macro_b11_z0},
            "per_drug": brier_tbl,
            "single_determinant_interchange": ic_res,
        }
        print(f"[Saudi-582 clean] {arm_name}: B12 fact={macro_b12_fact} no_raw={macro_b12_noraw} z0={macro_b12_z0} | B11 fact={macro_b11_fact} no_raw={macro_b11_noraw} z0={macro_b11_z0}", flush=True)

    out_p = OUT / "saudi_582_clean_interchange.json"
    out_p.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

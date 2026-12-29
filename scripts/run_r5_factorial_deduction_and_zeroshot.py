#!/usr/bin/env python3
"""Round 5 (R5.3 & R5.18): Upstream GPU retraining script for Factorial Separation of KG
Alignments vs ELK Circuit Wiring across TB, PA, and SA (Public, Saudi, and External 5-study),
plus lossless per-isolate zero-label TB BDQ/CFZ score export.

NOTE (upstream-only retraining script): Requires PyTorch + raw genomic feature packs configured
via environment variables `CAUSAMR_CK_DIR` and `CAUSAMR_V6_DIR` (defaults to repository root;
not required for offline score verification or figure/table replay).

Separates the 3 confounded factors in Round 4's `owl_asserted_only`:
  1. `kg_elk_circ_direct`: keeps 100% of v9 KG edges (0 KG edge changes!) and removes ONLY
     ELK property-chain-compiled complex/regulator circuit wiring (preserving 100% of direct
     gene->drug roles). Isolates bundled regulatory circuit structure!
  2. `kg_asserted_circ_full`: removes ALL `ELK_inferred_SIO_alignment` KG edges while keeping
     100% of the full ELK-compiled circuit intact. Isolates KG alignment edges!
  3. `kg_pure_elk_circ_full` (TB & PA only; SA has 0 lexical edges): removes ONLY the lexical
     `mech_to_sio` edges (9 TB, 7 PA) while keeping 100% of ELK ARO->SIO edges and 100% of the
     full circuit. Isolates lexical keyword alignment edges!
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

CK = Path(os.environ.get("CAUSAMR_CK_DIR", str(REPO_ROOT)))
V6 = Path(os.environ.get("CAUSAMR_V6_DIR", str(REPO_ROOT)))
OUT = CK / "ismb2027/audit/r5_factorial_deduction"
AP_DIR = CK / "ismb2027/audit/r4_assertion_preserving"
ARCHIVE_DIR = CK / "ismb2027/audit/eval_archive"

from causamr.benchmark_v9_sio_do import (
    PA_TAXON,
    SA_TAXON,
    TB_TAXON,
    _worker_pa_v9,
    _worker_sa_v9,
    _worker_tb_epistasis_stress,
    _worker_tb_v9,
    predict_fp64,
)
from causamr.do_intervention import (
    MechanisticDoCircuit,
    extract_batch_do_state,
)
from causamr.evaluate_sa_v8_public import AB_NORM
from causamr.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    extract_saudi_events,
)
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.owl_circuit_compiler import compile_circuits_from_owl
from run_r1_remediation_audit import mash_clusters_fixed
from run_r2_remediation_audit import evaluate_strict_panel


def strip_kg_edges_by_mode(kg_v9: dict, mode: str, new_circuit: dict) -> tuple[dict, dict]:
    """mode in {'keep_all', 'strip_lexical_only', 'strip_all_sio_alignment'}."""
    kg_out = copy.deepcopy(kg_v9)
    kept = []
    rm_aro, rm_lex = 0, 0
    for e in kg_v9["edges"]:
        if e.get("source") == "ELK_inferred_SIO_alignment":
            is_aro = "ARO_" in str(e.get("subject", ""))
            if mode == "strip_all_sio_alignment":
                if is_aro:
                    rm_aro += 1
                else:
                    rm_lex += 1
                continue
            elif mode == "strip_lexical_only" and not is_aro:
                rm_lex += 1
                continue
        kept.append(e)
    kg_out["edges"] = kept
    circ = copy.deepcopy(new_circuit)
    circ["taxon"] = kg_v9["causal_circuit"]["taxon"]
    kg_out["causal_circuit"] = circ
    return kg_out, {
        "mode": mode,
        "n_edges_orig": len(kg_v9["edges"]),
        "n_edges_kept": len(kept),
        "removed_elk_aro_sio": rm_aro,
        "removed_lexical_mech_sio": rm_lex,
    }


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    ofn_path = CK / "sio_owl_v9/nelly-amr-sio-mechanistic.ofn"
    post_tsv = CK / "ismb2027/audit/owl_robot_reports/post_sub.tsv"
    if not post_tsv.exists():
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as td:
            q_p = Path(td) / "q.sparql"
            q_p.write_text(
                "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
                "SELECT ?c ?p WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?c) && isIRI(?p)) }\n"
            )
            out_t = Path(td) / "post.tsv"
            subprocess.run([
                "java", "-Xmx6G", "-jar", str(CK / "ontologies/tools/robot.jar"),
                "query", "--input", str(CK / "sio_owl_v9/nelly-amr-sio-reasoned-elk.owl"),
                "--query", str(q_p), str(out_t),
            ], check=True)
            post_pairs = {
                (ln.split("\t")[0].strip("<>"), ln.split("\t")[1].strip("<>"))
                for ln in out_t.read_text().splitlines()[1:] if len(ln.split("\t")) >= 2
            }
    else:
        post_pairs = {
            (ln.split("\t")[0].strip("<>"), ln.split("\t")[1].strip("<>"))
            for ln in post_tsv.read_text().splitlines()[1:] if len(ln.split("\t")) >= 2
        }

    # Independently compile BOTH full ELK circuits and direct-role-only circuits via owl_circuit_compiler!
    circ_full, _ = compile_circuits_from_owl(ofn_path, post_pairs, include_chain_roles=True)
    circ_direct, _ = compile_circuits_from_owl(ofn_path, post_pairs, include_chain_roles=False)

    kg_tb_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-tb-kg-v9-sio.json")
    kg_pa_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    kg_sa_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")

    kg_tb_elk_cdir, st_tb_cdir = strip_kg_edges_by_mode(kg_tb_v9, "keep_all", circ_direct["tb"])
    kg_tb_ass_cful, st_tb_kass = strip_kg_edges_by_mode(kg_tb_v9, "strip_all_sio_alignment", circ_full["tb"])
    kg_tb_pelk_cful, st_tb_pelk = strip_kg_edges_by_mode(kg_tb_v9, "strip_lexical_only", circ_full["tb"])

    kg_pa_elk_cdir, st_pa_cdir = strip_kg_edges_by_mode(kg_pa_v9, "keep_all", circ_direct["pa"])
    kg_pa_ass_cful, st_pa_kass = strip_kg_edges_by_mode(kg_pa_v9, "strip_all_sio_alignment", circ_full["pa"])
    kg_pa_pelk_cful, st_pa_pelk = strip_kg_edges_by_mode(kg_pa_v9, "strip_lexical_only", circ_full["pa"])

    kg_sa_elk_cdir, st_sa_cdir = strip_kg_edges_by_mode(kg_sa_v9, "keep_all", circ_direct["sa"])
    kg_sa_ass_cful, st_sa_kass = strip_kg_edges_by_mode(kg_sa_v9, "strip_all_sio_alignment", circ_full["sa"])

    edge_provenance = {
        "tb": {"kg_elk_circ_direct": st_tb_cdir, "kg_asserted_circ_full": st_tb_kass, "kg_pure_elk_circ_full": st_tb_pelk},
        "pa": {"kg_elk_circ_direct": st_pa_cdir, "kg_asserted_circ_full": st_pa_kass, "kg_pure_elk_circ_full": st_pa_pelk},
        "sa": {"kg_elk_circ_direct": st_sa_cdir, "kg_asserted_circ_full": st_sa_kass},
    }
    print("Factorial KG edge diffs:", json.dumps(edge_provenance, indent=2), flush=True)

    # =========================================================================
    # 1. TB PRIORS + LOSSLESS ZERO-LABEL BDQ/CFZ EXPORT (R5.18!)
    # =========================================================================
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        tb_pack = json.load(f)
    tb_drugs = tb_pack["drug_codes"]
    tb_sids = sorted(tb_pack["sample_events"].keys())
    tb_drug_iris = [kg_tb_v9["causal_circuit"]["drugs"][d] for d in tb_drugs]
    tb_slim_path = CK / "v9_sio_do/tb/tb_v9_slim.json"

    holdout_double, rv678_intact_bdq_r = [], []
    for s in tb_sids:
        feats = [e["feature"] for e in tb_pack["sample_events"][s]]
        has_678 = any("Rv0678" in f for f in feats)
        has_mmp_lof = any(("Rv0676c|LOF" in f or "Rv0677c|LOF" in f) for f in feats)
        if has_678 and has_mmp_lof:
            holdout_double.append(s)
        elif has_678 and tb_pack["labels"][s].get("BDQ") == "R":
            rv678_intact_bdq_r.append(s)

    def _zero_curated_norgcn(pr):
        for _, phi in pr["pairwise_phi"].items():
            phi[:, 8:] = 0.0
        for _, fch in pr["feature_channels"].items():
            if "curated_confers_resistance_to" in fch:
                fch["curated_confers_resistance_to"] = []
        return pr

    tb_priors = {
        "tb_kg_elk_circ_direct_full": compile_kg_prior(kg_tb_elk_cdir, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_elk_circ_direct_nc": compile_kg_prior(kg_tb_elk_cdir, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_elk_circ_direct_nc_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_elk_cdir, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
        "tb_kg_asserted_circ_full_full": compile_kg_prior(kg_tb_ass_cful, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_asserted_circ_full_nc": compile_kg_prior(kg_tb_ass_cful, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_asserted_circ_full_nc_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_ass_cful, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
        "tb_kg_pure_elk_circ_full_full": compile_kg_prior(kg_tb_pelk_cful, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
    }
    tb_priors_path = OUT / "tb_fact_priors.pt"
    torch.save({"priors": tb_priors}, tb_priors_path)

    # Export LOSSLESS per-isolate zero-label biophysical circuit scores for ALL 16 TB drugs (esp. BDQ & CFZ!)
    print("[Zero-shot export] Computing lossless per-isolate zero-label Delta_do scores for TB...", flush=True)
    zs_arms = {
        "elk_circ_full": tb_priors["tb_kg_asserted_circ_full_full"]["do_circuit_spec"],  # identical circuit spec to v9 full
        "direct_circ_only": tb_priors["tb_kg_elk_circ_direct_full"]["do_circuit_spec"],
    }
    zs_scores = {}
    for zname, spec in zs_arms.items():
        circ = MechanisticDoCircuit(spec).double().eval()
        zdelta = np.zeros((len(tb_sids), len(tb_drugs)), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, len(tb_sids), 2048):
                chunk = [{"events": tb_pack["sample_events"][s]} for s in tb_sids[st:st + 2048]]
                ds = torch.from_numpy(extract_batch_do_state(chunk, spec)).double()
                zdelta[st:st + len(chunk)] = circ(ds)[:, :, 0].numpy()
        zs_scores[zname] = zdelta

    zs_archive = {
        "schema": "causamr-tb-zeroshot-circuit-eval-v1",
        "precision": "lossless_float64",
        "drugs": ["BDQ", "CFZ"],
        "n_samples_total": len(tb_sids),
        "obs": {},
    }
    for d in ("BDQ", "CFZ"):
        di = tb_drugs.index(d)
        idx = [i for i, s in enumerate(tb_sids) if d in tb_pack["labels"][s]]
        zs_archive["obs"][d] = {
            "idx": idx,
            "clusters": [str(tb_pack["group_of"][tb_sids[i]]) for i in idx],
            "y": [1 if tb_pack["labels"][tb_sids[i]][d] == "R" else 0 for i in idx],
            "delta_elk_circ_full": [float(zs_scores["elk_circ_full"][i, di]) for i in idx],
            "delta_direct_circ_only": [float(zs_scores["direct_circ_only"][i, di]) for i in idx],
        }
    with gzip.open(ARCHIVE_DIR / "tb_zeroshot_bdq_eval.json.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(zs_archive, f, separators=(",", ":"), sort_keys=True)
    print(f"Exported lossless {ARCHIVE_DIR / 'tb_zeroshot_bdq_eval.json.gz'}", flush=True)

    # =========================================================================
    # 2. PA & SA PRIORS
    # =========================================================================
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_gids, pa_drugs = pa_pack["gids"], pa_pack["drug_order"]
    pa_drug_iris = [kg_pa_v9["causal_circuit"]["drugs"][d] for d in pa_drugs]
    pa_slim_path = CK / "ismb2027/audit/elk_ablation_pa/pa_slim.json"

    pa_priors = {
        "pa_kg_elk_circ_direct_full": compile_kg_prior(kg_pa_elk_cdir, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_elk_circ_direct_nc": compile_kg_prior(kg_pa_elk_cdir, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_asserted_circ_full_full": compile_kg_prior(kg_pa_ass_cful, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_asserted_circ_full_nc": compile_kg_prior(kg_pa_ass_cful, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_pure_elk_circ_full_full": compile_kg_prior(kg_pa_pelk_cful, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_pure_elk_circ_full_nc": compile_kg_prior(kg_pa_pelk_cful, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
    }
    pa_priors_path = OUT / "pa_fact_priors.pt"
    torch.save({"priors": pa_priors}, pa_priors_path)

    sa_pack_14 = V6 / "saudi-external/public-models/sa-public-ext14-pack.json"
    sa_heldout_feats = V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json"
    sa_pack = json.loads(sa_pack_14.read_text())
    sa_drug_iris = sa_pack["drugs"]

    kg_sa_cdir_path = OUT / "mechanistic-sa-kg-elk-circ-direct.json"
    kg_sa_kass_path = OUT / "mechanistic-sa-kg-asserted-circ-full.json"
    kg_sa_cdir_path.write_text(json.dumps(kg_sa_elk_cdir, sort_keys=True))
    kg_sa_kass_path.write_text(json.dumps(kg_sa_ass_cful, sort_keys=True))

    sa_priors = {
        "sa_kg_elk_circ_direct_full": compile_kg_prior(kg_sa_elk_cdir, sa_drug_iris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "sa_kg_asserted_circ_full_full": compile_kg_prior(kg_sa_ass_cful, sa_drug_iris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True),
    }
    sa_priors_path = OUT / "sa_fact_priors.pt"
    torch.save({"priors": sa_priors}, sa_priors_path)

    # =========================================================================
    # 3. PACKED GPU TRAINING (all factorial arms in parallel on H200!)
    # =========================================================================
    ctx = mp.get_context("spawn")
    all_jobs = [
        # TB epistasis holdout (4 new arms!)
        ("ep_cdir_nc", OUT / "epistasis_tb_kg_elk_circ_direct_nc.json", _worker_tb_epistasis_stress, ("tb_kg_elk_circ_direct_nc", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0)),
        ("ep_cdir_ncnr", OUT / "epistasis_tb_kg_elk_circ_direct_nc_norgcn.json", _worker_tb_epistasis_stress, ("tb_kg_elk_circ_direct_nc_norgcn", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0)),
        ("ep_kass_nc", OUT / "epistasis_tb_kg_asserted_circ_full_nc.json", _worker_tb_epistasis_stress, ("tb_kg_asserted_circ_full_nc", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0)),
        ("ep_kass_ncnr", OUT / "epistasis_tb_kg_asserted_circ_full_nc_norgcn.json", _worker_tb_epistasis_stress, ("tb_kg_asserted_circ_full_nc_norgcn", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0)),
        # TB 16D CV (3 new arms!)
        ("tb_cv_cdir", OUT / "oof_tb_kg_elk_circ_direct_full.json", _worker_tb_v9, ("tb_kg_elk_circ_direct_full", str(tb_slim_path), str(tb_priors_path), str(OUT), 0)),
        ("tb_cv_kass", OUT / "oof_tb_kg_asserted_circ_full_full.json", _worker_tb_v9, ("tb_kg_asserted_circ_full_full", str(tb_slim_path), str(tb_priors_path), str(OUT), 0)),
        ("tb_cv_pelk", OUT / "oof_tb_kg_pure_elk_circ_full_full.json", _worker_tb_v9, ("tb_kg_pure_elk_circ_full_full", str(tb_slim_path), str(tb_priors_path), str(OUT), 0)),
        # PA 13D CV (6 new arms!)
        ("pa_cdir_full", OUT / "oof_pa_kg_elk_circ_direct_full.json", _worker_pa_v9, ("pa_kg_elk_circ_direct_full", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        ("pa_cdir_nc", OUT / "oof_pa_kg_elk_circ_direct_nc.json", _worker_pa_v9, ("pa_kg_elk_circ_direct_nc", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        ("pa_kass_full", OUT / "oof_pa_kg_asserted_circ_full_full.json", _worker_pa_v9, ("pa_kg_asserted_circ_full_full", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        ("pa_kass_nc", OUT / "oof_pa_kg_asserted_circ_full_nc.json", _worker_pa_v9, ("pa_kg_asserted_circ_full_nc", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        ("pa_pelk_full", OUT / "oof_pa_kg_pure_elk_circ_full_full.json", _worker_pa_v9, ("pa_kg_pure_elk_circ_full_full", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        ("pa_pelk_nc", OUT / "oof_pa_kg_pure_elk_circ_full_nc.json", _worker_pa_v9, ("pa_kg_pure_elk_circ_full_nc", str(pa_slim_path), str(pa_priors_path), str(OUT), 0)),
        # SA full (2 new arms!)
        ("sa_cdir", OUT / "sa_kg_elk_circ_direct_full/seed-2.pt", _worker_sa_v9, ("sa_kg_elk_circ_direct_full", "mechanistic_full", True, str(sa_pack_14), str(sa_priors_path), str(sa_heldout_feats), str(kg_sa_cdir_path), str(OUT), 0)),
        ("sa_kass", OUT / "sa_kg_asserted_circ_full_full/seed-2.pt", _worker_sa_v9, ("sa_kg_asserted_circ_full_full", "mechanistic_full", True, str(sa_pack_14), str(sa_priors_path), str(sa_heldout_feats), str(kg_sa_kass_path), str(OUT), 0)),
    ]

    pending = [(n, fn, args) for n, target, fn, args in all_jobs if not target.exists()]
    print(f"Launching {len(pending)} factorial workers in batches of 9 on GPU...", flush=True)
    for bstart in range(0, len(pending), 9):
        batch = pending[bstart:bstart + 9]
        procs = []
        for n, fn, args in batch:
            p = ctx.Process(target=fn, args=(args,))
            p.start()
            procs.append((n, p))
        for n, p in procs:
            p.join()
            assert p.exitcode == 0, f"Worker {n} failed with exitcode {p.exitcode}"

    # =========================================================================
    # 4. EVALUATE SA ON SAUDI + EXTERNAL 5-STUDY & UPDATE LOSSLESS ARCHIVES!
    # =========================================================================
    def _alias_meth(pm):
        m = dict(pm)
        if "methicillin" not in m and "oxacillin" in m:
            m["methicillin"] = m["oxacillin"]
        return m

    def _alias_trim(pm):
        m = dict(pm)
        if "cotrimoxazole" not in m and "trimethoprim" in m:
            m["cotrimoxazole"] = m["trimethoprim"]
        return m

    # Saudi inference for the 2 new SA factorial arms
    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import parse_saudi_ast
    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    saudi_eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_sa_v9["nodes"] if n["kind"] == "feature"}
    samples_saudi = [{"events": extract_saudi_events(saudi_feats_raw[s], subtypes_v9)} for s in saudi_eval_ids]

    # External 5-study inference for the 2 new SA factorial arms
    ext_arch_path = ARCHIVE_DIR / "sa_blinded_external_eval.json.gz"
    ext_arch = json.loads(gzip.open(ext_arch_path, "rt").read())
    ext_packed_feats = CK / "ismb2027/audit/blinded_external/packed/external_amrfinder_features.json"
    if not ext_packed_feats.exists():
        cands = list((CK / "ismb2027/audit/blinded_external").rglob("*amrfinder*.json"))
        ext_packed_feats = cands[0]
    ext_feats_raw = json.loads(ext_packed_feats.read_text())
    ext_gids = sorted(ext_arch["qc_ids"])
    samples_ext = [{"events": extract_saudi_events(ext_feats_raw[g], subtypes_v9)} for g in ext_gids]

    sa_new_pub, sa_new_sau, sa_new_ext = {}, {}, {}
    for arm_key in ("sa_kg_elk_circ_direct_full", "sa_kg_asserted_circ_full_full"):
        cal_key = f"{arm_key}_cal"
        sa_new_pub[cal_key] = _alias_meth(json.loads((OUT / arm_key / "heldout_preds_fp64.json").read_text())["cal"])
        ckpts = [torch.load(OUT / arm_key / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        dnames, temps = ckpts[0]["drug_names"], ckpts[0]["calibration_temperatures"]
        z_s = sum(predict_fp64(ck["state_dict"], sa_priors[arm_key], ck["raw_vocab"], samples_saudi) for ck in ckpts) / len(ckpts)
        sa_new_sau[cal_key] = _alias_trim({
            dn: {saudi_eval_ids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_s[i, di]) / temps[dn]))))) for i in range(len(saudi_eval_ids))}
            for di, dn in enumerate(dnames)
        })
        z_e = sum(predict_fp64(ck["state_dict"], sa_priors[arm_key], ck["raw_vocab"], samples_ext) for ck in ckpts) / len(ckpts)
        sa_new_ext[cal_key] = {
            dn: {ext_gids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_e[i, di]) / temps[dn]))))) for i in range(len(ext_gids))}
            for di, dn in enumerate(dnames)
        }

    # Update assertion_preserving_deduction_eval.json.gz with ALL factorial PA, SA Public, SA Saudi, & SA External arms!
    ap_path = ARCHIVE_DIR / "assertion_preserving_deduction_eval.json.gz"
    ap_arch = json.loads(gzip.open(ap_path, "rt").read())
    ap_arch["factorial_kg_edge_provenance"] = edge_provenance
    for arm_key in (
        "pa_kg_elk_circ_direct_full", "pa_kg_elk_circ_direct_nc",
        "pa_kg_asserted_circ_full_full", "pa_kg_asserted_circ_full_nc",
        "pa_kg_pure_elk_circ_full_full", "pa_kg_pure_elk_circ_full_nc",
    ):
        pr = json.loads((OUT / f"oof_{arm_key}.json").read_text())["probs"]
        ap_arch["pa"]["probs"][arm_key] = {
            d: {g: float(pr[d][g]) for g in ap_arch["pa"]["labels"][d]}
            for d in ap_arch["pa"]["drugs"]
        }
    for cal_key in sa_new_pub:
        ap_arch["sa_public"]["probs"][cal_key] = {
            d: {g: float(sa_new_pub[cal_key][d][g]) for g in ap_arch["sa_public"]["labels"][d]}
            for d in ap_arch["sa_public"]["drugs_12d"]
        }
        ap_arch["sa_saudi"]["probs"][cal_key] = {
            d: {s: float(sa_new_sau[cal_key][d][s]) for s in ap_arch["sa_saudi"]["labels"][d]}
            for d in ap_arch["sa_saudi"]["drugs_12d"]
        }
    # Also store SA external factorial predictions inside `sa_blinded_external_eval.json.gz` (tagged post-hoc factorial!)
    for cal_key in sa_new_ext:
        ext_arch["probs"][cal_key] = {
            d: {g: float(sa_new_ext[cal_key][d][g]) for g in ext_arch["labels"][d]}
            for d in ext_arch["drugs_all"]
            if d in sa_new_ext[cal_key]
        }
    with gzip.open(ap_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(ap_arch, f, separators=(",", ":"), sort_keys=True)
    with gzip.open(ext_arch_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(ext_arch, f, separators=(",", ":"), sort_keys=True)

    # Update tb_cryptic_eval.json.gz with ALL factorial TB CV and TB 52-case holdout arms!
    tb_arch_path = ARCHIVE_DIR / "tb_cryptic_eval.json.gz"
    tb_arch = json.loads(gzip.open(tb_arch_path, "rt").read())
    for arm_key in ("tb_kg_elk_circ_direct_full", "tb_kg_asserted_circ_full_full", "tb_kg_pure_elk_circ_full_full"):
        pr = json.loads((OUT / f"oof_{arm_key}.json").read_text())["probs"]
        for d in tb_drugs:
            idx_list = tb_arch["obs"][d]["idx"]
            tb_arch["obs"][d]["p"][arm_key] = [float(pr[d][tb_sids[i]]) for i in idx_list]

    all52 = tb_arch["epistasis_all_52"]["sids_all_52"]
    bdq_keys = sorted(tb_arch["epistasis_32"]["y_bdq"].keys())
    cfz_keys = sorted(tb_arch["epistasis_32"]["y_cfz"].keys())
    for arm_key in (
        "tb_kg_elk_circ_direct_nc", "tb_kg_elk_circ_direct_nc_norgcn",
        "tb_kg_asserted_circ_full_nc", "tb_kg_asserted_circ_full_nc_norgcn",
    ):
        epd = json.loads((OUT / f"epistasis_{arm_key}.json").read_text())
        tb_arch["epistasis_all_52"]["probs_bdq"][arm_key] = {s: float(epd["heldout_double_mutant_bdq_probs"][s]) for s in all52}
        tb_arch["epistasis_all_52"]["probs_cfz"][arm_key] = {s: float(epd["heldout_double_mutant_cfz_probs"][s]) for s in all52}
        tb_arch["epistasis_32"]["probs_bdq"][arm_key] = {s: float(epd["heldout_double_mutant_bdq_probs"][s]) for s in bdq_keys}
        tb_arch["epistasis_32"]["probs_cfz"][arm_key] = {s: float(epd["heldout_double_mutant_cfz_probs"][s]) for s in cfz_keys}

    with gzip.open(tb_arch_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(tb_arch, f, separators=(",", ":"), sort_keys=True)

    (OUT / "r5_factorial_done.json").write_text(json.dumps({
        "schema": "causamr-r5-factorial-done-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "edge_provenance": edge_provenance,
    }, indent=2) + "\n")
    print(f"ALL R5 FACTORIAL ARMS + ZERO-SHOT ARCHIVE COMPLETE in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

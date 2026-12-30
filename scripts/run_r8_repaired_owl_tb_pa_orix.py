#!/usr/bin/env python3
"""Round 8 (R8.3): Retrain affected M. tuberculosis & P. aeruginosa circuit models
under the biologically repaired SIO--ARO OWL ontology (`nelly-amr-sio-mechanistic.ofn`):
  1. TB `Rv2416c` (eis) typed as ChromosomalAminoglycosideAcetyltransferase (ARO_3000121), not beta-lactamase.
  2. TB `Rv1979c` removed from `TB_MmpSL5` efflux repressors.
  3. PA `ampR` moved from `targets` (ARO_3000708) to `chromosomal_inactivators["ampC"]["activators"]` (Chain 5),
     and `ampC` removed from `targets` (captured via `eta_mis` inside `C_inact` gated by intact `ampC`).
  4. PA `PA_MexEF_OprN` removed `imipenem`, replaced by `mexT -> oprD` porin repression (Chain 6).

Subcommands:
  --mode tb : Retrains TB 16D CV (6 circuit-dependent arms), 8 TB 52-holdout epistasis stress arms
              + 417-isolate counterfactuals, and lossless zero-label TB BDQ/CFZ scores.
  --mode pa : Retrains PA 13D CV (11 circuit-dependent arms), PA zero-label 13D circuit AUROC,
              PA 50-isolate fixed-weight circuit swaps (incl. ampR->ampR+ampC and mexT->oprD),
              and post-repair external PA sensitivity (n=405, keeping pa-ext-lock-v1 untouched!).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

CK = Path(os.environ.get("CAUSAMR_CK_DIR", "/mnt/data/u/hohndor/project-nelly/cross-kingdom"))
R8_CODE = Path(os.environ.get("CAUSAMR_R8_CODE", str(CK / "ismb2027/r8_causamr")))
if str(R8_CODE) not in sys.path:
    sys.path.insert(0, str(R8_CODE))

from causamr.benchmark_v9_sio_do import (
    PA_TAXON,
    TB_TAXON,
    _train_pa_fold,
    _worker_pa_v9,
    _worker_tb_epistasis_stress,
    _worker_tb_v9,
    predict_fp64,
)
from causamr.do_intervention import MechanisticDoCircuit, extract_batch_do_state, extract_sample_do_state
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, encode_samples
from causamr.owl_circuit_compiler import compile_circuits_from_owl


def load_elk_pairs(gz_path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0].startswith("http") and parts[1].startswith("http"):
                pairs.add((parts[0], parts[1]))
    return pairs


def strip_kg_edges_by_mode(kg_v9: dict, mode: str, new_circuit: dict) -> dict:
    kg_out = copy.deepcopy(kg_v9)
    kept = []
    for e in kg_v9["edges"]:
        if e.get("source") == "ELK_inferred_SIO_alignment":
            is_aro = "ARO_" in str(e.get("subject", ""))
            if mode == "strip_all_sio_alignment":
                continue
            if mode == "strip_lexical_only" and not is_aro:
                continue
        kept.append(e)
    kg_out["edges"] = kept
    circ = copy.deepcopy(new_circuit)
    circ["taxon"] = kg_v9["causal_circuit"]["taxon"]
    # Normalize underscore drug aliases back to slash keys expected by PA pack if present in kg_v9
    orig_drugs = kg_v9["causal_circuit"].get("drugs", {})
    alias_map = {}
    for orig_d in orig_drugs:
        if "/" in orig_d and orig_d.replace("/", "_") in circ.get("drugs", {}):
            alias_map[orig_d.replace("/", "_")] = orig_d
    if alias_map:
        circ["drugs"] = {alias_map.get(k, k): v for k, v in circ["drugs"].items()}
        for comp in circ.get("complexes", {}).values():
            comp["drugs"] = [alias_map.get(d, d) for d in comp.get("drugs", [])]
        for ci in circ.get("chromosomal_inactivators", {}).values():
            ci["drugs"] = [alias_map.get(d, d) for d in ci.get("drugs", [])]
        circ["per_drug_roles"] = {alias_map.get(k, k): v for k, v in circ.get("per_drug_roles", {}).items()}
    kg_out["causal_circuit"] = circ
    return kg_out


def _zero_curated_norgcn(pr: dict) -> dict:
    for _, phi in pr["pairwise_phi"].items():
        phi[:, 8:] = 0.0
    for _, fch in pr["feature_channels"].items():
        if "curated_confers_resistance_to" in fch:
            fch["curated_confers_resistance_to"] = []
    return pr


def run_tb(owl_dir: Path, out_dir: Path):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    ofn_path = owl_dir / "nelly-amr-sio-mechanistic.ofn"
    pairs = load_elk_pairs(owl_dir / "elk_subclass_pairs.tsv.gz")
    circ_full, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=True)
    circ_direct, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=False)

    # Sanity check R8.3 TB repair
    assert "Rv1979c" not in circ_full["tb"]["complexes"]["TB_MmpSL5"]["repressors"]
    assert circ_full["tb"]["complexes"]["TB_MmpSL5"]["repressors"] == ["Rv0678"]

    kg_tb_base, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-tb-kg-v9-sio.json")
    kg_tb_full = strip_kg_edges_by_mode(kg_tb_base, "keep_all", circ_full["tb"])
    kg_tb_cdir = strip_kg_edges_by_mode(kg_tb_base, "keep_all", circ_direct["tb"])
    kg_tb_kass = strip_kg_edges_by_mode(kg_tb_base, "strip_all_sio_alignment", circ_full["tb"])
    kg_tb_pelk = strip_kg_edges_by_mode(kg_tb_base, "strip_lexical_only", circ_full["tb"])
    kg_tb_jass = strip_kg_edges_by_mode(kg_tb_base, "strip_all_sio_alignment", circ_direct["tb"])

    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        tb_pack = json.load(f)
    tb_drugs = tb_pack["drug_codes"]
    tb_sids = sorted(tb_pack["sample_events"].keys())
    tb_drug_iris = [kg_tb_full["causal_circuit"]["drugs"][d] for d in tb_drugs]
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

    tb_priors = {
        "v9_sio_do_full": compile_kg_prior(kg_tb_full, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, shuffle_seed=0, use_do_circuit=True),
        "v9_sio_do_shuffled": compile_kg_prior(kg_tb_full, tb_drug_iris, mode="mechanistic_shuffled", taxon=TB_TAXON, shuffle_seed=0, use_do_circuit=True),
        "tb_kg_elk_circ_direct_full": compile_kg_prior(kg_tb_cdir, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_asserted_circ_full_full": compile_kg_prior(kg_tb_kass, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_pure_elk_circ_full_full": compile_kg_prior(kg_tb_pelk, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_owl_asserted_only_full": compile_kg_prior(kg_tb_jass, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        # Epistasis stress-test arms (curated channels disabled!)
        "v9_sio_do_no_curated": compile_kg_prior(kg_tb_full, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "v9_sio_do_no_curated_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_full, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
        "tb_kg_elk_circ_direct_nc": compile_kg_prior(kg_tb_cdir, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_elk_circ_direct_nc_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_cdir, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
        "tb_kg_asserted_circ_full_nc": compile_kg_prior(kg_tb_kass, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_kg_asserted_circ_full_nc_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_kass, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
        "tb_owl_asserted_only_no_curated": compile_kg_prior(kg_tb_jass, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_owl_asserted_only_no_curated_norgcn": _zero_curated_norgcn(compile_kg_prior(kg_tb_jass, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True)),
    }
    priors_path = out_dir / "tb_r8_priors.pt"
    torch.save({"priors": tb_priors}, priors_path)

    # 1. Lossless zero-label TB BDQ/CFZ scores + 16D zero-label AUROC
    from sklearn.metrics import roc_auc_score
    zs_out = {"schema": "causamr-tb-zeroshot-circuit-eval-v1", "precision": "lossless_float64", "drugs": ["BDQ", "CFZ"], "n_samples_total": len(tb_sids), "obs": {}, "macro_16d_auroc": {}}
    zs_scores = {}
    for zname, pname in (("elk_circ_full", "v9_sio_do_full"), ("direct_circ_only", "tb_kg_elk_circ_direct_full")):
        spec = tb_priors[pname]["do_circuit_spec"]
        circ = MechanisticDoCircuit(spec).double().eval()
        zdelta = np.zeros((len(tb_sids), len(tb_drugs)), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, len(tb_sids), 2048):
                chunk = [{"events": tb_pack["sample_events"][s]} for s in tb_sids[st : st + 2048]]
                ds = torch.from_numpy(extract_batch_do_state(chunk, spec)).double()
                zdelta[st : st + len(chunk)] = circ(ds)[:, :, 0].numpy()
        zs_scores[zname] = zdelta
        aucs = []
        for di, d in enumerate(tb_drugs):
            ys = [1 if tb_pack["labels"][s][d] == "R" else 0 for s in tb_sids if d in tb_pack["labels"][s]]
            ps = [zdelta[i, di] for i, s in enumerate(tb_sids) if d in tb_pack["labels"][s]]
            if len(set(ys)) == 2:
                aucs.append(float(roc_auc_score(ys, ps)))
        zs_out["macro_16d_auroc"][zname] = round(float(np.mean(aucs)), 6)
    for d in ("BDQ", "CFZ"):
        di = tb_drugs.index(d)
        idx = [i for i, s in enumerate(tb_sids) if d in tb_pack["labels"][s]]
        zs_out["obs"][d] = {
            "idx": idx,
            "y": [1 if tb_pack["labels"][tb_sids[i]][d] == "R" else 0 for i in idx],
            "elk_circ_full": [float(zs_scores["elk_circ_full"][i, di]) for i in idx],
            "direct_circ_only": [float(zs_scores["direct_circ_only"][i, di]) for i in idx],
        }
    with gzip.open(out_dir / "tb_zeroshot_bdq_eval_r8.json.gz", "wt", encoding="utf-8") as f:
        json.dump(zs_out, f)
    print(f"[R8 TB] Zero-shot 16D macro AUROC: {zs_out['macro_16d_auroc']}", flush=True)

    # 2. Run 6 TB 16D CV arms in parallel (packed on 1 H200)
    cv_arms = [
        "v9_sio_do_full",
        "v9_sio_do_shuffled",
        "tb_kg_elk_circ_direct_full",
        "tb_kg_asserted_circ_full_full",
        "tb_kg_pure_elk_circ_full_full",
        "tb_owl_asserted_only_full",
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=6) as pool:
        pool.map(_worker_tb_v9, [(a, str(tb_slim_path), str(priors_path), str(out_dir), i) for i, a in enumerate(cv_arms)])

    # 3. Run 8 TB epistasis stress-test arms in parallel (packed on 1 H200)
    epi_arms = [
        "v9_sio_do_no_curated",
        "v9_sio_do_no_curated_norgcn",
        "tb_kg_elk_circ_direct_nc",
        "tb_kg_elk_circ_direct_nc_norgcn",
        "tb_kg_asserted_circ_full_nc",
        "tb_kg_asserted_circ_full_nc_norgcn",
        "tb_owl_asserted_only_no_curated",
        "tb_owl_asserted_only_no_curated_norgcn",
    ]
    with ctx.Pool(processes=8) as pool:
        pool.map(
            _worker_tb_epistasis_stress,
            [(a, str(tb_slim_path), str(priors_path), holdout_double, rv678_intact_bdq_r, str(out_dir), i) for i, a in enumerate(epi_arms)],
        )

    # Package compact gzip archive of all repaired TB outputs
    pack_tb(out_dir, time.monotonic() - t0)


def run_tb_stress(out_dir: Path):
    """Run ONLY the 8 TB epistasis stress-test arms using already-built tb_r8_priors.pt."""
    t0 = time.monotonic()
    priors_path = out_dir / "tb_r8_priors.pt"
    tb_slim_path = CK / "v9_sio_do/tb/tb_v9_slim.json"
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        tb_pack = json.load(f)
    tb_sids = sorted(tb_pack["sample_events"].keys())
    holdout_double, rv678_intact_bdq_r = [], []
    for s in tb_sids:
        feats = [e["feature"] for e in tb_pack["sample_events"][s]]
        has_678 = any("Rv0678" in f for f in feats)
        has_mmp_lof = any(("Rv0676c|LOF" in f or "Rv0677c|LOF" in f) for f in feats)
        if has_678 and has_mmp_lof:
            holdout_double.append(s)
        elif has_678 and tb_pack["labels"][s].get("BDQ") == "R":
            rv678_intact_bdq_r.append(s)

    epi_arms = [
        "v9_sio_do_no_curated",
        "v9_sio_do_no_curated_norgcn",
        "tb_kg_elk_circ_direct_nc",
        "tb_kg_elk_circ_direct_nc_norgcn",
        "tb_kg_asserted_circ_full_nc",
        "tb_kg_asserted_circ_full_nc_norgcn",
        "tb_owl_asserted_only_no_curated",
        "tb_owl_asserted_only_no_curated_norgcn",
    ]
    stress_dir = out_dir / "stress_parallel"
    stress_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=8) as pool:
        pool.map(
            _worker_tb_epistasis_stress,
            [(a, str(tb_slim_path), str(priors_path), holdout_double, rv678_intact_bdq_r, str(stress_dir), i) for i, a in enumerate(epi_arms)],
        )
    print(f"ALL 8 R8 TB STRESS ARMS COMPLETE in {time.monotonic()-t0:.1f}s -> {stress_dir}", flush=True)


def run_tb_cv_extra(out_dir: Path):
    """Run the 3 additional circuit-dependent TB 16D CV arms (no_curated, no_rgcn, asserted_only_no_curated)."""
    t0 = time.monotonic()
    priors_path = out_dir / "tb_r8_priors.pt"
    d = torch.load(priors_path, map_location="cpu", weights_only=False)
    tb_priors = d["priors"]
    # Add v9_sio_do_no_rgcn to an extra priors file using the exact repaired kg_tb_full!
    owl_dir = CK / "sio_owl_v9_r8"
    ofn_path = owl_dir / "nelly-amr-sio-mechanistic.ofn"
    pairs = load_elk_pairs(owl_dir / "elk_subclass_pairs.tsv.gz")
    circ_full, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=True)
    kg_tb_base, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-tb-kg-v9-sio.json")
    kg_tb_full = strip_kg_edges_by_mode(kg_tb_base, "keep_all", circ_full["tb"])
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        tb_pack = json.load(f)
    tb_drug_iris = [kg_tb_full["causal_circuit"]["drugs"][dr] for dr in tb_pack["drug_codes"]]
    extra_priors = {
        "v9_sio_do_no_curated": tb_priors["v9_sio_do_no_curated"],
        "v9_sio_do_no_rgcn": compile_kg_prior(kg_tb_full, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, shuffle_seed=0, use_do_circuit=True),
        "tb_owl_asserted_only_no_curated": tb_priors["tb_owl_asserted_only_no_curated"],
    }
    extra_priors_path = out_dir / "tb_r8_priors_extra.pt"
    torch.save({"priors": extra_priors}, extra_priors_path)
    tb_slim_path = CK / "v9_sio_do/tb/tb_v9_slim.json"
    extra_arms = ["v9_sio_do_no_curated", "v9_sio_do_no_rgcn", "tb_owl_asserted_only_no_curated"]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3) as pool:
        pool.map(_worker_tb_v9, [(a, str(tb_slim_path), str(extra_priors_path), str(out_dir), i) for i, a in enumerate(extra_arms)])
    print(f"ALL 3 EXTRA R8 TB CV ARMS COMPLETE in {time.monotonic()-t0:.1f}s -> {out_dir}", flush=True)


def pack_tb(out_dir: Path, elapsed_s: float = 0.0):
    cv_arms = [
        "v9_sio_do_full",
        "v9_sio_do_no_curated",
        "v9_sio_do_no_rgcn",
        "v9_sio_do_shuffled",
        "tb_kg_elk_circ_direct_full",
        "tb_kg_asserted_circ_full_full",
        "tb_kg_pure_elk_circ_full_full",
        "tb_owl_asserted_only_full",
        "tb_owl_asserted_only_no_curated",
    ]
    epi_arms = [
        "v9_sio_do_no_curated",
        "v9_sio_do_no_curated_norgcn",
        "tb_kg_elk_circ_direct_nc",
        "tb_kg_elk_circ_direct_nc_norgcn",
        "tb_kg_asserted_circ_full_nc",
        "tb_kg_asserted_circ_full_nc_norgcn",
        "tb_owl_asserted_only_no_curated",
        "tb_owl_asserted_only_no_curated_norgcn",
    ]
    zs_out = json.loads(gzip.open(out_dir / "tb_zeroshot_bdq_eval_r8.json.gz", "rt").read())
    # Exact count of Rv0678 + intact mmpL5/S5 BDQ-R isolates (417) for integer counterfactual_417 summary
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        tb_pack = json.load(f)
    n_417 = sum(
        1
        for s in tb_pack["sample_events"]
        if any("Rv0678" in e["feature"] for e in tb_pack["sample_events"][s])
        and not any(("Rv0676c|LOF" in e["feature"] or "Rv0677c|LOF" in e["feature"]) for e in tb_pack["sample_events"][s])
        and tb_pack["labels"][s].get("BDQ") == "R"
    )
    bundle = {
        "schema": "causamr-r8-tb-repaired-v1",
        "elapsed_s": round(elapsed_s, 1),
        "cv_arms": {},
        "epistasis_arms": {},
        "counterfactual_417": {},
        "zeroshot_macro_16d_auroc": zs_out["macro_16d_auroc"],
    }
    for a in cv_arms:
        p = out_dir / f"oof_{a}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing TB CV arm {p}")
        bundle["cv_arms"][a] = json.loads(p.read_text())["probs"]
    for a in epi_arms:
        p = out_dir / f"epistasis_{a}.json"
        if not p.exists():
            p = out_dir / "stress_parallel" / f"epistasis_{a}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing TB epistasis arm {a}")
        ep_d = json.loads(p.read_text())
        bundle["epistasis_arms"][a] = ep_d
        n_init_r = int(round(ep_d["counterfactual_rv678_bdq_pct_called_R_before"] * n_417))
        n_resens = int(round(ep_d["counterfactual_rv678_bdq_pct_resensitized"] * n_init_r))
        bundle["counterfactual_417"][a] = {
            "n_total": int(n_417),
            "mean_orig": float(ep_d["counterfactual_rv678_bdq_orig_mean"]),
            "mean_after": float(ep_d["counterfactual_rv678_bdq_after_do_mmpl5_lof_mean"]),
            "mean_delta": float(ep_d["counterfactual_rv678_bdq_delta_mean"]),
            "n_init_R": n_init_r,
            "n_resensitized": n_resens,
            "pct_resensitized": round(n_resens / max(1, n_init_r), 6),
        }
    out_gz = CK / "ismb2027/audit/r8_tb_repaired_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"ALL R8 REPAIRED TB PACKED (9 CV + 8 stress + n={n_417} cf) -> {out_gz}", flush=True)


def _run_pa_50_interchange(prior_full: dict, prior_nc: dict, pa_pack: dict, drug_iris: list[str], drugs: list[str], device) -> dict:
    """Fixed-weight circuit-only swaps across the exact 50 susceptible PA CV isolates under repaired OWL
    (incl. ampR->ampR+ampC Chain 5 and mexT->oprD Chain 6)."""
    gids = list(pa_pack["gids"])
    drug_iri_map = {d: iri for d, iri in zip(drugs, drug_iris)}
    labels_iri = {g: {drug_iri_map[d]: v for d, v in pa_pack["labels"][g].items() if d in drug_iri_map} for g in gids}
    tr_s = [{"events": pa_pack["sample_events"][g], "labels": labels_iri[g]} for g in gids]
    # Exact 50-isolate selection matching run_faithfulness_interchange.py (MEM=S & CAZ=S, intact core LOF loci & no MBL)
    bg_gids = []
    for g in gids:
        lbl = pa_pack["labels"].get(g, {})
        if lbl.get("meropenem") == "S" and lbl.get("ceftazidime") == "S":
            feats = [e.get("feature", "") for e in pa_pack["sample_events"][g]]
            if not any(
                f in ("PAO1_LOF:oprD", "PAO1_LOF:mexR", "PAO1_LOF:nalD", "PAO1_LOF:ampD", "PAO1_LOF:dacB", "PAO1_LOF:ampC", "PAO1_LOF:mexB")
                for f in feats
            ) and not any("blaVIM" in f or "blaIMP" in f for f in feats):
                bg_gids.append(g)
                if len(bg_gids) >= 50:
                    break
    assert len(bg_gids) == 50, f"Expected 50 susceptible PA backgrounds, found {len(bg_gids)}"
    bg_samples = [{"events": pa_pack["sample_events"][g]} for g in bg_gids]

    swaps = {
        "bg": [],
        "do(oprD=LOF)": [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}],
        "do(mexR=LOF)": [{"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}],
        "do(oprD=LOF,mexR=LOF)": [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}],
        "do(oprD=LOF,mexR=LOF,mexB=LOF)": [
            {"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexB", "subtype": "POINT_DISRUPT"},
        ],
        "do(mexT=WT)": "__CLEAR_MEXT__",
        "do(mexT=GoF)": "__SET_MEXT_GOF__",
        "do(ampD=LOF)": [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}],
        "do(ampD=LOF,ampC=LOF)": [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"}],
        "do(ampR=WT)": "__CLEAR_AMPR__",
        "do(ampR=GoF)": "__SET_AMPR_GOF__",
        "do(ampR=GoF,ampC=LOF)": "__SET_AMPR_GOF_AMPC_LOF__",
    }
    res_all = {}
    for arm_lbl, prior in (("v9_sio_do_full", prior_full), ("v9_sio_do_no_curated", prior_nc)):
        spec = prior["do_circuit_spec"]
        ent_idx = spec["entity_to_idx"]
        probs_by_sw = {sw: np.zeros((len(bg_samples), len(drugs)), dtype=np.float64) for sw in swaps}
        base_do = np.stack([extract_sample_do_state(list(s["events"]), spec) for s in bg_samples], axis=0)
        sw_do_arrays = {}
        for sw_name, extra_evs in swaps.items():
            if isinstance(extra_evs, str):
                arr = base_do.copy()
                if extra_evs == "__CLEAR_MEXT__":
                    arr[:, ent_idx["mexT"], :] = 0.0
                elif extra_evs == "__SET_MEXT_GOF__":
                    arr[:, ent_idx["mexT"], :] = [0.0, 1.0, 0.0, 1.0]
                elif extra_evs == "__CLEAR_AMPR__":
                    arr[:, ent_idx["ampR"], :] = 0.0
                elif extra_evs == "__SET_AMPR_GOF__":
                    arr[:, ent_idx["ampR"], :] = [0.0, 1.0, 0.0, 1.0]
                elif extra_evs == "__SET_AMPR_GOF_AMPC_LOF__":
                    arr[:, ent_idx["ampR"], :] = [0.0, 1.0, 0.0, 1.0]
                    arr[:, ent_idx["ampC"], 0] = 1.0
                sw_do_arrays[sw_name] = arr
            else:
                sw_do_arrays[sw_name] = np.stack([
                    extract_sample_do_state(list(s["events"]) + extra_evs, spec)
                    for s in bg_samples
                ], axis=0)
        for sd in (0, 1, 2):
            _, _, _, rv, st = _train_pa_fold(prior, tr_s, None, lr=0.004, epochs=25, seed=sd, device=device, select_best_epoch=False)
            model = MechanisticPairedModel(prior, rv, width=64, num_heads=4, dropout=0.0, raw_dropout=0.0)
            model.load_state_dict(st)
            model.double().eval()
            b_bg = encode_samples(bg_samples, prior, rv)
            with torch.no_grad():
                for sw_name, do_arr in sw_do_arrays.items():
                    z = model(
                        b_bg["raw_ids"], b_bg["subtype_ids"], b_bg["qual_feats"].double(),
                        b_bg["event_sample"], b_bg["event_slot"], b_bg["valid_mask"],
                        b_bg["chan_bags"], b_bg["event_phi"].double(),
                        do_state=torch.from_numpy(do_arr).double(),
                    ).numpy().astype(np.float64)
                    probs_by_sw[sw_name] += z
        arm_summary = {}
        bg_p = 1.0 / (1.0 + np.exp(-np.clip(probs_by_sw["bg"] / 3.0, -40.0, 40.0)))
        mext_wt_p = 1.0 / (1.0 + np.exp(-np.clip(probs_by_sw["do(mexT=WT)"] / 3.0, -40.0, 40.0)))
        ampr_wt_p = 1.0 / (1.0 + np.exp(-np.clip(probs_by_sw["do(ampR=WT)"] / 3.0, -40.0, 40.0)))
        for sw_name, zsum in probs_by_sw.items():
            p = 1.0 / (1.0 + np.exp(-np.clip(zsum / 3.0, -40.0, 40.0)))
            ref_p = mext_wt_p if sw_name == "do(mexT=GoF)" else (ampr_wt_p if sw_name in ("do(ampR=GoF)", "do(ampR=GoF,ampC=LOF)") else bg_p)
            dp = p - ref_p
            arm_summary[sw_name] = {
                d: {
                    "mean": round(float(np.mean(p[:, di])), 5),
                    "median_delta": round(float(np.median(dp[:, di])), 5),
                    "q25_delta": round(float(np.percentile(dp[:, di], 25)), 5),
                    "q75_delta": round(float(np.percentile(dp[:, di], 75)), 5),
                    "mean_delta": round(float(np.mean(dp[:, di])), 5),
                }
                for di, d in enumerate(drugs)
                if d in ("meropenem", "imipenem", "ceftazidime", "cefepime", "ciprofloxacin", "amikacin")
            }
        res_all[arm_lbl] = arm_summary
    return res_all


def run_pa_swaps_only(out_dir: Path):
    """Re-run ONLY the 50-isolate susceptible PA swaps cleanly on CPU and update r8_pa_repaired_results.json.gz."""
    t0 = time.monotonic()
    torch.set_num_threads(8)
    pa_priors = torch.load(out_dir / "pa_r8_priors.pt", weights_only=False)["priors"]
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    kg_pa_base, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    pa_drug_iris = [kg_pa_base["causal_circuit"]["drugs"][d] for d in pa_drugs]
    pa_swaps = _run_pa_50_interchange(pa_priors["v9_sio_do_full"], pa_priors["v9_sio_do_no_curated"], pa_pack, pa_drug_iris, pa_drugs, torch.device("cpu"))
    print("[R8 PA swaps CLEAN n=50 S] v9_sio_do_full:", json.dumps(pa_swaps["v9_sio_do_full"], indent=2), flush=True)
    out_gz = CK / "ismb2027/audit/r8_pa_repaired_results.json.gz"
    bundle = json.loads(gzip.open(out_gz, "rt", encoding="utf-8").read())
    bundle["pa_50_interchange"] = pa_swaps
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"UPDATED PA 50-ISOLATE SWAPS in {time.monotonic()-t0:.1f}s -> {out_gz}", flush=True)


def run_pa(owl_dir: Path, out_dir: Path):
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    ofn_path = owl_dir / "nelly-amr-sio-mechanistic.ofn"
    pairs = load_elk_pairs(owl_dir / "elk_subclass_pairs.tsv.gz")
    circ_full, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=True)
    circ_direct, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=False)

    # Sanity check R8.3 PA repairs
    assert "ampR" in circ_full["pa"]["chromosomal_inactivators"]["ampC"]["activators"]
    assert "mexT" in circ_full["pa"]["porin_repressors"]["oprD"]
    assert "imipenem" not in circ_full["pa"]["complexes"]["PA_MexEF_OprN"]["drugs"]

    kg_pa_base, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    kg_pa_full = strip_kg_edges_by_mode(kg_pa_base, "keep_all", circ_full["pa"])
    kg_pa_cdir = strip_kg_edges_by_mode(kg_pa_base, "keep_all", circ_direct["pa"])
    kg_pa_kass = strip_kg_edges_by_mode(kg_pa_base, "strip_all_sio_alignment", circ_full["pa"])
    kg_pa_pelk = strip_kg_edges_by_mode(kg_pa_base, "strip_lexical_only", circ_full["pa"])
    kg_pa_jass = strip_kg_edges_by_mode(kg_pa_base, "strip_all_sio_alignment", circ_direct["pa"])

    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    pa_gids = pa_pack["gids"]
    pa_drug_iris = [kg_pa_full["causal_circuit"]["drugs"][d] for d in pa_drugs]
    pa_slim_path = CK / "v9_sio_do/pa/pa_v9_slim.json"

    pa_priors = {
        "v9_sio_do_full": compile_kg_prior(kg_pa_full, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "v9_sio_do_no_curated": compile_kg_prior(kg_pa_full, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "v9_sio_do_shuffled": compile_kg_prior(kg_pa_full, pa_drug_iris, mode="mechanistic_shuffled", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_kg_elk_circ_direct_full": compile_kg_prior(kg_pa_cdir, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, use_do_circuit=True),
        "pa_kg_asserted_circ_full_full": compile_kg_prior(kg_pa_kass, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, use_do_circuit=True),
        "pa_kg_pure_elk_circ_full_full": compile_kg_prior(kg_pa_pelk, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, use_do_circuit=True),
        "pa_owl_asserted_only_full": compile_kg_prior(kg_pa_jass, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, use_do_circuit=True),
        "pa_kg_elk_circ_direct_nc": compile_kg_prior(kg_pa_cdir, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True),
        "pa_kg_asserted_circ_full_nc": compile_kg_prior(kg_pa_kass, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True),
        "pa_kg_pure_elk_circ_full_nc": compile_kg_prior(kg_pa_pelk, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True),
        "pa_owl_asserted_only_nc": compile_kg_prior(kg_pa_jass, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True),
    }
    priors_path = out_dir / "pa_r8_priors.pt"
    torch.save({"priors": pa_priors}, priors_path)

    # 1. Zero-label PA circuit probabilities (lossless float64)
    spec_pa = pa_priors["v9_sio_do_full"]["do_circuit_spec"]
    circ_pa = MechanisticDoCircuit(spec_pa).double().eval()
    with torch.no_grad():
        ds = torch.from_numpy(extract_batch_do_state([{"events": pa_pack["sample_events"][g]} for g in pa_gids], spec_pa)).double()
        zd = circ_pa(ds)[:, :, 0].numpy()
    zs_pa_probs = {
        d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zd[i, di]) - 0.5))))) for i, g in enumerate(pa_gids)}
        for di, d in enumerate(pa_drugs)
    }

    # 2. Run all 11 PA 13D CV arms in parallel (packed on 1 H200)
    cv_arms = list(pa_priors.keys())
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(6, len(cv_arms))) as pool:
        pool.map(_worker_pa_v9, [(a, str(pa_slim_path), str(priors_path), str(out_dir), i) for i, a in enumerate(cv_arms)])

    # 3. Post-repair external PA sensitivity (trained strictly on CV-1387, scored on external PA n=405; leaves pa-ext-lock-v1 untouched!)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ext_pack = json.loads(gzip.open(CK / "ismb2027/audit/pa_external/pa_external_features.json.gz", "rt").read())
    ext_gids = list(ext_pack["qc_pass_ids"])
    drug_iri_map = kg_pa_full["causal_circuit"]["drugs"]
    cv_labels_iri = {g: {drug_iri_map[d]: v for d, v in pa_pack["labels"][g].items() if d in drug_iri_map} for g in pa_gids}
    tr_samples = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids]
    ext_samples = [{"events": ext_pack["sample_events"][g]} for g in ext_gids]
    fold_of = pa_pack["fold_of"]
    in_tr = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] != 0]
    in_va = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] == 0]

    ext_post_repair = {}
    for aname in ("v9_sio_do_full", "v9_sio_do_no_curated", "v9_sio_do_shuffled"):
        prior = pa_priors[aname]
        best_lr, best_ep, best_ib = 0.003, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _, _, _ = _train_pa_fold(prior, in_tr, in_va, lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True)
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        z_acc = np.zeros((len(ext_gids), len(pa_drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, _, rv, st = _train_pa_fold(prior, tr_samples, None, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            z_acc += predict_fp64(st, prior, rv, ext_samples)
        z_acc /= 3.0
        ext_post_repair[f"{aname}_r8_repaired"] = {
            d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_acc[i, di])))))) for i, g in enumerate(ext_gids)}
            for di, d in enumerate(pa_drugs)
        }
        print(f"  [R8 PA-ext post-repair] {aname}_r8_repaired lr={best_lr} ep={best_ep}", flush=True)

    # 4. Fixed-weight 50-isolate PA circuit swaps under repaired OWL
    pa_swaps = _run_pa_50_interchange(pa_priors["v9_sio_do_full"], pa_priors["v9_sio_do_no_curated"], pa_pack, pa_drug_iris, pa_drugs, device)
    print("[R8 PA swaps] v9_sio_do_full:", json.dumps(pa_swaps["v9_sio_do_full"], indent=2), flush=True)

    bundle = {
        "schema": "causamr-r8-pa-repaired-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "cv_arms": {a: json.loads((out_dir / f"oof_{a}.json").read_text())["probs"] for a in cv_arms},
        "zeroshot_pa_probs": zs_pa_probs,
        "external_post_repair": ext_post_repair,
        "pa_50_interchange": pa_swaps,
    }
    out_gz = CK / "ismb2027/audit/r8_pa_repaired_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"ALL R8 REPAIRED PA COMPLETE in {time.monotonic()-t0:.1f}s -> {out_gz}", flush=True)


def run_pa_ext_and_swaps(out_dir: Path):
    """Run PA zero-shot + 3 post-repair external PA sensitivity arms + 50-isolate swaps using pa_r8_priors.pt."""
    t0 = time.monotonic()
    pa_priors = torch.load(out_dir / "pa_r8_priors.pt", weights_only=False)["priors"]
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    pa_gids = pa_pack["gids"]
    kg_pa_base, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    drug_iri_map = kg_pa_base["causal_circuit"]["drugs"]
    pa_drug_iris = [drug_iri_map[d] for d in pa_drugs]

    # 1. Zero-label PA circuit probabilities
    spec_pa = pa_priors["v9_sio_do_full"]["do_circuit_spec"]
    circ_pa = MechanisticDoCircuit(spec_pa).double().eval()
    with torch.no_grad():
        ds = torch.from_numpy(extract_batch_do_state([{"events": pa_pack["sample_events"][g]} for g in pa_gids], spec_pa)).double()
        zd = circ_pa(ds)[:, :, 0].numpy()
    zs_pa_probs = {
        d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zd[i, di]) - 0.5))))) for i, g in enumerate(pa_gids)}
        for di, d in enumerate(pa_drugs)
    }

    # 2. Post-repair external PA sensitivity
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ext_pack = json.loads(gzip.open(CK / "ismb2027/audit/pa_external/pa_external_features.json.gz", "rt").read())
    ext_gids = list(ext_pack["qc_pass_ids"])
    cv_labels_iri = {g: {drug_iri_map[d]: v for d, v in pa_pack["labels"][g].items() if d in drug_iri_map} for g in pa_gids}
    tr_samples = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids]
    ext_samples = [{"events": ext_pack["sample_events"][g]} for g in ext_gids]
    fold_of = pa_pack["fold_of"]
    in_tr = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] != 0]
    in_va = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] == 0]

    ext_post_repair = {}
    for aname in ("v9_sio_do_full", "v9_sio_do_no_curated", "v9_sio_do_shuffled"):
        prior = pa_priors[aname]
        best_lr, best_ep, best_ib = 0.003, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _, _, _ = _train_pa_fold(prior, in_tr, in_va, lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True)
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        z_acc = np.zeros((len(ext_gids), len(pa_drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, _, rv, st = _train_pa_fold(prior, tr_samples, None, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            z_acc += predict_fp64(st, prior, rv, ext_samples)
        z_acc /= 3.0
        ext_post_repair[f"{aname}_r8_repaired"] = {
            d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_acc[i, di])))))) for i, g in enumerate(ext_gids)}
            for di, d in enumerate(pa_drugs)
        }
        print(f"  [R8 PA-ext post-repair] {aname}_r8_repaired lr={best_lr} ep={best_ep}", flush=True)

    # 3. Fixed-weight 50-isolate swaps
    pa_swaps = _run_pa_50_interchange(pa_priors["v9_sio_do_full"], pa_priors["v9_sio_do_no_curated"], pa_pack, pa_drug_iris, pa_drugs, device)
    print("[R8 PA swaps] v9_sio_do_full:", json.dumps(pa_swaps["v9_sio_do_full"], indent=2), flush=True)

    out_aux = out_dir / "pa_ext_and_swaps.json.gz"
    with gzip.open(out_aux, "wt", encoding="utf-8") as f:
        json.dump({
            "zeroshot_pa_probs": zs_pa_probs,
            "external_post_repair": ext_post_repair,
            "pa_50_interchange": pa_swaps,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }, f)
    print(f"PA EXT+SWAPS COMPLETE in {time.monotonic()-t0:.1f}s -> {out_aux}", flush=True)


def run_pa_missing_cv_and_pack(out_dir: Path):
    """Run any missing PA CV arms (if any) and pack r8_pa_repaired_results.json.gz."""
    t0 = time.monotonic()
    priors_path = out_dir / "pa_r8_priors.pt"
    pa_priors = torch.load(priors_path, weights_only=False)["priors"]
    pa_slim_path = CK / "v9_sio_do/pa/pa_v9_slim.json"
    cv_arms = list(pa_priors.keys())
    missing = [a for a in cv_arms if not (out_dir / f"oof_{a}.json").exists()]
    if missing:
        print(f"[R8 PA-missing] Running {len(missing)} missing PA CV arms: {missing}", flush=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(6, len(missing))) as pool:
            pool.map(_worker_pa_v9, [(a, str(pa_slim_path), str(priors_path), str(out_dir), i) for i, a in enumerate(missing)])
    aux = json.loads(gzip.open(out_dir / "pa_ext_and_swaps.json.gz", "rt").read())
    bundle = {
        "schema": "causamr-r8-pa-repaired-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "cv_arms": {a: json.loads((out_dir / f"oof_{a}.json").read_text())["probs"] for a in cv_arms},
        "zeroshot_pa_probs": aux["zeroshot_pa_probs"],
        "external_post_repair": aux["external_post_repair"],
        "pa_50_interchange": aux["pa_50_interchange"],
    }
    out_gz = CK / "ismb2027/audit/r8_pa_repaired_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"ALL R8 REPAIRED PA PACKED -> {out_gz}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tb", "pa", "tb-stress", "tb-cv-extra", "tb-pack", "pa-ext-swaps", "pa-pack", "pa-swaps-only"], required=True)
    ap.add_argument("--owl-dir", type=Path, default=CK / "sio_owl_v9_r8")
    args = ap.parse_args()
    if args.mode == "tb":
        run_tb(args.owl_dir, CK / "ismb2027/audit/r8_repaired_tb")
    elif args.mode == "tb-stress":
        run_tb_stress(CK / "ismb2027/audit/r8_repaired_tb")
    elif args.mode == "tb-cv-extra":
        run_tb_cv_extra(CK / "ismb2027/audit/r8_repaired_tb")
    elif args.mode == "tb-pack":
        pack_tb(CK / "ismb2027/audit/r8_repaired_tb")
    elif args.mode == "pa-ext-swaps":
        run_pa_ext_and_swaps(CK / "ismb2027/audit/r8_repaired_pa")
    elif args.mode == "pa-pack":
        run_pa_missing_cv_and_pack(CK / "ismb2027/audit/r8_repaired_pa")
    elif args.mode == "pa-swaps-only":
        run_pa_swaps_only(CK / "ismb2027/audit/r8_repaired_pa")
    else:
        run_pa(args.owl_dir, CK / "ismb2027/audit/r8_repaired_pa")


if __name__ == "__main__":
    main()

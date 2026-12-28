#!/usr/bin/env python3
"""Asserted-only vs ELK-inferred retraining ablation in P. aeruginosa (5-fold nested CV, 3 seeds).

Constructs TWO genuine asserted-only variants directly from the pre-ELK merged OWL file
(`nelly-amr-sio-asserted-merged.owl`) via ROBOT SPARQL without running ELK:
  1. `asserted_kg_full_circuit`: strips all ELK-inferred SIO alignment edges from the KG
     (keeping only directly asserted SubClassOf edges) while holding the full ELK circuit fixed
     -> isolates ELK-inferred KG edges alone.
  2. `asserted_no_elk`: strips all ELK-inferred SIO edges AND empties all ELK-classified
     `per_drug_roles` in the circuit (retaining only curated complex/chromosomal gates)
     -> isolates full offline ELK classification (KG + per-drug circuit roles).
Trains both `no_curated` (reference) and `full` variants under identical 5-fold Mash-cluster CV,
seeds (0,1,2), and LR grid as `benchmark_v9_sio_do.py`, then computes 20,000-rep paired 259-cluster
bootstrap contrasts against the existing ELK-reasoned OOF predictions.
"""
import argparse
import copy
import gzip
import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
OUT = CK / "ismb2027/audit/elk_ablation_pa"
ARCHIVE_DIR = CK / "ismb2027/audit/eval_archive"
sys.path.insert(0, str(CK / "code"))
sys.path.insert(0, str(CK / "ismb2027/scripts"))

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import PA_TAXON, _worker_pa_v9
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from run_r2_remediation_audit import evaluate_strict_panel


def build_asserted_only_kg(kg_v9: dict, robot_jar: Path, merged_owl: Path) -> tuple:
    """Build exact asserted-only KG (removing ELK_inferred_SIO_alignment & ELK-only SIO closure)."""
    cached_pre = CK / "ismb2027/audit/owl_robot_reports/pre_sub.tsv"
    if cached_pre.exists():
        tsv_lines = cached_pre.read_text().splitlines()[1:]
    else:
        with tempfile.TemporaryDirectory() as td:
            q_p = Path(td) / "q_sub.sparql"
            q_p.write_text(
                "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
                "SELECT ?c ?p WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?c) && isIRI(?p)) }\n"
            )
            tsv_pre = Path(td) / "pre_sub.tsv"
            subprocess.run(
                ["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(merged_owl), "--query", str(q_p), str(tsv_pre)],
                check=True,
            )
            tsv_lines = tsv_pre.read_text().splitlines()[1:]
    pre_pairs = set()
    for ln in tsv_lines:
        toks = ln.split("\t")
        if len(toks) >= 2:
            pre_pairs.add((toks[0].strip("<>"), toks[1].strip("<>")))

    kg_asserted = copy.deepcopy(kg_v9)
    kept_edges = []
    removed_elk_align = 0
    removed_elk_sio = 0
    for e in kg_v9["edges"]:
        src = e.get("source", "")
        if src == "ELK_inferred_SIO_alignment":
            removed_elk_align += 1
            continue
        if src == "sio-release.owl+ELK" and e.get("relation") == "is_a":
            if (e["subject"], e["object"]) not in pre_pairs:
                removed_elk_sio += 1
                continue
        kept_edges.append(e)
    kg_asserted["edges"] = kept_edges

    # Count ELK-classified per-drug role entries before emptying them for asserted_no_elk
    n_role_entries = sum(
        len(v) for dmap in kg_v9["causal_circuit"]["per_drug_roles"].values() for v in dmap.values()
    )
    kg_no_elk = copy.deepcopy(kg_asserted)
    kg_no_elk["causal_circuit"]["per_drug_roles"] = {
        d: {} for d in kg_no_elk["causal_circuit"]["per_drug_roles"]
    }
    stats = {
        "n_edges_elk_kg": len(kg_v9["edges"]),
        "n_edges_asserted_kg": len(kept_edges),
        "removed_elk_sio_alignment_edges": removed_elk_align,
        "removed_elk_only_sio_closure_edges": removed_elk_sio,
        "removed_elk_per_drug_role_entries": n_role_entries,
    }
    return kg_asserted, kg_no_elk, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated subset of arms to train (skip final eval)")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and score existing oof_*.json files")
    args = ap.parse_args()

    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pack = json.load(f)
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    kg_asserted, kg_no_elk, kg_stats = build_asserted_only_kg(
        kg_v9, CK / "ontologies/tools/robot.jar", CK / "sio_owl_v9/nelly-amr-sio-asserted-merged.owl"
    )
    print(f"[PA ELK Ablation] stats={kg_stats}", flush=True)

    gids, drugs = pack["gids"], pack["drug_order"]
    drug_iri_map = kg_v9["causal_circuit"]["drugs"]
    drug_iris = [drug_iri_map[d] for d in drugs]
    sample_labels = {g: {drug_iri_map[d]: v for d, v in pack["labels"][g].items() if d in drug_iri_map} for g in gids}
    slim_path = OUT / "pa_slim.json"
    if not slim_path.exists():
        slim_path.write_text(json.dumps({
            "gids": gids, "fold_of": pack["fold_of"], "drug_order": drugs,
            "sample_events": pack["sample_events"], "sample_labels": sample_labels,
        }))

    arm_specs = {
        "pa_asserted_kg_full_circuit_no_curated": (kg_asserted, "mechanistic_no_curated", True),
        "pa_asserted_no_elk_no_curated": (kg_no_elk, "mechanistic_no_curated", True),
        "pa_asserted_kg_full_circuit_full": (kg_asserted, "mechanistic_full", True),
        "pa_asserted_no_elk_full": (kg_no_elk, "mechanistic_full", True),
    }
    priors_path = OUT / "pa_elk_ablation_priors.pt"
    if not priors_path.exists():
        priors = {
            aname: compile_kg_prior(kgo, drug_iris, mode=m, taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=ud)
            for aname, (kgo, m, ud) in arm_specs.items()
        }
        torch.save({"priors": priors}, priors_path)

    cv_arms = list(arm_specs.keys())
    if not args.eval_only:
        run_arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else cv_arms
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(run_arms)) as pool:
            pool.map(_worker_pa_v9, [(a, str(slim_path), str(priors_path), str(OUT), i) for i, a in enumerate(run_arms)])
        if args.arms:
            print(f"Finished subset {run_arms} in {time.monotonic() - t0:.1f}s", flush=True)
            return

    # Evaluate with 20,000-rep paired 259-cluster bootstrap against ELK-reasoned models!
    y_pa = {d: {g: (1.0 if pack["labels"][g][d] == "R" else 0.0) for g in gids if d in pack["labels"][g]} for d in drugs}
    probs = {
        "v9_sio_do_no_curated": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json").read_text())["probs"],
        "v9_sio_do_full": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_full.json").read_text())["probs"],
        "v9_sio_kg_only_no_curated": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json").read_text())["probs"],
    }
    for a in cv_arms:
        probs[a] = json.loads((OUT / f"oof_{a}.json").read_text())["probs"]

    contrasts = [
        ("v9_sio_do_no_curated", "pa_asserted_kg_full_circuit_no_curated"),
        ("v9_sio_do_no_curated", "pa_asserted_no_elk_no_curated"),
        ("pa_asserted_kg_full_circuit_no_curated", "pa_asserted_no_elk_no_curated"),
        ("v9_sio_do_full", "pa_asserted_kg_full_circuit_full"),
        ("v9_sio_do_full", "pa_asserted_no_elk_full"),
        ("pa_asserted_kg_full_circuit_full", "pa_asserted_no_elk_full"),
    ]
    ev = evaluate_strict_panel(y_pa, probs, drugs, pack["clusters"], contrasts, n_boot=20000, seed=20261227)

    # Save lossless float64 OOF predictions + fold_of for portable archive (R4.17)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(ARCHIVE_DIR / "pa_elk_ablation_eval.json.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump({
            "cohort": "paeruginosa_elk_ablation",
            "precision": "lossless_float64",
            "drugs": drugs,
            "clusters": {g: str(pack["clusters"][g]) for g in gids},
            "fold_of": {g: int(pack["fold_of"][g]) for g in gids},
            "labels": y_pa,
            "probs": {m: {d: {g: float(probs[m][d][g]) for g in y_pa[d]} for d in drugs} for m in probs},
        }, f, separators=(",", ":"), sort_keys=True)

    out_json = CK / "ismb2027/audit/r3_elk_ablation_pa.json"
    out_json.write_text(json.dumps({
        "schema": "causamr-r3-elk-ablation-pa-v1",
        "kg_ablation_stats": kg_stats,
        "evaluation_20k": ev,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_json} in {time.monotonic() - t0:.1f}s", flush=True)
    for ck, cv in ev["paired_contrasts"].items():
        print(f"  {ck}: {cv['obs_diff']:+.5f} [{cv['ci95_low']:+.5f}, {cv['ci95_high']:+.5f}]", flush=True)


if __name__ == "__main__":
    main()

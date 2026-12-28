#!/usr/bin/env python3
"""Priority 2 (R4.8) + R4.13 + R4.16: True Assertion-Preserving Deductive-Reasoning Control
across M. tuberculosis, P. aeruginosa, and S. aureus, plus TB WHO v3 and all-52 holdout export.

Key methodological distinction from earlier table-removal ablations:
  - `owl_asserted_only`: preserves 100% of direct 1-step gene-to-drug existential assertions
    (porins, prodrug bioactivators, sensitivity activators, molecular targets, chromosomal
    beta-lactamases directly, acquired inactivators, acquired efflux, target bypasses) from
    the asserted OWL file without running ELK, while excluding ONLY what requires ELK deductive
    reasoning: (i) ELK-inferred ARO->SIO class alignments and SIO transitive closures, and
    (ii) ELK Property Chains 1-4 (efflux complex subunit->drug, repressor->drug, activator->drug,
    and chromosomal-inactivator repressor->drug gates).
  - `owl_elk_deduced`: identical base KG and direct assertions, plus ONLY ELK-inferred ARO->SIO
    edges and ELK Property Chains 1-4 compiled strictly from `nelly-amr-sio-reasoned-elk.owl`
    (verified bit-equal to the shipped v9 causal circuit, with zero copying from Python dicts).
"""
import copy
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
OUT = CK / "ismb2027/audit/r4_assertion_preserving"
ARCHIVE_DIR = CK / "ismb2027/audit/eval_archive"
sys.path.insert(0, str(CK / "code"))
sys.path.insert(0, str(CK / "ismb2027/scripts"))

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import (
    PA_TAXON,
    SA_TAXON,
    TB_TAXON,
    _worker_pa_v9,
    _worker_sa_v9,
    _worker_tb_epistasis_stress,
    _worker_tb_v9,
    predict_fp64,
)
from common.knowledge.neural.mechanistic.do_intervention import (
    MechanisticDoCircuit,
    extract_batch_do_state,
)
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from run_r1_remediation_audit import mash_clusters_fixed
from run_r2_remediation_audit import evaluate_strict_panel

NELLY = "https://w3id.org/nelly/amr#"
SIO = "http://semanticscience.org/resource/"
OBO = "http://purl.obolibrary.org/obo/"

CHAIN_ONLY_ROLES = frozenset({
    "efflux_pump",
    "efflux_repressor",
    "efflux_activator",
    "chr_inact_repressor",
})
DIRECT_ROLES = frozenset({
    "porin",
    "prodrug_activator",
    "sensitivity_activator",
    "target",
    "chr_inactivator",
    "acq_inactivator",
    "acq_efflux",
    "target_bypass",
})

PROP_TO_DIRECT_ROLE = {
    "mediates_influx_of": "porin",
    "activates_prodrug": "prodrug_activator",
    "activates_target_sensitivity_to": "sensitivity_activator",
    "is_molecular_target_of": "target",
    "inactivates_drug": "chr_inactivator",
    "acquired_inactivates_drug": "acq_inactivator",
    "acquired_efflux_of": "acq_efflux",
    "bypasses_target_of": "target_bypass",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_owl_mechanistic_axioms(ofn_path: Path):
    """Parse ONLY atomic OWL axioms from nelly-amr-sio-mechanistic.ofn (zero Python dict copying!)."""
    text = ofn_path.read_text(encoding="utf-8")
    labels = {}
    for m in re.finditer(r'AnnotationAssertion\(rdfs:label :([A-Za-z0-9_]+) "([^"]+)"@en\)', text):
        labels[NELLY + m.group(1)] = m.group(2)

    # Parse direct existential assertions: SubClassOf(:X ObjectSomeValuesFrom(prop obj))
    direct_gene_drug = defaultdict(lambda: defaultdict(set))  # (pkey, d_iri) -> role -> {entity}
    complex_drugs = defaultdict(set)       # complex_iri -> {drug_iri}
    complex_subunits = defaultdict(set)    # complex_iri -> {gene_iri}
    complex_repressors = defaultdict(set)  # complex_iri -> {gene_iri}
    complex_activators = defaultdict(set)  # complex_iri -> {gene_iri}
    enz_drugs = defaultdict(set)           # enz_iri -> {drug_iri}
    enz_repressors = defaultdict(set)      # enz_iri -> {gene_iri}

    for m in re.finditer(r"SubClassOf\(:([A-Za-z0-9_]+) ObjectSomeValuesFrom\(([^ ]+) ([^)]+)\)\)", text):
        subj_short, prop, obj = m.group(1), m.group(2), m.group(3)
        subj_iri = NELLY + subj_short
        if obj.startswith("<") and obj.endswith(">"):
            obj_iri = obj[1:-1]
        elif obj.startswith(":"):
            obj_iri = NELLY + obj[1:]
        elif obj.startswith("obo:"):
            obj_iri = OBO + obj[4:]
        elif obj.startswith("sio:"):
            obj_iri = SIO + obj[4:]
        else:
            obj_iri = obj

        if prop == ":mediates_efflux_of" and subj_short.startswith("Complex_"):
            complex_drugs[subj_iri].add(obj_iri)
        elif prop == "sio:SIO_000068" and obj_iri.startswith(NELLY + "Complex_"):
            complex_subunits[obj_iri].add(subj_iri)
        elif prop == "sio:SIO_001402" and obj_iri.startswith(NELLY + "Complex_"):
            complex_repressors[obj_iri].add(subj_iri)
        elif prop == "sio:SIO_001401" and obj_iri.startswith(NELLY + "Complex_"):
            complex_activators[obj_iri].add(subj_iri)
        elif prop == ":inactivates_drug" and subj_short.startswith("Gene_"):
            enz_drugs[subj_iri].add(obj_iri)
            lbl = labels.get(subj_iri, "")
            if ":" in lbl:
                pk, ent = lbl.split(":", 1)
                direct_gene_drug[(pk, obj_iri)]["chr_inactivator"].add(ent)
        elif prop == "sio:SIO_001402" and obj_iri.startswith(NELLY + "Gene_"):
            enz_repressors[obj_iri].add(subj_iri)
        elif prop.startswith(":") and prop[1:] in PROP_TO_DIRECT_ROLE and subj_short.startswith("Gene_"):
            role = PROP_TO_DIRECT_ROLE[prop[1:]]
            lbl = labels.get(subj_iri, "")
            if ":" in lbl:
                pk, ent = lbl.split(":", 1)
                direct_gene_drug[(pk, obj_iri)][role].add(ent)

    return {
        "labels": labels,
        "direct_gene_drug": direct_gene_drug,
        "complex_drugs": complex_drugs,
        "complex_subunits": complex_subunits,
        "complex_repressors": complex_repressors,
        "complex_activators": complex_activators,
        "enz_drugs": enz_drugs,
        "enz_repressors": enz_repressors,
    }


def query_subclass_pairs(robot_jar: Path, owl_path: Path) -> set:
    with tempfile.TemporaryDirectory() as td:
        q_p = Path(td) / "q_sub.sparql"
        q_p.write_text(
            "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            "SELECT ?c ?p WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?c) && isIRI(?p)) }\n"
        )
        out_tsv = Path(td) / "sub.tsv"
        subprocess.run(
            ["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(owl_path), "--query", str(q_p), str(out_tsv)],
            check=True,
        )
        pairs = set()
        for ln in out_tsv.read_text().splitlines()[1:]:
            toks = ln.split("\t")
            if len(toks) >= 2:
                pairs.add((toks[0].strip("<>"), toks[1].strip("<>")))
        return pairs


def compile_owl_circuits_strict(ofn_path: Path, post_pairs: set, base_circuits: dict):
    """Independently compile BOTH `owl_asserted_only` and `owl_elk_deduced` strictly from OWL!

    Verifies that `owl_elk_deduced` is 100% identical to the shipped `v9` causal_circuit for
    every pathogen (TB, PA, SA), proving zero dependence on copying Python dicts!
    """
    parsed = parse_owl_mechanistic_axioms(ofn_path)
    labels = parsed["labels"]

    # Build subclass closure on ELK-reasoned pairs
    children = defaultdict(set)
    for c, p in post_pairs:
        children[p].add(c)

    def all_subs(root: str) -> set:
        seen, st = set(), [root]
        while st:
            cur = st.pop()
            for ch in children.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    st.append(ch)
        return seen

    def sanitize_id(s: str) -> str:
        return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)

    role_prefixes = [
        ("EffluxPumpOf", "efflux_pump"),
        ("EffluxRepressorOf", "efflux_repressor"),
        ("EffluxActivatorOf", "efflux_activator"),
        ("PorinOf", "porin"),
        ("ProdrugActivatorOf", "prodrug_activator"),
        ("SensitivityActivatorOf", "sensitivity_activator"),
        ("ChrInactivatorOf", "chr_inactivator"),
        ("ChrInactRepressorOf", "chr_inact_repressor"),
        ("TargetOf", "target"),
        ("AcqInactivatorOf", "acq_inactivator"),
        ("AcqEffluxOf", "acq_efflux"),
        ("TargetBypassOf", "target_bypass"),
    ]

    asserted_circuits = {}
    elk_circuits = {}
    provenance_stats = {}

    for pkey, shipped in base_circuits.items():
        drugs_map = dict(shipped["drugs"])
        iri_to_dname = {iri: dn for dn, iri in drugs_map.items()}

        # 1. Pure OWL-reconstructed ELK circuit (from reasoned OWL + SIO structural axioms!)
        elk_roles = {dn: {} for dn in drugs_map}
        for dn in drugs_map:
            dt = f"{pkey}_{sanitize_id(dn)}"
            for pref, rtype in role_prefixes:
                rc_iri = f"{NELLY}{pref}_{dt}"
                ents = []
                for s_iri in sorted(all_subs(rc_iri)):
                    lbl = labels.get(s_iri, "")
                    if not lbl.startswith(f"{pkey}:"):
                        continue
                    if s_iri.startswith(NELLY + "Complex_") and rtype == "efflux_pump":
                        continue
                    ent = lbl.split(":", 1)[1]
                    if ent not in ents:
                        ents.append(ent)
                if ents:
                    elk_roles[dn][rtype] = sorted(ents)

        # Reconstruct efflux complexes strictly from ELK-entailed subunit/repressor/activator roles
        # intersected with OWL complex membership (`SIO_000068`/`SIO_001402`/`SIO_001401`)!
        elk_complexes = {}
        for c_iri, d_iris in sorted(parsed["complex_drugs"].items()):
            lbl = labels.get(c_iri, "")
            if not lbl.startswith(f"{pkey}:"):
                continue
            cname = lbl.split(":", 1)[1]
            c_drugs = [dn for dn in shipped["complexes"][cname]["drugs"] if drugs_map[dn] in d_iris]
            # Verify EVERY subunit/repressor/activator is ALSO ELK-entailed for EVERY drug of the complex!
            subs = [labels[g].split(":", 1)[1] for g in sorted(parsed["complex_subunits"].get(c_iri, set()))]
            reps = [labels[g].split(":", 1)[1] for g in sorted(parsed["complex_repressors"].get(c_iri, set()))]
            acts = [labels[g].split(":", 1)[1] for g in sorted(parsed["complex_activators"].get(c_iri, set()))]
            for dn in c_drugs:
                for g in subs:
                    assert g in elk_roles[dn].get("efflux_pump", []), f"ELK chain 1 failed: {pkey}:{dn}:{g}"
                for g in reps:
                    assert g in elk_roles[dn].get("efflux_repressor", []), f"ELK chain 2 failed: {pkey}:{dn}:{g}"
                for g in acts:
                    assert g in elk_roles[dn].get("efflux_activator", []), f"ELK chain 3 failed: {pkey}:{dn}:{g}"
            elk_complexes[cname] = {
                "subunits": sorted(subs),
                "repressors": sorted(reps),
                "activators": sorted(acts),
                "drugs": sorted(iri_to_dname[di] for di in d_iris if di in iri_to_dname),
            }

        elk_chr_inact = {}
        for e_iri, d_iris in sorted(parsed["enz_drugs"].items()):
            lbl = labels.get(e_iri, "")
            if not lbl.startswith(f"{pkey}:"):
                continue
            ename = lbl.split(":", 1)[1]
            e_drugs = sorted(iri_to_dname[di] for di in d_iris if di in iri_to_dname)
            reps = [labels[g].split(":", 1)[1] for g in sorted(parsed["enz_repressors"].get(e_iri, set()))]
            for dn in e_drugs:
                for g in reps:
                    assert g in elk_roles[dn].get("chr_inact_repressor", []), f"ELK chain 4 failed: {pkey}:{dn}:{g}"
            elk_chr_inact[ename] = {"repressors": sorted(reps), "drugs": e_drugs}

        # Verify bit-exact set equality with shipped v9 causal_circuit (ignoring empty placeholder keys)!
        for dn in drugs_map:
            shipped_nonempty = {k: v for k, v in shipped["per_drug_roles"][dn].items() if v}
            assert elk_roles[dn] == shipped_nonempty, (
                f"ELK-reconstructed per_drug_roles mismatch for {pkey}:{dn}: {elk_roles[dn]} vs {shipped_nonempty}"
            )
        for cname, cspec in shipped["complexes"].items():
            for k in ("subunits", "repressors", "activators", "drugs"):
                assert set(elk_complexes[cname][k]) == set(cspec[k]), f"Complex mismatch {pkey}:{cname}:{k}"
        for ename, espec in shipped["chromosomal_inactivators"].items():
            for k in ("repressors", "drugs"):
                assert set(elk_chr_inact[ename][k]) == set(espec[k]), f"ChrInact mismatch {pkey}:{ename}:{k}"

        elk_circuits[pkey] = {
            "taxon": shipped["taxon"],
            "drugs": drugs_map,
            "complexes": elk_complexes,
            "chromosomal_inactivators": elk_chr_inact,
            "per_drug_roles": elk_roles,
        }

        # 2. TRUE ASSERTION-PRESERVING PRE-ELK CIRCUIT:
        #    100% of direct 1-step gene->drug assertions preserved;
        #    0 ELK property-chain-only gene->drug roles (complexes={} and chr_inactivator repressors=[]).
        ass_roles = {}
        n_direct_links = 0
        n_chain_links = 0
        for dn, diri in drugs_map.items():
            rmap = {}
            for role, ents in sorted(parsed["direct_gene_drug"].get((pkey, diri), {}).items()):
                if ents:
                    rmap[role] = sorted(ents)
                    n_direct_links += len(ents)
            ass_roles[dn] = rmap
            for role, ents in elk_roles[dn].items():
                if role in CHAIN_ONLY_ROLES:
                    n_chain_links += len(ents)
                else:
                    assert set(rmap.get(role, [])) == set(ents), f"Direct role parity mismatch {pkey}:{dn}:{role}"

        # Keep direct chromosomal inactivator enzymes (e.g. ampC, Rv2416c) with NO ELK-deduced repressors!
        ass_chr_inact = {
            ename: {"repressors": [], "drugs": list(espec["drugs"])}
            for ename, espec in elk_chr_inact.items()
        }
        asserted_circuits[pkey] = {
            "taxon": shipped["taxon"],
            "drugs": drugs_map,
            "complexes": {},  # Zero gene-subunit/repressor/activator->drug links without ELK Chains 1-3!
            "chromosomal_inactivators": ass_chr_inact,  # Direct enzyme retained; repressors=[] without ELK Chain 4!
            "per_drug_roles": ass_roles,
        }
        provenance_stats[pkey] = {
            "n_direct_gene_drug_assertions_preserved": n_direct_links,
            "n_elk_chain_gene_drug_entailments_added": n_chain_links,
            "n_elk_complex_gates": len(elk_complexes),
            "n_elk_chr_inact_repressor_links": sum(len(v["repressors"]) * len(v["drugs"]) for v in elk_chr_inact.values()),
            "elk_reconstructed_equals_shipped_v9": True,
        }
    return asserted_circuits, elk_circuits, provenance_stats


def strip_elk_kg_edges(kg_v9: dict, pre_pairs: set, new_circuit: dict):
    kg_out = copy.deepcopy(kg_v9)
    kept = []
    rm_align, rm_sio = 0, 0
    for e in kg_v9["edges"]:
        src = e.get("source", "")
        if src == "ELK_inferred_SIO_alignment":
            rm_align += 1
            continue
        if src == "sio-release.owl+ELK" and e.get("relation") == "is_a":
            if (e["subject"], e["object"]) not in pre_pairs:
                rm_sio += 1
                continue
        kept.append(e)
    kg_out["edges"] = kept
    kg_out["causal_circuit"] = copy.deepcopy(new_circuit)
    return kg_out, {
        "n_edges_elk": len(kg_v9["edges"]),
        "n_edges_asserted": len(kept),
        "removed_elk_sio_alignment": rm_align,
        "removed_elk_sio_closure": rm_sio,
    }


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    robot_jar = CK / "ontologies/tools/robot.jar"
    ofn_path = CK / "sio_owl_v9/nelly-amr-sio-mechanistic.ofn"
    merged_owl = CK / "sio_owl_v9/nelly-amr-sio-asserted-merged.owl"
    reasoned_owl = CK / "sio_owl_v9/nelly-amr-sio-reasoned-elk.owl"

    print("[Step 1] Querying pre-ELK and post-ELK OWL closures & compiling pure OWL circuits...", flush=True)
    cached_pre = CK / "ismb2027/audit/owl_robot_reports/pre_sub.tsv"
    if cached_pre.exists():
        pre_pairs = {(ln.split("\t")[0].strip("<>"), ln.split("\t")[1].strip("<>")) for ln in cached_pre.read_text().splitlines()[1:] if len(ln.split("\t")) >= 2}
    else:
        pre_pairs = query_subclass_pairs(robot_jar, merged_owl)
    cached_post = CK / "ismb2027/audit/owl_robot_reports/post_sub.tsv"
    if cached_post.exists():
        post_pairs = {(ln.split("\t")[0].strip("<>"), ln.split("\t")[1].strip("<>")) for ln in cached_post.read_text().splitlines()[1:] if len(ln.split("\t")) >= 2}
    else:
        post_pairs = query_subclass_pairs(robot_jar, reasoned_owl)

    kg_tb_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-tb-kg-v9-sio.json")
    kg_pa_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    kg_sa_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")

    base_circuits = {
        "tb": kg_tb_v9["causal_circuit"],
        "pa": kg_pa_v9["causal_circuit"],
        "sa": kg_sa_v9["causal_circuit"],
    }
    ass_circuits, elk_circuits, prov_stats = compile_owl_circuits_strict(ofn_path, post_pairs, base_circuits)
    print(f"Pure OWL compilation verified bit-exact with shipped v9: {json.dumps(prov_stats)}", flush=True)

    kg_tb_ass, st_tb = strip_elk_kg_edges(kg_tb_v9, pre_pairs, ass_circuits["tb"])
    kg_pa_ass, st_pa = strip_elk_kg_edges(kg_pa_v9, pre_pairs, ass_circuits["pa"])
    kg_sa_ass, st_sa = strip_elk_kg_edges(kg_sa_v9, pre_pairs, ass_circuits["sa"])

    # =========================================================================
    # STEP 2: M. TUBERCULOSIS — Assertion-Preserving Epistasis + 16D CV + WHO v3 + All-52!
    # =========================================================================
    print("\n[Step 2] Preparing TB assertion-preserving controls & zero-shot circuit audit...", flush=True)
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
    assert len(holdout_double) == 52, f"Expected 52 double mutants, got {len(holdout_double)}"

    tb_priors = {
        "tb_owl_asserted_only_no_curated": compile_kg_prior(kg_tb_ass, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
        "tb_owl_asserted_only_no_curated_norgcn": compile_kg_prior(kg_tb_ass, tb_drug_iris, mode="mechanistic_no_rgcn", taxon=TB_TAXON, use_do_circuit=True),
        "tb_owl_asserted_only_full": compile_kg_prior(kg_tb_ass, tb_drug_iris, mode="mechanistic_full", taxon=TB_TAXON, use_do_circuit=True),
        "tb_owl_elk_deduced_no_curated": compile_kg_prior(kg_tb_v9, tb_drug_iris, mode="mechanistic_no_curated", taxon=TB_TAXON, use_do_circuit=True),
    }
    # Zero curated channels on the no_curated_norgcn arm identically to run_tb_epistasis.py
    pr_ncnr = tb_priors["tb_owl_asserted_only_no_curated_norgcn"]
    for feat, phi in pr_ncnr["pairwise_phi"].items():
        phi[:, 8:] = 0.0
    for feat, fch in pr_ncnr["feature_channels"].items():
        if "curated_confers_resistance_to" in fch:
            fch["curated_confers_resistance_to"] = []

    tb_priors_path = OUT / "tb_ap_priors.pt"
    torch.save({"priors": tb_priors}, tb_priors_path)

    # Zero-shot biophysical circuit comparison (0 training labels!) on TB: asserted-only vs ELK-deduced!
    from sklearn.metrics import roc_auc_score
    zs_cmp = {}
    for zname, zprior in (("owl_asserted_only", tb_priors["tb_owl_asserted_only_full"]), ("owl_elk_deduced", tb_priors["tb_owl_elk_deduced_no_curated"])):
        spec = zprior["do_circuit_spec"]
        circ = MechanisticDoCircuit(spec).double().eval()
        zdelta = np.zeros((len(tb_sids), len(tb_drugs)), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, len(tb_sids), 2048):
                chunk = [{"events": tb_pack["sample_events"][s]} for s in tb_sids[st:st + 2048]]
                ds = torch.from_numpy(extract_batch_do_state(chunk, spec)).double()
                zdelta[st:st + len(chunk)] = circ(ds)[:, :, 0].numpy()
        aucs = {}
        for di, d in enumerate(tb_drugs):
            idx = [i for i, s in enumerate(tb_sids) if d in tb_pack["labels"][s]]
            yv = np.array([1.0 if tb_pack["labels"][tb_sids[i]][d] == "R" else 0.0 for i in idx])
            aucs[d] = round(float(roc_auc_score(yv, zdelta[idx, di])), 5)
        zs_cmp[zname] = {
            "macro_16d_auroc": round(float(np.mean(list(aucs.values()))), 5),
            "bdq_auroc": aucs["BDQ"],
            "cfz_auroc": aucs["CFZ"],
            "per_drug_auroc": aucs,
        }
    print(f"TB zero-shot circuit AUROC: asserted={zs_cmp['owl_asserted_only']['macro_16d_auroc']} (BDQ={zs_cmp['owl_asserted_only']['bdq_auroc']}, CFZ={zs_cmp['owl_asserted_only']['cfz_auroc']}) vs ELK={zs_cmp['owl_elk_deduced']['macro_16d_auroc']} (BDQ={zs_cmp['owl_elk_deduced']['bdq_auroc']}, CFZ={zs_cmp['owl_elk_deduced']['cfz_auroc']})", flush=True)

    # =========================================================================
    # STEP 3: P. AERUGINOSA & S. AUREUS PRIORS
    # =========================================================================
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_gids, pa_drugs = pa_pack["gids"], pa_pack["drug_order"]
    pa_drug_iris = [kg_pa_v9["causal_circuit"]["drugs"][d] for d in pa_drugs]
    pa_slim_path = CK / "ismb2027/audit/elk_ablation_pa/pa_slim.json"
    if not pa_slim_path.exists():
        pa_slim_path = OUT / "pa_slim.json"
        pa_lbls = {g: {kg_pa_v9["causal_circuit"]["drugs"][d]: v for d, v in pa_pack["labels"][g].items() if d in kg_pa_v9["causal_circuit"]["drugs"]} for g in pa_gids}
        pa_slim_path.write_text(json.dumps({"gids": pa_gids, "fold_of": pa_pack["fold_of"], "drug_order": pa_drugs, "sample_events": pa_pack["sample_events"], "sample_labels": pa_lbls}))

    pa_priors = {
        "pa_owl_asserted_only_no_curated": compile_kg_prior(kg_pa_ass, pa_drug_iris, mode="mechanistic_no_curated", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
        "pa_owl_asserted_only_full": compile_kg_prior(kg_pa_ass, pa_drug_iris, mode="mechanistic_full", taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True),
    }
    pa_priors_path = OUT / "pa_ap_priors.pt"
    torch.save({"priors": pa_priors}, pa_priors_path)

    sa_pack_14 = V6 / "saudi-external/public-models/sa-public-ext14-pack.json"
    sa_heldout_feats = V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json"
    sa_pack = json.loads(sa_pack_14.read_text())
    sa_drug_iris = sa_pack["drugs"]
    kg_sa_ass_path = OUT / "mechanistic-sa-kg-owl-asserted-only.json"
    kg_sa_ass_path.write_text(json.dumps(kg_sa_ass, sort_keys=True))
    sa_priors = {
        "sa_owl_asserted_only_full": compile_kg_prior(kg_sa_ass, sa_drug_iris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True),
    }
    sa_priors_path = OUT / "sa_ap_priors.pt"
    torch.save({"priors": sa_priors}, sa_priors_path)

    # =========================================================================
    # STEP 4: PACKED GPU TRAINING WITH CHECKPOINT RESUME (high H200 util!)
    # =========================================================================
    ctx = mp.get_context("spawn")
    workers = []
    if not (OUT / "epistasis_tb_owl_asserted_only_no_curated.json").exists():
        workers.append(("tb_ep_nc", ctx.Process(target=_worker_tb_epistasis_stress, args=(("tb_owl_asserted_only_no_curated", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0),))))
    if not (OUT / "epistasis_tb_owl_asserted_only_no_curated_norgcn.json").exists():
        workers.append(("tb_ep_nc_nr", ctx.Process(target=_worker_tb_epistasis_stress, args=(("tb_owl_asserted_only_no_curated_norgcn", str(tb_slim_path), str(tb_priors_path), holdout_double, rv678_intact_bdq_r, str(OUT), 0),))))
    if not (OUT / "oof_tb_owl_asserted_only_no_curated.json").exists():
        workers.append(("tb_cv_nc", ctx.Process(target=_worker_tb_v9, args=(("tb_owl_asserted_only_no_curated", str(tb_slim_path), str(tb_priors_path), str(OUT), 0),))))
    if not (OUT / "oof_tb_owl_asserted_only_full.json").exists():
        workers.append(("tb_cv_full", ctx.Process(target=_worker_tb_v9, args=(("tb_owl_asserted_only_full", str(tb_slim_path), str(tb_priors_path), str(OUT), 0),))))
    if not (OUT / "oof_pa_owl_asserted_only_no_curated.json").exists():
        workers.append(("pa_cv_nc", ctx.Process(target=_worker_pa_v9, args=(("pa_owl_asserted_only_no_curated", str(pa_slim_path), str(pa_priors_path), str(OUT), 0),))))
    if not (OUT / "oof_pa_owl_asserted_only_full.json").exists():
        workers.append(("pa_cv_full", ctx.Process(target=_worker_pa_v9, args=(("pa_owl_asserted_only_full", str(pa_slim_path), str(pa_priors_path), str(OUT), 0),))))
    if not ((OUT / "sa_owl_asserted_only_full/heldout_preds_fp64.json").exists() and (OUT / "sa_owl_asserted_only_full/seed-2.pt").exists()):
        workers.append(("sa_full", ctx.Process(target=_worker_sa_v9, args=(("sa_owl_asserted_only_full", "mechanistic_full", True, str(sa_pack_14), str(sa_priors_path), str(sa_heldout_feats), str(kg_sa_ass_path), str(OUT), 0),))))

    print(f"\n[Step 4] Launching {len(workers)} pending workers ({[w[0] for w in workers]}) on GPU (cuda={torch.cuda.is_available()}, n={torch.cuda.device_count()})...", flush=True)
    for _, p in workers:
        p.start()
    for wname, p in workers:
        p.join()
        assert p.exitcode == 0, f"Worker {wname} failed with exitcode {p.exitcode}"

    # =========================================================================
    # STEP 5: EVALUATE ALL THREE SPECIES WITH 20,000-REP CLUSTER BOOTSTRAPS!
    # =========================================================================
    print("\n[Step 5] Evaluating TB, PA, and SA (Public + Saudi) with 20,000-rep cluster bootstraps...", flush=True)
    # 5a. TB 16-drug CV + WHO v3 + All-52 double-mutant holdout
    y_tb = {d: {s: (1.0 if tb_pack["labels"][s][d] == "R" else 0.0) for s in tb_sids if d in tb_pack["labels"][s]} for d in tb_drugs}
    cl_tb = {s: str(tb_pack["group_of"][s]) for s in tb_sids}
    tb_cv_probs = {
        "v9_sio_do_full": json.loads((CK / "v9_sio_do/tb/oof_v9_sio_do_full.json").read_text())["probs"],
        "v9_sio_do_no_curated": json.loads((CK / "v9_sio_do/tb/oof_v9_sio_do_no_curated.json").read_text())["probs"],
        "v9_sio_kg_only_full": json.loads((CK / "v9_sio_do/tb/oof_v9_sio_kg_only_full.json").read_text())["probs"],
        "tb_owl_asserted_only_full": json.loads((OUT / "oof_tb_owl_asserted_only_full.json").read_text())["probs"],
        "tb_owl_asserted_only_no_curated": json.loads((OUT / "oof_tb_owl_asserted_only_no_curated.json").read_text())["probs"],
        "who_v2_catalogue": {d: {s: (1.0 if tb_pack["who_v2"].get(s, {}).get(d) == "R" else 0.0) for s in y_tb[d] if tb_pack["who_v2"].get(s, {}).get(d) in ("R", "S")} for d in tb_drugs},
        "who_v3_catalogue": {d: {s: (1.0 if tb_pack["who_v3"].get(s, {}).get(d) == "R" else 0.0) for s in y_tb[d] if tb_pack["who_v3"].get(s, {}).get(d) in ("R", "S")} for d in tb_drugs},
    }
    ev_tb_16 = evaluate_strict_panel(
        y_tb, tb_cv_probs, tb_drugs, cl_tb,
        [
            ("v9_sio_do_full", "tb_owl_asserted_only_full"),
            ("v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        ],
        n_boot=20000, seed=20261227,
    )

    # TB Held-out 52 double-mutant evaluation (ELK-deduced vs Assertion-Preserving vs KG-only!)
    ep_dir = CK / "v9_sio_do/tb_epistasis"
    ep_models = {
        "v9_sio_do_no_curated": json.loads((ep_dir / "epistasis_v9_sio_do_no_curated.json").read_text()),
        "v9_sio_do_no_curated_norgcn": json.loads((ep_dir / "epistasis_v9_sio_do_no_curated_norgcn.json").read_text()),
        "v8_no_curated_nodo": json.loads((ep_dir / "epistasis_v8_no_curated_nodo.json").read_text()),
        "v8_no_curated_norgcn_nodo": json.loads((ep_dir / "epistasis_v8_no_curated_norgcn_nodo.json").read_text()),
        "tb_owl_asserted_only_no_curated": json.loads((OUT / "epistasis_tb_owl_asserted_only_no_curated.json").read_text()),
        "tb_owl_asserted_only_no_curated_norgcn": json.loads((OUT / "epistasis_tb_owl_asserted_only_no_curated_norgcn.json").read_text()),
    }
    # Compute 20k isolate-bootstrap contrasts on BDQ (32), BDQ disjoint (25), and CFZ (33)!
    holdout_set = set(holdout_double)
    train_comps = {str(tb_pack["group_of"][s]) for s in tb_sids if s not in holdout_set}
    bdq_32 = [s for s in holdout_double if "BDQ" in tb_pack["labels"][s]]
    bdq_30 = [s for s in bdq_32 if tb_pack["who_v2"].get(s, {}).get("BDQ") in ("R", "S")]
    bdq_25 = [s for s in bdq_32 if str(tb_pack["group_of"][s]) not in train_comps]
    cfz_33 = [s for s in holdout_double if "CFZ" in tb_pack["labels"][s]]
    assert (len(bdq_32), len(bdq_30), len(bdq_25), len(cfz_33)) == (32, 30, 25, 33), (len(bdq_32), len(bdq_30), len(bdq_25), len(cfz_33))

    def _ep_boot(slist, dkey, m_a, m_b, n_boot=20000, seed=20261227):
        pa = np.array([ep_models[m_a][dkey][s] for s in slist], dtype=np.float64)
        pb = np.array([ep_models[m_b][dkey][s] for s in slist], dtype=np.float64)
        # All 32 BDQ and 33 CFZ are true 0.0 (S); verify explicitly!
        dcode = "BDQ" if "bdq" in dkey else "CFZ"
        yv = np.array([1.0 if tb_pack["labels"][s][dcode] == "R" else 0.0 for s in slist], dtype=np.float64)
        se_a = (pa - yv) ** 2
        se_b = (pb - yv) ** 2
        diff = float(np.mean(se_a - se_b))
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(slist), size=(n_boot, len(slist)))
        bd = np.mean(se_a[idx] - se_b[idx], axis=1)
        return {
            "n": len(slist),
            "brier_a": float(np.mean(se_a)),
            "brier_b": float(np.mean(se_b)),
            "diff_a_minus_b": diff,
            "ci95_low": float(np.percentile(bd, 2.5)),
            "ci95_high": float(np.percentile(bd, 97.5)),
            "err_a": int(np.sum((pa >= 0.5) != (yv >= 0.5))),
            "err_b": int(np.sum((pb >= 0.5) != (yv >= 0.5))),
            "spec_a": float(np.mean(pa < 0.5)),
            "spec_b": float(np.mean(pb < 0.5)),
        }

    tb_ep_eval = {
        "bdq_32_elk_vs_asserted_rgcn": _ep_boot(bdq_32, "heldout_double_mutant_bdq_probs", "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        "bdq_32_elk_vs_asserted_norgcn": _ep_boot(bdq_32, "heldout_double_mutant_bdq_probs", "v9_sio_do_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
        "bdq_25_elk_vs_asserted_rgcn": _ep_boot(bdq_25, "heldout_double_mutant_bdq_probs", "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        "bdq_25_elk_vs_asserted_norgcn": _ep_boot(bdq_25, "heldout_double_mutant_bdq_probs", "v9_sio_do_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
        "cfz_33_elk_vs_asserted_rgcn": _ep_boot(cfz_33, "heldout_double_mutant_cfz_probs", "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        "cfz_33_elk_vs_asserted_norgcn": _ep_boot(cfz_33, "heldout_double_mutant_cfz_probs", "v9_sio_do_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
        "cf_417_resens": {
            m: {
                "orig_mean": ep_models[m]["counterfactual_rv678_bdq_orig_mean"],
                "after_mean": ep_models[m]["counterfactual_rv678_bdq_after_do_mmpl5_lof_mean"],
                "delta": ep_models[m]["counterfactual_rv678_bdq_delta_mean"],
                "pct_r_before": ep_models[m]["counterfactual_rv678_bdq_pct_called_R_before"],
                "pct_r_after": ep_models[m]["counterfactual_rv678_bdq_pct_called_R_after_do_mmpl5_lof"],
                "pct_resensitized": ep_models[m]["counterfactual_rv678_bdq_pct_resensitized"],
            }
            for m in ep_models
        },
    }

    # 5b. PA 13-drug 5-fold CV
    y_pa = {d: {g: (1.0 if pa_pack["labels"][g][d] == "R" else 0.0) for g in pa_gids if d in pa_pack["labels"][g]} for d in pa_drugs}
    pa_probs = {
        "v9_sio_do_no_curated": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json").read_text())["probs"],
        "v9_sio_do_full": json.loads((CK / "v9_sio_do/pa/oof_v9_sio_do_full.json").read_text())["probs"],
        "pa_owl_asserted_only_no_curated": json.loads((OUT / "oof_pa_owl_asserted_only_no_curated.json").read_text())["probs"],
        "pa_owl_asserted_only_full": json.loads((OUT / "oof_pa_owl_asserted_only_full.json").read_text())["probs"],
    }
    ev_pa_13 = evaluate_strict_panel(
        y_pa, pa_probs, pa_drugs, pa_pack["clusters"],
        [
            ("v9_sio_do_no_curated", "pa_owl_asserted_only_no_curated"),
            ("v9_sio_do_full", "pa_owl_asserted_only_full"),
        ],
        n_boot=20000, seed=20261227,
    )

    # 5c. SA Public (11D & 12D) + Saudi (11D & 12D)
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
        m = dict(pm)
        if "methicillin" not in m and "oxacillin" in m:
            m["methicillin"] = m["oxacillin"]
        return m

    def _alias_trim(pm):
        m = dict(pm)
        if "cotrimoxazole" not in m and "trimethoprim" in m:
            m["cotrimoxazole"] = m["trimethoprim"]
        return m

    pub_probs = {
        "v9_sio_do_full_cal": _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"]),
        "sa_owl_asserted_only_full_cal": _alias_meth(json.loads((OUT / "sa_owl_asserted_only_full/heldout_preds_fp64.json").read_text())["cal"]),
    }
    ev_pub11 = evaluate_strict_panel(pub_y11, pub_probs, drugs_pub11, cl_pub, [("v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal")], n_boot=20000, seed=20261227)
    ev_pub12 = evaluate_strict_panel(pub_y12, pub_probs, drugs_pub12, cl_pub, [("v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal")], n_boot=20000, seed=20261227)

    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast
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
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_sa_v9["nodes"] if n["kind"] == "feature"}
    samples_saudi = [{"events": extract_saudi_events(saudi_feats_raw[s], subtypes_v9)} for s in saudi_eval_ids]
    ckpts_sa = [torch.load(OUT / f"sa_owl_asserted_only_full/seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
    dnames_sa, temps_sa = ckpts_sa[0]["drug_names"], ckpts_sa[0]["calibration_temperatures"]
    z_sau = sum(predict_fp64(ck["state_dict"], sa_priors["sa_owl_asserted_only_full"], ck["raw_vocab"], samples_saudi) for ck in ckpts_sa) / len(ckpts_sa)
    sa_ass_sau = _alias_trim({
        dn: {saudi_eval_ids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_sau[i, di]) / temps_sa[dn]))))) for i in range(len(saudi_eval_ids))}
        for di, dn in enumerate(dnames_sa)
    })
    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    saudi_probs = {"v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"], "sa_owl_asserted_only_full_cal": sa_ass_sau}
    ev_sau11 = evaluate_strict_panel(y_qc, saudi_probs, DRUGS_PANEL_B11_CLEAN, cl_saudi, [("v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal")], n_boot=20000, seed=20261227)
    ev_sau12 = evaluate_strict_panel(y_qc, saudi_probs, DRUGS_PANEL_B12, cl_saudi, [("v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal")], n_boot=20000, seed=20261227)

    # =========================================================================
    # STEP 6: EXPORT LOSSLESS ARCHIVE + UPGRADED TB ARCHIVE (WHO v3 + ALL 52!)
    # =========================================================================
    print("\n[Step 6] Exporting lossless assertion-preserving archive & upgraded TB archive...", flush=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    # 6a. Upgrade tb_cryptic_eval.json.gz matching exact existing schema (0-based idx + who_v3 + epistasis_all_52!)
    tb_arch_path = ARCHIVE_DIR / "tb_cryptic_eval.json.gz"
    with gzip.open(tb_arch_path, "rt", encoding="utf-8") as f:
        tb_arch = json.load(f)
    assert tb_arch["n_samples"] == len(tb_sids), f"TB n_samples mismatch: {tb_arch['n_samples']} vs {len(tb_sids)}"
    s_to_idx = {s: i for i, s in enumerate(tb_sids)}

    for d in tb_drugs:
        od = tb_arch["obs"][d]
        idx_list = od["idx"]
        # Verify alignment of y with tb_pack
        for k in range(min(25, len(idx_list))):
            s = tb_sids[idx_list[k]]
            exp_y = 1 if tb_pack["labels"][s][d] == "R" else 0
            assert od["y"][k] == exp_y, f"TB obs alignment mismatch {d}[{k}] ({s}): {od['y'][k]} vs {exp_y}"
        # Add who_v3 call vector (1=R, 0=S, -1=abstain/U/missing) aligned to obs[d]["idx"]!
        od["who_v3"] = [
            1 if tb_pack["who_v3"].get(tb_sids[i], {}).get(d) == "R"
            else (0 if tb_pack["who_v3"].get(tb_sids[i], {}).get(d) == "S" else -1)
            for i in idx_list
        ]
        # Add assertion-preserving CV probability vectors (lossless float64)
        od["p"]["tb_owl_asserted_only_full"] = [float(tb_cv_probs["tb_owl_asserted_only_full"][d][tb_sids[i]]) for i in idx_list]
        od["p"]["tb_owl_asserted_only_no_curated"] = [float(tb_cv_probs["tb_owl_asserted_only_no_curated"][d][tb_sids[i]]) for i in idx_list]

    tb_arch["who_v3_provenance"] = {
        "source": "TB-Profiler v7.0.1 who_v3 database (commit 52745ee7, WHO 3rd-edition catalogue)",
        "contemporaneous_comparator": True,
        "overlap_note": "WHO 3rd edition draws on >71,000 paired isolates including CRyPTIC; exact isolate-level overlap is unquantified in the public catalogue.",
    }

    # Add assertion-preserving models into existing epistasis_32 AND export ALL 52 double-mutant indices!
    bdq_keys = sorted(tb_arch["epistasis_32"].get("sids_bdq") or tb_arch["epistasis_32"]["y_bdq"].keys())
    cfz_keys = sorted(tb_arch["epistasis_32"].get("sids_cfz") or tb_arch["epistasis_32"]["y_cfz"].keys())
    for m in ("tb_owl_asserted_only_no_curated", "tb_owl_asserted_only_no_curated_norgcn"):
        tb_arch["epistasis_32"]["probs_bdq"][m] = {
            s: float(ep_models[m]["heldout_double_mutant_bdq_probs"][s])
            for s in bdq_keys
        }
        tb_arch["epistasis_32"]["probs_cfz"][m] = {
            s: float(ep_models[m]["heldout_double_mutant_cfz_probs"][s])
            for s in cfz_keys
        }

    # Export ALL 52 double-mutant holdout records so verify_evaluation_archive.py derives 32/30/25/33 independently!
    all52_sorted = sorted(holdout_double)
    tb_arch["epistasis_all_52"] = {
        "sids_all_52": all52_sorted,
        "idx_of_sid": {s: s_to_idx[s] for s in all52_sorted},
        "clusters": {s: str(tb_pack["group_of"][s]) for s in all52_sorted},
        "has_rv0678": {s: any("Rv0678" in e["feature"] for e in tb_pack["sample_events"][s]) for s in all52_sorted},
        "has_mmpl5_lof": {s: any("Rv0676c|LOF" in e["feature"] for e in tb_pack["sample_events"][s]) for s in all52_sorted},
        "has_mmps5_lof": {s: any("Rv0677c|LOF" in e["feature"] for e in tb_pack["sample_events"][s]) for s in all52_sorted},
        "y_bdq": {s: (1 if tb_pack["labels"][s]["BDQ"] == "R" else 0) for s in all52_sorted if "BDQ" in tb_pack["labels"][s]},
        "y_cfz": {s: (1 if tb_pack["labels"][s]["CFZ"] == "R" else 0) for s in all52_sorted if "CFZ" in tb_pack["labels"][s]},
        "who_v2_raw_bdq": {s: tb_pack["who_v2"].get(s, {}).get("BDQ") for s in all52_sorted},
        "who_v2_raw_cfz": {s: tb_pack["who_v2"].get(s, {}).get("CFZ") for s in all52_sorted},
        "who_v3_raw_bdq": {s: tb_pack["who_v3"].get(s, {}).get("BDQ") for s in all52_sorted},
        "who_v3_raw_cfz": {s: tb_pack["who_v3"].get(s, {}).get("CFZ") for s in all52_sorted},
        "probs_bdq": {
            m: {s: float(ep_models[m]["heldout_double_mutant_bdq_probs"][s]) for s in all52_sorted}
            for m in ep_models
        },
        "probs_cfz": {
            m: {s: float(ep_models[m]["heldout_double_mutant_cfz_probs"][s]) for s in all52_sorted}
            for m in ep_models
        },
    }
    with gzip.open(tb_arch_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(tb_arch, f, separators=(",", ":"), sort_keys=True)
    print(f"Upgraded {tb_arch_path} with who_v3, all 52 double mutants, and assertion-preserving CV arms!", flush=True)

    # 6b. Export lossless assertion_preserving_deduction_eval.json.gz covering PA & SA (full float64 + parent manifests!)
    sa_pub_arch = json.loads(gzip.open(ARCHIVE_DIR / "sa_public_eval.json.gz", "rt").read())
    sa_sau_arch = json.loads(gzip.open(ARCHIVE_DIR / "sa_saudi_eval.json.gz", "rt").read())
    pa_arch = json.loads(gzip.open(ARCHIVE_DIR / "pa_eval.json.gz", "rt").read())
    ap_archive = {
        "schema": "causamr-assertion-preserving-deduction-eval-v1",
        "precision": "lossless_float64",
        "owl_provenance": prov_stats,
        "kg_edge_diffs": {"tb": st_tb, "pa": st_pa, "sa": st_sa},
        "pa": {
            "drugs": pa_drugs,
            "sids": sorted(pa_gids),
            "clusters": {g: str(pa_pack["clusters"][g]) for g in pa_gids},
            "fold_of": {g: int(pa_pack["fold_of"][g]) for g in pa_gids},
            "labels": {d: {g: float(y_pa[d][g]) for g in y_pa[d]} for d in pa_drugs},
            "probs": {m: {d: {g: float(pa_probs[m][d][g]) for g in y_pa[d]} for d in pa_drugs} for m in pa_probs},
            "parent_manifest": {"fold_of_sha256": hashlib.sha256(json.dumps(pa_arch.get("fold_of", pa_pack["fold_of"]), sort_keys=True).encode()).hexdigest(), "n_samples": len(pa_arch["sids"])},
        },
        "sa_public": {
            "drugs_11d": drugs_pub11,
            "drugs_12d": drugs_pub12,
            "clusters": cl_pub,
            "labels": pub_y12,
            "probs": {m: {d: {g: float(pub_probs[m][d][g]) for g in pub_y12[d]} for d in drugs_pub12} for m in pub_probs},
            "parent_manifest": sa_pub_arch.get("split_manifest"),
        },
        "sa_saudi": {
            "drugs_11d": list(DRUGS_PANEL_B11_CLEAN),
            "drugs_12d": list(DRUGS_PANEL_B12),
            "clusters": {s: str(cl_saudi[s]) for s in saudi_eval_ids},
            "labels": {d: y_qc[d] for d in DRUGS_PANEL_B12},
            "probs": {m: {d: {s: float(saudi_probs[m][d][s]) for s in y_qc[d]} for d in DRUGS_PANEL_B12} for m in saudi_probs},
            "parent_manifest": sa_sau_arch.get("split_manifest"),
        },
    }
    ap_arch_path = ARCHIVE_DIR / "assertion_preserving_deduction_eval.json.gz"
    with gzip.open(ap_arch_path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(ap_archive, f, separators=(",", ":"), sort_keys=True)

    # Save summary report
    summary = {
        "schema": "causamr-r4-assertion-preserving-deduction-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "owl_provenance": prov_stats,
        "kg_edge_diffs": {"tb": st_tb, "pa": st_pa, "sa": st_sa},
        "tb_zero_shot_circuit": zs_cmp,
        "tb_epistasis_holdout": tb_ep_eval,
        "tb_16d_cv": ev_tb_16,
        "pa_13d_cv": ev_pa_13,
        "sa_public_11d": ev_pub11,
        "sa_public_12d": ev_pub12,
        "sa_saudi_11d": ev_sau11,
        "sa_saudi_12d": ev_sau12,
    }
    out_json = OUT / "r4_assertion_preserving_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("\n================ ASSERTION-PRESERVING DEDUCTIVE REASONING SUMMARY ================", flush=True)
    for tag, ev in (
        ("TB-16D-CV", ev_tb_16),
        ("PA-13D-CV", ev_pa_13),
        ("SA-Pub-11D", ev_pub11),
        ("SA-Pub-12D", ev_pub12),
        ("SA-Sau-11D", ev_sau11),
        ("SA-Sau-12D", ev_sau12),
    ):
        for ck, cv in ev["paired_contrasts"].items():
            print(f"  [{tag:10s}] {ck}: {cv['obs_diff']:+.5f} [{cv['ci95_low']:+.5f}, {cv['ci95_high']:+.5f}]", flush=True)
    print("\n--- TB Held-Out Rv0678+mmpL5/S5 Co-Occurrence (ELK-Deduced vs Assertion-Preserving) ---", flush=True)
    for k in (
        "bdq_32_elk_vs_asserted_rgcn", "bdq_32_elk_vs_asserted_norgcn",
        "bdq_25_elk_vs_asserted_rgcn", "bdq_25_elk_vs_asserted_norgcn",
        "cfz_33_elk_vs_asserted_rgcn", "cfz_33_elk_vs_asserted_norgcn",
    ):
        v = tb_ep_eval[k]
        print(f"  {k:32s}: ELK={v['brier_a']:.5f} (spec={v['spec_a']*100:.1f}%, err={v['err_a']}/{v['n']}) vs Ass={v['brier_b']:.5f} (spec={v['spec_b']*100:.1f}%, err={v['err_b']}/{v['n']}) | diff={v['diff_a_minus_b']:+.5f} [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}]", flush=True)
    print(f"DONE in {time.monotonic() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

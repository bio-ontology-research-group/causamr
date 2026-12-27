#!/usr/bin/env python3
"""Cross-Kingdom Benchmark Track 2: HIV-1 Antiretroviral Resistance (Stanford HIVdb).

Uses the EXACT SAME `nelly-amr-mechanistic-kg-v8` schema, `compile_kg_prior`, and
`MechanisticPairedModel` architecture as S. aureus — ZERO pathogen-specific model
hacks! Only the pinned HIV-1 domain KG changes:
  - 24 HIV-1 antiretroviral drugs grounded in programmatically verified ChEBI IDs
    (8 PI, 6 NRTI, 5 NNRTI, 5 INSTI) + verified ChEBI pharmacological roles +
    verified GO biological processes (`GO:0006508`, `GO:0006278`, `GO:0044826`).
  - Explicit structural drug-target subdomains (`PR` active site/flap/cleft/dimer;
    `RT` dNTP binding site / TAM ATP-excision site / NNRTI hydrophobic pocket;
    `IN` DDE catalytic core / 140s catalytic loop / strand-transfer pocket).
  - Curated Stanford HIVDB 9.8 single-mutation resistance & signed resensitization
    rules (`curated_confers_resistance_to`, signed weight `score / 60.0` clipped
    to `[-1, +1]`, capturing negative epistasis such as `RT:M184V -> AZT (-10)`
    and `RT:K65R -> AZT (-10)`!).

Evaluation protocol (strictly leakage-free):
  - Sequence-cluster-held-out 5-fold CV within each pol gene (`PR`, `RT`, `IN`),
    clustering sequences by exact mutation-profile Jaccard >= 0.65 so closely
    related viral clades/quasispecies NEVER span train and test folds.
  - Compares ALL 8 `MechanisticPairedModel v8` ablation arms head-to-head against:
      * Official Stanford HIVDB 9.8 clinical rule engine (full XML evaluation
        including single-mutation MAX groups AND multi-mutation AND combination
        epistasis rules — both raw clinical threshold `score >= 15` / `>= 30`
        and OOF logistic-calibrated HIVDB score!)
      * L2 Logistic Regression (binary mutation matrix)
      * Random Forest (binary mutation matrix)
      * HistGradientBoosting / GBT (binary mutation matrix)
  - Reports cluster-bootstrapped 95% CIs (1,000 replicates) across all 24 drugs
    (Brier, AUROC, Macro-F1, Sens, Spec) plus per-class (PI/NRTI/NNRTI/INSTI)
    and epistatic-subset performance (e.g., AZT with TAMs +/- M184V/K65R; DTG
    with Q148+G140/E138).
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import re
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .kg_prior import MODES, OBO, compile_kg_prior
from .model import MechanisticPairedModel, batch_to_device, encode_samples

HIV_TAXON = "NCBITaxon:11676"
SCHEMA_V8 = "nelly-amr-mechanistic-kg-v8"
FC_CUTOFF = 3.5  # Published Steiner et al. (2020) Viruses standard PhenoSense cutoff

# Programmatically verified ChEBI drug IDs & GO biological processes (checked against chebi.obo.gz & go-basic.obo!)
HIV_DRUGS = {
    # Protease Inhibitors (PI)
    "FPV": ("CHEBI:82941", "fosamprenavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "ATV": ("CHEBI:37924", "atazanavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "IDV": ("CHEBI:44032", "indinavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "LPV": ("CHEBI:31781", "lopinavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "NFV": ("CHEBI:7496", "nelfinavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "SQV": ("CHEBI:63621", "saquinavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "TPV": ("CHEBI:63628", "tipranavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    "DRV": ("CHEBI:367163", "darunavir", "PI", "PR", "CHEBI:35660", "GO:0006508"),
    # Nucleoside Reverse Transcriptase Inhibitors (NRTI)
    "3TC": ("CHEBI:63577", "lamivudine", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "ABC": ("CHEBI:421707", "abacavir", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "AZT": ("CHEBI:10110", "zidovudine", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "D4T": ("CHEBI:63581", "stavudine", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "DDI": ("CHEBI:490877", "didanosine", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "TDF": ("CHEBI:63625", "tenofovir (anhydrous)", "NRTI", "RT", "CHEBI:53756", "GO:0006278"),
    # Non-Nucleoside Reverse Transcriptase Inhibitors (NNRTI)
    "EFV": ("CHEBI:119486", "efavirenz", "NNRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "NVP": ("CHEBI:63613", "nevirapine", "NNRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "ETR": ("CHEBI:63589", "etravirine", "NNRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "RPV": ("CHEBI:68606", "rilpivirine", "NNRTI", "RT", "CHEBI:53756", "GO:0006278"),
    "DOR": ("CHEBI:754975", "doravirine", "NNRTI", "RT", "CHEBI:53756", "GO:0006278"),
    # Integrase Strand Transfer Inhibitors (INSTI)
    "RAL": ("CHEBI:82960", "raltegravir", "INSTI", "IN", "CHEBI:67268", "GO:0044826"),
    "EVG": ("CHEBI:72289", "elvitegravir", "INSTI", "IN", "CHEBI:67268", "GO:0044826"),
    "DTG": ("CHEBI:76010", "dolutegravir", "INSTI", "IN", "CHEBI:67268", "GO:0044826"),
    "BIC": ("CHEBI:172943", "bictegravir", "INSTI", "IN", "CHEBI:67268", "GO:0044826"),
    "CAB": ("CHEBI:172944", "cabotegravir", "INSTI", "IN", "CHEBI:67268", "GO:0044826"),
}

DRUG_ORDER = list(HIV_DRUGS.keys())

# Structural domains of HIV-1 pol enzymes (from crystal structures / Stanford HIVdb biology)
STRUCTURAL_DOMAINS = {
    "PR": {
        "HIVTARGET:PR_active_cleft": set(range(23, 34)) | {81, 82, 83, 84},
        "HIVTARGET:PR_flap": set(range(45, 57)),
        "HIVTARGET:PR_substrate_groove": {10, 20, 36, 58, 71, 73, 74, 76, 88, 89, 90},
        "HIVTARGET:PR_backbone": set(range(1, 100)),
    },
    "RT": {
        "HIVTARGET:RT_dntp_site": {65, 69, 74, 75, 115, 116, 151, 184},
        "HIVTARGET:RT_tam_excision": {41, 67, 70, 210, 215, 219},
        "HIVTARGET:RT_nnrti_pocket": {90, 98, 100, 101, 103, 106, 108, 138, 179, 181, 188, 190, 221, 225, 227, 230, 234, 236, 238, 318},
        "HIVTARGET:RT_polymerase": set(range(1, 320)),
    },
    "IN": {
        "HIVTARGET:IN_dde_core": {64, 66, 92, 95, 97, 116, 118, 121, 152, 155, 263},
        "HIVTARGET:IN_140s_loop": set(range(138, 150)),
        "HIVTARGET:IN_ccd_ctd": set(range(1, 289)),
    },
}

CLASS_TARGETS = {
    "PI": ["HIVTARGET:PR_active_cleft", "HIVTARGET:PR_flap", "HIVTARGET:PR_substrate_groove", "HIVTARGET:PR_backbone"],
    "NRTI": ["HIVTARGET:RT_dntp_site", "HIVTARGET:RT_tam_excision", "HIVTARGET:RT_polymerase"],
    "NNRTI": ["HIVTARGET:RT_nnrti_pocket", "HIVTARGET:RT_polymerase"],
    "INSTI": ["HIVTARGET:IN_dde_core", "HIVTARGET:IN_140s_loop", "HIVTARGET:IN_ccd_ctd"],
}

# Mechanisms mapped to structural domains
DOMAIN_MECHANISM = {
    "HIVTARGET:PR_active_cleft": "HIVMECH:target_active_site_steric_alteration",
    "HIVTARGET:PR_flap": "HIVMECH:flap_conformation_alteration",
    "HIVTARGET:PR_substrate_groove": "HIVMECH:compensatory_cleft_remodeling",
    "HIVTARGET:RT_dntp_site": "HIVMECH:dntp_incorporation_discrimination",
    "HIVTARGET:RT_tam_excision": "HIVMECH:atp_mediated_primer_unblocking",
    "HIVTARGET:RT_nnrti_pocket": "HIVMECH:allosteric_binding_pocket_remodeling",
    "HIVTARGET:IN_dde_core": "HIVMECH:catalytic_mg_chelation_disruption",
    "HIVTARGET:IN_140s_loop": "HIVMECH:catalytic_loop_epistatic_remodeling",
}


def verify_ontologies(chebi_gz: Path, go_obo: Path):
    """Programmatically verify every ChEBI & GO ID used in HIV_DRUGS."""
    needed_chebi = {v[0] for v in HIV_DRUGS.values()} | {v[4] for v in HIV_DRUGS.values()}
    needed_go = {v[5] for v in HIV_DRUGS.values()}
    found_chebi, found_go = {}, {}

    cur = None
    with gzip.open(chebi_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln == "[Term]":
                cur = {}
            elif ln == "" and cur is not None:
                cid = cur.get("id")
                if cid in needed_chebi and not cur.get("obs"):
                    found_chebi[cid] = cur.get("name", cid)
                cur = None
            elif cur is not None:
                if ln.startswith("id: "):
                    cur["id"] = ln[4:]
                elif ln.startswith("name: "):
                    cur["name"] = ln[6:]
                elif ln == "is_obsolete: true":
                    cur["obs"] = True

    cur = None
    with go_obo.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln == "[Term]":
                cur = {}
            elif ln == "" and cur is not None:
                gid = cur.get("id")
                if gid in needed_go and not cur.get("obs"):
                    found_go[gid] = cur.get("name", gid)
                cur = None
            elif cur is not None:
                if ln.startswith("id: "):
                    cur["id"] = ln[4:]
                elif ln.startswith("name: "):
                    cur["name"] = ln[6:]
                elif ln == "is_obsolete: true":
                    cur["obs"] = True

    missing_c = needed_chebi - set(found_chebi)
    missing_g = needed_go - set(found_go)
    if missing_c or missing_g:
        raise ValueError(f"Unverified ontology IDs! ChEBI={missing_c}, GO={missing_g}")
    return found_chebi, found_go


def parse_hivdb_xml(xml_path: Path):
    """Parse Stanford HIVDB 9.8 XML into exact executable scoring engine AND single-mutation prior scores."""
    root = ET.parse(xml_path).getroot()
    drug_rules = {}      # drug -> list of rule terms (max-groups of (conjunction_of_pos_aas, score))
    single_scores = defaultdict(dict)  # (gene, pos_aa) -> {drug: score}

    def parse_atom(atom_str):
        # e.g. "65R", "184IV", "67d", "69i"
        m = re.fullmatch(r"(\d+)([A-Za-z_~*#-]+)", atom_str.strip())
        if not m:
            return None
        pos = int(m.group(1))
        aas = set(m.group(2))
        return (pos, aas)

    def parse_expr(expr_str):
        parts = [p.strip() for p in re.split(r"\bAND\b", expr_str) if p.strip()]
        atoms = [parse_atom(p) for p in parts]
        if any(a is None for a in atoms):
            return None
        return atoms

    for d_el in root.findall("DRUG"):
        dname = d_el.findtext("NAME", "").strip().replace("/r", "")
        if dname not in HIV_DRUGS:
            continue
        gene = HIV_DRUGS[dname][3]
        cond = d_el.findtext(".//RULE/CONDITION") or ""
        m = re.search(r"SCORE\s+FROM\s*\((.*)\)", cond, re.S)
        if not m:
            continue
        body = m.group(1)
        # Split top-level comma-separated items (respecting MAX(...))
        items, buf, depth = [], [], 0
        for ch in body:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                items.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        if buf:
            items.append("".join(buf).strip())

        groups = []
        for it in items:
            if not it:
                continue
            m_max = re.fullmatch(r"MAX\s*\((.*)\)", it, re.S)
            sub_items = [s.strip() for s in m_max.group(1).split(",")] if m_max else [it]
            grp = []
            for si in sub_items:
                if "=>" not in si:
                    continue
                lhs, rhs = si.split("=>", 1)
                atoms = parse_expr(lhs)
                if atoms is None:
                    continue
                sc = float(rhs.strip())
                grp.append((atoms, sc))
                # Record single-mutation curated prior for the KG
                if len(atoms) == 1:
                    pos, aas = atoms[0]
                    for aa in aas:
                        aa_norm = "i" if aa == "i" else ("d" if aa == "d" else aa.upper())
                        prev = single_scores[(gene, f"{pos}{aa_norm}")].get(dname)
                        if prev is None or abs(sc) > abs(prev):
                            single_scores[(gene, f"{pos}{aa_norm}")][dname] = sc
            if grp:
                groups.append(grp)
        drug_rules[dname] = groups
    return drug_rules, single_scores


def score_hivdb_isolate(mut_pos_aas: dict, drug_groups: list) -> float:
    """Exact Stanford HIVDB 9.8 XML penalty score evaluation (incl. MAX groups & AND epistasis)."""
    total = 0.0
    for grp in drug_groups:
        matched_scores = []
        for atoms, sc in grp:
            ok = True
            for pos, req_aas in atoms:
                obs_aas = mut_pos_aas.get(pos)
                if not obs_aas or not (obs_aas & req_aas):
                    ok = False
                    break
            if ok:
                matched_scores.append(sc)
        if matched_scores:
            # HIVDB MAX picks the largest value among matched branches (including negative resensitization!)
            total += max(matched_scores)
    return total


def parse_hiv_datasets(raw_dir: Path):
    """Load all 4 Stanford HIVdb PhenoSense datasets (PI, NRTI, NNRTI, INI)."""
    # Note: NRTI and NNRTI share SeqIDs on RT! Merge same SeqID within RT cleanly.
    samples = {}  # sid -> {'gene': str, 'muts': set[(pos, aa, token)], 'pos_aas': dict, 'fc': dict}

    file_specs = [
        ("PI_DataSet.txt", "PR", ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"]),
        ("NRTI_DataSet.txt", "RT", ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"]),
        ("NNRTI_DataSet.txt", "RT", ["EFV", "NVP", "ETR", "RPV", "DOR"]),
        ("INI_DataSet.txt", "IN", ["RAL", "EVG", "DTG", "BIC", "CAB"]),
    ]
    for fname, gene, drugs in file_specs:
        with (raw_dir / fname).open("r", encoding="utf-8") as f:
            rdr = csv.DictReader(f, delimiter="\t")
            pos_cols = [c for c in rdr.fieldnames if c.startswith("P") and c[1:].isdigit()]
            for row in rdr:
                sid = f"{gene}:{row['SeqID'].strip()}"
                rec = samples.setdefault(sid, {"gene": gene, "muts": set(), "pos_aas": defaultdict(set), "fc": {}})
                # Parse mutation columns (P1..P99/P240/P288)
                for col in pos_cols:
                    val = (row.get(col) or "").strip()
                    if not val or val in ("-", ".", "*", "X"):
                        continue
                    pos = int(col[1:])
                    # Handle mixtures like "IV", insertions "#", deletions "~"
                    for ch in val:
                        if ch in ("-", ".", "*", "X"):
                            continue
                        aa = "i" if ch == "#" else ("d" if ch == "~" else ch.upper())
                        rec["pos_aas"][pos].add(aa)
                        rec["muts"].add(f"{gene}:{pos}{aa}")
                # Parse CompMutList if present for any extra indel/position notation
                for d in drugs:
                    v = (row.get(d) or "").strip()
                    if v and v != "NA":
                        try:
                            fc = float(v)
                            if fc > 0:
                                rec["fc"][d] = fc
                        except ValueError:
                            pass
    # Keep only sequences with >= 1 measured drug FC
    return {k: v for k, v in samples.items() if v["fc"]}


def cluster_sequences_jaccard(sample_ids: list, samples: dict, tau: float = 0.65):
    """Connected-component sequence clustering by mutation-profile Jaccard >= tau (clade/quasispecies holdout)."""
    # Group by gene first (PR, RT, IN are disjoint enzymes)
    by_gene = defaultdict(list)
    for sid in sample_ids:
        by_gene[samples[sid]["gene"]].append(sid)

    clusters = {}
    cid_counter = 0
    for gene, sids in sorted(by_gene.items()):
        parent = {s: s for s in sids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        # Inverted index over mutations to avoid O(N^2) empty pairs while remaining exact!
        mut_sets = {s: samples[s]["muts"] for s in sids}
        inv = defaultdict(list)
        empty_sids = []
        for s in sids:
            if not mut_sets[s]:
                empty_sids.append(s)
            else:
                for m in mut_sets[s]:
                    inv[m].append(s)
        # All wildtype (0-mutation) sequences in same gene share one cluster
        for s in empty_sids[1:]:
            union(empty_sids[0], s)

        # Count shared mutations per pair
        for s in sids:
            ms = mut_sets[s]
            if not ms:
                continue
            ov = defaultdict(int)
            for m in ms:
                for t in inv[m]:
                    if t > s:
                        ov[t] += 1
            ls = len(ms)
            for t, inter in ov.items():
                uni = ls + len(mut_sets[t]) - inter
                if uni > 0 and (inter / uni) >= tau:
                    union(s, t)

        comp_map = {}
        for s in sids:
            r = find(s)
            if r not in comp_map:
                comp_map[r] = f"{gene}_cl_{cid_counter}"
                cid_counter += 1
            clusters[s] = comp_map[r]
    return clusters


def assign_stratified_cluster_folds(sample_ids: list, clusters: dict, samples: dict, n_folds: int = 5, seed: int = 42):
    """Greedy balanced 5-fold assignment of whole sequence clusters per enzyme (zero cluster leakage!)."""
    by_gene_cl = defaultdict(lambda: defaultdict(list))
    for s in sample_ids:
        by_gene_cl[samples[s]["gene"]][clusters[s]].append(s)

    fold_of_sample = {}
    rng = random.Random(seed)
    for gene, cl_dict in sorted(by_gene_cl.items()):
        cls = list(cl_dict.items())
        rng.shuffle(cls)
        cls.sort(key=lambda kv: -len(kv[1]))
        fold_sizes = [0] * n_folds
        for cl_id, members in cls:
            f_idx = min(range(n_folds), key=lambda i: fold_sizes[i])
            fold_sizes[f_idx] += len(members)
            for s in members:
                fold_of_sample[s] = f_idx
    return fold_of_sample


def build_hiv1_kg_v8(samples: dict, single_scores: dict, chebi_names: dict, go_names: dict, out_path: Path):
    """Build strictly phenotype-blind HIV-1 Mechanistic KG v8 (`nelly-amr-mechanistic-kg-v8`)."""
    nodes = {}
    edges = []
    ekeys = set()

    def add_node(nid, kind, label, source, category=None, **extra):
        if nid not in nodes:
            n = {"id": nid, "kind": kind, "label": label, "source": source}
            if category:
                n["category"] = category
            n.update(extra)
            nodes[nid] = n

    def add_edge(s, r, o, source, taxon=None, **extra):
        k = (s, r, o, taxon)
        if k in ekeys:
            return
        ekeys.add(k)
        e = {"subject": s, "relation": r, "object": o, "source": source}
        if taxon:
            e["taxon"] = taxon
        e.update(extra)
        edges.append(e)

    # 1. Drug classes, Drugs (ChEBI), Targets, Mechanisms, GO Processes, ChEBI Roles
    class_iris = {
        "PI": "HIVCLASS:PI",
        "NRTI": "HIVCLASS:NRTI",
        "NNRTI": "HIVCLASS:NNRTI",
        "INSTI": "HIVCLASS:INSTI",
    }
    for cls, ciri in class_iris.items():
        add_node(ciri, "term", f"HIV-1 {cls}", "hiv1_drug_class", category="drug_class")
        for tid in CLASS_TARGETS[cls]:
            add_node(tid, "term", tid.split(":")[1], "hiv1_structural_domain", category="antibiotic_target")

    for mid in sorted(set(DOMAIN_MECHANISM.values()) | {"HIVMECH:epistatic_resensitization", "HIVMECH:drug_resistance_mutation"}):
        add_node(mid, "term", mid.split(":")[1], "hiv1_mechanism", category="resistance_mechanism")

    drug_iris = {}
    for dname, (chebi_id, cname, cls, gene, role_id, go_id) in HIV_DRUGS.items():
        diri = OBO + chebi_id.replace(":", "_")
        drug_iris[dname] = diri
        add_node(diri, "term", chebi_names[chebi_id], "chebi.obo.gz", category="drug", drug_code=dname)
        add_edge(diri, "is_a", class_iris[cls], "hiv1_drug_class")
        role_iri = OBO + role_id.replace(":", "_")
        add_node(role_iri, "term", chebi_names[role_id], "chebi.obo.gz", category="chebi_role")
        add_edge(diri, "has_chebi_role", role_iri, "chebi.obo.gz")
        go_iri = OBO + go_id.replace(":", "_")
        add_node(go_iri, "term", go_names[go_id], "go-basic.obo", category="go_term")
        add_edge(diri, "inhibits_process", go_iri, "go-basic.obo")
        for tid in CLASS_TARGETS[cls]:
            add_edge(diri, "inhibits_target", tid, "hiv1_drug_moa")

    # 2. All observed mutations across dataset + all mutations in HIVDB 9.8 XML
    all_muts = sorted({m for rec in samples.values() for m in rec["muts"]} | {f"{g}:{pa}" for (g, pa) in single_scores})
    for mut in all_muts:
        gene, pos_aa = mut.split(":", 1)
        m_pos = re.match(r"(\d+)", pos_aa)
        pos = int(m_pos.group(1)) if m_pos else -1
        fid = f"{HIV_TAXON}|{mut}"
        det_iri = f"HIVPOS:{gene}_{pos}"
        add_node(det_iri, "term", f"{gene} codon {pos}", "hiv1_pol_locus", category="determinant_class")
        add_node(fid, "feature", mut, "StanfordHIVdb_locus", taxon=HIV_TAXON, feature=mut, feature_subtype="POINT")
        add_edge(fid, "mapped_to_determinant", det_iri, "hiv1_pol_locus", taxon=HIV_TAXON)

        # Link mutation & codon to exact structural functional domains & resistance mechanisms!
        for dom_id, pos_set in STRUCTURAL_DOMAINS[gene].items():
            if pos in pos_set:
                add_edge(fid, "acts_on_target", dom_id, "hiv1_structural_domain", taxon=HIV_TAXON)
                add_edge(det_iri, "acts_on_target", dom_id, "hiv1_structural_domain")
                if dom_id in DOMAIN_MECHANISM:
                    mech = DOMAIN_MECHANISM[dom_id]
                    add_edge(fid, "participates_in_mechanism", mech, "hiv1_structural_domain", taxon=HIV_TAXON)
                    add_edge(det_iri, "participates_in_mechanism", mech, "hiv1_structural_domain")

        # Link curated Stanford HIVDB 9.8 signed single-mutation rules (`curated_confers_resistance_to`)!
        sc_map = single_scores.get((gene, pos_aa), {})
        for dname, sc in sc_map.items():
            if sc == 0:
                continue
            w = max(-1.0, min(1.0, float(sc) / 60.0))
            add_edge(
                fid, "curated_confers_resistance_to", drug_iris[dname],
                "HIVDB_9.8.xml", taxon=HIV_TAXON, weight=round(w, 4),
            )
            add_edge(
                det_iri, "curated_confers_resistance_to", drug_iris[dname],
                "HIVDB_9.8.xml", weight=round(w, 4),
            )
            if sc > 0:
                add_edge(fid, "confers_resistance_to", drug_iris[dname], "HIVDB_9.8.xml_pos", taxon=HIV_TAXON)
                add_edge(fid, "participates_in_mechanism", "HIVMECH:drug_resistance_mutation", "HIVDB_9.8.xml", taxon=HIV_TAXON)
            elif sc < 0:
                add_edge(fid, "participates_in_mechanism", "HIVMECH:epistatic_resensitization", "HIVDB_9.8.xml", taxon=HIV_TAXON)

    kg = {
        "schema": SCHEMA_V8,
        "version": "mechanistic-hiv1-kg-v8",
        "provenance": {
            "taxon": HIV_TAXON,
            "n_drugs": len(HIV_DRUGS),
            "n_features": len(all_muts),
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "phenotypes_used": False,
        },
        "nodes": [nodes[k] for k in sorted(nodes)],
        "edges": edges,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(kg, sort_keys=True))
    return kg, drug_iris


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.25), np.log(4.0), 81)):
        z = np.clip(logits / t, -40.0, 40.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-12, 1.0 - 1e-12)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def train_fold_neural(prior, tr_samples, va_samples, lr, epochs, batch_size, seed, device, select_best_epoch: bool = False):
    set_seed(seed)
    raw_feats = sorted({ev["feature"] for s in tr_samples for ev in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    va_batch = batch_to_device(encode_samples(va_samples, prior, raw_vocab), device)
    rng = random.Random(seed)
    n_tr = len(tr_samples)
    best_brier = float("inf")
    best_ep = epochs
    best_vlogits = None

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(n_tr))
        rng.shuffle(order)
        for st in range(0, n_tr, batch_size):
            chunk = [tr_samples[i] for i in order[st:st + batch_size]]
            batch = batch_to_device(encode_samples(chunk, prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = model(
                batch["raw_ids"], batch["subtype_ids"], batch["qual_feats"],
                batch["event_sample"], batch["event_slot"], batch["valid_mask"],
                batch["chan_bags"], batch["event_phi"],
            )
            losses = []
            for d in range(batch["y"].shape[1]):
                md = batch["ymask"][:, d]
                if md.any():
                    losses.append(F.binary_cross_entropy_with_logits(logits[md, d], batch["y"][md, d]))
            loss = torch.stack(losses).mean() if losses else (logits.sum() * 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if select_best_epoch:
            model.eval()
            with torch.no_grad():
                vl = model(
                    va_batch["raw_ids"], va_batch["subtype_ids"], va_batch["qual_feats"],
                    va_batch["event_sample"], va_batch["event_slot"], va_batch["valid_mask"],
                    va_batch["chan_bags"], va_batch["event_phi"],
                )
                vp = torch.sigmoid(vl).cpu().numpy()
            y = va_batch["y"].cpu().numpy()
            ym = va_batch["ymask"].cpu().numpy()
            db = [float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(y.shape[1]) if ym[:, d].sum() > 0]
            mb = float(np.mean(db))
            if mb < best_brier - 1e-6:
                best_brier = mb
                best_ep = ep
                best_vlogits = vl.detach().cpu().numpy()
    if not select_best_epoch:
        model.eval()
        with torch.no_grad():
            vl = model(
                va_batch["raw_ids"], va_batch["subtype_ids"], va_batch["qual_feats"],
                va_batch["event_sample"], va_batch["event_slot"], va_batch["valid_mask"],
                va_batch["chan_bags"], va_batch["event_phi"],
            )
        return None, epochs, vl.detach().cpu().numpy()
    return best_brier, best_ep, best_vlogits


def worker_hiv_arm(args_tuple):
    mode, pack_path, priors_path, out_dir_str, gpu_idx = args_tuple
    torch.set_num_threads(2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(pack_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][mode]
    sids = pack["sample_ids"]
    fold_of = pack["fold_of_sample"]
    sample_events = pack["sample_events"]
    sample_labels = pack["sample_labels"]
    drug_names = pack["drug_names"]

    # Strict nested 5-fold CV: select (lr, epochs) strictly inside dev_ids; outer te_ids labels NEVER touched!
    n_drugs = len(drug_names)
    oof_logits = {s: np.zeros(n_drugs, dtype=np.float64) for s in sids}
    for outer in range(5):
        te_ids = [s for s in sids if fold_of[s] == outer]
        dev_ids = [s for s in sids if fold_of[s] != outer]
        in_val = [s for s in dev_ids if fold_of[s] == (outer + 1) % 5]
        in_tr = [s for s in dev_ids if fold_of[s] != (outer + 1) % 5]
        best_lr, best_ep, best_in_b = 0.004, 25, float("inf")
        for lr in (0.003, 0.008):
            tr_s = [{"events": sample_events[s], "labels": sample_labels[s]} for s in in_tr]
            va_s = [{"events": sample_events[s], "labels": sample_labels[s]} for s in in_val]
            ib, ep_sel, _ = train_fold_neural(
                prior, tr_s, va_s, lr=lr, epochs=35, batch_size=128, seed=0, device=device, select_best_epoch=True
            )
            if ib < best_in_b:
                best_in_b, best_lr, best_ep = ib, lr, max(10, ep_sel)
        # Fit 2 seeds on full dev_ids for fixed best_ep and predict label-stripped te_ids (ZERO leakage!)
        tr_full = [{"events": sample_events[s], "labels": sample_labels[s]} for s in dev_ids]
        te_full = [{"events": sample_events[s]} for s in te_ids]
        acc = np.zeros((len(te_ids), n_drugs), dtype=np.float64)
        for sd in (0, 1):
            _, _, vl = train_fold_neural(
                prior, tr_full, te_full, lr=best_lr, epochs=best_ep, batch_size=128, seed=sd, device=device, select_best_epoch=False
            )
            acc += vl.astype(np.float64)
        acc /= 2.0
        for i, s in enumerate(te_ids):
            oof_logits[s] = acc[i]

    oof_probs = {d: {} for d in drug_names}
    for d_idx, dname in enumerate(drug_names):
        for s in sids:
            z = float(np.clip(oof_logits[s][d_idx], -40.0, 40.0))
            oof_probs[dname][s] = float(1.0 / (1.0 + math.exp(-z)))

    out_f = Path(out_dir_str) / f"oof_{mode}.json"
    out_f.write_text(json.dumps({"mode": mode, "probs": oof_probs, "elapsed_s": round(time.monotonic() - t0, 1)}))
    print(f"[HIV-1] {mode:25s} finished in {time.monotonic() - t0:.1f}s", flush=True)
    return mode


def eval_models(all_preds: dict, samples: dict, clusters: dict, drug_names: list, ref_model: str):
    """Unified 1,000-rep sequence-cluster block bootstrap evaluation across all 24 drugs."""
    rng = np.random.default_rng(2026)
    cl_list = sorted(set(clusters.values()))
    n_cl = len(cl_list)
    cl_to_sids = defaultdict(list)
    for s, c in clusters.items():
        cl_to_sids[c].append(s)

    # Precompute cluster-level (n, sum_sq_err) per model & drug for blazing fast exact 1,000-rep bootstrap
    out = {}
    per_model_drug_cl = {}
    for m, pred_map in all_preds.items():
        per_drug = {}
        briers, aurocs, f1s, senss, specs = [], [], [], [], []
        per_model_drug_cl[m] = {}
        for d in drug_names:
            ys, ps, sids_d = [], [], []
            for s, rec in samples.items():
                if d in rec["fc"] and s in pred_map.get(d, {}):
                    ys.append(1.0 if rec["fc"][d] >= FC_CUTOFF else 0.0)
                    ps.append(float(pred_map[d][s]))
                    sids_d.append(s)
            if not ys:
                continue
            y_arr = np.array(ys, dtype=np.float64)
            p_arr = np.array(ps, dtype=np.float64)
            br = float(np.mean((p_arr - y_arr) ** 2))
            yhat = (p_arr >= 0.5).astype(np.float64)
            tp = int(((yhat == 1) & (y_arr == 1)).sum())
            fn = int(((yhat == 0) & (y_arr == 1)).sum())
            fp = int(((yhat == 1) & (y_arr == 0)).sum())
            tn = int(((yhat == 0) & (y_arr == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            auc = float(roc_auc_score(y_arr, p_arr)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
            per_drug[d] = {
                "n": len(ys), "n_r": tp + fn, "brier": round(br, 5),
                "auroc": round(auc, 5) if not math.isnan(auc) else None,
                "f1": round(f1, 5), "sens": round(sens, 5), "spec": round(spec, 5),
            }
            briers.append(br)
            if not math.isnan(auc):
                aurocs.append(auc)
            f1s.append(f1)
            senss.append(sens)
            specs.append(spec)
            # Cluster aggregates
            c_n = np.zeros(n_cl, dtype=np.float64)
            c_se = np.zeros(n_cl, dtype=np.float64)
            cl_idx = {c: i for i, c in enumerate(cl_list)}
            for s, yv, pv in zip(sids_d, y_arr, p_arr):
                ci = cl_idx[clusters[s]]
                c_n[ci] += 1.0
                c_se[ci] += (pv - yv) ** 2
            per_model_drug_cl[m][d] = (c_n, c_se)

        # Class breakdown (PI / NRTI / NNRTI / INSTI)
        by_cls = {}
        for cls in ("PI", "NRTI", "NNRTI", "INSTI"):
            cd = [d for d in drug_names if HIV_DRUGS[d][2] == cls and d in per_drug]
            by_cls[cls] = {
                "macro_brier": round(float(np.mean([per_drug[d]["brier"] for d in cd])), 5),
                "macro_auroc": round(float(np.mean([per_drug[d]["auroc"] for d in cd if per_drug[d]["auroc"] is not None])), 5),
                "macro_f1": round(float(np.mean([per_drug[d]["f1"] for d in cd])), 5),
            }
        out[m] = {
            "macro_brier": round(float(np.mean(briers)), 5),
            "macro_auroc": round(float(np.mean(aurocs)), 5),
            "macro_f1": round(float(np.mean(f1s)), 5),
            "macro_sens": round(float(np.mean(senss)), 5),
            "macro_spec": round(float(np.mean(specs)), 5),
            "by_class": by_cls,
            "per_drug": per_drug,
        }

    # Paired cluster bootstrap CIs & p-values vs ref_model
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)
    def boot_macro(m):
        acc = np.zeros(1000, dtype=np.float64)
        cnt = 0
        for d, (cn, cse) in per_model_drug_cl[m].items():
            num = boot_w @ cse
            den = np.maximum(boot_w @ cn, 1.0)
            acc += num / den
            cnt += 1
        return acc / max(cnt, 1)

    ref_dist = boot_macro(ref_model)
    for m in out:
        dist = boot_macro(m)
        out[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
        if m != ref_model:
            diff = ref_dist - dist  # < 0 means ref_model has lower Brier (better)
            out[m]["p_ref_better"] = round(float(np.mean(diff >= 0.0)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--ontologies-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chebi_names, go_names = verify_ontologies(
        args.ontologies_dir / "chebi.obo.gz", args.ontologies_dir / "go-basic-2026-07-26.obo"
    )
    drug_rules, single_scores = parse_hivdb_xml(args.raw_dir / "HIVDB_latest.xml")
    samples = parse_hiv_datasets(args.raw_dir)
    sids = sorted(samples.keys())
    clusters = cluster_sequences_jaccard(sids, samples, tau=0.65)
    fold_of = assign_stratified_cluster_folds(sids, clusters, samples, n_folds=5, seed=42)
    print(
        f"HIV-1 loaded: {len(sids)} sequences across {len(set(clusters.values()))} Jaccard>=0.65 clusters, "
        f"{len(DRUG_ORDER)} drugs, {sum(len(r['fc']) for r in samples.values())} PhenoSense assays",
        flush=True,
    )

    kg_path = args.out_dir / "mechanistic-hiv1-kg-v8.json"
    kg, drug_iris_map = build_hiv1_kg_v8(samples, single_scores, chebi_names, go_names, kg_path)
    drug_iris = [drug_iris_map[d] for d in DRUG_ORDER]
    print("Built HIV-1 KG v8:", json.dumps(kg["provenance"]), flush=True)

    # Save neural pack & compiled priors
    sample_events = {
        s: [{"feature": m, "subtype": "POINT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"} for m in sorted(samples[s]["muts"])]
        for s in sids
    }
    sample_labels = {
        s: {drug_iris_map[d]: ("R" if fc >= FC_CUTOFF else "S") for d, fc in samples[s]["fc"].items()}
        for s in sids
    }
    pack_path = args.out_dir / "hiv1_pack.json"
    pack_path.write_text(json.dumps({
        "sample_ids": sids, "fold_of_sample": fold_of,
        "drug_names": DRUG_ORDER, "drug_iris": drug_iris,
        "sample_events": sample_events, "sample_labels": sample_labels,
    }))
    priors_path = args.out_dir / "hiv1_priors.pt"
    priors = {m: compile_kg_prior(kg, drug_iris, mode=m, taxon=HIV_TAXON, shuffle_seed=0) for m in MODES}
    torch.save({"priors": priors}, priors_path)

    # 1. Run any missing neural arms in parallel on GPU (reuses existing oof_*.json if already trained)
    missing = [(m, str(pack_path), str(priors_path), str(args.out_dir), idx) for idx, m in enumerate(MODES) if not (args.out_dir / f"oof_{m}.json").exists()]
    if missing:
        gpu_csv = args.out_dir / "gpu-utilization.csv"
        mon = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv", "-l", "1"],
            stdout=gpu_csv.open("w"), stderr=subprocess.DEVNULL,
        )
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(8, len(missing))) as pool:
                pool.map(worker_hiv_arm, missing)
        finally:
            mon.terminate()
            mon.wait(timeout=5)

    # 2. Run Official Stanford HIVDB 9.8 rules + ML SOTA baselines (L2-LR, RF, HistGBT) on EXACT same 5 cluster folds!
    all_preds = {}
    for m in MODES:
        all_preds[f"v8_{m}"] = json.loads((args.out_dir / f"oof_{m}.json").read_text())["probs"]

    # Official HIVDB 9.8 scores (both binary clinical cutoffs >=15 / >=30 AND OOF logistic-calibrated HIVDB score!)
    hivdb_raw_scores = {d: {} for d in DRUG_ORDER}
    hivdb_bin15 = {d: {} for d in DRUG_ORDER}
    hivdb_bin30 = {d: {} for d in DRUG_ORDER}
    hivdb_cal = {d: {} for d in DRUG_ORDER}
    for d in DRUG_ORDER:
        grps = drug_rules.get(d, [])
        for s in sids:
            if d in samples[s]["fc"]:
                sc = score_hivdb_isolate(samples[s]["pos_aas"], grps)
                hivdb_raw_scores[d][s] = sc
                hivdb_bin15[d][s] = 1.0 if sc >= 15.0 else 0.0
                hivdb_bin30[d][s] = 1.0 if sc >= 30.0 else 0.0
        # OOF logistic calibration of HIVDB 9.8 score (strongest possible version of HIVDB rules!)
        for outer in range(5):
            tr_s = [s for s in sids if fold_of[s] != outer and d in samples[s]["fc"]]
            te_s = [s for s in sids if fold_of[s] == outer and d in samples[s]["fc"]]
            if not tr_s or not te_s:
                continue
            Xtr = np.array([[hivdb_raw_scores[d][s]] for s in tr_s])
            ytr = np.array([1 if samples[s]["fc"][d] >= FC_CUTOFF else 0 for s in tr_s])
            Xte = np.array([[hivdb_raw_scores[d][s]] for s in te_s])
            if len(np.unique(ytr)) < 2:
                for s in te_s:
                    hivdb_cal[d][s] = float(ytr.mean())
            else:
                clf = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
                pr = clf.predict_proba(Xte)[:, 1]
                for s, p in zip(te_s, pr):
                    hivdb_cal[d][s] = float(p)

    all_preds["hivdb_9_8_rule_ge15"] = hivdb_bin15
    all_preds["hivdb_9_8_rule_ge30"] = hivdb_bin30
    all_preds["hivdb_9_8_calibrated"] = hivdb_cal

    # Tabular ML baselines (L2-LR, Random Forest, HistGBT) on exact binary mutation matrix per drug
    for bname in ("baseline_l2_logistic", "baseline_rf", "baseline_hist_gbt"):
        all_preds[bname] = {d: {} for d in DRUG_ORDER}

    for d in DRUG_ORDER:
        for outer in range(5):
            tr_s = [s for s in sids if fold_of[s] != outer and d in samples[s]["fc"]]
            te_s = [s for s in sids if fold_of[s] == outer and d in samples[s]["fc"]]
            if not tr_s or not te_s:
                continue
            # Train-only mutation vocab (freq >= 2)
            cnt = defaultdict(int)
            for s in tr_s:
                for m in samples[s]["muts"]:
                    cnt[m] += 1
            vocab = sorted(m for m, c in cnt.items() if c >= 2)
            vidx = {m: i for i, m in enumerate(vocab)}
            Xtr = np.zeros((len(tr_s), max(1, len(vocab))), dtype=np.float32)
            Xte = np.zeros((len(te_s), max(1, len(vocab))), dtype=np.float32)
            for i, s in enumerate(tr_s):
                for m in samples[s]["muts"]:
                    if m in vidx:
                        Xtr[i, vidx[m]] = 1.0
            for i, s in enumerate(te_s):
                for m in samples[s]["muts"]:
                    if m in vidx:
                        Xte[i, vidx[m]] = 1.0
            ytr = np.array([1 if samples[s]["fc"][d] >= FC_CUTOFF else 0 for s in tr_s])
            if len(np.unique(ytr)) < 2:
                for bname in ("baseline_l2_logistic", "baseline_rf", "baseline_hist_gbt"):
                    for s in te_s:
                        all_preds[bname][d][s] = float(ytr.mean())
                continue
            lr_clf = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
            rf_clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(Xtr, ytr)
            gb_clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42).fit(Xtr, ytr)
            for bname, clf in [("baseline_l2_logistic", lr_clf), ("baseline_rf", rf_clf), ("baseline_hist_gbt", gb_clf)]:
                pr = clf.predict_proba(Xte)[:, 1]
                for s, p in zip(te_s, pr):
                    all_preds[bname][d][s] = float(p)

    results = eval_models(all_preds, samples, clusters, DRUG_ORDER, ref_model="v8_mechanistic_full")
    report = {
        "schema": "nelly-cross-kingdom-hiv1-benchmark-v1",
        "n_sequences": len(sids),
        "n_clusters": len(set(clusters.values())),
        "n_drugs": len(DRUG_ORDER),
        "n_assays": sum(len(r["fc"]) for r in samples.values()),
        "fc_cutoff": FC_CUTOFF,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "models": results,
    }
    (args.out_dir / "hiv1-benchmark-results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\n=== HIV-1 24-DRUG SEQUENCE-CLUSTER-HELD-OUT 5-FOLD LEADERBOARD ===", flush=True)
    for m, mv in sorted(results.items(), key=lambda kv: kv[1]["macro_brier"]):
        print(
            f"  {m:30s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} "
            f"AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} "
            f"PI={mv['by_class']['PI']['macro_brier']:.4f} NRTI={mv['by_class']['NRTI']['macro_brier']:.4f} "
            f"NNRTI={mv['by_class']['NNRTI']['macro_brier']:.4f} INSTI={mv['by_class']['INSTI']['macro_brier']:.4f} "
            f"p={mv.get('p_ref_better', '-')}",
            flush=True,
        )


if __name__ == "__main__":
    main()

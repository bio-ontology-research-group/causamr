#!/usr/bin/env python3
"""Round 3b lossless float64 evaluation archive exporter & forensic audit on ORIX.

Resolves every empirical, statistical, and reproducibility finding from Round 3:
  - R3.1: Exact provenance split of `ELK_inferred_SIO_alignment` edges (ARO ELK vs heuristic
          keyword rules) and `per_drug_roles` (total vs 7 circuit-read keys vs direct assertions
          in `nelly-amr-sio-mechanistic.ofn` vs ELK property chains).
  - R3.2: Exact PA L2-LR (`C=0.5`, matching Table 2) exported into lossless `pa_eval.json.gz`.
  - R3.3: Lossless IEEE-754 float64 probabilities (ZERO rounding) across all archives, plus
          reconciliation of Saudi `catalogue_18drug_clsi_meca` F1 (`p >= 0.5` vs called-only).
  - R3.4: Exact breakdown of 52 ROBOT report ERRORs and exact local-vs-SIO provenance of the
          7 OWL 2 EL range violations in `profile_el_merged_owl.txt`.
  - R3.7 & R3.8: Export split manifests (`fold_of` / pseudonymized train-eval split manifests),
          per-seed SA predictions, `min_mash_to_train`, SA public subpanels, TB 32/30/25-case
          epistasis actual labels, ID-to-index keys, and `baseline_l2_logistic` (`C=0.5`) scores.
  - R3.10 & R3.11: Complete 18-contrast matched circuit-vs-graph family with pointwise 95% CIs
          and simultaneous Bonferroni CIs (K=15 and K=18), cefoxitin single-drug shares, and
          full seed/LOO audit table.
  - R3.12: Common catalogue probability-coding sensitivity ({0/1}, {0.05/0.95}, {0.10/0.90})
          alongside exact binary error counts across Public SA, Saudi SA, TB Cm-15D, and PA.
  - R3.13: TB WHO v3 position-level grade pooling and rare-variant selection accounting.
  - R3.14: Independent HIVDB_latest.xml structural & pre-calibration score audit (version, date,
          all DRUG/RULE/CONDITION blocks, LHS & RHS parsing, per-drug raw Spearman/AUROC vs FC).
  - R3.15: True upstream raw denominators and exclusion breakdowns (intermediate, conflicting,
          duplicate, QC-failed, missing/untested) per endpoint across all five cohorts.
"""
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import lil_matrix
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
OUT = CK / "ismb2027/audit"
ARCHIVE_DIR = OUT / "eval_archive_lossless"
CODE = CK / "code"
SCRIPTS = CK / "ismb2027/scripts"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(SCRIPTS))

from common.knowledge.neural.mechanistic.benchmark_hiv1 import (
    FC_CUTOFF as HIV_FC_CUTOFF,
    HIV_DRUGS,
    parse_hiv_datasets,
    parse_hivdb_xml,
    score_hivdb_isolate,
)
from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import SA_TAXON, predict_fp64
from common.knowledge.neural.mechanistic.do_intervention import (
    MechanisticDoCircuit,
    extract_batch_do_state,
)
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    DRUGS_SPEC_ONLY,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from run_independent_audit_all5 import cluster_sequences_jaccard
from run_r1_remediation_audit import compute_min_mash_to_train, mash_clusters_fixed
from run_r2_remediation_audit import evaluate_strict_panel


def _clean_probs(pmap: dict) -> dict:
    """Preserve exact IEEE-754 float64 probabilities (ZERO rounding)."""
    return {
        d: {s: float(v) for s, v in dm.items() if v is not None and math.isfinite(float(v))}
        for d, dm in pmap.items()
    }


def _write_gz_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)
    mb = path.stat().st_size / (1024 * 1024)
    print(f"  wrote {path.name}: {mb:.2f} MiB", flush=True)


def _hash_id(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _alias_meth(pm: dict) -> dict:
    out_m = dict(pm)
    if "methicillin" not in out_m and "oxacillin" in out_m:
        out_m["methicillin"] = out_m["oxacillin"]
    return out_m


def _alias_trim(pm: dict) -> dict:
    out_m = dict(pm)
    if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
        out_m["cotrimoxazole"] = out_m["trimethoprim"]
    return out_m


def _boot_contrast_with_simultaneous(
    y_by_drug: dict,
    p1: dict,
    p2: dict,
    drugs: list,
    cluster_of: dict,
    n_boot: int = 20000,
    seed: int = 20261227,
    bonf_ks: tuple = (15, 18),
) -> dict:
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {}) if s in p1.get(d, {}) and s in p2.get(d, {})})
    clusters = sorted({cluster_of[s] for s in eval_sids})
    c_to_i = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    active = [d for d in drugs if any(s in p1.get(d, {}) and s in p2.get(d, {}) for s in y_by_drug.get(d, {}))]
    n_d = len(active)
    c_se1 = np.zeros((n_c, n_d), dtype=np.float64)
    c_se2 = np.zeros((n_c, n_d), dtype=np.float64)
    c_n = np.zeros((n_c, n_d), dtype=np.float64)
    per_drug_diff = {}
    e1 = e2 = n_obs = 0
    for di, d in enumerate(active):
        s_ok = [s for s in y_by_drug[d] if s in p1.get(d, {}) and s in p2.get(d, {})]
        yt = np.array([y_by_drug[d][s] for s in s_ok], dtype=np.float64)
        yp1 = np.array([p1[d][s] for s in s_ok], dtype=np.float64)
        yp2 = np.array([p2[d][s] for s in s_ok], dtype=np.float64)
        per_drug_diff[d] = float(np.mean((yp1 - yt) ** 2) - np.mean((yp2 - yt) ** 2))
        e1 += int(np.sum((yp1 >= 0.5) != (yt >= 0.5)))
        e2 += int(np.sum((yp2 >= 0.5) != (yt >= 0.5)))
        n_obs += len(s_ok)
        for s, yv, v1, v2 in zip(s_ok, yt, yp1, yp2):
            ci = c_to_i[cluster_of[s]]
            c_se1[ci, di] += (v1 - yv) ** 2
            c_se2[ci, di] += (v2 - yv) ** 2
            c_n[ci, di] += 1.0
    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_c, np.ones(n_c) / n_c, size=n_boot).astype(np.float64)
    b_n = boot_w @ c_n
    valid = b_n > 0
    den = np.where(valid, b_n, 1.0)
    b_diff_d = np.where(valid, (boot_w @ c_se1) / den - (boot_w @ c_se2) / den, 0.0)
    b_diff = np.sum(b_diff_d, axis=1) / np.maximum(valid.sum(axis=1), 1)
    obs = float(np.mean(list(per_drug_diff.values())))
    res = {
        "n_eval": len(eval_sids),
        "n_obs": n_obs,
        "n_clusters": n_c,
        "n_drugs": n_d,
        "obs_diff": round(obs, 5),
        "ci95_low": round(float(np.percentile(b_diff, 2.5)), 5),
        "ci95_high": round(float(np.percentile(b_diff, 97.5)), 5),
        "error_diff": int(e1 - e2),
        "per_drug_diff": {d: round(v, 6) for d, v in per_drug_diff.items()},
    }
    for k in bonf_ks:
        q = 100.0 * (0.025 / k)
        res[f"bonf_{k}_low"] = round(float(np.percentile(b_diff, q)), 5)
        res[f"bonf_{k}_high"] = round(float(np.percentile(b_diff, 100.0 - q)), 5)
    # LOO cluster range
    loo_vals = []
    for drop_ci in range(n_c):
        mask = np.ones(n_c, dtype=bool)
        mask[drop_ci] = False
        sn = c_n[mask].sum(axis=0)
        ok = sn > 0
        dd = (c_se1[mask].sum(axis=0)[ok] / sn[ok]) - (c_se2[mask].sum(axis=0)[ok] / sn[ok])
        loo_vals.append(float(np.mean(dd)))
    res["loo_min"] = round(min(loo_vals), 5)
    res["loo_max"] = round(max(loo_vals), 5)
    res["loo_n_neg"] = int(sum(1 for v in loo_vals if v < 0))
    return res


# =============================================================================
# 1. R3.1 & R3.4: ELK provenance breakdown + ROBOT report & range violations
# =============================================================================
def audit_r3_1_and_r3_4():
    t0 = time.monotonic()
    ofn_text = (CK / "sio_owl_v9/nelly-amr-sio-mechanistic.ofn").read_text()
    spec = json.loads((CK / "sio_owl_v9/causal-circuit-spec-sio.json").read_text())

    # R3.1a: Split ELK_inferred_SIO_alignment edges into ARO-ELK vs heuristic keyword-matched
    edge_prov = {}
    for pkey in ("sa", "pa", "tb"):
        kg = json.loads((CK / f"sio_owl_v9/mechanistic-{pkey}-kg-v9-sio.json").read_text())
        align_edges = [e for e in kg["edges"] if e.get("source") == "ELK_inferred_SIO_alignment"]
        aro_elk = [e for e in align_edges if e["subject"].startswith("http://purl.obolibrary.org/obo/ARO_")]
        non_aro_kw = [e for e in align_edges if not e["subject"].startswith("http://purl.obolibrary.org/obo/ARO_")]
        edge_prov[pkey] = {
            "total_tagged_edges": len(align_edges),
            "aro_elk_inferred_edges": len(aro_elk),
            "non_aro_keyword_matched_edges": len(non_aro_kw),
            "sample_non_aro_subjects": sorted({e["subject"] for e in non_aro_kw})[:10],
        }

    # R3.1b: Per-drug role entries: total vs 7 circuit-read keys vs direct existential assertions in .ofn
    # Notice: in nelly-amr-sio-mechanistic.ofn, direct existential assertions link a Gene class
    # directly via one of the 7 properties (mediates_influx_of, activates_prodrug, activates_sensitivity_to,
    # is_molecular_target_of, acquired_inactivates_drug, acquired_efflux_of, bypasses_target_of),
    # whereas complex-mediated roles (efflux_pump, efflux_repressor, efflux_activator, chr_inactivator,
    # chr_inact_repressor) rely on OWL property chains via complexes/enzymes!
    role_keys_read = {
        "porin",
        "prodrug_activator",
        "sensitivity_activator",
        "target",
        "acq_inactivator",
        "acq_efflux",
        "target_bypass",
    }
    role_prop = {
        "porin": ":mediates_influx_of",
        "prodrug_activator": ":activates_prodrug",
        "sensitivity_activator": ":activates_target_sensitivity_to",
        "target": ":is_molecular_target_of",
        "acq_inactivator": ":acquired_inactivates_drug",
        "acq_efflux": ":acquired_efflux_of",
        "target_bypass": ":bypasses_target_of",
    }
    # Parse direct SubClassOf(:Gene_<p>_<name> ObjectSomeValuesFrom(<prop> <http://purl.obolibrary.org/obo/ARO_...>)) from .ofn
    direct_assertions = defaultdict(set)  # (pkey, role_type) -> set((entity_clean, aro_iri))
    lbl_to_cls = {}
    for m in re.finditer(r'AnnotationAssertion\(rdfs:label :(\S+) "([^"]+)"(?:@\w+)?\)', ofn_text):
        lbl_to_cls[m.group(1)] = m.group(2)
    for m in re.finditer(r"SubClassOf\(:(\S+) ObjectSomeValuesFrom\((:\S+) <(http://purl\.obolibrary\.org/obo/ARO_\d+)>\)\)", ofn_text):
        cls_id, prop, aro_iri = m.group(1), m.group(2), m.group(3)
        lbl = lbl_to_cls.get(cls_id, "")
        if ":" in lbl:
            pk, ent = lbl.split(":", 1)
            for rk, rp in role_prop.items():
                if prop == rp:
                    direct_assertions[(pk, rk)].add((ent, aro_iri))

    role_prov = {}
    for pkey in ("sa", "pa", "tb"):
        c = spec["circuits"][pkey]
        drugs_map = c["drugs"]
        pdr = c["per_drug_roles"]
        total_entries = 0
        read_entries = 0
        read_direct_asserted = 0
        read_inferred_only = 0
        unused_by_key = Counter()
        read_by_key = Counter()
        for dname, rmap in pdr.items():
            diri = drugs_map.get(dname, "")
            for rk, ents in rmap.items():
                total_entries += len(ents)
                if rk in role_keys_read:
                    read_entries += len(ents)
                    read_by_key[rk] += len(ents)
                    for ent in ents:
                        if (ent, diri) in direct_assertions[(pkey, rk)]:
                            read_direct_asserted += 1
                        else:
                            read_inferred_only += 1
                else:
                    unused_by_key[rk] += len(ents)
        role_prov[pkey] = {
            "total_per_drug_role_entries": total_entries,
            "circuit_read_entries": read_entries,
            "circuit_read_directly_asserted_in_ofn": read_direct_asserted,
            "circuit_read_requiring_hierarchy_or_chain_inference": read_inferred_only,
            "circuit_read_by_key": dict(sorted(read_by_key.items())),
            "unused_by_do_intervention_by_key": dict(sorted(unused_by_key.items())),
        }

    # R3.4: ROBOT 52 ERRORs + 7 range violations provenance
    rep_path = OUT / "owl_robot_reports/robot_report_mechanistic.tsv"
    err_rules = Counter()
    warn_rules = Counter()
    with rep_path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            lvl = r.get("Level", "")
            rn = r.get("Rule Name", "")
            if lvl == "ERROR":
                err_rules[rn] += 1
            elif lvl == "WARN":
                warn_rules[rn] += 1

    # Check exact 7 range violations in profile_el_merged_owl.txt against local .ofn chains AND sio-release.owl
    sio_text = (CK / "ontologies/sio-release.owl").read_text(errors="replace")
    prof_lines = (OUT / "owl_robot_reports/profile_el_merged_owl.txt").read_text().splitlines()
    range_viols = []
    local_chain_lines = [ln.strip() for ln in ofn_text.splitlines() if ln.strip().startswith("SubObjectPropertyOf(ObjectPropertyChain(")]
    for i, ln in enumerate(prof_lines, 1):
        if "Last property in chain" in ln:
            has_nelly_iri = "https://w3id.org/nelly/amr#" in ln
            is_sio_000063_chain = "SIO_000063> <http://semanticscience.org/resource/SIO_000291>) <http://semanticscience.org/resource/SIO_000294>" in ln
            in_sio_already = ("SIO_000063" in sio_text and "SIO_000291" in sio_text and "SIO_000294" in sio_text) and is_sio_000063_chain
            range_viols.append({
                "line": i,
                "has_local_nelly_property": has_nelly_iri,
                "is_local_sio_chain_line_100": is_sio_000063_chain,
                "summary": ln[:220],
            })

    print(f"[R3.1+R3.4] edge_prov={edge_prov} | role_prov={role_prov} | err_rules={dict(err_rules)} in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "r3_1_edge_provenance": edge_prov,
        "r3_1_per_drug_role_provenance": role_prov,
        "r3_4_robot_report_error_rules": dict(err_rules),
        "r3_4_robot_report_warn_rules": dict(warn_rules),
        "r3_4_local_ofn_chains": local_chain_lines,
        "r3_4_merged_range_violations": range_viols,
    }


# =============================================================================
# 2. Lossless SA Public + Saudi + SA ELK + per-seed + distance + coding sens
# =============================================================================
def _build_mash_clusters_inline(pw_tsv: Path, ids: list, threshold: float = 0.005) -> dict:
    """Self-contained Mash single-linkage clustering (replaces host-only evaluate_saudi_external_once import)."""
    id_set = set(ids)
    parent = {s: s for s in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    with pw_tsv.open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) < 3:
                continue
            a, b = Path(p[0]).stem, Path(p[1]).stem
            if a in id_set and b in id_set and float(p[2]) <= threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    return {s: find(s) for s in ids}


def _parse_saudi_ast_inline(ast_tsv: Path, qc_pass_ids: set, count_i_as_r: bool = False) -> dict:
    """Self-contained Saudi VITEK 2 AST parser (replaces host-only evaluate_saudi_external_once import)."""
    out = defaultdict(dict)
    with ast_tsv.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = (r.get("sample_id") or r.get("ID") or "").strip()
            if sid not in qc_pass_ids:
                continue
            drug = (r.get("drug") or r.get("antibiotic") or "").strip().lower().replace(" ", "_")
            call = (r.get("phenotype") or r.get("call") or r.get("interpretation") or "").strip().upper()
            if call in ("R", "RESISTANT"):
                out[drug][sid] = 1.0
            elif call in ("S", "SUSCEPTIBLE"):
                out[drug][sid] = 0.0
            elif count_i_as_r and call in ("I", "INTERMEDIATE"):
                out[drug][sid] = 1.0
    return dict(out)


def export_sa_and_audits():
    t0 = time.monotonic()
    saudi_root = V6 / "saudi-external"
    pb = V6 / "public-benchmarks"
    build_mash_clusters = _build_mash_clusters_inline
    parse_saudi_ast = _parse_saudi_ast_inline

    pack_14 = saudi_root / "public-models/sa-public-ext14-pack.json"
    pack = json.loads(pack_14.read_text())
    train_ids = sorted(pack["sample_events"].keys())
    train_set = set(train_ids)
    subtypes_v9 = pack.get("feature_subtypes", {})
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")

    # --- Public SA ---
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc_pub = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc_pub.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)
    cl_pub, _, _ = mash_clusters_fixed(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    min_d_pub = compute_min_mash_to_train(pb / "features/train_to_heldout.tsv.gz", train_set, held_qc_set)

    # Raw BV-BRC upstream exclusion accounting for Public SA
    drugs_pub11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_pub12 = ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    pub_raw_seen = {d: defaultdict(set) for d in drugs_pub12}
    pub_raw_rows_per_drug = Counter()
    pub_raw_other_pheno = {d: Counter() for d in drugs_pub12}
    pub_labels = defaultdict(dict)
    pmids = defaultdict(set)
    with (V6 / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            for tok in str(r.get("PMID") or r.get("PubMed") or "").replace(";", ",").split(","):
                tok = tok.strip()
                if tok:
                    pmids[gid].add(tok)
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            if ab not in drugs_pub12:
                continue
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            pub_raw_rows_per_drug[ab] += 1
            if ph in ("resistant", "susceptible"):
                val = 1.0 if ph == "resistant" else 0.0
                pub_raw_seen[ab][gid].add(val)
                pub_labels[gid][ab] = val
            else:
                pub_raw_other_pheno[ab][ph or "blank"] += 1

    pub_upstream = {}
    for d in drugs_pub12:
        n_scored = sum(1 for g in held_qc_ids if d in pub_labels[g])
        n_conf = sum(1 for g, vs in pub_raw_seen[d].items() if len(vs) > 1)
        n_dup_rows = pub_raw_rows_per_drug[d] - len(pub_raw_seen[d]) - sum(pub_raw_other_pheno[d].values())
        pub_upstream[d] = {
            "cohort_qc_genomes": len(held_qc_ids),
            "raw_rows_in_qc_genomes": pub_raw_rows_per_drug[d],
            "n_scored": n_scored,
            "n_untested_in_qc": len(held_qc_ids) - n_scored,
            "n_non_binary_rows": dict(pub_raw_other_pheno[d]),
            "n_discordant_overwritten_genomes": n_conf,
            "n_extra_duplicate_binary_rows": max(0, n_dup_rows),
        }

    pub_y11 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub11}
    pub_y12 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub12}

    pub_callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    pub_tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    pub_amrgnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())
    v9_do_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_pub = _alias_meth(json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_do_nr_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_nr_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_kg_only_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v8_nokg_pub = _alias_meth(json.loads((CK / "saureus_v8/output/mechanistic_no_kg/heldout_preds_fp64.json").read_text())["cal"])
    v8_nr_pub = _alias_meth(json.loads((CK / "saureus_v8/output/mechanistic_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v8_full_pub = _alias_meth(json.loads((CK / "saureus_v8/output/mechanistic_full/heldout_preds_fp64.json").read_text())["cal"])

    cat_calls_pub = pub_callers["catalogue_v7_clsi_meca"].get("calls", {})
    cat_probs_pub = pub_callers["catalogue_v7_clsi_meca"]["probs"]

    def _build_pub_dual(vp):
        dual = {}
        for d in drugs_pub12:
            dual[d] = {}
            for g in held_qc_ids:
                pc = cat_probs_pub.get(d, {}).get(g)
                pv = vp.get(d, {}).get(g)
                cc = cat_calls_pub.get(d, {}).get(g)
                if d == "cefoxitin" and pc is not None:
                    dual[d][g] = pc
                elif pc is not None and pv is not None:
                    dual[d][g] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][g] = pv
                elif pc is not None:
                    dual[d][g] = pc
        return dual

    pub_probs = {
        "v9_sio_do_full_cal": v9_do_pub,
        "v9_sio_kg_only_full_cal": v9_kg_pub,
        "v9_sio_do_no_rgcn_cal": v9_do_nr_pub,
        "v9_sio_kg_only_no_rgcn_cal": v9_kg_nr_pub,
        "v9_dual_sio_do_full": _build_pub_dual(v9_do_pub),
        "v9_dual_kg_only_full": _build_pub_dual(v9_kg_pub),
        "v8_mechanistic_no_kg_cal": v8_nokg_pub,
        "v8_mechanistic_no_rgcn_cal": v8_nr_pub,
        "v8_dual_full": _build_pub_dual(v8_full_pub),
        "card_rgi_6_0_8_filtered": _alias_meth(pub_callers["card_rgi_6_0_8_filtered"]["probs"]),
        "amrfinder_4_2_7_raw_rules": _alias_meth(pub_callers["amrfinder_4_2_7_raw_rules"]["probs"]),
        "fistarol_copynum_gbt": _alias_meth(pub_tabular["models_14drug"]["fistarol_copy_number_gbt"]),
        "amr_gnn_inductive": _alias_meth(pub_amrgnn["models_14drug"]["amr_gnn_inductive"]),
    }

    # --- Saudi SA ---
    qc_pass_ids_list = []
    n_saudi_qc_fail = 0
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids_list.append(r["sample_id"])
            else:
                n_saudi_qc_fail += 1
    qc_pass_ids_list = sorted(qc_pass_ids_list)
    qc_pass_set = set(qc_pass_ids_list)
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_set, count_i_as_r=False)
    saudi_eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", saudi_eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        first_v = next(iter(clusters_qc.values()))
        cl_saudi = {s: str(ci) for ci, mems in clusters_qc.items() for s in mems} if isinstance(first_v, (list, set, tuple)) else {k: str(v) for k, v in clusters_qc.items()}
    else:
        cl_saudi = {s: str(ci) for ci, mems in enumerate(clusters_qc) for s in mems}
    min_d_sau = compute_min_mash_to_train(saudi_root / "features/public_to_saudi.tsv", train_set, set(saudi_eval_ids))

    # Raw Saudi AST exclusion accounting per drug (including I, blank/NA, QC-failed)
    all_saudi_drugs = list(DRUGS_PANEL_B12) + list(DRUGS_SPEC_ONLY)
    saudi_raw_qc_pass = {d: Counter() for d in all_saudi_drugs}
    saudi_raw_qc_fail = {d: Counter() for d in all_saudi_drugs}
    with (saudi_root / "eval-locked/saudi_ast.tsv").open() as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            toks = ln.rstrip("\n").split("\t")
            row = dict(zip(hdr, toks))
            sid = row.get("sample_id", "")
            in_qc = sid in qc_pass_set
            for d in all_saudi_drugs:
                if d in row:
                    val = (row[d] or "").strip().upper() or "NA"
                    if in_qc:
                        saudi_raw_qc_pass[d][val] += 1
                    else:
                        saudi_raw_qc_fail[d][val] += 1
    saudi_upstream = {}
    for d in all_saudi_drugs:
        c_ok = saudi_raw_qc_pass[d]
        n_scored = len(y_qc.get(d, {}))
        saudi_upstream[d] = {
            "cohort_ast_labeled_qc": len(saudi_eval_ids),
            "cohort_all_qc": len(qc_pass_ids_list),
            "n_qc_failed_assemblies": n_saudi_qc_fail,
            "n_scored": n_scored,
            "raw_counts_in_qc_pass": dict(c_ok),
            "n_intermediate_excluded": c_ok.get("I", 0),
            "n_missing_in_ast_cohort": len(saudi_eval_ids) - n_scored - c_ok.get("I", 0),
        }

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    sa_kg_sau = json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    callers_sau = json.loads((saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    tabular_sau = json.loads((saudi_root / "predictions/saudi_tabular_sota.json").read_text())["models_14drug"]
    amrgnn_sau = json.loads((saudi_root / "predictions/saudi_amr_gnn.json").read_text())["models_14drug"]
    v6_sau = json.loads((saudi_root / "predictions/saudi_neural_v6_v5_fp64.json").read_text())["models_14drug"]

    saudi_probs = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_kg_only_full_cal": sa_kg_sau["cal"],
        "v9_sio_do_no_rgcn_cal": frozen_saudi["v9_sio_do_no_rgcn_cal"],
        "v9_sio_kg_only_no_rgcn_cal": frozen_saudi["v9_sio_kg_only_no_rgcn_cal"],
        "v9_sio_do_no_curated_cal": frozen_saudi["v9_sio_do_no_curated_cal"],
        "v9_sio_do_shuffled_cal": frozen_saudi["v9_sio_do_shuffled_cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": sa_kg_sau["dual"],
        "v8_mechanistic_full_cal": frozen_saudi["v8_mechanistic_full_cal"],
        "v6_no_kg_cal": _alias_trim(v6_sau["v6_ext14_mechanistic_no_kg_cal"]),
        "card_rgi_6_0_8_filtered": callers_sau["card_rgi_6_0_8_filtered"]["probs"],
        "amrfinder_4_2_7_raw_rules": callers_sau["amrfinder_4_2_7_raw_rules"]["probs"],
        "resfinder_abricate_90": callers_sau["resfinder_abricate_90"]["probs"],
        "catalogue_18drug_clsi_meca": callers_sau["catalogue_18drug_clsi_meca"]["probs"],
        "fistarol_ext14_presence_gbt": _alias_trim(tabular_sau["fistarol_ext14_presence_gbt"]),
        "amr_gnn_inductive": _alias_trim(amrgnn_sau["amr_gnn_ext14_inductive"]),
    }

    # Reconcile Saudi catalogue F1: uniform p >= 0.5 vs called-only (excluding no_call)
    cat_calls_sau = callers_sau["catalogue_18drug_clsi_meca"]["calls"]
    cat_probs_sau = callers_sau["catalogue_18drug_clsi_meca"]["probs"]
    cat_f1_recon = {}
    for pkey, dlist in (("11d", DRUGS_PANEL_B11_CLEAN), ("12d", DRUGS_PANEL_B12)):
        f1_ge, f1_called_only, n_nocall = [], [], 0
        for d in dlist:
            s_ok = [s for s in y_qc[d] if s in cat_probs_sau.get(d, {})]
            yt = np.array([y_qc[d][s] for s in s_ok])
            yp = np.array([cat_probs_sau[d][s] for s in s_ok])
            f1_ge.append(float(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0)))
            s_cal = [s for s in s_ok if cat_calls_sau.get(d, {}).get(s) in ("R", "S")]
            n_nocall += len(s_ok) - len(s_cal)
            if s_cal:
                yc = np.array([y_qc[d][s] for s in s_cal])
                pc = np.array([1 if cat_calls_sau[d][s] == "R" else 0 for s in s_cal])
                f1_called_only.append(float(f1_score(yc, pc, zero_division=0)))
        cat_f1_recon[pkey] = {
            "macro_f1_uniform_p_ge_0_5": round(float(np.mean(f1_ge)), 4),
            "macro_f1_called_only": round(float(np.mean(f1_called_only)), 4),
            "n_no_call_in_panel": n_nocall,
        }

    # --- Per-seed predictions for Public SA & Saudi SA (circuit vs graph-only) ---
    pub_feats = json.loads((pb / "features/pub_heldout_amrfinder_features.json").read_text())
    pub_rec = pub_feats.get("records", pub_feats)
    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    saudi_rec = saudi_feats_raw.get("records", saudi_feats_raw)
    samples_pub = [{"events": extract_saudi_events(pub_rec[g], subtypes_v9)} for g in held_qc_ids]
    samples_sau = [{"events": extract_saudi_events(saudi_rec[s], subtypes_v9)} for s in saudi_eval_ids]
    seed_arms = [
        ("v9_sio_do_full", CK / "v9_sio_do/sa/v9_sio_do_full", True),
        ("v9_sio_kg_only_full", CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full", False),
    ]
    for arm_name, arm_dir, use_do in seed_arms:
        ck0 = torch.load(arm_dir / "seed-0.pt", map_location="cpu", weights_only=False)
        dnames, diris, temps = ck0["drug_names"], ck0["drug_iris"], ck0["calibration_temperatures"]
        prior = compile_kg_prior(kg_v9, diris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        for sd in (0, 1, 2):
            ck = torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False)
            lp = predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples_pub)
            ls = predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples_sau)
            p_pub = {}
            p_sau = {}
            for di, dn in enumerate(dnames):
                t_opt = float(temps.get(dn, 1.0))
                pr_p = 1.0 / (1.0 + np.exp(-np.clip(lp[:, di] / t_opt, -40.0, 40.0)))
                pr_s = 1.0 / (1.0 + np.exp(-np.clip(ls[:, di] / t_opt, -40.0, 40.0)))
                p_pub[dn] = {held_qc_ids[i]: float(pr_p[i]) for i in range(len(held_qc_ids))}
                p_sau[dn] = {saudi_eval_ids[i]: float(pr_s[i]) for i in range(len(saudi_eval_ids))}
            pub_probs[f"{arm_name}_s{sd}"] = _alias_meth(p_pub)
            saudi_probs[f"{arm_name}_s{sd}"] = _alias_trim(p_sau)

    # Export lossless Public SA & Saudi SA archives
    brad_ids = sorted(g for g in held_qc_ids if "26686880" in pmids[g])
    kum_ids = sorted(g for g in held_qc_ids if "32025709" in pmids[g])
    drugs_bradley = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_kumar = ["ciprofloxacin", "erythromycin", "fusidic_acid", "gentamicin", "rifampicin", "tetracycline"]
    drugs_fistarol = ["ciprofloxacin", "clindamycin", "erythromycin", "methicillin", "oxacillin"]

    pub_split_manifest = {
        "train_id_hashes": sorted(_hash_id(g) for g in train_ids),
        "eval_id_hashes": sorted(_hash_id(g) for g in held_qc_ids),
    }
    saudi_split_manifest = {
        "train_id_hashes": sorted(_hash_id(g) for g in train_ids),
        "eval_id_hashes": sorted(_hash_id(s) for s in saudi_eval_ids),
    }
    _write_gz_json(ARCHIVE_DIR / "sa_public_eval.json.gz", {
        "cohort": "sa_public",
        "drugs_11d": drugs_pub11,
        "drugs_12d": drugs_pub12,
        "qc_ids": held_qc_ids,
        "clusters": {g: str(cl_pub[g]) for g in held_qc_ids},
        "min_mash_to_train": {g: float(min_d_pub[g]) for g in held_qc_ids if g in min_d_pub},
        "subpanels": {
            "bradley_2015": {"ids": brad_ids, "drugs": drugs_bradley},
            "kumar_2020": {"ids": kum_ids, "drugs": drugs_kumar},
            "fistarol_5d": {"ids": held_qc_ids, "drugs": drugs_fistarol},
        },
        "split_manifest": pub_split_manifest,
        "labels": pub_y12,
        "probs": {m: _clean_probs({d: {g: pm[d][g] for g in pub_y12[d] if g in pm.get(d, {})} for d in drugs_pub12}) for m, pm in pub_probs.items()},
    })
    _write_gz_json(ARCHIVE_DIR / "sa_saudi_eval.json.gz", {
        "cohort": "sa_saudi",
        "drugs_11d": list(DRUGS_PANEL_B11_CLEAN),
        "drugs_12d": list(DRUGS_PANEL_B12),
        "drugs_lastline": list(DRUGS_SPEC_ONLY),
        "eval_ids": saudi_eval_ids,
        "clusters": {s: str(cl_saudi[s]) for s in saudi_eval_ids},
        "min_mash_to_train": {s: float(min_d_sau[s]) for s in saudi_eval_ids if s in min_d_sau},
        "split_manifest": saudi_split_manifest,
        "labels": {d: y_qc.get(d, {}) for d in all_saudi_drugs},
        "catalogue_calls": {d: {s: cat_calls_sau[d][s] for s in y_qc.get(d, {}) if s in cat_calls_sau.get(d, {})} for d in all_saudi_drugs if d in cat_calls_sau},
        "probs": {m: _clean_probs({d: {s: pm[d][s] for s in y_qc.get(d, {}) if s in pm.get(d, {})} for d in all_saudi_drugs if d in pm}) for m, pm in saudi_probs.items()},
    })

    # --- Lossless SA ELK ablation archive ---
    elk_sa_dir = OUT / "elk_ablation_sa"
    sa_elk_pub = {
        "v9_sio_do_full_cal": v9_do_pub,
        "sa_asserted_kg_full_circuit_cal": _alias_meth(json.loads((elk_sa_dir / "sa_asserted_kg_full_circuit/heldout_preds_fp64.json").read_text())["cal"]),
        "sa_asserted_no_elk_cal": _alias_meth(json.loads((elk_sa_dir / "sa_asserted_no_elk/heldout_preds_fp64.json").read_text())["cal"]),
    }
    # Score Saudi for SA ELK ablation from checkpoints (same exact function as run_r3_elk_ablation_sa.py)
    sa_elk_sau = {"v9_sio_do_full_cal": saudi_probs["v9_sio_do_full_cal"]}
    priors_sa_elk = torch.load(elk_sa_dir / "sa_elk_ablation_priors.pt", map_location="cpu", weights_only=False)["priors"]
    for aname in ("sa_asserted_kg_full_circuit", "sa_asserted_no_elk"):
        ck0 = torch.load(elk_sa_dir / aname / "seed-0.pt", map_location="cpu", weights_only=False)
        dnames, temps = ck0["drug_names"], ck0["calibration_temperatures"]
        prior_e = priors_sa_elk[aname]
        logits_acc = np.zeros((len(saudi_eval_ids), len(dnames)), dtype=np.float64)
        for sd in (0, 1, 2):
            ck = torch.load(elk_sa_dir / aname / f"seed-{sd}.pt", map_location="cpu", weights_only=False)
            logits_acc += predict_fp64(ck["state_dict"], prior_e, ck["raw_vocab"], samples_sau)
        logits_acc /= 3.0
        pm = {}
        for di, dn in enumerate(dnames):
            t_opt = float(temps.get(dn, 1.0))
            pr = 1.0 / (1.0 + np.exp(-np.clip(logits_acc[:, di] / t_opt, -40.0, 40.0)))
            pm[dn] = {saudi_eval_ids[i]: float(pr[i]) for i in range(len(saudi_eval_ids))}
        sa_elk_sau[f"{aname}_cal"] = _alias_trim(pm)

    _write_gz_json(ARCHIVE_DIR / "sa_elk_ablation_eval.json.gz", {
        "cohort": "sa_elk_ablation",
        "precision": "lossless_float64",
        "public": {
            "drugs_11d": drugs_pub11,
            "drugs_12d": drugs_pub12,
            "clusters": {g: str(cl_pub[g]) for g in held_qc_ids},
            "labels": pub_y12,
            "probs": {m: _clean_probs({d: {g: pm[d][g] for g in pub_y12[d] if g in pm.get(d, {})} for d in drugs_pub12}) for m, pm in sa_elk_pub.items()},
            "split_manifest": pub_split_manifest,
        },
        "saudi": {
            "drugs_11d": list(DRUGS_PANEL_B11_CLEAN),
            "drugs_12d": list(DRUGS_PANEL_B12),
            "clusters": {s: str(cl_saudi[s]) for s in saudi_eval_ids},
            "labels": {d: y_qc.get(d, {}) for d in DRUGS_PANEL_B12},
            "probs": {m: _clean_probs({d: {s: pm[d][s] for s in y_qc.get(d, {}) if s in pm.get(d, {})} for d in DRUGS_PANEL_B12}) for m, pm in sa_elk_sau.items()},
            "split_manifest": saudi_split_manifest,
        },
    })

    print(f"[R3b SA] cat_f1_recon={cat_f1_recon} in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "pub_y11": pub_y11, "pub_y12": pub_y12, "pub_probs": pub_probs, "cl_pub": cl_pub,
        "brad_ids": brad_ids, "drugs_bradley": drugs_bradley,
        "kum_ids": kum_ids, "drugs_kumar": drugs_kumar, "drugs_fistarol": drugs_fistarol,
        "drugs_pub11": drugs_pub11, "drugs_pub12": drugs_pub12,
        "y_qc": y_qc, "saudi_probs": saudi_probs, "cl_saudi": cl_saudi,
        "cat_f1_reconciliation": cat_f1_recon,
        "pub_upstream": pub_upstream, "saudi_upstream": saudi_upstream,
    }


# =============================================================================
# 3. Lossless TB + Epistasis (real labels + LR + 25-case) + WHO v3 audit
# =============================================================================
def export_tb_and_audits():
    t0 = time.monotonic()
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        pack = json.load(f)
    sids = sorted(pack["sample_events"].keys())
    drugs16 = pack["drug_codes"]
    drugs15 = [d for d in drugs16 if d != "OFX"]
    group_of = pack["group_of"]
    fold_of = pack["fold_of"]

    y16 = {d: {s: (1.0 if pack["labels"][s][d] == "R" else 0.0) for s in sids if d in pack["labels"][s]} for d in drugs16}
    probs = {}
    for mname, path in [
        ("v9_sio_do_full", CK / "v9_sio_do/tb/oof_v9_sio_do_full.json"),
        ("v9_sio_kg_only_full", CK / "v9_sio_do/tb/oof_v9_sio_kg_only_full.json"),
        ("v9_sio_do_no_rgcn", CK / "v9_sio_do/tb/oof_v9_sio_do_no_rgcn.json"),
        ("v9_sio_do_no_curated", CK / "v9_sio_do/tb/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/tb/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_kg", CK / "tb/output/oof_mechanistic_no_kg.json"),
    ]:
        probs[mname] = json.loads(path.read_text())["probs"]

    # R3.13: WHO v3 position-level grade pooling & rare variant selection accounting
    var_freq = Counter()
    for s in sids:
        for e in pack["sample_events"][s]:
            if e["feature"].startswith("TBVAR:"):
                var_freq[e["feature"]] += 1
    var_grades = pack.get("var_who_grades", {})
    n_total_tbvar = len(var_freq)
    n_rare_lt3 = sum(1 for v, c in var_freq.items() if c < 3)
    n_rare_lt3_with_grade = sum(1 for v, c in var_freq.items() if c < 3 and v in var_grades)
    n_graded_tbvar = sum(1 for v in var_freq if v in var_grades)
    # Count unique (locus, pos) that map to multiple distinct TBVAR alleles
    pos_to_vars = defaultdict(list)
    for v in var_grades:
        rest = v.split(":", 1)[1]
        loc, coord = rest.split("|", 1)
        pos_to_vars[(loc, coord.split(":", 1)[0])].append(v)
    n_multi_allele_graded_pos = sum(1 for vs in pos_to_vars.values() if len(vs) > 1)
    whov3_audit = {
        "n_target_loci": len(pack.get("locus_drugs", {})),
        "n_total_kept_tbvar_tokens": n_total_tbvar,
        "n_graded_tbvar_tokens": n_graded_tbvar,
        "n_rare_lt3_retained_via_whov3_pos": n_rare_lt3,
        "n_rare_lt3_confirmed_in_var_who_grades": n_rare_lt3_with_grade,
        "n_unique_graded_positions": len(pos_to_vars),
        "n_graded_positions_with_multi_alleles": n_multi_allele_graded_pos,
    }

    # Held-out double-mutant epistasis: exact IDs, labels, WHO calls, 25 training-disjoint IDs, AND LR (C=0.5)
    dm_all = sorted(
        s for s in sids
        if any("Rv0678" in e["feature"] for e in pack["sample_events"][s])
        and any(("Rv0676c|LOF" in e["feature"] or "Rv0677c|LOF" in e["feature"]) for e in pack["sample_events"][s])
    )
    dm_set = set(dm_all)
    tr_groups = {str(group_of[s]) for s in sids if s not in dm_set}
    dm_bdq = [s for s in dm_all if "BDQ" in pack["labels"][s]]
    dm_cfz = [s for s in dm_all if "CFZ" in pack["labels"][s]]
    dm_bdq_who_called = [s for s in dm_bdq if pack["who_v2"].get(s, {}).get("BDQ") in ("R", "S")]
    dm_cfz_who_called = [s for s in dm_cfz if pack["who_v2"].get(s, {}).get("CFZ") in ("R", "S")]
    dm_bdq_disjoint_25 = [s for s in dm_bdq if str(group_of[s]) not in tr_groups]

    # Exact L2-LR (C=0.5) on exact same training split as run_tb_epistasis.py
    s_to_i = {s: i for i, s in enumerate(sids)}
    all_ev = sorted({e["feature"] for s in sids for e in pack["sample_events"][s]})
    ev_to_i = {f: i for i, f in enumerate(all_ev)}
    X_sp = lil_matrix((len(sids), len(all_ev)), dtype=np.float32)
    for i, s in enumerate(sids):
        for e in pack["sample_events"][s]:
            X_sp[i, ev_to_i[e["feature"]]] = 1.0
    X_csr = X_sp.tocsr()
    ho_idx = [s_to_i[s] for s in dm_all]

    ep_lr_bdq, ep_lr_cfz = {}, {}
    for dcode, out_map in (("BDQ", ep_lr_bdq), ("CFZ", ep_lr_cfz)):
        tr_idx = [s_to_i[s] for s in sids if s not in dm_set and dcode in pack["labels"][s]]
        y_tr = np.array([1 if pack["labels"][sids[i]][dcode] == "R" else 0 for i in tr_idx])
        clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(X_csr[tr_idx], y_tr)
        p_ho = clf_lr.predict_proba(X_csr[ho_idx])[:, 1]
        for s, pv in zip(dm_all, p_ho):
            out_map[s] = float(pv)

    ep_dir = CK / "v9_sio_do/tb_epistasis"
    ep_probs_bdq = {}
    ep_probs_cfz = {}
    for tag in ("v8_no_curated_nodo", "v8_no_curated_norgcn_nodo", "v9_sio_do_no_curated", "v9_sio_do_no_curated_norgcn"):
        blob = json.loads((ep_dir / f"epistasis_{tag}.json").read_text())
        ep_probs_bdq[tag] = {s: float(blob["heldout_double_mutant_bdq_probs"][s]) for s in dm_bdq}
        ep_probs_cfz[tag] = {s: float(blob["heldout_double_mutant_cfz_probs"][s]) for s in dm_cfz}
    ep_probs_bdq["WHO_v2_official"] = {s: (1.0 if pack["who_v2"].get(s, {}).get("BDQ") == "R" else 0.0) for s in dm_bdq}
    ep_probs_cfz["WHO_v2_official"] = {s: (1.0 if pack["who_v2"].get(s, {}).get("CFZ") == "R" else 0.0) for s in dm_cfz}
    ep_probs_bdq["baseline_l2_logistic"] = {s: ep_lr_bdq[s] for s in dm_bdq}
    ep_probs_cfz["baseline_l2_logistic"] = {s: ep_lr_cfz[s] for s in dm_cfz}

    # Also build TB upstream exclusions from pack metadata
    tb_upstream = {}
    for d in drugs16:
        n_scored = len(y16[d])
        who_c = Counter(pack["who_v2"].get(s, {}).get(d, "NONE") for s in y16[d])
        tb_upstream[d] = {
            "cohort_labeled_isolates": len(sids),
            "n_scored": n_scored,
            "n_untested": len(sids) - n_scored,
            "who_v2_breakdown": dict(who_c),
            "note_upstream_conflicts": "1,659 global UKMYC/DST conflicts masked across all 16 drugs (per-drug raw parquet unavailable on host; upstream pre-pack exclusions unknown)",
        }

    # Export LOSSLESS TB archive!
    sid_to_idx = {s: i for i, s in enumerate(sids)}
    models_tb_save = ["v9_sio_do_full", "v9_sio_kg_only_full", "v9_sio_do_no_rgcn", "v9_sio_do_no_curated", "v9_sio_do_shuffled", "v8_mechanistic_no_kg"]
    tb_archive = {
        "cohort": "tb_cryptic",
        "drugs_16d": drugs16,
        "drugs_cm15": drugs15,
        "n_samples": len(sids),
        "group_of_idx": [str(group_of[s]) for s in sids],
        "fold_of_idx": [int(fold_of[s]) for s in sids],
        "obs": {},
        "epistasis_32": {
            "sids_bdq": dm_bdq,
            "sids_cfz": dm_cfz,
            "idx_of_sid": {s: sid_to_idx[s] for s in sorted(set(dm_bdq) | set(dm_cfz))},
            "who_called_bdq_sids": dm_bdq_who_called,
            "who_called_cfz_sids": dm_cfz_who_called,
            "disjoint_25_bdq_sids": dm_bdq_disjoint_25,
            "clusters": {s: str(group_of[s]) for s in sorted(set(dm_bdq) | set(dm_cfz))},
            "y_bdq": {s: (1.0 if pack["labels"][s]["BDQ"] == "R" else 0.0) for s in dm_bdq},
            "y_cfz": {s: (1.0 if pack["labels"][s]["CFZ"] == "R" else 0.0) for s in dm_cfz},
            "who_raw_bdq": {s: pack["who_v2"].get(s, {}).get("BDQ", "U") for s in dm_bdq},
            "who_raw_cfz": {s: pack["who_v2"].get(s, {}).get("CFZ", "U") for s in dm_cfz},
            "probs_bdq": {m: {s: float(v) for s, v in dm.items()} for m, dm in ep_probs_bdq.items()},
            "probs_cfz": {m: {s: float(v) for s, v in dm.items()} for m, dm in ep_probs_cfz.items()},
        },
    }
    for d in drugs16:
        obs_s = sorted(y16[d].keys())
        tb_archive["obs"][d] = {
            "idx": [sid_to_idx[s] for s in obs_s],
            "y": [int(y16[d][s]) for s in obs_s],
            "who": [1 if pack["who_v2"].get(s, {}).get(d) == "R" else (0 if pack["who_v2"].get(s, {}).get(d) == "S" else -1) for s in obs_s],
            "p": {m: [float(probs[m][d][s]) for s in obs_s] for m in models_tb_save},
        }
    _write_gz_json(ARCHIVE_DIR / "tb_cryptic_eval.json.gz", tb_archive)

    print(f"[R3b TB] whov3={whov3_audit} | disjoint25={len(dm_bdq_disjoint_25)} in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "y16": y16, "probs": probs, "drugs16": drugs16, "drugs15": drugs15, "group_of": group_of,
        "who_v2": pack["who_v2"], "whov3_audit": whov3_audit, "tb_upstream": tb_upstream,
    }


# =============================================================================
# 4. Lossless PA (C=0.5!), HIV-1 (independent XML audit!), Yeast (+fold_of)
# =============================================================================
def export_pa_hiv_yeast_and_audits():
    t0 = time.monotonic()
    # --- PA ---
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    pa_sids = sorted(pa_pack["gids"])
    pa_sid_set = set(pa_sids)
    pa_cl = pa_pack["clusters"]
    pa_fold = pa_pack["fold_of"]
    pa_y = {d: {g: (1.0 if pa_pack["labels"][g][d] == "R" else 0.0) for g in pa_sids if d in pa_pack["labels"][g]} for d in pa_drugs}

    # Exact PA upstream exclusion accounting from raw pa_bvbrc_lab_amr.json!
    pa_raw = json.loads((CK / "paeruginosa/meta/pa_bvbrc_lab_amr.json").read_text())
    pa_raw_all_gids = {d: defaultdict(list) for d in pa_drugs}
    pa_raw_in_qc = {d: defaultdict(list) for d in pa_drugs}
    pa_raw_phenos_all = {d: Counter() for d in pa_drugs}
    pa_raw_phenos_qc = {d: Counter() for d in pa_drugs}
    for r in pa_raw:
        gid = (r.get("genome_id") or "").strip()
        ab = (r.get("antibiotic") or "").strip().lower()
        ph = (r.get("resistant_phenotype") or "").strip()
        if ab not in pa_drugs:
            continue
        pa_raw_phenos_all[ab][ph or "blank"] += 1
        if ph in ("Resistant", "Susceptible"):
            pa_raw_all_gids[ab][gid].append(ph)
        if gid in pa_sid_set:
            pa_raw_phenos_qc[ab][ph or "blank"] += 1
            if ph in ("Resistant", "Susceptible"):
                pa_raw_in_qc[ab][gid].append(ph)
    pa_upstream = {}
    for d in pa_drugs:
        n_scored = len(pa_y[d])
        n_not_completed = sum(1 for g in pa_raw_all_gids[d] if g not in pa_sid_set)
        n_conf_qc = sum(1 for g, ps in pa_raw_in_qc[d].items() if len(set(ps)) > 1)
        n_dup_qc = sum(len(ps) - 1 for ps in pa_raw_in_qc[d].values() if len(ps) > 1)
        n_nonbin_qc = sum(v for k, v in pa_raw_phenos_qc[d].items() if k not in ("Resistant", "Susceptible"))
        n_nonbin_all = sum(v for k, v in pa_raw_phenos_all[d].items() if k not in ("Resistant", "Susceptible"))
        pa_upstream[d] = {
            "raw_rows_all_bvbrc": sum(pa_raw_phenos_all[d].values()),
            "raw_binary_genomes_all_bvbrc": len(pa_raw_all_gids[d]),
            "excluded_incomplete_pipeline_genomes": n_not_completed,
            "n_scored_in_1387": n_scored,
            "n_untested_in_1387": len(pa_sids) - n_scored,
            "n_non_binary_rows_in_1387": n_nonbin_qc,
            "n_non_binary_rows_all": n_nonbin_all,
            "non_binary_breakdown_in_1387": {k: v for k, v in pa_raw_phenos_qc[d].items() if k not in ("Resistant", "Susceptible")},
            "n_conflicting_overwritten_genomes_in_1387": n_conf_qc,
            "n_duplicate_binary_rows_in_1387": n_dup_qc,
        }

    pa_probs = {}
    for mname, path in [
        ("v9_sio_do_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_kg_only_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json"),
        ("v9_sio_do_full", CK / "v9_sio_do/pa/oof_v9_sio_do_full.json"),
        ("v9_sio_kg_only_full", CK / "ismb2027/matched_ablations/pa_v9_sio_kg_only_full/oof_v9_sio_kg_only_full.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/pa/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_kg", CK / "paeruginosa/output/oof_mechanistic_no_kg.json"),
    ]:
        pa_probs[mname] = json.loads(path.read_text())["probs"]
    for cname, gmap in pa_pack["caller_calls"].items():
        pa_probs[cname] = {d: {g: (1.0 if d in gmap.get(g, []) else 0.0) for g in pa_sids} for d in pa_drugs}

    # EXACT C=0.5 L2-LR matching run_r1_remediation_audit.py & Table 2 (R3.2)!
    all_ev = sorted({e["feature"] for g in pa_sids for e in pa_pack["sample_events"][g]})
    ev_i = {e: i for i, e in enumerate(all_ev)}
    g_i = {g: i for i, g in enumerate(pa_sids)}
    X_pa = np.zeros((len(pa_sids), len(all_ev)), dtype=np.float32)
    for i, g in enumerate(pa_sids):
        for e in pa_pack["sample_events"][g]:
            X_pa[i, ev_i[e["feature"]]] = 1.0
    pa_lr = {d: {} for d in pa_drugs}
    pa_rf = {d: {} for d in pa_drugs}
    for d in pa_drugs:
        for outer in range(5):
            tr = [g for g in pa_sids if pa_fold[g] != outer and g in pa_y[d]]
            te = [g for g in pa_sids if pa_fold[g] == outer and g in pa_y[d]]
            if not tr or not te:
                continue
            ytr = np.array([pa_y[d][g] for g in tr])
            Xtr = X_pa[[g_i[g] for g in tr]]
            Xte = X_pa[[g_i[g] for g in te]]
            clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, ytr)
            clf_rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(Xtr, ytr)
            for g, pv in zip(te, clf_lr.predict_proba(Xte)[:, 1]):
                pa_lr[d][g] = float(pv)
            for g, pv in zip(te, clf_rf.predict_proba(Xte)[:, 1]):
                pa_rf[d][g] = float(pv)
    pa_probs["baseline_l2_logistic"] = pa_lr
    pa_probs["baseline_rf"] = pa_rf

    kg_pa, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    pr_pa = compile_kg_prior(kg_pa, [kg_pa["causal_circuit"]["drugs"][d] for d in pa_drugs], mode="mechanistic_no_curated", taxon="NCBITaxon:287", use_do_circuit=True)
    spec_pa = pr_pa["do_circuit_spec"]
    zs_c = MechanisticDoCircuit(spec_pa).double().eval()
    with torch.no_grad():
        d_st = torch.from_numpy(extract_batch_do_state([{"events": pa_pack["sample_events"][g]} for g in pa_sids], spec_pa)).double()
        zs_delta = zs_c(d_st)[:, :, 0].numpy()
    pa_probs["v9_do_zeroshot_only"] = {
        d: {pa_sids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i in range(len(pa_sids))}
        for di, d in enumerate(pa_drugs)
    }

    _write_gz_json(ARCHIVE_DIR / "pa_eval.json.gz", {
        "cohort": "paeruginosa",
        "drugs": pa_drugs,
        "sids": pa_sids,
        "clusters": {g: str(pa_cl[g]) for g in pa_sids},
        "fold_of": {g: int(pa_fold[g]) for g in pa_sids},
        "comparator_hyperparams": {"baseline_l2_logistic": {"C": 0.5, "max_iter": 500}, "baseline_rf": {"n_estimators": 200, "random_state": 42}},
        "labels": pa_y,
        "probs": {m: _clean_probs({d: {g: pm[d][g] for g in pa_y[d] if g in pm.get(d, {})} for d in pa_drugs}) for m, pm in pa_probs.items()},
    })

    # --- HIV-1: lossless archive + independent XML audit (R3.14) + raw upstream accounting (R3.15) ---
    hiv_pack = json.loads((CK / "hiv1/output/hiv1_pack.json").read_text())
    hiv_sids = sorted(hiv_pack["sample_ids"])
    hiv_drugs = hiv_pack["drug_names"]
    hiv_diris = hiv_pack["drug_iris"]
    hiv_fold = hiv_pack["fold_of_sample"]
    raw_dir = CK / "hiv1/raw"
    hiv_samples = parse_hiv_datasets(raw_dir)
    hiv_cl = cluster_sequences_jaccard(hiv_sids, hiv_samples, tau=0.65)
    hiv_y = {dn: {s: (1.0 if hiv_pack["sample_labels"][s][di] == "R" else 0.0) for s in hiv_sids if di in hiv_pack["sample_labels"][s]} for dn, di in zip(hiv_drugs, hiv_diris)}

    # Independent XML audit: version, date, ALL <DRUG>, ALL <RULE>, ALL <CONDITION>, non-SCORE rules, LHS & RHS!
    xml_root = ET.parse(raw_dir / "HIVDB_latest.xml").getroot()
    alg_ver = xml_root.findtext("ALGVERSION") or "unknown"
    alg_date = xml_root.findtext("ALGDATE") or "unknown"
    xml_indep = {
        "alg_version": alg_ver.strip(),
        "alg_date": alg_date.strip(),
        "xml_sha256": hashlib.sha256((raw_dir / "HIVDB_latest.xml").read_bytes()).hexdigest()[:16],
        "n_xml_drug_elements_total": len(xml_root.findall("DRUG")),
        "n_benchmark_drugs_matched": 0,
        "drugs_with_multiple_rules": [],
        "total_rule_blocks_across_24": 0,
        "total_condition_blocks_across_24": 0,
        "condition_blocks_without_score_from": 0,
        "total_items_in_score_from": 0,
        "items_without_arrow": 0,
        "clauses_parsed_lhs_and_rhs": 0,
        "clauses_failed_lhs": 0,
        "clauses_failed_rhs": 0,
        "per_drug": {},
    }
    drug_rules, _ = parse_hivdb_xml(raw_dir / "HIVDB_latest.xml")
    for d_el in xml_root.findall("DRUG"):
        dname = d_el.findtext("NAME", "").strip().replace("/r", "")
        if dname not in HIV_DRUGS:
            continue
        xml_indep["n_benchmark_drugs_matched"] += 1
        rules = d_el.findall(".//RULE")
        conds = d_el.findall(".//RULE/CONDITION")
        xml_indep["total_rule_blocks_across_24"] += len(rules)
        xml_indep["total_condition_blocks_across_24"] += len(conds)
        if len(rules) > 1:
            xml_indep["drugs_with_multiple_rules"].append({"drug": dname, "n_rules": len(rules)})
        d_no_score = d_items = d_no_arr = d_ok = d_bad_l = d_bad_r = 0
        for c_el in conds:
            ct = c_el.text or ""
            m = re.search(r"SCORE\s+FROM\s*\((.*)\)", ct, re.S)
            if not m:
                d_no_score += 1
                continue
            body = m.group(1)
            items, buf, depth = [], [], 0
            for ch in body:
                if ch == "(":
                    depth += 1; buf.append(ch)
                elif ch == ")":
                    depth -= 1; buf.append(ch)
                elif ch == "," and depth == 0:
                    items.append("".join(buf).strip()); buf = []
                else:
                    buf.append(ch)
            if buf:
                items.append("".join(buf).strip())
            for it in items:
                if not it:
                    continue
                m_max = re.fullmatch(r"MAX\s*\((.*)\)", it, re.S)
                sub_items = [s.strip() for s in m_max.group(1).split(",")] if m_max else [it]
                for si in sub_items:
                    d_items += 1
                    if "=>" not in si:
                        d_no_arr += 1
                        continue
                    lhs, rhs = si.split("=>", 1)
                    parts = [p.strip() for p in re.split(r"\bAND\b", lhs) if p.strip()]
                    lhs_ok = bool(parts) and all(bool(re.fullmatch(r"(\d+)([A-Za-z_~*#-]+)", p)) for p in parts)
                    try:
                        float(rhs.strip())
                        rhs_ok = True
                    except ValueError:
                        rhs_ok = False
                    if lhs_ok and rhs_ok:
                        d_ok += 1
                    else:
                        if not lhs_ok:
                            d_bad_l += 1
                        if not rhs_ok:
                            d_bad_r += 1
        xml_indep["condition_blocks_without_score_from"] += d_no_score
        xml_indep["total_items_in_score_from"] += d_items
        xml_indep["items_without_arrow"] += d_no_arr
        xml_indep["clauses_parsed_lhs_and_rhs"] += d_ok
        xml_indep["clauses_failed_lhs"] += d_bad_l
        xml_indep["clauses_failed_rhs"] += d_bad_r

        # Pre-calibration raw score Spearman vs measured FC and raw AUROC vs binary FC >= 3.5!
        grps = drug_rules.get(dname, [])
        obs_s = [s for s in hiv_sids if dname in hiv_samples[s]["fc"]]
        raw_sc = np.array([score_hivdb_isolate(hiv_samples[s]["pos_aas"], grps) for s in obs_s], dtype=np.float64)
        fcs = np.array([hiv_samples[s]["fc"][dname] for s in obs_s], dtype=np.float64)
        ybin = (fcs >= HIV_FC_CUTOFF).astype(np.float64)
        rho = float(spearmanr(raw_sc, fcs).statistic) if np.std(raw_sc) > 0 and np.std(fcs) > 0 else float("nan")
        raw_auc = float(roc_auc_score(ybin, raw_sc)) if len(np.unique(ybin)) == 2 else float("nan")
        xml_indep["per_drug"][dname] = {
            "n_rules": len(rules),
            "n_conditions": len(conds),
            "items": d_items,
            "parsed_ok": d_ok,
            "failed_lhs": d_bad_l,
            "failed_rhs": d_bad_r,
            "raw_score_spearman_vs_fc": round(rho, 4) if math.isfinite(rho) else None,
            "raw_score_auroc_vs_bin": round(raw_auc, 4) if math.isfinite(raw_auc) else None,
            "n_distinct_raw_scores": int(len(np.unique(raw_sc))),
        }

    # Raw HIV PhenoSense upstream counts
    hiv_upstream = {}
    for d in hiv_drugs:
        gene = HIV_DRUGS[d][3]
        n_gene_entries = sum(1 for s in hiv_sids if hiv_samples[s]["gene"] == gene)
        n_scored = len(hiv_y[d])
        hiv_upstream[d] = {
            "gene_entries_in_file": n_gene_entries,
            "n_scored": n_scored,
            "n_missing_fc_in_gene_file": n_gene_entries - n_scored,
        }

    hiv_probs = {}
    for p in sorted((CK / "hiv1/output").glob("oof_*.json")):
        d = json.loads(p.read_text())
        hiv_probs[f"v8_{d['mode']}"] = d["probs"]
    hivdb_cal = {d: {} for d in hiv_drugs}
    hiv_lr = {d: {} for d in hiv_drugs}
    for d in hiv_drugs:
        grps = drug_rules.get(d, [])
        raw_sc = {s: score_hivdb_isolate(hiv_samples[s]["pos_aas"], grps) for s in hiv_sids if d in hiv_samples[s]["fc"]}
        for outer in range(5):
            tr_s = [s for s in hiv_sids if hiv_fold[s] != outer and d in hiv_samples[s]["fc"]]
            te_s = [s for s in hiv_sids if hiv_fold[s] == outer and d in hiv_samples[s]["fc"]]
            if not tr_s or not te_s:
                continue
            ytr = np.array([1 if hiv_samples[s]["fc"][d] >= HIV_FC_CUTOFF else 0 for s in tr_s])
            Xtr_h = np.array([[raw_sc[s]] for s in tr_s])
            Xte_h = np.array([[raw_sc[s]] for s in te_s])
            if len(np.unique(ytr)) < 2:
                for s in te_s:
                    hivdb_cal[d][s] = float(ytr.mean()); hiv_lr[d][s] = float(ytr.mean())
                continue
            clf_h = LogisticRegression(C=1.0, max_iter=500).fit(Xtr_h, ytr)
            for s, pv in zip(te_s, clf_h.predict_proba(Xte_h)[:, 1]):
                hivdb_cal[d][s] = float(pv)
            cnt = defaultdict(int)
            for s in tr_s:
                for m in hiv_samples[s]["muts"]:
                    cnt[m] += 1
            vocab = sorted(m for m, c in cnt.items() if c >= 2)
            vidx = {m: i for i, m in enumerate(vocab)}
            Xtr = np.zeros((len(tr_s), max(1, len(vocab))), dtype=np.float32)
            Xte = np.zeros((len(te_s), max(1, len(vocab))), dtype=np.float32)
            for i, s in enumerate(tr_s):
                for m in hiv_samples[s]["muts"]:
                    if m in vidx:
                        Xtr[i, vidx[m]] = 1.0
            for i, s in enumerate(te_s):
                for m in hiv_samples[s]["muts"]:
                    if m in vidx:
                        Xte[i, vidx[m]] = 1.0
            clf_lr = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
            for s, pv in zip(te_s, clf_lr.predict_proba(Xte)[:, 1]):
                hiv_lr[d][s] = float(pv)
    hiv_probs["hivdb_9_8_calibrated"] = hivdb_cal
    hiv_probs["baseline_l2_logistic"] = hiv_lr

    hiv_save_models = ["v8_mechanistic_full", "v8_mechanistic_no_kg", "v8_mechanistic_shuffled", "hivdb_9_8_calibrated", "baseline_l2_logistic"]
    _write_gz_json(ARCHIVE_DIR / "hiv1_eval.json.gz", {
        "cohort": "hiv1",
        "drugs": hiv_drugs,
        "sids": hiv_sids,
        "clusters": {s: str(hiv_cl[s]) for s in hiv_sids},
        "fold_of": {s: int(hiv_fold[s]) for s in hiv_sids},
        "labels": hiv_y,
        "probs": {m: _clean_probs({d: {s: hiv_probs[m][d][s] for s in hiv_y[d] if s in hiv_probs[m].get(d, {})} for d in hiv_drugs}) for m in hiv_save_models},
    })

    # --- Yeast: enrich existing fold-internal archive with fold_of + upstream NA counts ---
    fungi_pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    yeast_arch = json.loads(gzip.open(OUT / "eval_archive/yeast_fold_internal_eval.json.gz", "rt").read())
    yeast_arch["fold_of"] = {s: int(fungi_pack["fold_of"][s]) for s in yeast_arch["sids"]}
    _write_gz_json(ARCHIVE_DIR / "yeast_fold_internal_eval.json.gz", yeast_arch)
    yeast_upstream = {}
    for d in yeast_arch["drugs"]:
        n_scored = len(yeast_arch["labels"][d])
        yeast_upstream[d] = {
            "cohort_strains": len(yeast_arch["sids"]),
            "n_scored": n_scored,
            "n_missing_na": len(yeast_arch["sids"]) - n_scored,
        }

    print(f"[R3b PA+HIV+Yeast] HIVDB ver={alg_ver} date={alg_date} ok={xml_indep['clauses_parsed_lhs_and_rhs']}/{xml_indep['total_items_in_score_from']} in {time.monotonic()-t0:.1f}s", flush=True)
    return {
        "pa_y": pa_y, "pa_probs": pa_probs, "pa_drugs": pa_drugs, "pa_cl": pa_cl,
        "pa_upstream": pa_upstream, "hiv_upstream": hiv_upstream, "yeast_upstream": yeast_upstream,
        "hivdb_xml_independent_audit": xml_indep,
    }


# =============================================================================
# 5. R3.10+R3.11 Complete 18-contrast matched family + R3.12 coding sensitivity
# =============================================================================
def audit_contrasts_and_coding(sa_ctx, tb_ctx, pa_ctx):
    t0 = time.monotonic()
    # Complete 18-contrast matched circuit-vs-graph family
    pub_y11, pub_y12, pub_p, cl_pub = sa_ctx["pub_y11"], sa_ctx["pub_y12"], sa_ctx["pub_probs"], sa_ctx["cl_pub"]
    y_sau, sau_p, cl_sau = sa_ctx["y_qc"], sa_ctx["saudi_probs"], sa_ctx["cl_saudi"]
    d11_s, d12_s = list(DRUGS_PANEL_B11_CLEAN), list(DRUGS_PANEL_B12)

    def _sub_y(ymap, id_set, dlist):
        return {d: {g: ymap[d][g] for g in ymap[d] if g in id_set} for d in dlist}

    # All 18 available matched circuit-minus-graph pairs across all cohorts/panels!
    specs = [
        ("sa_pub_11d_full", "Public SA 11D (full, R-GCN)", pub_y11, pub_p["v9_sio_do_full_cal"], pub_p["v9_sio_kg_only_full_cal"], sa_ctx["drugs_pub11"], cl_pub, True),
        ("sa_pub_11d_norgcn", "Public SA 11D (no R-GCN)", pub_y11, pub_p["v9_sio_do_no_rgcn_cal"], pub_p["v9_sio_kg_only_no_rgcn_cal"], sa_ctx["drugs_pub11"], cl_pub, True),
        ("sa_pub_11d_hybrid", "Public SA 11D (hybrid)", pub_y11, pub_p["v9_dual_sio_do_full"], pub_p["v9_dual_kg_only_full"], sa_ctx["drugs_pub11"], cl_pub, True),
        ("sa_pub_12d_full", "Public SA 12D (full, R-GCN)", pub_y12, pub_p["v9_sio_do_full_cal"], pub_p["v9_sio_kg_only_full_cal"], sa_ctx["drugs_pub12"], cl_pub, True),
        ("sa_pub_12d_norgcn", "Public SA 12D (no R-GCN)", pub_y12, pub_p["v9_sio_do_no_rgcn_cal"], pub_p["v9_sio_kg_only_no_rgcn_cal"], sa_ctx["drugs_pub12"], cl_pub, False),
        ("sa_pub_12d_hybrid", "Public SA 12D (hybrid)", pub_y12, pub_p["v9_dual_sio_do_full"], pub_p["v9_dual_kg_only_full"], sa_ctx["drugs_pub12"], cl_pub, True),
        ("sa_pub_bradley", "Public SA Bradley 2015 (10D)", _sub_y(pub_y11, set(sa_ctx["brad_ids"]), sa_ctx["drugs_bradley"]), pub_p["v9_sio_do_full_cal"], pub_p["v9_sio_kg_only_full_cal"], sa_ctx["drugs_bradley"], cl_pub, True),
        ("sa_pub_kumar", "Public SA Gladstone 2020 (6D)", _sub_y(pub_y11, set(sa_ctx["kum_ids"]), sa_ctx["drugs_kumar"]), pub_p["v9_sio_do_full_cal"], pub_p["v9_sio_kg_only_full_cal"], sa_ctx["drugs_kumar"], cl_pub, True),
        ("sa_pub_fistarol", "Public SA Fistarol subset (5D)", {d: pub_y11[d] for d in sa_ctx["drugs_fistarol"]}, pub_p["v9_sio_do_full_cal"], pub_p["v9_sio_kg_only_full_cal"], sa_ctx["drugs_fistarol"], cl_pub, True),
        ("sa_sau_11d_full", "Saudi SA 11D (full, R-GCN)", {d: y_sau[d] for d in d11_s}, sau_p["v9_sio_do_full_cal"], sau_p["v9_sio_kg_only_full_cal"], d11_s, cl_sau, True),
        ("sa_sau_11d_norgcn", "Saudi SA 11D (no R-GCN)", {d: y_sau[d] for d in d11_s}, sau_p["v9_sio_do_no_rgcn_cal"], sau_p["v9_sio_kg_only_no_rgcn_cal"], d11_s, cl_sau, True),
        ("sa_sau_11d_hybrid", "Saudi SA 11D (hybrid)", {d: y_sau[d] for d in d11_s}, sau_p["v9_dual_sio_do_full"], sau_p["v9_dual_kg_only_full"], d11_s, cl_sau, False),
        ("sa_sau_12d_full", "Saudi SA 12D (full, R-GCN)", {d: y_sau[d] for d in d12_s}, sau_p["v9_sio_do_full_cal"], sau_p["v9_sio_kg_only_full_cal"], d12_s, cl_sau, True),
        ("sa_sau_12d_norgcn", "Saudi SA 12D (no R-GCN)", {d: y_sau[d] for d in d12_s}, sau_p["v9_sio_do_no_rgcn_cal"], sau_p["v9_sio_kg_only_no_rgcn_cal"], d12_s, cl_sau, False),
        ("sa_sau_12d_hybrid", "Saudi SA 12D (hybrid)", {d: y_sau[d] for d in d12_s}, sau_p["v9_dual_sio_do_full"], sau_p["v9_dual_kg_only_full"], d12_s, cl_sau, True),
        ("tb_16d_full", "TB 16D (full)", tb_ctx["y16"], tb_ctx["probs"]["v9_sio_do_full"], tb_ctx["probs"]["v9_sio_kg_only_full"], tb_ctx["drugs16"], tb_ctx["group_of"], True),
        ("pa_13d_no_cur", "PA 13D (no curated)", pa_ctx["pa_y"], pa_ctx["pa_probs"]["v9_sio_do_no_curated"], pa_ctx["pa_probs"]["v9_sio_kg_only_no_curated"], pa_ctx["pa_drugs"], pa_ctx["pa_cl"], True),
        ("pa_13d_full", "PA 13D (full)", pa_ctx["pa_y"], pa_ctx["pa_probs"]["v9_sio_do_full"], pa_ctx["pa_probs"]["v9_sio_kg_only_full"], pa_ctx["pa_drugs"], pa_ctx["pa_cl"], True),
    ]
    family = {}
    for key, label, ymap, p1, p2, dlist, clmap, in_fig2b_orig in specs:
        r = _boot_contrast_with_simultaneous(ymap, p1, p2, dlist, clmap, n_boot=20000, bonf_ks=(15, 18))
        r["label"] = label
        r["in_orig_15"] = in_fig2b_orig
        # Single-drug cefoxitin share if 12D SA
        if "cefoxitin" in r["per_drug_diff"]:
            tot = sum(r["per_drug_diff"].values())
            r["cefoxitin_share_pct"] = round(100.0 * r["per_drug_diff"]["cefoxitin"] / tot, 1) if abs(tot) > 1e-12 else None
        family[key] = r

    # R3.12: Catalogue binary coding sensitivity ({0/1}, {0.05/0.95}, {0.10/0.90})
    coding_sens = {}

    def _recode_binary(pmap, dlist, lo, hi):
        return {d: {s: (hi if v >= 0.5 else lo) for s, v in pmap.get(d, {}).items()} for d in dlist}

    tb_y_cm15 = {
        d: {s: tb_ctx["y16"][d][s] for s in tb_ctx["y16"][d] if tb_ctx["who_v2"].get(s, {}).get(d) in ("R", "S")}
        for d in tb_ctx["drugs15"]
    }
    tb_who_raw = {
        d: {s: (1.0 if tb_ctx["who_v2"][s][d] == "R" else 0.0) for s in tb_y_cm15[d]}
        for d in tb_ctx["drugs15"]
    }
    cases = [
        ("sa_pub_11d_card", pub_y11, pub_p["v9_sio_do_full_cal"], pub_p["card_rgi_6_0_8_filtered"], sa_ctx["drugs_pub11"], cl_pub, "0.05/0.95"),
        ("sa_sau_11d_card", {d: y_sau[d] for d in d11_s}, sau_p["v9_sio_do_full_cal"], sau_p["card_rgi_6_0_8_filtered"], d11_s, cl_sau, "0.05/0.95"),
        ("sa_sau_11d_amrf", {d: y_sau[d] for d in d11_s}, sau_p["v9_sio_do_full_cal"], sau_p["amrfinder_4_2_7_raw_rules"], d11_s, cl_sau, "0.05/0.95"),
        ("tb_cm15_who", tb_y_cm15, tb_ctx["probs"]["v9_sio_do_full"], tb_who_raw, tb_ctx["drugs15"], tb_ctx["group_of"], "0.0/1.0"),
        ("pa_13d_card", pa_ctx["pa_y"], pa_ctx["pa_probs"]["v9_sio_do_no_curated"], pa_ctx["pa_probs"]["card_rgi_filtered"], pa_ctx["pa_drugs"], pa_ctx["pa_cl"], "0.0/1.0"),
    ]
    for cname, ymap, pref, pcat, dlist, clmap, default_coding in cases:
        out_c = {"paper_default_coding": default_coding, "codings": {}}
        for clbl, lo, hi in (("0.0/1.0", 0.0, 1.0), ("0.05/0.95", 0.05, 0.95), ("0.10/0.90", 0.10, 0.90)):
            pcat_r = _recode_binary(pcat, dlist, lo, hi)
            ev = evaluate_strict_panel(ymap, {"ref": pref, "cat": pcat_r}, dlist, clmap, [("ref", "cat")], n_boot=20000)
            out_c["codings"][clbl] = {
                "ref_brier": ev["models"]["ref"]["macro_brier"],
                "cat_brier": ev["models"]["cat"]["macro_brier"],
                "diff": ev["paired_contrasts"]["ref_minus_cat"]["obs_diff"],
                "ci95": [ev["paired_contrasts"]["ref_minus_cat"]["ci95_low"], ev["paired_contrasts"]["ref_minus_cat"]["ci95_high"]],
                "ref_errors": ev["models"]["ref"]["total_errors"],
                "cat_errors": ev["models"]["cat"]["total_errors"],
                "error_diff": ev["paired_contrasts"]["ref_minus_cat"]["error_diff_1_minus_2"],
            }
        coding_sens[cname] = out_c

    print(f"[R3b Contrasts+Coding] 18 contrasts + 5 coding tables in {time.monotonic()-t0:.1f}s", flush=True)
    return family, coding_sens


def main():
    t0 = time.monotonic()
    r_elk_owl = audit_r3_1_and_r3_4()
    sa_ctx = export_sa_and_audits()
    tb_ctx = export_tb_and_audits()
    pa_hiv_ctx = export_pa_hiv_yeast_and_audits()
    family_18, coding_sens = audit_contrasts_and_coding(sa_ctx, tb_ctx, pa_hiv_ctx)

    out_obj = {
        "schema": "ismb2027-r3b-lossless-remediation-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        **r_elk_owl,
        "r3_3_saudi_cat_f1_reconciliation": sa_ctx["cat_f1_reconciliation"],
        "r3_10_11_full_contrast_family_18": family_18,
        "r3_12_catalogue_coding_sensitivity": coding_sens,
        "r3_13_tb_whov3_selection": tb_ctx["whov3_audit"],
        "r3_14_hivdb_xml_independent_audit": pa_hiv_ctx["hivdb_xml_independent_audit"],
        "r3_15_upstream_exclusions": {
            "sa_public": sa_ctx["pub_upstream"],
            "sa_saudi": sa_ctx["saudi_upstream"],
            "tb": tb_ctx["tb_upstream"],
            "pa": pa_hiv_ctx["pa_upstream"],
            "hiv1": pa_hiv_ctx["hiv_upstream"],
            "yeast": pa_hiv_ctx["yeast_upstream"],
        },
    }
    out_p = OUT / "r3b_remediation_audit.json"
    out_p.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n")
    print(f"[R3b DONE] Wrote {out_p} in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

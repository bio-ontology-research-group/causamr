#!/usr/bin/env python3
"""Comprehensive Round 3 empirical remediation audit & portable evaluation archive builder on ORIX.

Empirically resolves every remaining technical / statistical / reproducibility finding:
  - R2c.2: Exact paired (label + finite prediction) scored sample counts per arm across ALL 5 cohorts.
  - R2c.3: Strict HIV-1 20,000-replicate paired cluster-bootstrap CIs dividing strictly by per-draw
           estimable endpoints (fixing max(used, 1) on the 2/20,000 incomplete draws).
  - R2c.4: Real ROBOT + ELK reasoner verbose log, ROBOT report TSV, and fixed namespace-aware XML scan
           (with built-in 2/2 positive control assertion on explicit owl:Nothing axioms).
  - R2c.5: Exact per-recipient pair completeness check in public_to_saudi.tsv (min/med/max train-1750
           and 3,294-file partners per Saudi isolate).
  - R2c.6: Exact 20,000-replicate component-cluster paired Brier difference bootstrap CIs on the
           30 WHO-called and all 32 held-out TB double-mutants.
  - R2c.8 & R2c.12: Complete per-endpoint dictionary (all 5 cohorts, every drug: n_eval, n_R, n_S,
           prevalence, exclusions, per-endpoint Brier/AUROC/F1/ECE/errors) + exact HIVDB_latest.xml
           rule clause parse/skip counts across all 24 antiretrovirals.
  - R2c.10: Per-recipient Saudi swap dispersion quantiles (median, Q25, Q75, min, max, pct_positive)
           for all 5 probes in v9_sio_do_full & v9_sio_do_no_curated, PLUS matched-denominator
           marginal majority baseline on the exact nonsingleton (665-668) assemblies per endpoint.
  - R2c.11: Full SA comparison family including 20,000-rep 43-cluster public hybrid paired CIs
           (11D & 12D), individual seed (seed 0/1/2) Brier variance for circuit & graph-only on
           both Public SA and Saudi SA, and leave-one-cluster-out (LOO) stability across all 29
           Saudi and 43 public Mash clusters.
  - R2c.14: Compact portable gzipped evaluation archive (eval_archive/*.json.gz) enabling independent
           local verification of every Table 2, Table 3, and Tables S5-S8 metric with zero ORIX paths.
"""
import csv
import gzip
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
V6 = Path("/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6")
OUT = CK / "ismb2027/audit"
ARCHIVE_DIR = OUT / "eval_archive"
ROBOT_DIR = OUT / "owl_robot_reports"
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
    SAUDI_TO_EXT14,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from run_faithfulness_interchange import eval_ensemble_decomposed
from run_independent_audit_all5 import cluster_sequences_jaccard
from run_r1_remediation_audit import mash_clusters_fixed
from run_r2_remediation_audit import (
    _drug_metrics,
    compute_ece_10bin,
    evaluate_strict_panel,
)


def _round_probs(pmap: dict, ndigits: int = 6) -> dict:
    return {
        d: {s: round(float(v), ndigits) for s, v in dm.items() if v is not None and math.isfinite(float(v))}
        for d, dm in pmap.items()
    }


def _paired_scored_ids_per_arm(y_by_drug: dict, probs_by_model: dict, drugs: list) -> dict:
    """Count exact unique sample IDs that have BOTH an observed label AND a finite prediction per model."""
    out = {}
    for m, pm in probs_by_model.items():
        sids = set()
        n_obs = 0
        for d in drugs:
            ym = y_by_drug.get(d, {})
            pmd = pm.get(d, {})
            for s in ym:
                v = pmd.get(s)
                if v is not None and math.isfinite(float(v)):
                    sids.add(s)
                    n_obs += 1
        out[m] = {"n_scored_ids": len(sids), "n_scored_obs": n_obs}
    return out


def _write_gz_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)


def _loo_cluster_stability(y_by_drug: dict, p1: dict, p2: dict, drugs: list, cluster_of: dict) -> dict:
    """Exact leave-one-cluster-out (LOO) macro-Brier difference (model1 - model2) across all clusters."""
    eval_sids = sorted({s for d in drugs for s in y_by_drug.get(d, {}) if s in p1.get(d, {}) and s in p2.get(d, {})})
    clusters = sorted({cluster_of[s] for s in eval_sids})
    cl_size = Counter(cluster_of[s] for s in eval_sids)
    # Precompute per-cluster sums per drug for O(n_clusters * n_drugs) exact LOO
    tot_se1 = defaultdict(float); tot_se2 = defaultdict(float); tot_n = defaultdict(int)
    c_se1 = defaultdict(lambda: defaultdict(float))
    c_se2 = defaultdict(lambda: defaultdict(float))
    c_n = defaultdict(lambda: defaultdict(int))
    for d in drugs:
        for s, yv in y_by_drug.get(d, {}).items():
            if s in p1.get(d, {}) and s in p2.get(d, {}):
                e1 = (float(p1[d][s]) - float(yv)) ** 2
                e2 = (float(p2[d][s]) - float(yv)) ** 2
                c = cluster_of[s]
                tot_se1[d] += e1; tot_se2[d] += e2; tot_n[d] += 1
                c_se1[c][d] += e1; c_se2[c][d] += e2; c_n[c][d] += 1

    full_diff = float(np.mean([
        (tot_se1[d] / tot_n[d]) - (tot_se2[d] / tot_n[d]) for d in drugs if tot_n[d] > 0
    ]))
    loo_rows = []
    for c in clusters:
        ds = []
        for d in drugs:
            rem_n = tot_n[d] - c_n[c][d]
            if rem_n > 0:
                b1 = (tot_se1[d] - c_se1[c][d]) / rem_n
                b2 = (tot_se2[d] - c_se2[c][d]) / rem_n
                ds.append(b1 - b2)
        ld = float(np.mean(ds))
        loo_rows.append({"cluster": str(c), "n_samples": int(cl_size[c]), "loo_diff": round(ld, 6), "shift_from_full": round(ld - full_diff, 6)})

    loo_vals = [r["loo_diff"] for r in loo_rows]
    most_inf = max(loo_rows, key=lambda r: abs(r["shift_from_full"]))
    return {
        "n_clusters": len(clusters),
        "full_obs_diff": round(full_diff, 6),
        "min_loo_diff": round(min(loo_vals), 6),
        "max_loo_diff": round(max(loo_vals), 6),
        "frac_loo_negative": round(float(np.mean([v < 0 for v in loo_vals])), 4),
        "most_influential_cluster": most_inf,
    }


def _endpoint_table(y_by_drug: dict, probs_by_model: dict, drugs: list, ref_model: str, comp_model: str, extra_meta: dict = None) -> dict:
    """Complete per-endpoint dictionary with class balance and per-drug metrics for ref & comparator."""
    out = {}
    for d in drugs:
        ym = y_by_drug.get(d, {})
        n_r = int(sum(1 for v in ym.values() if v >= 0.5))
        n_s = int(len(ym) - n_r)
        rec = {
            "n_eval": int(len(ym)),
            "n_r": n_r,
            "n_s": n_s,
            "prevalence_r": round(n_r / len(ym), 5) if ym else None,
        }
        if extra_meta and d in extra_meta:
            rec.update(extra_meta[d])
        for tag, mname in (("ref", ref_model), ("comp", comp_model)):
            if mname and mname in probs_by_model:
                pm = probs_by_model[mname].get(d, {})
                ss = [s for s in ym if s in pm and pm[s] is not None and math.isfinite(float(pm[s]))]
                if ss:
                    yt = np.array([ym[s] for s in ss], dtype=np.float64)
                    yp = np.array([pm[s] for s in ss], dtype=np.float64)
                    dm = _drug_metrics(yt, yp)
                    rec[f"{tag}_model"] = mname
                    rec[f"{tag}_metrics"] = {k: (round(v, 5) if isinstance(v, float) and math.isfinite(v) else v) for k, v in dm.items()}
        out[d] = rec
    return out


# =============================================================================
# 1. R2c.4: Real ROBOT + ELK reasoner log, ROBOT report, & fixed XML scan
# =============================================================================
def audit_r3_owl_robot():
    t0 = time.monotonic()
    ROBOT_DIR.mkdir(parents=True, exist_ok=True)
    robot_jar = CK / "ontologies/tools/robot.jar"
    owl_dir = CK / "sio_owl_v9"
    merged_owl = owl_dir / "nelly-amr-sio-asserted-merged.owl"
    reasoned_owl = owl_dir / "nelly-amr-sio-reasoned-elk.owl"
    hermit_owl = owl_dir / "nelly-amr-sio-hermit-verified.owl"

    # 1. Positive-control unit test on fixed namespace-aware XML scan
    OWL_NS = "{http://www.w3.org/2002/07/owl#}"
    RDFS_NS = "{http://www.w3.org/2000/01/rdf-schema#}"
    RDF_NS = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    NOTHING = "http://www.w3.org/2002/07/owl#Nothing"
    NON_EL_TAGS = {
        "allValuesFrom", "unionOf", "complementOf", "inverseOf",
        "minCardinality", "maxCardinality", "cardinality",
        "minQualifiedCardinality", "maxQualifiedCardinality", "qualifiedCardinality",
        "SymmetricProperty", "AsymmetricProperty", "IrreflexiveProperty", "FunctionalProperty", "InverseFunctionalProperty",
    }

    def scan_owl_xml(root_el):
        non_el = Counter()
        unsat = []
        for el in root_el.iter():
            local = el.tag.split("}", 1)[-1] if "}" in el.tag else el.tag
            if local in NON_EL_TAGS:
                non_el[local] += 1
            if el.tag == OWL_NS + "Class":
                about = el.attrib.get(RDF_NS + "about")
                if about and about != NOTHING:
                    for ch in el:
                        if ch.tag in (RDFS_NS + "subClassOf", OWL_NS + "equivalentClass"):
                            if ch.attrib.get(RDF_NS + "resource") == NOTHING:
                                unsat.append(about)
        return {"selected_xml_construct_counts": dict(sorted(non_el.items())), "explicit_unsat_classes_count": len(unsat)}

    pos_ctrl = (
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        ' xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"'
        ' xmlns:owl="http://www.w3.org/2002/07/owl#">'
        '<owl:Class rdf:about="http://ex.org/UnsatA"><rdfs:subClassOf rdf:resource="http://www.w3.org/2002/07/owl#Nothing"/></owl:Class>'
        '<owl:Class rdf:about="http://ex.org/UnsatB"><owl:equivalentClass rdf:resource="http://www.w3.org/2002/07/owl#Nothing"/></owl:Class>'
        '</rdf:RDF>'
    )
    pc_res = scan_owl_xml(ET.fromstring(pos_ctrl))
    assert pc_res["explicit_unsat_classes_count"] == 2, f"Namespace positive control failed: {pc_res}"

    xml_scans = {
        "positive_control_detected": pc_res["explicit_unsat_classes_count"],
        "asserted_merged_owl": scan_owl_xml(ET.parse(merged_owl).getroot()),
        "reasoned_elk_owl": scan_owl_xml(ET.parse(reasoned_owl).getroot()),
        "hermit_verified_owl": scan_owl_xml(ET.parse(hermit_owl).getroot()),
    }

    # 2. Read precomputed ROBOT outputs from compute host (or run java directly if present)
    elk_log_p = ROBOT_DIR / "robot_elk_reason.log"
    report_tsv = ROBOT_DIR / "robot_report_mechanistic.tsv"
    prof_local = ROBOT_DIR / "profile_el_local_ofn.txt"
    prof_merged = ROBOT_DIR / "profile_el_merged_owl.txt"
    rc_file = ROBOT_DIR / "robot_returncodes.json"
    if rc_file.exists():
        rcs = json.loads(rc_file.read_text())
        p_elk_rc = int(rcs.get("elk_reason", 0))
        p_pl_rc = int(rcs.get("profile_el_local", 0))
        p_pm_rc = int(rcs.get("profile_el_merged", 0))
        elk_log = elk_log_p.read_text() if elk_log_p.exists() else ""
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp_out = Path(td) / "tmp_elk.owl"
            p_elk = subprocess.run(
                [
                    "java", "-Xmx8G", "-jar", str(robot_jar), "reason",
                    "--input", str(merged_owl), "--reasoner", "ELK",
                    "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
                    "--annotate-inferred-axioms", "true", "-v", "--output", str(tmp_out),
                ],
                capture_output=True, text=True, check=True,
            )
            p_elk_rc = p_elk.returncode
            elk_log = (p_elk.stdout or "") + "\n" + (p_elk.stderr or "")
            elk_log_p.write_text(elk_log)
        subprocess.run(
            ["java", "-Xmx6G", "-jar", str(robot_jar), "report", "--input", str(owl_dir / "nelly-amr-sio-mechanistic.ofn"), "--fail-on", "none", "--output", str(report_tsv)],
            capture_output=True, text=True,
        )
        p_pl_rc = subprocess.run(["java", "-Xmx6G", "-jar", str(robot_jar), "validate-profile", "--profile", "EL", "--input", str(owl_dir / "nelly-amr-sio-mechanistic.ofn"), "--output", str(prof_local)], capture_output=True, text=True).returncode
        p_pm_rc = subprocess.run(["java", "-Xmx6G", "-jar", str(robot_jar), "validate-profile", "--profile", "EL", "--input", str(merged_owl), "--output", str(prof_merged)], capture_output=True, text=True).returncode

    elk_warn_lines = [ln.strip() for ln in elk_log.splitlines() if any(k in ln.lower() for k in ("warn", "unsupport", "ignore", "profile", "unsat", "reason"))]
    rep_counts = Counter()
    if report_tsv.exists():
        with report_tsv.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rep_counts[r.get("Level", "UNKNOWN")] += 1
    pl_lines = [ln for ln in prof_local.read_text().splitlines() if ln.strip()] if prof_local.exists() else []
    pm_lines = [ln for ln in prof_merged.read_text().splitlines() if ln.strip()] if prof_merged.exists() else []
    pm_violation_types = Counter(ln.split(":", 1)[0].strip() for ln in pm_lines if ":" in ln)

    print(
        f"[R3 OWL] ELK rc={p_elk_rc}, local_EL_rc={p_pl_rc} (violations={len(pl_lines)}), "
        f"merged_EL_rc={p_pm_rc} (violations={len(pm_lines)}), unsat_elk={xml_scans['reasoned_elk_owl']['explicit_unsat_classes_count']} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "xml_scans": xml_scans,
        "robot_elk_returncode": p_elk_rc,
        "robot_elk_diagnostic_lines": elk_warn_lines[:40],
        "robot_validate_profile_el_local_ofn": {"returncode": p_pl_rc, "n_violations": len(pl_lines), "sample": pl_lines[:10]},
        "robot_validate_profile_el_merged_owl": {
            "returncode": p_pm_rc,
            "n_violations": len(pm_lines),
            "violation_type_counts": dict(pm_violation_types.most_common(20)),
            "sample": pm_lines[:10],
        },
        "robot_report_local_ofn_levels": dict(rep_counts),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


# =============================================================================
# 2. R2c.2, R2c.5, R2c.8, R2c.10, R2c.11, R2c.14: S. aureus (Public + Saudi)
# =============================================================================
def audit_r3_sa():
    t0 = time.monotonic()
    torch.set_num_threads(12)
    saudi_root = V6 / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast

    dev_pack = json.loads((saudi_root / "public-models/sa-public-ext14-pack.json").read_text())
    train_ids = set(dev_pack["sample_events"].keys())
    assert len(train_ids) == 1750

    # --- A. Saudi per-recipient pair completeness in public_to_saudi.tsv (R2c.5) ---
    qc_rows = {}
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_rows[r["sample_id"]] = r
    qc_pass_ids = sorted(s for s, r in qc_rows.items() if r["qc_pass"].strip().lower() == "true")
    qc_pass_set = set(qc_pass_ids)

    # Also count intermediate exclusions per drug in saudi_ast.tsv (R2c.8)
    saudi_raw_pheno_counts = defaultdict(Counter)
    with (saudi_root / "eval-locked/saudi_ast.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid = (r.get("sample") or r.get("sample_id") or r.get("isolate_id") or "").strip()
            if sid not in qc_pass_set:
                continue
            ab = (r.get("drug") or r.get("antibiotic") or "").strip().lower()
            ph = (r.get("sir") or r.get("phenotype") or r.get("interpretation") or "").strip().upper()
            saudi_raw_pheno_counts[ab][ph] += 1

    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_set, count_i_as_r=False)
    saudi_eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    saudi_eval_set = set(saudi_eval_ids)

    train_partners_per_saudi = defaultdict(set)
    all_partners_per_saudi = defaultdict(set)
    with (saudi_root / "features/public_to_saudi.tsv").open() as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            a, b = Path(p[0]).stem, Path(p[1]).stem
            if b in saudi_eval_set:
                all_partners_per_saudi[b].add(a)
                if a in train_ids:
                    train_partners_per_saudi[b].add(a)
    tp_counts = [len(train_partners_per_saudi[s]) for s in saudi_eval_ids]
    ap_counts = [len(all_partners_per_saudi[s]) for s in saudi_eval_ids]
    saudi_pair_completeness = {
        "n_saudi_eval": len(saudi_eval_ids),
        "train_1750_partners_per_recipient": {
            "min": int(min(tp_counts)),
            "median": float(np.median(tp_counts)),
            "max": int(max(tp_counts)),
            "n_recipients_with_all_1750": int(sum(1 for c in tp_counts if c == 1750)),
        },
        "file_3294_partners_per_recipient": {
            "min": int(min(ap_counts)),
            "median": float(np.median(ap_counts)),
            "max": int(max(ap_counts)),
        },
    }

    # --- B. Saudi per-seed scoring, LOO cluster stability, & swap dispersion quantiles (R2c.10, R2c.11) ---
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", saudi_eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        fv = next(iter(clusters_qc.values()))
        cl_saudi = {s: ci for ci, mems in clusters_qc.items() for s in mems} if isinstance(fv, (list, set, tuple)) else clusters_qc
    else:
        cl_saudi = {s: ci for ci, mems in enumerate(clusters_qc) for s in mems}

    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(saudi_feats_raw[s], subtypes_v9) for s in saudi_eval_ids}
    samples_saudi = [{"events": events_by_sid[s]} for s in saudi_eval_ids]

    # Per-seed evaluation on Saudi (582) AND Public SA (2,574) for v9_sio_do_full & v9_sio_kg_only_full!
    pb = V6 / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc_pub = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc_pub.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)
    cl_pub, _, _ = mash_clusters_fixed(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)

    pub_labels = defaultdict(dict)
    pub_raw_counts = defaultdict(Counter)
    with (V6 / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            if ab:
                pub_raw_counts[ab][ph] += 1
            if ab and ph in ("resistant", "susceptible"):
                pub_labels[gid][ab] = 1.0 if ph == "resistant" else 0.0
    drugs_pub11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_pub12 = ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    pub_y11 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub11}
    pub_y12 = {d: {g: pub_labels[g][d] for g in held_qc_ids if d in pub_labels[g]} for d in drugs_pub12}

    heldout_raw = json.loads((pb / "features/pub_heldout_amrfinder_features.json").read_text())
    samples_pub = []
    for gid in held_qc_ids:
        seen_f = {}
        for o in heldout_raw[gid].get("observations", []):
            if o.get("status", "accepted") != "accepted":
                continue
            feat = o.get("feature_id") or o.get("feature")
            if not feat:
                continue
            raw_d = o.get("raw") or {}
            st = raw_d.get("Subtype") or o.get("subtype") or raw_d.get("Type") or "UNKNOWN"
            ident, cov = float(o.get("identity_pct", 100.0)), float(o.get("coverage_pct", 100.0))
            method = str(raw_d.get("Method") or "EXACTX")
            if feat not in seen_f or ident * cov > seen_f[feat][0]:
                seen_f[feat] = (ident * cov, {"feature": feat, "subtype": str(st), "identity": ident, "coverage": cov, "method": method})
        samples_pub.append({"events": [seen_f[f][1] for f in sorted(seen_f)]})

    def _alias_trim(pm):
        out_m = dict(pm)
        if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
            out_m["cotrimoxazole"] = out_m["trimethoprim"]
        return out_m

    def _alias_meth(pm):
        out_m = dict(pm)
        if "methicillin" not in out_m and "oxacillin" in out_m:
            out_m["methicillin"] = out_m["oxacillin"]
        return out_m

    def _score_seed_dir(arm_dir: Path, mode: str, use_do: bool):
        ckpts = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        dnames = ckpts[0]["drug_names"]
        diris = ckpts[0]["drug_iris"]
        temps = ckpts[0]["calibration_temperatures"]
        prior = compile_kg_prior(kg_v9, diris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        out_seeds = {}
        for sd, ck in enumerate(ckpts):
            z_saudi = predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples_saudi)
            z_pub = predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples_pub)
            p_saudi = _alias_trim({
                dn: {saudi_eval_ids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_saudi[i, di]) / temps[dn]))))) for i in range(len(saudi_eval_ids))}
                for di, dn in enumerate(dnames)
            })
            p_pub = _alias_meth({
                dn: {held_qc_ids[i]: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(z_pub[i, di]) / temps[dn]))))) for i in range(len(held_qc_ids))}
                for di, dn in enumerate(dnames)
            })
            def _mb(ymap, pmap, dlist):
                return round(float(np.mean([
                    float(np.mean([(pmap[d][s] - ymap[d][s]) ** 2 for s in ymap[d]])) for d in dlist if ymap.get(d)
                ])), 5)
            out_seeds[f"seed_{sd}"] = {
                "saudi_11d_brier": _mb(y_qc, p_saudi, DRUGS_PANEL_B11_CLEAN),
                "saudi_12d_brier": _mb(y_qc, p_saudi, DRUGS_PANEL_B12),
                "public_11d_brier": _mb(pub_y11, p_pub, drugs_pub11),
                "public_12d_brier": _mb(pub_y12, p_pub, drugs_pub12),
            }
        return out_seeds

    seed_do = _score_seed_dir(CK / "v9_sio_do/sa/v9_sio_do_full", "mechanistic_full", True)
    seed_kg = _score_seed_dir(CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full", "mechanistic_full", False)
    per_seed_stability = {"v9_sio_do_full": seed_do, "v9_sio_kg_only_full": seed_kg, "seed_diffs_do_minus_kg": {}}
    for metric in ("saudi_11d_brier", "saudi_12d_brier", "public_11d_brier", "public_12d_brier"):
        diffs = [round(seed_do[f"seed_{sd}"][metric] - seed_kg[f"seed_{sd}"][metric], 5) for sd in (0, 1, 2)]
        per_seed_stability["seed_diffs_do_minus_kg"][metric] = {
            "per_seed": diffs,
            "mean": round(float(np.mean(diffs)), 5),
            "sd": round(float(np.std(diffs, ddof=1)), 5),
            "min": min(diffs),
            "max": max(diffs),
            "do_seed_sd": round(float(np.std([seed_do[f"seed_{sd}"][metric] for sd in (0, 1, 2)], ddof=1)), 5),
            "kg_seed_sd": round(float(np.std([seed_kg[f"seed_{sd}"][metric] for sd in (0, 1, 2)], ddof=1)), 5),
        }

    # --- C. Per-recipient Saudi swap dispersion quantiles (R2c.10) + matched-denominator 665-668 baseline ---
    def has_sym(ev_list, pred):
        return any(pred(e["feature"].split("|", 1)[-1]) for e in ev_list)

    interventions = [
        ("do_z(blaZ)", lambda evs: not has_sym(evs, lambda x: x in ("blaZ", "mecA", "mecC")), [{"feature": "AMRF|blaZ", "subtype": "AMR"}], "benzylpenicillin"),
        ("do_z(mecA)", lambda evs: not has_sym(evs, lambda x: x in ("mecA", "mecC")), [{"feature": "AMRF|mecA", "subtype": "AMR"}], "oxacillin"),
        ("do_z(gyrA_S84L+parC_S80F)", lambda evs: not has_sym(evs, lambda x: x.startswith("gyrA_") or x.startswith("parC_")), [{"feature": "AMRF|gyrA_S84L", "subtype": "POINT"}, {"feature": "AMRF|parC_S80F", "subtype": "POINT"}], "ciprofloxacin"),
        ("do_z(msrA)", lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), [{"feature": "AMRF|msr(A)", "subtype": "AMR"}], "erythromycin"),
        ("do_z(ermC)", lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), [{"feature": "AMRF|erm(C)", "subtype": "AMR"}], "clindamycin"),
    ]
    saudi_swap_dispersion = {}
    for arm_name, mode in (("v9_sio_do_full", "mechanistic_full"), ("v9_sio_do_no_curated", "mechanistic_no_curated")):
        arm_dir = CK / "v9_sio_do/sa" / arm_name
        ckpts = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        dnames, diris = ckpts[0]["drug_names"], ckpts[0]["drug_iris"]
        d_to_i = {d: i for i, d in enumerate(dnames)}
        for sd_name, ext_name in SAUDI_TO_EXT14.items():
            if ext_name in d_to_i:
                d_to_i[sd_name] = d_to_i[ext_name]
        prior = compile_kg_prior(kg_v9, diris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True)
        arm_out = {}
        for tag, recip_ok, extra_evs, td in interventions:
            r_idx = [i for i, s in enumerate(saudi_eval_ids) if recip_ok(events_by_sid[s])]
            r_samps = [samples_saudi[i] for i in r_idx]
            d_samps = [{"events": list(events_by_sid[saudi_eval_ids[i]]) + list(extra_evs)} for i in r_idx]
            base = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="factual")
            swap = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="interchange", donor_samples=d_samps)
            full_in = eval_ensemble_decomposed(ckpts, prior, d_samps, z_do_mode="factual")
            tdi = d_to_i[td]
            dc = swap["probs_cal"][:, tdi] - base["probs_cal"][:, tdi]
            df = full_in["probs_cal"][:, tdi] - base["probs_cal"][:, tdi]
            arm_out[tag] = {
                "target_drug": td,
                "n_recipients": len(r_idx),
                "circuit_only": {
                    "mean": round(float(np.mean(dc)), 5),
                    "sd": round(float(np.std(dc, ddof=1)), 5),
                    "median": round(float(np.median(dc)), 5),
                    "q25": round(float(np.percentile(dc, 25)), 5),
                    "q75": round(float(np.percentile(dc, 75)), 5),
                    "min": round(float(np.min(dc)), 5),
                    "max": round(float(np.max(dc)), 5),
                    "pct_positive": round(float(np.mean(dc > 1e-4)), 5),
                },
                "full_input": {
                    "mean": round(float(np.mean(df)), 5),
                    "median": round(float(np.median(df)), 5),
                    "q25": round(float(np.percentile(df, 25)), 5),
                    "q75": round(float(np.percentile(df, 75)), 5),
                },
            }
        saudi_swap_dispersion[arm_name] = arm_out

    # Matched-denominator marginal majority baseline on exact nonsingleton (665-668) assemblies per endpoint (R2c.10)
    arm_dir = CK / "v9_sio_do/sa/v9_sio_do_full"
    ckpts_full = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
    dnames_f, diris_f = ckpts_full[0]["drug_names"], ckpts_full[0]["drug_iris"]
    d_to_i_f = {d: i for i, d in enumerate(dnames_f)}
    prior_full = compile_kg_prior(kg_v9, diris_f, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True)
    samples_668 = [{"events": extract_saudi_events(saudi_feats_raw[s], subtypes_v9)} for s in qc_pass_ids]
    fact_668 = eval_ensemble_decomposed(ckpts_full, prior_full, samples_668, z_do_mode="factual")
    recon_drugs = ["benzylpenicillin", "clindamycin", "erythromycin", "gentamicin", "levofloxacin", "oxacillin", "tetracycline"]
    matched_recon_baseline = {}
    for d in recon_drugs:
        di = d_to_i_f[d]
        groups = defaultdict(list)
        for i in range(len(qc_pass_ids)):
            key = tuple(round(float(x), 4) for x in fact_668["z_do"][i, di])
            groups[key].append(i)
        ns_idx = [i for mems in groups.values() if len(mems) >= 2 for i in mems]
        # Exact profile purity on nonsingleton groups
        tot_agree = 0
        for mems in groups.values():
            if len(mems) < 2:
                continue
            calls = [1 if fact_668["probs_cal"][i, di] >= 0.5 else 0 for i in mems]
            tot_agree += max(sum(calls), len(calls) - sum(calls))
        prof_purity = tot_agree / len(ns_idx)
        ns_calls = [1 if fact_668["probs_cal"][i, di] >= 0.5 else 0 for i in ns_idx]
        ns_marg = max(sum(ns_calls), len(ns_calls) - sum(ns_calls)) / len(ns_calls)
        all_calls = [1 if fact_668["probs_cal"][i, di] >= 0.5 else 0 for i in range(len(qc_pass_ids))]
        all_marg = max(sum(all_calls), len(all_calls) - sum(all_calls)) / len(all_calls)
        matched_recon_baseline[d] = {
            "n_all_qc": len(qc_pass_ids),
            "n_nonsingleton": len(ns_idx),
            "n_profiles": len(groups),
            "within_profile_purity": round(prof_purity, 5),
            "marginal_majority_matched_nonsingleton": round(ns_marg, 5),
            "marginal_majority_all_668": round(all_marg, 5),
        }

    # --- D. Public & Saudi full prediction maps, 20k public hybrid CIs, LOO stability, exact scored IDs & archive export ---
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

    pub_callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    pub_tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    pub_amrgnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())
    v9_do_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_pub = _alias_meth(json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/heldout_preds_fp64.json").read_text())["cal"])
    v9_do_nr_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_do_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v9_kg_nr_pub = _alias_meth(json.loads((CK / "v9_sio_do/sa/v9_sio_kg_only_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])
    v8_nokg_pub = _alias_meth(json.loads((CK / "saureus_v8/output/mechanistic_no_kg/heldout_preds_fp64.json").read_text())["cal"])
    v8_nr_pub = _alias_meth(json.loads((CK / "saureus_v8/output/mechanistic_no_rgcn/heldout_preds_fp64.json").read_text())["cal"])

    # Reconstruct exact public hybrid predictions (v9_dual_sio_do_full & v9_dual_kg_only_full)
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
        "card_rgi_6_0_8_filtered": _alias_meth(pub_callers["card_rgi_6_0_8_filtered"]["probs"]),
        "amrfinder_4_2_7_raw_rules": _alias_meth(pub_callers["amrfinder_4_2_7_raw_rules"]["probs"]),
        "fistarol_copynum_gbt": _alias_meth(pub_tabular["models_14drug"]["fistarol_copy_number_gbt"]),
        "amr_gnn_inductive": _alias_meth(pub_amrgnn["models_14drug"]["amr_gnn_inductive"]),
    }

    pub_hyb_11d = evaluate_strict_panel(pub_y11, pub_probs, drugs_pub11, cl_pub, [
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
    ], n_boot=20000)
    pub_hyb_12d = evaluate_strict_panel(pub_y12, pub_probs, drugs_pub12, cl_pub, [
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
    ], n_boot=20000)

    loo_stability = {
        "saudi_11d_do_vs_kg": _loo_cluster_stability(y_qc, saudi_probs["v9_sio_do_full_cal"], saudi_probs["v9_sio_kg_only_full_cal"], DRUGS_PANEL_B11_CLEAN, cl_saudi),
        "saudi_12d_do_vs_kg": _loo_cluster_stability(y_qc, saudi_probs["v9_sio_do_full_cal"], saudi_probs["v9_sio_kg_only_full_cal"], DRUGS_PANEL_B12, cl_saudi),
        "saudi_12d_dual_do_vs_kg": _loo_cluster_stability(y_qc, saudi_probs["v9_dual_sio_do_full"], saudi_probs["v9_dual_kg_only_full"], DRUGS_PANEL_B12, cl_saudi),
        "public_11d_do_vs_kg": _loo_cluster_stability(pub_y11, pub_probs["v9_sio_do_full_cal"], pub_probs["v9_sio_kg_only_full_cal"], drugs_pub11, cl_pub),
        "public_12d_do_vs_kg": _loo_cluster_stability(pub_y12, pub_probs["v9_sio_do_full_cal"], pub_probs["v9_sio_kg_only_full_cal"], drugs_pub12, cl_pub),
    }

    # Export compact portable evaluation archive for Public SA & Saudi SA!
    _write_gz_json(ARCHIVE_DIR / "sa_public_eval.json.gz", {
        "cohort": "sa_public",
        "drugs_11d": drugs_pub11,
        "drugs_12d": drugs_pub12,
        "qc_ids": held_qc_ids,
        "clusters": cl_pub,
        "labels": pub_y12,
        "probs": {m: _round_probs({d: {g: pm[d][g] for g in pub_y12[d] if g in pm.get(d, {})} for d in drugs_pub12}) for m, pm in pub_probs.items()},
    })
    all_saudi_drugs = list(DRUGS_PANEL_B12) + list(DRUGS_SPEC_ONLY)
    _write_gz_json(ARCHIVE_DIR / "sa_saudi_eval.json.gz", {
        "cohort": "sa_saudi",
        "drugs_11d": list(DRUGS_PANEL_B11_CLEAN),
        "drugs_12d": list(DRUGS_PANEL_B12),
        "drugs_lastline": list(DRUGS_SPEC_ONLY),
        "eval_ids": saudi_eval_ids,
        "clusters": {s: str(cl_saudi[s]) for s in saudi_eval_ids},
        "labels": {d: y_qc.get(d, {}) for d in all_saudi_drugs},
        "probs": {m: _round_probs({d: {s: pm[d][s] for s in y_qc.get(d, {}) if s in pm.get(d, {})} for d in all_saudi_drugs if d in pm}) for m, pm in saudi_probs.items()},
    })

    print(
        f"[R3 SA] pair_cov_min={saudi_pair_completeness['train_1750_partners_per_recipient']['min']}/1750, "
        f"pub_hyb_11d={pub_hyb_11d['paired_contrasts']['v9_dual_sio_do_full_minus_v9_dual_kg_only_full']['obs_diff']}, "
        f"saudi_loo_11d=[{loo_stability['saudi_11d_do_vs_kg']['min_loo_diff']}, {loo_stability['saudi_11d_do_vs_kg']['max_loo_diff']}] in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "saudi_pair_completeness": saudi_pair_completeness,
        "per_seed_stability": per_seed_stability,
        "loo_cluster_stability": loo_stability,
        "public_hybrid_20k": {
            "all_11d": pub_hyb_11d["paired_contrasts"]["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"],
            "all_12d": pub_hyb_12d["paired_contrasts"]["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"],
        },
        "saudi_swap_dispersion": saudi_swap_dispersion,
        "saudi_668_matched_recon_baseline": matched_recon_baseline,
        "scored_ids_per_arm": {
            "sa_public_11d": {"n_qc_input": len(held_qc_ids), "n_with_any_label": len({s for dm in pub_y11.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(pub_y11, pub_probs, drugs_pub11)},
            "sa_public_12d": {"n_qc_input": len(held_qc_ids), "n_with_any_label": len({s for dm in pub_y12.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(pub_y12, pub_probs, drugs_pub12)},
            "sa_saudi_11d": {"n_qc_input": len(saudi_eval_ids), "n_with_any_label": len({s for d in DRUGS_PANEL_B11_CLEAN for s in y_qc.get(d, {})}), "per_model": _paired_scored_ids_per_arm(y_qc, saudi_probs, DRUGS_PANEL_B11_CLEAN)},
            "sa_saudi_12d": {"n_qc_input": len(saudi_eval_ids), "n_with_any_label": len({s for d in DRUGS_PANEL_B12 for s in y_qc.get(d, {})}), "per_model": _paired_scored_ids_per_arm(y_qc, saudi_probs, DRUGS_PANEL_B12)},
        },
        "endpoint_dictionary": {
            "sa_public_12d": _endpoint_table(pub_y12, pub_probs, drugs_pub12, "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered", extra_meta={d: {"raw_pheno_counts": dict(pub_raw_counts[d])} for d in drugs_pub12}),
            "sa_saudi_12d": _endpoint_table(y_qc, saudi_probs, DRUGS_PANEL_B12, "v9_sio_do_full_cal", "card_rgi_6_0_8_filtered", extra_meta={d: {"raw_pheno_counts": dict(saudi_raw_pheno_counts[d])} for d in DRUGS_PANEL_B12}),
            "sa_saudi_lastline_6d": _endpoint_table(y_qc, saudi_probs, DRUGS_SPEC_ONLY, "v9_dual_sio_do_full", "card_rgi_6_0_8_filtered", extra_meta={d: {"raw_pheno_counts": dict(saudi_raw_pheno_counts[d])} for d in DRUGS_SPEC_ONLY}),
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


# =============================================================================
# 3. R2c.2, R2c.6, R2c.8, R2c.12, R2c.14: TB (38,422 + 30/32 epistasis CI)
# =============================================================================
def audit_r3_tb():
    t0 = time.monotonic()
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        pack = json.load(f)
    sids = sorted(pack["sample_events"].keys())
    drugs16 = pack["drug_codes"]
    drugs15 = [d for d in drugs16 if d != "OFX"]
    group_of = pack["group_of"]

    y16 = {d: {s: (1.0 if pack["labels"][s][d] == "R" else 0.0) for s in sids if d in pack["labels"][s]} for d in drugs16}
    y_cm15 = {
        d: {s: (1.0 if pack["labels"][s][d] == "R" else 0.0) for s in sids if d in pack["labels"][s] and pack["who_v2"].get(s, {}).get(d) in ("R", "S")}
        for d in drugs15
    }
    who_cm15 = {
        d: {s: (1.0 if pack["who_v2"][s][d] == "R" else 0.0) for s in y_cm15[d]}
        for d in drugs15
    }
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
    probs_cm15 = dict(probs)
    probs_cm15["who_v2_official"] = who_cm15

    # R2c.6: Exact 20,000-rep component-cluster paired Brier difference CIs on 30 WHO-called & all 32 BDQ double-mutants!
    dm_all = [s for s in sids if any("Rv0678" in e["feature"] for e in pack["sample_events"][s]) and any(("Rv0676c|LOF" in e["feature"] or "Rv0677c|LOF" in e["feature"]) for e in pack["sample_events"][s])]
    dm_bdq = sorted(s for s in dm_all if "BDQ" in pack["labels"][s])
    dm_bdq_who_called = sorted(s for s in dm_bdq if pack["who_v2"].get(s, {}).get("BDQ") in ("R", "S"))

    ep_dir = CK / "v9_sio_do/tb_epistasis"
    ep_probs = {}
    for tag in ("v8_no_curated_nodo", "v8_no_curated_norgcn_nodo", "v9_sio_do_no_curated", "v9_sio_do_no_curated_norgcn"):
        blob = json.loads((ep_dir / f"epistasis_{tag}.json").read_text())
        ep_probs[tag] = {"BDQ": {s: float(blob["heldout_double_mutant_bdq_probs"][s]) for s in dm_bdq}}
    ep_probs["WHO_v2_official"] = {"BDQ": {s: (1.0 if pack["who_v2"].get(s, {}).get("BDQ") == "R" else 0.0) for s in dm_bdq}}

    ep_y32 = {"BDQ": {s: 0.0 for s in dm_bdq}}
    ep_y30 = {"BDQ": {s: 0.0 for s in dm_bdq_who_called}}
    ep_contrasts = [
        ("v9_sio_do_no_curated", "v8_no_curated_nodo"),
        ("v9_sio_do_no_curated_norgcn", "v8_no_curated_norgcn_nodo"),
        ("v9_sio_do_no_curated", "WHO_v2_official"),
        ("v9_sio_do_no_curated_norgcn", "WHO_v2_official"),
    ]
    ep_ci_32 = evaluate_strict_panel(ep_y32, ep_probs, ["BDQ"], group_of, ep_contrasts, n_boot=20000)
    ep_ci_30 = evaluate_strict_panel(ep_y30, ep_probs, ["BDQ"], group_of, ep_contrasts, n_boot=20000)

    # Extra metadata: WHO abstentions per drug
    who_abs = {d: {"n_who_called": len(y_cm15.get(d, {})), "n_who_abstained": len(y16[d]) - len(y_cm15.get(d, {}))} for d in drugs16}

    # Export compact TB archive (only observed (sample, drug) entries, 5 decimals -> ~10-12 MB gz)
    # Use integer sample index to keep file compact & fast!
    sid_to_idx = {s: i for i, s in enumerate(sids)}
    tb_archive = {
        "cohort": "tb_cryptic",
        "drugs_16d": drugs16,
        "drugs_cm15": drugs15,
        "n_samples": len(sids),
        "group_of_idx": [str(group_of[s]) for s in sids],
        "obs": {},
        "epistasis_32": {
            "sids": dm_bdq,
            "who_called_sids": dm_bdq_who_called,
            "clusters": {s: str(group_of[s]) for s in dm_bdq},
            "probs": {m: _round_probs(pm, 6) for m, pm in ep_probs.items()},
        },
    }
    models_tb_save = ["v9_sio_do_full", "v9_sio_kg_only_full", "v9_sio_do_no_curated", "v9_sio_do_shuffled", "v8_mechanistic_no_kg"]
    for d in drugs16:
        obs_s = sorted(y16[d].keys())
        tb_archive["obs"][d] = {
            "idx": [sid_to_idx[s] for s in obs_s],
            "y": [int(y16[d][s]) for s in obs_s],
            "who": [1 if pack["who_v2"].get(s, {}).get(d) == "R" else (0 if pack["who_v2"].get(s, {}).get(d) == "S" else -1) for s in obs_s],
            "p": {m: [round(float(probs[m][d][s]), 5) for s in obs_s] for m in models_tb_save},
        }
    _write_gz_json(ARCHIVE_DIR / "tb_cryptic_eval.json.gz", tb_archive)

    print(
        f"[R3 TB] ep_ci_30 do-vs-nodo={ep_ci_30['paired_contrasts']['v9_sio_do_no_curated_minus_v8_no_curated_nodo']['obs_diff']} "
        f"[{ep_ci_30['paired_contrasts']['v9_sio_do_no_curated_minus_v8_no_curated_nodo']['ci95_low']}, {ep_ci_30['paired_contrasts']['v9_sio_do_no_curated_minus_v8_no_curated_nodo']['ci95_high']}] "
        f"({ep_ci_30['n_clusters']} comp) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "scored_ids_per_arm": {
            "tb_16d": {"n_input": len(sids), "n_with_any_label": len({s for dm in y16.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(y16, probs, drugs16)},
            "tb_cm15": {"n_input": len(sids), "n_with_any_label": len({s for dm in y_cm15.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(y_cm15, probs_cm15, drugs15)},
        },
        "epistasis_paired_ci_30_who_called": ep_ci_30,
        "epistasis_paired_ci_32_all": ep_ci_32,
        "endpoint_dictionary_16d": _endpoint_table(y16, probs, drugs16, "v9_sio_do_full", "v9_sio_kg_only_full", extra_meta=who_abs),
        "endpoint_dictionary_cm15": _endpoint_table(y_cm15, probs_cm15, drugs15, "v9_sio_do_full", "who_v2_official"),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


# =============================================================================
# 4. R2c.2, R2c.3, R2c.8, R2c.12, R2c.14: PA (1,387) & HIV-1 (5,567 strict CIs)
# =============================================================================
def audit_r3_pa_and_hiv():
    t0 = time.monotonic()
    # --- A. PA ---
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa_pack = json.load(f)
    pa_drugs = pa_pack["drug_order"]
    pa_sids = sorted(pa_pack["gids"])
    pa_cl = pa_pack["clusters"]
    pa_fold = pa_pack["fold_of"]
    pa_y = {d: {g: (1.0 if pa_pack["labels"][g][d] == "R" else 0.0) for g in pa_sids if d in pa_pack["labels"][g]} for d in pa_drugs}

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

    # Deterministically recompute PA L2-LR & RF OOF probs for complete archive!
    from sklearn.ensemble import RandomForestClassifier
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
            Xtr = X_pa[[g_i[g] for g in tr]]; Xte = X_pa[[g_i[g] for g in te]]
            if len(np.unique(ytr)) < 2:
                for g in te:
                    pa_lr[d][g] = float(ytr.mean()); pa_rf[d][g] = float(ytr.mean())
                continue
            clf_lr = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
            clf_rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=8).fit(Xtr, ytr)
            for g, pv in zip(te, clf_lr.predict_proba(Xte)[:, 1]):
                pa_lr[d][g] = float(pv)
            for g, pv in zip(te, clf_rf.predict_proba(Xte)[:, 1]):
                pa_rf[d][g] = float(pv)
    pa_probs["baseline_l2_logistic"] = pa_lr
    pa_probs["baseline_rf"] = pa_rf

    # Also include PA zero-shot probabilities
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
        "labels": pa_y,
        "probs": {m: _round_probs({d: {g: pm[d][g] for g in pa_y[d] if g in pm.get(d, {})} for d in pa_drugs}) for m, pm in pa_probs.items()},
    })

    # --- B. HIV-1 strict 20,000-rep bootstrap (R2c.3) + XML clause parse/skip audit (R2c.12) ---
    hiv_pack = json.loads((CK / "hiv1/output/hiv1_pack.json").read_text())
    hiv_sids = sorted(hiv_pack["sample_ids"])
    hiv_drugs = hiv_pack["drug_names"]
    hiv_diris = hiv_pack["drug_iris"]
    hiv_fold = hiv_pack["fold_of_sample"]
    raw_dir = CK / "hiv1/raw"
    hiv_samples = parse_hiv_datasets(raw_dir)
    hiv_cl = cluster_sequences_jaccard(hiv_sids, hiv_samples, tau=0.65)
    hiv_y = {dn: {s: (1.0 if hiv_pack["sample_labels"][s][di] == "R" else 0.0) for s in hiv_sids if di in hiv_pack["sample_labels"][s]} for dn, di in zip(hiv_drugs, hiv_diris)}

    # Exact XML clause parse/skip audit (R2c.12)
    xml_root = ET.parse(raw_dir / "HIVDB_latest.xml").getroot()
    def _parse_atom_check(atom_str):
        return bool(re.fullmatch(r"(\d+)([A-Za-z_~*#-]+)", atom_str.strip()))
    xml_audit = {"total_clauses": 0, "parsed_clauses": 0, "skipped_clauses": 0, "per_drug": {}, "sample_skipped_clauses": []}
    for d_el in xml_root.findall("DRUG"):
        dname = d_el.findtext("NAME", "").strip().replace("/r", "")
        if dname not in HIV_DRUGS:
            continue
        cond = d_el.findtext(".//RULE/CONDITION") or ""
        m = re.search(r"SCORE\s+FROM\s*\((.*)\)", cond, re.S)
        if not m:
            continue
        body = m.group(1)
        items, buf, depth = [], [], 0
        for ch in body:
            if ch == "(": depth += 1; buf.append(ch)
            elif ch == ")": depth -= 1; buf.append(ch)
            elif ch == "," and depth == 0: items.append("".join(buf).strip()); buf = []
            else: buf.append(ch)
        if buf: items.append("".join(buf).strip())
        d_tot = d_ok = d_skip = 0
        for it in items:
            if not it: continue
            m_max = re.fullmatch(r"MAX\s*\((.*)\)", it, re.S)
            sub_items = [s.strip() for s in m_max.group(1).split(",")] if m_max else [it]
            for si in sub_items:
                if "=>" not in si: continue
                lhs, _ = si.split("=>", 1)
                parts = [p.strip() for p in re.split(r"\bAND\b", lhs) if p.strip()]
                d_tot += 1
                if all(_parse_atom_check(p) for p in parts):
                    d_ok += 1
                else:
                    d_skip += 1
                    if len(xml_audit["sample_skipped_clauses"]) < 15:
                        xml_audit["sample_skipped_clauses"].append({"drug": dname, "clause": lhs.strip()})
        xml_audit["total_clauses"] += d_tot
        xml_audit["parsed_clauses"] += d_ok
        xml_audit["skipped_clauses"] += d_skip
        xml_audit["per_drug"][dname] = {"total": d_tot, "parsed": d_ok, "skipped": d_skip}
    xml_audit["parsed_fraction"] = round(xml_audit["parsed_clauses"] / max(xml_audit["total_clauses"], 1), 4)

    hiv_probs = {}
    for p in sorted((CK / "hiv1/output").glob("oof_*.json")):
        d = json.loads(p.read_text())
        hiv_probs[f"v8_{d['mode']}"] = d["probs"]
    drug_rules, _ = parse_hivdb_xml(raw_dir / "HIVDB_latest.xml")
    hivdb_cal = {d: {} for d in hiv_drugs}
    hiv_lr = {d: {} for d in hiv_drugs}
    for d in hiv_drugs:
        grps = drug_rules.get(d, [])
        raw_sc = {s: score_hivdb_isolate(hiv_samples[s]["pos_aas"], grps) for s in hiv_sids if d in hiv_samples[s]["fc"]}
        for outer in range(5):
            tr_s = [s for s in hiv_sids if hiv_fold[s] != outer and d in hiv_samples[s]["fc"]]
            te_s = [s for s in hiv_sids if hiv_fold[s] == outer and d in hiv_samples[s]["fc"]]
            if not tr_s or not te_s: continue
            ytr = np.array([1 if hiv_samples[s]["fc"][d] >= HIV_FC_CUTOFF else 0 for s in tr_s])
            Xtr_h = np.array([[raw_sc[s]] for s in tr_s]); Xte_h = np.array([[raw_sc[s]] for s in te_s])
            if len(np.unique(ytr)) < 2:
                for s in te_s: hivdb_cal[d][s] = float(ytr.mean()); hiv_lr[d][s] = float(ytr.mean())
                continue
            clf_h = LogisticRegression(C=1.0, max_iter=500).fit(Xtr_h, ytr)
            for s, pv in zip(te_s, clf_h.predict_proba(Xte_h)[:, 1]): hivdb_cal[d][s] = float(pv)
            cnt = defaultdict(int)
            for s in tr_s:
                for m in hiv_samples[s]["muts"]: cnt[m] += 1
            vocab = sorted(m for m, c in cnt.items() if c >= 2)
            vidx = {m: i for i, m in enumerate(vocab)}
            Xtr = np.zeros((len(tr_s), max(1, len(vocab))), dtype=np.float32)
            Xte = np.zeros((len(te_s), max(1, len(vocab))), dtype=np.float32)
            for i, s in enumerate(tr_s):
                for m in hiv_samples[s]["muts"]:
                    if m in vidx: Xtr[i, vidx[m]] = 1.0
            for i, s in enumerate(te_s):
                for m in hiv_samples[s]["muts"]:
                    if m in vidx: Xte[i, vidx[m]] = 1.0
            clf_lr = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
            for s, pv in zip(te_s, clf_lr.predict_proba(Xte)[:, 1]): hiv_lr[d][s] = float(pv)
    hiv_probs["hivdb_9_8_calibrated"] = hivdb_cal
    hiv_probs["baseline_l2_logistic"] = hiv_lr

    hiv_contrasts = [
        ("v8_mechanistic_full", "v8_mechanistic_no_kg"),
        ("v8_mechanistic_full", "v8_mechanistic_shuffled"),
        ("v8_mechanistic_full", "hivdb_9_8_calibrated"),
        ("v8_mechanistic_full", "baseline_l2_logistic"),
    ]
    hiv_strict_20k = evaluate_strict_panel(hiv_y, hiv_probs, hiv_drugs, hiv_cl, hiv_contrasts, n_boot=20000, seed=20261227)

    # Export compact HIV-1 archive!
    hiv_save_models = ["v8_mechanistic_full", "v8_mechanistic_no_kg", "v8_mechanistic_shuffled", "hivdb_9_8_calibrated", "baseline_l2_logistic"]
    _write_gz_json(ARCHIVE_DIR / "hiv1_eval.json.gz", {
        "cohort": "hiv1",
        "drugs": hiv_drugs,
        "sids": hiv_sids,
        "clusters": {s: str(hiv_cl[s]) for s in hiv_sids},
        "labels": hiv_y,
        "probs": {m: _round_probs({d: {s: hiv_probs[m][d][s] for s in hiv_y[d] if s in hiv_probs[m].get(d, {})} for d in hiv_drugs}) for m in hiv_save_models},
    })

    print(
        f"[R3 PA+HIV] HIV strict 20k full={hiv_strict_20k['models']['v8_mechanistic_full']['macro_brier']} "
        f"{hiv_strict_20k['models']['v8_mechanistic_full']['brier_ci95']}, "
        f"xml_parsed={xml_audit['parsed_clauses']}/{xml_audit['total_clauses']} (skip={xml_audit['skipped_clauses']}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "pa_scored_ids_per_arm": {"n_input": len(pa_sids), "n_with_any_label": len({s for dm in pa_y.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(pa_y, pa_probs, pa_drugs)},
        "pa_endpoint_dictionary": _endpoint_table(pa_y, pa_probs, pa_drugs, "v9_sio_do_no_curated", "card_rgi_filtered"),
        "hiv_strict_20k": hiv_strict_20k,
        "hiv_scored_ids_per_arm": {"n_input": len(hiv_sids), "n_with_any_label": len({s for dm in hiv_y.values() for s in dm}), "per_model": _paired_scored_ids_per_arm(hiv_y, hiv_probs, hiv_drugs)},
        "hiv_endpoint_dictionary": _endpoint_table(hiv_y, hiv_probs, hiv_drugs, "v8_mechanistic_full", "hivdb_9_8_calibrated", extra_meta={d: {"xml_clauses": xml_audit["per_drug"].get(d)} for d in hiv_drugs}),
        "hivdb_xml_clause_audit": xml_audit,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "schema": "causamr-r3-remediation-audit-v1",
        "r3_owl_robot": audit_r3_owl_robot(),
        "r3_sa": audit_r3_sa(),
        "r3_tb": audit_r3_tb(),
        "r3_pa_hiv": audit_r3_pa_and_hiv(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "r3_remediation_audit.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

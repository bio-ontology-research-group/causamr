#!/usr/bin/env python3
"""Independent full-cohort verification across all 5 kingdoms + OWL reasoning set-diff audit.

Checks directly from raw packs, saved individual OOF/external predictions, and OWL XML files:
  1. OWL SubClassOf set-diff audit explaining the 39 asserted pairs absent from ELK reasoned output
     and verifying 0 unsatisfiable classes and all ELK-inferred role counts.
  2. PA adapter normalization audit quantifying exact coverage of hardcoded gene-family rules vs
     direct OWL locus matching.
  3. Zero-leakage split integrity check across all 5 kingdoms (TB, PA, HIV-1, Fungi, Public SA vs Saudi).
  4. Independent metric recomputation (Brier, AUROC, F1, 10-bin ECE, Sens, Spec) + 20,000-rep
     paired cluster-bootstrap 95% CIs across all 5 kingdoms from individual predictions.
  5. TB Rv0678 x mmpL5/S5 clinical double-mutant clonality & lineage/component stratification.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.knowledge.neural.mechanistic.benchmark_fungi import FUNGI_DRUGS, load_fungamr
from common.knowledge.neural.mechanistic.benchmark_hiv1 import (
    DRUG_ORDER as HIV_DRUG_ORDER,
    FC_CUTOFF as HIV_FC_CUTOFF,
    cluster_sequences_jaccard,
    parse_hiv_datasets,
    parse_hivdb_xml,
    score_hivdb_isolate,
)
from common.knowledge.neural.mechanistic.do_intervention import (
    _PA_ACQ_FAMILY_RULES,
    _PA_INTRINSIC_PREFIXES,
)
from common.knowledge.neural.mechanistic.evaluate_sa_v8_public import AB_NORM, mash_clusters

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
OUT = CK / "ismb2027" / "audit"


def parse_subclass_pairs(owl_path: Path):
    """Extract all atomic (subClass, superClass) IRI pairs and owl:Nothing equivalents from RDF/XML."""
    RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    RDFS = "{http://www.w3.org/2000/01/rdf-schema#}"
    OWL = "{http://www.w3.org/2002/07/owl#}"
    NOTHING = "http://www.w3.org/2002/07/owl#Nothing"

    pairs = set()
    unsat = set()
    equiv_pairs = set()
    tree = ET.parse(owl_path)
    root = tree.getroot()
    for cls in root.findall(f"{OWL}Class"):
        about = cls.attrib.get(f"{RDF}about")
        if not about:
            continue
        for sc in cls.findall(f"{RDFS}subClassOf"):
            res = sc.attrib.get(f"{RDF}resource")
            if res:
                pairs.add((about, res))
                if res == NOTHING and about != NOTHING:
                    unsat.add(about)
        for eq in cls.findall(f"{OWL}equivalentClass"):
            res = eq.attrib.get(f"{RDF}resource")
            if res:
                equiv_pairs.add((about, res))
                if res == NOTHING and about != NOTHING:
                    unsat.add(about)
    return pairs, equiv_pairs, unsat


def audit_owl():
    t0 = time.monotonic()
    sio_dir = CK / "sio_owl_v9"
    asserted_p, asserted_eq, asserted_unsat = parse_subclass_pairs(sio_dir / "nelly-amr-sio-asserted-merged.owl")
    reasoned_p, reasoned_eq, reasoned_unsat = parse_subclass_pairs(sio_dir / "nelly-amr-sio-reasoned-elk.owl")
    hermit_p, hermit_eq, hermit_unsat = parse_subclass_pairs(sio_dir / "nelly-amr-sio-hermit-verified.owl")

    dropped = sorted(asserted_p - reasoned_p)
    inferred = sorted(reasoned_p - asserted_p)

    # Check if each dropped (a, b) is still reachable transitively in reasoned_p (i.e., redundant direct edge reduced by ROBOT/ELK!)
    adj = defaultdict(set)
    for a, b in reasoned_p:
        adj[a].add(b)
    for a, b in reasoned_eq:
        adj[a].add(b)
        adj[b].add(a)

    def reachable(src, dst):
        seen = {src}
        stack = [src]
        while stack:
            u = stack.pop()
            if u == dst:
                return True
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return False

    dropped_analysis = []
    n_redundant_still_entailed = 0
    n_self_or_thing = 0
    for a, b in dropped:
        is_self_or_thing = (a == b) or b.endswith("#Thing")
        still_ent = reachable(a, b)
        if is_self_or_thing:
            n_self_or_thing += 1
        if still_ent:
            n_redundant_still_entailed += 1
        dropped_analysis.append({
            "sub": a,
            "sup": b,
            "self_or_owl_thing": is_self_or_thing,
            "still_entailed_in_reasoned": still_ent,
        })

    def ns_of(iri):
        if "SIO_" in iri:
            return "SIO"
        if "ARO_" in iri:
            return "ARO"
        if "w3id.org/nelly/amr#" in iri:
            return "NELLY"
        return "OTHER"

    inferred_by_ns = Counter(f"{ns_of(a)}->{ns_of(b)}" for a, b in inferred)
    dropped_by_ns = Counter(f"{ns_of(a)}->{ns_of(b)}" for a, b in dropped)

    print(
        f"[OWL audit] asserted={len(asserted_p)} reasoned={len(reasoned_p)} "
        f"inferred={len(inferred)} dropped={len(dropped)} "
        f"(still_entailed={n_redundant_still_entailed}, self_or_thing={n_self_or_thing}, "
        f"elk_unsat={len(reasoned_unsat)}, hermit_unsat={len(hermit_unsat)}) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "asserted_subclass_pairs": len(asserted_p),
        "reasoned_elk_subclass_pairs": len(reasoned_p),
        "newly_inferred_pairs": len(inferred),
        "asserted_not_direct_in_reasoned": len(dropped),
        "dropped_still_entailed_transitively": n_redundant_still_entailed,
        "dropped_self_or_owl_thing": n_self_or_thing,
        "dropped_truly_lost": len(dropped) - sum(1 for r in dropped_analysis if r["still_entailed_in_reasoned"] or r["self_or_owl_thing"]),
        "elk_unsatisfiable_classes": len(reasoned_unsat),
        "hermit_unsatisfiable_classes": len(hermit_unsat),
        "inferred_by_namespace": dict(inferred_by_ns),
        "dropped_by_namespace": dict(dropped_by_ns),
        "dropped_pairs_detail": dropped_analysis,
    }


def audit_pa_adapter():
    """Quantify exact coverage of _PA_ACQ_FAMILY_RULES & _PA_INTRINSIC_PREFIXES in the PA cohort."""
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa = json.load(f)
    total_ev = 0
    n_pao1_lof_or_var = 0
    n_amrf_intrinsic_filtered = 0
    n_amrf_family_mapped = 0
    n_amrf_unmapped = 0
    mapped_families = Counter()
    for g in pa["gids"]:
        for ev in pa["sample_events"][g]:
            total_ev += 1
            feat = ev["feature"]
            if feat.startswith("PAO1_"):
                n_pao1_lof_or_var += 1
                continue
            sym = feat.split(":", 1)[-1].split("|", 1)[-1].lower()
            if any(sym.startswith(px) for px in _PA_INTRINSIC_PREFIXES):
                n_amrf_intrinsic_filtered += 1
                continue
            matched = False
            for prefixes, classes in _PA_ACQ_FAMILY_RULES:
                if any(sym.startswith(px) for px in prefixes):
                    n_amrf_family_mapped += 1
                    for c in classes:
                        mapped_families[c] += 1
                    matched = True
                    break
            if not matched:
                n_amrf_unmapped += 1
    return {
        "n_genomes": len(pa["gids"]),
        "total_events": total_ev,
        "pao1_chromosomal_events": n_pao1_lof_or_var,
        "amrf_intrinsic_filtered_events": n_amrf_intrinsic_filtered,
        "amrf_family_rule_mapped_events": n_amrf_family_mapped,
        "amrf_unmapped_to_circuit_events": n_amrf_unmapped,
        "mapped_owl_acquired_classes": dict(mapped_families),
    }


def compute_ece(y, p, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def evaluate_models_clustered(y_by_d, probs_by_model, drugs, cluster_of, n_boot=20000, seed=20261227, paired_contrasts=()):
    """Compute exact macro metrics + 20,000-rep cluster bootstrap CIs and paired contrasts."""
    cl_list = sorted(set(cluster_of.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(seed)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=n_boot).astype(np.float64)

    metrics = {}
    boot_dists = {}
    for m, pmap in probs_by_model.items():
        brs, aucs, f1s, eces, senss, specs = [], [], [], [], [], []
        dist = np.zeros(n_boot, dtype=np.float64)
        used = 0
        total_obs = 0
        for d in drugs:
            sids = sorted(s for s in y_by_d.get(d, {}) if s in pmap.get(d, {}) and s in cluster_of)
            if not sids:
                continue
            used += 1
            total_obs += len(sids)
            y = np.array([float(y_by_d[d][s]) for s in sids])
            p = np.array([float(pmap[d][s]) for s in sids])
            br = float(np.mean((p - y) ** 2))
            yh = (p >= 0.5).astype(np.float64)
            tp = int(((yh == 1) & (y == 1)).sum())
            fn = int(((yh == 0) & (y == 1)).sum())
            fp = int(((yh == 1) & (y == 0)).sum())
            tn = int(((yh == 0) & (y == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
            ece = compute_ece(y, p)
            brs.append(br)
            if not np.isnan(auc):
                aucs.append(auc)
            f1s.append(f1)
            eces.append(ece)
            senss.append(sens)
            specs.append(spec)

            cn = np.zeros(n_cl)
            cse = np.zeros(n_cl)
            for s, yv, pv in zip(sids, y, p):
                ci = cl_idx[cluster_of[s]]
                cn[ci] += 1.0
                cse[ci] += (pv - yv) ** 2
            dist += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
        dist /= max(used, 1)
        boot_dists[m] = dist
        metrics[m] = {
            "n_drugs": used,
            "n_obs": total_obs,
            "macro_brier": round(float(np.mean(brs)), 5),
            "brier_ci95": [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)],
            "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
            "macro_f1": round(float(np.mean(f1s)), 4),
            "macro_ece": round(float(np.mean(eces)), 5),
            "macro_sens": round(float(np.mean(senss)), 4),
            "macro_spec": round(float(np.mean(specs)), 4),
        }

    contrasts = {}
    for m1, m2 in paired_contrasts:
        if m1 in boot_dists and m2 in boot_dists:
            diff = boot_dists[m1] - boot_dists[m2]
            obs_diff = metrics[m1]["macro_brier"] - metrics[m2]["macro_brier"]
            contrasts[f"{m1}_minus_{m2}"] = {
                "obs_diff": round(obs_diff, 6),
                "ci95_low": round(float(np.percentile(diff, 2.5)), 6),
                "ci95_high": round(float(np.percentile(diff, 97.5)), 6),
                "excludes_zero": bool(float(np.percentile(diff, 2.5)) > 0 or float(np.percentile(diff, 97.5)) < 0),
            }
    return {"n_clusters": n_cl, "models": metrics, "paired_contrasts": contrasts}


def check_fold_leakage(fold_of, cluster_of):
    """Verify every cluster appears in strictly one CV fold."""
    cl_folds = defaultdict(set)
    for sid, f in fold_of.items():
        if sid in cluster_of:
            cl_folds[cluster_of[sid]].add(f)
    leaked = [c for c, fs in cl_folds.items() if len(fs) > 1]
    return {
        "n_items": len(fold_of),
        "n_clusters": len(cl_folds),
        "n_leaked_clusters": len(leaked),
        "fold_sizes": dict(sorted(Counter(fold_of.values()).items())),
    }


def audit_tb():
    t0 = time.monotonic()
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt") as f:
        pack = json.load(f)
    drugs = pack["drug_codes"]
    who_gap = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]
    sids = sorted(pack["sample_events"].keys())
    leak = check_fold_leakage(pack["fold_of"], pack["group_of"])

    y_by_d = {d: {s: (1.0 if pack["labels"][s][d] == "R" else 0.0) for s in sids if d in pack["labels"][s]} for d in drugs}

    # Load all saved v9 & key v8 individual OOFs + WHO v2 official predictions
    probs = {}
    for name, p in [
        ("v9_sio_do_full", CK / "v9_sio_do/tb/oof_v9_sio_do_full.json"),
        ("v9_sio_do_no_rgcn", CK / "v9_sio_do/tb/oof_v9_sio_do_no_rgcn.json"),
        ("v9_sio_kg_only_full", CK / "v9_sio_do/tb/oof_v9_sio_kg_only_full.json"),
        ("v9_sio_do_no_curated", CK / "v9_sio_do/tb/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/tb/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_res_mech", CK / "tb/output/oof_mechanistic_no_res_mech.json"),
        ("v8_mechanistic_full", CK / "tb/output/oof_mechanistic_full.json"),
        ("v8_mechanistic_no_kg", CK / "tb/output/oof_mechanistic_no_kg.json"),
    ]:
        if p.exists():
            probs[name] = json.loads(p.read_text())["probs"]

    # Official WHO v2 from pack['who_v2']
    who_v2_probs = {d: {} for d in drugs}
    for s in sids:
        wm = pack["who_v2"].get(s, {})
        for d in drugs:
            if d in wm:
                val = wm[d]
                who_v2_probs[d][s] = 1.0 if val in ("R", 1, True) else 0.0
    probs["WHO_v2_official"] = who_v2_probs

    contrasts = [
        ("v9_sio_do_full", "v9_sio_kg_only_full"),
        ("v9_sio_do_full", "v8_mechanistic_full"),
        ("v9_sio_do_full", "v8_mechanistic_no_kg"),
        ("v9_sio_do_full", "v9_sio_do_shuffled"),
        ("v9_sio_do_full", "WHO_v2_official"),
        ("v9_sio_do_no_rgcn", "v9_sio_kg_only_full"),
    ]
    eval_16 = evaluate_models_clustered(y_by_d, probs, drugs, pack["group_of"], paired_contrasts=contrasts)
    eval_6 = evaluate_models_clustered(y_by_d, probs, who_gap, pack["group_of"], paired_contrasts=contrasts)

    # Clonality & lineage/component breakdown of TB Rv0678 x mmpL5/S5 double-mutants & BDQ-R Rv0678 isolates
    dm_all, dm_bdq, dm_cfz, rv678_bdq_r = [], [], [], []
    for s in sids:
        feats = [e["feature"] for e in pack["sample_events"][s]]
        has_678 = any("Rv0678" in f for f in feats)
        has_mmp_lof = any(("Rv0676c|LOF" in f or "Rv0677c|LOF" in f) for f in feats)
        if has_678 and has_mmp_lof:
            dm_all.append(s)
            if "BDQ" in pack["labels"][s]:
                dm_bdq.append(s)
            if "CFZ" in pack["labels"][s]:
                dm_cfz.append(s)
        elif has_678 and pack["labels"][s].get("BDQ") == "R":
            rv678_bdq_r.append(s)

    def _lin_str(val):
        if isinstance(val, dict):
            for k in ("major_lineage", "lineage", "major", "name", "id"):
                if k in val and val[k] is not None:
                    return str(val[k])
            return json.dumps(val, sort_keys=True)
        return str(val)

    def cl_summary(id_list):
        comps = Counter(pack["group_of"][s] for s in id_list)
        lins = Counter(_lin_str(pack["lineages"].get(s, "unknown")) for s in id_list)
        return {
            "n_isolates": len(id_list),
            "n_distinct_components": len(comps),
            "top_component_sizes": [cnt for _, cnt in comps.most_common(5)],
            "lineages": dict(lins),
        }

    epistasis_clonality = {
        "all_double_mutants": cl_summary(dm_all),
        "bdq_labeled_double_mutants": cl_summary(dm_bdq),
        "cfz_labeled_double_mutants": cl_summary(dm_cfz),
        "rv678_intact_bdq_R_isolates": cl_summary(rv678_bdq_r),
    }
    print(f"[TB audit] leak={leak['n_leaked_clusters']}, dm_bdq_comps={epistasis_clonality['bdq_labeled_double_mutants']['n_distinct_components']} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "leakage": leak,
        "all_16_drugs": eval_16,
        "who_gap_6_drugs": eval_6,
        "epistasis_clonality": epistasis_clonality,
    }


def audit_pa():
    t0 = time.monotonic()
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pack = json.load(f)
    gids, drugs = pack["gids"], pack["drug_order"]
    leak = check_fold_leakage(pack["fold_of"], pack["clusters"])
    y_by_d = {d: {g: (1.0 if pack["labels"][g][d] == "R" else 0.0) for g in gids if d in pack["labels"][g]} for d in drugs}

    probs = {}
    for name, p in [
        ("v9_sio_do_full", CK / "v9_sio_do/pa/oof_v9_sio_do_full.json"),
        ("v9_sio_do_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_do_no_curated.json"),
        ("v9_sio_do_no_rgcn", CK / "v9_sio_do/pa/oof_v9_sio_do_no_rgcn.json"),
        ("v9_sio_kg_only_no_curated", CK / "v9_sio_do/pa/oof_v9_sio_kg_only_no_curated.json"),
        ("v9_sio_do_shuffled", CK / "v9_sio_do/pa/oof_v9_sio_do_shuffled.json"),
        ("v8_mechanistic_no_curated", CK / "paeruginosa/output/oof_mechanistic_no_curated.json"),
        ("v8_mechanistic_full", CK / "paeruginosa/output/oof_mechanistic_full.json"),
        ("v8_mechanistic_no_kg", CK / "paeruginosa/output/oof_mechanistic_no_kg.json"),
    ]:
        if p.exists():
            probs[name] = json.loads(p.read_text())["probs"]
    for cname, gmap in pack["caller_calls"].items():
        probs[cname] = {d: {g: (1.0 if d in gmap.get(g, []) else 0.0) for g in gids} for d in drugs}

    contrasts = [
        ("v9_sio_do_no_curated", "v9_sio_kg_only_no_curated"),
        ("v9_sio_do_no_curated", "v8_mechanistic_no_kg"),
        ("v9_sio_do_no_curated", "v9_sio_do_shuffled"),
        ("v9_sio_do_no_curated", "card_rgi_filtered"),
        ("v9_sio_do_no_curated", "amrfinder_4_2_7_raw"),
        ("v9_sio_do_full", "v8_mechanistic_full"),
    ]
    ev = evaluate_models_clustered(y_by_d, probs, drugs, pack["clusters"], paired_contrasts=contrasts)
    print(f"[PA audit] leak={leak['n_leaked_clusters']} in {time.monotonic() - t0:.1f}s", flush=True)
    return {"leakage": leak, "evaluation": ev, "adapter_coverage": audit_pa_adapter()}


def audit_hiv1():
    t0 = time.monotonic()
    pack = json.loads((CK / "hiv1/output/hiv1_pack.json").read_text())
    sids = pack["sample_ids"]
    drugs = pack["drug_names"]
    diris = pack["drug_iris"]
    fold_of = pack["fold_of_sample"]

    # Reconstruct exact Jaccard >= 0.65 sequence clusters from raw Stanford HIVDB datasets
    raw_dir = CK / "hiv1/raw"
    samples = parse_hiv_datasets(raw_dir)
    clusters = cluster_sequences_jaccard(sids, samples, tau=0.65)
    leak = check_fold_leakage(fold_of, clusters)
    assert leak["n_leaked_clusters"] == 0, f"HIV-1 cluster leakage detected: {leak}"

    y_by_d = {dn: {} for dn in drugs}
    for s in sids:
        sl = pack["sample_labels"].get(s, {})
        for dn, di in zip(drugs, diris):
            if di in sl and sl[di] in ("R", "S"):
                y_by_d[dn][s] = 1.0 if sl[di] == "R" else 0.0

    probs = {}
    for p in sorted((CK / "hiv1/output").glob("oof_*.json")):
        d = json.loads(p.read_text())
        probs[f"v8_{d['mode']}"] = d["probs"]

    # Deterministic OOF Stanford HIVDB 9.8 calibrated & L2-LR on identical 5 cluster folds
    drug_rules, _ = parse_hivdb_xml(raw_dir / "HIVDB_latest.xml")
    hivdb_cal = {d: {} for d in drugs}
    l2_lr = {d: {} for d in drugs}
    for d in drugs:
        grps = drug_rules.get(d, [])
        raw_sc = {s: score_hivdb_isolate(samples[s]["pos_aas"], grps) for s in sids if d in samples[s]["fc"]}
        for outer in range(5):
            tr_s = [s for s in sids if fold_of[s] != outer and d in samples[s]["fc"]]
            te_s = [s for s in sids if fold_of[s] == outer and d in samples[s]["fc"]]
            if not tr_s or not te_s:
                continue
            ytr = np.array([1 if samples[s]["fc"][d] >= HIV_FC_CUTOFF else 0 for s in tr_s])
            Xtr_h = np.array([[raw_sc[s]] for s in tr_s])
            Xte_h = np.array([[raw_sc[s]] for s in te_s])
            if len(np.unique(ytr)) < 2:
                for s in te_s:
                    hivdb_cal[d][s] = float(ytr.mean())
                    l2_lr[d][s] = float(ytr.mean())
                continue
            clf_h = LogisticRegression(C=1.0, max_iter=500).fit(Xtr_h, ytr)
            for s, pv in zip(te_s, clf_h.predict_proba(Xte_h)[:, 1]):
                hivdb_cal[d][s] = float(pv)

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
            clf_lr = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, ytr)
            for s, pv in zip(te_s, clf_lr.predict_proba(Xte)[:, 1]):
                l2_lr[d][s] = float(pv)

    probs["hivdb_9_8_calibrated"] = hivdb_cal
    probs["baseline_l2_logistic"] = l2_lr

    contrasts = [
        ("v8_mechanistic_full", "v8_mechanistic_no_kg"),
        ("v8_mechanistic_full", "v8_mechanistic_shuffled"),
        ("v8_mechanistic_full", "v8_mechanistic_curated_only"),
        ("v8_mechanistic_full", "v8_mechanistic_no_curated"),
        ("v8_mechanistic_full", "v8_mechanistic_no_rgcn"),
        ("v8_mechanistic_full", "hivdb_9_8_calibrated"),
        ("v8_mechanistic_full", "baseline_l2_logistic"),
    ]
    ev = evaluate_models_clustered(y_by_d, probs, drugs, clusters, n_boot=20000, paired_contrasts=contrasts)
    print(f"[HIV1 audit] n={len(sids)}, clusters={leak['n_clusters']}, leak={leak['n_leaked_clusters']} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_samples": len(sids),
        "n_drugs": len(drugs),
        "leakage": leak,
        "fold_sizes": leak["fold_sizes"],
        "evaluation": ev,
    }


def audit_fungi():
    t0 = time.monotonic()
    pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    strains = pack["strains"]
    drugs = pack["drug_names"]
    diris = pack["drug_iris"]
    fold_of = pack["fold_of"]

    # Reconstruct exact SNP-distance <= 0.04 single-linkage clades from 1002 Yeast matrix
    dist_strains = []
    dist_mat = []
    with gzip.open(CK / "fungi/raw/yeast1002/1011DistanceMatrixBasedOnSNPs.tab.gz", "rt") as f:
        _ = f.readline()
        for ln in f:
            p = ln.strip().split("\t")
            dist_strains.append(p[0].strip())
            dist_mat.append([float(x) if x not in ("NA", "") else 1.0 for x in p[1:]])
    dist_idx = {s: i for i, s in enumerate(dist_strains)}
    D = np.array(dist_mat, dtype=np.float32)
    parent = {s: s for s in strains}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, s1 in enumerate(strains):
        i1 = dist_idx[s1]
        for j in range(i + 1, len(strains)):
            s2 = strains[j]
            if D[i1, dist_idx[s2]] <= 0.04:
                ra, rb = find(s1), find(s2)
                if ra != rb:
                    parent[ra] = rb
    comp, clusters = {}, {}
    for s in strains:
        r = find(s)
        if r not in comp:
            comp[r] = f"yeast_cl_{len(comp)}"
        clusters[s] = comp[r]
    leak = check_fold_leakage(fold_of, clusters)
    assert leak["n_leaked_clusters"] == 0, f"Fungi clade leakage detected: {leak}"

    y_by_d = {dn: {} for dn in drugs}
    for s in strains:
        sl = pack["sample_labels"].get(s, {})
        for dn, di in zip(drugs, diris):
            if di in sl and sl[di] in ("R", "S"):
                y_by_d[dn][s] = 1.0 if sl[di] == "R" else 0.0

    probs = {}
    for p in sorted((CK / "fungi/output").glob("oof_*.json")):
        d = json.loads(p.read_text())
        probs[f"v8_{d['mode']}"] = d["probs"]

    # Deterministic FungAMR rule lookup & Random Forest on identical 5 SNP-clade folds
    gene_drug_conf = load_fungamr(CK / "fungi/raw/FungAMR/FungAMR_070425.tsv")
    events_by_s = {s: [ev["feature"] for ev in pack["sample_events"][s]] for s in strains}
    fung_rule = {d: {} for d in drugs}
    for d in drugs:
        aliases = FUNGI_DRUGS[d][5]
        for s in strains:
            hit = any(any(al in gene_drug_conf.get(e.split(":", 1)[1], {}) for al in aliases) for e in events_by_s[s])
            fung_rule[d][s] = 1.0 if hit else 0.0
    probs["fungamr_rule_lookup"] = fung_rule

    ev_list = sorted({e for es in events_by_s.values() for e in es})
    ev_idx = {e: i for i, e in enumerate(ev_list)}
    s_idx = {s: i for i, s in enumerate(strains)}
    X_all = np.zeros((len(strains), len(ev_list)), dtype=np.float32)
    for i, s in enumerate(strains):
        for e in events_by_s[s]:
            X_all[i, ev_idx[e]] = 1.0
    rf_probs = {d: {} for d in drugs}
    for d in drugs:
        for outer in range(5):
            tr_i = [s_idx[s] for s in strains if fold_of[s] != outer and s in y_by_d[d]]
            te_i = [s_idx[s] for s in strains if fold_of[s] == outer and s in y_by_d[d]]
            ytr = np.array([int(y_by_d[d][strains[i]]) for i in tr_i])
            rf_c = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(X_all[tr_i], ytr)
            for idx_s, pv in zip(te_i, rf_c.predict_proba(X_all[te_i])[:, 1]):
                rf_probs[d][strains[idx_s]] = float(pv)
    probs["baseline_rf"] = rf_probs

    contrasts = [
        ("v8_mechanistic_full", "v8_mechanistic_no_kg"),
        ("v8_mechanistic_full", "v8_mechanistic_shuffled"),
        ("baseline_rf", "v8_mechanistic_full"),
        ("baseline_rf", "v8_mechanistic_no_kg"),
    ]
    ev = evaluate_models_clustered(y_by_d, probs, drugs, clusters, n_boot=20000, paired_contrasts=contrasts)
    print(f"[Fungi audit] n={len(strains)}, clades={leak['n_clusters']}, leak={leak['n_leaked_clusters']} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_strains": len(strains),
        "n_drugs": len(drugs),
        "leakage": leak,
        "fold_sizes": leak["fold_sizes"],
        "evaluation": ev,
    }


def audit_saudi():
    """Independent 20,000-rep Mash-cluster audit of Saudi PRJEB59751 (n=582) models, baselines, hybrid replay & specificity."""
    t0 = time.monotonic()
    saudi_root = BASE / "mrsa-mechanistic-v6/saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import build_mash_clusters, parse_saudi_ast
    from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
        DRUGS_PANEL_B11_CLEAN,
        DRUGS_PANEL_B12,
        DRUGS_SPEC_ONLY,
    )

    qc_pass_ids = set()
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["qc_pass"].strip().lower() == "true":
                qc_pass_ids.add(r["sample_id"])
    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", qc_pass_ids, count_i_as_r=False)
    eval_ids = sorted({s for dm in y_qc.values() for s in dm})
    clusters_qc = build_mash_clusters(saudi_root / "features/saudi_pairwise.tsv", eval_ids, threshold=0.005)
    if isinstance(clusters_qc, dict):
        first_v = next(iter(clusters_qc.values()))
        cl_map = {s: ci for ci, mems in clusters_qc.items() for s in mems} if isinstance(first_v, (list, set, tuple)) else clusters_qc
    else:
        cl_map = {s: ci for ci, mems in enumerate(clusters_qc) for s in mems}

    def _alias_trim(pm):
        out_m = dict(pm)
        if "cotrimoxazole" not in out_m and "trimethoprim" in out_m:
            out_m["cotrimoxazole"] = out_m["trimethoprim"]
        return out_m

    frozen_saudi = json.loads((CK / "v9_sio_do/saudi_locked/saudi_v8_v9_frozen_preds_fp64.json").read_text())["models"]
    sa_kg = json.loads((CK / "ismb2027/matched_ablations/sa_v9_sio_kg_only_full/saudi_preds_fp64.json").read_text())
    callers = json.loads((saudi_root / "predictions/saudi_clinical_callers.json").read_text())["callers"]
    tabular = json.loads((saudi_root / "predictions/saudi_tabular_sota.json").read_text())["models_14drug"]
    amr_gnn = json.loads((saudi_root / "predictions/saudi_amr_gnn.json").read_text())["models_14drug"]

    probs = {
        "v9_sio_do_full_cal": frozen_saudi["v9_sio_do_full_cal"],
        "v9_sio_kg_only_full_cal": sa_kg["cal"],
        "v9_dual_sio_do_full": frozen_saudi["v9_dual_sio_do_full"],
        "v9_dual_kg_only_full": sa_kg["dual"],
        "card_rgi_6_0_8_filtered": callers["card_rgi_6_0_8_filtered"]["probs"],
        "amrfinder_4_2_7_raw_rules": callers["amrfinder_4_2_7_raw_rules"]["probs"],
        "resfinder_abricate_90": callers["resfinder_abricate_90"]["probs"],
        "fistarol_ext14_presence_gbt": _alias_trim(tabular["fistarol_ext14_presence_gbt"]),
        "amr_gnn_ext14_inductive": _alias_trim(amr_gnn["amr_gnn_ext14_inductive"]),
    }

    c11 = [
        ("v9_sio_do_full_cal", "v9_sio_kg_only_full_cal"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_full_cal", "amrfinder_4_2_7_raw_rules"),
        ("v9_sio_do_full_cal", "resfinder_abricate_90"),
        ("v9_sio_do_full_cal", "fistarol_ext14_presence_gbt"),
        ("v9_sio_do_full_cal", "amr_gnn_ext14_inductive"),
    ]
    c12 = [
        ("v9_dual_sio_do_full", "v9_dual_kg_only_full"),
        ("v9_dual_sio_do_full", "card_rgi_6_0_8_filtered"),
        ("v9_dual_sio_do_full", "amrfinder_4_2_7_raw_rules"),
        ("v9_dual_sio_do_full", "v9_sio_do_full_cal"),
    ]
    ev11 = evaluate_models_clustered(y_qc, probs, DRUGS_PANEL_B11_CLEAN, cl_map, n_boot=20000, paired_contrasts=c11)
    ev12 = evaluate_models_clustered(y_qc, probs, DRUGS_PANEL_B12, cl_map, n_boot=20000, paired_contrasts=c12)

    # Exact replay of CLSI hybrid rule contribution across all 6,922 Panel B12 tests
    cat_calls = callers["catalogue_18drug_clsi_meca"]["calls"]
    cat_probs = callers["catalogue_18drug_clsi_meca"]["probs"]
    n_total_b12 = 0
    n_fixed_by_rule = 0
    for d in DRUGS_PANEL_B12:
        for s in y_qc.get(d, {}):
            n_total_b12 += 1
            pc = cat_probs.get(d, {}).get(s)
            cc = cat_calls.get(d, {}).get(s)
            if d == "cefoxitin" and pc is not None:
                n_fixed_by_rule += 1
            elif cc == "R" and pc is not None and pc >= 0.5:
                n_fixed_by_rule += 1

    # Exact last-line & low-prevalence specificity audit (6 drugs)
    spec_total_s = 0
    spec_fp_hybrid = 0
    spec_card_vanc_fp = 0
    spec_card_vanc_n = 0
    spec_card_teic_fp = 0
    spec_card_teic_n = 0
    for d in DRUGS_SPEC_ONLY:
        for s, yv in y_qc.get(d, {}).items():
            if yv == 0.0:
                spec_total_s += 1
                if frozen_saudi["v9_dual_sio_do_full"].get(d, {}).get(s, 0.0) >= 0.5:
                    spec_fp_hybrid += 1
                cp = callers["card_rgi_6_0_8_filtered"]["probs"].get(d, {}).get(s, 0.0)
                if d == "vancomycin":
                    spec_card_vanc_n += 1
                    if cp >= 0.5:
                        spec_card_vanc_fp += 1
                elif d == "teicoplanin":
                    spec_card_teic_n += 1
                    if cp >= 0.5:
                        spec_card_teic_fp += 1

    print(f"[Saudi audit] n={len(eval_ids)}, clusters={len(set(cl_map.values()))}, b12_obs={n_total_b12}, rule_fixed={n_fixed_by_rule} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_isolates": len(eval_ids),
        "n_clusters": len(set(cl_map.values())),
        "panel_b11_clean": ev11,
        "panel_b12": ev12,
        "hybrid_rule_replay": {
            "total_b12_tests": n_total_b12,
            "fixed_by_catalogue_rule": n_fixed_by_rule,
            "fixed_fraction": round(n_fixed_by_rule / max(n_total_b12, 1), 6),
        },
        "lastline_specificity": {
            "total_susceptible_tests": spec_total_s,
            "hybrid_false_positives": spec_fp_hybrid,
            "card_vancomycin_fp": spec_card_vanc_fp,
            "card_vancomycin_n": spec_card_vanc_n,
            "card_teicoplanin_fp": spec_card_teic_fp,
            "card_teicoplanin_n": spec_card_teic_n,
        },
    }


def audit_sa_public_and_overlap():
    t0 = time.monotonic()
    v6_work = BASE / "mrsa-mechanistic-v6"
    pack = json.loads((v6_work / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    train_ids = set(pack["sample_events"].keys())

    pb = v6_work / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    overlap_train_heldout = sorted(train_ids & held_qc_set)

    # Verify SA train 5-fold splits have zero isolate overlap across folds
    fold_tests = [set(fp["test_ids_features_only"]) for fp in pack["folds"].values()]
    fold_pairwise_overlap = sum(len(fold_tests[i] & fold_tests[j]) for i in range(len(fold_tests)) for j in range(i + 1, len(fold_tests)))

    # Independent scoring of SA public held-out 11D & 12D with 20,000-rep Mash cluster bootstrap
    labels = defaultdict(dict)
    with (v6_work / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            if ab and ph in ("resistant", "susceptible"):
                labels[gid][ab] = 1.0 if ph == "resistant" else 0.0
    cl_map = mash_clusters(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    drugs_11 = ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    drugs_12 = ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]
    y_by_d = {d: {g: labels[g][d] for g in held_qc_ids if d in labels[g]} for d in drugs_12}

    def _alias(pm):
        out_m = dict(pm)
        if "methicillin" not in out_m and "oxacillin" in out_m:
            out_m["methicillin"] = out_m["oxacillin"]
        return out_m

    callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    amr_gnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())

    probs = {
        "amrfinder_4_2_7_raw_rules": _alias(callers["amrfinder_4_2_7_raw_rules"]["probs"]),
        "card_rgi_6_0_8_filtered": _alias(callers["card_rgi_6_0_8_filtered"]["probs"]),
        "fistarol_copynum_gbt": _alias(tabular["models_14drug"]["fistarol_copy_number_gbt"]),
        "amr_gnn_inductive": _alias(amr_gnn["models_14drug"]["amr_gnn_inductive"]),
        "v8_mechanistic_no_kg_cal": _alias(json.loads((CK / "saureus_v8/output/mechanistic_no_kg/heldout_preds_fp64.json").read_text())["cal"]),
        "v8_mechanistic_no_rgcn_cal": _alias(json.loads((CK / "saureus_v8/output/mechanistic_no_rgcn/heldout_preds_fp64.json").read_text())["cal"]),
        "v9_sio_do_full_cal": _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_full/heldout_preds_fp64.json").read_text())["cal"]),
        "v9_sio_do_no_rgcn_cal": _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_no_rgcn/heldout_preds_fp64.json").read_text())["cal"]),
        "v9_sio_kg_only_no_rgcn_cal": _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_kg_only_no_rgcn/heldout_preds_fp64.json").read_text())["cal"]),
        "v9_sio_do_shuffled_cal": _alias(json.loads((CK / "v9_sio_do/sa/v9_sio_do_shuffled/heldout_preds_fp64.json").read_text())["cal"]),
    }

    contrasts = [
        ("v9_sio_do_no_rgcn_cal", "v9_sio_kg_only_no_rgcn_cal"),
        ("v9_sio_do_full_cal", "v8_mechanistic_no_kg_cal"),
        ("v9_sio_do_full_cal", "v9_sio_do_shuffled_cal"),
        ("v9_sio_do_full_cal", "fistarol_copynum_gbt"),
        ("v9_sio_do_full_cal", "amr_gnn_inductive"),
        ("v9_sio_do_full_cal", "card_rgi_6_0_8_filtered"),
    ]
    ev11 = evaluate_models_clustered(y_by_d, probs, drugs_11, cl_map, paired_contrasts=contrasts)
    ev12 = evaluate_models_clustered(y_by_d, probs, drugs_12, cl_map, paired_contrasts=contrasts)
    print(f"[SA public audit] train={len(train_ids)}, heldout={len(held_qc_ids)}, overlap={len(overlap_train_heldout)} in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "n_train": len(train_ids),
        "n_heldout_qc": len(held_qc_ids),
        "train_heldout_id_overlap": len(overlap_train_heldout),
        "train_cv_fold_overlap": fold_pairwise_overlap,
        "all_11drug_clean": ev11,
        "all_12drug_incl_cefoxitin": ev12,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = {
        "schema": "ismb2027-independent-audit-all5-v2",
        "owl": audit_owl(),
        "sa_public": audit_sa_public_and_overlap(),
        "sa_saudi": audit_saudi(),
        "tb": audit_tb(),
        "pa": audit_pa(),
        "hiv1": audit_hiv1(),
        "fungi": audit_fungi(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "independent_audit_all5.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""Compile a frozen v6 mechanistic KG into typed R-GCN tensors and pairwise features.

All graph indexing, R-GCN edge construction, and pairwise mechanistic compatibility
features phi(feature, drug) are derived strictly from the pinned v6 KG JSON.
No cohort outcomes or held-out labels are ever read here.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from .do_intervention import compile_do_circuit_spec

OBO = "http://purl.obolibrary.org/obo/"
SIO = "http://semanticscience.org/resource/"
SA_TAXON = "NCBITaxon:1280"

MODES = (
    "mechanistic_full",
    "mechanistic_no_curated",
    "mechanistic_curated_only",
    "mechanistic_no_drug_moa",
    "mechanistic_no_res_mech",
    "mechanistic_no_rgcn",
    "mechanistic_shuffled",
    "mechanistic_no_kg",
)

# Term-to-term relations propagated by the 2-layer R-GCN over the frozen KG prior.
TERM_RELATIONS = (
    "is_a",
    "inhibits_target",
    "inhibits_process",
    "has_chebi_role",
    "participates_in_mechanism",
    "acts_on_target",
    "confers_resistance_to",
    "regulates",
    "part_of_operon",
)
TERM_RELATIONS_V8 = TERM_RELATIONS + ("curated_confers_resistance_to",)

# Feature-to-term channels preserved separately (never collapsed into one flat bag).
FEATURE_CHANNELS = (
    "mapped_to_determinant",
    "participates_in_mechanism",
    "acts_on_target",
    "confers_resistance_to",
    "regulates",
    "part_of_operon",
    "annotated_with_go",
)
FEATURE_CHANNELS_V8 = FEATURE_CHANNELS + ("curated_confers_resistance_to",)

DRUG_CHANNELS = (
    "drug_class",
    "inhibits_target",
    "inhibits_process",
    "has_chebi_role",
)

SUBTYPES = ("UNKNOWN", "AMR", "POINT", "POINT_DISRUPT", "BIOCIDE", "METAL", "VIRULENCE")

# Broad root terms excluded from drug-class matching so every drug doesn't trivially match every feature
BROAD_DRUG_ROOTS = {
    OBO + "ARO_1000001",
    OBO + "ARO_1000003",
    OBO + "ARO_3000003",
}
BROAD_TARGET_ROOTS = {
    OBO + "ARO_1000001",
    OBO + "ARO_3000708",
}
INACTIVATION_OR_EFFLUX = {
    OBO + "ARO_0001004",  # antibiotic inactivation
    OBO + "ARO_0010000",  # antibiotic efflux
    OBO + "ARO_3000244",  # reduced permeability to antibiotic
}
# Beta-lactamase-resistant drugs (penicillinases like blaZ do NOT hydrolyze these)
BETA_LACTAMASE_RESISTANT_DRUGS = {
    OBO + "ARO_0000008",  # cefoxitin
    OBO + "ARO_0000056",  # oxacillin
    OBO + "ARO_0000015",  # methicillin
}
PENICILLINASE_DETS = {
    OBO + "ARO_3000621",  # PC1 beta-lactamase (blaZ)
    OBO + "ARO_3004197",  # BlaZ beta-lactamase
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_mechanistic_kg(path: Path):
    import gzip as _gzip
    path = Path(path)
    raw = _gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    kg = json.loads(raw)
    if kg.get("schema") not in (
        "nelly-amr-mechanistic-kg-v6",
        "nelly-amr-mechanistic-kg-v8",
        "nelly-amr-mechanistic-kg-v9-sio",
    ):
        raise ValueError(f"Expected nelly-amr-mechanistic-kg-v6, v8, or v9-sio, got {kg.get('schema')}")
    return kg, sha256_bytes(raw)


def _ancestors(node_id: str, parents_map: dict):
    seen, stack = set(), [node_id]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(parents_map.get(cur, ()))
    return seen


def compile_kg_prior(kg: dict, drug_iris: list, mode: str = "mechanistic_full",
                     taxon: str = SA_TAXON, shuffle_seed: int = 0, use_do_circuit: bool = True):
    """Compile frozen v6/v8/v9-sio KG into deterministic index tables for MechanisticPairedModel."""
    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode}")

    is_v8 = kg.get("schema") in ("nelly-amr-mechanistic-kg-v8", "nelly-amr-mechanistic-kg-v9-sio")
    term_rels = TERM_RELATIONS_V8 if is_v8 else TERM_RELATIONS
    feat_chan_names = FEATURE_CHANNELS_V8 if is_v8 else FEATURE_CHANNELS
    phi_dim = 10 if is_v8 else 8

    nodes = {n["id"]: n for n in kg["nodes"]}
    term_ids = sorted(nid for nid, n in nodes.items() if n["kind"] == "term")
    term_to_idx = {tid: i + 1 for i, tid in enumerate(term_ids)}  # 0 reserved for padding/unknown

    # Separate term-to-term edges and feature-to-term edges
    is_a_parents = defaultdict(set)
    term_edges_by_rel = defaultdict(list)
    feat_edges = defaultdict(lambda: defaultdict(set))
    feat_curated_weights = defaultdict(dict)  # feat -> {obj_iri: max signed weight}
    feat_subtypes = {}

    for nid, n in nodes.items():
        if n["kind"] == "feature" and n.get("taxon") == taxon:
            local = n["feature"]
            feat_subtypes[local] = n.get("feature_subtype", "UNKNOWN")

    for e in kg["edges"]:
        s, r, o = e["subject"], e["relation"], e["object"]
        sn, on = nodes.get(s), nodes.get(o)
        if sn is None or on is None:
            continue
        if sn["kind"] == "term" and on["kind"] == "term":
            if r == "is_a":
                is_a_parents[s].add(o)
            if r in term_rels:
                # Apply ablation masks to the R-GCN graph
                if mode == "mechanistic_no_drug_moa" and r in ("inhibits_target", "inhibits_process", "has_chebi_role"):
                    continue
                if mode == "mechanistic_no_res_mech" and r in ("participates_in_mechanism", "acts_on_target", "regulates", "part_of_operon"):
                    continue
                if mode == "mechanistic_no_curated" and r == "curated_confers_resistance_to":
                    continue
                if mode in ("mechanistic_no_kg", "mechanistic_curated_only"):
                    continue
                term_edges_by_rel[r].append((term_to_idx[s], term_to_idx[o]))
        elif sn["kind"] == "feature" and sn.get("taxon") == taxon and on["kind"] == "term":
            local = sn["feature"]
            if r in feat_chan_names:
                feat_edges[local][r].add(o)
                if r == "curated_confers_resistance_to":
                    w = float(e.get("weight", 1.0))
                    prev = feat_curated_weights[local].get(o)
                    if prev is None or abs(w) > abs(prev):
                        feat_curated_weights[local][o] = w

    # Also build determinant-level lookup for regulatory path check (regulator -> det -> drug)
    det_confers = defaultdict(set)
    det_targets = defaultdict(set)
    det_mechs = defaultdict(set)
    for e in kg["edges"]:
        s, r, o = e["subject"], e["relation"], e["object"]
        sn = nodes.get(s)
        if sn and sn["kind"] == "term":
            if r == "confers_resistance_to":
                det_confers[s].add(o)
            elif r == "acts_on_target":
                det_targets[s].add(o)
            elif r == "participates_in_mechanism":
                det_mechs[s].add(o)

    # Build drug channels (strictly from frozen KG)
    drug_info = {}
    for diri in drug_iris:
        if diri not in term_to_idx:
            raise ValueError(f"Drug IRI not found in v6 KG: {diri}")
        ancs = _ancestors(diri, is_a_parents)
        drug_classes = sorted(t for t in ((ancs - {diri}) - BROAD_DRUG_ROOTS) if not t.startswith(SIO))
        # Collect direct MoA edges on the drug or its classes
        inh_targets, inh_procs, chebi_roles = set(), set(), set()
        for e in kg["edges"]:
            if e["subject"] == diri:
                if e["relation"] == "inhibits_target":
                    inh_targets.add(e["object"])
                elif e["relation"] == "inhibits_process":
                    inh_procs.add(e["object"])
                elif e["relation"] == "has_chebi_role":
                    chebi_roles.add(e["object"])
        inh_target_ancs = set()
        for t in inh_targets:
            inh_target_ancs.update(x for x in (_ancestors(t, is_a_parents) - BROAD_TARGET_ROOTS) if not x.startswith(SIO))

        if mode in ("mechanistic_no_drug_moa", "mechanistic_no_kg", "mechanistic_curated_only"):
            inh_targets_out, inh_procs_out, chebi_roles_out = [], [], []
        else:
            inh_targets_out = [term_to_idx[t] for t in sorted(inh_targets) if t in term_to_idx]
            inh_procs_out = [term_to_idx[t] for t in sorted(inh_procs) if t in term_to_idx]
            chebi_roles_out = [term_to_idx[t] for t in sorted(chebi_roles) if t in term_to_idx]

        drug_info[diri] = {
            "node_idx": 0 if mode == "mechanistic_no_kg" else term_to_idx[diri],
            "drug_class": [] if mode in ("mechanistic_no_kg", "mechanistic_curated_only") else [term_to_idx[t] for t in drug_classes if t in term_to_idx],
            "inhibits_target": inh_targets_out,
            "inhibits_process": inh_procs_out,
            "has_chebi_role": chebi_roles_out,
            # Sets retained for pairwise mechanistic interaction computation
            "_drug_classes": set(drug_classes),
            "_inh_targets": set(inh_targets),
            "_inh_target_ancs": inh_target_ancs,
        }

    # Build per-feature mechanistic bundles
    all_local_features = sorted(feat_edges.keys())
    raw_bundles = {}
    for feat in all_local_features:
        ch = feat_edges[feat]
        # Expand resistance mechanisms and targets with their ARO is_a ancestors (excluding generic roots)
        mechs = set(ch["participates_in_mechanism"])
        mech_ancs = set()
        for m in mechs:
            mech_ancs.update(x for x in (_ancestors(m, is_a_parents) - {OBO + "ARO_1000001", OBO + "ARO_1000002"}) if not x.startswith(SIO))
        targets = set(ch["acts_on_target"])
        target_ancs = set()
        for t in targets:
            target_ancs.update(x for x in (_ancestors(t, is_a_parents) - BROAD_TARGET_ROOTS) if not x.startswith(SIO))
        confers = set(ch["confers_resistance_to"])
        curated = set(ch.get("curated_confers_resistance_to", set()))
        curated_w = dict(feat_curated_weights.get(feat, {}))
        dets = set(ch["mapped_to_determinant"])
        regs = set(ch["regulates"])
        operons = set(ch["part_of_operon"])
        gos = set(ch["annotated_with_go"])

        bundle = {
            "mapped_to_determinant": sorted(dets),
            "participates_in_mechanism": sorted(mech_ancs),
            "acts_on_target": sorted(target_ancs),
            "confers_resistance_to": sorted(confers),
            "regulates": sorted(regs),
            "part_of_operon": sorted(operons),
            "annotated_with_go": sorted(gos),
            "_raw_targets": targets,
            "_target_ancs": target_ancs,
            "_mechs": mech_ancs,
            "_confers": confers,
            "_curated": curated,
            "_curated_w": curated_w,
            "_dets": dets,
            "_regs": regs,
        }
        if is_v8:
            bundle["curated_confers_resistance_to"] = sorted(curated)
        raw_bundles[feat] = bundle

    # Structure-preserving shuffle for mechanistic_shuffled negative control
    if mode == "mechanistic_shuffled":
        rng = random.Random(shuffle_seed)
        keys = sorted(raw_bundles.keys())
        vals = [raw_bundles[k] for k in keys]
        perm = list(vals)
        rng.shuffle(perm)
        if perm == vals and len(vals) > 1:
            perm = vals[1:] + vals[:1]
        raw_bundles = dict(zip(keys, perm))

    # Build final indexed feature channels + pairwise mechanistic compatibility phi(feat, drug)
    feature_channels = {}
    pairwise_phi = {}  # feat -> float32 array shape (len(drug_iris), phi_dim)

    for feat, b in raw_bundles.items():
        if mode == "mechanistic_no_kg":
            feature_channels[feat] = {c: [] for c in feat_chan_names}
            pairwise_phi[feat] = np.zeros((len(drug_iris), phi_dim), dtype=np.float32)
            continue

        indexed = {}
        for c in feat_chan_names:
            if mode == "mechanistic_no_res_mech" and c in ("participates_in_mechanism", "acts_on_target", "regulates", "part_of_operon"):
                indexed[c] = []
            elif mode == "mechanistic_no_curated" and c == "curated_confers_resistance_to":
                indexed[c] = []
            elif mode == "mechanistic_curated_only" and c != "curated_confers_resistance_to":
                indexed[c] = []
            else:
                indexed[c] = [term_to_idx[t] for t in b.get(c, []) if t in term_to_idx]
        feature_channels[feat] = indexed

        phi = np.zeros((len(drug_iris), phi_dim), dtype=np.float32)
        is_penicillinase_only = bool(b["_dets"] & PENICILLINASE_DETS) and not (b["_dets"] - PENICILLINASE_DETS)
        has_mech = bool(b["_mechs"])
        has_inact_or_efflux = bool(b["_mechs"] & INACTIVATION_OR_EFFLUX)

        for d_idx, diri in enumerate(drug_iris):
            di = drug_info[diri]
            exact_drug = diri in b["_confers"]
            if is_penicillinase_only and diri in BETA_LACTAMASE_RESISTANT_DRUGS:
                class_match = False
            else:
                class_match = bool(di["_drug_classes"] & b["_confers"])

            direct_target = bool(b["_raw_targets"] & di["_inh_targets"])
            anc_target = bool(b["_target_ancs"] & di["_inh_target_ancs"])

            reg_match = False
            for reg_det in b["_regs"]:
                rc = det_confers.get(reg_det, set())
                if reg_det in PENICILLINASE_DETS and diri in BETA_LACTAMASE_RESISTANT_DRUGS:
                    continue
                if diri in rc or bool(di["_drug_classes"] & rc):
                    reg_match = True
                    break

            curated_exact = 0.0
            curated_class = 0.0
            if is_v8:
                if diri in b["_curated_w"]:
                    curated_exact = float(b["_curated_w"][diri])
                if not (is_penicillinase_only and diri in BETA_LACTAMASE_RESISTANT_DRUGS):
                    shared_cur_cls = di["_drug_classes"] & b["_curated"]
                    if shared_cur_cls:
                        # Take strongest signed curated weight across matched drug classes
                        curated_class = max(
                            (float(b["_curated_w"].get(c, 1.0)) for c in shared_cur_cls),
                            key=lambda v: abs(v),
                        )

            # Respect ablation masks on pairwise mechanistic features!
            if mode == "mechanistic_no_drug_moa":
                direct_target = False
                anc_target = False
            if mode == "mechanistic_no_res_mech":
                has_mech = False
                direct_target = False
                anc_target = False
                has_inact_or_efflux = False
                reg_match = False
            if mode == "mechanistic_no_curated":
                curated_exact = 0.0
                curated_class = 0.0
            if mode == "mechanistic_curated_only":
                exact_drug = False
                class_match = False
                direct_target = False
                anc_target = False
                has_mech = False
                has_inact_or_efflux = False
                reg_match = False

            phi[d_idx, 0] = float(exact_drug)
            phi[d_idx, 1] = float(class_match)
            phi[d_idx, 2] = float(direct_target)
            phi[d_idx, 3] = float(anc_target)
            phi[d_idx, 4] = float(has_mech)
            phi[d_idx, 5] = float((direct_target or anc_target) and has_mech)
            phi[d_idx, 6] = float((exact_drug or class_match) and has_inact_or_efflux)
            phi[d_idx, 7] = float(reg_match)
            if is_v8:
                phi[d_idx, 8] = float(curated_exact)
                phi[d_idx, 9] = float(curated_class)
        pairwise_phi[feat] = phi

    # Assemble R-GCN typed edges (forward + inverse relations for bidirectional drug<->mechanism propagation)
    rgcn_edges = {}
    if mode not in ("mechanistic_no_rgcn", "mechanistic_no_kg", "mechanistic_curated_only"):
        for rel in term_rels:
            pairs = sorted(set(term_edges_by_rel.get(rel, [])))
            if pairs:
                arr = np.asarray(pairs, dtype=np.int64).T  # shape (2, E)
                rgcn_edges[rel] = arr
                rgcn_edges[f"inv_{rel}"] = arr[[1, 0], :].copy()

    clean_drug_info = {
        diri: {k: v for k, v in info.items() if not k.startswith("_")}
        for diri, info in drug_info.items()
    }

    # Build deterministic symbol -> canonical feature fallback map (handles isoform accession variation)
    symbol_to_feature = {}
    for feat in sorted(feature_channels.keys()):
        sym = feat.split("|", 1)[1] if "|" in feat else feat
        if sym not in symbol_to_feature:
            symbol_to_feature[sym] = feat

    # Compile ELK-reasoned SIO causal intervention circuit (if embedded in v9-sio KG)
    do_circuit_spec = None
    if use_do_circuit and kg.get("causal_circuit") and mode not in ("mechanistic_no_kg", "mechanistic_curated_only"):
        do_circuit_spec = compile_do_circuit_spec(
            kg["causal_circuit"],
            drug_iris,
            shuffle_seed=shuffle_seed if mode == "mechanistic_shuffled" else None,
        )

    return {
        "schema": kg.get("schema", "nelly-amr-mechanistic-kg-v6"),
        "mode": mode,
        "taxon": taxon,
        "drug_iris": list(drug_iris),
        "num_terms": len(term_ids),
        "phi_dim": phi_dim,
        "feature_channel_names": list(feat_chan_names),
        "term_to_idx": term_to_idx,
        "drug_info": clean_drug_info,
        "feature_channels": feature_channels,
        "symbol_to_feature": symbol_to_feature,
        "feature_subtypes": feat_subtypes,
        "pairwise_phi": pairwise_phi,
        "rgcn_edges": rgcn_edges,
        "term_labels": {tid: nodes[tid]["label"] for tid in term_ids},
        "do_circuit_spec": do_circuit_spec,
    }

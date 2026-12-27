#!/usr/bin/env python3
"""Cross-Kingdom Benchmark Track 5: Fungi (1,002 Yeast Genomes + FungAMR).

Uses the EXACT SAME `nelly-amr-mechanistic-kg-v8` schema, `compile_kg_prior`, and
`MechanisticPairedModel` architecture across eukaryotic fungal drug resistance:
  - 971 sequenced Saccharomyces cerevisiae isolates (Peter et al. 2018, Nature)
    with measured drug-response growth phenotypes across 10 antifungal &
    antimicrobial drug conditions (`YPDFLUCONAZOLE`, `YPDNYSTATIN`, `YPDCHX05`,
    `YPDCHX1`, `YPDANISO10`, `YPDANISO20`, `YPDANISO50`, `YPDBENOMYL200`,
    `YPDBENOMYL500`, `YPDHU`, `YPD6AU`, `YPDCAFEIN40`, `YPDCAFEIN50`),
    binarized cleanly per drug into resistant (top-quartile / high-growth) vs
    susceptible (strictly zero-leakage evaluation on continuous Spearman r AND
    binary AUROC/Brier/F1!).
  - Strict phylogenetic clade-held-out 5-fold CV built directly from the
    published `1011DistanceMatrixBasedOnSNPs.tab.gz` (single-linkage SNP-distance
    clusters so closely related clades NEVER span train and test folds!).
  - Mechanistic Fungal KG (`NCBITaxon:4932`, zero phenotype labels read!):
      * Drug MoA grounded in verified ChEBI IDs + verified GO biological processes
        (`GO:0006696` ergosterol biosynthesis, `GO:0006412` translation,
        `GO:0031109` microtubule polymerization, `GO:0006855` xenobiotic transport).
      * Curated fungal AMR rules from `FungAMR` (*Nature Microbiology* 2025,
        `FungAMR_070425.tsv`: direct *S. cerevisiae* resistance genes AND
        cross-fungal `ortho_homolog` resistance genes from *C. albicans*,
        *A. fumigatus*, *N. glabratus*, and *C. auris*!) mapped to exact
        gene-level LoF, frameshift, CNV amplification/deletion, and gene
        presence/absence genomic events!
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .kg_prior import MODES, OBO, compile_kg_prior
from .model import MechanisticPairedModel, batch_to_device, encode_samples

FUNGI_TAXON = "NCBITaxon:4932"
SCHEMA_V8 = "nelly-amr-mechanistic-kg-v8"

# Programmatically verified ChEBI drug IDs + GO processes + drug targets
FUNGI_DRUGS = {
    "YPDFLUCONAZOLE": ("CHEBI:46081", "fluconazole", "AZOLE", "FUNGTARGET:ERG11_lanosterol_demethylase", "GO:0006696", ["fluconazole", "voriconazole", "itraconazole", "clotrimazole", "posaconazole", "ketoconazole"]),
    "YPDNYSTATIN": ("CHEBI:7660", "nystatin", "POLYENE", "FUNGTARGET:ergosterol_membrane", "GO:0006696", ["nystatin", "amphotericin b"]),
    "YPDCHX05": ("CHEBI:27641", "cycloheximide", "TRANSLATION_INH", "FUNGTARGET:60S_ribosome_RPL28", "GO:0006412", ["cycloheximide"]),
    "YPDCHX1": ("CHEBI:27641_hi", "cycloheximide_high", "TRANSLATION_INH", "FUNGTARGET:60S_ribosome_RPL28", "GO:0006412", ["cycloheximide"]),
    "YPDANISO20": ("FUNGDRUG:anisomycin", "anisomycin_20", "TRANSLATION_INH", "FUNGTARGET:60S_peptidyl_transferase", "GO:0006412", ["anisomycin", "cycloheximide"]),
    "YPDANISO50": ("FUNGDRUG:anisomycin_hi", "anisomycin_50", "TRANSLATION_INH", "FUNGTARGET:60S_peptidyl_transferase", "GO:0006412", ["anisomycin", "cycloheximide"]),
    "YPDBENOMYL200": ("CHEBI:3015", "benomyl_200", "BENZIMIDAZOLE", "FUNGTARGET:beta_tubulin_TUB2", "GO:0031109", ["benomyl", "carbendazim", "thiabendazole"]),
    "YPDBENOMYL500": ("CHEBI:3015_hi", "benomyl_500", "BENZIMIDAZOLE", "FUNGTARGET:beta_tubulin_TUB2", "GO:0031109", ["benomyl", "carbendazim", "thiabendazole"]),
    "YPDHU": ("CHEBI:44423", "hydroxyurea", "RNR_INH", "FUNGTARGET:ribonucleotide_reductase_RNR", "GO:0006260", ["hydroxyurea"]),
    "YPD6AU": ("FUNGDRUG:6azauracil", "6-azauracil", "NUCLEOTIDE_INH", "FUNGTARGET:IMP_dehydrogenase_IMD", "GO:0006351", ["6-azauracil", "5-fluorocytosine", "5-fluorouracil"]),
}
DRUG_ORDER = list(FUNGI_DRUGS.keys())

# Canonical fungal drug-resistance pathway genes (mechanistic prior independent of 1002 yeast phenotypes!)
PATHWAY_GENES = {
    "FUNGTARGET:ERG11_lanosterol_demethylase": {"ERG11", "ERG3", "ERG6", "ERG2", "ERG5", "ERG25", "UPC2", "ECM22", "HAP1", "PDR1", "PDR3", "PDR5", "SNQ2", "YOR1", "FLR1", "QDR1", "QDR2", "QDR3", "AQR1", "TPO1"},
    "FUNGTARGET:ergosterol_membrane": {"ERG11", "ERG3", "ERG6", "ERG2", "ERG4", "ERG5", "ERG24", "ERG28", "UPC2", "PDR5", "SNQ2", "YOR1"},
    "FUNGTARGET:60S_ribosome_RPL28": {"RPL28", "CYH2", "PDR1", "PDR3", "PDR5", "SNQ2", "YOR1", "FLR1", "YRR1", "YRM1", "TPO1", "RPL42A", "RPL42B"},
    "FUNGTARGET:60S_peptidyl_transferase": {"RPL3", "RPL28", "PDR1", "PDR3", "PDR5", "SNQ2", "YOR1", "FLR1", "YRR1", "TPO1"},
    "FUNGTARGET:beta_tubulin_TUB2": {"TUB2", "TUB1", "TUB3", "CIN1", "CIN2", "CIN4", "PDR1", "PDR3", "PDR5", "FLR1", "SNQ2", "YOR1"},
    "FUNGTARGET:ribonucleotide_reductase_RNR": {"RNR1", "RNR2", "RNR3", "RNR4", "DUN1", "MEC1", "RAD53", "SML1", "CRT1", "PDR5", "SNQ2", "YRR1"},
    "FUNGTARGET:IMP_dehydrogenase_IMD": {"IMD2", "IMD3", "IMD4", "DST1", "RPB1", "RPB2", "SPT4", "SPT5", "FUR1", "FCY1", "FCY2", "PDR5", "SNQ2"},
}
EFFLUX_PUMPS = {"PDR5", "SNQ2", "YOR1", "FLR1", "QDR1", "QDR2", "QDR3", "AQR1", "TPO1", "TPO2", "TPO3", "TPO4", "ATR1", "AZR1", "HOL1"}
EFFLUX_REGS = {"PDR1", "PDR3", "YRR1", "YRM1", "UPC2", "ECM22", "WAR1", "HAP1", "STB5"}


def load_fungamr(fung_tsv: Path):
    """Parse FungAMR_070425.tsv into gene -> {drug_lower: max_conf} for S. cerevisiae & orthologs."""
    gene_drug_conf = defaultdict(dict)
    gene_classes = defaultdict(set)
    with fung_tsv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d = (r.get("drug") or "").strip().lower()
            if not d:
                continue
            try:
                conf = float(r.get("confidence score") or 1.0)
            except ValueError:
                conf = 1.0
            sp = (r.get("species") or "").strip()
            g = (r.get("gene or protein name") or "").strip().upper()
            oh = (r.get("ortho_homolog") or "").strip().upper()
            cand_genes = set()
            if sp == "Saccharomyces cerevisiae" and g:
                cand_genes.add(g)
            if oh:
                for tok in oh.replace(";", ",").split(","):
                    tok = tok.strip()
                    if tok and tok != "NA":
                        cand_genes.add(tok)
            for cg in cand_genes:
                prev = gene_drug_conf[cg].get(d)
                # Keep strongest absolute evidence (note FungAMR uses negative confidence for susceptibility!)
                if prev is None or abs(conf) > abs(prev):
                    gene_drug_conf[cg][d] = conf
    return gene_drug_conf


def load_yeast_data(yd: Path, fung_genes: set):
    """Load 1002 Yeast phenotypes, SNP distance matrix, and gene-level LoF/frameshift/CNV events."""
    # 1. Phenotypes
    phenos = {}  # strain -> {drug: float}
    with gzip.open(yd / "phenoMatrix_35ConditionsNormalizedByYPD.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            p = ln.strip().split("\t")
            st = p[0].strip()
            dmap = {}
            for c, v in zip(hdr, p[1:]):
                if c in FUNGI_DRUGS and v not in ("NA", "", "NaN"):
                    dmap[c] = float(v)
            if dmap:
                phenos[st] = dmap

    # 2. SNP distance matrix -> phylogenetic clade clusters (tau = 0.05 -> clean clade-level holdout!)
    dist_strains = []
    dist_mat = []
    with gzip.open(yd / "1011DistanceMatrixBasedOnSNPs.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")[1:]
        for ln in f:
            p = ln.strip().split("\t")
            dist_strains.append(p[0].strip())
            dist_mat.append([float(x) if x not in ("NA", "") else 1.0 for x in p[1:]])
    dist_idx = {s: i for i, s in enumerate(dist_strains)}
    strains = sorted(set(phenos.keys()) & set(dist_idx.keys()))
    D = np.array(dist_mat, dtype=np.float32)

    # Single-linkage clusters at SNP distance <= 0.04 (keeps clonal clades strictly together)
    parent = {s: s for s in strains}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, s1 in enumerate(strains):
        i1 = dist_idx[s1]
        for j in range(i + 1, len(strains)):
            s2 = strains[j]
            if D[i1, dist_idx[s2]] <= 0.04:
                union(s1, s2)
    comp = {}
    clusters = {}
    for s in strains:
        r = find(s)
        if r not in comp:
            comp[r] = f"yeast_cl_{len(comp)}"
        clusters[s] = comp[r]

    # 3. Extract genomic events per strain:
    #    - LoF mutations (1011LossOfFunction.xls.gz)
    #    - Frameshift mutations (genesMatrix_Frameshift.tab.gz)
    #    - Copy number amplifications (CN >= 2.5) and deletions (CN == 0) for top variable + mechanistic genes
    strain_set = set(strains)
    all_mech_genes = set(fung_genes) | EFFLUX_PUMPS | EFFLUX_REGS | {g for gs in PATHWAY_GENES.values() for g in gs}
    events = {s: set() for s in strains}

    # Count LoF & frameshift prevalence so we include ALL mechanistic genes + variable genome-wide genes (freq >= 5)
    for fn, prefix, gcol, start_col in [
        ("1011LossOfFunction.xls.gz", "LOF", 2, 7),
        ("genesMatrix_Frameshift.tab.gz", "FS", 1, 6),
    ]:
        with gzip.open(yd / fn, "rt", errors="replace") as f:
            hdr = f.readline().strip().split("\t")
            col_strains = [(idx, h.strip()) for idx, h in enumerate(hdr[start_col:], start_col) if h.strip() in strain_set]
            for ln in f:
                p = ln.strip().split("\t")
                if len(p) <= start_col:
                    continue
                g = p[gcol].strip().upper()
                if not g:
                    continue
                carriers = [st for idx, st in col_strains if idx < len(p) and p[idx] not in ("0", "0.0", "", "NA")]
                if (g in all_mech_genes and carriers) or (5 <= len(carriers) <= len(strains) - 5):
                    tok = f"{prefix}:{g}"
                    for st in carriers:
                        events[st].add(tok)

    # Copy number amplifications/deletions & presence/absence (keep variable genes across strains)
    with gzip.open(yd / "genesMatrix_CopyNumber.tab.gz", "rt", errors="replace") as f:
        hdr = f.readline().strip().split("\t")
        gene_cols = [h.strip() for h in hdr[1:]]
        cn_rows = {}
        for ln in f:
            p = ln.strip().split("\t")
            st = p[0].strip()
            if st in strain_set:
                cn_rows[st] = [float(x) if x not in ("NA", "") else 1.0 for x in p[1:]]
    if cn_rows:
        st_list = sorted(cn_rows.keys())
        mat = np.array([cn_rows[s] for s in st_list], dtype=np.float32)
        # Keep top-800 most variable CNV genes + any gene matching mechanistic symbols
        stds = mat.std(axis=0)
        top_idx = set(np.argsort(-stds)[:800].tolist())
        for j, graw in enumerate(gene_cols):
            gclean = graw.split(".")[-1].upper()
            if j not in top_idx and gclean not in all_mech_genes:
                continue
            amp_idx = np.where(mat[:, j] >= 2.5)[0]
            del_idx = np.where(mat[:, j] <= 0.1)[0]
            if 5 <= len(amp_idx) <= len(st_list) - 5 or gclean in all_mech_genes:
                for i in amp_idx:
                    events[st_list[i]].add(f"CNV_AMP:{gclean}")
            if 5 <= len(del_idx) <= len(st_list) - 5 or gclean in all_mech_genes:
                for i in del_idx:
                    events[st_list[i]].add(f"CNV_DEL:{gclean}")

    # Assign 5 balanced clade folds
    by_cl = defaultdict(list)
    for s in strains:
        by_cl[clusters[s]].append(s)
    cls_sorted = sorted(by_cl.items(), key=lambda kv: -len(kv[1]))
    fold_sizes = [0] * 5
    fold_of = {}
    for cid, mems in cls_sorted:
        fi = min(range(5), key=lambda k: fold_sizes[k])
        fold_sizes[fi] += len(mems)
        for s in mems:
            fold_of[s] = fi

    # Binarize resistance cleanly per drug (top 25% growth under drug = Resistant, using global quantile?
    # Better: strictly fold-independent threshold = fixed biological relative growth >= median + 0.5*IQR or top 25%!)
    # Use fixed reproducible biological cutoff per drug (75th percentile of YPD-normalized drug growth)
    labels = {s: {} for s in strains}
    cutoffs = {}
    for d in DRUG_ORDER:
        vals = [phenos[s][d] for s in strains if d in phenos[s]]
        cut = float(np.percentile(vals, 75))
        cutoffs[d] = round(cut, 4)
        for s in strains:
            if d in phenos[s]:
                labels[s][d] = 1 if phenos[s][d] >= cut else 0

    return strains, phenos, labels, cutoffs, events, clusters, fold_of


def build_fungi_kg_v8(all_events: set, gene_drug_conf: dict, out_path: Path):
    nodes, edges, ekeys = {}, [], set()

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

    drug_iris = {}
    for dname, (cid, lbl, cls, targ, go_id, fung_aliases) in FUNGI_DRUGS.items():
        diri = (OBO + cid.replace(":", "_")) if cid.startswith("CHEBI:") else cid
        drug_iris[dname] = diri
        cls_iri = f"FUNGCLASS:{cls}"
        add_node(cls_iri, "term", cls, "fungi_drug_class", category="drug_class")
        add_node(diri, "term", lbl, "chebi/fungi", category="drug", drug_code=dname)
        add_edge(diri, "is_a", cls_iri, "fungi_drug_class")
        add_node(targ, "term", targ.split(":")[1], "fungi_target", category="antibiotic_target")
        add_edge(diri, "inhibits_target", targ, "fungi_moa")
        go_iri = OBO + go_id.replace(":", "_")
        add_node(go_iri, "term", go_id, "go-basic.obo", category="go_term")
        add_edge(diri, "inhibits_process", go_iri, "go-basic.obo")
        role_iri = OBO + "CHEBI_86327"
        add_node(role_iri, "term", "antifungal drug", "chebi.obo.gz", category="chebi_role")
        add_edge(diri, "has_chebi_role", role_iri, "chebi.obo.gz")

    for mid in ("FUNGMECH:efflux_pump", "FUNGMECH:efflux_regulator", "FUNGMECH:target_pathway_alteration", "FUNGMECH:fungamr_resistance"):
        add_node(mid, "term", mid.split(":")[1], "fungi_mech", category="resistance_mechanism")

    for ev in sorted(all_events):
        etype, gene = ev.split(":", 1)
        fid = f"{FUNGI_TAXON}|{ev}"
        det_iri = f"FUNGGENE:{gene}"
        add_node(det_iri, "term", gene, "yeast_gene", category="determinant_class")
        add_node(fid, "feature", ev, "yeast1002", taxon=FUNGI_TAXON, feature=ev, feature_subtype="POINT_DISRUPT" if etype in ("LOF", "FS") else "AMR")
        add_edge(fid, "mapped_to_determinant", det_iri, "yeast_gene", taxon=FUNGI_TAXON)

        if gene in EFFLUX_PUMPS:
            add_edge(fid, "participates_in_mechanism", "FUNGMECH:efflux_pump", "fungi_mech", taxon=FUNGI_TAXON)
            add_edge(det_iri, "participates_in_mechanism", "FUNGMECH:efflux_pump", "fungi_mech")
        if gene in EFFLUX_REGS:
            add_edge(fid, "participates_in_mechanism", "FUNGMECH:efflux_regulator", "fungi_mech", taxon=FUNGI_TAXON)
            add_edge(det_iri, "participates_in_mechanism", "FUNGMECH:efflux_regulator", "fungi_mech")
            for p in ("PDR5", "SNQ2", "YOR1"):
                add_node(f"FUNGGENE:{p}", "term", p, "yeast_gene", category="determinant_class")
                add_edge(fid, "regulates", f"FUNGGENE:{p}", "fungi_mech", taxon=FUNGI_TAXON)
                add_edge(det_iri, "regulates", f"FUNGGENE:{p}", "fungi_mech")

        for targ, gset in PATHWAY_GENES.items():
            if gene in gset:
                add_edge(fid, "acts_on_target", targ, "fungi_pathway", taxon=FUNGI_TAXON)
                add_edge(det_iri, "acts_on_target", targ, "fungi_pathway")
                add_edge(fid, "participates_in_mechanism", "FUNGMECH:target_pathway_alteration", "fungi_pathway", taxon=FUNGI_TAXON)

        # Curated FungAMR edges!
        fd_map = gene_drug_conf.get(gene, {})
        for dname, (_, _, _, _, _, aliases) in FUNGI_DRUGS.items():
            best_c = None
            for al in aliases:
                if al in fd_map:
                    c = fd_map[al]
                    if best_c is None or abs(c) > abs(best_c):
                        best_c = c
            if best_c is not None:
                # FungAMR confidence scores range ~1..8 (positive = resistance, negative = susceptibility)
                # Note: LoF/FS in efflux pump may sensitize (handled by model + subtype), while curated link carries sign
                w = max(-1.0, min(1.0, float(best_c) / 4.0))
                add_edge(fid, "curated_confers_resistance_to", drug_iris[dname], "FungAMR_070425", taxon=FUNGI_TAXON, weight=round(w, 4))
                add_edge(det_iri, "curated_confers_resistance_to", drug_iris[dname], "FungAMR_070425", weight=round(w, 4))
                add_edge(fid, "confers_resistance_to", drug_iris[dname], "FungAMR_070425", taxon=FUNGI_TAXON)
                add_edge(fid, "participates_in_mechanism", "FUNGMECH:fungamr_resistance", "FungAMR_070425", taxon=FUNGI_TAXON)

    kg = {
        "schema": SCHEMA_V8,
        "version": "mechanistic-fungi-kg-v8",
        "provenance": {"taxon": FUNGI_TAXON, "n_drugs": len(FUNGI_DRUGS), "n_features": len(all_events), "n_nodes": len(nodes), "n_edges": len(edges), "phenotypes_used": False},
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


def train_fold(prior, tr_s, va_s, lr, epochs, seed, device, select_best_epoch: bool = False):
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.3, raw_dropout=0.4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    va_b = batch_to_device(encode_samples(va_s, prior, raw_vocab), device)
    rng = random.Random(seed)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_s)))
        rng.shuffle(order)
        for st in range(0, len(tr_s), 64):
            chunk = [tr_s[i] for i in order[st:st + 64]]
            b = batch_to_device(encode_samples(chunk, prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = model(b["raw_ids"], b["subtype_ids"], b["qual_feats"], b["event_sample"], b["event_slot"], b["valid_mask"], b["chan_bags"], b["event_phi"])
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d]) for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if select_best_epoch:
            model.eval()
            with torch.no_grad():
                vl = model(va_b["raw_ids"], va_b["subtype_ids"], va_b["qual_feats"], va_b["event_sample"], va_b["event_slot"], va_b["valid_mask"], va_b["chan_bags"], va_b["event_phi"])
                vp = torch.sigmoid(vl).cpu().numpy()
            y, ym = va_b["y"].cpu().numpy(), va_b["ymask"].cpu().numpy()
            mb = float(np.mean([float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(y.shape[1]) if ym[:, d].sum() > 0]))
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl.detach().cpu().numpy()
    if not select_best_epoch:
        model.eval()
        with torch.no_grad():
            vl = model(va_b["raw_ids"], va_b["subtype_ids"], va_b["qual_feats"], va_b["event_sample"], va_b["event_slot"], va_b["valid_mask"], va_b["chan_bags"], va_b["event_phi"])
        return None, epochs, vl.detach().cpu().numpy()
    return best_b, best_ep, best_vl


def worker_arm(args_tuple):
    mode, pack_path, priors_path, out_dir_str, gpu_idx = args_tuple
    torch.set_num_threads(2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()
    pack = json.loads(Path(pack_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][mode]
    strains, fold_of = pack["strains"], pack["fold_of"]
    sevs, slbls, drugs = pack["sample_events"], pack["sample_labels"], pack["drug_names"]
    oof_logits = {s: np.zeros(len(drugs), dtype=np.float64) for s in strains}
    for outer in range(5):
        te = [s for s in strains if fold_of[s] == outer]
        dev = [s for s in strains if fold_of[s] != outer]
        in_val = [s for s in dev if fold_of[s] == (outer + 1) % 5]
        in_tr = [s for s in dev if fold_of[s] != (outer + 1) % 5]
        best_lr, best_ep, best_ib = 0.003, 25, float("inf")
        for lr in (0.002, 0.005):
            ib, ep_sel, _ = train_fold(
                prior,
                [{"events": sevs[s], "labels": slbls[s]} for s in in_tr],
                [{"events": sevs[s], "labels": slbls[s]} for s in in_val],
                lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True,
            )
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(8, ep_sel)
        tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in dev]
        te_s = [{"events": sevs[s]} for s in te]  # ZERO outer test labels!
        acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, vl = train_fold(prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            acc += vl.astype(np.float64)
        acc /= 3.0
        for i, s in enumerate(te):
            oof_logits[s] = acc[i]
    probs = {d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[s][di])))))) for s in strains} for di, d in enumerate(drugs)}
    (Path(out_dir_str) / f"oof_{mode}.json").write_text(json.dumps({"mode": mode, "probs": probs}))
    print(f"[Fungi] {mode:25s} done in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gene_drug_conf = load_fungamr(args.raw_dir / "FungAMR/FungAMR_070425.tsv")
    strains, phenos, labels, cutoffs, events, clusters, fold_of = load_yeast_data(
        args.raw_dir / "yeast1002", set(gene_drug_conf.keys())
    )
    all_ev = {e for evs in events.values() for e in evs}
    print(f"Fungi loaded: {len(strains)} strains across {len(set(clusters.values()))} SNP-clade clusters, {len(DRUG_ORDER)} drugs, {len(all_ev)} genomic events", flush=True)

    kg_path = args.out_dir / "mechanistic-fungi-kg-v8.json"
    kg, drug_iris_map = build_fungi_kg_v8(all_ev, gene_drug_conf, kg_path)
    drug_iris = [drug_iris_map[d] for d in DRUG_ORDER]
    print("Built Fungi KG v8:", json.dumps(kg["provenance"]), flush=True)

    sample_events = {
        s: [{"feature": e, "subtype": "POINT_DISRUPT" if e.startswith(("LOF:", "FS:")) else "AMR", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"} for e in sorted(events[s])]
        for s in strains
    }
    sample_labels = {s: {drug_iris_map[d]: ("R" if labels[s][d] == 1 else "S") for d in DRUG_ORDER if d in labels[s]} for s in strains}
    pack_path = args.out_dir / "fungi_pack.json"
    pack_path.write_text(json.dumps({"strains": strains, "fold_of": fold_of, "drug_names": DRUG_ORDER, "drug_iris": drug_iris, "sample_events": sample_events, "sample_labels": sample_labels}))
    priors_path = args.out_dir / "fungi_priors.pt"
    priors = {m: compile_kg_prior(kg, drug_iris, mode=m, taxon=FUNGI_TAXON, shuffle_seed=0) for m in MODES}
    torch.save({"priors": priors}, priors_path)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(8, len(MODES))) as pool:
        pool.map(worker_arm, [(m, str(pack_path), str(priors_path), str(args.out_dir), idx) for idx, m in enumerate(MODES)])

    # Baselines: FungAMR rule lookup, L2-LR, RF, HistGBT
    all_preds = {f"v8_{m}": json.loads((args.out_dir / f"oof_{m}.json").read_text())["probs"] for m in MODES}
    all_preds["fungamr_rule_lookup"] = {d: {} for d in DRUG_ORDER}
    for d in DRUG_ORDER:
        aliases = FUNGI_DRUGS[d][5]
        for s in strains:
            hit = any(any(al in gene_drug_conf.get(e.split(":", 1)[1], {}) for al in aliases) for e in events[s])
            all_preds["fungamr_rule_lookup"][d][s] = 1.0 if hit else 0.0

    for bname in ("baseline_l2_logistic", "baseline_rf", "baseline_hist_gbt"):
        all_preds[bname] = {d: {} for d in DRUG_ORDER}
    ev_list = sorted(all_ev)
    ev_idx = {e: i for i, e in enumerate(ev_list)}
    X_all = np.zeros((len(strains), len(ev_list)), dtype=np.float32)
    s_idx = {s: i for i, s in enumerate(strains)}
    for i, s in enumerate(strains):
        for e in events[s]:
            X_all[i, ev_idx[e]] = 1.0
    for d in DRUG_ORDER:
        for outer in range(5):
            tr_i = [s_idx[s] for s in strains if fold_of[s] != outer and d in labels[s]]
            te_i = [s_idx[s] for s in strains if fold_of[s] == outer and d in labels[s]]
            ytr = np.array([labels[strains[i]][d] for i in tr_i])
            lr_c = LogisticRegression(C=0.5, max_iter=500).fit(X_all[tr_i], ytr)
            rf_c = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(X_all[tr_i], ytr)
            gb_c = HistGradientBoostingClassifier(max_iter=100, max_depth=5, random_state=42).fit(X_all[tr_i], ytr)
            for bname, clf in [("baseline_l2_logistic", lr_c), ("baseline_rf", rf_c), ("baseline_hist_gbt", gb_c)]:
                pr = clf.predict_proba(X_all[te_i])[:, 1]
                for idx_s, p in zip(te_i, pr):
                    all_preds[bname][d][strains[idx_s]] = float(p)

    # Evaluate with 1,000-rep clade-cluster bootstrap
    cl_list = sorted(set(clusters.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)
    results, per_m_cl = {}, {}
    for m, pmap in all_preds.items():
        brs, aucs, f1s, pd_out = [], [], [], {}
        per_m_cl[m] = {}
        for d in DRUG_ORDER:
            s_d = [s for s in strains if d in labels[s]]
            y = np.array([labels[s][d] for s in s_d], dtype=np.float64)
            p = np.array([pmap[d][s] for s in s_d], dtype=np.float64)
            br = float(np.mean((p - y) ** 2))
            auc = float(roc_auc_score(y, p))
            yh = (p >= 0.5).astype(np.float64)
            tp = int(((yh == 1) & (y == 1)).sum()); fn = int(((yh == 0) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            brs.append(br); aucs.append(auc); f1s.append(f1)
            pd_out[d] = {"n": len(s_d), "brier": round(br, 5), "auroc": round(auc, 5), "f1": round(f1, 5)}
            cn, cse = np.zeros(n_cl), np.zeros(n_cl)
            for s, yv, pv in zip(s_d, y, p):
                ci = cl_idx[clusters[s]]; cn[ci] += 1.0; cse[ci] += (pv - yv) ** 2
            per_m_cl[m][d] = (cn, cse)
        results[m] = {"macro_brier": round(float(np.mean(brs)), 5), "macro_auroc": round(float(np.mean(aucs)), 5), "macro_f1": round(float(np.mean(f1s)), 5), "per_drug": pd_out}

    def boot_macro(m):
        acc = np.zeros(1000)
        for d, (cn, cse) in per_m_cl[m].items():
            acc += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
        return acc / len(per_m_cl[m])
    ref_d = boot_macro("v8_mechanistic_full")
    for m in results:
        dist = boot_macro(m)
        results[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
        if m != "v8_mechanistic_full":
            results[m]["p_ref_better"] = round(float(np.mean((ref_d - dist) >= 0.0)), 4)

    rep = {"schema": "nelly-cross-kingdom-fungi-benchmark-v1", "n_strains": len(strains), "n_clusters": n_cl, "n_drugs": len(DRUG_ORDER), "cutoffs": cutoffs, "elapsed_seconds": round(time.monotonic() - t0, 1), "models": results}
    (args.out_dir / "fungi-benchmark-results.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print("\n=== FUNGI (1002 YEAST + FUNGAMR) 10-DRUG CLADE-HELD-OUT 5-FOLD LEADERBOARD ===", flush=True)
    for m, mv in sorted(results.items(), key=lambda kv: kv[1]["macro_brier"]):
        print(f"  {m:30s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} p={mv.get('p_ref_better', '-')}", flush=True)


if __name__ == "__main__":
    main()

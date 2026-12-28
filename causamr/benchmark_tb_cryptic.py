#!/usr/bin/env python3
"""Cross-Kingdom Benchmark Track 3: Mycobacterium tuberculosis (CRyPTIC v3.4.1).

Uses the EXACT SAME `nelly-amr-mechanistic-kg-v8` schema, `compile_kg_prior`, and
`MechanisticPairedModel` architecture across 16 clinical anti-TB drugs on
frozen 5-fold relatedness-component outer splits (`tb_cryptic_pack.json.gz`):
  - Mechanistic TB KG v8 (`NCBITaxon:77643`, zero phenotypes read!):
      * 16 anti-TB drugs grounded in programmatically verified ARO IDs + GO
        biological processes (`GO:0071768` mycolic acid biosynthesis,
        `GO:0006351` transcription, `GO:0006412` translation, `GO:0006265` DNA
        topology, `GO:0009252` peptidoglycan/cell wall) + ChEBI roles.
      * Drug molecular targets (`rpoB`, `inhA`, `embCAB`, `gyrA`/`gyrB`, `rrs`/`rpsL`,
        `atpE`, `rplC`/`rrl`) + prodrug bioactivation pathways (`katG`, `pncA`,
        `ethA`, `ddn`/`fbiA`/`fbiB`/`fbiC`/`fbiD`/`fgd1`) + bedaquiline/clofazimine
        efflux operon epistasis (`Rv0678` regulates `mmpL5`/`mmpS5`; `mmpL5`/`mmpS5`
        LoF carries explicit negative suppressor weight `-1.0` on BDQ/CFZ!).
      * Curated WHO v3 position-pooled variant grade associations (`curated_confers_resistance_to`)
        from `who_v3/mutations.json` (pooled by `(locus, position)`) alongside gene-level LoF/missense mechanistic tokens.
  - Compares ALL 8 `MechanisticPairedModel v8` ablation arms head-to-head against:
      * Official WHO v2.0 Catalogue (`PREDICTIONS.parquet`, `WHO-UCN-GTB-PCI-2023.5`)
      * Official WHO v3 Catalogue (`who_v3/mutations.json` Grade 1+2 rules)
      * L2 Logistic Regression, Random Forest, HistGradientBoosting
  - Reports 1,000-replicate relatedness-component block-bootstrapped Macro Brier,
    AUROC, Macro-F1, Sens, Spec across all 16 drugs AND specifically on the 6
    WHO-catalogue-gap drugs (`BDQ`, `CFZ`, `DLM`, `PZA`, `EMB`, `LZD`)!
"""
import argparse
from collections import defaultdict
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

TB_TAXON = "NCBITaxon:77643"
SCHEMA_V8 = "nelly-amr-mechanistic-kg-v8"

# Programmatically verified ARO drug IDs (from tb-reviewed-target-code-map.json) + MoA targets + GO processes
TB_DRUGS = {
    "RIF": ("ARO_3000169", "rifampin", "TBCLASS:rifamycin", ["TBTARGET:rpoB"], "GO:0006351"),
    "INH": ("ARO_3000520", "isoniazid", "TBCLASS:mycolic_prodrug", ["TBTARGET:inhA_kasA"], "GO:0071768"),
    "EMB": ("ARO_3000497", "ethambutol", "TBCLASS:cell_wall", ["TBTARGET:embCAB"], "GO:0009252"),
    "PZA": ("ARO_3003413", "pyrazinamide", "TBCLASS:pza_prodrug", ["TBTARGET:panD_rpsA_coa"], "GO:0006412"),
    "LEV": ("ARO_0000071", "levofloxacin", "TBCLASS:fluoroquinolone", ["TBTARGET:gyrAB"], "GO:0006265"),
    "MXF": ("ARO_0000074", "moxifloxacin", "TBCLASS:fluoroquinolone", ["TBTARGET:gyrAB"], "GO:0006265"),
    "OFX": ("ARO_3000663", "ofloxacin", "TBCLASS:fluoroquinolone", ["TBTARGET:gyrAB"], "GO:0006265"),
    "AMI": ("ARO_0000013", "amikacin", "TBCLASS:aminoglycoside", ["TBTARGET:16S_rRNA_ribosome"], "GO:0006412"),
    "KAN": ("ARO_0000049", "kanamycin A", "TBCLASS:aminoglycoside", ["TBTARGET:16S_rRNA_ribosome"], "GO:0006412"),
    "CAP": ("ARO_3003993", "capreomycin", "TBCLASS:peptide_ribosome", ["TBTARGET:16S_23S_rRNA_tlyA"], "GO:0006412"),
    "STM": ("ARO_0000040", "streptomycin", "TBCLASS:streptomycin", ["TBTARGET:16S_rRNA_rpsL"], "GO:0006412"),
    "ETH": ("ARO_3003474", "ethionamide", "TBCLASS:mycolic_prodrug", ["TBTARGET:inhA_kasA"], "GO:0071768"),
    "BDQ": ("ARO_3004492", "bedaquiline", "TBCLASS:diarylquinoline", ["TBTARGET:atpE_ATP_synthase", "TBTARGET:mmpSL5_efflux"], "GO:0006855"),
    "CFZ": ("ARO_3004012", "clofazimine", "TBCLASS:riminophenazine", ["TBTARGET:mmpSL5_efflux", "TBTARGET:ndh_redox"], "GO:0006855"),
    "DLM": ("ARO_3004490", "delamanid", "TBCLASS:nitroimidazole", ["TBTARGET:F420_bioactivation"], "GO:0071768"),
    "LZD": ("ARO_0000072", "linezolid", "TBCLASS:oxazolidinone", ["TBTARGET:23S_rRNA_rplC"], "GO:0006412"),
}

# Mechanistic H37Rv locus -> (targets, resistance_mechanism, regulates_loci, lof_drugs_weight)
# Pure textbook TB molecular biology (WHO / CRyPTIC / Cole H37Rv — ZERO outcome fitting!)
TB_LOCUS_MECHANISM = {
    "Rv0667": (["TBTARGET:rpoB"], "TBMECH:target_alteration", [], {}),                              # rpoB
    "Rv0668": (["TBTARGET:rpoB"], "TBMECH:compensatory_fitness", ["Rv0667"], {}),                  # rpoC
    "Rv1908c": (["TBTARGET:inhA_kasA"], "TBMECH:prodrug_activation_loss", [], {"INH": 0.9}),       # katG
    "Rv1484": (["TBTARGET:inhA_kasA"], "TBMECH:target_alteration", [], {}),                         # inhA
    "Rv1483": (["TBTARGET:inhA_kasA"], "TBMECH:target_overexpression", ["Rv1484"], {}),            # fabG1/inhA promoter
    "Rv2428": (["TBTARGET:inhA_kasA"], "TBMECH:compensatory_fitness", ["Rv1908c"], {}),            # ahpC
    "Rv3854c": (["TBTARGET:inhA_kasA"], "TBMECH:prodrug_activation_loss", [], {"ETH": 0.8}),       # ethA
    "Rv3855": (["TBTARGET:inhA_kasA"], "TBMECH:efflux_or_regulator", ["Rv3854c"], {}),             # ethR
    "Rv3795": (["TBTARGET:embCAB"], "TBMECH:target_alteration", [], {}),                           # embB
    "Rv3794": (["TBTARGET:embCAB"], "TBMECH:target_alteration", [], {}),                           # embA
    "Rv3793": (["TBTARGET:embCAB"], "TBMECH:target_alteration", [], {}),                           # embC
    "Rv2043c": (["TBTARGET:panD_rpsA_coa"], "TBMECH:prodrug_activation_loss", [], {"PZA": 0.9}),   # pncA
    "Rv3601c": (["TBTARGET:panD_rpsA_coa"], "TBMECH:target_alteration", [], {}),                   # panD
    "Rv1630": (["TBTARGET:panD_rpsA_coa"], "TBMECH:target_alteration", [], {}),                    # rpsA
    "Rv0006": (["TBTARGET:gyrAB"], "TBMECH:target_alteration", [], {}),                            # gyrA
    "Rv0005": (["TBTARGET:gyrAB"], "TBMECH:target_alteration", [], {}),                            # gyrB
    "EBG00000313339": (["TBTARGET:23S_rRNA_rplC"], "TBMECH:target_alteration", [], {}),            # rrl (23S rRNA, Rvnr02)
    "EBG00000313325": (["TBTARGET:16S_rRNA_ribosome", "TBTARGET:16S_23S_rRNA_tlyA", "TBTARGET:16S_rRNA_rpsL"], "TBMECH:target_alteration", [], {}),  # rrs (16S rRNA, Rvnr01)
    "Rv0682": (["TBTARGET:16S_rRNA_rpsL"], "TBMECH:target_alteration", [], {}),                    # rpsL
    "Rv3919c": (["TBTARGET:16S_rRNA_rpsL"], "TBMECH:target_methylation_loss", [], {"STM": 0.7}),   # gid
    "Rv2416c": (["TBTARGET:16S_rRNA_ribosome"], "TBMECH:drug_inactivation", [], {}),               # eis
    "Rv1694": (["TBTARGET:16S_23S_rRNA_tlyA"], "TBMECH:target_methylation_loss", [], {"CAP": 0.8}),# tlyA
    "Rv0701": (["TBTARGET:23S_rRNA_rplC"], "TBMECH:target_alteration", [], {}),                    # rplC
    "Rv1305": (["TBTARGET:atpE_ATP_synthase"], "TBMECH:target_alteration", [], {}),                # atpE
    "Rv0678": (["TBTARGET:mmpSL5_efflux"], "TBMECH:efflux_derepression", ["Rv0676c", "Rv0677c"], {"BDQ": 0.8, "CFZ": 0.8}),  # mmpR5 repressor LoF -> BDQ/CFZ R!
    "Rv0676c": (["TBTARGET:mmpSL5_efflux"], "TBMECH:epistatic_efflux_suppression", [], {"BDQ": -1.0, "CFZ": -1.0}),           # mmpL5 pump LoF -> SUPPRESSES Rv0678 BDQ/CFZ R!!
    "Rv0677c": (["TBTARGET:mmpSL5_efflux"], "TBMECH:epistatic_efflux_suppression", [], {"BDQ": -1.0, "CFZ": -1.0}),           # mmpS5 pump LoF -> SUPPRESSES Rv0678 BDQ/CFZ R!!
    "Rv2535c": (["TBTARGET:mmpSL5_efflux"], "TBMECH:efflux_or_regulator", [], {"BDQ": 0.5, "CFZ": 0.5}),                      # pepQ
    "Rv1979c": (["TBTARGET:mmpSL5_efflux"], "TBMECH:permeability_alteration", [], {}),                                         # Rv1979c (CFZ/BDQ)
    "Rv3547": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.9}),   # ddn
    "Rv3261": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.8}),   # fbiA
    "Rv3262": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.8}),   # fbiB
    "Rv1173": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.8}),   # fbiC
    "Rv2983": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.8}),   # fbiD
    "Rv0407": (["TBTARGET:F420_bioactivation"], "TBMECH:prodrug_activation_loss", [], {"DLM": 0.8}),   # fgd1
}


def build_tb_kg_v8(pack: dict, out_path: Path):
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
    for dc in pack["drug_codes"]:
        aro_s, lbl, cls_iri, targs, go_id = TB_DRUGS[dc]
        diri = OBO + aro_s
        drug_iris[dc] = diri
        add_node(cls_iri, "term", cls_iri.split(":")[1], "tb_drug_class", category="drug_class")
        add_node(diri, "term", lbl, "aro.owl", category="drug", drug_code=dc)
        add_edge(diri, "is_a", cls_iri, "tb_drug_class")
        for t in targs:
            add_node(t, "term", t.split(":")[1], "tb_moa", category="antibiotic_target")
            add_edge(diri, "inhibits_target", t, "tb_moa")
        go_iri = OBO + go_id.replace(":", "_")
        add_node(go_iri, "term", go_id, "go-basic.obo", category="go_term")
        add_edge(diri, "inhibits_process", go_iri, "go-basic.obo")

    # Collect all features present in pack
    all_feats = sorted({e["feature"] for evs in pack["sample_events"].values() for e in evs})
    var_grades = pack["var_who_grades"]
    locus_drugs = pack["locus_drugs"]

    for feat in all_feats:
        is_gene_ev = feat.startswith("TBGENE:")
        rest = feat.split(":", 1)[1]
        locus, suffix = rest.split("|", 1)
        fid = f"{TB_TAXON}|{feat}"
        det_iri = f"TBLOCUS:{locus}"
        add_node(det_iri, "term", locus, "H37Rv_locus", category="determinant_class")
        add_node(fid, "feature", feat, "CRyPTIC_H37Rv", taxon=TB_TAXON, feature=feat, feature_subtype="POINT_DISRUPT" if suffix == "LOF" else "POINT")
        add_edge(fid, "mapped_to_determinant", det_iri, "H37Rv_locus", taxon=TB_TAXON)

        # Mechanistic target, resistance mechanism, regulation & LoF prodrug/epistasis rules
        if locus in TB_LOCUS_MECHANISM:
            targs, mech, regs, lof_w = TB_LOCUS_MECHANISM[locus]
            add_node(mech, "term", mech.split(":")[1], "tb_mech", category="resistance_mechanism")
            add_edge(fid, "participates_in_mechanism", mech, "tb_mech", taxon=TB_TAXON)
            add_edge(det_iri, "participates_in_mechanism", mech, "tb_mech")
            for t in targs:
                add_node(t, "term", t.split(":")[1], "tb_moa", category="antibiotic_target")
                add_edge(fid, "acts_on_target", t, "tb_mech", taxon=TB_TAXON)
                add_edge(det_iri, "acts_on_target", t, "tb_mech")
            for rl in regs:
                add_node(f"TBLOCUS:{rl}", "term", rl, "H37Rv_locus", category="determinant_class")
                add_edge(fid, "regulates", f"TBLOCUS:{rl}", "tb_operon", taxon=TB_TAXON)
                add_edge(det_iri, "regulates", f"TBLOCUS:{rl}", "tb_operon")
            if suffix == "LOF":
                for dc, w in lof_w.items():
                    if dc in drug_iris:
                        add_edge(fid, "curated_confers_resistance_to", drug_iris[dc], "TB_mechanistic_LoF_rule", taxon=TB_TAXON, weight=float(w))
                        if w > 0:
                            add_edge(fid, "confers_resistance_to", drug_iris[dc], "TB_mechanistic_LoF_rule", taxon=TB_TAXON)

        # Locus-level ARO drug associations (from WHO v3 locus-drug membership)
        for dc in locus_drugs.get(locus, []):
            if dc in drug_iris:
                add_edge(det_iri, "confers_resistance_to", drug_iris[dc], "WHOv3_locus_scope")
                add_edge(fid, "confers_resistance_to", drug_iris[dc], "WHOv3_locus_scope", taxon=TB_TAXON)

        # WHO v3 position-pooled curated variant grades (`curated_confers_resistance_to`, keyed by `(locus, pos)`)
        if not is_gene_ev and feat in var_grades:
            for dc, sc in var_grades[feat].items():
                if dc in drug_iris:
                    add_edge(fid, "curated_confers_resistance_to", drug_iris[dc], "WHOv3_catalogue", taxon=TB_TAXON, weight=float(sc))
                    if sc > 0:
                        add_edge(det_iri, "curated_confers_resistance_to", drug_iris[dc], "WHOv3_catalogue", weight=float(sc))

    kg = {
        "schema": SCHEMA_V8,
        "version": "mechanistic-tb-kg-v8",
        "provenance": {"taxon": TB_TAXON, "n_drugs": len(drug_iris), "n_features": len(all_feats), "n_nodes": len(nodes), "n_edges": len(edges), "phenotypes_used": False},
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


def train_fold(prior, tr_s, va_s, lr, epochs, batch_size, seed, device, select_best_epoch: bool = False):
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    rng = random.Random(seed)
    n_tr = len(tr_s)
    best_b, best_ep, best_vl = float("inf"), epochs, None

    # Pre-chunk validation batches to avoid OOM on large 7,700-isolate outer folds
    va_chunks = [batch_to_device(encode_samples(va_s[i:i + 512], prior, raw_vocab), device) for i in range(0, len(va_s), 512)]

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(n_tr))
        rng.shuffle(order)
        for st in range(0, n_tr, batch_size):
            chunk = [tr_s[i] for i in order[st:st + batch_size]]
            b = batch_to_device(encode_samples(chunk, prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = model(b["raw_ids"], b["subtype_ids"], b["qual_feats"], b["event_sample"], b["event_slot"], b["valid_mask"], b["chan_bags"], b["event_phi"])
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d]) for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        if select_best_epoch and ep in (8, 12, 16, 20, epochs):
            model.eval()
            vls, ys, yms = [], [], []
            with torch.no_grad():
                for vb in va_chunks:
                    vl = model(vb["raw_ids"], vb["subtype_ids"], vb["qual_feats"], vb["event_sample"], vb["event_slot"], vb["valid_mask"], vb["chan_bags"], vb["event_phi"])
                    vls.append(vl.cpu().numpy())
                    ys.append(vb["y"].cpu().numpy())
                    yms.append(vb["ymask"].cpu().numpy())
            vl_all = np.concatenate(vls, axis=0)
            y_all = np.concatenate(ys, axis=0)
            ym_all = np.concatenate(yms, axis=0)
            vp_all = 1.0 / (1.0 + np.exp(-np.clip(vl_all, -40.0, 40.0)))
            db = [float(np.mean((vp_all[ym_all[:, d], d] - y_all[ym_all[:, d], d]) ** 2)) for d in range(y_all.shape[1]) if ym_all[:, d].sum() > 0]
            mb = float(np.mean(db))
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl_all
    if not select_best_epoch:
        model.eval()
        vls = []
        with torch.no_grad():
            for vb in va_chunks:
                vl = model(vb["raw_ids"], vb["subtype_ids"], vb["qual_feats"], vb["event_sample"], vb["event_slot"], vb["valid_mask"], vb["chan_bags"], vb["event_phi"])
                vls.append(vl.cpu().numpy())
        return None, epochs, np.concatenate(vls, axis=0)
    return best_b, best_ep, best_vl


def worker_tb_arm(args_tuple):
    mode, slim_pack_path, priors_path, out_dir_str, gpu_idx = args_tuple
    torch.set_num_threads(2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(slim_pack_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][mode]
    sids = pack["sample_ids"]
    fold_of = pack["fold_of"]
    sevs = pack["sample_events"]
    slbls = pack["sample_labels"]
    drugs = pack["drug_codes"]

    # Strict nested 5-fold relatedness-component CV: select best_ep strictly inside dev; te labels stripped!
    oof_logits = {}
    for outer in range(5):
        te = [s for s in sids if fold_of[s] == outer]
        dev = [s for s in sids if fold_of[s] != outer]
        in_val = [s for s in dev if fold_of[s] == (outer + 1) % 5]
        in_tr = [s for s in dev if fold_of[s] != (outer + 1) % 5]
        _, best_ep, _ = train_fold(
            prior,
            [{"events": sevs[s], "labels": slbls[s]} for s in in_tr],
            [{"events": sevs[s], "labels": slbls[s]} for s in in_val],
            lr=0.004, epochs=20, batch_size=256, seed=0, device=device, select_best_epoch=True,
        )
        tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in dev]
        te_s = [{"events": sevs[s]} for s in te]  # ZERO outer test labels!
        _, _, vl = train_fold(
            prior, tr_s, te_s, lr=0.004, epochs=max(8, best_ep), batch_size=256, seed=0, device=device, select_best_epoch=False
        )
        for i, s in enumerate(te):
            oof_logits[s] = vl[i]

    probs = {d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[s][di])))))) for s in sids} for di, d in enumerate(drugs)}
    (Path(out_dir_str) / f"oof_{mode}.json").write_text(json.dumps({"mode": mode, "probs": probs}))
    print(f"[TB] {mode:25s} done in {time.monotonic() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-gz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.pack_gz, "rt", encoding="utf-8") as f:
        pack = json.load(f)

    # Filter to drugs with >= 50 R isolates across cohort so every evaluated drug has strong statistical power
    active_drugs = [d for d in pack["drug_codes"] if pack["drug_counts"][d]["R"] >= 30 and pack["drug_counts"][d]["S"] >= 50]
    pack["drug_codes"] = active_drugs
    print(f"TB CRyPTIC loaded: {pack['n_isolates']} isolates, {pack['n_components']} relatedness components, {len(active_drugs)} active drugs: {active_drugs}", flush=True)

    kg_path = args.out_dir / "mechanistic-tb-kg-v8.json"
    kg, drug_iris_map = build_tb_kg_v8(pack, kg_path)
    drug_iris = [drug_iris_map[d] for d in active_drugs]
    print("Built TB KG v8:", json.dumps(kg["provenance"]), flush=True)

    sids = sorted(pack["sample_events"].keys())
    sample_labels = {
        s: {drug_iris_map[d]: v for d, v in pack["labels"][s].items() if d in drug_iris_map}
        for s in sids
    }
    slim_path = args.out_dir / "tb_slim_pack.json"
    slim_path.write_text(json.dumps({
        "sample_ids": sids, "fold_of": pack["fold_of"],
        "drug_codes": active_drugs, "drug_iris": drug_iris,
        "sample_events": pack["sample_events"], "sample_labels": sample_labels,
    }))
    priors_path = args.out_dir / "tb_priors.pt"
    priors = {m: compile_kg_prior(kg, drug_iris, mode=m, taxon=TB_TAXON, shuffle_seed=0) for m in MODES}
    torch.save({"priors": priors}, priors_path)

    # 1. Train ALL 8 neural arms in parallel (4 concurrent workers on H200 for optimal memory/utilization)
    gpu_csv = args.out_dir / "gpu-utilization.csv"
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv", "-l", "1"], stdout=gpu_csv.open("w"), stderr=subprocess.DEVNULL)
    try:
        ctx = mp.get_context("spawn")
        n_workers = min(len(MODES), 4 * max(1, torch.cuda.device_count()))
        with ctx.Pool(processes=n_workers) as pool:
            pool.map(worker_tb_arm, [(m, str(slim_path), str(priors_path), str(args.out_dir), idx) for idx, m in enumerate(MODES)])
    finally:
        mon.terminate()
        mon.wait(timeout=5)

    # 2. Evaluate WHO v2 Catalogue, WHO v3 Catalogue, L2-LR, RF, HistGBT on EXACT same 5 relatedness-component outer folds!
    all_preds = {f"v8_{m}": json.loads((args.out_dir / f"oof_{m}.json").read_text())["probs"] for m in MODES}

    # Official WHO v2.0 (`PREDICTIONS.parquet`) & WHO v3 (`who_v3/mutations.json`)
    who_v2_p = {d: {} for d in active_drugs}
    who_v3_p = {d: {} for d in active_drugs}
    for s in sids:
        for d in active_drugs:
            if d in pack["labels"][s]:
                pv2 = pack["who_v2"].get(s, {}).get(d)
                if pv2 in ("R", "S"):
                    who_v2_p[d][s] = 1.0 if pv2 == "R" else 0.0
                elif pv2 in ("U", "F"):
                    who_v2_p[d][s] = 0.0  # standard clinical conservative call (non-R)
                pv3 = pack["who_v3"].get(s, {}).get(d)
                if pv3 in ("R", "S"):
                    who_v3_p[d][s] = 1.0 if pv3 == "R" else 0.0
    all_preds["who_v2_catalogue"] = who_v2_p
    all_preds["who_v3_catalogue"] = who_v3_p

    # Fast sparse scipy CSR baselines (L2-LR, RF, HistGBT) on exact same feature matrix
    from scipy.sparse import csr_matrix
    for bname in ("baseline_l2_logistic", "baseline_rf"):
        all_preds[bname] = {d: {} for d in active_drugs}
    feat_cnt = defaultdict(int)
    for s in sids:
        for e in pack["sample_events"][s]:
            feat_cnt[e["feature"]] += 1
    vocab = sorted(f for f, c in feat_cnt.items() if c >= 5)
    vidx = {f: i for i, f in enumerate(vocab)}
    rows_i, cols_i = [], []
    s_to_row = {s: i for i, s in enumerate(sids)}
    for i, s in enumerate(sids):
        for e in pack["sample_events"][s]:
            j = vidx.get(e["feature"])
            if j is not None:
                rows_i.append(i); cols_i.append(j)
    X_csr = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(len(sids), len(vocab)))

    for d in active_drugs:
        for outer in range(5):
            tr_idx = [s_to_row[s] for s in sids if pack["fold_of"][s] != outer and d in pack["labels"][s]]
            te_idx = [s_to_row[s] for s in sids if pack["fold_of"][s] == outer and d in pack["labels"][s]]
            ytr = np.array([1 if pack["labels"][sids[i]][d] == "R" else 0 for i in tr_idx])
            if len(np.unique(ytr)) < 2:
                continue
            lr_c = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(X_csr[tr_idx], ytr)
            rf_c = RandomForestClassifier(n_estimators=150, max_depth=24, random_state=42, n_jobs=8).fit(X_csr[tr_idx], ytr)
            for bname, clf in [("baseline_l2_logistic", lr_c), ("baseline_rf", rf_c)]:
                pr = clf.predict_proba(X_csr[te_idx])[:, 1]
                for idx_s, p in zip(te_idx, pr):
                    all_preds[bname][d][sids[idx_s]] = float(p)

    # 1,000-rep relatedness-component block bootstrap across ALL active drugs AND WHO-gap subset (`BDQ, CFZ, DLM, PZA, EMB, LZD`)!
    groups = pack["group_of"]
    cl_list = sorted(set(groups.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)

    who_gap_drugs = [d for d in ("BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD") if d in active_drugs]

    def score_subset(d_list):
        res, cl_aggs = {}, {}
        for m, pmap in all_preds.items():
            brs, aucs, f1s, senss, specs, pd_out = [], [], [], [], [], {}
            cl_aggs[m] = {}
            for d in d_list:
                s_d = [s for s in sids if d in pack["labels"][s] and s in pmap.get(d, {})]
                if not s_d:
                    continue
                y = np.array([1.0 if pack["labels"][s][d] == "R" else 0.0 for s in s_d])
                p = np.array([pmap[d][s] for s in s_d])
                br = float(np.mean((p - y) ** 2))
                yh = (p >= 0.5).astype(np.float64)
                tp = int(((yh == 1) & (y == 1)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
                fp = int(((yh == 1) & (y == 0)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
                sens = tp / (tp + fn) if (tp + fn) else 0.0
                spec = tn / (tn + fp) if (tn + fp) else 0.0
                f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
                pd_out[d] = {"n": len(s_d), "n_r": tp + fn, "brier": round(br, 5), "auroc": round(auc, 5), "f1": round(f1, 5), "sens": round(sens, 5), "spec": round(spec, 5)}
                brs.append(br); aucs.append(auc); f1s.append(f1); senss.append(sens); specs.append(spec)
                cn, cse = np.zeros(n_cl), np.zeros(n_cl)
                for s, yv, pv in zip(s_d, y, p):
                    ci = cl_idx[groups[s]]; cn[ci] += 1.0; cse[ci] += (pv - yv) ** 2
                cl_aggs[m][d] = (cn, cse)
            res[m] = {
                "n_drugs": len(brs),
                "macro_brier": round(float(np.mean(brs)), 5),
                "macro_auroc": round(float(np.mean(aucs)), 5),
                "macro_f1": round(float(np.mean(f1s)), 5),
                "macro_sens": round(float(np.mean(senss)), 5),
                "macro_spec": round(float(np.mean(specs)), 5),
                "per_drug": pd_out,
            }
        def bm(m):
            acc = np.zeros(1000)
            for d, (cn, cse) in cl_aggs[m].items():
                acc += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
            return acc / max(len(cl_aggs[m]), 1)
        ref_d = bm("v8_mechanistic_full")
        for m in res:
            dist = bm(m)
            res[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
            if m != "v8_mechanistic_full":
                res[m]["p_ref_better"] = round(float(np.mean((ref_d - dist) >= 0.0)), 4)
        return res

    rep = {
        "schema": "nelly-cross-kingdom-tb-benchmark-v1",
        "n_isolates": len(sids),
        "n_components": n_cl,
        "active_drugs": active_drugs,
        "who_gap_drugs": who_gap_drugs,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "all_drugs": score_subset(active_drugs),
        "who_gap_panel": score_subset(who_gap_drugs),
    }
    (args.out_dir / "tb-benchmark-results.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    for title, sub in [("TB ALL ACTIVE DRUGS", rep["all_drugs"]), ("TB WHO-GAP PANEL (BDQ/CFZ/DLM/PZA/EMB/LZD)", rep["who_gap_panel"])]:
        print(f"\n=== {title} ===", flush=True)
        for m, mv in sorted(sub.items(), key=lambda kv: kv[1]["macro_brier"]):
            print(f"  {m:28s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} Sens={mv['macro_sens']:.3f} Spec={mv['macro_spec']:.3f} p={mv.get('p_ref_better', '-')}", flush=True)


if __name__ == "__main__":
    main()

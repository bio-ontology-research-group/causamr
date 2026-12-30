#!/usr/bin/env python3
"""Pack IBEX-extracted features (STRICTLY ZERO PHENOTYPE LABELS!) for the 405 external PA genomes.

Reuses the exact PAO1 27-locus extractor, AMRFinderPlus parser, CARD RGI filtered/raw caller,
ABRicate ResFinder caller, and ARDaP PAO1 rule caller from `cross-kingdom-pa/pa_pack_and_benchmark.py`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import sqlite3
import sys

_pa_dir = os.environ.get("CAUSAMR_PA_DIR", "")
if _pa_dir:
    sys.path.insert(0, _pa_dir)
try:
    from causamr import pa_pack_and_benchmark as pab
except ImportError:
    import pa_pack_and_benchmark as pab


def compute_assembly_qc(fa: Path) -> dict:
    lengths = []
    gc = tot = 0
    cur = 0
    with fa.open() as f:
        for ln in f:
            if ln.startswith(">"):
                if cur:
                    lengths.append(cur)
                    cur = 0
            else:
                s = ln.strip().upper()
                cur += len(s)
                tot += len(s)
                gc += s.count("G") + s.count("C")
    if cur:
        lengths.append(cur)
    lengths.sort(reverse=True)
    acc = n50 = 0
    for l in lengths:
        acc += l
        if acc >= tot / 2:
            n50 = l
            break
    gc_pct = (100.0 * gc / tot) if tot else 0.0
    passed = (5_500_000 <= tot <= 7_800_000) and (len(lengths) <= 500) and (n50 >= 15_000) and (64.0 <= gc_pct <= 68.5)
    return {"length": tot, "n_contigs": len(lengths), "n50": n50, "gc_pct": round(gc_pct, 3), "qc_pass": passed}


def load_ardap_vars(ardap_db: Path) -> dict:
    ardap_vars = defaultdict(set)
    con = sqlite3.connect(str(ardap_db))
    ab_map = {
        "MEM": "meropenem", "IPM": "imipenem", "CAZ": "ceftazidime", "FEP": "cefepime",
        "ATM": "aztreonam", "TZP": "piperacillin/tazobactam", "CZA": "ceftazidime/avibactam",
        "CZT": "ceftolozane/tazobactam", "CIP": "ciprofloxacin", "LVX": "levofloxacin",
        "AMK": "amikacin", "TOB": "tobramycin", "GEN": "gentamicin",
    }
    try:
        for gn, chg, ab in con.execute("SELECT Gene_name, Var_type, Antibiotic_affected FROM Variants_SNP_indel"):
            if not gn or not chg or not ab:
                continue
            for tok in str(ab).replace(",", " ").split():
                t = tok.strip().upper()
                if t in ab_map:
                    ardap_vars[(str(gn).strip(), str(chg).strip())].add(ab_map[t])
    except Exception:
        pass
    con.close()
    return ardap_vars


def build_clusters(pw_tsv: Path, gids: list[str], thr: float = 0.005) -> dict[str, str]:
    parent = {g: g for g in gids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    gset = set(gids)
    with pw_tsv.open() as f:
        for ln in f:
            parts = ln.strip().split("\t")
            if len(parts) < 3:
                continue
            a = Path(parts[0]).stem
            b = Path(parts[1]).stem
            try:
                d = float(parts[2])
            except ValueError:
                continue
            if a in gset and b in gset and d <= thr:
                union(a, b)
    comp = {}
    cid_map = {}
    for g in sorted(gids):
        r = find(g)
        if r not in cid_map:
            cid_map[r] = f"PAEXT_CL{len(cid_map):03d}"
        comp[g] = cid_map[r]
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-dir", type=Path, required=True)
    ap.add_argument("--pao1-fasta", type=Path, required=True)
    ap.add_argument("--pao1-gff", type=Path, required=True)
    ap.add_argument("--ardap-db", type=Path, required=True)
    ap.add_argument("--mash-pw", type=Path, required=True)
    ap.add_argument("--cv-to-ext-mash", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    _, genes = pab.load_pao1_genes(args.pao1_fasta, args.pao1_gff)
    ardap_vars = load_ardap_vars(args.ardap_db)

    cand_gids = [ln.strip() for ln in (args.ext_dir / "meta/pa_external_gids.list").read_text().splitlines() if ln.strip()]
    qc_map = {}
    qc_pass_gids = []
    for g in cand_gids:
        fa = args.ext_dir / "assemblies" / f"{g}.fna"
        if not fa.is_file():
            qc_map[g] = {"qc_pass": False, "reason": "download_failed"}
            continue
        q = compute_assembly_qc(fa)
        has_all = all((args.ext_dir / sub / f"{g}{ext}").is_file() for sub, ext in (
            ("amrfinder", ".tsv"), ("rgi", ".txt"), ("resfinder", ".tsv"), ("pao1_paf", ".paf.gz")
        ))
        q["has_all_tool_outputs"] = has_all
        q["qc_pass"] = bool(q["qc_pass"] and has_all)
        qc_map[g] = q
        if q["qc_pass"]:
            qc_pass_gids.append(g)

    min_mash_to_cv = {g: 1.0 for g in qc_pass_gids}
    gset = set(qc_pass_gids)
    with args.cv_to_ext_mash.open() as f:
        for ln in f:
            parts = ln.strip().split("\t")
            if len(parts) < 3:
                continue
            ext_g = Path(parts[1]).stem
            if ext_g in gset:
                d = float(parts[2])
                if d < min_mash_to_cv[ext_g]:
                    min_mash_to_cv[ext_g] = d

    clusters = build_clusters(args.mash_pw, qc_pass_gids, thr=0.005)
    drugs = list(pab.DRUG_ORDER)

    sample_events = {}
    caller_preds = {
        "amrfinder_4_2_7_raw": {d: {} for d in drugs},
        "card_rgi_raw": {d: {} for d in drugs},
        "card_rgi_filtered": {d: {} for d in drugs},
        "resfinder_90": {d: {} for d in drugs},
        "ardap_rules": {d: {} for d in drugs},
    }
    for g in qc_pass_gids:
        a_evs, a_drugs = pab.parse_amrfinder_tsv(args.ext_dir / "amrfinder" / f"{g}.tsv")
        p_evs = pab.parse_pao1_paf_variants(
            args.ext_dir / "pao1_paf" / f"{g}.paf.gz",
            genes,
            assembly_fasta=args.ext_dir / "assemblies" / f"{g}.fna",
        )
        rgi_raw_d, rgi_filt_d = pab.parse_rgi_txt(args.ext_dir / "rgi" / f"{g}.txt")
        resf_d = pab.parse_resfinder_tsv(args.ext_dir / "resfinder" / f"{g}.tsv")

        ardap_d = set(a_drugs)
        for e in p_evs:
            f_tok = e["feature"]
            if f_tok.startswith("PAO1_LOF:"):
                gn = f_tok.split(":", 1)[1]
                for d_k, w_v in pab.PAO1_CHROM_LOCI.get(gn, ("", [], "", [], {}))[4].items():
                    if w_v >= 0.6:
                        ardap_d.add(d_k)
            elif f_tok.startswith("PAO1_VAR:"):
                gn, chg = f_tok.split(":", 1)[1].split("|", 1)
                ardap_d.update(ardap_vars.get((gn, chg), set()))

        all_ev = [{k: v for k, v in e.items() if k != "subclass"} for e in a_evs] + p_evs
        sample_events[g] = all_ev
        for d in drugs:
            caller_preds["amrfinder_4_2_7_raw"][d][g] = 1.0 if d in a_drugs else 0.0
            caller_preds["card_rgi_raw"][d][g] = 1.0 if d in rgi_raw_d else 0.0
            caller_preds["card_rgi_filtered"][d][g] = 1.0 if d in rgi_filt_d else 0.0
            caller_preds["resfinder_90"][d][g] = 1.0 if d in resf_d else 0.0
            caller_preds["ardap_rules"][d][g] = 1.0 if d in ardap_d else 0.0

    out = {
        "schema": "causamr-r6-pa-external-features-no-labels-v1",
        "n_candidates": len(cand_gids),
        "n_qc_pass": len(qc_pass_gids),
        "qc_pass_ids": qc_pass_gids,
        "n_clusters": len(set(clusters.values())),
        "clusters": clusters,
        "min_mash_to_cv": min_mash_to_cv,
        "qc_summary": qc_map,
        "drugs": drugs,
        "sample_events": sample_events,
        "caller_preds": caller_preds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Packed {len(qc_pass_gids)}/{len(cand_gids)} QC-passing external PA genomes ({out['n_clusters']} clusters, ZERO labels) -> {args.output}")


if __name__ == "__main__":
    main()

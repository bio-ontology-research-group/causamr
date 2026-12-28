#!/usr/bin/env python3
"""Build leakage-free TB CRyPTIC v3.4.1 pack from staged IBEX source-cache.sqlite.

Reads ONLY already-staged IBEX artifacts:
  - source-cache.sqlite (41,357 CRyPTIC isolates with normalized H37Rv events)
  - component-candidate-57816654.json (frozen 5-fold relatedness-component splits)
  - UKMYC_PHENOTYPES.parquet & DST_MEASUREMENTS.parquet (measured AST phenotypes)
  - PREDICTIONS.parquet (official WHO-UCN-GTB-PCI-2023.5 v2.0 catalogue baseline)
  - who_v3/mutations.json (74 TB genes, 41,139 WHO v3 graded mutations)

Outputs compact `tb_cryptic_pack.json.gz` ready for ORIX H200 Mechanistic-KG v8
training & benchmarking against WHO v2, WHO v3, L2-LR, RF, and HistGBT.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sqlite3
import time
import zlib

import pyarrow.parquet as pq

# 16 core clinical anti-TB drugs in CRyPTIC v3.4.1
TB_DRUG_MAP = {
    "RIF": "rifampicin",
    "INH": "isoniazid",
    "EMB": "ethambutol",
    "PZA": "pyrazinamide",
    "LEV": "levofloxacin",
    "MXF": "moxifloxacin",
    "OFX": "ofloxacin",
    "AMI": "amikacin",
    "KAN": "kanamycin",
    "CAP": "capreomycin",
    "STM": "streptomycin",
    "ETH": "ethionamide",
    "BDQ": "bedaquiline",
    "CFZ": "clofazimine",
    "DLM": "delamanid",
    "LZD": "linezolid",
}
DRUG_CODES = list(TB_DRUG_MAP.keys())

LOF_SO = {
    "SO:0001587",  # stop_gained
    "SO:0001589",  # frameshift_variant
    "SO:0002012",  # start_lost
    "SO:0001574",  # splice_acceptor
    "SO:0001575",  # splice_donor
}
SYN_SO = {"SO:0001819"}  # synonymous_variant
MISSENSE_SO = {"SO:0001583"}  # missense_variant


# Alias H37Rv rRNA locus tags in source-cache.sqlite to WHO v3 mutations.json Ensembl IDs
LOCUS_ALIAS = {
    "Rvnr01": "EBG00000313325",  # 16S rRNA (rrs: AMI/KAN/CAP/STM)
    "Rvnr02": "EBG00000313339",  # 23S rRNA (rrl: LZD/CAP)
}


def load_who_v3_index(mut_json: Path):
    """Build exact (locus, genome_pos) -> {drug_code: best_grade} index from WHO v3 mutations.json."""
    name_to_code = {v: k for k, v in TB_DRUG_MAP.items()}
    raw = json.loads(mut_json.read_text())
    target_loci = set(raw.keys())
    pos_grade = defaultdict(dict)       # (locus, pos) -> {drug_code: grade_score}
    locus_drugs = defaultdict(set)      # locus -> set(drug_code)
    grade_rank = {
        "Assoc w R": 1.0,
        "Assoc w R - Interim": 0.7,
        "Not assoc w R": -0.4,
        "Not assoc w R - Interim": -0.2,
    }
    for locus, mdict in raw.items():
        for mname, info in mdict.items():
            gpos_list = info.get("genome_positions") or []
            annots = info.get("annotations") or []
            # Skip multi-base large deletions/duplications (>3 nt) from single-position SNP lookup
            # (otherwise a 1,294 bp katG deletion paints benign katG R463L as Assoc w R!)
            is_point_or_short = 1 <= len(gpos_list) <= 3
            for a in annots:
                d_code = name_to_code.get((a.get("drug") or "").strip().lower())
                if not d_code:
                    continue
                conf = a.get("confidence", "")
                if conf in ("Assoc w R", "Assoc w R - Interim"):
                    locus_drugs[locus].add(d_code)
                if not is_point_or_short or conf not in grade_rank:
                    continue
                sc = grade_rank[conf]
                for gp in gpos_list:
                    try:
                        pos_int = int(gp)
                    except (TypeError, ValueError):
                        continue
                    prev = pos_grade[(locus, pos_int)].get(d_code)
                    if prev is None or abs(sc) > abs(prev):
                        pos_grade[(locus, pos_int)][d_code] = sc
    return target_loci, pos_grade, {k: sorted(v) for k, v in locus_drugs.items()}


def load_splits(comp_json: Path):
    """Extract outer fold 0..4 and relatedness component ID per deduplicated isolate."""
    d = json.loads(comp_json.read_text())
    cand = d["candidate"]
    fold_of = {}
    group_of = {}
    for sp in cand["splits"]:
        if sp["inner"] != 0:
            continue
        outer = int(sp["outer"])
        for row in sp["splits"]["test"]:
            sid = row["sample_id"]
            fold_of[sid] = outer
            group_of[sid] = row["group"]
    return fold_of, group_of


def load_phenotypes_and_who_v2(tb_dir: Path, eligible_ids: set):
    """Load clean measured binary R/S phenotypes (UKMYC + DST_MEASUREMENTS, masking conflicts) and WHO v2 predictions."""
    # 1. UKMYC_PHENOTYPES (standardized quantitative broth microdilution plates)
    uk_labels = defaultdict(lambda: defaultdict(set))  # sid -> drug_code -> set({'R','S'})
    t_uk = pq.read_table(tb_dir / "UKMYC_PHENOTYPES.parquet", columns=["UNIQUEID", "DRUG", "BINARY_PHENOTYPE", "PHENOTYPE_QUALITY"])
    uids = t_uk.column("UNIQUEID").to_pylist()
    drugs = t_uk.column("DRUG").to_pylist()
    bphs = t_uk.column("BINARY_PHENOTYPE").to_pylist()
    quals = t_uk.column("PHENOTYPE_QUALITY").to_pylist()
    for uid, d, bp, q in zip(uids, drugs, bphs, quals):
        if uid not in eligible_ids or d not in TB_DRUG_MAP:
            continue
        if q in ("HIGH", "MEDIUM") and bp in ("R", "S"):
            uk_labels[uid][d].add(bp)

    # 2. DST_MEASUREMENTS (MGIT / LJ / etc., fills PZA, STM, CAP, OFX and broader cohort)
    dst_labels = defaultdict(lambda: defaultdict(set))
    t_dst = pq.read_table(tb_dir / "DST_MEASUREMENTS.parquet", columns=["UNIQUEID", "DRUG", "PHENOTYPE", "QUALITY"])
    for uid, d, ph, q in zip(
        t_dst.column("UNIQUEID").to_pylist(),
        t_dst.column("DRUG").to_pylist(),
        t_dst.column("PHENOTYPE").to_pylist(),
        t_dst.column("QUALITY").to_pylist(),
    ):
        if uid not in eligible_ids or d not in TB_DRUG_MAP:
            continue
        if q in ("HIGH", "MEDIUM") and ph in ("R", "S"):
            dst_labels[uid][d].add(ph)

    # Merge cleanly: if UKMYC has unambiguous R or S, use it unless DST conflicts; mask any conflict!
    labels = {}
    conflict_count = 0
    for uid in eligible_ids:
        u_map = {}
        for d in DRUG_CODES:
            s_uk = uk_labels[uid].get(d, set())
            s_dst = dst_labels[uid].get(d, set())
            comb = s_uk | s_dst
            if len(comb) == 1:
                u_map[d] = next(iter(comb))
            elif len(comb) > 1:
                conflict_count += 1
        if u_map:
            labels[uid] = u_map

    # 3. Official WHO v2.0 Catalogue predictions from PREDICTIONS.parquet
    who_v2 = defaultdict(dict)
    t_pr = pq.read_table(tb_dir / "PREDICTIONS.parquet", columns=["UNIQUEID", "DRUG", "PREDICTION", "CATALOGUE_NAME"])
    for uid, d, pr, cname in zip(
        t_pr.column("UNIQUEID").to_pylist(),
        t_pr.column("DRUG").to_pylist(),
        t_pr.column("PREDICTION").to_pylist(),
        t_pr.column("CATALOGUE_NAME").to_pylist(),
    ):
        if uid not in labels or d not in TB_DRUG_MAP:
            continue
        if cname == "WHO-UCN-GTB-PCI-2023.5" and pr in ("R", "S", "U", "F"):
            who_v2[uid][d] = pr

    # 4. Lineage metadata from GENOMES.parquet
    lineages = {}
    t_g = pq.read_table(tb_dir / "GENOMES.parquet", columns=["UNIQUEID", "LINEAGE", "SUBLINEAGE"])
    for uid, lin, sub in zip(
        t_g.column("UNIQUEID").to_pylist(),
        t_g.column("LINEAGE").to_pylist(),
        t_g.column("SUBLINEAGE").to_pylist(),
    ):
        if uid in labels:
            lineages[uid] = {"lineage": lin or "", "sublineage": sub or ""}

    return labels, who_v2, lineages, conflict_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", type=Path, required=True)
    ap.add_argument("--splits-json", type=Path, required=True)
    ap.add_argument("--tb-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    target_loci, pos_grade, locus_drugs = load_who_v3_index(args.tb_dir / "mutations.json")
    print(f"WHO v3 loaded: {len(target_loci)} loci, {len(pos_grade)} graded (locus,pos) entries", flush=True)

    fold_of, group_of = load_splits(args.splits_json)
    print(f"Frozen relatedness splits loaded: {len(fold_of)} isolates across {len(set(group_of.values()))} components", flush=True)

    labels, who_v2, lineages, conflicts = load_phenotypes_and_who_v2(args.tb_dir, set(fold_of.keys()))
    print(f"Measured TB phenotypes loaded: {len(labels)} isolates with >=1 drug label ({conflicts} conflicts masked), WHO v2 preds={len(who_v2)}", flush=True)

    # Stream source-cache.sqlite ONLY for labeled isolates and extract variants in the 74 TB AMR loci!
    con = sqlite3.connect(str(args.sqlite))
    cur = con.cursor()
    sample_events = {}
    who_v3_calls = {}  # sid -> {drug_code: 'R'/'S'}
    var_freq = Counter()
    kept_iso = 0
    for sid, payload in cur.execute("SELECT sample, payload FROM records"):
        if sid not in labels:
            continue
        ev = json.loads(zlib.decompress(payload))["evidence"]
        evs = []
        seen_tok = set()
        v3_r = set()
        for e in ev.get("events", []):
            state = e.get("state")
            if state not in ("observed_major", "observed_minor"):
                continue
            raw_key = e.get("raw_key") or ""
            if "|" not in raw_key:
                continue
            coord = raw_key.split("|", 1)[1]  # e.g. "7362:G>C"
            pos_str = coord.split(":", 1)[0]
            try:
                pos_int = int(pos_str)
            except ValueError:
                continue
            ev_type = e.get("event_type", "snp")
            is_minor = (state == "observed_minor")
            for ctx in e.get("contexts", []):
                cid = ctx.get("context_id") or ""
                if "|" not in cid:
                    continue
                locus = cid.split("|", 1)[1]
                locus = LOCUS_ALIAS.get(locus, locus)
                if locus not in target_loci:
                    continue
                so_ids = set(ctx.get("consequence_ids") or [])
                grades = pos_grade.get((locus, pos_int), {})
                has_who_r = any(g > 0 for g in grades.values())
                # Skip pure synonymous SNPs unless explicitly WHO v3 R-associated (e.g. fabG1 L203L)
                if so_ids and so_ids.issubset(SYN_SO) and ev_type == "snp" and not has_who_r:
                    continue
                for dc, gsc in grades.items():
                    if gsc > 0:
                        v3_r.add(dc)
                is_lof = bool(so_ids & LOF_SO) or ev_type in ("insertion", "deletion")
                is_mis = bool(so_ids & MISSENSE_SO)
                # 1. Exact coordinate variant event
                vtok = f"TBVAR:{locus}|{coord}"
                if vtok not in seen_tok:
                    seen_tok.add(vtok)
                    evs.append({
                        "feature": vtok,
                        "subtype": "POINT_DISRUPT" if is_lof else "POINT",
                        "identity": 80.0 if is_minor else 100.0,
                        "coverage": 100.0,
                        "method": "POINTX",
                    })
                    var_freq[vtok] += 1
                # 2. Gene-consequence mechanistic event (enables zero-shot rare LoF/missense generalization!)
                if is_lof:
                    gtok = f"TBGENE:{locus}|LOF"
                    if gtok not in seen_tok:
                        seen_tok.add(gtok)
                        evs.append({"feature": gtok, "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"})
                elif is_mis:
                    gtok = f"TBGENE:{locus}|MISSENSE"
                    if gtok not in seen_tok:
                        seen_tok.add(gtok)
                        evs.append({"feature": gtok, "subtype": "POINT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"})
        sample_events[sid] = evs
        who_v3_calls[sid] = {d: ("R" if d in v3_r else "S") for d in labels[sid]}
        kept_iso += 1
        if kept_iso % 5000 == 0:
            print(f"  streamed {kept_iso} TB isolates ({time.monotonic() - t0:.1f}s)...", flush=True)
    con.close()

    # Keep exact variant tokens that either occur >= 3 times OR match a WHO v3 graded position
    # (rare ungraded singletons still remain represented via their `TBGENE:<locus>|LOF` or `MISSENSE` mechanistic token!)
    kept_vars = set()
    for vtok, cnt in var_freq.items():
        if cnt >= 3:
            kept_vars.add(vtok)
        else:
            rest = vtok.split(":", 1)[1]
            loc, coord = rest.split("|", 1)
            pos_int = int(coord.split(":", 1)[0])
            if (loc, pos_int) in pos_grade:
                kept_vars.add(vtok)

    for sid in sample_events:
        sample_events[sid] = [
            e for e in sample_events[sid]
            if e["feature"].startswith("TBGENE:") or e["feature"] in kept_vars
        ]

    # Collect WHO v3 position-pooled graded weights for every kept TBVAR token (`pos_grade[(locus, pos)]`)
    var_who_grades = {}
    for vtok in sorted(kept_vars):
        rest = vtok.split(":", 1)[1]
        loc, coord = rest.split("|", 1)
        pos_int = int(coord.split(":", 1)[0])
        gmap = pos_grade.get((loc, pos_int))
        if gmap:
            var_who_grades[vtok] = gmap

    drug_counts = {d: {"R": 0, "S": 0} for d in DRUG_CODES}
    for sid in sample_events:
        for d, v in labels[sid].items():
            drug_counts[d][v] += 1

    pack = {
        "schema": "nelly-tb-cryptic-v8-pack-v1",
        "drug_codes": DRUG_CODES,
        "drug_names": TB_DRUG_MAP,
        "n_isolates": len(sample_events),
        "n_components": len({group_of[s] for s in sample_events}),
        "drug_counts": drug_counts,
        "target_loci": sorted(target_loci),
        "locus_drugs": locus_drugs,
        "var_who_grades": var_who_grades,
        "fold_of": {s: fold_of[s] for s in sample_events},
        "group_of": {s: group_of[s] for s in sample_events},
        "lineages": {s: lineages.get(s, {}) for s in sample_events},
        "labels": {s: labels[s] for s in sample_events},
        "who_v2": {s: who_v2.get(s, {}) for s in sample_events},
        "who_v3": who_v3_calls,
        "sample_events": sample_events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as f:
        json.dump(pack, f)
    print(f"\nDONE TB CRyPTIC PACK in {time.monotonic() - t0:.1f}s -> {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"Isolates={len(sample_events)}, Components={pack['n_components']}, Kept exact variants={len(kept_vars)}", flush=True)
    for d in DRUG_CODES:
        c = drug_counts[d]
        print(f"  {d:4s} ({TB_DRUG_MAP[d]:14s}): R={c['R']:5d}  S={c['S']:5d}  total={c['R']+c['S']:5d}", flush=True)


if __name__ == "__main__":
    main()

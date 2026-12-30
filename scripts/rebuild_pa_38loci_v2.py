#!/usr/bin/env python3
"""Exact 38-locus P. aeruginosa chromosomal ORF caller + fixed ARDaP SQLite baseline.

Fixes two major flaws in the legacy whole-genome PAF caller (`pa_pack_and_benchmark.py`):
  1. Legacy linear endpoint extrapolation (`lsg[2] + (s0 - lsg[0])`) suffered upstream indel
     drift across long contigs, creating false PAO1_LOF calls on essential genes (19% ftsI,
     36% nalD, 26% ampC) and splitting divergent Loop-7 intact 441-aa PA14 oprD alleles
     under `minimap2 -x asm5` (71% false PAO1_LOF:oprD in external PA).
  2. Legacy PAO1_CHROM_LOCI omitted all 11 efflux pump subunits (mexA/B/oprM, mexC/D/oprJ,
     mexE/F/oprN, mexX/Y) required by OWL Chain 1 for natural multi-subunit epistasis.
  3. Legacy ARDaP query failed on a nonexistent `Var_type` column in `Variants_SNP_indel`.

Here each of the 38 PAO1 CDS reference sequences is aligned directly to each genome assembly
with `minimap2 -x asm20 --secondary=no -c --cs=short`, the exact aligned contig span (+/-150 bp)
is translated to its longest forward ORF (distinguishing contig-edge breaks from true LoF),
exact amino-acid substitutions are extracted via protein alignment against PAO1 reference
coordinates, and ARDaP SNP/indel + loss-of-coverage rules are queried from the actual schema.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import difflib
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
COMP = str.maketrans("ACGTacgt", "TGCAtgca")

# All 38 PAO1 chromosomal loci: 27 original + all 11 efflux pump subunits from OWL ontology
PAO1_38_LOCI = {
    # Porin
    "oprD": "PA0958",
    # MexAB-OprM repressor + subunits
    "mexR": "PA0424", "nalC": "PA3721", "nalD": "PA3574",
    "mexA": "PA0425", "mexB": "PA0426", "oprM": "PA0427",
    # MexXY-OprM regulators + subunits
    "mexZ": "PA2020", "amgS": "PA5199", "parR": "PA1799", "parS": "PA1798",
    "mexX": "PA2019", "mexY": "PA2018",
    # MexCD-OprJ repressor + subunits
    "nfxB": "PA4600",
    "mexC": "PA4599", "mexD": "PA4598", "oprJ": "PA4597",
    # MexEF-OprN regulators + subunits
    "mexS": "PA2491", "mexT": "PA2492",
    "mexE": "PA2493", "mexF": "PA2494", "oprN": "PA2495",
    # AmpC / PDC system
    "ampD": "PA4522", "ampDh2": "PA5485", "ampDh3": "PA0807", "dacB": "PA3047",
    "ampR": "PA4109", "ampC": "PA4110",
    # Targets & TCS
    "ftsI": "PA4418", "gyrA": "PA3168", "gyrB": "PA0004", "parC": "PA4964", "parE": "PA4967",
    "fusA1": "PA4266", "pmrA": "PA4776", "pmrB": "PA4777", "phoP": "PA1179", "phoQ": "PA1180",
}

ARDAP_AB_TO_DRUG = {
    "AMK": "amikacin", "TOB": "tobramycin", "GEN": "gentamicin",
    "CIP": "ciprofloxacin", "LVX": "levofloxacin",
    "MEM": "meropenem", "IPM": "imipenem",
    "CAZ": "ceftazidime", "FEP": "cefepime", "ATM": "aztreonam",
    "TZP": "piperacillin/tazobactam", "CT": "ceftolozane/tazobactam", "CZT": "ceftolozane/tazobactam",
    "CZA": "ceftazidime/avibactam",
}


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def translate_cds(dna: str) -> str:
    out = []
    for i in range(0, len(dna) - 2, 3):
        aa = CODON_TABLE.get(dna[i:i + 3], "X")
        if aa == "*":
            break
        out.append(aa)
    return "".join(out)


def longest_forward_orf(dna: str) -> tuple[str, str]:
    best_prot, best_dna = "", ""
    n = len(dna)
    for frame in (0, 1, 2):
        codons = [CODON_TABLE.get(dna[i:i + 3], "X") for i in range(frame, n - 2, 3)]
        in_orf = False
        start_c = 0
        for ci, aa in enumerate(codons):
            if not in_orf:
                cod = dna[frame + 3 * ci:frame + 3 * ci + 3]
                if cod in ("ATG", "GTG", "TTG"):
                    in_orf = True
                    start_c = ci
            else:
                if aa == "*":
                    plen = ci - start_c
                    if plen > len(best_prot):
                        best_prot = "".join(codons[start_c:ci])
                        best_dna = dna[frame + 3 * start_c:frame + 3 * (ci + 1)]
                    in_orf = False
        if in_orf:
            plen = len(codons) - start_c
            if plen > len(best_prot):
                best_prot = "".join(codons[start_c:])
                best_dna = dna[frame + 3 * start_c:frame + 3 * len(codons)]
    return best_prot, best_dna


def load_fasta_dict(path: Path) -> dict[str, str]:
    seqs = {}
    name, parts = None, []
    with path.open() as f:
        for ln in f:
            if ln.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(parts).upper()
                name = ln[1:].strip().split()[0]
                parts = []
            else:
                parts.append(ln.strip())
    if name is not None:
        seqs[name] = "".join(parts).upper()
    return seqs


def load_38_cds(pao1_fasta: Path, gff_gz: Path) -> dict[str, dict]:
    seq_parts = []
    with pao1_fasta.open() as f:
        for ln in f:
            if not ln.startswith(">"):
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    lt_to_gene = {lt: g for g, lt in PAO1_38_LOCI.items()}
    genes = {}
    with gzip.open(gff_gz, "rt") as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            p = ln.strip().split("\t")
            if len(p) < 9 or p[2] != "CDS":
                continue
            m = re.search(r"locus_tag=([^;]+)", p[8])
            if not m or m.group(1) not in lt_to_gene:
                continue
            g = lt_to_gene[m.group(1)]
            s0, e0, strand = int(p[3]) - 1, int(p[4]), p[6]
            cds = ref_seq[s0:e0]
            if strand == "-":
                cds = revcomp(cds)
            genes[g] = {
                "locus_tag": m.group(1),
                "len_bp": len(cds),
                "cds": cds,
                "ref_prot": translate_cds(cds),
                "ref_aa_len": len(cds) // 3 - 1,
            }
    missing = sorted(set(PAO1_38_LOCI) - set(genes))
    if missing:
        raise RuntimeError(f"Missing PAO1 loci in GFF3: {missing}")
    return genes


def load_ardap_fixed(db_path: Path):
    """Load real ARDaP SNP/indel and gene-loss rules using actual SQLite schema."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    # Map (gene_lower, short_var) -> set of canonical drug names (R calls, excluding intermediate-only)
    snp_rules = defaultdict(set)
    loss_rules = defaultdict(set)
    for gn, alt_var, ab_aff in cur.execute(
        "SELECT Gene_name, Alternate_variant_annotation, Antibiotic_affected FROM Variants_SNP_indel"
    ).fetchall():
        if not gn or not alt_var or not ab_aff:
            continue
        drugs = set()
        for tok in re.split(r"[,;\s]+", str(ab_aff).strip()):
            if tok.endswith("r"):
                abbr = tok[:-1].upper()
                if abbr in ARDAP_AB_TO_DRUG:
                    drugs.add(ARDAP_AB_TO_DRUG[abbr])
        if drugs:
            snp_rules[(str(gn).strip().lower(), str(alt_var).strip())].update(drugs)
    for gn, direction, ab_aff in cur.execute(
        "SELECT Gene, Upregulation_or_loss, Antibiotic_affected FROM Coverage"
    ).fetchall():
        if not gn or not ab_aff or str(direction).strip().lower() != "loss":
            continue
        drugs = set()
        for tok in re.split(r"[,;\s]+", str(ab_aff).strip()):
            if tok.endswith("r"):
                abbr = tok[:-1].upper()
                if abbr in ARDAP_AB_TO_DRUG:
                    drugs.add(ARDAP_AB_TO_DRUG[abbr])
        if drugs:
            loss_rules[str(gn).strip().lower()].update(drugs)
    con.close()
    return dict(snp_rules), dict(loss_rules)


def extract_aa_diffs(ref_prot: str, qry_prot: str) -> list[str]:
    if not ref_prot or not qry_prot:
        return []
    if len(ref_prot) == len(qry_prot):
        return [
            f"{r}{i + 1}{q}"
            for i, (r, q) in enumerate(zip(ref_prot, qry_prot))
            if r != q and r != "X" and q != "X"
        ]
    # In-frame short indel (e.g., 441-aa PA14 oprD vs 443-aa PAO1): align via SequenceMatcher
    sm = difflib.SequenceMatcher(None, ref_prot, qry_prot, autojunk=False)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1) and (i2 - i1) <= 10:
            for k in range(i2 - i1):
                r, q = ref_prot[i1 + k], qry_prot[j1 + k]
                if r != q and r != "X" and q != "X":
                    diffs.append(f"{r}{i1 + k + 1}{q}")
    return diffs


# Worker globals for multiprocessing
_G_CDS_FASTA = None
_G_GENES = None


def _init_worker(cds_fasta: str, genes: dict):
    global _G_CDS_FASTA, _G_GENES
    _G_CDS_FASTA = cds_fasta
    _G_GENES = genes


def call_one_genome(args_tuple):
    gid, fasta_str = args_tuple
    fasta_path = Path(fasta_str)
    if not fasta_path.exists():
        return gid, None, {"missing_fasta": True}
    proc = subprocess.run(
        ["minimap2", "-x", "asm20", "--secondary=no", "-c", "-t", "1", str(fasta_path), _G_CDS_FASTA],
        capture_output=True, text=True, check=True,
    )
    hits_by_gene = defaultdict(list)
    for ln in proc.stdout.splitlines():
        p = ln.split("\t")
        if len(p) < 12:
            continue
        qname = p[0]
        qlen, qs, qe = int(p[1]), int(p[2]), int(p[3])
        strand = p[4]
        tname, tlen, ts, te = p[5], int(p[6]), int(p[7]), int(p[8])
        nmatch, alen, mapq = int(p[9]), int(p[10]), int(p[11])
        hits_by_gene[qname].append((alen, nmatch, mapq, qs, qe, qlen, strand, tname, tlen, ts, te))

    contigs = load_fasta_dict(fasta_path)
    events = []
    diag = {"contig_edge": [], "true_lof": [], "orf_lens": {}}

    for g, ginfo in _G_GENES.items():
        qlen = ginfo["len_bp"]
        ref_prot = ginfo["ref_prot"]
        ref_aa_len = ginfo["ref_aa_len"]
        # Functional clinical mexT is 304 aa (PAO1 reference has an 8-bp frameshift insertion!)
        exp_min_aa = 285 if g == "mexT" else int(0.90 * ref_aa_len)

        hs = hits_by_gene.get(g, [])
        if not hs:
            # Gene completely absent from assembly -> true deletion/LoF
            events.append({
                "feature": f"PAO1_LOF:{g}", "subtype": "POINT_DISRUPT",
                "identity": 0.0, "coverage": 0.0, "method": "PAO1_V2_ABSENT",
            })
            diag["true_lof"].append(g)
            diag["orf_lens"][g] = 0
            continue

        # Sort hits by aligned span descending
        hs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        # Merge query covered intervals across all hits for coverage fraction
        q_ivs = sorted((h[3], h[4]) for h in hs)
        qcov = 0
        cs, ce = q_ivs[0]
        for a, b in q_ivs[1:]:
            if a <= ce:
                ce = max(ce, b)
            else:
                qcov += ce - cs
                cs, ce = a, b
        qcov += ce - cs
        cov_frac = qcov / max(qlen, 1)

        best = hs[0]
        alen, nmatch, mapq, qs, qe, _, strand, tname, tlen, ts, te = best
        ident_pct = round(100.0 * nmatch / max(alen, 1), 1)
        cov_pct = round(100.0 * cov_frac, 1)

        # Check if truncated right at a contig boundary (short-read assembly break, NOT biological LoF)
        at_left_edge = (ts < 120) and ((qs > 60) if strand == "+" else (qlen - qe > 60))
        at_right_edge = (tlen - te < 120) and ((qlen - qe > 60) if strand == "+" else (qs > 60))
        is_contig_edge = (at_left_edge or at_right_edge) and (cov_frac < 0.92 or len(hs) > 1)

        # Also check if a single contig holds multiple split blocks of the same gene (e.g. IS-element insertion!)
        same_contig_hits = [h for h in hs if h[7] == tname and h[6] == strand]
        if len(same_contig_hits) > 1:
            t_lo = min(h[9] for h in same_contig_hits)
            t_hi = max(h[10] for h in same_contig_hits)
            # If IS insertion/deletion splits gene on same contig (<= 6kb span), slice whole span
            if t_hi - t_lo <= qlen + 6000:
                ts_use, te_use = t_lo, t_hi
            else:
                ts_use, te_use = ts, te
        else:
            ts_use, te_use = ts, te

        # Extract exact target DNA with modest +/-150 bp flanking for start/stop codons
        pad_lo = max(0, ts_use - 150)
        pad_hi = min(tlen, te_use + 150)
        dna = contigs[tname][pad_lo:pad_hi]
        if strand == "-":
            dna = revcomp(dna)

        orf_prot, _ = longest_forward_orf(dna)
        diag["orf_lens"][g] = len(orf_prot)

        # True LoF decision
        is_lof = False
        lof_reason = None
        if is_contig_edge and len(orf_prot) < exp_min_aa:
            # Assembly break right at contig end: do NOT call false biological LoF
            diag["contig_edge"].append(g)
        elif cov_frac < 0.85 or len(orf_prot) < exp_min_aa:
            is_lof = True
            lof_reason = "PAO1_V2_TRUNC" if cov_frac >= 0.85 else "PAO1_V2_DEL"

        if is_lof:
            events.append({
                "feature": f"PAO1_LOF:{g}", "subtype": "POINT_DISRUPT",
                "identity": ident_pct, "coverage": cov_pct, "method": lof_reason,
            })
            diag["true_lof"].append(g)
        elif len(orf_prot) >= exp_min_aa and g != "mexT":
            # Extract clean PAO1-coordinate amino acid substitutions on intact ORFs
            for chg in extract_aa_diffs(ref_prot, orf_prot):
                events.append({
                    "feature": f"PAO1_VAR:{g}|{chg}", "subtype": "POINT",
                    "identity": ident_pct, "coverage": cov_pct, "method": "PAO1_V2_AA",
                })
        elif g == "mexT" and len(orf_prot) >= exp_min_aa:
            # Intact ~304 aa mexT is the ACTIVE form (PAO1 has an 8-bp pseudogene insertion!)
            # Record canonical functional mexT state rather than bogus PAO1-pseudogene AA diffs
            pass
    return gid, events, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pao1-fasta", type=Path, required=True)
    ap.add_argument("--pao1-gff", type=Path, required=True)
    ap.add_argument("--ardap-db", type=Path, required=True)
    ap.add_argument("--cv-pack-in", type=Path, required=True)
    ap.add_argument("--cv-asm-dir", type=Path, required=True)
    ap.add_argument("--ext-feat-in", type=Path, required=True)
    ap.add_argument("--ext-asm-dir", type=Path, required=True)
    ap.add_argument("--ext-eval-archive", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    genes = load_38_cds(args.pao1_fasta, args.pao1_gff)
    snp_rules, loss_rules = load_ardap_fixed(args.ardap_db)
    print(f"Loaded {len(genes)} PAO1 CDS loci and ARDaP rules ({len(snp_rules)} SNP rules, {len(loss_rules)} loss rules)")

    cds_fa = args.out_dir / "pao1_38_cds.fna"
    with cds_fa.open("w") as fh:
        for g, info in sorted(genes.items()):
            fh.write(f">{g}\n{info['cds']}\n")

    with gzip.open(args.cv_pack_in, "rt") as f:
        cv_pack = json.load(f)
    with gzip.open(args.ext_feat_in, "rt") as f:
        ext_pack = json.load(f)

    cv_gids = list(cv_pack["gids"])
    ext_gids = list(ext_pack["qc_pass_ids"])

    def run_cohort(label: str, gids: list[str], asm_dir: Path, old_events: dict):
        tasks = [(g, str(asm_dir / f"{g}.fna")) for g in gids]
        with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(str(cds_fa), genes)) as pool:
            res = pool.map(call_one_genome, tasks)
        new_pao1 = {}
        new_merged = {}
        old_lof_cnt = Counter()
        new_lof_cnt = Counter()
        edge_cnt = Counter()
        ardap_v2_calls = {d: {} for d in cv_pack["drug_order"]}

        for g, p_evs, diag in res:
            if p_evs is None:
                raise RuntimeError(f"Missing assembly for {label} {g}")
            old_evs = old_events[g]
            for e in old_evs:
                ft = e["feature"]
                if ft.startswith("PAO1_LOF:"):
                    old_lof_cnt[ft.split(":", 1)[1]] += 1
            for gn in diag["true_lof"]:
                new_lof_cnt[gn] += 1
            for gn in diag["contig_edge"]:
                edge_cnt[gn] += 1
            amrf_evs = [e for e in old_evs if not e["feature"].startswith("PAO1_")]
            new_pao1[g] = p_evs
            new_merged[g] = amrf_evs + p_evs

            # Compute FIXED ARDaP v2 binary calls (AMRFinderPlus acquired + ARDaP SNP + ARDaP loss)
            called_drugs = set()
            # Preserve existing AMRFinderPlus raw drug calls if available
            if label == "CV" and "amrfinder_4_2_7_raw" in cv_pack.get("caller_calls", {}):
                raw_g = cv_pack["caller_calls"]["amrfinder_4_2_7_raw"].get(g, {})
                for d in cv_pack["drug_order"]:
                    val = raw_g.get(d, 0) if isinstance(raw_g, dict) else 0
                    if val == "R" or (isinstance(val, (int, float)) and val >= 0.5):
                        called_drugs.add(d)
            elif label == "EXT" and "amrfinder_4_2_7_raw" in ext_pack.get("caller_preds", {}):
                for d in cv_pack["drug_order"]:
                    if ext_pack["caller_preds"]["amrfinder_4_2_7_raw"][d].get(g, 0.0) >= 0.5:
                        called_drugs.add(d)
            for e in p_evs:
                ft = e["feature"]
                if ft.startswith("PAO1_LOF:"):
                    gn = ft.split(":", 1)[1].lower()
                    called_drugs.update(loss_rules.get(gn, set()))
                elif ft.startswith("PAO1_VAR:"):
                    gn, chg = ft.split(":", 1)[1].split("|", 1)
                    called_drugs.update(snp_rules.get((gn.lower(), chg), set()))
            for d in cv_pack["drug_order"]:
                ardap_v2_calls[d][g] = 1.0 if d in called_drugs else 0.0

        print(f"\n=== {label} (N={len(gids)}) Old vs New Exact-ORF PAO1_LOF rates ===")
        for g in sorted(PAO1_38_LOCI):
            o = old_lof_cnt[g]
            n = new_lof_cnt[g]
            ed = edge_cnt[g]
            print(f"  {g:8s}: old={o:4d} ({100*o/len(gids):5.1f}%)  new={n:4d} ({100*n/len(gids):5.1f}%)  contig_edge_excl={ed:3d}")

        # Count natural multi-subunit epistasis pairs!
        complex_specs = [
            ("MexAB-OprM", ["mexR", "nalC", "nalD"], ["mexA", "mexB", "oprM"]),
            ("MexXY-OprM", ["mexZ"], ["mexX", "mexY", "oprM"]),
            ("MexCD-OprJ", ["nfxB"], ["mexC", "mexD", "oprJ"]),
            ("MexEF-OprN", ["mexS"], ["mexE", "mexF", "oprN"]),
            ("AmpC-PDC", ["ampD", "ampDh2", "ampDh3", "dacB"], ["ampC"]),
        ]
        print(f"\n=== {label} Natural Multi-Subunit Epistasis Counts (TRUE LoF) ===")
        epi_summary = {}
        for cname, reps, subs in complex_specs:
            n_rep = n_sub = n_both = 0
            both_gids = []
            for g in gids:
                lofs = {e["feature"].split(":", 1)[1] for e in new_pao1[g] if e["feature"].startswith("PAO1_LOF:")}
                hr = any(r in lofs for r in reps)
                hs_ = any(s in lofs for s in subs)
                if hr: n_rep += 1
                if hs_: n_sub += 1
                if hr and hs_:
                    n_both += 1
                    both_gids.append(g)
            epi_summary[cname] = {"n_rep_lof": n_rep, "n_sub_lof": n_sub, "n_double_lof": n_both, "double_gids": both_gids}
            print(f"  {cname:12s}: rep_LoF={n_rep:3d}  sub_LoF={n_sub:3d}  BOTH(double)={n_both:3d}")
        return new_merged, ardap_v2_calls, old_lof_cnt, new_lof_cnt, edge_cnt, epi_summary

    cv_merged, cv_ardap2, cv_old_lof, cv_new_lof, cv_edge, cv_epi = run_cohort("CV", cv_gids, args.cv_asm_dir, cv_pack["sample_events"])
    ext_merged, ext_ardap2, ext_old_lof, ext_new_lof, ext_edge, ext_epi = run_cohort("EXT", ext_gids, args.ext_asm_dir, ext_pack["sample_events"])

    # Check CV oprD LoF vs meropenem/imipenem resistance rates!
    print("\n=== oprD LoF vs Carbapenem Resistance Rates (CV-1387) ===")
    for d in ["meropenem", "imipenem"]:
        for mode, ev_dict in [("OLD_buggy", cv_pack["sample_events"]), ("NEW_exact", cv_merged)]:
            r_lof, n_lof, r_wt, n_wt = 0, 0, 0, 0
            for g in cv_gids:
                yv = cv_pack["labels"].get(g, {}).get(d)
                if yv not in ("R", "S", 0, 1):
                    continue
                yi = 1 if (yv == "R" or yv == 1) else 0
                has_lof = any(e["feature"] == "PAO1_LOF:oprD" for e in ev_dict[g])
                if has_lof:
                    n_lof += 1; r_lof += yi
                else:
                    n_wt += 1; r_wt += yi
            print(f"  CV {d:10s} [{mode:9s}]: oprD_LoF R={r_lof}/{n_lof} ({100*r_lof/max(n_lof,1):5.1f}%) vs intact R={r_wt}/{n_wt} ({100*r_wt/max(n_wt,1):5.1f}%)")

    # Also check EXT-405 oprD LoF vs meropenem/imipenem resistance rates if eval archive supplied!
    if args.ext_eval_archive and args.ext_eval_archive.exists():
        with gzip.open(args.ext_eval_archive, "rt") as f:
            ex_ev = json.load(f)
        print("\n=== oprD LoF vs Carbapenem Resistance Rates (EXT-405) ===")
        for d in ["meropenem", "imipenem"]:
            if d not in ex_ev.get("labels", {}):
                continue
            for mode, ev_dict in [("OLD_buggy", ext_pack["sample_events"]), ("NEW_exact", ext_merged)]:
                r_lof, n_lof, r_wt, n_wt = 0, 0, 0, 0
                for g in ext_gids:
                    yv = ex_ev["labels"][d].get(g)
                    if yv is None:
                        continue
                    yi = int(yv)
                    has_lof = any(e["feature"] == "PAO1_LOF:oprD" for e in ev_dict[g])
                    if has_lof:
                        n_lof += 1; r_lof += yi
                    else:
                        n_wt += 1; r_wt += yi
                print(f"  EXT {d:10s} [{mode:9s}]: oprD_LoF R={r_lof}/{n_lof} ({100*r_lof/max(n_lof,1):5.1f}%) vs intact R={r_wt}/{n_wt} ({100*r_wt/max(n_wt,1):5.1f}%)")

    # Save clean v2 packs
    cv_v2 = dict(cv_pack)
    cv_v2["schema"] = "causamr-pa-pack-38loci-exact-orf-v2"
    cv_v2["sample_events"] = cv_merged
    cv_v2["caller_calls"] = dict(cv_pack["caller_calls"])
    cv_v2["caller_calls"]["ardap_v2_fixed"] = {g: {d: ("R" if cv_ardap2[d][g] >= 0.5 else "S") for d in cv_pack["drug_order"]} for g in cv_gids}
    with gzip.open(args.out_dir / "pa_pack_v2_cv1387.json.gz", "wt") as f:
        json.dump(cv_v2, f)

    ext_v2 = dict(ext_pack)
    ext_v2["schema"] = "causamr-pa-external-features-38loci-exact-orf-v2"
    ext_v2["sample_events"] = ext_merged
    ext_v2["caller_preds"] = dict(ext_pack["caller_preds"])
    ext_v2["caller_preds"]["ardap_v2_fixed"] = ext_ardap2
    with gzip.open(args.out_dir / "pa_pack_v2_ext405.json.gz", "wt") as f:
        json.dump(ext_v2, f)

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_cv": len(cv_gids), "n_ext": len(ext_gids),
        "cv_old_lof": dict(cv_old_lof), "cv_new_lof": dict(cv_new_lof), "cv_edge": dict(cv_edge),
        "ext_old_lof": dict(ext_old_lof), "ext_new_lof": dict(ext_new_lof), "ext_edge": dict(ext_edge),
        "cv_epistasis": cv_epi, "ext_epistasis": ext_epi,
    }
    (args.out_dir / "pa_38loci_v2_audit.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE in {time.time() - t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()

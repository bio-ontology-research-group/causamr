#!/usr/bin/env python3
"""Cross-Kingdom Benchmark Track 4: Pseudomonas aeruginosa (BV-BRC Lab-Method + ARDaP + AMRFinderPlus + CARD RGI + ResFinder).

Two subcommands:
  1. `pack` (IBEX CPU):
     - Extracts exact chromosomal gene disruptions (coverage < 90%, frameshift indels,
       premature stop codons) AND exact amino-acid substitutions across the 28
       canonical P. aeruginosa chromosomal resistance/porin/efflux-regulator/AmpC/
       PBP/QRDR/polymyxin loci directly from `minimap2 -x asm5 --cs=short` PAF
       alignments against Pa_PAO1.fasta + NC_002516.2 GFF3 coordinates!
     - Combines with AMRFinderPlus 4.2.7 (`--organism Pseudomonas_aeruginosa --plus`),
       official CARD RGI 6.0.8 (raw + core-efflux-filtered), ABRicate ResFinder,
       ARDaP curated PAO1 DB (`Pseudomonas_aeruginosa_pao1.db`), and Mash 2.3
       lineage clusters (`tau = 0.005`) -> strict 5-fold lineage-held-out splits.
  2. `benchmark` (ORIX H200):
     - Builds `mechanistic-pa-kg-v8.json` (`NCBITaxon:287`, `nelly-amr-mechanistic-kg-v8`)
       using programmatically verified ARO drug IDs + GO processes + explicit
       mechanistic porin/efflux-regulator/AmpC regulatory cascades + ingested
       AMRFinderPlus & ARDaP curated drug links (`curated_confers_resistance_to`).
     - Runs ALL 8 `MechanisticPairedModel v8` ablation arms head-to-head against
       AMRFinderPlus 4.2.7 raw, CARD RGI 6.0.8 (filtered & raw), ResFinder 90%,
       ARDaP curated rules, L2-LR, RF, and HistGBT with 1,000-rep Mash cluster bootstrap!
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
import re
import sqlite3
import subprocess
import time

OBO = "http://purl.obolibrary.org/obo/"
PA_TAXON = "NCBITaxon:287"
SCHEMA_V8 = "nelly-amr-mechanistic-kg-v8"

# Programmatically verified ARO drug IDs (checked against aro.owl!) + MoA targets + GO processes
PA_DRUGS = {
    "meropenem": ("ARO_0000073", "meropenem", "PACLASS:carbapenem", ["PATARGET:PBP_cell_wall", "PATARGET:oprD_porin", "PATARGET:MexAB_OprM"], "GO:0009252"),
    "imipenem": ("ARO_3000170", "imipenem", "PACLASS:carbapenem", ["PATARGET:PBP_cell_wall", "PATARGET:oprD_porin"], "GO:0009252"),
    "ceftazidime": ("ARO_0000060", "ceftazidime", "PACLASS:cephalosporin", ["PATARGET:PBP3_ftsI", "PATARGET:AmpC_PDC", "PATARGET:MexAB_OprM"], "GO:0009252"),
    "cefepime": ("ARO_0000059", "cefepime", "PACLASS:cephalosporin", ["PATARGET:PBP3_ftsI", "PATARGET:AmpC_PDC", "PATARGET:MexAB_OprM", "PATARGET:MexXY_OprM"], "GO:0009252"),
    "aztreonam": ("ARO_3000550", "aztreonam", "PACLASS:monobactam", ["PATARGET:PBP3_ftsI", "PATARGET:MexAB_OprM"], "GO:0009252"),
    "piperacillin/tazobactam": ("ARO_3004021", "piperacillin-tazobactam", "PACLASS:penicillin_inh", ["PATARGET:PBP3_ftsI", "PATARGET:AmpC_PDC", "PATARGET:MexAB_OprM"], "GO:0009252"),
    "ceftazidime/avibactam": ("ARO_3007072", "ceftazidime-avibactam", "PACLASS:ceph_bli", ["PATARGET:PBP3_ftsI", "PATARGET:AmpC_PDC", "PATARGET:MexAB_OprM"], "GO:0009252"),
    "ceftolozane/tazobactam": ("ARO_3004724", "ceftolozane-tazobactam", "PACLASS:ceph_bli", ["PATARGET:PBP3_ftsI", "PATARGET:AmpC_PDC"], "GO:0009252"),
    "ciprofloxacin": ("ARO_0000036", "ciprofloxacin", "PACLASS:fluoroquinolone", ["PATARGET:gyrA_parC_topo", "PATARGET:MexAB_OprM", "PATARGET:MexCD_OprJ", "PATARGET:MexEF_OprN"], "GO:0006265"),
    "levofloxacin": ("ARO_0000071", "levofloxacin", "PACLASS:fluoroquinolone", ["PATARGET:gyrA_parC_topo", "PATARGET:MexAB_OprM", "PATARGET:MexCD_OprJ", "PATARGET:MexEF_OprN"], "GO:0006265"),
    "amikacin": ("ARO_0000013", "amikacin", "PACLASS:aminoglycoside", ["PATARGET:30S_ribosome", "PATARGET:MexXY_OprM"], "GO:0006412"),
    "tobramycin": ("ARO_0000052", "tobramycin", "PACLASS:aminoglycoside", ["PATARGET:30S_ribosome", "PATARGET:MexXY_OprM"], "GO:0006412"),
    "gentamicin": ("ARO_3007382", "gentamicin", "PACLASS:aminoglycoside", ["PATARGET:30S_ribosome", "PATARGET:MexXY_OprM"], "GO:0006412"),
}
DRUG_ORDER = list(PA_DRUGS.keys())

# Canonical P. aeruginosa chromosomal resistance/porin/efflux-regulator/AmpC loci (gene_name or PA locus tag)
PAO1_CHROM_LOCI = {
    # Porin permeability
    "oprD": ("PA0958", ["PATARGET:oprD_porin"], "PAMECH:reduced_permeability_porin_loss", [], {"imipenem": 0.9, "meropenem": 0.7}),
    # MexAB-OprM efflux repressors (LoF -> efflux hyperexpression -> broad beta-lactam + FQ R!)
    "mexR": ("PA0424", ["PATARGET:MexAB_OprM"], "PAMECH:efflux_derepression", ["MexAB_OprM"], {"meropenem": 0.6, "ceftazidime": 0.6, "cefepime": 0.6, "aztreonam": 0.7, "ciprofloxacin": 0.6, "levofloxacin": 0.6, "piperacillin/tazobactam": 0.6}),
    "nalC": ("PA3721", ["PATARGET:MexAB_OprM"], "PAMECH:efflux_derepression", ["MexAB_OprM"], {"meropenem": 0.5, "ceftazidime": 0.5, "aztreonam": 0.6, "ciprofloxacin": 0.5, "levofloxacin": 0.5}),
    "nalD": ("PA3574", ["PATARGET:MexAB_OprM"], "PAMECH:efflux_derepression", ["MexAB_OprM"], {"meropenem": 0.6, "ceftazidime": 0.6, "cefepime": 0.6, "aztreonam": 0.7, "ciprofloxacin": 0.6, "levofloxacin": 0.6}),
    # MexXY-OprM efflux repressor / two-component activator (aminoglycosides + cefepime!)
    "mexZ": ("PA2020", ["PATARGET:MexXY_OprM"], "PAMECH:efflux_derepression", ["MexXY_OprM"], {"amikacin": 0.7, "tobramycin": 0.7, "gentamicin": 0.7, "cefepime": 0.5}),
    "amgS": ("PA5199", ["PATARGET:MexXY_OprM"], "PAMECH:efflux_activation", ["MexXY_OprM"], {}),
    "parR": ("PA1799", ["PATARGET:MexXY_OprM"], "PAMECH:efflux_activation", ["MexXY_OprM"], {}),
    "parS": ("PA1798", ["PATARGET:MexXY_OprM"], "PAMECH:efflux_activation", ["MexXY_OprM"], {}),
    # MexCD-OprJ & MexEF-OprN efflux regulators
    "nfxB": ("PA4600", ["PATARGET:MexCD_OprJ"], "PAMECH:efflux_derepression", ["MexCD_OprJ"], {"ciprofloxacin": 0.7, "levofloxacin": 0.7, "cefepime": 0.5}),
    "mexS": ("PA2491", ["PATARGET:MexEF_OprN", "PATARGET:oprD_porin"], "PAMECH:efflux_derepression", ["MexEF_OprN"], {"ciprofloxacin": 0.6, "levofloxacin": 0.6, "imipenem": 0.5}),
    "mexT": ("PA2492", ["PATARGET:MexEF_OprN", "PATARGET:oprD_porin"], "PAMECH:efflux_activation", ["MexEF_OprN"], {}),
    # AmpC / PDC derepression (ampD, dacB/PBP4 LoF -> AmpC hyperproduction!) & AmpC omega-loop
    "ampD": ("PA4522", ["PATARGET:AmpC_PDC"], "PAMECH:ampc_derepression", ["ampC"], {"ceftazidime": 0.8, "cefepime": 0.7, "piperacillin/tazobactam": 0.8, "aztreonam": 0.6, "ceftolozane/tazobactam": 0.5}),
    "ampDh2": ("PA5485", ["PATARGET:AmpC_PDC"], "PAMECH:ampc_derepression", ["ampC"], {"ceftazidime": 0.5, "piperacillin/tazobactam": 0.5}),
    "ampDh3": ("PA0807", ["PATARGET:AmpC_PDC"], "PAMECH:ampc_derepression", ["ampC"], {"ceftazidime": 0.5, "piperacillin/tazobactam": 0.5}),
    "dacB": ("PA3047", ["PATARGET:AmpC_PDC"], "PAMECH:ampc_derepression", ["ampC"], {"ceftazidime": 0.8, "cefepime": 0.7, "piperacillin/tazobactam": 0.8, "aztreonam": 0.6, "ceftolozane/tazobactam": 0.6}),
    "ampR": ("PA4109", ["PATARGET:AmpC_PDC"], "PAMECH:ampc_regulation", ["ampC"], {}),
    "ampC": ("PA4110", ["PATARGET:AmpC_PDC"], "PAMECH:beta_lactam_inactivation", [], {}),
    # PBP3 target alteration
    "ftsI": ("PA4418", ["PATARGET:PBP3_ftsI", "PATARGET:PBP_cell_wall"], "PAMECH:target_alteration", [], {}),
    # QRDR topoisomerase target alteration
    "gyrA": ("PA3168", ["PATARGET:gyrA_parC_topo"], "PAMECH:target_alteration", [], {}),
    "gyrB": ("PA0004", ["PATARGET:gyrA_parC_topo"], "PAMECH:target_alteration", [], {}),
    "parC": ("PA4964", ["PATARGET:gyrA_parC_topo"], "PAMECH:target_alteration", [], {}),
    "parE": ("PA4967", ["PATARGET:gyrA_parC_topo"], "PAMECH:target_alteration", [], {}),
    # Aminoglycoside EF-G & polymyxin TCS
    "fusA1": ("PA4266", ["PATARGET:30S_ribosome"], "PAMECH:target_alteration", [], {}),
    "pmrA": ("PA4776", ["PATARGET:MexXY_OprM"], "PAMECH:membrane_modification", [], {}),
    "pmrB": ("PA4777", ["PATARGET:MexXY_OprM"], "PAMECH:membrane_modification", [], {}),
    "phoP": ("PA1179", ["PATARGET:MexXY_OprM"], "PAMECH:membrane_modification", [], {}),
    "phoQ": ("PA1180", ["PATARGET:MexXY_OprM"], "PAMECH:membrane_modification", [], {}),
}

ARDAP_AB_TO_DRUG = {
    "AMK": "amikacin", "TOB": "tobramycin", "GEN": "gentamicin",
    "CIP": "ciprofloxacin", "LVX": "levofloxacin",
    "MEM": "meropenem", "IPM": "imipenem",
    "CAZ": "ceftazidime", "FEP": "cefepime", "ATM": "aztreonam",
    "TZP": "piperacillin/tazobactam", "CT": "ceftolozane/tazobactam", "CZT": "ceftolozane/tazobactam",
    "CZA": "ceftazidime/avibactam",
}

CODON_TABLE = {
    'TTT':'F','TTC':'F','TTA':'L','TTG':'L','CTT':'L','CTC':'L','CTA':'L','CTG':'L',
    'ATT':'I','ATC':'I','ATA':'I','ATG':'M','GTT':'V','GTC':'V','GTA':'V','GTG':'V',
    'TCT':'S','TCC':'S','TCA':'S','TCG':'S','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
    'ACT':'T','ACC':'T','ACA':'T','ACG':'T','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
    'TAT':'Y','TAC':'Y','TAA':'*','TAG':'*','CAT':'H','CAC':'H','CAA':'Q','CAG':'Q',
    'AAT':'N','AAC':'N','AAA':'K','AAG':'K','GAT':'D','GAC':'D','GAA':'E','GAG':'E',
    'TGT':'C','TGC':'C','TGA':'*','TGG':'W','CGT':'R','CGC':'R','CGA':'R','CGG':'R',
    'AGT':'S','AGC':'S','AGA':'R','AGG':'R','GGT':'G','GGC':'G','GGA':'G','GGG':'G',
}
COMP = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_pao1_genes(fasta_path: Path, gff_gz: Path):
    """Load PAO1 chromosome sequence and exact CDS intervals for the 27 canonical PAO1 chromosomal loci."""
    seq_parts = []
    with fasta_path.open() as f:
        for ln in f:
            if not ln.startswith(">"):
                seq_parts.append(ln.strip().upper())
    ref_seq = "".join(seq_parts)
    lt_to_gene = {v[0]: k for k, v in PAO1_CHROM_LOCI.items()}
    genes = {}  # gene -> (start0, end0, strand, ref_cds)
    with gzip.open(gff_gz, "rt") as f:
        for ln in f:
            if ln.startswith("#"):
                continue
            p = ln.strip().split("\t")
            if len(p) < 9 or p[2] != "CDS":
                continue
            attrs = p[8]
            m_lt = re.search(r"locus_tag=([^;]+)", attrs)
            if not m_lt:
                continue
            lt = m_lt.group(1)
            if lt not in lt_to_gene:
                continue
            gname = lt_to_gene[lt]
            s0, e0, strand = int(p[3]) - 1, int(p[4]), p[6]
            cds = ref_seq[s0:e0]
            if strand == "-":
                cds = revcomp(cds)
            genes[gname] = (s0, e0, strand, cds)
    return ref_seq, genes


def _load_fasta_dict(fasta_path: Path) -> dict:
    seqs = {}
    name, parts = None, []
    with fasta_path.open() as f:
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


def _longest_forward_orf(dna: str) -> tuple:
    """Find the longest start-to-stop (ATG/GTG/TTG -> *) ORF across all 3 forward frames.

    Immune to upstream indel drift in long minimap2 contig alignments!
    Returns (protein_seq, orf_dna_with_stop).
    """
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


def parse_pao1_paf_variants(paf_gz: Path, genes: dict, assembly_fasta: Path = None):
    """Extract true chromosomal LoF (direct query-contig ORF translation!) & AA substitutions from minimap2 PAF + assembly."""
    cov_intervals = defaultdict(list)
    frameshifts = set()
    ref_subs = defaultdict(dict)  # gene -> {ref_pos0: alt_base}
    # Anchor segments per gene on (qname, aln_strand) to slice full gene DNA directly from assembly!
    gene_anchors = defaultdict(lambda: defaultdict(list))  # g -> (qname, strand) -> [(t_s, t_e, q_s, q_e)]

    g_list = sorted((s0, e0, g, strand) for g, (s0, e0, strand, _) in genes.items())
    contigs = _load_fasta_dict(assembly_fasta) if (assembly_fasta is not None and assembly_fasta.exists()) else {}

    with gzip.open(paf_gz, "rt") as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) < 12:
                continue
            mapq = int(p[11])
            if mapq < 10:
                continue
            qname = p[0]
            q_start, q_end, aln_strand = int(p[2]), int(p[3]), p[4]
            t_start, t_end = int(p[7]), int(p[8])
            cs_tag = None
            for tok in p[12:]:
                if tok.startswith("cs:Z:"):
                    cs_tag = tok[5:]
                    break
            over = [(s0, e0, g, st) for s0, e0, g, st in g_list if e0 + 300 > t_start and s0 - 300 < t_end]
            if not over:
                continue
            for s0, e0, g, _ in over:
                gene_anchors[g][(qname, aln_strand)].append((t_start, t_end, q_start, q_end))
                ov_s = max(s0, t_start)
                ov_e = min(e0, t_end)
                if ov_e > ov_s:
                    cov_intervals[g].append((ov_s, ov_e))
            if not cs_tag:
                continue
            rpos = t_start
            for m in re.finditer(r"(:(\d+)|\*([acgtnACGTN])([acgtnACGTN])|\+([acgtnACGTN]+)|-([acgtnACGTN]+))", cs_tag):
                if m.group(2) is not None:
                    rpos += int(m.group(2))
                elif m.group(3) is not None:
                    alt = m.group(4).upper()
                    for s0, e0, g, _ in over:
                        if s0 <= rpos < e0:
                            ref_subs[g][rpos] = alt
                    rpos += 1
                elif m.group(5) is not None:
                    ins = m.group(5)
                    if len(ins) % 3 != 0:
                        for s0, e0, g, _ in over:
                            if s0 + 9 <= rpos < e0 - 9:
                                frameshifts.add(g)
                elif m.group(6) is not None:
                    dlen = len(m.group(6))
                    if dlen % 3 != 0:
                        for s0, e0, g, _ in over:
                            if e0 - 9 > rpos and s0 + 9 < rpos + dlen:
                                frameshifts.add(g)
                    rpos += dlen

    out_events = []
    for g, (s0, e0, strand, ref_cds) in genes.items():
        glen = e0 - s0
        ref_aa_len = glen // 3 - 1
        # Merge covered intervals
        ivs = sorted(cov_intervals.get(g, []))
        covered = 0
        if ivs:
            cs, ce = ivs[0]
            for a, b in ivs[1:]:
                if a <= ce:
                    ce = max(ce, b)
                else:
                    covered += ce - cs
                    cs, ce = a, b
            covered += ce - cs
        cov_frac = covered / max(glen, 1)

        # Direct contig-DNA ORF verification (eliminates false LoF on divergent intact alleles like PA14 oprD!)
        direct_dna = None
        if contigs and g in gene_anchors:
            best_pair = None
            best_span = -1
            for (qn, ast), segs in gene_anchors[g].items():
                if qn not in contigs:
                    continue
                # Find segments covering near s0 and near e0
                left_segs = [sg for sg in segs if sg[0] <= s0 + 100 and sg[1] >= s0 - 300]
                right_segs = [sg for sg in segs if sg[0] <= e0 + 300 and sg[1] >= e0 - 100]
                if not left_segs or not right_segs:
                    continue
                lsg = min(left_segs, key=lambda sg: abs(max(sg[0], min(sg[1], s0)) - s0))
                rsg = min(right_segs, key=lambda sg: abs(max(sg[0], min(sg[1], e0)) - e0))
                if ast == "+":
                    q_s0 = lsg[2] + (s0 - lsg[0])
                    q_e0 = rsg[3] - (rsg[1] - e0)
                    q_lo, q_hi = q_s0, q_e0
                else:
                    q_s0 = lsg[3] - (s0 - lsg[0])
                    q_e0 = rsg[2] + (rsg[1] - e0)
                    q_lo, q_hi = q_e0, q_s0
                span = q_hi - q_lo
                if 50 <= span <= glen + 5000 and 0 <= q_lo < q_hi <= len(contigs[qn]):
                    if best_pair is None or abs(span - glen) < abs(best_span - glen):
                        best_pair = (qn, ast, q_lo, q_hi)
                        best_span = span
            if best_pair is not None:
                qn, ast, q_lo, q_hi = best_pair
                pad_lo = max(0, q_lo - 150)
                pad_hi = min(len(contigs[qn]), q_hi + 150)
                dna = contigs[qn][pad_lo:pad_hi]
                if ast == "-":
                    dna = revcomp(dna)
                if strand == "-":
                    dna = revcomp(dna)
                direct_dna = dna

        aa_changes = []
        if direct_dna is not None:
            orf_prot, orf_dna = _longest_forward_orf(direct_dna)
            # For mexT, PAO1 ref itself has an 8bp insertion; intact functional mexT is ~304 aa (912 bp)
            exp_aa = 290 if g == "mexT" else int(0.92 * ref_aa_len)
            is_lof = (len(orf_prot) < exp_aa) or (abs(best_span - glen) > 250 and g != "mexT")
            # Exact codon-by-codon AA diffs when intact ORF length matches reference CDS
            if len(orf_dna) == glen:
                n_cod = glen // 3
                for ci in range(n_cod - 1):
                    rc = ref_cds[3 * ci:3 * ci + 3]
                    ac = orf_dna[3 * ci:3 * ci + 3]
                    if rc != ac:
                        raa = CODON_TABLE.get(rc, "X")
                        aaa = CODON_TABLE.get(ac, "X")
                        if raa != aaa and raa != "X" and aaa != "X":
                            if aaa == "*":
                                is_lof = True
                                aa_changes.append(f"{raa}{ci + 1}*")
                            else:
                                aa_changes.append(f"{raa}{ci + 1}{aaa}")
            elif not is_lof and ref_subs.get(g):
                subs = ref_subs[g]
                alt_arr = list(ref_cds)
                for rp, ab in subs.items():
                    idx = (rp - s0) if strand == "+" else ((e0 - 1) - rp)
                    if 0 <= idx < len(alt_arr):
                        alt_arr[idx] = ab if strand == "+" else ab.translate(COMP)
                alt_cds = "".join(alt_arr)
                for ci in range(glen // 3 - 1):
                    rc, ac = ref_cds[3 * ci:3 * ci + 3], alt_cds[3 * ci:3 * ci + 3]
                    if rc != ac:
                        raa, aaa = CODON_TABLE.get(rc, "X"), CODON_TABLE.get(ac, "X")
                        if raa != aaa and raa != "X" and aaa != "X" and aaa != "*":
                            aa_changes.append(f"{raa}{ci + 1}{aaa}")
        else:
            is_lof = (cov_frac < 0.90) or (g in frameshifts)
            subs = ref_subs.get(g, {})
            if subs and cov_frac >= 0.85:
                alt_arr = list(ref_cds)
                for rp, ab in subs.items():
                    idx = (rp - s0) if strand == "+" else ((e0 - 1) - rp)
                    if 0 <= idx < len(alt_arr):
                        alt_arr[idx] = ab if strand == "+" else ab.translate(COMP)
                alt_cds = "".join(alt_arr)
                for ci in range(glen // 3 - 1):
                    rc, ac = ref_cds[3 * ci:3 * ci + 3], alt_cds[3 * ci:3 * ci + 3]
                    if rc != ac:
                        raa, aaa = CODON_TABLE.get(rc, "X"), CODON_TABLE.get(ac, "X")
                        if raa != aaa and raa != "X" and aaa != "X":
                            if aaa == "*":
                                is_lof = True
                                aa_changes.append(f"{raa}{ci + 1}*")
                            else:
                                aa_changes.append(f"{raa}{ci + 1}{aaa}")
        if is_lof:
            out_events.append({"feature": f"PAO1_LOF:{g}", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": round(cov_frac * 100.0, 1), "method": "PAO1_LOF"})
        for chg in aa_changes:
            out_events.append({"feature": f"PAO1_VAR:{g}|{chg}", "subtype": "POINT", "identity": 100.0, "coverage": round(cov_frac * 100.0, 1), "method": "POINTX"})
    return out_events


def parse_amrfinder_tsv(path: Path):
    """Parse AMRFinderPlus 4.2.7 TSV for P. aeruginosa into events + raw rule drug calls."""
    evs = []
    raw_drugs = set()
    # Map AMRFinderPlus Subclass tokens to our 13 clinical PA drugs
    sub_map = {
        "CARBAPENEM": ["meropenem", "imipenem"],
        "MEROPENEM": ["meropenem"], "IMIPENEM": ["imipenem"],
        "CEPHALOSPORIN": ["ceftazidime", "cefepime"],
        "CEFTAZIDIME": ["ceftazidime"], "CEFEPIME": ["cefepime"],
        "AZTREONAM": ["aztreonam"],
        "BETA-LACTAM": ["ceftazidime", "cefepime", "piperacillin/tazobactam"],
        "QUINOLONE": ["ciprofloxacin", "levofloxacin"],
        "FLUOROQUINOLONE": ["ciprofloxacin", "levofloxacin"],
        "AMIKACIN": ["amikacin"], "TOBRAMYCIN": ["tobramycin"], "GENTAMICIN": ["gentamicin"],
        "AMINOGLYCOSIDE": ["amikacin", "tobramycin", "gentamicin"],
    }
    if not path.exists() or path.stat().st_size == 0:
        return evs, raw_drugs
    with path.open() as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for r in rdr:
            etype = r.get("Element type") or r.get("Type") or ""
            if etype != "AMR":
                continue
            sym = (r.get("Element symbol") or r.get("Gene symbol") or "").strip()
            sub = (r.get("Subclass") or "").strip().upper()
            st = (r.get("Element subtype") or r.get("Subtype") or "AMR").strip()
            ident = float(r.get("% Identity to reference sequence") or r.get("% Identity to reference") or 100.0)
            cov = float(r.get("% Coverage of reference sequence") or r.get("% Coverage of reference") or 100.0)
            method = (r.get("Method") or "EXACTX").strip()
            if not sym:
                continue
            evs.append({"feature": f"AMRF:{sym}", "subtype": st, "identity": ident, "coverage": cov, "method": method, "subclass": sub})
            # Intrinsic PA genes that do NOT confer clinical R on their own unless mutated/overexpressed
            if sym.lower().startswith(("blapdc", "blaoxa-50", "blaoxa-395", "blaoxa-396", "blaoxa-485", "blaoxa-486", "blaoxa-488", "blaoxa-494", "blaoxa-846", "blaoxa-847", "blaoxa-905", "aph(3')-iib", "fosA", "catb7", "crpp")) and st != "POINT":
                continue
            for tok in sub.split("/"):
                tok = tok.strip()
                for d in sub_map.get(tok, []):
                    raw_drugs.add(d)
    return evs, raw_drugs


def parse_rgi_txt(path: Path):
    """Parse official CARD RGI 6.0.8 .txt into raw & core-efflux-filtered drug calls."""
    raw_d, filt_d = set(), set()
    if not path.exists() or path.stat().st_size == 0:
        return raw_d, filt_d
    # Ubiquitous PA intrinsic chromosomal genes/efflux that RGI flags in ~100% of PA genomes
    core_skip = ("mex", "oprm", "oprj", "oprn", "opm", "tri", "soxr", "arn", "bas", "cpx", "pdc-", "oxa-50", "oxa-395", "oxa-396", "oxa-485", "oxa-486", "oxa-488", "oxa-494", "aph(3')-iib", "catb7", "fosa", "crpp", "emre", "pmp", "mux")
    cls_map = {
        "carbapenem": ["meropenem", "imipenem"],
        "cephalosporin": ["ceftazidime", "cefepime", "ceftolozane/tazobactam", "ceftazidime/avibactam"],
        "monobactam": ["aztreonam"],
        "penam": ["piperacillin/tazobactam"],
        "fluoroquinolone": ["ciprofloxacin", "levofloxacin"],
        "aminoglycoside": ["amikacin", "tobramycin", "gentamicin"],
    }
    with path.open() as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for r in rdr:
            cut = (r.get("Cut_Off") or "").strip()
            if cut not in ("Perfect", "Strict"):
                continue
            aro_name = (r.get("Best_Hit_ARO") or "").lower()
            dcls = (r.get("Drug Class") or "").lower()
            mech = (r.get("Resistance Mechanism") or "").lower()
            matched = set()
            for kw, dlist in cls_map.items():
                if kw in dcls:
                    matched.update(dlist)
            raw_d.update(matched)
            if "efflux" in mech or any(ck in aro_name for ck in core_skip):
                continue
            filt_d.update(matched)
    return raw_d, filt_d


def parse_resfinder_tsv(path: Path):
    res_d = set()
    if not path.exists() or path.stat().st_size == 0:
        return res_d
    kw_map = {
        "meropenem": ["meropenem"], "imipenem": ["imipenem"], "carbapenem": ["meropenem", "imipenem"],
        "ceftazidime": ["ceftazidime"], "cefepime": ["cefepime"], "aztreonam": ["aztreonam"],
        "piperacillin": ["piperacillin/tazobactam"], "ciprofloxacin": ["ciprofloxacin", "levofloxacin"],
        "amikacin": ["amikacin"], "tobramycin": ["tobramycin"], "gentamicin": ["gentamicin"],
    }
    with path.open() as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for r in rdr:
            if float(r.get("%IDENTITY") or 0) < 90.0 or float(r.get("%COVERAGE") or 0) < 60.0:
                continue
            gene = (r.get("GENE") or "").lower()
            if any(x in gene for x in ("blapao", "blaoxa-50", "blaoxa-395", "blaoxa-396", "blaoxa-485", "blaoxa-486", "blaoxa-488", "blaoxa-494", "aph(3')-iib", "fosa", "catb7", "crpp")):
                continue
            res_str = (r.get("RESISTANCE") or "").lower()
            for kw, dlist in kw_map.items():
                if kw in res_str:
                    res_d.update(dlist)
    return res_d


def cmd_pack(args):
    t0 = time.monotonic()
    ref_seq, genes = load_pao1_genes(args.pao1_fasta, args.pao1_gff)
    print(f"Loaded Pa_PAO1 ({len(ref_seq)} bp) and {len(genes)} canonical chromosomal loci", flush=True)

    # Load ARDaP curated SNP/indel DB -> (gene, short_aa_change) -> set(drugs)
    con = sqlite3.connect(str(args.ardap_db))
    ardap_vars = defaultdict(set)
    for gname, v1, v2, ab_str in con.execute("SELECT Gene_name, Variant_annotation, Alternate_variant_annotation, Antibiotic_affected FROM Variants_SNP_indel").fetchall():
        if not ab_str or ab_str == "None":
            continue
        ds = set()
        for tok in ab_str.replace(";", ",").split(","):
            tok = tok.strip()
            if tok.endswith(("r", "i")) and tok[:-1].upper() in ARDAP_AB_TO_DRUG:
                ds.add(ARDAP_AB_TO_DRUG[tok[:-1].upper()])
        if ds:
            for v in (v1, v2):
                if v:
                    ardap_vars[(gname, v.strip())].update(ds)
    con.close()
    print(f"Loaded ARDaP curated variant links: {len(ardap_vars)} (gene, variant) pairs", flush=True)

    # Load BV-BRC lab-method labels
    raw_rows = json.loads(args.amr_json.read_text())
    labels = defaultdict(dict)
    for r in raw_rows:
        gid = (r.get("genome_id") or "").strip()
        ab = (r.get("antibiotic") or "").strip().lower()
        ph = (r.get("resistant_phenotype") or "").strip()
        if ab in PA_DRUGS and ph in ("Resistant", "Susceptible"):
            labels[gid][ab] = "R" if ph == "Resistant" else "S"

    # Find all genomes that completed AMRFinderPlus + PAF
    gids = sorted(
        p.stem for p in (args.pa_dir / "amrfinder").glob("*.tsv")
        if p.stem in labels and (args.pa_dir / "pao1_paf" / f"{p.stem}.paf.gz").exists()
    )
    print(f"Packing {len(gids)} QC-passed P. aeruginosa genomes with AMRFinderPlus + RGI + ResFinder + PAO1-PAF...", flush=True)

    # Mash lineage clustering (tau = 0.005)
    parent = {g: g for g in gids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    gset = set(gids)
    if args.mash_pw.exists():
        with args.mash_pw.open() as f:
            for ln in f:
                p = ln.strip().split("\t")
                if len(p) < 3:
                    continue
                a = Path(p[0]).stem
                b = Path(p[1]).stem
                d = float(p[2])
                if a in gset and b in gset and d <= 0.005:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
    clusters = {g: find(g) for g in gids}
    by_cl = defaultdict(list)
    for g in gids:
        by_cl[clusters[g]].append(g)
    fold_sizes = [0] * 5
    fold_of = {}
    for cid, mems in sorted(by_cl.items(), key=lambda kv: -len(kv[1])):
        fi = min(range(5), key=lambda k: fold_sizes[k])
        fold_sizes[fi] += len(mems)
        for g in mems:
            fold_of[g] = fi

    sample_events = {}
    amrf_subclasses = {}
    caller_calls = {"amrfinder_4_2_7_raw": {}, "card_rgi_raw": {}, "card_rgi_filtered": {}, "resfinder_90": {}, "ardap_rules": {}}
    var_freq = defaultdict(int)

    for idx, g in enumerate(gids):
        a_evs, a_drugs = parse_amrfinder_tsv(args.pa_dir / "amrfinder" / f"{g}.tsv")
        for e in a_evs:
            if e.get("subclass"):
                amrf_subclasses[e["feature"]] = e["subclass"]
        p_evs = parse_pao1_paf_variants(
            args.pa_dir / "pao1_paf" / f"{g}.paf.gz",
            genes,
            assembly_fasta=args.pa_dir / "assemblies" / f"{g}.fna",
        )
        rgi_raw, rgi_filt = parse_rgi_txt(args.pa_dir / "rgi" / f"{g}.txt")
        res_d = parse_resfinder_tsv(args.pa_dir / "resfinder" / f"{g}.tsv")

        # ARDaP rule call = AMRFinder acquired + ARDaP chromosomal LoF & curated SNP/indel hits!
        ardap_d = set(a_drugs)
        for e in p_evs:
            f_tok = e["feature"]
            if f_tok.startswith("PAO1_LOF:"):
                gn = f_tok.split(":", 1)[1]
                for d_k, w_v in PAO1_CHROM_LOCI.get(gn, ("", [], "", [], {}))[4].items():
                    if w_v >= 0.6:
                        ardap_d.add(d_k)
            elif f_tok.startswith("PAO1_VAR:"):
                gn, chg = f_tok.split(":", 1)[1].split("|", 1)
                ardap_d.update(ardap_vars.get((gn, chg), set()))
            var_freq[f_tok] += 1

        all_ev = [{k: v for k, v in e.items() if k != "subclass"} for e in a_evs] + p_evs
        sample_events[g] = all_ev
        caller_calls["amrfinder_4_2_7_raw"][g] = sorted(a_drugs)
        caller_calls["card_rgi_raw"][g] = sorted(rgi_raw)
        caller_calls["card_rgi_filtered"][g] = sorted(rgi_filt)
        caller_calls["resfinder_90"][g] = sorted(res_d)
        caller_calls["ardap_rules"][g] = sorted(ardap_d)
        if (idx + 1) % 250 == 0:
            print(f"  packed {idx + 1}/{len(gids)} PA genomes ({time.monotonic() - t0:.1f}s)...", flush=True)

    # Filter ultra-rare uncurated PAO1_VAR singletons (keep freq >= 3 OR in ARDaP DB; always keep PAO1_LOF & AMRF!)
    kept_pao1_vars = {}
    for tok, cnt in var_freq.items():
        if not tok.startswith("PAO1_VAR:"):
            continue
        gn, chg = tok.split(":", 1)[1].split("|", 1)
        ad = sorted(ardap_vars.get((gn, chg), set()))
        if cnt >= 3 or ad:
            kept_pao1_vars[tok] = ad

    for g in gids:
        sample_events[g] = [
            e for e in sample_events[g]
            if not e["feature"].startswith("PAO1_VAR:") or e["feature"] in kept_pao1_vars
        ]

    pack = {
        "schema": "nelly-pa-v8-pack-v1",
        "drug_order": DRUG_ORDER,
        "n_genomes": len(gids),
        "n_clusters": len(by_cl),
        "gids": gids,
        "clusters": clusters,
        "fold_of": fold_of,
        "labels": {g: labels[g] for g in gids},
        "sample_events": sample_events,
        "amrf_subclasses": amrf_subclasses,
        "pao1_var_ardap_drugs": kept_pao1_vars,
        "caller_calls": caller_calls,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as f:
        json.dump(pack, f)
    print(f"DONE PA PACK in {time.monotonic() - t0:.1f}s -> {args.output} ({len(gids)} genomes, {len(by_cl)} Mash clusters)", flush=True)


def build_pa_kg_v8(pack: dict, out_path: Path):
    nodes, edges, ekeys = {}, [], set()
    def add_node(nid, kind, label, source, category=None, **extra):
        if nid not in nodes:
            n = {"id": nid, "kind": kind, "label": label, "source": source}
            if category: n["category"] = category
            n.update(extra)
            nodes[nid] = n
    def add_edge(s, r, o, source, taxon=None, **extra):
        k = (s, r, o, taxon)
        if k in ekeys: return
        ekeys.add(k)
        e = {"subject": s, "relation": r, "object": o, "source": source}
        if taxon: e["taxon"] = taxon
        e.update(extra)
        edges.append(e)

    drug_iris = {}
    for d in DRUG_ORDER:
        aro_s, lbl, cls_iri, targs, go_id = PA_DRUGS[d]
        diri = OBO + aro_s
        drug_iris[d] = diri
        add_node(cls_iri, "term", cls_iri.split(":")[1], "pa_drug_class", category="drug_class")
        add_node(diri, "term", lbl, "aro.owl", category="drug", drug_name=d)
        add_edge(diri, "is_a", cls_iri, "pa_drug_class")
        for t in targs:
            add_node(t, "term", t.split(":")[1], "pa_moa", category="antibiotic_target")
            add_edge(diri, "inhibits_target", t, "pa_moa")
        go_iri = OBO + go_id.replace(":", "_")
        add_node(go_iri, "term", go_id, "go-basic.obo", category="go_term")
        add_edge(diri, "inhibits_process", go_iri, "go-basic.obo")

    # Operon/efflux targets in KG
    efflux_drug_map = {
        "MexAB_OprM": ["meropenem", "ceftazidime", "cefepime", "aztreonam", "ciprofloxacin", "levofloxacin", "piperacillin/tazobactam"],
        "MexXY_OprM": ["amikacin", "tobramycin", "gentamicin", "cefepime"],
        "MexCD_OprJ": ["ciprofloxacin", "levofloxacin", "cefepime"],
        "MexEF_OprN": ["ciprofloxacin", "levofloxacin", "imipenem"],
        "ampC": ["ceftazidime", "cefepime", "piperacillin/tazobactam", "ceftolozane/tazobactam", "aztreonam"],
    }
    for op, dlist in efflux_drug_map.items():
        oiri = f"PAOPERON:{op}"
        add_node(oiri, "term", op, "pa_operon", category="determinant_class")
        for d in dlist:
            add_edge(oiri, "confers_resistance_to", drug_iris[d], "pa_operon")

    sub_map = {
        "CARBAPENEM": ["meropenem", "imipenem"], "MEROPENEM": ["meropenem"], "IMIPENEM": ["imipenem"],
        "CEPHALOSPORIN": ["ceftazidime", "cefepime"], "CEFTAZIDIME": ["ceftazidime"], "CEFEPIME": ["cefepime"],
        "AZTREONAM": ["aztreonam"], "BETA-LACTAM": ["ceftazidime", "cefepime", "piperacillin/tazobactam"],
        "QUINOLONE": ["ciprofloxacin", "levofloxacin"], "FLUOROQUINOLONE": ["ciprofloxacin", "levofloxacin"],
        "AMIKACIN": ["amikacin"], "TOBRAMYCIN": ["tobramycin"], "GENTAMICIN": ["gentamicin"],
        "AMINOGLYCOSIDE": ["amikacin", "tobramycin", "gentamicin"],
    }
    amrf_sub = pack["amrf_subclasses"]
    ardap_dmap = pack["pao1_var_ardap_drugs"]
    all_feats = sorted({e["feature"] for evs in pack["sample_events"].values() for e in evs})

    for feat in all_feats:
        fid = f"{PA_TAXON}|{feat}"
        if feat.startswith("PAO1_LOF:") or feat.startswith("PAO1_VAR:"):
            is_lof = feat.startswith("PAO1_LOF:")
            gn = feat.split(":", 1)[1].split("|", 1)[0]
            det_iri = f"PALOCUS:{gn}"
            add_node(det_iri, "term", gn, "PAO1_locus", category="determinant_class")
            add_node(fid, "feature", feat, "PAO1_chromosomal", taxon=PA_TAXON, feature=feat, feature_subtype="POINT_DISRUPT" if is_lof else "POINT")
            add_edge(fid, "mapped_to_determinant", det_iri, "PAO1_locus", taxon=PA_TAXON)
            if gn in PAO1_CHROM_LOCI:
                _, targs, mech, regs, lof_w = PAO1_CHROM_LOCI[gn]
                add_node(mech, "term", mech.split(":")[1], "pa_mech", category="resistance_mechanism")
                add_edge(fid, "participates_in_mechanism", mech, "pa_mech", taxon=PA_TAXON)
                add_edge(det_iri, "participates_in_mechanism", mech, "pa_mech")
                for t in targs:
                    add_node(t, "term", t.split(":")[1], "pa_moa", category="antibiotic_target")
                    add_edge(fid, "acts_on_target", t, "pa_mech", taxon=PA_TAXON)
                    add_edge(det_iri, "acts_on_target", t, "pa_mech")
                for reg_op in regs:
                    add_edge(fid, "regulates", f"PAOPERON:{reg_op}", "pa_operon", taxon=PA_TAXON)
                    add_edge(det_iri, "regulates", f"PAOPERON:{reg_op}", "pa_operon")
                if is_lof:
                    for d, w in lof_w.items():
                        add_edge(fid, "curated_confers_resistance_to", drug_iris[d], "PA_mechanistic_LoF", taxon=PA_TAXON, weight=float(w))
                        add_edge(fid, "confers_resistance_to", drug_iris[d], "PA_mechanistic_LoF", taxon=PA_TAXON)
            if not is_lof:
                for d in ardap_dmap.get(feat, []):
                    if d in drug_iris:
                        add_edge(fid, "curated_confers_resistance_to", drug_iris[d], "ARDaP_PAO1_DB", taxon=PA_TAXON, weight=1.0)
                        add_edge(fid, "confers_resistance_to", drug_iris[d], "ARDaP_PAO1_DB", taxon=PA_TAXON)
        else:
            sym = feat.split(":", 1)[1]
            det_iri = f"PAAMRF:{sym.split('_')[0]}"
            add_node(det_iri, "term", sym.split("_")[0], "AMRFinderPlus", category="determinant_class")
            add_node(fid, "feature", feat, "AMRFinderPlus", taxon=PA_TAXON, feature=feat, feature_subtype="AMR")
            add_edge(fid, "mapped_to_determinant", det_iri, "AMRFinderPlus", taxon=PA_TAXON)
            sub_s = amrf_sub.get(feat, "")
            is_intrinsic = sym.lower().startswith(("blapdc", "blaoxa-50", "blaoxa-395", "blaoxa-396", "blaoxa-485", "blaoxa-486", "blaoxa-488", "blaoxa-494", "blaoxa-846", "blaoxa-847", "blaoxa-905", "aph(3')-iib", "fosa", "catb7", "crpp")) and "_" not in sym
            if not is_intrinsic:
                for tok in sub_s.split("/"):
                    for d in sub_map.get(tok.strip(), []):
                        add_edge(fid, "curated_confers_resistance_to", drug_iris[d], "AMRFinderPlus_PA", taxon=PA_TAXON, weight=1.0)
                        add_edge(fid, "confers_resistance_to", drug_iris[d], "AMRFinderPlus_PA", taxon=PA_TAXON)
                        add_edge(det_iri, "confers_resistance_to", drug_iris[d], "AMRFinderPlus_PA")
                        add_edge(fid, "participates_in_mechanism", "PAMECH:acquired_arg", "AMRFinderPlus_PA", taxon=PA_TAXON)
                add_node("PAMECH:acquired_arg", "term", "acquired_arg", "pa_mech", category="resistance_mechanism")

    kg = {
        "schema": SCHEMA_V8, "version": "mechanistic-pa-kg-v8",
        "provenance": {"taxon": PA_TAXON, "n_drugs": len(drug_iris), "n_features": len(all_feats), "n_nodes": len(nodes), "n_edges": len(edges), "phenotypes_used": False},
        "nodes": [nodes[k] for k in sorted(nodes)], "edges": edges,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(kg, sort_keys=True))
    return kg, drug_iris


def _set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def _train_pa_fold(prior, tr_s, va_s, lr, epochs, seed, device, select_best_epoch: bool = False):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from .model import MechanisticPairedModel, batch_to_device, encode_samples

    _set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    va_b = batch_to_device(encode_samples(va_s, prior, raw_vocab), device)
    rng = random.Random(seed)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_s)))
        rng.shuffle(order)
        for st in range(0, len(tr_s), 64):
            b = batch_to_device(encode_samples([tr_s[i] for i in order[st:st + 64]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = model(b["raw_ids"], b["subtype_ids"], b["qual_feats"], b["event_sample"], b["event_slot"], b["valid_mask"], b["chan_bags"], b["event_phi"])
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d]) for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
            if losses:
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


def _worker_pa_arm(args_tuple):
    import numpy as np
    import torch
    mode, slim_path, priors_path, out_dir_str, gpu_idx = args_tuple
    torch.set_num_threads(2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()
    pack = json.loads(Path(slim_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][mode]
    gids, fold_of, sevs, slbls, drugs = pack["gids"], pack["fold_of"], pack["sample_events"], pack["sample_labels"], pack["drug_order"]
    oof_logits = {g: np.zeros(len(drugs), dtype=np.float64) for g in gids}
    for outer in range(5):
        te = [g for g in gids if fold_of[g] == outer]
        dev = [g for g in gids if fold_of[g] != outer]
        in_val = [g for g in dev if fold_of[g] == (outer + 1) % 5]
        in_tr = [g for g in dev if fold_of[g] != (outer + 1) % 5]
        best_lr, best_ep, best_ib = 0.004, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _ = _train_pa_fold(
                prior,
                [{"events": sevs[g], "labels": slbls[g]} for g in in_tr],
                [{"events": sevs[g], "labels": slbls[g]} for g in in_val],
                lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True,
            )
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        tr_s = [{"events": sevs[g], "labels": slbls[g]} for g in dev]
        te_s = [{"events": sevs[g]} for g in te]  # ZERO outer test labels!
        acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, vl = _train_pa_fold(prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            acc += vl.astype(np.float64)
        acc /= 3.0
        for i, g in enumerate(te):
            oof_logits[g] = acc[i]
    probs = {d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[g][di])))))) for g in gids} for di, d in enumerate(drugs)}
    (Path(out_dir_str) / f"oof_{mode}.json").write_text(json.dumps({"mode": mode, "probs": probs}))
    print(f"[PA] {mode:25s} done in {time.monotonic() - t0:.1f}s", flush=True)


def cmd_benchmark(args):
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import torch
    from .kg_prior import MODES, compile_kg_prior

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.pack_gz, "rt") as f:
        pack = json.load(f)
    gids = pack["gids"]
    drugs = pack["drug_order"]
    print(f"P. aeruginosa loaded: {len(gids)} genomes, {pack['n_clusters']} Mash clusters, {len(drugs)} drugs", flush=True)

    kg_path = args.out_dir / "mechanistic-pa-kg-v8.json"
    kg, drug_iris_map = build_pa_kg_v8(pack, kg_path)
    drug_iris = [drug_iris_map[d] for d in drugs]
    print("Built PA KG v8:", json.dumps(kg["provenance"]), flush=True)

    sample_labels = {g: {drug_iris_map[d]: v for d, v in pack["labels"][g].items() if d in drug_iris_map} for g in gids}
    slim_path = args.out_dir / "pa_slim_pack.json"
    slim_path.write_text(json.dumps({"gids": gids, "fold_of": pack["fold_of"], "drug_order": drugs, "sample_events": pack["sample_events"], "sample_labels": sample_labels}))
    priors_path = args.out_dir / "pa_priors.pt"
    priors = {m: compile_kg_prior(kg, drug_iris, mode=m, taxon=PA_TAXON, shuffle_seed=0) for m in MODES}
    torch.save({"priors": priors}, priors_path)

    gpu_csv = args.out_dir / "gpu-utilization.csv"
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv", "-l", "1"], stdout=gpu_csv.open("w"), stderr=subprocess.DEVNULL)
    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(8, len(MODES))) as pool:
            pool.map(_worker_pa_arm, [(m, str(slim_path), str(priors_path), str(args.out_dir), idx) for idx, m in enumerate(MODES)])
    finally:
        mon.terminate()
        mon.wait(timeout=5)

    all_preds = {f"v8_{m}": json.loads((args.out_dir / f"oof_{m}.json").read_text())["probs"] for m in MODES}
    for cname, gmap in pack["caller_calls"].items():
        all_preds[cname] = {d: {g: (1.0 if d in gmap.get(g, []) else 0.0) for g in gids} for d in drugs}

    # Tabular ML baselines (L2-LR, RF, HistGBT) on exact same feature matrix
    for bname in ("baseline_l2_logistic", "baseline_rf", "baseline_hist_gbt"):
        all_preds[bname] = {d: {} for d in drugs}
    all_ev = sorted({e["feature"] for evs in pack["sample_events"].values() for e in evs})
    ev_idx = {e: i for i, e in enumerate(all_ev)}
    X_all = np.zeros((len(gids), max(1, len(all_ev))), dtype=np.float32)
    g_to_i = {g: i for i, g in enumerate(gids)}
    for i, g in enumerate(gids):
        for e in pack["sample_events"][g]:
            X_all[i, ev_idx[e["feature"]]] = 1.0
    for d in drugs:
        for outer in range(5):
            tr_i = [g_to_i[g] for g in gids if pack["fold_of"][g] != outer and d in pack["labels"][g]]
            te_i = [g_to_i[g] for g in gids if pack["fold_of"][g] == outer and d in pack["labels"][g]]
            if not tr_i or not te_i:
                continue
            ytr = np.array([1 if pack["labels"][gids[i]][d] == "R" else 0 for i in tr_i])
            if len(np.unique(ytr)) < 2:
                continue
            lr_c = LogisticRegression(C=0.5, max_iter=500).fit(X_all[tr_i], ytr)
            rf_c = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4).fit(X_all[tr_i], ytr)
            gb_c = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42).fit(X_all[tr_i], ytr)
            for bname, clf in [("baseline_l2_logistic", lr_c), ("baseline_rf", rf_c), ("baseline_hist_gbt", gb_c)]:
                pr = clf.predict_proba(X_all[te_i])[:, 1]
                for idx_g, p in zip(te_i, pr):
                    all_preds[bname][d][gids[idx_g]] = float(p)

    # 1,000-rep Mash lineage-cluster bootstrap
    clusters = pack["clusters"]
    cl_list = sorted(set(clusters.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)
    results, cl_aggs = {}, {}
    for m, pmap in all_preds.items():
        brs, aucs, f1s, senss, specs, baccs, pd_out = [], [], [], [], [], [], {}
        cl_aggs[m] = {}
        for d in drugs:
            gd = [g for g in gids if d in pack["labels"][g] and g in pmap.get(d, {})]
            if not gd: continue
            y = np.array([1.0 if pack["labels"][g][d] == "R" else 0.0 for g in gd])
            p = np.array([pmap[d][g] for g in gd])
            br = float(np.mean((p - y) ** 2))
            yh = (p >= 0.5).astype(np.float64)
            tp = int(((yh == 1) & (y == 1)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
            fp = int(((yh == 1) & (y == 0)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            bacc = 0.5 * (sens + spec)
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
            pd_out[d] = {"n": len(gd), "n_r": tp + fn, "brier": round(br, 5), "auroc": round(auc, 5), "f1": round(f1, 5), "bacc": round(bacc, 5), "sens": round(sens, 5), "spec": round(spec, 5)}
            brs.append(br); aucs.append(auc); f1s.append(f1); senss.append(sens); specs.append(spec); baccs.append(bacc)
            cn, cse = np.zeros(n_cl), np.zeros(n_cl)
            for g, yv, pv in zip(gd, y, p):
                ci = cl_idx[clusters[g]]; cn[ci] += 1.0; cse[ci] += (pv - yv) ** 2
            cl_aggs[m][d] = (cn, cse)
        results[m] = {"macro_brier": round(float(np.mean(brs)), 5), "macro_auroc": round(float(np.mean(aucs)), 5), "macro_f1": round(float(np.mean(f1s)), 5), "macro_bacc": round(float(np.mean(baccs)), 5), "macro_sens": round(float(np.mean(senss)), 5), "macro_spec": round(float(np.mean(specs)), 5), "per_drug": pd_out}

    def bm(m):
        acc = np.zeros(1000)
        for d, (cn, cse) in cl_aggs[m].items():
            acc += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
        return acc / max(len(cl_aggs[m]), 1)
    ref_d = bm("v8_mechanistic_full")
    for m in results:
        dist = bm(m)
        results[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
        if m != "v8_mechanistic_full":
            results[m]["p_ref_better"] = round(float(np.mean((ref_d - dist) >= 0.0)), 4)

    rep = {"schema": "nelly-cross-kingdom-pa-benchmark-v1", "n_genomes": len(gids), "n_clusters": n_cl, "n_drugs": len(drugs), "elapsed_seconds": round(time.monotonic() - t0, 1), "models": results}
    (args.out_dir / "pa-benchmark-results.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print("\n=== P. AERUGINOSA 13-DRUG LINEAGE-HELD-OUT 5-FOLD LEADERBOARD ===", flush=True)
    for m, mv in sorted(results.items(), key=lambda kv: kv[1]["macro_brier"]):
        print(f"  {m:28s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} bACC={mv['macro_bacc']:.4f} Sens={mv['macro_sens']:.3f} Spec={mv['macro_spec']:.3f} p={mv.get('p_ref_better', '-')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pack")
    p1.add_argument("--pa-dir", type=Path, required=True)
    p1.add_argument("--amr-json", type=Path, required=True)
    p1.add_argument("--pao1-fasta", type=Path, required=True)
    p1.add_argument("--pao1-gff", type=Path, required=True)
    p1.add_argument("--ardap-db", type=Path, required=True)
    p1.add_argument("--mash-pw", type=Path, required=True)
    p1.add_argument("--output", type=Path, required=True)
    p2 = sub.add_parser("benchmark")
    p2.add_argument("--pack-gz", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "pack":
        cmd_pack(args)
    else:
        cmd_benchmark(args)


if __name__ == "__main__":
    main()

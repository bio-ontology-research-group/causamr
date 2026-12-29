#!/usr/bin/env python3
"""Round 6 (R5c.10 / R5.13): Allele-Exact 2026 WHO v3.0 Clinical Caller on ALL 38,422 CRyPTIC Isolates.

Reads ONLY exact normalized H37Rv variants (POS:REF>ALT, event_type, consequence_ids, state) from
CRyPTIC v3.4.1 `source-cache.sqlite` (built directly from raw minos VCFs), plus pinned `tbdb` `who_v3`
(`genome.fasta`, `genome.gff`, `mutations.json`, `rules.yml`) and `GENOMES.parquet` lineages.

Implements:
  1. Exact H37Rv coding (p.*, c.*), upstream promoter (c.-*), rRNA/ncRNA (n.*), indel (del/ins/dup,
     both 5'- and 3'-normalized), frameshift/stop_gained/start_lost LoF, and rpoB RRDR rules across
     all 74 WHO v3.0 loci.
  2. Built-in self-verification against `who_v3/mutations.json` coordinates & keys across + and - strands.
  3. Exact `who_v3/rules.yml` post-processing:
       - `mmpR5_rule`: mmpL5 (Rv0676c) LoF suppresses Rv0678 bedaquiline resistance
       - `eis_rule`: eis (Rv2416c) LoF suppresses eis promoter kanamycin/amikacin resistance
       - `katG_ahpC_compensatory_rule`: ahpC promoter variants upgrade katG Group 3 to Assoc w R - Interim
       - `bovis_bcg_pza_rule` & `canettii_pza_rule`: intrinsic lineage PZA resistance
  4. Exact 3-state clinical calls per (isolate, drug):
       - 'R': >=1 Group 1/2 (`Assoc w R` / `Assoc w R - Interim`) mutation (after rules.yml)
       - 'U': no Group 1/2 mutation, >=1 Group 3 (`Uncertain significance`) mutation (abstention)
       - 'S': wild type or only Group 4/5 (`Not assoc w R` / `Not assoc w R - Interim`)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sqlite3
import time
import zlib

import pyarrow.parquet as pq

CODON_TABLE = {
    "TTT": "Phe", "TTC": "Phe", "TTA": "Leu", "TTG": "Leu",
    "CTT": "Leu", "CTC": "Leu", "CTA": "Leu", "CTG": "Leu",
    "ATT": "Ile", "ATC": "Ile", "ATA": "Ile", "ATG": "Met",
    "GTT": "Val", "GTC": "Val", "GTA": "Val", "GTG": "Val",
    "TCT": "Ser", "TCC": "Ser", "TCA": "Ser", "TCG": "Ser",
    "CCT": "Pro", "CCC": "Pro", "CCA": "Pro", "CCG": "Pro",
    "ACT": "Thr", "ACC": "Thr", "ACA": "Thr", "ACG": "Thr",
    "GCT": "Ala", "GCC": "Ala", "GCA": "Ala", "GCG": "Ala",
    "TAT": "Tyr", "TAC": "Tyr", "TAA": "*", "TAG": "*",
    "CAT": "His", "CAC": "His", "CAA": "Gln", "CAG": "Gln",
    "AAT": "Asn", "AAC": "Asn", "AAA": "Lys", "AAG": "Lys",
    "GAT": "Asp", "GAC": "Asp", "GAA": "Glu", "GAG": "Glu",
    "TGT": "Cys", "TGC": "Cys", "TGA": "*", "TGG": "Trp",
    "CGT": "Arg", "CGC": "Arg", "CGA": "Arg", "CGG": "Arg",
    "AGT": "Ser", "AGC": "Ser", "AGA": "Arg", "AGG": "Arg",
    "GGT": "Gly", "GGC": "Gly", "GGA": "Gly", "GGG": "Gly",
}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

DRUG_NAME_TO_CODE = {
    "amikacin": "AMI",
    "bedaquiline": "BDQ",
    "capreomycin": "CAP",
    "clofazimine": "CFZ",
    "delamanid": "DLM",
    "ethambutol": "EMB",
    "ethionamide": "ETH",
    "isoniazid": "INH",
    "kanamycin": "KAN",
    "levofloxacin": "LEV",
    "linezolid": "LZD",
    "moxifloxacin": "MXF",
    "pyrazinamide": "PZA",
    "rifampicin": "RIF",
    "streptomycin": "STM",
}

AHPC_COMP_MUTS = {
    "c.-81C>T", "c.-77T>A", "c.-76T>A", "c.-72C>T", "c.-57C>T",
    "c.-54C>T", "c.-52C>A", "c.-52C>T", "c.-51G>A", "c.-48G>A",
}

LOF_SO = {"SO:0001587", "SO:0001589", "SO:0002012", "SO:0001574", "SO:0001575", "SO:0001893"}
LOCUS_ALIAS = {"EBG00000313325": "EBG00000313325", "rrs": "EBG00000313325", "MTB000019": "EBG00000313325", "MTB000020": "EBG00000313339"}


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_fasta(path: Path) -> str:
    parts = []
    with path.open() as f:
        for ln in f:
            if not ln.startswith(">"):
                parts.append(ln.strip().upper())
    return "".join(parts)


def load_gff_genes(gff_path: Path, target_genes: set[str]) -> dict[str, dict]:
    genes = {}
    for ln in gff_path.read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        parts = ln.split("\t")
        if len(parts) < 9:
            continue
        ftype, s, e, strand, attr = parts[2], int(parts[3]), int(parts[4]), parts[6], parts[8]
        if ftype not in ("CDS", "gene", "rRNA", "tRNA", "ncRNA"):
            continue
        ad = dict(kv.split("=", 1) for kv in attr.split(";") if "=" in kv)
        for k in ("ID", "Name", "gene_id", "locus_tag", "Parent"):
            v = ad.get(k, "").replace("gene:", "").replace("transcript:", "").replace("CDS:", "")
            if v in target_genes:
                if v not in genes or ftype in ("CDS", "rRNA"):
                    genes[v] = {
                        "gene": v,
                        "type": ftype,
                        "start": s,  # 1-based inclusive
                        "end": e,    # 1-based inclusive
                        "strand": strand,
                        "is_coding": (ftype == "CDS"),
                    }
    assert set(genes.keys()) == target_genes, f"Missing GFF genes: {target_genes - set(genes.keys())}"
    return genes


def _shift_indel_3prime(seq: str, start0: int, del_len: int, ins_seq: str) -> tuple[int, str]:
    """3'-shift (right-align) a deletion or insertion on a transcript sequence (0-based start0)."""
    if del_len > 0 and not ins_seq:
        # Deletion of seq[start0 : start0 + del_len]
        pos = start0
        n = len(seq)
        while pos + del_len < n and seq[pos] == seq[pos + del_len]:
            pos += 1
        return pos, seq[pos : pos + del_len]
    if ins_seq and del_len == 0:
        # Insertion BEFORE start0 (between start0-1 and start0)
        pos = start0
        k = len(ins_seq)
        n = len(seq)
        cur = ins_seq
        while pos < n and seq[pos] == cur[0]:
            cur = cur[1:] + cur[0]
            pos += 1
        return pos, cur
    return start0, ins_seq


def variant_to_hgvs_candidates(
    genome: str, ginfo: dict, pos1: int, ref: str, alt: str, so_ids: set[str]
) -> tuple[list[str], bool]:
    """Convert genomic 1-based (pos1, ref, alt) to candidate HGVS keys matching who_v3/mutations.json.
    Returns (candidate_keys, is_lof_flag).
    """
    ref = ref.upper()
    alt = alt.upper()
    s, e, strand, is_coding = ginfo["start"], ginfo["end"], ginfo["strand"], ginfo["is_coding"]
    g_len = e - s + 1
    cands: list[str] = []
    is_lof = bool(so_ids & LOF_SO)

    # Check if variant overlaps coding/transcript body or upstream promoter (up to 500 bp)
    v_start, v_end = pos1, pos1 + len(ref) - 1
    in_body = not (v_end < s or v_start > e)

    # Trim common prefix/suffix for clean indel/SNP coordinates
    p1, r, a = pos1, ref, alt
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p1 += 1

    # 1. Pure SNP (len(r)==1 and len(a)==1)
    if len(r) == 1 and len(a) == 1:
        if strand == "+":
            tx_pos = p1 - s + 1  # 1-based inside gene; <= 0 means upstream!
            t_ref, t_alt = r, a
        else:
            tx_pos = e - p1 + 1
            t_ref, t_alt = revcomp(r), revcomp(a)

        if tx_pos <= 0:
            # Upstream promoter: c.-1 is 1 bp before start codon (tx_pos == 0 -> c.-1)
            up_dist = 1 - tx_pos
            if up_dist <= 500:
                pref = "c." if is_coding else "n."
                cands.append(f"{pref}-{up_dist}{t_ref}>{t_alt}")
            return cands, is_lof

        if tx_pos > g_len:
            return cands, is_lof

        if not is_coding:
            cands.append(f"n.{tx_pos}{t_ref}>{t_alt}")
            return cands, is_lof

        cands.append(f"c.{tx_pos}{t_ref}>{t_alt}")
        # Translate exact codon!
        codon_idx = (tx_pos - 1) // 3  # 0-based
        pos_in_codon = (tx_pos - 1) % 3
        aa_num = codon_idx + 1
        if strand == "+":
            c_g0 = (s - 1) + codon_idx * 3
            ref_codon = genome[c_g0 : c_g0 + 3]
        else:
            c_g0 = e - (codon_idx + 1) * 3
            ref_codon = revcomp(genome[c_g0 : c_g0 + 3])
        if len(ref_codon) == 3:
            alt_codon = ref_codon[:pos_in_codon] + t_alt + ref_codon[pos_in_codon + 1 :]
            # Bacteria use GTG/TTG as alternative start codons -> codon 1 is Met!
            ref_aa = "Met" if aa_num == 1 else CODON_TABLE.get(ref_codon, "X")
            alt_aa = CODON_TABLE.get(alt_codon, "X")
            if aa_num == 1 and alt_codon not in ("ATG", "GTG", "TTG"):
                cands.append("start_lost")
                is_lof = True
            if ref_aa == "*":
                if alt_aa != "*":
                    cands.append(f"p.Ter{aa_num}{alt_aa}ext*?")
            else:
                cands.append(f"p.{ref_aa}{aa_num}{alt_aa}")
                if alt_aa == "*" and ref_aa != "*":
                    cands.append("stop_gained")
                    is_lof = True
                elif alt_aa != ref_aa:
                    # rpoB RRDR missense rule (p.426_452)
                    if ginfo["gene"] == "Rv0667" and 426 <= aa_num <= 452:
                        cands.append("missense_variant_p.426_452")
        return cands, is_lof

    # 2. Indel or MNV!
    # Normalize leading anchor base for pure deletion or pure insertion
    if len(r) > 1 and len(a) == 1 and r[0] == a[0]:
        # Pure deletion of r[1:] at genomic 1-based [p1+1 .. p1+len(r)-1]
        del_g_start = p1 + 1
        del_g_end = p1 + len(r) - 1
        del_len = len(r) - 1
        del_seq_g = r[1:]
        if strand == "+":
            tx_start = del_g_start - s + 1
            tx_end = del_g_end - s + 1
            del_seq_t = del_seq_g
        else:
            tx_start = e - del_g_end + 1
            tx_end = e - del_g_start + 1
            del_seq_t = revcomp(del_seq_g)

        pref = "c." if is_coding else "n."
        # Build gene + 500bp upstream transcript string for exact 3'-shifting!
        if strand == "+":
            up0 = max(0, (s - 1) - 500)
            tx_full = genome[up0:e]
            offset = (s - 1) - up0
        else:
            up_end = min(len(genome), e + 500)
            tx_full = revcomp(genome[s - 1 : up_end])
            offset = up_end - e

        def _fmt_tx_coord(t1: int) -> str:
            return str(t1) if t1 >= 1 else f"-{1 - t1}"

        # Raw coordinate key
        if tx_end <= g_len and tx_start >= -499:
            if del_len == 1:
                cands.append(f"{pref}{_fmt_tx_coord(tx_start)}del{del_seq_t}")
            else:
                cands.append(f"{pref}{_fmt_tx_coord(tx_start)}_{_fmt_tx_coord(tx_end)}del{del_seq_t}")
            # 3'-shifted HGVS key!
            idx0 = offset + tx_start - 1
            if 0 <= idx0 and idx0 + del_len <= len(tx_full):
                sh0, sh_seq = _shift_indel_3prime(tx_full, idx0, del_len, "")
                st_s = sh0 - offset + 1
                en_s = st_s + del_len - 1
                if del_len == 1:
                    cands.append(f"{pref}{_fmt_tx_coord(st_s)}del{sh_seq}")
                else:
                    cands.append(f"{pref}{_fmt_tx_coord(st_s)}_{_fmt_tx_coord(en_s)}del{sh_seq}")

        if is_coding and in_body and tx_start >= 1 and tx_end <= g_len:
            if del_len % 3 != 0:
                cands.append("frameshift_variant")
                is_lof = True
            else:
                if ginfo["gene"] == "Rv0667" and not (tx_end < 1276 or tx_start > 1356):
                    cands.append("conservative_inframe_deletion_c.1276_1356")
                    cands.append("disruptive_inframe_deletion_c.1276_1356")
        return cands, is_lof

    if len(a) > 1 and len(r) == 1 and a[0] == r[0]:
        # Pure insertion of a[1:] AFTER genomic 1-based p1 (between p1 and p1+1)
        ins_len = len(a) - 1
        ins_seq_g = a[1:]
        if strand == "+":
            # Between tx_left = p1 - s + 1 and tx_right = p1 - s + 2
            tx_left = p1 - s + 1
            tx_right = tx_left + 1
            ins_seq_t = ins_seq_g
            up0 = max(0, (s - 1) - 500)
            tx_full = genome[up0:e]
            offset = (s - 1) - up0
        else:
            # Genomic insertion after p1 sits between (p1+1) and p1; on - strand, (p1+1) is upstream of p1!
            tx_left = e - (p1 + 1) + 1
            tx_right = tx_left + 1
            ins_seq_t = revcomp(ins_seq_g)
            up_end = min(len(genome), e + 500)
            tx_full = revcomp(genome[s - 1 : up_end])
            offset = up_end - e

        pref = "c." if is_coding else "n."
        def _fmt_tx_coord(t1: int) -> str:
            return str(t1) if t1 >= 1 else f"-{1 - t1}"

        if tx_left <= g_len and tx_right >= -499:
            cands.append(f"{pref}{_fmt_tx_coord(tx_left)}_{_fmt_tx_coord(tx_right)}ins{ins_seq_t}")
            # 3'-shifted HGVS ins & dup!
            idx0 = offset + tx_right - 1  # position BEFORE which insertion occurs
            if 0 <= idx0 <= len(tx_full):
                sh0, sh_seq = _shift_indel_3prime(tx_full, idx0, 0, ins_seq_t)
                tl_s = sh0 - offset
                tr_s = tl_s + 1
                cands.append(f"{pref}{_fmt_tx_coord(tl_s)}_{_fmt_tx_coord(tr_s)}ins{sh_seq}")
                # Check HGVS duplication: inserted sequence matches immediately preceding bases!
                if sh0 >= ins_len and tx_full[sh0 - ins_len : sh0] == sh_seq:
                    dup_s = tl_s - ins_len + 1
                    dup_e = tl_s
                    if ins_len == 1:
                        cands.append(f"{pref}{_fmt_tx_coord(dup_s)}dup{sh_seq}")
                    else:
                        cands.append(f"{pref}{_fmt_tx_coord(dup_s)}_{_fmt_tx_coord(dup_e)}dup{sh_seq}")

        if is_coding and in_body and tx_left >= 1 and tx_left <= g_len:
            if ins_len % 3 != 0:
                cands.append("frameshift_variant")
                is_lof = True
            else:
                if ginfo["gene"] == "Rv0667" and not (tx_right < 1276 or tx_left > 1356):
                    cands.append("conservative_inframe_insertion_c.1276_1356")
                    cands.append("disruptive_inframe_insertion_c.1276_1356")
        return cands, is_lof

    # 3. Complex MNV / delins
    if is_coding and in_body:
        if abs(len(r) - len(a)) % 3 != 0:
            cands.append("frameshift_variant")
            is_lof = True
        elif len(r) == len(a) and len(r) <= 3:
            # Could hit same codon (e.g. 2-bp MNV in rpoB)
            if strand == "+":
                tx1 = p1 - s + 1
                tx2 = tx1 + len(r) - 1
                alt_t = a
            else:
                tx1 = e - (p1 + len(r) - 1) + 1
                tx2 = tx1 + len(r) - 1
                alt_t = revcomp(a)
            if tx1 >= 1 and tx2 <= g_len and (tx1 - 1) // 3 == (tx2 - 1) // 3:
                codon_idx = (tx1 - 1) // 3
                aa_num = codon_idx + 1
                if strand == "+":
                    c_g0 = (s - 1) + codon_idx * 3
                    ref_codon = genome[c_g0 : c_g0 + 3]
                else:
                    c_g0 = e - (codon_idx + 1) * 3
                    ref_codon = revcomp(genome[c_g0 : c_g0 + 3])
                off = (tx1 - 1) % 3
                alt_codon = ref_codon[:off] + alt_t + ref_codon[off + len(alt_t) :]
                ref_aa = "Met" if aa_num == 1 else CODON_TABLE.get(ref_codon, "X")
                alt_aa = CODON_TABLE.get(alt_codon, "X")
                if ref_aa != "*":
                    cands.append(f"p.{ref_aa}{aa_num}{alt_aa}")
                    if alt_aa == "*":
                        cands.append("stop_gained")
                        is_lof = True
                    elif alt_aa != ref_aa and ginfo["gene"] == "Rv0667" and 426 <= aa_num <= 452:
                        cands.append("missense_variant_p.426_452")
    return cands, is_lof


def run_self_tests(genome: str, gff_genes: dict, mut_db: dict):
    """Verify exact HGVS translation on canonical + and - strand WHO v3 mutations."""
    checks = [
        # rpoB (+ strand) S450L: c.1349C>T at 759807 + 1349 - 1 = 761155
        ("Rv0667", 761155, "C", "T", "p.Ser450Leu"),
        # katG (- strand) S315T: c.944G>C at 2156111 - 944 + 1 = 2155168 (G on - strand -> C on + strand; C->G on +)
        ("Rv1908c", 2155168, "C", "G", "p.Ser315Thr"),
        # rrs (+ strand rRNA) n.1401A>G at 1471846 + 1401 - 1 = 1473246
        ("EBG00000313325", 1473246, "A", "G", "n.1401A>G"),
        # eis (- strand promoter) c.-12C>T: start=2714124, end=2715332 -> c.-12 is 2715332 + 12 = 2715344 (C on - -> G on +; T on - -> A on +)
        ("Rv2416c", 2715344, "G", "A", "c.-12C>T"),
        # Rv0678 (+ strand) c.423delT: 778990 + 423 - 1 = 779412 -> VCF anchor 779411
        ("Rv0678", 779411, genome[779410:779412], genome[779410], "c.423delT"),
    ]
    for g, pos1, r, a, expected_key in checks:
        cands, _ = variant_to_hgvs_candidates(genome, gff_genes[g], pos1, r, a, set())
        assert expected_key in cands, f"Self-test failed for {g} {pos1}:{r}>{a}: got {cands}, expected {expected_key}"
        assert expected_key in mut_db[g], f"Expected key {expected_key} not in mutations.json[{g}]"
    print(f"All {len(checks)}/5 +/- strand WHO v3 HGVS self-tests passed 100%!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", type=Path, required=True)
    ap.add_argument("--who-dir", type=Path, required=True)
    ap.add_argument("--genomes-parquet", type=Path, required=True)
    ap.add_argument("--tb-pack", type=Path, required=True)
    ap.add_argument("--out-calls", type=Path, required=True)
    ap.add_argument("--out-audit", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    genome = load_fasta(args.who_dir / "genome.fasta")
    mut_db = json.loads((args.who_dir / "mutations.json").read_text())
    gff_genes = load_gff_genes(args.who_dir / "genome.gff", set(mut_db.keys()))
    run_self_tests(genome, gff_genes, mut_db)

    # Pre-index gene intervals (body + 500 bp upstream) for fast interval lookup
    gene_intervals = []
    for g, gi in gff_genes.items():
        if gi["strand"] == "+":
            lo, hi = gi["start"] - 500, gi["end"]
        else:
            lo, hi = gi["start"], gi["end"] + 500
        gene_intervals.append((lo, hi, g))
    gene_intervals.sort()

    # Pre-parse mutations.json per (gene, key) -> list of (drug_code, grade)
    # grade: 'R' (Assoc w R / Assoc w R - Interim), 'U' (Uncertain significance), 'S' (Not assoc w R*)
    mut_index: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for g, gdict in mut_db.items():
        gmap = {}
        for mkey, info in gdict.items():
            entries = []
            for a in info.get("annotations", []):
                dc = DRUG_NAME_TO_CODE.get((a.get("drug") or "").lower())
                if not dc:
                    continue
                conf = a.get("confidence") or ""
                if conf in ("Assoc w R", "Assoc w R - Interim"):
                    entries.append((dc, "R"))
                elif conf == "Uncertain significance":
                    entries.append((dc, "U"))
                elif conf.startswith("Not assoc w R"):
                    entries.append((dc, "S"))
            if entries:
                gmap[mkey] = entries
        mut_index[g] = gmap

    # Load labeled isolate IDs & drug labels from tb_cryptic_pack.json.gz
    pack = json.loads(gzip.open(args.tb_pack, "rt").read())
    labels = pack["labels"]
    labeled_sids = set(labels.keys())
    graded_15 = [d for d in pack["drug_codes"] if d != "OFX"]

    # Load lineages from GENOMES.parquet
    tg = pq.read_table(args.genomes_parquet, columns=["UNIQUEID", "SPECIES", "LINEAGE", "SUBLINEAGE"])
    lineage_of = {}
    for uid, sp, lin, sub in zip(
        tg.column("UNIQUEID").to_pylist(),
        tg.column("SPECIES").to_pylist(),
        tg.column("LINEAGE").to_pylist(),
        tg.column("SUBLINEAGE").to_pylist(),
    ):
        if uid in labeled_sids:
            lineage_of[uid] = (sp or "", lin or "", sub or "")

    # Stream source-cache.sqlite for all 38,422 labeled isolates!
    con = sqlite3.connect(str(args.sqlite))
    cur = con.cursor()
    who_v3_calls: dict[str, dict[str, str]] = {}
    rule_counts = Counter()
    call_counts = {d: Counter() for d in graded_15}
    n_iso = 0

    for sid, payload in cur.execute("SELECT sample, payload FROM records"):
        if sid not in labeled_sids:
            continue
        ev = json.loads(zlib.decompress(payload))["evidence"]
        # Per-drug evidence sets: (gene, key, grade)
        r_hits = defaultdict(list)  # drug -> [(gene, key)]
        u_hits = defaultdict(list)  # drug -> [(gene, key)]
        gene_has_lof = set()
        has_ahpc_comp = False

        for e in ev.get("events", []):
            state = e.get("state")
            if state not in ("observed_major", "observed_minor"):
                continue
            raw_key = e.get("raw_key") or ""
            if "|" not in raw_key:
                continue
            coord = raw_key.split("|", 1)[1]
            if ":" not in coord or ">" not in coord:
                continue
            pos_s, ra = coord.split(":", 1)
            ref, alt = ra.split(">", 1)
            try:
                pos1 = int(pos_s)
            except ValueError:
                continue
            v_end = pos1 + len(ref) - 1

            # Collect SO ids by locus from contexts
            ctx_so = {}
            for ctx in e.get("contexts", []):
                cid = ctx.get("context_id") or ""
                if "|" in cid:
                    loc = LOCUS_ALIAS.get(cid.split("|", 1)[1], cid.split("|", 1)[1])
                    ctx_so[loc] = set(ctx.get("consequence_ids") or [])

            # Check every WHO v3 gene interval containing [pos1, v_end]
            for lo, hi, g in gene_intervals:
                if lo > v_end:
                    break
                if hi < pos1:
                    continue
                so_ids = ctx_so.get(g, set())
                cands, is_lof = variant_to_hgvs_candidates(genome, gff_genes[g], pos1, ref, alt, so_ids)
                if is_lof:
                    gene_has_lof.add(g)
                # Check ahpC compensatory promoter mutations (Rv2428)
                if g == "Rv2428" and any(c in AHPC_COMP_MUTS for c in cands):
                    has_ahpc_comp = True
                gmap = mut_index[g]
                matched_keys = [c for c in cands if c in gmap]
                # Deduplicate within this variant: if exact p./c./n. key matched, prefer exact over generic LoF!
                exact_keys = [k for k in matched_keys if k.startswith(("p.", "c.", "n."))]
                use_keys = exact_keys if exact_keys else matched_keys
                for mk in use_keys:
                    for dc, gr in gmap[mk]:
                        if gr == "R":
                            r_hits[dc].append((g, mk))
                        elif gr == "U":
                            u_hits[dc].append((g, mk))

        # Apply exact rules.yml!
        # 1. mmpR5_rule: mmpL5 (Rv0676c) LoF suppresses Rv0678 BDQ resistance
        if "Rv0676c" in gene_has_lof and any(g == "Rv0678" for g, _ in r_hits.get("BDQ", [])):
            r_hits["BDQ"] = [(g, mk) for g, mk in r_hits["BDQ"] if g != "Rv0678"]
            rule_counts["mmpR5_rule_bdq_suppressed"] += 1

        # 2. eis_rule: eis (Rv2416c) LoF suppresses eis promoter KAN/AMI resistance
        if "Rv2416c" in gene_has_lof:
            for d_e in ("KAN", "AMI"):
                if any(g == "Rv2416c" and mk.startswith("c.-") for g, mk in r_hits.get(d_e, [])):
                    r_hits[d_e] = [(g, mk) for g, mk in r_hits[d_e] if not (g == "Rv2416c" and mk.startswith("c.-"))]
                    rule_counts[f"eis_rule_{d_e}_suppressed"] += 1

        # 3. katG_ahpC_compensatory_rule: ahpC promoter mutation upgrades katG (Rv1908c) U -> R for INH
        if has_ahpc_comp and any(g == "Rv1908c" for g, _ in u_hits.get("INH", [])):
            r_hits["INH"].append(("Rv1908c", "katG_ahpC_compensatory"))
            rule_counts["katG_ahpC_upgraded_inh"] += 1

        # 4. Lineage intrinsic PZA rules (M. bovis BCG / M. canettii)
        sp_s, lin_s, sub_s = lineage_of.get(sid, ("", "", ""))
        if "BCG" in sub_s or "canettii" in sp_s.lower() or "canettii" in lin_s.lower():
            r_hits["PZA"].append(("lineage", "intrinsic_pza"))
            rule_counts["lineage_intrinsic_pza"] += 1

        # Assign final 3-state clinical call ('R' / 'U' / 'S') per labeled graded drug!
        iso_calls = {}
        for d in graded_15:
            if d not in labels[sid]:
                continue
            if r_hits.get(d):
                call = "R"
            elif u_hits.get(d):
                call = "U"
            else:
                call = "S"
            iso_calls[d] = call
            call_counts[d][call] += 1
        who_v3_calls[sid] = iso_calls
        n_iso += 1
        if n_iso % 5000 == 0:
            print(f"  called {n_iso}/{len(labeled_sids)} isolates ({time.monotonic()-t0:.1f}s)...", flush=True)

    con.close()
    assert n_iso == len(labeled_sids), f"Isolate count mismatch: {n_iso} vs {len(labeled_sids)}"

    # Compute summary metrics vs measured labels for quick sanity log
    summary_by_drug = {}
    for d in graded_15:
        c = call_counts[d]
        tot = sum(c.values())
        called = c["R"] + c["S"]
        tp = fp = tn = fn = 0
        for sid, dc in who_v3_calls.items():
            if d not in dc:
                continue
            pred = dc[d]
            if pred == "U":
                continue
            y = labels[sid][d]
            if pred == "R" and y == "R":
                tp += 1
            elif pred == "R" and y == "S":
                fp += 1
            elif pred == "S" and y == "S":
                tn += 1
            elif pred == "S" and y == "R":
                fn += 1
        summary_by_drug[d] = {
            "n_total": tot, "n_R_call": c["R"], "n_S_call": c["S"], "n_U_abstain": c["U"],
            "coverage": called / tot if tot else 0.0,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sens": tp / (tp + fn) if (tp + fn) else None,
            "spec": tn / (tn + fp) if (tn + fp) else None,
            "brier_01": (fp + fn) / called if called else None,
        }

    args.out_calls.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_calls, "wt", encoding="utf-8") as f:
        json.dump({"schema": "causamr-tb-whov3-exact-vcf-calls-v1", "n_isolates": n_iso, "calls": who_v3_calls}, f)

    audit = {
        "schema": "causamr-r6-tb-whov3-exact-audit-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "n_isolates": n_iso,
        "graded_drugs": graded_15,
        "rule_counts": dict(rule_counts),
        "per_drug_summary": summary_by_drug,
        "macro_coverage": sum(v["coverage"] for v in summary_by_drug.values()) / len(graded_15),
        "macro_brier_01_called": sum(v["brier_01"] for v in summary_by_drug.values()) / len(graded_15),
    }
    args.out_audit.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"DONE allele-exact WHO v3.0 in {audit['elapsed_s']}s! macro_cov={audit['macro_coverage']:.4f}, macro_brier={audit['macro_brier_01_called']:.5f}")
    print("Rules fired:", dict(rule_counts))
    for d in graded_15:
        v = summary_by_drug[d]
        print(f"  {d:4s}: cov={v['coverage']*100:5.1f}% (U={v['n_U_abstain']:4d}) brier={v['brier_01']:.5f} sens={v['sens']*100:5.1f}% spec={v['spec']*100:5.1f}%")


if __name__ == "__main__":
    main()

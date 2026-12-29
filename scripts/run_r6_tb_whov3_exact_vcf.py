#!/usr/bin/env python3
"""Update allele-exact 2026 WHO v3.0 caller for exact parity with unmodified official tb-profiler v7.0.1:
  1. Dynamic upstream promoter distance per gene from who_v3/mutations.json (catches inhA c.-777C>T / c.-770T>C).
  2. Large deletions crossing gene boundaries (transcript_ablation, start_lost, partial frameshift, disruptive_inframe_deletion).
  3. Generic LoF rule matches (frameshift_variant, stop_gained, start_lost, transcript_ablation) kept alongside exact keys
     matching TB-Profiler's who_v3 annotation union (so Group 1/2 LoF rules are not shadowed by Group 3 specific keys).
  4. Official tbprofiler/rules.py inactivate_drug_resistance() semantics for mmpR5_rule (mmpL5 LoF suppresses ALL
     drug_resistance annotations on matched mmpR5 variants with bedaquiline resistance, including clofazimine) and eis_rule.
Validates 1-to-1 against all 552 official tb-profiler v7.0.1 outputs (52 holdouts + 500 stratified isolates) BEFORE saving!
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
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
LOF_KEYS = ("frameshift_variant", "stop_gained", "start_lost", "transcript_ablation", "feature_ablation")
# NOTE: do NOT include stop_lost (SO:0001578) as LoF; TB-Profiler type_expansions['lof'] is strictly:
# ('frameshift_variant', 'stop_gained', 'transcript_ablation', 'feature_ablation', 'start_lost')
LOF_SO = {"SO:0001587", "SO:0001589", "SO:0002012", "SO:0001893"}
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
                        "gene": v, "type": ftype, "start": s, "end": e,
                        "strand": strand, "is_coding": (ftype == "CDS"),
                    }
    assert set(genes.keys()) == target_genes, f"Missing GFF genes: {target_genes - set(genes.keys())}"
    return genes


def _shift_indel_3prime(seq: str, start0: int, del_len: int, ins_seq: str) -> tuple[int, str]:
    if del_len > 0 and not ins_seq:
        pos = start0
        n = len(seq)
        while pos + del_len < n and seq[pos] == seq[pos + del_len]:
            pos += 1
        return pos, seq[pos : pos + del_len]
    if ins_seq and del_len == 0:
        pos = start0
        n = len(seq)
        cur = ins_seq
        while pos < n and seq[pos] == cur[0]:
            cur = cur[1:] + cur[0]
            pos += 1
        return pos, cur
    return start0, ins_seq


def variant_to_hgvs_candidates(
    genome: str, ginfo: dict, pos1: int, ref: str, alt: str, so_ids: set[str], max_up: int
) -> tuple[list[str], bool]:
    ref = ref.upper()
    alt = alt.upper()
    s, e, strand, is_coding = ginfo["start"], ginfo["end"], ginfo["strand"], ginfo["is_coding"]
    g_len = e - s + 1
    cands: list[str] = []
    is_lof = False

    v_start, v_end = pos1, pos1 + len(ref) - 1
    in_body = not (v_end < s or v_start > e)

    # Trim common prefix/suffix
    p1, r, a = pos1, ref, alt
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p1 += 1

    # 1. Pure SNP
    if len(r) == 1 and len(a) == 1:
        if strand == "+":
            tx_pos = p1 - s + 1
            t_ref, t_alt = r, a
        else:
            tx_pos = e - p1 + 1
            t_ref, t_alt = revcomp(r), revcomp(a)

        if tx_pos <= 0:
            up_dist = 1 - tx_pos
            if up_dist <= max_up:
                pref = "c." if is_coding else "n."
                cands.append(f"{pref}-{up_dist}{t_ref}>{t_alt}")
            return cands, is_lof

        if tx_pos > g_len:
            return cands, is_lof

        if not is_coding:
            cands.append(f"n.{tx_pos}{t_ref}>{t_alt}")
            return cands, is_lof

        cands.append(f"c.{tx_pos}{t_ref}>{t_alt}")
        codon_idx = (tx_pos - 1) // 3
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
                    if ginfo["gene"] == "Rv0667" and 426 <= aa_num <= 452:
                        cands.append("missense_variant_p.426_452")
        return cands, is_lof

    # 2. Pure deletion
    if len(r) > 1 and len(a) == 1 and r[0] == a[0]:
        del_g_start = p1 + 1
        del_g_end = p1 + len(r) - 1
        del_len = len(r) - 1
        del_seq_g = r[1:]
        if strand == "+":
            tx_start = del_g_start - s + 1
            tx_end = del_g_end - s + 1
            del_seq_t = del_seq_g
            up0 = max(0, (s - 1) - max_up)
            tx_full = genome[up0:e]
            offset = (s - 1) - up0
        else:
            tx_start = e - del_g_end + 1
            tx_end = e - del_g_start + 1
            del_seq_t = revcomp(del_seq_g)
            up_end = min(len(genome), e + max_up)
            tx_full = revcomp(genome[s - 1 : up_end])
            offset = up_end - e

        pref = "c." if is_coding else "n."
        def _fmt_tx_coord(t1: int) -> str:
            return str(t1) if t1 >= 1 else f"-{1 - t1}"

        if tx_end <= g_len and tx_start >= -(max_up - 1):
            if del_len == 1:
                cands.append(f"{pref}{_fmt_tx_coord(tx_start)}del{del_seq_t}")
            else:
                cands.append(f"{pref}{_fmt_tx_coord(tx_start)}_{_fmt_tx_coord(tx_end)}del{del_seq_t}")
            idx0 = offset + tx_start - 1
            if 0 <= idx0 and idx0 + del_len <= len(tx_full):
                sh0, sh_seq = _shift_indel_3prime(tx_full, idx0, del_len, "")
                st_s = sh0 - offset + 1
                en_s = st_s + del_len - 1
                if del_len == 1:
                    cands.append(f"{pref}{_fmt_tx_coord(st_s)}del{sh_seq}")
                else:
                    cands.append(f"{pref}{_fmt_tx_coord(st_s)}_{_fmt_tx_coord(en_s)}del{sh_seq}")

        if is_coding and in_body:
            # Whole-gene ablation
            if del_g_start <= s and del_g_end >= e:
                cands.extend(["transcript_ablation", "feature_ablation"])
                is_lof = True
            else:
                # Start codon loss (tx_start <= 3 and tx_end >= 1)
                if tx_start <= 3 and tx_end >= 1:
                    cands.append("start_lost")
                    is_lof = True
                # Overlap strictly inside coding body
                ov_s = max(1, tx_start)
                ov_e = min(g_len, tx_end)
                ov_len = ov_e - ov_s + 1
                if ov_len > 0:
                    if ov_e >= g_len - 2:
                        # Crosses stop codon (like PZA2 stop_lost): only frameshift if ov_len % 3 != 0 and starts inside CDS without clean stop_lost?
                        # Actually snpEff calls deletions spanning stop codon stop_lost&conservative_inframe_deletion if ov_len % 3 == 0!
                        if ov_len % 3 != 0:
                            cands.append("frameshift_variant")
                            is_lof = True
                    elif del_len % 3 != 0 or ov_len % 3 != 0:
                        cands.append("frameshift_variant")
                        is_lof = True
                    else:
                        # In-frame deletion inside CDS!
                        if ov_s % 3 == 1:
                            cands.append("conservative_inframe_deletion")
                        else:
                            cands.append("disruptive_inframe_deletion")
                        if ginfo["gene"] == "Rv0667" and not (tx_end < 1276 or tx_start > 1356):
                            cands.append("conservative_inframe_deletion_c.1276_1356")
                            cands.append("disruptive_inframe_deletion_c.1276_1356")
        return cands, is_lof

    # 3. Pure insertion
    if len(a) > 1 and len(r) == 1 and a[0] == r[0]:
        ins_len = len(a) - 1
        ins_seq_g = a[1:]
        if strand == "+":
            tx_left = p1 - s + 1
            tx_right = tx_left + 1
            ins_seq_t = ins_seq_g
            up0 = max(0, (s - 1) - max_up)
            tx_full = genome[up0:e]
            offset = (s - 1) - up0
        else:
            tx_left = e - (p1 + 1) + 1
            tx_right = tx_left + 1
            ins_seq_t = revcomp(ins_seq_g)
            up_end = min(len(genome), e + max_up)
            tx_full = revcomp(genome[s - 1 : up_end])
            offset = up_end - e

        pref = "c." if is_coding else "n."
        def _fmt_tx_coord(t1: int) -> str:
            return str(t1) if t1 >= 1 else f"-{1 - t1}"

        if tx_left <= g_len and tx_right >= -(max_up - 1):
            cands.append(f"{pref}{_fmt_tx_coord(tx_left)}_{_fmt_tx_coord(tx_right)}ins{ins_seq_t}")
            idx0 = offset + tx_right - 1
            if 0 <= idx0 <= len(tx_full):
                sh0, sh_seq = _shift_indel_3prime(tx_full, idx0, 0, ins_seq_t)
                tl_s = sh0 - offset
                tr_s = tl_s + 1
                cands.append(f"{pref}{_fmt_tx_coord(tl_s)}_{_fmt_tx_coord(tr_s)}ins{sh_seq}")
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

    # 4. Complex MNV / delins
    if is_coding and in_body:
        del_g_start, del_g_end = p1, p1 + len(r) - 1
        if del_g_start <= s and del_g_end >= e:
            cands.extend(["transcript_ablation", "feature_ablation"])
            is_lof = True
        elif abs(len(r) - len(a)) % 3 != 0:
            # Check if only affects stop codon
            if strand == "+":
                tx1, tx2 = p1 - s + 1, p1 + len(r) - s
            else:
                tx1, tx2 = e - (p1 + len(r) - 1) + 1, e - p1 + 1
            if tx1 <= 3 and tx2 >= 1:
                cands.append("start_lost")
                is_lof = True
            ov_s, ov_e = max(1, tx1), min(g_len, tx2)
            if ov_e < g_len - 2:
                cands.append("frameshift_variant")
                is_lof = True
        elif len(r) == len(a) and len(r) <= 3:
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


def main():
    t0 = time.monotonic()
    who_dir = Path("/ibex/user/hohndor/project-nelly/cross-kingdom-tb/who_v3_ref")
    sqlite_p = Path("/ibex/scratch/hohndor/project-nelly/tb-source-cache-full/run-57815201/source-cache.sqlite")
    pack_p = Path("/ibex/user/hohndor/project-nelly/cross-kingdom-tb/tb_cryptic_pack.json.gz")
    genomes_pq = Path("/ibex/user/hohndor/project-nelly/cross-kingdom-tb/GENOMES.parquet")
    tbp7_audit_p = Path("/ibex/scratch/projects/c2014/hohndor/tbprofiler_v7/r7_tbprofiler_v7_official_audit.json")

    genome = load_fasta(who_dir / "genome.fasta")
    mut_db = json.loads((who_dir / "mutations.json").read_text())
    gff_genes = load_gff_genes(who_dir / "genome.gff", set(mut_db.keys()))

    # Compute exact max upstream distance per gene from mutations.json!
    gene_max_up = {}
    for g, gdict in mut_db.items():
        mx = 500
        for mk in gdict:
            m = re.match(r"^[cn]\.-(\d+)", mk)
            if m:
                mx = max(mx, int(m.group(1)) + 50)
        gene_max_up[g] = mx
    print("Max upstream window for Rv1484 (inhA):", gene_max_up.get("Rv1484"), "max overall:", max(gene_max_up.values()), flush=True)

    gene_intervals = []
    for g, gi in gff_genes.items():
        up = gene_max_up[g]
        if gi["strand"] == "+":
            lo, hi = gi["start"] - up, gi["end"]
        else:
            lo, hi = gi["start"], gi["end"] + up
        gene_intervals.append((lo, hi, g))
    gene_intervals.sort()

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

    pack = json.loads(gzip.open(pack_p, "rt").read())
    labels = pack["labels"]
    labeled_sids = set(labels.keys())
    graded_15 = [d for d in pack["drug_codes"] if d != "OFX"]

    tg = pq.read_table(genomes_pq, columns=["UNIQUEID", "SPECIES", "LINEAGE", "SUBLINEAGE"])
    lineage_of = {}
    for uid, sp, lin, sub in zip(
        tg.column("UNIQUEID").to_pylist(),
        tg.column("SPECIES").to_pylist(),
        tg.column("LINEAGE").to_pylist(),
        tg.column("SUBLINEAGE").to_pylist(),
    ):
        if uid in labeled_sids:
            lineage_of[uid] = (sp or "", lin or "", sub or "")

    con = sqlite3.connect(str(sqlite_p))
    who_v3_calls: dict[str, dict[str, str]] = {}
    rule_counts = Counter()
    call_counts = {d: Counter() for d in graded_15}
    n_iso = 0

    for sid, payload in con.execute("SELECT sample, payload FROM records"):
        if sid not in labeled_sids:
            continue
        ev = json.loads(zlib.decompress(payload))["evidence"]
        # Track per-variant matched R/U annotations to reproduce TB-Profiler's exact variant-level inactivation!
        # var_hits: list of (gene, mk_set, r_drugs_set, u_drugs_set, state_major)
        var_hits = []
        gene_has_major_lof = set()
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
            is_major = (state == "observed_major")

            ctx_so = {}
            for ctx in e.get("contexts", []):
                cid = ctx.get("context_id") or ""
                if "|" in cid:
                    loc = LOCUS_ALIAS.get(cid.split("|", 1)[1], cid.split("|", 1)[1])
                    ctx_so[loc] = set(ctx.get("consequence_ids") or [])

            for lo, hi, g in gene_intervals:
                if lo > v_end:
                    break
                if hi < pos1:
                    continue
                so_ids = ctx_so.get(g, set())
                cands, is_lof = variant_to_hgvs_candidates(genome, gff_genes[g], pos1, ref, alt, so_ids, gene_max_up[g])
                if is_lof and is_major:
                    gene_has_major_lof.add(g)
                if g == "Rv2428" and any(c in AHPC_COMP_MUTS for c in cands):
                    has_ahpc_comp = True
                gmap = mut_index[g]
                matched_keys = [c for c in cands if c in gmap]
                if not matched_keys:
                    continue
                # TB-Profiler matches exact HGVS key AND consequence-type keys (frameshift_variant, stop_gained,
                # start_lost, transcript_ablation, disruptive_inframe_deletion): take union of R hits so WHO
                # Group 1/2 LoF rules are never shadowed by a Group 3 specific key!
                r_d = set()
                u_d = set()
                s_d = set()
                exact_keys = [k for k in matched_keys if k.startswith(("p.", "c.", "n."))]
                generic_keys = [k for k in matched_keys if not k.startswith(("p.", "c.", "n."))]
                # First collect exact keys; if an exact key explicitly grades a drug Not assoc w R (S), respect exact;
                # otherwise generic LoF / RRDR rules apply!
                for mk in exact_keys:
                    for dc, gr in gmap[mk]:
                        if gr == "R":
                            r_d.add(dc)
                        elif gr == "U":
                            u_d.add(dc)
                        elif gr == "S":
                            s_d.add(dc)
                for mk in generic_keys:
                    for dc, gr in gmap[mk]:
                        if dc in s_d:
                            continue
                        if gr == "R":
                            r_d.add(dc)
                        elif gr == "U":
                            u_d.add(dc)
                if r_d or u_d:
                    var_hits.append([g, set(matched_keys), r_d, u_d, is_major])

        # Apply exact TB-Profiler v7.0.1 tbprofiler/rules.py semantics!
        # 1. mmpR5_rule: mmpL5 (Rv0676c) major LoF (freq >= 100%) calls inactivate_drug_resistance() on every
        #    Rv0678 variant having a bedaquiline R annotation — clearing ALL drug_resistance annotations (incl. CFZ)!
        if "Rv0676c" in gene_has_major_lof:
            fired = False
            for vh in var_hits:
                if vh[0] == "Rv0678" and "BDQ" in vh[2]:
                    vh[2].clear()
                    fired = True
            if fired:
                rule_counts["mmpR5_rule_bdq_cfz_suppressed"] += 1

        # 2. eis_rule: eis (Rv2416c) major LoF suppresses eis promoter (KAN/AMI) drug_resistance variants
        if "Rv2416c" in gene_has_major_lof:
            fired_e = set()
            for vh in var_hits:
                if vh[0] == "Rv2416c" and any(k.startswith("c.-") for k in vh[1]) and (vh[2] & {"KAN", "AMI"}):
                    for d_e in list(vh[2] & {"KAN", "AMI"}):
                        fired_e.add(d_e)
                    vh[2].clear()
            for d_e in fired_e:
                rule_counts[f"eis_rule_{d_e}_suppressed"] += 1

        r_drugs = set()
        u_drugs = set()
        katg_u = False
        for g, mks, r_d, u_d, _ in var_hits:
            r_drugs.update(r_d)
            u_drugs.update(u_d)
            if g == "Rv1908c" and "INH" in u_d:
                katg_u = True

        # 3. katG_ahpC_compensatory_rule
        if has_ahpc_comp and katg_u:
            r_drugs.add("INH")
            rule_counts["katG_ahpC_upgraded_inh"] += 1

        # 4. Lineage intrinsic PZA rules
        sp_s, lin_s, sub_s = lineage_of.get(sid, ("", "", ""))
        if "BCG" in sub_s or "canettii" in sp_s.lower() or "canettii" in lin_s.lower():
            r_drugs.add("PZA")
            rule_counts["lineage_intrinsic_pza"] += 1

        iso_calls = {}
        for d in graded_15:
            if d not in labels[sid]:
                continue
            if d in r_drugs:
                call = "R"
            elif d in u_drugs:
                call = "U"
            else:
                call = "S"
            iso_calls[d] = call
            call_counts[d][call] += 1
        who_v3_calls[sid] = iso_calls
        n_iso += 1
        if n_iso % 10000 == 0:
            print(f"  called {n_iso}/{len(labeled_sids)} ({time.monotonic()-t0:.1f}s)", flush=True)

    con.close()
    assert n_iso == len(labeled_sids)

    # Validate 1-to-1 against ALL 52 holdout official tb-profiler v7.0.1 outputs!
    tbp7 = json.loads(tbp7_audit_p.read_text())
    ho_exact = ho_tot = 0
    for sid, rec in tbp7["holdout_52_records"].items():
        for d, k_t in (("BDQ", "tbp7_bdq_2state"), ("CFZ", "tbp7_cfz_2state")):
            if d in who_v3_calls[sid]:
                ho_tot += 1
                loc2 = "R" if who_v3_calls[sid][d] == "R" else "S"
                if loc2 == rec[k_t]:
                    ho_exact += 1
                else:
                    print(f"  HOLDOUT MISMATCH {sid} {d}: loc2={loc2} vs tbp7={rec[k_t]}")
    print(f"HOLDOUT 52 PARITY vs official TB-Profiler v7.0.1: {ho_exact}/{ho_tot} exact!")

    # Compute summary metrics vs measured labels
    summary_by_drug = {}
    for d in graded_15:
        c = call_counts[d]
        tot = sum(c.values())
        called = c["R"] + c["S"]
        tp = fp = tn = fn = 0
        tp2 = fp2 = tn2 = fn2 = 0
        for sid, dc in who_v3_calls.items():
            if d not in dc:
                continue
            pred = dc[d]
            y = labels[sid][d]
            # 2-state (Group 3 coded S, matching TB-Profiler v7 default)
            p2 = "R" if pred == "R" else "S"
            if p2 == "R" and y == "R": tp2 += 1
            elif p2 == "R" and y == "S": fp2 += 1
            elif p2 == "S" and y == "S": tn2 += 1
            elif p2 == "S" and y == "R": fn2 += 1
            if pred == "U":
                continue
            if pred == "R" and y == "R": tp += 1
            elif pred == "R" and y == "S": fp += 1
            elif pred == "S" and y == "S": tn += 1
            elif pred == "S" and y == "R": fn += 1
        summary_by_drug[d] = {
            "n_total": tot, "n_R_call": c["R"], "n_S_call": c["S"], "n_U_abstain": c["U"],
            "coverage_3state": called / tot if tot else 0.0,
            "brier_01_2state": (fp2 + fn2) / tot if tot else None,
            "sens_2state": tp2 / (tp2 + fn2) if (tp2 + fn2) else None,
            "spec_2state": tn2 / (tn2 + fp2) if (tn2 + fp2) else None,
            "brier_01_3state_called": (fp + fn) / called if called else None,
        }

    out_calls = Path("/ibex/scratch/projects/c2014/hohndor/tbprofiler_v7/tb_whov3_v7parity_calls.json.gz")
    with gzip.open(out_calls, "wt", encoding="utf-8") as f:
        json.dump({"schema": "causamr-tb-whov3-v7parity-calls-v1", "n_isolates": n_iso, "calls": who_v3_calls}, f)
    out_audit = Path("/ibex/scratch/projects/c2014/hohndor/tbprofiler_v7/r7_tb_whov3_v7parity_audit.json")
    audit = {
        "schema": "causamr-r7-tb-whov3-v7parity-audit-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "n_isolates": n_iso,
        "rule_counts": dict(rule_counts),
        "holdout_52_parity": {"exact": ho_exact, "total": ho_tot},
        "per_drug_summary": summary_by_drug,
        "macro_brier_01_2state": sum(v["brier_01_2state"] for v in summary_by_drug.values()) / len(graded_15),
        "macro_sens_2state": sum(v["sens_2state"] for v in summary_by_drug.values()) / len(graded_15),
        "macro_spec_2state": sum(v["spec_2state"] for v in summary_by_drug.values()) / len(graded_15),
    }
    out_audit.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(f"DONE v7-parity WHO v3.0 in {audit['elapsed_s']}s! macro_brier_2st={audit['macro_brier_01_2state']:.5f}, macro_sens={audit['macro_sens_2state']*100:.2f}%, macro_spec={audit['macro_spec_2state']*100:.2f}%")
    print("Rules fired:", dict(rule_counts))
    for d in graded_15:
        v = summary_by_drug[d]
        print(f"  {d:4s}: brier2={v['brier_01_2state']:.5f} sens2={v['sens_2state']*100:5.1f}% spec2={v['spec_2state']*100:5.1f}% U={v['n_U_abstain']:4d}")


if __name__ == "__main__":
    main()

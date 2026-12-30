#!/usr/bin/env python3
"""Score all rule-based clinical AMR callers on the 686 Saudi assemblies (ZERO Saudi labels read!).

Includes:
  1. Graded Clinical Rule Catalogue — CLSI mecA surrogate (18-drug & 5-drug, with explicit R/S/no_call
     & partial-hit auditing + inducible clindamycin erm rule)
  2. Graded Clinical Rule Catalogue — Strict Empirical BV-BRC (18-drug & 5-drug)
  3. AMRFinderPlus 4.2.7 Raw Rule Caller (ungraded NCBI Class/Subclass mapping, non-intrinsic-efflux)
  4. Official CARD RGI 6.0.8 (CARD DB 4.0.1):
       - `card_rgi_perfect_strict_filtered`: Perfect+Strict hits excluding ubiquitous core S. aureus
         chromosomal efflux/regulator genes (norA/norB/norC/mepA/mepR/arlR/arlS/mgrA/lmrS/tet(38)/
         sepA/sdrM/sav1866/LmrS/Staphylococcus aureus norA) — fair clinical baseline!
       - `card_rgi_perfect_strict_raw`: ALL Perfect+Strict hits unmodified (transparently shows
         the known core-efflux false-positive pitfall in S. aureus).
  5. ResFinder (ABRicate --db resfinder, >=90% cov & >=90% id, plus default >=80%/80%).
"""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import re
import sys

_callers_dir = os.environ.get("CAUSAMR_SA_CALLERS_DIR", "")
if _callers_dir:
    sys.path.insert(0, _callers_dir)
from saureus.catalogue.grade_catalogue import (
    EXCLUDED_INTRINSIC_OR_REGULATOR_PREFIXES,
    SPECIFIC_DRUG_SCOPING,
    feature_to_symbol,
    is_excluded_symbol,
    symbol_base,
)

ALL_SAUDI_DRUGS = [
    "benzylpenicillin", "cefoxitin", "oxacillin", "fusidic_acid",
    "levofloxacin", "moxifloxacin", "erythromycin", "clindamycin",
    "inducible_clindamycin", "tobramycin", "gentamicin", "tetracycline",
    "cotrimoxazole", "linezolid", "teicoplanin", "vancomycin",
    "tigecycline", "rifampicin", "nitrofurantoin",
]

# Map catalogue drug name <-> Saudi AST drug name
SAUDI_TO_CAT_DRUG = {
    "cotrimoxazole": "trimethoprim",
}

# Ubiquitous core S. aureus chromosomal efflux pumps/regulators that fire in CARD RGI on ~100% of isolates
RGI_CORE_EFFLUX_TOKENS = (
    "nora", "norb", "norc", "mepa", "mepr", "arlr", "arls", "mgra",
    "lmrs", "tet(38)", "tet38", "sepa", "sdrm", "sav1866", "blai", "blar1",
    "meci", "mecr1", "qaca", "qacb", "qacc", "qacg", "qacj", "fosb",
)
# Note: keep fosB out of non-fosfomycin; it doesn't map to any of the 18 Saudi VITEK drugs anyway.


def load_catalogue(tsv_path: Path, meta_path: Path):
    meta = json.loads(meta_path.read_text())
    g12 = defaultdict(dict)
    with tsv_path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            g = int(r["grade"])
            if g in (1, 2):
                g12[r["drug"]][r["determinant_symbol"]] = {
                    "grade": g,
                    "grade_source": r["grade_source"],
                    "smoothed_p": float(r["smoothed_p_resistant"]),
                    "mechanism": r["resistance_mechanism_labels"],
                }
    return g12, meta["drug_stats"]


def score_catalogue_sample(rec: dict, qc_pass: bool, g12_by_drug: dict, drug_stats: dict):
    accepted_syms = set()
    partial_syms = set()
    for o in rec.get("observations", []):
        fid = o.get("feature_id")
        raw = o.get("raw") or {}
        sym = feature_to_symbol(fid) if fid else (raw.get("Element symbol") or "").strip()
        if not sym:
            continue
        if o.get("status") == "accepted":
            accepted_syms.add(sym)
        else:
            partial_syms.add(sym)
    for fid in rec.get("features", []):
        accepted_syms.add(feature_to_symbol(fid))

    calls, probs, reasons = {}, {}, {}
    for sdrug in ALL_SAUDI_DRUGS:
        if not qc_pass:
            calls[sdrug] = "no_call"
            probs[sdrug] = 0.5
            reasons[sdrug] = "assembly_qc_failed"
            continue

        if sdrug == "inducible_clindamycin":
            # Canonical CLSI/EUCAST D-test genetics: erm genes (without constitutive-only lnu/lsa)
            erm_acc = sorted(s for s in accepted_syms if s.startswith("erm(") or symbol_base(s).startswith("erm("))
            erm_part = sorted(s for s in partial_syms if s.startswith("erm(") or symbol_base(s).startswith("erm("))
            if erm_acc:
                calls[sdrug] = "R"
                probs[sdrug] = 0.85
                reasons[sdrug] = "accepted:" + ",".join(erm_acc)
            elif erm_part:
                calls[sdrug] = "no_call"
                probs[sdrug] = 0.5
                reasons[sdrug] = "partial:" + ",".join(erm_part)
            else:
                calls[sdrug] = "S"
                probs[sdrug] = 0.02
                reasons[sdrug] = "no_erm_detected"
            continue

        cdrug = SAUDI_TO_CAT_DRUG.get(sdrug, sdrug)
        rules = g12_by_drug.get(cdrug, {})
        st = drug_stats.get(cdrug, {})

        # For specificity-only drugs (teicoplanin, tigecycline, nitrofurantoin) with 0 Grade 1/2 rules in public:
        # check if drug has graded rules OR known canonical determinant list; still emit S if QC passes and no
        # determinant exists for vancomycin/linezolid (which have Grade 2 vanA/vanB/cfr/optrA rules), and
        # mark teicoplanin/tigecycline/nitrofurantoin with vanA/tetX/rpsJ check!
        if not rules:
            if sdrug == "teicoplanin":
                # Glycopeptide resistance in S. aureus requires vanA
                v_acc = sorted(s for s in accepted_syms if symbol_base(s) in ("vanA",))
                calls[sdrug] = "R" if v_acc else "S"
                probs[sdrug] = 0.90 if v_acc else 0.01
                reasons[sdrug] = ("accepted:" + ",".join(v_acc)) if v_acc else "no_vanA_detected"
            elif sdrug == "tigecycline":
                t_acc = sorted(s for s in accepted_syms if symbol_base(s) in ("tet(X)",))
                calls[sdrug] = "R" if t_acc else "S"
                probs[sdrug] = 0.90 if t_acc else 0.005
                reasons[sdrug] = ("accepted:" + ",".join(t_acc)) if t_acc else "no_tigecycline_det"
            elif sdrug == "nitrofurantoin":
                calls[sdrug] = "no_call"
                probs[sdrug] = 0.01
                reasons[sdrug] = "no_graded_rules_in_catalogue"
            else:
                calls[sdrug] = "no_call"
                probs[sdrug] = 0.5
                reasons[sdrug] = "no_graded_rules"
            continue

        hit_acc = sorted(s for s in accepted_syms if s in rules or symbol_base(s) in rules)
        hit_part = sorted(s for s in partial_syms if s in rules or symbol_base(s) in rules)
        if hit_acc:
            calls[sdrug] = "R"
            p_max = max(rules[s]["smoothed_p"] if s in rules else rules[symbol_base(s)]["smoothed_p"] for s in hit_acc)
            # If CLSI mecA override on cefoxitin, use high clinical P(R)=0.95 rather than corrupted BV-BRC 0.27
            if cdrug == "cefoxitin" and any(
                (rules.get(s) or rules.get(symbol_base(s), {})).get("grade_source") == "clsi_eucast_meca_surrogate_override"
                for s in hit_acc
            ):
                p_max = max(p_max, 0.95)
            probs[sdrug] = float(p_max)
            reasons[sdrug] = "accepted:" + ",".join(hit_acc)
        elif hit_part:
            calls[sdrug] = "no_call"
            probs[sdrug] = 0.5
            reasons[sdrug] = "partial:" + ",".join(hit_part)
        else:
            calls[sdrug] = "S"
            probs[sdrug] = float(st.get("residual_p_resistant_if_S", 0.02))
            reasons[sdrug] = "no_grade12_determinant"
    return calls, probs, reasons


def map_amrfinder_raw_drug(sym: str, amr_class: str, amr_subclass: str) -> set:
    """Direct ungraded AMRFinderPlus Class/Subclass -> Saudi VITEK drug mapping."""
    out = set()
    c = (amr_class or "").upper()
    sc = (amr_subclass or "").upper()
    s_base = symbol_base(sym)

    if s_base in ("blaZ",) or sym.startswith("blaZ"):
        out.add("benzylpenicillin")
        return out
    if s_base in ("mecA", "mecC") or sym.startswith("mecA") or sym.startswith("mecC"):
        out.update({"benzylpenicillin", "cefoxitin", "oxacillin"})
        return out
    if "METHICILLIN" in sc:
        out.update({"benzylpenicillin", "cefoxitin", "oxacillin"})
    if "BETA-LACTAM" in c and "METHICILLIN" not in sc:
        out.add("benzylpenicillin")
    if "FUSIDIC" in c or "FUSIDIC" in sc or s_base in ("fusA", "fusB", "fusC", "fusD"):
        out.add("fusidic_acid")
    if "QUINOLONE" in c or "FLUOROQUINOLONE" in sc or s_base in ("gyrA", "parC", "grlA", "parE", "gyrB"):
        out.update({"levofloxacin", "moxifloxacin"})
    if "MACROLIDE" in c or "ERYTHROMYCIN" in sc or "MACROLIDE" in sc:
        out.add("erythromycin")
    if "LINCOSAMIDE" in c or "CLINDAMYCIN" in sc or "LINCOSAMIDE" in sc:
        out.add("clindamycin")
    if s_base.startswith("erm(") or sym.startswith("erm("):
        out.update({"erythromycin", "clindamycin", "inducible_clindamycin"})
    if "GENTAMICIN" in sc:
        out.add("gentamicin")
    if "TOBRAMYCIN" in sc:
        out.add("tobramycin")
    if "AMINOGLYCOSIDE" in c and not any(k in sc for k in ("GENTAMICIN", "TOBRAMYCIN", "STREPTOMYCIN", "KANAMYCIN", "AMIKACIN", "SPECTINOMYCIN")):
        out.update({"gentamicin", "tobramycin"})
    if "TETRACYCLINE" in c or "TETRACYCLINE" in sc:
        out.add("tetracycline")
    if "TIGECYCLINE" in sc:
        out.add("tigecycline")
    if "TRIMETHOPRIM" in c or "TRIMETHOPRIM" in sc or "SULFONAMIDE" in c or s_base.startswith("dfr"):
        out.add("cotrimoxazole")
    if "RIFAMYCIN" in c or "RIFAMP" in sc or s_base == "rpoB":
        out.add("rifampicin")
    if "GLYCOPEPTIDE" in c or "VANCOMYCIN" in sc:
        out.update({"vancomycin", "teicoplanin"})
    if "OXAZOLIDINONE" in c or "LINEZOLID" in sc:
        out.add("linezolid")
    if "NITROFURAN" in c or "NITROFURANTOIN" in sc:
        out.add("nitrofurantoin")
    return out


def map_rgi_hit_to_drugs(hit: dict, exclude_core_efflux: bool) -> set:
    """Map an official CARD RGI 6.0.8 Perfect/Strict hit to Saudi VITEK drugs."""
    if hit.get("cut_off") not in ("Perfect", "Strict"):
        return set()
    aro_name = (hit.get("best_hit_aro") or "").strip()
    aro_low = aro_name.lower()
    mech_low = (hit.get("resistance_mechanism") or "").lower()
    if exclude_core_efflux:
        # Exclude intrinsic S. aureus chromosomal efflux pumps & two-component regulators
        if any(tok in aro_low for tok in RGI_CORE_EFFLUX_TOKENS):
            return set()
        if "efflux" in mech_low and not any(k in aro_low for k in ("msr", "tet(k)", "tet(l)", "vga", "lsa")):
            return set()

    dc = (hit.get("drug_class") or "").lower()
    ab = (hit.get("antibiotic") or "").lower()
    combined = dc + " ; " + ab
    out = set()

    if "meca" in aro_low or "mecc" in aro_low or "pbp2a" in aro_low:
        out.update({"benzylpenicillin", "cefoxitin", "oxacillin"})
    elif "blaz" in aro_low or "pc1 beta-lactamase" in aro_low:
        out.add("benzylpenicillin")
    else:
        if "penam" in combined or "penicillin" in combined or "benzylpenicillin" in combined:
            out.add("benzylpenicillin")
        if "oxacillin" in combined or "methicillin" in combined or "cephamycin" in combined or "cefoxitin" in combined:
            out.update({"oxacillin", "cefoxitin"})

    if "fusidic" in combined or "fusidane" in combined or "fusa" in aro_low or "fusb" in aro_low or "fusc" in aro_low:
        out.add("fusidic_acid")
    if "fluoroquinolone" in combined or "levofloxacin" in combined or "moxifloxacin" in combined or "gyra" in aro_low or "grla" in aro_low or "parc" in aro_low:
        out.update({"levofloxacin", "moxifloxacin"})
    if "macrolide" in combined or "erythromycin" in combined:
        out.add("erythromycin")
    if "lincosamide" in combined or "clindamycin" in combined:
        out.add("clindamycin")
    if "erm" in aro_low:
        out.update({"erythromycin", "clindamycin", "inducible_clindamycin"})
    if "aminoglycoside" in combined:
        if "ant(4')" in aro_low or "aadd" in aro_low:
            out.add("tobramycin")
        elif "aph(3')" in aro_low or "ant(6)" in aro_low or "ant(9)" in aro_low or "aad" in aro_low:
            pass  # kanamycin/streptomycin/spectinomycin only in S. aureus
        else:
            if "gentamicin" in combined or "aac(6')-ie-aph(2'')" in aro_low or "aph(2'')" in aro_low:
                out.add("gentamicin")
            if "tobramycin" in combined or "aac(6')-ie-aph(2'')" in aro_low or "aph(2'')" in aro_low or "ant(4')" in aro_low:
                out.add("tobramycin")
    if "tetracycline" in combined and "glycylcycline" not in combined:
        out.add("tetracycline")
    if "glycylcycline" in combined or "tigecycline" in combined:
        out.add("tigecycline")
    if "diaminopyrimidine" in combined or "trimethoprim" in combined or "sulfonamide" in combined:
        out.add("cotrimoxazole")
    if "rifamycin" in combined or "rifamp" in combined:
        out.add("rifampicin")
    if "glycopeptide" in combined or "vancomycin" in combined:
        out.update({"vancomycin", "teicoplanin"})
    if "oxazolidinone" in combined or "linezolid" in combined:
        out.add("linezolid")
    if "nitrofuran" in combined or "nitrofurantoin" in combined:
        out.add("nitrofurantoin")
    return out


def map_resfinder_row_to_drugs(gene: str, res_str: str) -> set:
    """Map an ABRicate ResFinder hit (`RESISTANCE` column + gene) to Saudi VITEK drugs."""
    r = (res_str or "").lower()
    g = (gene or "").lower()
    out = set()
    if g.startswith("meca") or g.startswith("mecc"):
        out.update({"benzylpenicillin", "cefoxitin", "oxacillin"})
    if g.startswith("blaz") or "penicillin" in r or "ampicillin" in r or "amoxicillin" in r:
        out.add("benzylpenicillin")
    if "cefoxitin" in r:
        out.add("cefoxitin")
    if "oxacillin" in r or "methicillin" in r:
        out.add("oxacillin")
    if "fusidic" in r or g.startswith(("fusb", "fusc", "fusd")):
        out.add("fusidic_acid")
    if "ciprofloxacin" in r or "levofloxacin" in r or "moxifloxacin" in r or "fluoroquinolone" in r:
        out.update({"levofloxacin", "moxifloxacin"})
    if "erythromycin" in r or "macrolide" in r or g.startswith(("erm", "msr", "mph")):
        out.add("erythromycin")
    if "clindamycin" in r or "lincomycin" in r or "lincosamide" in r or g.startswith(("lnu", "lsa", "vga")):
        out.add("clindamycin")
    if g.startswith("erm"):
        out.update({"erythromycin", "clindamycin", "inducible_clindamycin"})
    if "gentamicin" in r or "aac(6')-aph(2'')" in g:
        out.add("gentamicin")
    if "tobramycin" in r or "aac(6')-aph(2'')" in g or "ant(4')" in g or "aadd" in g:
        out.add("tobramycin")
    if "tetracycline" in r or "doxycycline" in r or "minocycline" in r:
        out.add("tetracycline")
    if "tigecycline" in r:
        out.add("tigecycline")
    if "trimethoprim" in r or "sulfamethoxazole" in r or g.startswith("dfr"):
        out.add("cotrimoxazole")
    if "rifamp" in r:
        out.add("rifampicin")
    if "vancomycin" in r:
        out.add("vancomycin")
    if "teicoplanin" in r:
        out.add("teicoplanin")
    if "linezolid" in r or g.startswith(("cfr", "optra")):
        out.add("linezolid")
    if "nitrofurantoin" in r:
        out.add("nitrofurantoin")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--saudi-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    saudi_amrfp = json.loads((args.saudi_dir / "saudi_amrfinder_features.json").read_text())
    saudi_rgi = json.loads((args.saudi_dir / "saudi_rgi_hits.json").read_text()) if (args.saudi_dir / "saudi_rgi_hits.json").exists() else {}
    sample_ids = sorted(saudi_amrfp.keys())

    # Load independent QC summary
    qc_map = {}
    qc_p = args.saudi_dir / "saudi_qc_summary.tsv"
    if qc_p.exists():
        with qc_p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                qc_map[r["sample_id"]] = (r["qc_pass"].strip().lower() == "true")

    # Load ResFinder ABRicate TSV
    resf_90 = defaultdict(list)
    resf_80 = defaultdict(list)
    resf_p = args.saudi_dir / "saudi_resfinder.tsv"
    if resf_p.exists():
        with resf_p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                sid = Path(r["#FILE"]).stem
                cov = float(r.get("%COVERAGE", 0) or 0)
                ident = float(r.get("%IDENTITY", 0) or 0)
                if cov >= 80.0 and ident >= 80.0:
                    resf_80[sid].append((r.get("GENE", ""), r.get("RESISTANCE", "")))
                if cov >= 90.0 and ident >= 90.0:
                    resf_90[sid].append((r.get("GENE", ""), r.get("RESISTANCE", "")))

    # Load frozen public-only catalogues (18-drug CLSI & strict, plus original 5-drug CLSI)
    pub_mod = args.work_dir / "saudi-external/public-models"
    cat18_clsi = load_catalogue(pub_mod / "catalogue-18drug-clsi_meca.tsv", pub_mod / "catalogue-18drug-clsi_meca.meta.json")
    cat18_strict = load_catalogue(pub_mod / "catalogue-18drug-strict_empirical.tsv", pub_mod / "catalogue-18drug-strict_empirical.meta.json")

    callers = {
        "catalogue_18drug_clsi_meca": {"calls": {}, "probs": {}, "reasons": {}},
        "catalogue_18drug_strict_empirical": {"calls": {}, "probs": {}, "reasons": {}},
        "amrfinder_4_2_7_raw_rules": {"calls": {}, "probs": {}},
        "card_rgi_6_0_8_filtered": {"calls": {}, "probs": {}},
        "card_rgi_6_0_8_raw": {"calls": {}, "probs": {}},
        "resfinder_abricate_90": {"calls": {}, "probs": {}},
        "resfinder_abricate_80": {"calls": {}, "probs": {}},
    }

    for sid in sample_ids:
        rec = saudi_amrfp[sid]
        qc_ok = qc_map.get(sid, True)

        # 1 & 2: Our graded clinical catalogues (CLSI mecA & strict empirical)
        for name, (g12, stats) in [
            ("catalogue_18drug_clsi_meca", cat18_clsi),
            ("catalogue_18drug_strict_empirical", cat18_strict),
        ]:
            c, p, reas = score_catalogue_sample(rec, qc_ok, g12, stats)
            for d in ALL_SAUDI_DRUGS:
                callers[name]["calls"].setdefault(d, {})[sid] = c[d]
                callers[name]["probs"].setdefault(d, {})[sid] = p[d]
                callers[name]["reasons"].setdefault(d, {})[sid] = reas[d]

        # 3: AMRFinderPlus 4.2.7 raw ungraded rules (accepted AMR/POINT/POINT_DISRUPT, excl intrinsic efflux)
        amrfp_hits = set()
        for o in rec.get("observations", []):
            if o.get("status") != "accepted":
                continue
            raw = o.get("raw") or {}
            st = (raw.get("Subtype") or "").upper()
            if st not in ("AMR", "POINT", "POINT_DISRUPT"):
                continue
            sym = (raw.get("Element symbol") or "").strip()
            if is_excluded_symbol(sym):
                continue
            amrfp_hits |= map_amrfinder_raw_drug(sym, raw.get("Class", ""), raw.get("Subclass", ""))
        for d in ALL_SAUDI_DRUGS:
            is_r = d in amrfp_hits
            callers["amrfinder_4_2_7_raw_rules"]["calls"].setdefault(d, {})[sid] = "R" if is_r else "S"
            callers["amrfinder_4_2_7_raw_rules"]["probs"].setdefault(d, {})[sid] = 0.95 if is_r else 0.05

        # 4: Official CARD RGI 6.0.8 (filtered non-core-efflux AND raw Perfect+Strict)
        if sid in saudi_rgi:
            rgi_filt_hits, rgi_raw_hits = set(), set()
            for h in saudi_rgi[sid]:
                rgi_filt_hits |= map_rgi_hit_to_drugs(h, exclude_core_efflux=True)
                rgi_raw_hits |= map_rgi_hit_to_drugs(h, exclude_core_efflux=False)
            for cname, hset in [
                ("card_rgi_6_0_8_filtered", rgi_filt_hits),
                ("card_rgi_6_0_8_raw", rgi_raw_hits),
            ]:
                for d in ALL_SAUDI_DRUGS:
                    is_r = d in hset
                    callers[cname]["calls"].setdefault(d, {})[sid] = "R" if is_r else "S"
                    callers[cname]["probs"].setdefault(d, {})[sid] = 0.95 if is_r else 0.05

        # 5: ResFinder (ABRicate >=90% and >=80%)
        for cname, rmap in [("resfinder_abricate_90", resf_90), ("resfinder_abricate_80", resf_80)]:
            rhits = set()
            for gene, rstr in rmap.get(sid, []):
                rhits |= map_resfinder_row_to_drugs(gene, rstr)
            for d in ALL_SAUDI_DRUGS:
                is_r = d in rhits
                callers[cname]["calls"].setdefault(d, {})[sid] = "R" if is_r else "S"
                callers[cname]["probs"].setdefault(d, {})[sid] = 0.95 if is_r else 0.05

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({
        "schema": "nelly-saudi-clinical-callers-preds-v1",
        "scope": "features_only_predictions_zero_saudi_labels_read",
        "n_samples": len(sample_ids),
        "n_rgi_samples": len(saudi_rgi),
        "drugs": ALL_SAUDI_DRUGS,
        "callers": callers,
    }, sort_keys=True) + "\n")
    print(f"DONE clinical callers ({len(sample_ids)} samples, {len(saudi_rgi)} RGI) -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

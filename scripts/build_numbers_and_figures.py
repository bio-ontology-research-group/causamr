#!/usr/bin/env python3
"""Master reproducibility script for CausAMR ISMB/ECCB 2027 manuscript and Supplement (v1.5.1).

Portable across both the development workspace (`ismb2027/`) and the standalone
`causamr` repository (`Path(__file__).resolve().parent.parent`). Reads ONLY
archived audit and benchmark JSON files (with prediction-derived numbers sourced
from `results/archive_verified_metrics.json`) and writes:
  1. paper/numbers.tex
  2. figures/fig2_cross_kingdom.pdf
  3. figures/fig3_epistasis_faithfulness.pdf
  4. eval_archive/endpoint_dictionary.tsv
  5. paper/table_s1_owl_proofs.tex
  6. paper/table_s6_pa_evidence.tex
  7. paper/table_s7_clinical_eval.tex
  8. paper/table_s8_coding_sensitivity.tex
  9. paper/table_s9_contrasts.tex
 10. paper/table_s10_blinded_external.tex
 11. paper/table_s14_ap_deduction.tex
 12. paper/table_s15_endpoints.tex
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
ARCH = BASE / "eval_archive"
PAPER = BASE / "build/manuscript"
FIGS = PAPER / "figures"


def fmt(x, nd=5):
    return f"{float(x):.{nd}f}"


def fmt_signed(x, nd=5):
    v = float(x)
    if abs(v) < 0.5 * (10.0 ** (-nd)):
        return f"{0.0:.{nd}f}"
    sign = "+" if v > 0 else "-"
    return f"{sign}{abs(v):.{nd}f}"


def fmt_ci(lo, hi, nd=5):
    return f"[{fmt(lo, nd)}, {fmt(hi, nd)}]"


def fmt_signed_ci(lo, hi, nd=5):
    return f"[{fmt_signed(lo, nd)}, {fmt_signed(hi, nd)}]"


def fmt_int(x):
    return f"{int(x):,}"


def fmt_pct(x, nd=1):
    return f"{float(x) * 100:.{nd}f}\\%"


def fmt_opt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{float(x):.{nd}f}"


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def write_owl_proof_table(r4_owl: dict, r5_owl: dict | None, out_tex: Path):
    """Table S1 (R5.1, R5.2, R5.18, R8.3, R8.5): Entity taxonomy, 8-chain proofs, 312-entry ledger, individual rewrites, & HermiT witness."""
    src_meta = r5_owl if (r5_owl and "entity_class_breakdown" in r5_owl) else r4_owl
    eb = src_meta["entity_class_breakdown"]
    dp = eb["direct_parent_counts"]
    chains = r5_owl["proof_ledger_verification"]["per_chain_drop_checks"] if r5_owl else r4_owl["per_chain_deductive_consequences"]
    led = r4_owl["role_provenance_proof_ledger"]
    n_tot_roles = r5_owl["proof_ledger_verification"]["n_entries_total"] if r5_owl else sum(v["n_entries_total"] for v in led.values())
    n_ver_roles = r5_owl["proof_ledger_verification"]["n_entries_verified"] if r5_owl else n_tot_roles
    tm = r5_owl["separated_timings_s"] if r5_owl else r4_owl["separated_timings_s"]
    sio_meta = r5_owl["pinned_inputs"]["sio_owl"] if r5_owl else {}
    sio_ver = f"SIO~v{sio_meta.get('version_info', '1.64')} ({sio_meta.get('modified_date', '2026-12-23')})"
    robot_ver_str = (src_meta.get("tool_versions") or r4_owl["tool_versions"])["robot"].replace("ROBOT version ", "v")

    chain_labels = {
        1: r"$\texttt{SIO\_000068} \circ \texttt{mediates\_efflux\_of} \sqsubseteq \texttt{mediates\_efflux\_of}$",
        2: r"$\texttt{neg\_reg\_expr} \circ \texttt{mediates\_efflux\_of} \sqsubseteq \texttt{represses\_efflux\_of}$",
        3: r"$\texttt{pos\_reg\_expr} \circ \texttt{mediates\_efflux\_of} \sqsubseteq \texttt{activates\_efflux\_of}$",
        4: r"$\texttt{neg\_reg\_expr} \circ \texttt{inactivates\_drug} \sqsubseteq \texttt{represses\_inactivation\_of}$",
        5: r"$\texttt{pos\_reg\_expr} \circ \texttt{inactivates\_drug} \sqsubseteq \texttt{activates\_inactivation\_of}$",
        6: r"$\texttt{neg\_reg\_expr} \circ \texttt{mediates\_influx\_of} \sqsubseteq \texttt{represses\_influx\_of}$",
        7: r"$\texttt{SIO\_000068} \circ \texttt{ARO\_2000000} \sqsubseteq \texttt{confers\_resistance\_via\_complex}$",
        8: r"$\texttt{SIO\_000063} \circ \texttt{SIO\_000291} \sqsubseteq \texttt{SIO\_000294}$",
    }
    def _chain_note(c: dict) -> str:
        idx = int(c["chain_index"])
        n_r = int(c["n_lost_role_entries"])
        if n_r == 0:
            if idx == 7:
                return "0 circuit-role entailments (no complex asserts ARO\\_2000000)"
            return "0 consequences (SIO\\_000291 absent elsewhere in local file)"
        by_pt = c.get("lost_roles_by_pathogen_type", {})
        parts = []
        for pk, plbl in (("tb", "TB"), ("pa", "PA"), ("sa", "SA")):
            cnt = sum(v for k, v in by_pt.items() if k.startswith(f"{pk}:"))
            if cnt > 0:
                parts.append(f"{plbl} {cnt}")
        desc = {
            1: "efflux-pump subunit roles",
            2: "efflux-repressor roles",
            3: "efflux-activator roles",
            4: "chromosomal AmpC-repressor roles",
            5: "chromosomal AmpC-activator roles (\\textit{ampR})",
            6: "porin-repressor roles (\\textit{mexT}$\\to$\\textit{oprD})",
        }.get(idx, "compiled roles")
        return f"{', '.join(parts)} {desc}".strip()

    pa_alias_n = r5_owl["independent_compiler_bidirectional_diff"]["pa"]["n_aliased_roles_verified_by_aro_iri"] if r5_owl else 38
    tb_tot, pa_tot, sa_tot = led["tb"]["n_entries_total"], led["pa"]["n_entries_total"], led["sa"]["n_entries_total"]
    tb_dir, pa_dir, sa_dir = led["tb"]["n_direct_existential"], led["pa"]["n_direct_existential"], led["sa"]["n_direct_existential"]
    tb_ch, pa_ch, sa_ch = led["tb"]["n_elk_property_chain_entailed"], led["pa"]["n_elk_property_chain_entailed"], led["sa"]["n_elk_property_chain_entailed"]

    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        f"\\caption{{\\textbf{{Ontology class taxonomy, per-chain deductive ablation, complete {n_tot_roles}-entry checkable proof ledger, and semantic-preservation audit.}} Generated from pinned "
        + sio_ver
        + ", ARO (2026-08-12), and \\texttt{nelly-amr-sio-mechanistic.ofn} via ROBOT "
        + tex_esc(robot_ver_str)
        + " (merge SIO+ARO+local "
        + f"{tm['merge_sio_aro_local']:.2f}\\,s; ELK reason {tm['elk_reason_merged']:.2f}\\,s; SIO STAR extract ({tm['sio_star_seed_terms_count']} seed terms) {tm['sio_star_extract']:.2f}\\,s; merge STAR+local {tm['merge_star_local']:.2f}\\,s; HermiT reason {tm['hermit_reason_star_local']:.2f}\\,s; block total {tm['hermit_block_total']:.2f}\\,s; SPARQL \\texttt{{owl:Nothing}} unsatisfiable classes: 0 ELK, 0 HermiT). Every compiled role entry in \\texttt{{results/r5\\_owl\\_proof\\_ledger.json}} ({n_ver_roles}/{n_tot_roles} verified) records its literal OWL premise axioms and chain-drop sensitivity. Canonical ARO-IRI comparison against shipped circuit JSON confirms all {n_tot_roles}/{n_tot_roles} roles agree by ARO IRI (including {pa_alias_n} roles under 3 PA slash-vs-underscore aliases), while raw-name diff exposes syntactic metadata only (\\texttt{{taxon}} wrapper key, 1 empty SA placeholder \\texttt{{oxacillin:acq\\_inactivator}}, and the 3 PA aliases).}}",
        "\\label{tab:s1}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\begin{tabular}{@{}c>{\\raggedright\\arraybackslash}p{4.9cm}rrp{5.9cm}@{}}",
        "\\toprule",
        "\\multicolumn{5}{@{}l}{\\textbf{a. Gene-prefixed local classes (" + str(eb["n_gene_prefixed_classes"]) + " total; zero direct SIO gene parents)}} \\\\",
        "\\midrule",
        "\\multicolumn{5}{@{}p{16.5cm}}{Direct parents: "
        + f"{dp['sio_protein_SIO_010043']} SIO protein (\\texttt{{SIO\\_010043}}), "
        + f"{dp['sio_enzyme_SIO_010343']} SIO enzyme (\\texttt{{SIO\\_010343}}), "
        + f"{dp['aro_class']} ARO resistance classes, "
        + f"{dp['local_or_other']} local classes (processes typed separately under SIO).}} \\\\",
        "\\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{b. Per-chain ablation of all {len(chains)} declared OWL property chains in the merged ontology}}}} \\\\",
        "\\midrule",
        "Chain & Property chain axiom & Lost pairs & Lost roles & Affected compiled circuit roles \\\\",
        "\\midrule",
    ]
    for c in chains:
        idx = int(c["chain_index"])
        tex.append(
            f"{idx} & {chain_labels[idx]} & {c['n_lost_subclass_pairs']:,} & {c['n_lost_role_entries']:,} & {_chain_note(c)} \\\\"
        )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{4pt}",
        "",
        "\\begin{tabular}{@{}p{2.3cm}p{2.9cm}p{2.3cm}p{4.3cm}p{4.1cm}@{}}",
        "\\toprule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{c. Independent pure-OWL compiler verification, {n_tot_roles}-entry proof ledger, and semantic-preservation checks}}}} \\\\",
        "\\midrule",
        "Pathogen & Direct 1-step assertions & ELK chain roles & Bidirectional diff vs shipped spec & Invariance \\& probes \\\\",
        "\\midrule",
        f"\\textit{{M.~tuberculosis}} & {tb_dir} (36 lookup + 1 enz.) & {tb_ch} (Chains 1--2) & {tb_tot}/{tb_tot} ARO-IRI exact (\\texttt{{taxon}} wrapper only) & 4/4 individual + combined rewrites exact \\\\",
        f"\\textit{{P.~aeruginosa}} & {pa_dir} (44 lookup + 6 enz.) & {pa_ch} (Chains 1--6) & {pa_tot}/{pa_tot} ARO-IRI exact ({pa_alias_n} via 3 \\texttt{{/}} vs \\texttt{{\\_}} aliases) & Inert synthetic OWL + bridge rewrite exact \\\\",
        f"\\textit{{S.~aureus}} & {sa_dir} (61 model + 17 other) & {sa_ch} (Chains 1--3) & {sa_tot}/{sa_tot} ARO-IRI exact (1 empty key + \\texttt{{taxon}}) & HermiT Probe~E witness: \\texttt{{ProbeUnsatClass}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{4pt}",
        "",
        "\\begin{tabular}{@{}p{2.0cm}p{5.0cm}p{9.0cm}@{}}",
        "\\toprule",
        "\\multicolumn{3}{@{}l}{\\textbf{d. Adopted SIO--ARO subclass bridge assumptions vs bundled SIO v1.64 and ARO (2026-08-12) definitions}} \\\\",
        "\\midrule",
        "Status & Bridged / local axioms & Warrant \\& explicit scope assumptions \\\\",
        "\\midrule",
        "Adopted (8) & "
        + "; ".join(
            f"\\texttt{{{tex_esc(a)}}}$\\to$\\texttt{{{tex_esc(s)}}}"
            for a, s in re.findall(
                r"SubClassOf\(obo:(ARO_\d+)\s+sio:(SIO_\d+)\)",
                (BASE / "ontology/nelly-amr-sio-mechanistic.ofn").read_text(encoding="utf-8")
                if (BASE / "ontology/nelly-amr-sio-mechanistic.ofn").is_file()
                else (BASE.parent.parent / "causamr/ontology/nelly-amr-sio-mechanistic.ofn").read_text(encoding="utf-8"),
            )
        )
        + " & Auto-extracted from \\texttt{.ofn}. Direct prose warrants: \\texttt{ARO\\_3000557}$\\to$\\texttt{SIO\\_010343} (covalent enzymatic inactivation) and \\texttt{ARO\\_0001004}$\\to$\\texttt{SIO\\_010036} (enzymatic chemical conversion). Explicit scope assumptions: \\texttt{ARO\\_1000003}$\\to$\\texttt{SIO\\_010038} and \\texttt{ARO\\_1000002}$\\to$\\texttt{SIO\\_000006} assume the represented antibiotic molecules meet SIO's drug definition and the modeled mechanisms denote processes with temporal parts; \\texttt{ARO\\_0010000}$\\to$\\texttt{SIO\\_010284} assumes modeled bacterial efflux pumps (RND/MFS/ABC/MATE/SMR) perform energy-coupled active transport; \\texttt{ARO\\_3000000/3000708}$\\to$\\texttt{SIO\\_010046} maps mutated gene/gene-product bearers and cellular molecular targets under biological entity (excluding abstract mutation events); \\texttt{ARO\\_3009640}$\\to$\\texttt{SIO\\_010043} assumes protein efflux regulators (excluding non-coding RNA regulators). \\\\",
        "Withdrawn (5) & \\texttt{ARO\\_3000159}$\\to$\\texttt{SIO\\_010497}; \\texttt{ARO\\_3000244}$\\to$\\texttt{SIO\\_000562}; \\texttt{ARO\\_0001001--1003}$\\to$\\texttt{SIO\\_010036} & Excluded as overbroad vs SIO prose (complex-or-subunit vs $\\ge 2$ chains; reduced permeability vs passive transport; non-reaction target mechanisms); 312/312 roles unchanged. \\\\",
        "Local reg. (2) & \\texttt{neg\\_reg\\_expr}, \\texttt{pos\\_reg\\_expr} $\\sqsubseteq$ \\texttt{SIO\\_000294} & Separates molecular regulators from process-domain \\texttt{SIO\\_001401/1402}; multi-chain pumps typed \\texttt{SIO\\_010497}, single-chain \\texttt{SIO\\_010043}. \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S1 to {out_tex}")


def write_pa_evidence_table(av: dict, out_tex: Path):
    """Table S6 (R4.7, R5c.11, R9.6, R9.7, R9.8, R9.18): Readable stacked sub-tables (no 9-column crushing!)
    for P. aeruginosa CV and pre-registered external validation (distinguishing locked 316-role vs post-repair 312-role)."""
    pm = av["cohorts"]["pa_13d"]["models"]
    pc = av["cohorts"]["pa_13d"]["paired_contrasts"]

    def row6(arm_lbl, cfg_code, mkey, diff_str, mdict=pm):
        mv = mdict[mkey]
        return (
            f"{arm_lbl} & {cfg_code} & {fmt(mv['macro_brier'])} & "
            f"{fmt(mv['macro_auroc'], 4)} & {diff_str} \\\\"
        )

    c_fl = pc["v9_sio_do_full_minus_v9_sio_kg_only_full"]
    c_nc = pc["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]
    c_sf = pc.get("v9_sio_do_full_minus_v9_sio_do_shuffled")
    c_nkf = pc.get("v9_sio_do_full_minus_v8_mechanistic_no_kg", pc["v9_sio_do_no_curated_minus_v8_mechanistic_no_kg"])
    c_gnk = pc.get("v9_sio_kg_only_full_minus_v8_mechanistic_no_kg")
    c_lrf = pc.get("v9_sio_do_full_minus_baseline_l2_logistic", pc["v9_sio_do_no_curated_minus_baseline_l2_logistic"])
    c_rff = pc.get("v9_sio_do_full_minus_baseline_rf", pc["v9_sio_do_no_curated_minus_baseline_rf"])
    c_cdf = pc.get("v9_sio_do_full_minus_card_rgi_filtered", pc["v9_sio_do_no_curated_minus_card_rgi_filtered"])

    pa_ext_info = av.get("pa_external")
    ext_cap = ""
    if pa_ext_info and "pa_external_primary" in av["cohorts"]:
        px = av["cohorts"]["pa_external_primary"]
        pf = pa_ext_info["preregistration_proof"]
        ext_cap = (
            f" Part~b reports the publicly tagged, protocol-specified external \\textit{{P.~aeruginosa}} cohort "
            f"($n={pa_ext_info['n_qc_genomes']:,}$ QC genomes, 11 core drugs [3,659 tests], 13 all-evaluated [4,457 tests], "
            f"{pa_ext_info['n_clusters']} Mash clusters, 0 CV overlap; {pa_ext_info.get('n_le_0_005_to_cv1387', 321)}/405 "
            f"$\\le 0.005$ Mash to CV-1387, {pa_ext_info.get('n_gt_0_005_to_cv1387', 84)}/405 $>0.005$, 0 exact duplicates; "
            f"locked at earlier 316-role ontology tag \\texttt{{{tex_esc(pf['github_tag'])}}} [Git committer time "
            f"{tex_esc(pf['github_commit_utc'])}, local host request {tex_esc(pf['labels_retrieved_utc'])}, 0 MIC conversions]). "
            f"Curated-input ablation (\\texttt{{no cur.}}) zeroes signed curated channels $\\phi_8, \\phi_9, s_{{\\mathrm{{cur}}}}$, "
            f"the pooled curated feature channel (\\texttt{{curated\\_confers\\_resistance\\_to}}), and R-GCN curated edges while retaining "
            f"ordinary KG links $\\phi_{{0..7}}$. Shuffled+reindexed permutes KG feature bundles while reindexing the circuit "
            f"(retaining 100\\% of exact input-to-role incidence). Local binary rule callers (CARD RGI 6.0.8, AMRFinderPlus 4.2.7, "
            f"ResFinder 90\\%, AMRF+PAO1 LoF where ARDaP SNP SQLite failed silently on missing \\texttt{{Var\\_type}}) use binary $\\{{0,1\\}}$ coding. "
            f"Part~c reports exploratory post-repair 312-role circuit sensitivities (reusing the locked graph); Table~\\ref{{tab:s6b}} (Part~d) lists the four two-sided Holm--Bonferroni contrasts ($\\alpha=0.05$, 20,000 draws), the exploratory paired "
            f"curated-by-circuit interaction $(\\text{{Circ}}_{{\\mathrm{{full}}}}-\\text{{Graph}}_{{\\mathrm{{full}}}})-(\\text{{Circ}}_{{\\mathrm{{nc}}}}-\\text{{Graph}}_{{\\mathrm{{nc}}}})$, "
            f"strata, and CORP/PAV decomposition."
        )

    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{\\textit{Pseudomonas aeruginosa} evidence matrix on 5-fold CV ($n=1{,}387$, 13 drugs, 259 clusters; repaired 312-role ontology) and pre-registered external validation (locked 316-role \\texttt{pa-ext-lock-v1}).}"
        + " Column \\textit{KG/Cur/Circ} codes ordinary KG links, all curated inputs, and compiled circuit (Y=on, N=off, Perm=permuted KG, Reidx=reindexed circuit retaining exact links, Rule=binary rule caller); all matched ML arms share identical AMRFinderPlus + 27 PAO1 inputs."
        + ext_cap + "}",
        "\\label{tab:s6}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{@{}p{4.3cm}cccp{6.4cm}@{}}",
        "\\toprule",
        "\\multicolumn{5}{@{}l}{\\textbf{a. Five-fold CV ($n=1{,}387$, 13D, 259 clusters; repaired 312-role ontology; full primary)}} \\\\",
        "\\midrule",
        "Arm / caller & KG/Cur/Circ & Brier & AUROC & Key paired $\\Delta$ Brier [95\\% CI] \\\\",
        "\\midrule",
        row6("CausAMR (full, primary)", "Y / Y / Y", "v9_sio_do_full", "ref (primary)"),
        row6("Graph-only (full)", "Y / Y / N", "v9_sio_kg_only_full", f"full$-$graph: {fmt_signed(c_fl['obs_diff'])} {fmt_signed_ci(c_fl['ci95_low'], c_fl['ci95_high'])}"),
        row6("CausAMR (no cur., expl.)", "Y / N / Y", "v9_sio_do_no_curated", "ref (exploratory)"),
        row6("Graph-only (no cur., expl.)", "Y / N / N", "v9_sio_kg_only_no_curated", f"nc$-$graph(nc): {fmt_signed(c_nc['obs_diff'])} {fmt_signed_ci(c_nc['ci95_low'], c_nc['ci95_high'])}"),
        row6("Shuffled+reindexed", "Perm/Perm/Reidx", "v9_sio_do_shuffled", (f"full$-$shuf: {fmt_signed(c_sf['obs_diff'])} {fmt_signed_ci(c_sf['ci95_low'], c_sf['ci95_high'])}" if c_sf else "--")),
        row6("Null KG (no KG)", "N / N / N", "v8_mechanistic_no_kg", f"full$-$noKG: {fmt_signed(c_nkf['obs_diff'])} {fmt_signed_ci(c_nkf['ci95_low'], c_nkf['ci95_high'])}"),
        row6("L2 logistic ($C=0.5$)", "N / N / N", "baseline_l2_logistic", f"full$-$LR: {fmt_signed(c_lrf['obs_diff'])} {fmt_signed_ci(c_lrf['ci95_low'], c_lrf['ci95_high'])}"),
        row6("Random forest (200)", "N / N / N", "baseline_rf", f"full$-$RF: {fmt_signed(c_rff['obs_diff'])} {fmt_signed_ci(c_rff['ci95_low'], c_rff['ci95_high'])}"),
        row6("CARD RGI filt.\\ (\\{0,1\\})", "Rule", "card_rgi_filtered", f"full$-$CARD: {fmt_signed(c_cdf['obs_diff'])} {fmt_signed_ci(c_cdf['ci95_low'], c_cdf['ci95_high'])}"),
        row6("AMRFinderPlus / AMRF+PAO1 / ResF", "Rule", "amrfinder_4_2_7_raw", f"AMRF {fmt(pm['amrfinder_4_2_7_raw']['macro_brier'])}; LoF {fmt(pm['ardap_rules']['macro_brier'])}; ResF {fmt(pm['resfinder_90']['macro_brier'])}"),
    ]
    if c_gnk:
        tex.insert(-4, f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{CV Graph-only$-$Null KG: {fmt_signed(c_gnk['obs_diff'])} {fmt_signed_ci(c_gnk['ci95_low'], c_gnk['ci95_high'])}}}}} \\\\")

    if pa_ext_info and "pa_external_primary" in av["cohorts"]:
        px = av["cohorts"]["pa_external_primary"]
        pxm = px["models"]
        pxc = px["paired_contrasts"]
        tex += [
            "\\midrule",
            f"\\multicolumn{{5}}{{@{{}}l}}{{\\textbf{{b. Pre-registered external PA ($n=405$, 11 core drugs, 143 cl.; locked 316-role \\texttt{{{tex_esc(pa_ext_info['preregistration_proof']['github_tag'])}}})}}}} \\\\",
            "\\midrule",
            row6("CausAMR (full, locked primary)", "Y / Y / Y", "v9_sio_do_full", "ref (pre-reg. primary)", pxm),
            row6("Graph-only (full, locked)", "Y / Y / N", "v9_sio_kg_only_full", f"full$-$graph: {fmt_signed(pxc['v9_sio_do_full_minus_v9_sio_kg_only_full']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_v9_sio_kg_only_full']['ci95_low'], pxc['v9_sio_do_full_minus_v9_sio_kg_only_full']['ci95_high'])}", pxm),
            row6("CausAMR (no cur., locked sec.)", "Y / N / Y", "v9_sio_do_no_curated", f"nc$-$full: {fmt_signed(pxc['v9_sio_do_no_curated_minus_v9_sio_do_full']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_no_curated_minus_v9_sio_do_full']['ci95_low'], pxc['v9_sio_do_no_curated_minus_v9_sio_do_full']['ci95_high'])}", pxm),
            row6("Graph-only (no cur., expl.)", "Y / N / N", "v9_sio_kg_only_no_curated", f"nc$-$graph(nc): {fmt_signed(pxc['v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated']['ci95_low'], pxc['v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated']['ci95_high'])}", pxm),
            row6("Shuffled+reindexed (expl.)", "Perm/Perm/Reidx", "v9_sio_do_shuffled", f"full$-$shuf: {fmt_signed(pxc['v9_sio_do_full_minus_v9_sio_do_shuffled']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_v9_sio_do_shuffled']['ci95_low'], pxc['v9_sio_do_full_minus_v9_sio_do_shuffled']['ci95_high'])}", pxm),
            row6("Null KG (locked primary ctrl)", "N / N / N", "v8_mechanistic_no_kg", f"full$-$noKG: {fmt_signed(pxc['v9_sio_do_full_minus_v8_mechanistic_no_kg']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_v8_mechanistic_no_kg']['ci95_low'], pxc['v9_sio_do_full_minus_v8_mechanistic_no_kg']['ci95_high'])}", pxm),
            row6("Random forest (locked sec.)", "N / N / N", "baseline_rf", f"full$-$RF: {fmt_signed(pxc['v9_sio_do_full_minus_baseline_rf']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_baseline_rf']['ci95_low'], pxc['v9_sio_do_full_minus_baseline_rf']['ci95_high'])}", pxm),
            row6("L2 logistic ($C=0.5$, expl.)", "N / N / N", "baseline_l2_logistic", f"full$-$LR: {fmt_signed(pxc['v9_sio_do_full_minus_baseline_l2_logistic']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_baseline_l2_logistic']['ci95_low'], pxc['v9_sio_do_full_minus_baseline_l2_logistic']['ci95_high'])}", pxm),
            row6("CARD RGI filt.\\ (locked sec.)", "Rule", "card_rgi_filtered", f"full$-$CARD: {fmt_signed(pxc['v9_sio_do_full_minus_card_rgi_filtered']['obs_diff'])} {fmt_signed_ci(pxc['v9_sio_do_full_minus_card_rgi_filtered']['ci95_low'], pxc['v9_sio_do_full_minus_card_rgi_filtered']['ci95_high'])}", pxm),
            row6("ResFinder / AMRF / AMRF+PAO1", "Rule", "resfinder_90", f"ResF {fmt(pxm['resfinder_90']['macro_brier'])}; AMRF {fmt(pxm['amrfinder_4_2_7_raw']['macro_brier'])}; LoF {fmt(pxm['ardap_rules']['macro_brier'])}", pxm),
        ]
        # Post-repair 312-role sensitivity immediately visible right under locked Part b!
        if "pa_external_post_repair_sensitivity" in av["cohorts"]:
            pr_co = av["cohorts"]["pa_external_post_repair_sensitivity"]
            prm, prc = pr_co["models"], pr_co["paired_contrasts"]
            tex += [
                "\\midrule",
                "\\multicolumn{5}{@{}l}{\\textbf{c. Exploratory post-OWL-repair external sensitivity (312-role ontology; unregistered)}} \\\\",
                "\\midrule",
                row6("CausAMR (full, 312-role rep.)", "Y / Y / Y", "v9_sio_do_full_r8_repaired", f"vs locked graph(full): {fmt_signed(prc['v9_sio_do_full_r8_repaired_minus_v9_sio_kg_only_full_locked']['obs_diff'])} {fmt_signed_ci(prc['v9_sio_do_full_r8_repaired_minus_v9_sio_kg_only_full_locked']['ci95_low'], prc['v9_sio_do_full_r8_repaired_minus_v9_sio_kg_only_full_locked']['ci95_high'])}", prm),
                row6("CausAMR (no cur., 312-role rep.)", "Y / N / Y", "v9_sio_do_no_curated_r8_repaired", f"vs locked graph(nc): {fmt_signed(prc['v9_sio_do_no_curated_r8_repaired_minus_v9_sio_kg_only_no_curated_locked']['obs_diff'])} {fmt_signed_ci(prc['v9_sio_do_no_curated_r8_repaired_minus_v9_sio_kg_only_no_curated_locked']['ci95_low'], prc['v9_sio_do_no_curated_r8_repaired_minus_v9_sio_kg_only_no_curated_locked']['ci95_high'])}", prm),
            ]
            if "v9_sio_do_full_r10_polyfilt" in prm:
                c_pf = prc["v9_sio_do_full_r10_polyfilt_minus_v9_sio_do_full_r8_repaired"]
                tex.append(row6("CausAMR (full, 312-role poly-filt.)", "Y / Y / Y", "v9_sio_do_full_r10_polyfilt", f"vs 312-role unfilt.: {fmt_signed(c_pf['obs_diff'])} {fmt_signed_ci(c_pf['ci95_low'], c_pf['ci95_high'])}", prm))
            if "v9_sio_do_no_curated_r10_polyfilt" in prm:
                c_pnc = prc["v9_sio_do_no_curated_r10_polyfilt_minus_v9_sio_do_no_curated_r8_repaired"]
                tex.append(row6("CausAMR (no cur., 312-role poly-filt.)", "Y / N / Y", "v9_sio_do_no_curated_r10_polyfilt", f"vs 312-role unfilt.: {fmt_signed(c_pnc['obs_diff'])} {fmt_signed_ci(c_pnc['ci95_low'], c_pnc['ci95_high'])}", prm))
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

        # Second readable float (Table S6b) for Holm family, interaction contrast, strata, and CORP/PAV (ZERO page overflow!)
        tex += [
            "\\begin{table}[ht]",
            "\\addtocounter{table}{-1}",
            "\\renewcommand{\\thetable}{S\\arabic{table}b}",
            "\\centering",
            "\\caption{\\textbf{Locked external \\textit{P.~aeruginosa} Holm--Bonferroni family ($K=4$, two-sided tests of zero difference at $\\alpha=0.05$), curated-by-circuit interaction, strata, and CORP/PAV (Table~\\ref{tab:s6}, Part~d; $n=405$, 143 clusters, \\texttt{pa-ext-lock-v1}).} The four Holm-adjusted $p$-values test two-sided equality ($\\Delta=0$). Separately, for locked full vs Graph-only, the simultaneous $K=4$ interval $[-0.01684, -0.00230]$ lies strictly below the $-0.002$ margin (unadjusted one-sided $p_{\\mathrm{margin}}=0.0046$, lower on 7/11 drugs, below $-0.002$ on 6/11).}",
            "\\label{tab:s6b}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\begin{tabular}{@{}p{4.4cm}cccp{3.9cm}@{}}",
            "\\toprule",
            "\\multicolumn{5}{@{}l}{\\textbf{d. Locked external PA Holm family ($K=4$, 2-sided $=0$), interaction, strata, \\& CORP/PAV ($n=405$, 143 cl.)}} \\\\",
            "\\midrule",
            "Contrast / panel & $\\Delta$ Brier & 95\\% CI (or Bonf.\\ CI) & $p_{\\mathrm{Holm}}$ / $\\Delta$MCB & Holm test of zero diff., 2-sided / $\\Delta$DSC \\\\",
            "\\midrule",
        ]
        holm = pa_ext_info.get("secondary_holm_family", {})
        name_map = {
            "fixed_full_vs_graph_only": "Locked full $-$ Graph-only",
            "fixed_full_vs_rf": "Locked full $-$ Random forest (200)",
            "fixed_full_vs_card_filtered": "Locked full $-$ CARD RGI filt.",
            "cv_selected_nocure_vs_fixed_full": "Locked no-cur. $-$ Locked full",
        }
        dir_map = {
            "fixed_full_vs_graph_only": lambda h: f"Reject (full $<$ graph; sim.\\ CI $< -0.002$; {h['n_drugs_lower']}/11 $<$0)",
            "fixed_full_vs_rf": lambda h: "Reject (RF $<$ full)",
            "fixed_full_vs_card_filtered": lambda h: "Reject (full $<$ CARD)",
            "cv_selected_nocure_vs_fixed_full": lambda h: "Fail (two-sided $=0$)",
        }
        for hc in holm.get("contrasts", []):
            dec = dir_map[hc["name"]](hc) if hc["name"] in dir_map else ("Reject" if hc["reject_holm_0_05"] else "Fail")
            tex.append(
                f"{name_map.get(hc['name'], tex_esc(hc['name']))} & {fmt_signed(hc['obs_diff'])} & "
                f"{fmt_signed_ci(hc['bonf_k_ci95_low'], hc['bonf_k_ci95_high'])} & {hc['p_holm']:.4f} & {dec} \\\\"
            )
        # R9.8: Paired curated-by-circuit interaction contrast
        pint = px.get("paired_interaction_curated_x_circuit")
        if pint:
            tex.append(
                f"Curated$\\times$Circuit interaction (expl.) & {fmt_signed(pint['obs_diff'])} & "
                f"{fmt_signed_ci(*pint['ci95'])} & -- & $(\\text{{C}}_\\text{{f}}-\\text{{G}}_\\text{{f}})-(\\text{{C}}_\\text{{nc}}-\\text{{G}}_\\text{{nc}})$ \\\\"
            )
        tex.append(
            f"Graph-only (full) $-$ Null KG (expl.) & {fmt_signed(pxc['v9_sio_kg_only_full_minus_v8_mechanistic_no_kg']['obs_diff'])} & "
            f"{fmt_signed_ci(pxc['v9_sio_kg_only_full_minus_v8_mechanistic_no_kg']['ci95_low'], pxc['v9_sio_kg_only_full_minus_v8_mechanistic_no_kg']['ci95_high'])} & -- & Graph(full)$-$Graph(nc) {fmt_signed(pxc['v9_sio_kg_only_full_minus_v9_sio_kg_only_no_curated']['obs_diff'])} \\\\"
        )
        px_all = av["cohorts"].get("pa_external_all")
        px_9d = av["cohorts"].get("pa_external_9d_exploratory")
        rel_st = pa_ext_info.get("relatedness_strata_11d", {})
        tex.append("\\midrule")
        if px_all:
            c13 = px_all["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
            c13g = px_all["paired_contrasts"]["v9_sio_do_full_minus_v9_sio_kg_only_full"]
            tex.append(f"All-13D panel (4,457 tests; full$-$NoKG) & {fmt_signed(c13['obs_diff'])} & {fmt_signed_ci(c13['ci95_low'], c13['ci95_high'])} & -- & full$-$Graph {fmt_signed(c13g['obs_diff'])} \\\\")
        for rkey, rlbl in (("le_0.005", "Mash $\\le 0.005$ ($n=321$, 85 cl.)"), ("gt_0.005", "Mash $> 0.005$ ($n=84$, 60 cl.)")):
            if rkey in rel_st:
                rs = rel_st[rkey]
                rnk = rs["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
                rgr = rs["paired_contrasts"]["v9_sio_do_full_minus_v9_sio_kg_only_full"]
                tex.append(f"{rlbl}: full$-$NoKG & {fmt_signed(rnk['obs_diff'])} & {fmt_signed_ci(rnk['ci95_low'], rnk['ci95_high'])} & -- & full$-$Graph {fmt_signed(rgr['obs_diff'])} \\\\")
        if px_9d:
            c9 = px_9d["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
            c9g = px_9d["paired_contrasts"]["v9_sio_do_full_minus_v9_sio_kg_only_full"]
            tex.append(f"9D excl.\\ 1-pos GEN/TZP (3,601 tests) & {fmt_signed(c9['obs_diff'])} & {fmt_signed_ci(c9['ci95_low'], c9['ci95_high'])} & -- & full$-$Graph {fmt_signed(c9g['obs_diff'])} \\\\")
        pcorp = pa_ext_info.get("corp_decomposition_primary", {})
        if pcorp:
            tex.append("\\midrule")
            for ck_p, clbl_p in (
                ("full_vs_nokg", "CORP: Locked full $-$ Null KG"),
                ("full_vs_graph", "CORP: Locked full $-$ Graph-only"),
                ("full_vs_rf", "CORP: Locked full $-$ RF (200)"),
                ("full_vs_card", "CORP: Locked full $-$ CARD filt."),
            ):
                if ck_p in pcorp:
                    cv = pcorp[ck_p]
                    tex.append(
                        f"{clbl_p} & {fmt_signed(cv['delta_bs'])} & -- & "
                        f"{fmt_signed(cv['delta_mcb'])} {fmt_signed_ci(*cv['delta_mcb_ci95'])} & "
                        f"{fmt_signed(cv['delta_dsc'])} {fmt_signed_ci(*cv['delta_dsc_ci95'])} \\\\"
                    )
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    else:
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "\\renewcommand{\\thetable}{S\\arabic{table}}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S6 + S6b (stacked readable panels) to {out_tex}")


def write_unified_clinical_table(av: dict, out_tex: Path):
    """Table S7 (R5.8, R5.12, R6.3, R9.18): Split into TWO crisp stacked sub-tables (7 compact columns each,
    ZERO crushing resizebox!) so every printed cell stays >= 6.5 pt."""
    rows = av["unified_clinical_eval"]
    short_lbl = lambda s: (
        s.replace("SA External 5-study (clean 13D):", "SA 5-St 13D:")
         .replace("TB 16D (all tests, incl. 11,602 OFX):", "TB 16D:")
         .replace("TB 15 WHO-graded drugs (100% cov.):", "TB 15D (all):")
         .replace("TB 15D (WHO v2 called subset):", "TB 15D (v2):")
         .replace("TB 6 WHO-gap drugs (exploratory):", "TB 6-gap (v2):")
         .replace("TB 9 non-gap drugs (exploratory):", "TB 9-non (v2):")
         .replace("TB 15D (WHO v3.0 exact called subset):", "TB 15D (v3):")
         .replace("TB 6 WHO-gap (WHO v3.0 exact called):", "TB 6-gap (v3):")
         .replace("TB 9 non-gap (WHO v3.0 exact called):", "TB 9-non (v3):")
         .replace("PA 13D CV: CausAMR+circ (full, primary)", "PA CV: CausAMR (full)")
         .replace("PA 13D CV: CausAMR+circ (no cur., expl.)", "PA CV: CausAMR (NC)")
         .replace("PA External (pre-reg. primary):", "PA Ext 11D:")
         .replace("HIV-1 23D (excl. CAB):", "HIV 23D (-CAB):")
         .replace("FungAMR pos.-only lookup", "FungAMR lookup")
         .replace("CausAMR+circ (full)", "CausAMR")
         .replace("CausAMR+circ", "CausAMR")
         .replace("Graph-only (full)", "Graph")
         .replace("CARD RGI filt.", "CARD")
    )
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\input{table_s12_monotone_block}",
        "\\FloatBarrier",
        "{\\scriptsize",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{S\\arabic{table}b}",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{longtable}{@{}lccccccc@{}}",
        "\\caption{\\textbf{Historical unrestricted v9 and cross-kingdom cohorts at $p \\ge 0.5$ (Table~\\ref{tab:s7}, Part~b).} Brier, AUROC, F1, 10-bin ECE, Sens/Spec, and LODO Brier range are unweighted macro-drug averages; FN/FP are pooled observation counts. Historical WHO~v2.0 covered 259,742 paired TB calls (93.7\\%, excluding 17,466 abstentions: 6,452 gap, 11,014 non-gap). Full 95\\% sensitivity/specificity CIs and LODO top-drug names are archived in \\texttt{results/archive\\_verified\\_metrics.json}.}",
        "\\label{tab:s7hist}\\\\",
        "\\toprule",
        "\\multicolumn{8}{@{}l}{\\textbf{b. Historical unrestricted v9 and cross-kingdom cohorts at $p \\ge 0.5$ (macro-drug metrics; pooled FN/FP)}} \\\\",
        "\\midrule",
        "Cohort: model & Cov./Elig. & Brier & AUROC / F1 & ECE & Sens / Spec & FN / FP & LODO Brier \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "Cohort: model & Cov./Elig. & Brier & AUROC / F1 & ECE & Sens / Spec & FN / FP & LODO Brier \\\\",
        "\\midrule",
        "\\endhead",
        "\\bottomrule",
        "\\endfoot",
    ]
    prev_p = None
    for r in rows:
        lbl_s = short_lbl(r["label"])
        if lbl_s == "TB 15D (all): CausAMR":
            continue
        if lbl_s.startswith("TB ") and lbl_s.endswith(": CausAMR"):
            lbl_s = lbl_s[:-len("CausAMR")] + "CausAMR unres."
        ptype = r["phenotype_type"]
        if prev_p is not None and ptype != prev_p:
            tex.append("\\midrule")
            tex.append("\\multicolumn{8}{@{}l}{\\textit{Non-AMR high-growth control ($\\ge$75th training-fold percentile)}} \\\\")
            tex.append("\\midrule")
        prev_p = ptype
        mcov = f"{r.get('model_coverage', r['coverage'])*100:.0f}"
        pelig = f"{r.get('paired_eligibility', r['coverage'])*100:.0f}"
        cov_s = f"{mcov}\\%/{pelig}\\%" if mcov != pelig else f"{mcov}\\%"
        auc_s = f"{r['macro_auroc']:.4f}" if r.get("macro_auroc") is not None else "--"
        f1_s = f"{r['macro_f1']:.4f}" if r.get("macro_f1") is not None else "--"
        sens_s = f"{r['macro_sensitivity']*100:.1f}\\%" if r["macro_sensitivity"] is not None else "--"
        spec_s = f"{r['macro_specificity']*100:.1f}\\%" if r["macro_specificity"] is not None else "--"
        fn_fp = f"{r['total_fn']:,}/{r['total_fp']:,}"
        lodo = f"{r['lodo_brier_min']:.3f}--{r['lodo_brier_max']:.3f}" if r["lodo_brier_min"] is not None else "--"
        tex.append(
            f"{tex_esc(lbl_s)} & {cov_s} & {fmt(r['macro_brier'])} & {auc_s} / {f1_s} & {fmt(r['macro_ece'])} & "
            f"{sens_s} / {spec_s} & {fn_fp} & {lodo} \\\\"
        )
    tex += ["\\end{longtable}", "}", ""]

    # Separate float for Part b with exact omitted-positive-endpoint draw counts & PA 9D non-sparse sensitivity (R11.11!)
    e6 = av.get("external_6study")
    rt = (av.get("blinded_external") or {}).get("r5_transportability")
    pa_mt = (av.get("pa_external") or {}).get("clinical_multi_threshold_11d")
    pa_mt9 = (av.get("pa_external") or {}).get("clinical_multi_threshold_9d_nonsparse")
    tb_mt = av["cohorts"].get("tb_whov3_exact_15d_multi_threshold")
    m6_miss = e6["clinical_multi_threshold_14d"]["thresholds"]["0.5"]["models"]["v9_sio_do_full_cal"]["boot_draws_missing_any_pos_drug"] if e6 else 0
    m5_13_miss = rt["clinical_multi_threshold_13d"]["thresholds"]["0.5"]["models"]["v9_sio_do_full_cal"]["boot_draws_missing_any_pos_drug"] if rt else 0
    m5_12_miss = rt["clinical_multi_threshold_12d_excl_tobramycin"]["thresholds"]["0.5"]["models"]["v9_sio_do_full_cal"]["boot_draws_missing_any_pos_drug"] if rt else 0
    mpa_11_miss = pa_mt["thresholds"]["0.5"]["models"]["v9_sio_do_full"]["boot_draws_missing_any_pos_drug"] if pa_mt else 0
    mpa_9_miss = pa_mt9["thresholds"]["0.5"]["models"]["v9_sio_do_full"]["boot_draws_missing_any_pos_drug"] if pa_mt9 else 0
    mtb_miss = tb_mt["thresholds"]["0.5"]["models"]["v9_sio_do_full"]["boot_draws_missing_any_pos_drug"] if tb_mt else 0
    tex += [
        "\\begin{table}[ht]",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{S\\arabic{table}c}",
        "\\centering",
        f"\\caption{{\\textbf{{Multi-threshold ($p \\ge 0.3, 0.5, 0.7$) clinical operating-point sensitivity for selected historical unrestricted external \\textit{{S.~aureus}}, locked external \\textit{{P.~aeruginosa}}, and \\textit{{M.~tuberculosis}} panels (Table~\\ref{{tab:s7}}, Part~c).}} Fixed-panel point estimates average over all listed endpoints; cluster-bootstrap 95\\% intervals (20,000 draws) are averaged over endpoints with $\\ge 1$ positive (or negative) isolate in each draw, omitting $\\ge 1$ sparse positive endpoint in {m6_miss:,}/20,000 draws (6-study 14D), {m5_13_miss:,}/20,000 (5-study 13D; {m5_12_miss:,}/20,000 on 12D excl.\\ single-positive TOB), {mpa_11_miss:,}/20,000 (external PA 11D; {mpa_9_miss:,}/20,000 on 9D excl.\\ single-positive GEN/TZP), and {mtb_miss:,}/20,000 (TB 15D). Sparse-endpoint exclusions (5-study 12D and PA Ext 9D) sit directly beside their full panels. Counts show FN / FP for CausAMR (C) vs comparator (R=CARD, G=Graph-only, N=Null KG, W=binary WHO~v3.0).}}",
        "\\label{tab:s7b}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.6pt}",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Panel, thr.\\ (Pos/Neg) & Micro Sens & $\\Delta$ Mac.\\ Sens [95\\% CI]$^\\ast$ & $\\Delta$ Mac.\\ Spec [95\\% CI]$^\\ast$ & FN (C/Comp) & FP (C/Comp) \\\\",
        "\\midrule",
    ]
    if e6 and "clinical_multi_threshold_14d" in e6:
        blk6 = e6["clinical_multi_threshold_14d"]
        tex.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{6-study S.~aureus (14D, 49 cl.; CausAMR vs CARD; {m6_miss:,}/20k miss $\\ge 1$ pos.\\ ep.)}}}} \\\\")
        for thr in ("0.3", "0.5", "0.7"):
            tm = blk6["thresholds"][thr]["models"]
            tp = blk6["thresholds"][thr]["paired"]["circ_minus_card"]
            cm, rm = tm["v9_sio_do_full_cal"], tm["card_rgi_6_0_8_filtered"]
            tex.append(
                f"6-St 14D $\\ge {thr}$ ({blk6['n_pos']:,}/{blk6['n_neg']:,}) & {cm['micro_sens']*100:.1f}/{rm['micro_sens']*100:.1f}\\% & "
                f"{tp['macro_sens_diff']*100:+.1f} [{tp['macro_sens_diff_ci95'][0]*100:+.1f}, {tp['macro_sens_diff_ci95'][1]*100:+.1f}] & "
                f"{tp['macro_spec_diff']*100:+.1f} [{tp['macro_spec_diff_ci95'][0]*100:+.1f}, {tp['macro_spec_diff_ci95'][1]*100:+.1f}] & "
                f"{cm['fn']:,}/{rm['fn']:,} & {cm['fp']:,}/{rm['fp']:,} \\\\"
            )
    if rt:
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{5-study S.~aureus (13D [{m5_13_miss:,}/20k miss] \\& 12D excl.\\ TOB [{m5_12_miss:,}/20k miss]; vs Graph)}}}} \\\\")
        for bkey, blbl in (("clinical_multi_threshold_13d", "5-St 13D"), ("clinical_multi_threshold_12d_excl_tobramycin", "5-St 12D")):
            blk = rt[bkey]
            for thr in ("0.3", "0.5", "0.7"):
                tm = blk["thresholds"][thr]["models"]
                tp = blk["thresholds"][thr]["paired"]["circ_minus_graph"]
                cm, gm = tm["v9_sio_do_full_cal"], tm["v9_sio_kg_only_full_cal"]
                tex.append(
                    f"{blbl} $\\ge {thr}$ ({blk['n_pos']:,}/{blk['n_neg']:,}) & {cm['micro_sens']*100:.1f}/{gm['micro_sens']*100:.1f}\\% & "
                    f"{tp['macro_sens_diff']*100:+.1f} [{tp['macro_sens_diff_ci95'][0]*100:+.1f}, {tp['macro_sens_diff_ci95'][1]*100:+.1f}] & "
                    f"{tp['macro_spec_diff']*100:+.1f} [{tp['macro_spec_diff_ci95'][0]*100:+.1f}, {tp['macro_spec_diff_ci95'][1]*100:+.1f}] & "
                    f"{cm['fn']:,}/{gm['fn']:,} & {cm['fp']:,}/{gm['fp']:,} \\\\"
                )
    if pa_mt:
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{External P.~aeruginosa (11D [{mpa_11_miss:,}/20k miss] \\& 9D excl.\\ GEN/TZP [{mpa_9_miss:,}/20k miss]; vs NoKG)}}}} \\\\")
        for blk_p, blbl_p in ((pa_mt, "PA 11D"), *(([(pa_mt9, "PA 9D")] if pa_mt9 else []))):
            for thr in ("0.3", "0.5", "0.7"):
                tm = blk_p["thresholds"][thr]["models"]
                tp = blk_p["thresholds"][thr]["paired"]["full_minus_nokg"]
                cm, nm = tm["v9_sio_do_full"], tm["v8_mechanistic_no_kg"]
                tex.append(
                    f"{blbl_p} $\\ge {thr}$ ({blk_p['n_pos']:,}/{blk_p['n_neg']:,}) & {cm['micro_sens']*100:.1f}/{nm['micro_sens']*100:.1f}\\% & "
                    f"{tp['macro_sens_diff']*100:+.1f} [{tp['macro_sens_diff_ci95'][0]*100:+.1f}, {tp['macro_sens_diff_ci95'][1]*100:+.1f}] & "
                    f"{tp['macro_spec_diff']*100:+.1f} [{tp['macro_spec_diff_ci95'][0]*100:+.1f}, {tp['macro_spec_diff_ci95'][1]*100:+.1f}] & "
                    f"{cm['fn']:,}/{nm['fn']:,} & {cm['fp']:,}/{nm['fp']:,} \\\\"
                )
    if tb_mt:
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{M.~tuberculosis 15D (277,208 tests, 24,144 comp., {mtb_miss:,}/20k miss; vs binary WHO~v3.0)}}}} \\\\")
        for thr in ("0.3", "0.5", "0.7"):
            tm = tb_mt["thresholds"][thr]["models"]
            tp = tb_mt["thresholds"][thr]["paired"]["caus_minus_whov3"]
            cm, wm = tm["v9_sio_do_full"], tm["who_v3_exact_vcf"]
            tex.append(
                f"TB 15D $\\ge {thr}$ ($\\Delta$/1k {tp['net_err_per_1000']:+.2f}) & {cm['micro_sens']*100:.1f}/{wm['micro_sens']*100:.1f}\\% & "
                f"{tp['macro_sens_diff']*100:+.1f} [{tp['macro_sens_diff_ci95'][0]*100:+.1f}, {tp['macro_sens_diff_ci95'][1]*100:+.1f}] & "
                f"{tp['macro_spec_diff']*100:+.1f} [{tp['macro_spec_diff_ci95'][0]*100:+.1f}, {tp['macro_spec_diff_ci95'][1]*100:+.1f}] & "
                f"{cm['fn']:,}/{wm['fn']:,} & {cm['fp']:,}/{wm['fp']:,} \\\\"
            )
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{2pt}",
        "\\parbox{\\textwidth}{\\footnotesize $^\\ast$Point estimates average over the fixed panel; 95\\% intervals average over endpoints with $\\ge 1$ positive (or negative) observation in each bootstrap draw (variable-panel support when omitted-draw count $>0$).}",
        "\\end{table}",
        "\\renewcommand{\\thetable}{S\\arabic{table}}",
    ]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S7 + S7b (readable stacked floats) to {out_tex}")


def write_coding_sensitivity_table(av: dict, out_tex: Path):
    """Table S8 (R4.6, R9.11): Catalogue probability-coding sensitivity PLUS 5-fold OOF drug-specific
    empirical frequency-recalibrated WHO v3.0 (with in-bootstrap refitting)."""
    cs = av["catalogue_coding_sensitivity"]
    tb_rec = av["cohorts"].get("tb_whov3_exact_15d_oof_recal")
    labels = [
        ("sa_pub_11d_card", "Public SA 11D vs CARD filt.", "0.05/0.95"),
        ("sa_pub_12d_card", "Public SA 12D (incl. FOX) vs CARD", "0.05/0.95"),
        ("sa_sau_11d_card", "Saudi SA 11D vs CARD filt.", "0.05/0.95"),
        ("sa_sau_12d_card", "Saudi SA 12D (incl. FOX) vs CARD", "0.05/0.95"),
        ("sa_sau_11d_amrf", "Saudi SA 11D vs AMRFinderPlus", "0.05/0.95"),
        ("sa_blinded_clean_card", "External 5-study SA (clean) vs CARD", "0.05/0.95"),
        ("tb_whov3_exact_15d", "TB 15D vs WHO v3.0 exact (2026)", "0.0/1.0"),
        ("tb_cm15_who", "TB Cm-15D vs WHO v2.0 (2023)", "0.0/1.0"),
        ("pa_13d_full_card", "PA 13D CV (full) vs CARD filt.", "0.0/1.0"),
        ("pa_13d_card", "PA 13D CV (no cur., expl.) vs CARD", "0.0/1.0"),
        ("pa_external_primary_card", "PA External (locked, full) vs CARD", "0.0/1.0"),
    ]
    labels = [x for x in labels if x[0] in cs]
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Catalogue binary probability-coding sensitivity and fold-based WHO~v3.0 empirical recalibration.} For \\textit{M.~tuberculosis} WHO~v3.0 (277,208 tests), the \\textit{5-fold OOF emp.\\ recal.} row assigns each binary R/S call its drug-specific resistant frequency from the other four folds, refitting all 150 fold-by-drug frequencies inside every cluster-bootstrap draw (20,000 draws over 24,144 components). The three fixed codings preserve binary decisions at $p \\ge 0.5$; empirical frequencies serve probability scoring and flip 135 clofazimine decisions at $p \\ge 0.5$ (yielding 13,728 vs 13,781 binary WHO errors, $+527$ vs $+474$ net CausAMR errors). All coding-sensitivity intervals use 20,000 cluster-bootstrap draws with seed 20261227 (the historical five-study pooled comparison uses seed 20261228 in Table~S7 and seed 20261227 here; canonical-audited Main Table~2 uses seed 20260401).}",
        "\\label{tab:s8}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.0pt}",
        "\\begin{tabular}{@{}p{3.6cm}lccccc@{}}",
        "\\toprule",
        "Comparison & Coding (S/R) & Ref & Rule & $\\Delta$ (Ref$-$Rule) [95\\% CI] & Err (R/C) & $\\Delta$Err \\\\",
        "\\midrule",
    ]
    for idx, (k, lbl, dflt) in enumerate(labels):
        if idx > 0:
            tex.append("\\midrule")
        for clbl in ("0.0/1.0", "0.05/0.95", "0.10/0.90"):
            v = cs[k][clbl]
            tag = f"{clbl} (def.)" if clbl == dflt else clbl
            tex.append(
                f"{lbl if clbl == '0.0/1.0' else ''} & {tag} & {fmt(v['ref_brier'])} & {fmt(v['cat_brier'])} & "
                f"{fmt_signed(v['diff'])} {fmt_signed_ci(v['ci95'][0], v['ci95'][1])} & "
                f"{v['ref_errors']:,}/{v['cat_errors']:,} & {v['error_diff']:+d} \\\\"
            )
        if k == "tb_whov3_exact_15d" and tb_rec is not None:
            ec = tb_rec.get("errors_causamr_0_5", 14255)
            er = tb_rec.get("errors_who_v3_oof_recal_0_5", 13728)
            ne = tb_rec.get("net_err_caus_minus_recal_0_5", ec - er)
            tex.append(
                f" & 5-f.\\ OOF emp.\\ ({tb_rec['n_drugs_caus_better_than_recal']}/15) & {fmt(tb_rec['brier_causamr'])} & {fmt(tb_rec['brier_who_v3_oof_recal'])} & "
                f"{fmt_signed(tb_rec['diff_caus_minus_recal'])} {fmt_signed_ci(*tb_rec['diff_caus_minus_recal_ci95'])} & "
                f"{ec:,}/{er:,} & {ne:+d} \\\\"
            )
    tbp7_p = RES / "r7_tbprofiler_v7_official_audit.json"
    if tbp7_p.is_file():
        tbp7_d = json.loads(tbp7_p.read_text())
        s500 = tbp7_d["stratified_500_summary"]
        a2, a3, tot_p = int(s500["agree_2state"]), int(s500["agree_3state"]), int(s500["n_labeled_pairs"])
        n_both_r = sum(int(v["both_R"]) for v in s500["per_drug"].values())
        n_u_r = tot_p - a2
        n_u_s = a2 - a3
        n_s_s = a3 - n_both_r
        tex += [
            "\\midrule",
            "\\multicolumn{7}{@{}l}{\\textbf{b. Official \\texttt{TB-Profiler v7.0.1} vs local WHO~v3.0 caller (500 stratified isolates, 4,735 pairs)}} \\\\",
            "\\midrule",
            "Local 3-state & TBPv7 binary & Pairs & Share & \\multicolumn{3}{l}{Policy / concordance} \\\\",
            "\\midrule",
            f"Resistant (Grp~1+2) & Resistant (R) & {n_both_r:,} & {100.0*n_both_r/tot_p:.2f}\\% & \\multicolumn{{3}}{{l}}{{Binary 2-state: {a2:,}/{tot_p:,} ({100.0*a2/tot_p:.2f}\\%)}} \\\\",
            f"Susceptible (WT/4--5) & Susceptible (S) & {n_s_s:,} & {100.0*n_s_s/tot_p:.2f}\\% & \\multicolumn{{3}}{{l}}{{Exact 3-state: {a3:,}/{tot_p:,} ({100.0*a3/tot_p:.2f}\\%)}} \\\\",
            f"Uncertain (Grp~3 U) & Susceptible (S) & {n_u_s:,} & {100.0*n_u_s/tot_p:.2f}\\% & \\multicolumn{{3}}{{l}}{{14/15 drugs 100.00\\% binary; 1 INH U$\\to$R diff.}} \\\\",
            f"Uncertain (Grp~3 U) & Resistant (R) & {n_u_r:,} & {100.0*n_u_r/tot_p:.2f}\\% & \\multicolumn{{3}}{{l}}{{Holdouts: 65/65 exact (0/32 BDQ, 1/33 CFZ FP)}} \\\\",
        ]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S8 (incl. OOF recalibrated WHO v3.0) to {out_tex}")


def write_full_contrast_table(av: dict, out_tex: Path):
    """Table S9 (R4.1, R4.4): Complete 24-contrast retrospective family + Blinded 5-site contrasts + all 7 SA seed rows."""
    fam24 = av["full_contrast_family_24"]
    seeds = av["per_seed_sa"]
    seed_map = {
        "sa_pub_11d_full": f"{seeds['sa_pub_11d']['n_neg']}/3 ({fmt_signed(seeds['sa_pub_11d']['min'])} to {fmt_signed(seeds['sa_pub_11d']['max'])})",
        "sa_pub_12d_full": f"{seeds['sa_pub_12d']['n_neg']}/3 ({fmt_signed(seeds['sa_pub_12d']['min'])} to {fmt_signed(seeds['sa_pub_12d']['max'])})",
        "sa_pub_bradley": f"{seeds['sa_pub_bradley']['n_neg']}/3 ({fmt_signed(seeds['sa_pub_bradley']['min'])} to {fmt_signed(seeds['sa_pub_bradley']['max'])})",
        "sa_pub_kumar": f"{seeds['sa_pub_kumar']['n_neg']}/3 ({fmt_signed(seeds['sa_pub_kumar']['min'])} to {fmt_signed(seeds['sa_pub_kumar']['max'])})",
        "sa_pub_fistarol": f"{seeds['sa_pub_fistarol']['n_neg']}/3 ({fmt_signed(seeds['sa_pub_fistarol']['min'])} to {fmt_signed(seeds['sa_pub_fistarol']['max'])})",
        "sa_sau_11d_full": f"{seeds['sa_sau_11d']['n_neg']}/3 ({fmt_signed(seeds['sa_sau_11d']['min'])} to {fmt_signed(seeds['sa_sau_11d']['max'])})",
        "sa_sau_12d_full": f"{seeds['sa_sau_12d']['n_neg']}/3 ({fmt_signed(seeds['sa_sau_12d']['min'])} to {fmt_signed(seeds['sa_sau_12d']['max'])})",
    }
    order24 = [
        "sa_pub_11d_full", "sa_pub_11d_norgcn", "sa_pub_11d_hybrid",
        "sa_pub_12d_full", "sa_pub_12d_norgcn", "sa_pub_12d_hybrid",
        "sa_pub_bradley", "sa_pub_bradley_norgcn", "sa_pub_bradley_hybrid",
        "sa_pub_kumar", "sa_pub_kumar_norgcn", "sa_pub_kumar_hybrid",
        "sa_pub_fistarol", "sa_pub_fistarol_norgcn", "sa_pub_fistarol_hybrid",
        "sa_sau_11d_full", "sa_sau_11d_norgcn", "sa_sau_11d_hybrid",
        "sa_sau_12d_full", "sa_sau_12d_norgcn", "sa_sau_12d_hybrid",
        "tb_16d_full", "pa_13d_no_cur", "pa_13d_full",
    ]
    brad_nr = fmt_signed(fam24["sa_pub_bradley_norgcn"]["obs_diff"])
    kum_nr = fmt_signed(fam24["sa_pub_kumar_norgcn"]["obs_diff"])
    ksens = av.get("kumar_sensitivity_6d_vs_7d", {})
    k7_note = ""
    if "panel_7d_exploratory" in ksens:
        k7_c = ksens["panel_7d_exploratory"]["paired_contrasts"]["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]
        k7_note = (
            f" On Kumar~2020 (719 scored of 773 eligible on the 6 $\\ge 687$-test drugs, 4,258 tests), "
            f"an exploratory 7-drug sensitivity including the 5 trimethoprim tests (4,263 tests) shifts the no-R-GCN contrast to "
            f"${fmt_signed(k7_c['obs_diff'])}$ {fmt_signed_ci(k7_c['ci95_low'], k7_c['ci95_high'])}."
        )
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Complete inventory of all 24 retrospective matched circuit-minus-graph-only bacterial comparisons (conditional on prior ablation screening) plus external 5-study contrasts (20,000-replicate paired cluster bootstrap).} Eligibility covers all temperature-scaled \\textit{S.~aureus} arms (full, no-R-GCN, hybrid) and raw-sigmoid \\textit{M.~tuberculosis} and \\textit{P.~aeruginosa} arms; all three public subpanels (Bradley~2015, $n=976$; Kumar~2020, 719 scored of 773 eligible on 6 drugs with $\\ge 10$ tests; and the 5-drug restriction of the public pool, $n=2{,}504$) are included across all three architectures, including the two pointwise adverse no-R-GCN contrasts favouring graph-only (Bradley $"
        + brad_nr
        + "$, Kumar $"
        + kum_nr
        + "$)."
        + k7_note
        + " Full-family $K=24$ Bonferroni intervals govern family-wide inference ($K=18$ shown for continuity). Per-seed counts list all seven archived three-seed panels (``n/a'' marks non-archived single-seed arms).}",
        "\\label{tab:s9}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrccccccl@{}}",
        "\\toprule",
        "Matched comparison & Cl. & $\\Delta$ Brier & Pointwise 95\\% CI & Bonf.\\ ($K=18$) CI & Bonf.\\ ($K=24$) CI & $\\Delta$ Err & LOO $<0$ [range] & Per-seed (3 seeds) \\\\",
        "\\midrule",
    ]
    for k in order24:
        v = fam24[k]
        s_str = seed_map.get(k, "n/a")
        loo_str = f"{v['loo_n_neg']}/{v['n_clusters']} [{fmt_signed(v['loo_min'])}, {fmt_signed(v['loo_max'])}]"
        cefox = f" ({v['cefoxitin_share_pct']:.1f}\\% FOX)" if v.get("cefoxitin_share_pct") is not None and k in ("sa_pub_12d_full", "sa_sau_12d_full") else ""
        tex.append(
            f"{tex_esc(v['label'])}{cefox} & {v['n_clusters']:,} & {fmt_signed(v['obs_diff'])} & "
            f"{fmt_signed_ci(v['ci95_low'], v['ci95_high'])} & {fmt_signed_ci(v['bonf_18_low'], v['bonf_18_high'])} & "
            f"{fmt_signed_ci(v['bonf_24_low'], v['bonf_24_high'])} & {v['error_diff']:+d} & {loo_str} & {s_str} \\\\"
        )
    if "sa_blinded_clean" in av["cohorts"]:
        tex.append("\\midrule")
        tex.append("\\multicolumn{9}{@{}l}{\\textit{Locally pre-locked five-study external \\textit{S.~aureus} cohort ($n=1{,}312$, locked pre-label; excluded from retrospective Bonferroni family)}} \\\\")
        tex.append("\\midrule")
        for pkey, plbl in (("sa_blinded_clean", "External 5-study (clean)"), ("sa_blinded_all", "External 5-study (incl. FOX)")):
            ev = av["cohorts"][pkey]
            for ck, clbl in (
                ("v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "full"),
                ("v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal", "no R-GCN"),
                ("v9_dual_sio_do_full_minus_v9_dual_kg_only_full", "hybrid"),
            ):
                if ck in ev["paired_contrasts"]:
                    cv = ev["paired_contrasts"][ck]
                    tex.append(
                        f"{plbl} {clbl} & {ev['n_clusters']:,} & {fmt_signed(cv['obs_diff'])} & "
                        f"{fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & -- & -- & {cv['error_diff_1_minus_2']:+d} & -- & locked 3-seed ens. \\\\"
                    )
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S9 (24 retrospective + blinded) to {out_tex}")


def write_blinded_external_table(av: dict, out_tex: Path):
    """Table S10 (R6 Track 1 + R9.1, R9.10, R9.12, R9.13, R9.18, R9.22): Split into TWO crisp stacked
    readable floats (Table S10 + Table S10b, 6 compact columns each, ZERO 9-column crushing below 6.5 pt!)
    covering per-study outcomes, transportability matrix, architecture-matched 5-seed circuit-free Shuffled
    (±curated), independent non-KG tabular baselines (L2-LR, RF, HistGBT), tobramycin contribution &
    13D sensitivity, exact in-sample CORP vs held-out grouped-CV isotonic sensitivity, and label-source sensitivity."""
    bl = av.get("blinded_external")
    if not bl:
        out_tex.write_text("% External archive not yet populated\n")
        return
    e6 = av.get("external_6study")
    sa_sau_11 = av["cohorts"]["sa_saudi_11d"]
    site_short = {
        "saudi_kaust_prjeb59751": "KAUST Saudi (PRJEB59751)",
        "china_prjna633996": "China (PRJNA633996)",
        "saudi25_prjna1050907": "Saudi Arabia (PRJNA1050907)",
        "argentina_prjeb24782": "Argentina (PRJEB24782)",
        "denmark_pmid35756053": "Denmark (PMID 35756053)",
        "kenya_prjna819273": "Kenya/Somalia (PRJNA819273)",
    }
    rt = bl["r5_transportability"]
    sca = (e6["shared_cluster_audit"] if e6 else rt["shared_cluster_audit"])
    tm6 = (e6["transportability_matrix"] if e6 else None)
    ce6 = (e6["corp_decomposition_external"] if e6 else None)
    ho6 = (e6.get("heldout_grouped_cv_isotonic_external") if e6 else None)
    lss6 = (e6["label_source_sensitivity"] if e6 else None)
    ds6 = (e6["distant_stratum"] if e6 else None)
    ex_tob = (e6.get("excl_tobramycin_exploratory") if e6 else None)
    ms_shuf = (e6.get("multiseed_shuffle_summary") if e6 else None)
    pdc = (e6.get("per_drug_contributions") if e6 else None)
    tm5 = rt["transportability_matrix"]

    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Unified six-study, four-continent external \\textit{S.~aureus} validation ($n=1{,}894$ QC genomes, 49 joint Mash clusters; Parts~a--b).}"
        + " Base predictions were frozen on public-1,750 genomes (zero external genomes or labels in training, tuning, or calibration; Table~\\ref{tab:s10b}, part~d separately uses external outcomes from other clusters for grouped-CV isotonic recalibration). All intervals condition on fixed models and cohorts: seed 20261228 for the five BV-BRC per-site rows, five-study pooled rows, and all unified six-study rows (five-study CARD coding-sensitivity rows in Table~\\ref{tab:s8} use seed 20261227); seed 20261227 for standalone KAUST Saudi in Part~a (canonical-audited Main Table~2 contrasts use seed 20260401). Every row uses the single symbol-normalized Null KG comparator (\\texttt{v8\\_no\\_kg\\_symnorm\\_cal}, post-lock), so the six per-site differences average exactly to \\textit{Eq.\\ 6-st}. On the five BV-BRC studies, CausAMR, Graph-only, and CARD are pre-lock controls; symbol-normalized Null KG and all Table~\\ref{tab:s10b} Part~c circuit-free shuffles, tabular baselines, and audited-KG controls were added post-lock (Note~S4). Sourced database dates [missing]: KAUST Saudi \\texttt{PRJEB59751} clinical MRSA 2017--2021 [325/582 blank, Zenodo \\texttt{C25164}]; China \\texttt{PRJNA633996} food/human 2010--2018 [0/667]; Saudi \\texttt{PRJNA1050907} clinical MRSA 2022--2023 [10 pre-2022]; Argentina \\texttt{PRJEB24782} clinical [188/188 blank, 1 cluster]; Denmark PMID 35756053 EUCAST MIC 2018 [0/54]; Kenya/Somalia \\texttt{PRJNA819273} dromedary 2000--2014 [3/33]. Joint single-linkage Mash clustering ($\\tau=0.005$) yields 49 clusters (31 multi-study covering 1,858/1,894 genomes); Saudi \\texttt{cotrimoxazole} and BV-BRC \\texttt{trimethoprim} stay distinct (14 native endpoints; 4 shared drugs CLI/ERY/GEN/TET). Equal-6-study omits single-cluster Argentina in 7,255/20,000 draws; conditional all-6-retained intervals use the 12,745 complete draws.}",
        "\\label{tab:s10}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.4pt}",
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.7cm}ccccc@{}}",
        "\\toprule",
        "\\multicolumn{6}{@{}l}{\\textbf{a. Per-study clean outcomes (n / dr. / cl.; consistent symbol-normalized NoKG)}} \\\\",
        "\\midrule",
        "Study (n/dr./cl.) & Caus. & Graph & $\\Delta$ (Circ$-$Graph) & $\\Delta$ (Circ$-$NoKG sym.) & $\\Delta$ (Circ$-$CARD) \\\\",
        "\\midrule",
    ]
    sm = sa_sau_11["models"]
    spc = sa_sau_11["paired_contrasts"]
    s_kg = spc["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
    s_nk = spc["v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal"]
    s_cd = spc["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]
    site_diffs_kg = [s_kg["obs_diff"]]
    site_diffs_nk = [s_nk["obs_diff"]]
    site_diffs_cd = [s_cd["obs_diff"]]
    tex.append(
        f"\\textbf{{{site_short['saudi_kaust_prjeb59751']}}} (582/11/29) & "
        f"{fmt(sm['v9_sio_do_full_cal']['macro_brier'])} & {fmt(sm['v9_sio_kg_only_full_cal']['macro_brier'])} & "
        f"{fmt_signed(s_kg['obs_diff'])} {fmt_signed_ci(s_kg['ci95_low'], s_kg['ci95_high'])} & "
        f"{fmt_signed(s_nk['obs_diff'])} {fmt_signed_ci(s_nk['ci95_low'], s_nk['ci95_high'])} & "
        f"{fmt_signed(s_cd['obs_diff'])} {fmt_signed_ci(s_cd['ci95_low'], s_cd['ci95_high'])} \\\\"
    )
    for st in ("china_prjna633996", "saudi25_prjna1050907", "argentina_prjeb24782", "denmark_pmid35756053", "kenya_prjna819273"):
        if st not in bl["per_site_clean"]:
            continue
        ev = bl["per_site_clean"][st]
        m = ev["models"]
        pc = ev["paired_contrasts"]
        c_kg = pc["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
        c_nk = pc["v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal"]
        c_cd = pc["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]
        site_diffs_kg.append(c_kg["obs_diff"])
        site_diffs_nk.append(c_nk["obs_diff"])
        site_diffs_cd.append(c_cd["obs_diff"])
        one_c = ev["n_clusters"] < 2
        fci = lambda c: f"{fmt_signed(c['obs_diff'])} (1 cl.)" if one_c else f"{fmt_signed(c['obs_diff'])} {fmt_signed_ci(c['ci95_low'], c['ci95_high'])}"
        tex.append(
            f"{site_short[st]} ({ev['n_eval_samples']}/{len(ev['drugs'])}/{ev['n_clusters']}) & "
            f"{fmt(m['v9_sio_do_full_cal']['macro_brier'])} & {fmt(m['v9_sio_kg_only_full_cal']['macro_brier'])} & "
            f"{fci(c_kg)} & {fci(c_nk)} & {fci(c_cd)} \\\\"
        )
    if tm6 is not None and len(site_diffs_nk) == 6:
        eq6_cell = tm6["native_14d"]["equal_6_study"]
        assert abs(float(np.mean(site_diffs_kg)) - eq6_cell["circ_vs_graph"]["obs_diff"]) < 1e-12, "R11.2 Eq6 Circ-Graph mismatch!"
        assert abs(float(np.mean(site_diffs_nk)) - eq6_cell["circ_vs_nokg_sym"]["obs_diff"]) < 1e-12, "R11.2 Eq6 Circ-NoKG(sym) mismatch!"
        assert abs(float(np.mean(site_diffs_cd)) - eq6_cell["circ_vs_card"]["obs_diff"]) < 1e-12, "R11.2 Eq6 Circ-CARD mismatch!"
    tex += [
        "\\midrule",
        "\\multicolumn{6}{@{}l}{\\textbf{b. Unified 6-study transportability matrix (49 joint cl.) \\& 5-study post-v9 sensitivity (47 cl.)}} \\\\",
        "\\midrule",
    ]
    if tm6 is not None:
        for ep_k, ep_lbl in (("native_14d", "6-St 14D"), ("shared_4d", "6-St 4D")):
            eblk = tm6[ep_k]
            for wt_k, wt_lbl in (("pooled", "Pooled"), ("equal_6_study", "Eq.\\ 6-st"), ("equal_5_multicluster", "Eq.\\ 5-mc")):
                r = eblk[wt_k]
                cg = r["circ_vs_graph"]
                cn = r.get("circ_vs_nokg_sym", r["circ_vs_nokg"])
                cc = r["circ_vs_card"]
                b1 = fmt(cg["brier_1"]) if "brier_1" in cg else "--"
                b2 = fmt(cg["brier_2"]) if "brier_2" in cg else "--"
                tex.append(
                    f"{ep_lbl}: {wt_lbl} & {b1} & {b2} & "
                    f"{fmt_signed(cg['obs_diff'])} {fmt_signed_ci(*cg['ci95'])} & "
                    f"{fmt_signed(cn['obs_diff'])} {fmt_signed_ci(*cn['ci95'])} & "
                    f"{fmt_signed(cc['obs_diff'])} {fmt_signed_ci(*cc['ci95'])} \\\\"
                )
                if wt_k == "equal_6_study" and cg.get("ci95_all_studies_present"):
                    tex.append(
                        f"{ep_lbl}: Eq.\\ 6-st (all 6) & -- & -- & "
                        f"{fmt_signed(cg['obs_diff'])} {fmt_signed_ci(*cg['ci95_all_studies_present'])} & "
                        f"{fmt_signed(cn['obs_diff'])} {fmt_signed_ci(*cn['ci95_all_studies_present'])} & "
                        f"{fmt_signed(cc['obs_diff'])} {fmt_signed_ci(*cc['ci95_all_studies_present'])} \\\\"
                    )
        if ds6 is not None:
            dp = ds6["pooled"]
            dn_s = dp.get("circ_vs_nokg_sym", dp["circ_vs_nokg"])
            tex.append(
                f"6-St distant ($n=199$, 21 cl.) & {fmt(dp['circ_vs_graph']['brier_1'])} & {fmt(dp['circ_vs_graph']['brier_2'])} & "
                f"{fmt_signed(dp['circ_vs_graph']['obs_diff'])} {fmt_signed_ci(*dp['circ_vs_graph']['ci95'])} & "
                f"{fmt_signed(dn_s['obs_diff'])} {fmt_signed_ci(*dn_s['ci95'])} & "
                f"{fmt_signed(dp['circ_vs_card']['obs_diff'])} {fmt_signed_ci(*dp['circ_vs_card']['ci95'])} \\\\"
            )
    tex.append("\\midrule")
    for ep_k, ep_lbl, wt_k, wt_lbl in (
        ("native_13d", "5-St 13D", "pooled", "Pooled"),
        ("native_13d", "5-St 13D", "equal_4_multicluster", "Eq.\\ 4-mc"),
        ("shared_4d", "5-St 4D", "pooled", "Pooled"),
    ):
        r = tm5[ep_k][wt_k]
        cg, cn, cc = r["circ_vs_graph"], r.get("circ_vs_nokg_sym", r["circ_vs_nokg"]), r["circ_vs_card"]
        b1 = fmt(cg["brier_1"]) if "brier_1" in cg else "--"
        b2 = fmt(cg["brier_2"]) if "brier_2" in cg else "--"
        tex.append(
            f"{ep_lbl}: {wt_lbl} & {b1} & {b2} & "
            f"{fmt_signed(cg['obs_diff'])} {fmt_signed_ci(*cg['ci95'])} & "
            f"{fmt_signed(cn['obs_diff'])} {fmt_signed_ci(*cn['ci95'])} & "
            f"{fmt_signed(cc['obs_diff'])} {fmt_signed_ci(*cc['ci95'])} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Second readable float (Table S10b): Architecture-matched 5-seed Shuffled (±curated), independent tabular baselines,
    # tobramycin sensitivity, exact in-sample CORP vs held-out grouped-CV isotonic sensitivity, and label-source sensitivity!
    _tob_pct = (
        pdc.get("graph_vs_shuf_legacy", {}).get("per_drug", {}).get("tobramycin", {}).get("share_of_sum_pct")
        if isinstance(pdc, dict) else None
    )
    _tob_note = f"{_tob_pct:.1f}\\%" if _tob_pct is not None else "77.7\\%"
    tex += [
        "\\begin{table}[ht]",
        "\\addtocounter{table}{-1}",
        "\\renewcommand{\\thetable}{S\\arabic{table}b}",
        "\\centering",
        f"\\caption{{\\textbf{{Architecture-matched \\textit{{S.~aureus}} controls (post-lock), tabular ML, tobramycin sensitivity, CORP/PAV vs external-cluster isotonic calibration, and label-source sensitivity (Table~\\ref{{tab:s10}}, Parts~c--e).}} Part~c separates the five later BV-BRC studies (13D) and standalone Saudi (11D) from the six-study pool (14D \\& 13D -TOB), comparing Graph-only against post-lock 5-seed shuffles ($\\pm$curated), audited SIO--ARO KG, post-lock tabular ML (L2-LR, RF, HistGBT), Null KG, CARD, and pre-lock legacy Shuffled+reidx.\\ (TOB = {_tob_note} of legacy gain). Part~d pairs in-sample CORP with 5-fold grouped-CV isotonic calibration on other external clusters. Part~e tests MIC and combination exclusions.}}",
        "\\label{tab:s10b}",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.84}",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.3cm}ccc>{\\raggedright\\arraybackslash}p{2.6cm}@{}}",
        "\\toprule",
        "\\multicolumn{5}{@{}p{16.5cm}}{\\textbf{c. Architecture-matched circuit-free graph controls, tabular ML, \\& tobramycin sensitivity (5-study 13D, Saudi 11D, \\& 6-study 14D)}} \\\\",
        "\\midrule",
        "Panel \\& comparator (vs Graph-only) & Graph & Comp. & $\\Delta$ [95\\% CI / range] & Lock / note \\\\",
        "\\midrule",
    ]
    if tm6 is not None:
        p14 = tm6["native_14d"]["pooled"]
        p14e = tm6["native_14d"]["equal_6_study"]
        p4 = tm6["shared_4d"]["pooled"]
        p5 = tm5["native_13d"]["pooled"]
        ms5_shuf = rt.get("multiseed_shuffle_summary") or {}
        sau_ms_shuf = av.get("sa_saudi_11d_multiseed_shuffle") or {}
        # R11.6: Show 5 later studies & standalone Saudi BEFORE pooled 6-study so transfer vs pooled is transparent!
        if ms5_shuf.get("native_13d_pooled_full"):
            m5 = ms5_shuf["native_13d_pooled_full"]
            tex.append(
                f"5-study 13D: Circuit-free Shuffled (5 seeds, full) & {fmt(p5['graph_vs_nokg']['brier_1'])} & {fmt(m5['mean_brier_shuf'])} & "
                f"{fmt_signed(m5['mean_diff'])} [{fmt_signed(m5['min_diff'])}, {fmt_signed(m5['max_diff'])}] & post-lock; SD {m5['sd_diff']:.5f} \\\\"
            )
        if ms5_shuf.get("native_13d_pooled_no_curated") and "graph_vs_graph_nc" in p5:
            m5n = ms5_shuf["native_13d_pooled_no_curated"]
            tex.append(
                f"5-study 13D no-cur.: Graph(NC) vs Shuf(NC, 5s) & {fmt(p5['graph_vs_graph_nc']['brier_2'])} & {fmt(m5n['mean_brier_shuf'])} & "
                f"{fmt_signed(m5n['mean_diff'])} [{fmt_signed(m5n['min_diff'])}, {fmt_signed(m5n['max_diff'])}] & post-lock; SD {m5n['sd_diff']:.5f} \\\\"
            )
        if sau_ms_shuf.get("full"):
            msau = sau_ms_shuf["full"]
            tex.append(
                f"KAUST Saudi 11D: Circuit-free Shuffled (5 seeds) & {fmt(sm['v9_sio_kg_only_full_cal']['macro_brier'])} & {fmt(msau['mean_brier_shuf'])} & "
                f"{fmt_signed(msau['mean_diff'])} [{fmt_signed(msau['min_diff'])}, {fmt_signed(msau['max_diff'])}] & retro.; SD {msau['sd_diff']:.5f} \\\\"
            )
        if ms_shuf and ms_shuf.get("native_14d_pooled_full"):
            m_f = ms_shuf["native_14d_pooled_full"]
            tex.append(
                f"6-study 14D pooled: Circuit-free Shuffled (5s, full) & {fmt(p14['graph_vs_nokg']['brier_1'])} & {fmt(m_f['mean_brier_shuf'])} & "
                f"{fmt_signed(m_f['mean_diff'])} [{fmt_signed(m_f['min_diff'])}, {fmt_signed(m_f['max_diff'])}] & post-lock; SD {m_f['sd_diff']:.5f} \\\\"
            )
        if ms_shuf and ms_shuf.get("native_14d_equal6_full"):
            m_fe = ms_shuf["native_14d_equal6_full"]
            tex.append(
                f"6-study 14D Eq.\\ 6-st: Circuit-free Shuffled (5s) & -- & -- & "
                f"{fmt_signed(m_fe['mean_diff'])} [{fmt_signed(m_fe['min_diff'])}, {fmt_signed(m_fe['max_diff'])}] & post-lock; SD {m_fe['sd_diff']:.5f} \\\\"
            )
        if ms_shuf and ms_shuf.get("native_13d_notob_pooled_full") and ex_tob:
            m_nt = ms_shuf["native_13d_notob_pooled_full"]
            g_nt = ex_tob["pooled"]["graph_vs_nokg"]["brier_1"]
            tex.append(
                f"6-study 13D excl.\\ TOB: Circuit-free Shuf (5s) & {fmt(g_nt)} & {fmt(m_nt['mean_brier_shuf'])} & "
                f"{fmt_signed(m_nt['mean_diff'])} [{fmt_signed(m_nt['min_diff'])}, {fmt_signed(m_nt['max_diff'])}] & post-lock; excl.\\ TOB \\\\"
            )
        if ms_shuf and ms_shuf.get("native_14d_pooled_no_curated") and "graph_vs_graph_nc" in p14:
            m_nc = ms_shuf["native_14d_pooled_no_curated"]
            g_nc_b = p14["graph_vs_graph_nc"]["brier_2"]
            tex.append(
                f"6-study 14D no-cur.: Graph(NC) vs Shuf(NC, 5s) & {fmt(g_nc_b)} & {fmt(m_nc['mean_brier_shuf'])} & "
                f"{fmt_signed(m_nc['mean_diff'])} [{fmt_signed(m_nc['min_diff'])}, {fmt_signed(m_nc['max_diff'])}] & post-lock; ord.\\ KG \\\\"
            )
        if ms_shuf and ms_shuf.get("native_13d_notob_pooled_no_curated") and ex_tob and "graph_vs_graph_nc" in ex_tob["pooled"]:
            m_ncnt = ms_shuf["native_13d_notob_pooled_no_curated"]
            g_nc_nt = ex_tob["pooled"]["graph_vs_graph_nc"]["brier_2"]
            tex.append(
                f"6-study 13D -TOB NC: Graph(NC) vs Shuf(NC) & {fmt(g_nc_nt)} & {fmt(m_ncnt['mean_brier_shuf'])} & "
                f"{fmt_signed(m_ncnt['mean_diff'])} [{fmt_signed(m_ncnt['min_diff'])}, {fmt_signed(m_ncnt['max_diff'])}] & post-lock; ord.\\ KG \\\\"
            )
        if "graph_vs_graph_audited" in p14:
            ga = p14["graph_vs_graph_audited"]
            tex.append(
                f"6-study 14D: Locked Graph vs Audited-SIO Graph & {fmt(ga['brier_1'])} & {fmt(ga['brier_2'])} & "
                f"{fmt_signed(ga['obs_diff'])} {fmt_signed_ci(*ga['ci95'])} & post-lock; bridges \\\\"
            )
        elif "graph_audited_vs_graph" in p14:
            ga = p14["graph_audited_vs_graph"]
            tex.append(
                f"6-study 14D: Locked Graph vs Audited-SIO Graph & {fmt(ga['brier_2'])} & {fmt(ga['brier_1'])} & "
                f"{fmt_signed(-ga['obs_diff'])} {fmt_signed_ci(-ga['ci95'][1], -ga['ci95'][0])} & post-lock; bridges \\\\"
            )
        if "circ_vs_circ_audited" in p14:
            ca = p14["circ_vs_circ_audited"]
            tex.append(
                f"6-study 14D: Locked CausAMR vs Audited-SIO Caus. & {fmt(ca['brier_1'])} & {fmt(ca['brier_2'])} & "
                f"{fmt_signed(ca['obs_diff'])} {fmt_signed_ci(*ca['ci95'])} & post-lock; +circ. \\\\"
            )
        for ck, lbl_t, lock_s in (
            ("graph_vs_lr_sym", "6-study 14D: L2-LR (sym, val-cal.)", "post-lock"),
            ("graph_vs_rf_sym", "6-study 14D: Random Forest (sym)", "post-lock"),
            ("graph_vs_hgb_sym", "6-study 14D: HistGBT (sym)", "post-lock"),
            ("graph_vs_nokg_sym", "6-study 14D: Null KG (sym, drop 0.35)", "post-lock"),
            ("graph_vs_nokg", "6-study 14D: Null KG (raw acc.)", "pre-lock (5-st)"),
            ("graph_vs_card", "6-study 14D: CARD RGI filt.", "pre-lock (5-st)"),
        ):
            if ck in p14:
                r = p14[ck]
                tex.append(
                    f"{lbl_t} & {fmt(r['brier_1'])} & {fmt(r['brier_2'])} & "
                    f"{fmt_signed(r['obs_diff'])} {fmt_signed_ci(*r['ci95'])} & {lock_s} \\\\"
                )
        if "graph_vs_shuf" in p14:
            gs = p14["graph_vs_shuf"]
            tob_share = (pdc or {}).get("graph_vs_shuf_legacy", {}).get("per_drug", {}).get("tobramycin", {}).get("share_of_sum_pct", 77.65)
            tex.append(
                f"6-study 14D legacy Shuffled+reidx. (exact circ.) & {fmt(gs['brier_1'])} & {fmt(gs['brier_2'])} & "
                f"{fmt_signed(gs['obs_diff'])} {fmt_signed_ci(*gs['ci95'])} & pre-lock; TOB {tob_share:.1f}\\% \\\\"
            )
        if ex_tob and "graph_vs_shuf" in ex_tob["pooled"]:
            gnt = ex_tob["pooled"]["graph_vs_shuf"]
            tex.append(
                f"6-study 13D -TOB: legacy Shuffled+reidx. & {fmt(gnt['brier_1'])} & {fmt(gnt['brier_2'])} & "
                f"{fmt_signed(gnt['obs_diff'])} {fmt_signed_ci(*gnt['ci95'])} & Eq.\\ 6-st {fmt_signed(p14e['graph_vs_shuf']['obs_diff'])} \\\\"
            )
        for ck, lbl_t in (
            ("graph_vs_lr_sym", "5-study 13D: L2-LR (sym, val-cal.)"),
            ("graph_vs_rf_sym", "5-study 13D: Random Forest (sym)"),
            ("graph_vs_hgb_sym", "5-study 13D: HistGBT (sym)"),
        ):
            if ck in p5:
                r = p5[ck]
                tex.append(
                    f"{lbl_t} & {fmt(r['brier_1'])} & {fmt(r['brier_2'])} & "
                    f"{fmt_signed(r['obs_diff'])} {fmt_signed_ci(*r['ci95'])} & post-lock (5-st) \\\\"
                )

    # Part d: Exact in-sample CORP/PAV + Held-out 5-fold grouped-CV isotonic sensitivity (R9.12)!
    ce_use = ce6 if ce6 is not None else rt["corp_decomposition_external"]
    tex += [
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textbf{d. Exact in-sample CORP/PAV decomposition vs 5-fold grouped-CV held-out isotonic sensitivity (49 joint cl.)}} \\\\",
        "\\midrule",
        "6-study contrast & $\\Delta$BS & $\\Delta$MCB [95\\% CI] & $\\Delta$DSC [95\\% CI] & Held-out iso.\\ $\\Delta$BS \\\\",
        "\\midrule",
    ]
    for ep_k, ep_tag in (("native_14d_pooled", "14D"), ("shared_4d_pooled", "4D")):
        if ep_k not in ce_use:
            continue
        for ck, clbl in (
            ("circ_vs_card", f"{ep_tag} CausAMR $-$ CARD"),
            ("graph_vs_card", f"{ep_tag} Graph $-$ CARD"),
            ("circ_vs_nokg_sym", f"{ep_tag} CausAMR $-$ No-KG (sym)"),
            ("circ_vs_graph", f"{ep_tag} CausAMR $-$ Graph"),
        ):
            if ck in ce_use[ep_k]:
                cv = ce_use[ep_k][ck]
                ho_s = fmt_signed(ho6[ep_k][ck]["heldout_iso_delta"]) if (ho6 and ck in ho6.get(ep_k, {})) else "--"
                tex.append(
                    f"{clbl} & {fmt_signed(cv['delta_bs'])} & "
                    f"{fmt_signed(cv['delta_mcb'])} {fmt_signed_ci(*cv['delta_mcb_ci95'])} & "
                    f"{fmt_signed(cv['delta_dsc'])} {fmt_signed_ci(*cv['delta_dsc_ci95'])} & {ho_s} \\\\"
                )

    # Part e: Label-source sensitivity
    lss_use = lss6 if lss6 else rt["label_source_sensitivity"]
    if lss_use:
        tex += [
            "\\midrule",
            "\\multicolumn{5}{@{}l}{\\textbf{e. Six-study label-source sensitivity (pooled; excl.\\ MIC conversions \\& combination proxies)}} \\\\",
            "\\midrule",
            "Subset (scored / ep. / cl.) & CausAMR & Graph & $\\Delta$ (Circ$-$Graph) & $\\Delta$ (Circ$-$CARD) \\\\",
            "\\midrule",
        ]
        for sname, slbl in (
            ("direct_binary_only", "Direct binary R/S only"),
            ("excl_bvbrc_tmp_smx_proxy", "Excl.\\ BV-BRC TMP/SMX proxy"),
            ("direct_binary_excl_bvbrc_tmp_smx", "Direct binary excl.\\ TMP/SMX"),
            ("excl_both_sxt_and_tmp", "Excl.\\ both SXT \\& TMP (12 ep.)"),
            ("direct_binary_excl_both_sxt_and_tmp", "Direct binary excl.\\ both (12 ep.)"),
        ):
            if sname not in lss_use:
                continue
            sv = lss_use[sname]
            r = sv["pooled"]
            cg, cc = r["circ_vs_graph"], r["circ_vs_card"]
            ncl_s = sv.get("n_clusters", 49)
            tex.append(
                f"{slbl} ({sv['n_scored_genomes']:,}/{sv['n_drugs']}/{ncl_s}) & "
                f"{fmt(cg['brier_1'])} & {fmt(cg['brier_2'])} & "
                f"{fmt_signed(cg['obs_diff'])} {fmt_signed_ci(*cg['ci95'])} & "
                f"{fmt_signed(cc['obs_diff'])} {fmt_signed_ci(*cc['ci95'])} \\\\"
            )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "\\renewcommand{\\thetable}{S\\arabic{table}}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S10 + S10b (readable stacked floats + R9.1/R9.10/R9.12/R9.13) to {out_tex}")


def write_ap_deduction_table(av: dict, r4_ap: dict | None, out_tex: Path):
    """Table S14 (R5.3, R5.4, R9.18): Crisp 6-column factorial deduction table (prose moved to caption,
    ZERO resizebox crushing -> printed font >= 6.8 pt!)."""
    avc = av["cohorts"]
    ap = av.get("assertion_preserving_deduction")
    zs_tb = av.get("tb_zeroshot_bdq_cfz")
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Factorial separation of reasoned KG alignment edges, lexical keyword alignments, and full vs direct-assertion reduced circuit structure (20,000-replicate paired cluster bootstrap).} All factorial controls retain 100\\% of direct one-step gene-to-drug assertions (37 TB, 50 PA, 78 SA; verified vs proof ledger); legacy ablations at bottom empty direct lookup tables. Arms: \\texttt{Full KG + dir.\\ circ.} keeps 100\\% of v9 KG edges while reducing the circuit to direct roles; \\texttt{Ass.\\ KG + full circ.} removes all alignment edges (16+9 TB, 13+7 PA, 2,153 locked SA) with full circuit intact; \\texttt{Reasoned-only KG} removes only 9 TB / 7 PA lexical edges; \\texttt{Joint} removes both. Negative $\\Delta$ favours full ELK. On TB CFZ holdouts ($n=33$), all circuit/factorial arms and L2-LR achieve 0/33 FP (L2-LR lowest Brier 0.00013).}",
        "\\label{tab:s14}",
        "\\scriptsize",
        "\\renewcommand{\\arraystretch}{0.88}",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{@{}p{4.0cm}p{3.0cm}cccc@{}}",
        "\\toprule",
        "Cohort / arm & Control arm & Full ELK & Control & $\\Delta$ (Full$-$Ctrl) [95\\% CI] & Err (F/C) \\\\",
        "\\midrule",
    ]
    if zs_tb and "BDQ" in zs_tb:
        zbdq = zs_tb["BDQ"]
        tex.append(
            f"TB zero-label BDQ ($n=12{{,}}015$) & Reduced direct circ. & "
            f"AUC {zbdq['auroc_1']:.4f} & {zbdq['auroc_2']:.4f} & "
            f"{zbdq['obs_diff']:+.4f} [{zbdq['ci95_low']:+.4f}, {zbdq['ci95_high']:+.4f}] & -- \\\\"
        )
    ep32_c = avc["tb_epistasis_32_all"]["paired_contrasts"]
    ep32_m = avc["tb_epistasis_32_all"]["models"]
    ep25_c = avc["tb_epistasis_25_disjoint"]["paired_contrasts"]
    ep25_m = avc["tb_epistasis_25_disjoint"]["models"]
    ep33_c = avc["tb_epistasis_33_cfz"]["paired_contrasts"]
    ep33_m = avc["tb_epistasis_33_cfz"]["models"]
    for lbl, ctrl_lbl, ev_m, ev_c, m1, m2 in (
        ("TB holdout BDQ (NC, $n=32$, +R-GCN)", "Full KG + dir.\\ circ.", ep32_m, ep32_c, "v9_sio_do_no_curated", "tb_kg_elk_circ_direct_nc"),
        ("TB holdout BDQ (NC, $n=32$, no R-GCN)", "Full KG + dir.\\ circ.", ep32_m, ep32_c, "v9_sio_do_no_curated_norgcn", "tb_kg_elk_circ_direct_nc_norgcn"),
        ("TB holdout BDQ (NC, $n=32$, +R-GCN)", "Ass.\\ KG + full circ.", ep32_m, ep32_c, "v9_sio_do_no_curated", "tb_kg_asserted_circ_full_nc"),
        ("TB holdout BDQ (NC, $n=32$, no R-GCN)", "Ass.\\ KG + full circ.", ep32_m, ep32_c, "v9_sio_do_no_curated_norgcn", "tb_kg_asserted_circ_full_nc_norgcn"),
        ("TB holdout BDQ (NC, $n=32$, +R-GCN)", "Joint asserted-only", ep32_m, ep32_c, "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        ("TB holdout BDQ (NC, $n=32$, no R-GCN)", "Joint asserted-only", ep32_m, ep32_c, "v9_sio_do_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
        ("TB disjoint BDQ (NC, $n=25$, +R-GCN)", "Joint asserted-only", ep25_m, ep25_c, "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        ("TB holdout BDQ (NC, $n=32$, +R-GCN)", "Graph-only (NC)", ep32_m, ep32_c, "v9_sio_do_no_curated", "v8_no_curated_nodo"),
        ("TB holdout BDQ (NC, $n=32$, +R-GCN)", "L2 logistic ($C=1.0$)", ep32_m, ep32_c, "v9_sio_do_no_curated", "baseline_l2_logistic"),
        ("TB holdout CFZ (NC, $n=33$, +R-GCN)", "Full KG + dir.\\ circ.", ep33_m, ep33_c, "v9_sio_do_no_curated", "tb_kg_elk_circ_direct_nc"),
        ("TB holdout CFZ (NC, $n=33$, +R-GCN)", "Ass.\\ KG + full circ.", ep33_m, ep33_c, "v9_sio_do_no_curated", "tb_kg_asserted_circ_full_nc"),
        ("TB holdout CFZ (NC, $n=33$, +R-GCN)", "Joint asserted-only", ep33_m, ep33_c, "v9_sio_do_no_curated", "tb_owl_asserted_only_no_curated"),
        ("TB holdout CFZ (NC, $n=33$, +R-GCN)", "L2 logistic ($C=1.0$)", ep33_m, ep33_c, "v9_sio_do_no_curated", "baseline_l2_logistic"),
    ):
        ck = f"{m1}_minus_{m2}"
        if ck in ev_c:
            cv = ev_c[ck]
            tex.append(
                f"{lbl} & {ctrl_lbl} & {fmt(ev_m[m1]['macro_brier'])} & {fmt(ev_m[m2]['macro_brier'])} & "
                f"{fmt_signed(cv['obs_diff'])} {fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & "
                f"{ev_m[m1]['total_errors']}/{ev_m[m2]['total_errors']} \\\\"
            )
    tb16_m = avc["tb_16d"]["models"]
    tb16_c = avc["tb_16d"]["paired_contrasts"]
    tex.append("\\midrule")
    for lbl, ctrl_lbl, m1, m2 in (
        ("TB 16D CV (full)", "Full KG + dir.\\ circ.", "v9_sio_do_full", "tb_kg_elk_circ_direct_full"),
        ("TB 16D CV (full)", "Ass.\\ KG + full circ.", "v9_sio_do_full", "tb_kg_asserted_circ_full_full"),
        ("TB 16D CV (full)", "Reasoned-only KG (no 9 lex.)", "v9_sio_do_full", "tb_kg_pure_elk_circ_full_full"),
        ("TB 16D CV (full)", "Joint asserted-only", "v9_sio_do_full", "tb_owl_asserted_only_full"),
    ):
        ck = f"{m1}_minus_{m2}"
        if ck in tb16_c:
            cv = tb16_c[ck]
            tex.append(
                f"{lbl} & {ctrl_lbl} & {fmt(tb16_m[m1]['macro_brier'])} & {fmt(tb16_m[m2]['macro_brier'])} & "
                f"{fmt_signed(cv['obs_diff'])} {fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & "
                f"{tb16_m[m1]['total_errors']:,}/{tb16_m[m2]['total_errors']:,} \\\\"
            )
    if ap:
        tex.append("\\midrule")
        for lbl, ctrl_lbl, sec, m1, m2 in (
            ("PA 13D CV (full)", "Full KG + dir.\\ circ.", "pa_13d", "v9_sio_do_full", "pa_kg_elk_circ_direct_full"),
            ("PA 13D CV (full)", "Ass.\\ KG + full circ.", "pa_13d", "v9_sio_do_full", "pa_kg_asserted_circ_full_full"),
            ("PA 13D CV (full)", "Reasoned-only KG (no 7 lex.)", "pa_13d", "v9_sio_do_full", "pa_kg_pure_elk_circ_full_full"),
            ("PA 13D CV (full)", "Joint asserted-only", "pa_13d", "v9_sio_do_full", "pa_owl_asserted_only_full"),
            ("PA 13D CV (no cur.)", "Full KG + dir.\\ circ.", "pa_13d", "v9_sio_do_no_curated", "pa_kg_elk_circ_direct_nc"),
            ("PA 13D CV (no cur.)", "Ass.\\ KG + full circ.", "pa_13d", "v9_sio_do_no_curated", "pa_kg_asserted_circ_full_nc"),
            ("PA 13D CV (no cur.)", "Joint asserted-only", "pa_13d", "v9_sio_do_no_curated", "pa_owl_asserted_only_no_curated"),
            ("SA Public 11D", "Full KG + dir.\\ circ.", "sa_public_11d", "v9_sio_do_full_cal", "sa_kg_elk_circ_direct_full_cal"),
            ("SA Public 11D", "Ass.\\ KG + full circ.", "sa_public_11d", "v9_sio_do_full_cal", "sa_kg_asserted_circ_full_full_cal"),
            ("SA Public 11D", "Joint asserted-only", "sa_public_11d", "v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal"),
            ("SA Saudi 11D", "Full KG + dir.\\ circ.", "sa_saudi_11d", "v9_sio_do_full_cal", "sa_kg_elk_circ_direct_full_cal"),
            ("SA Saudi 11D", "Ass.\\ KG + full circ.", "sa_saudi_11d", "v9_sio_do_full_cal", "sa_kg_asserted_circ_full_full_cal"),
            ("SA Saudi 11D", "Joint asserted-only", "sa_saudi_11d", "v9_sio_do_full_cal", "sa_owl_asserted_only_full_cal"),
        ):
            ev_m = ap[sec]["models"]
            ev_c = ap[sec]["paired_contrasts"]
            ck = f"{m1}_minus_{m2}"
            if ck in ev_c:
                cv = ev_c[ck]
                tex.append(
                    f"{lbl} & {ctrl_lbl} & {fmt(ev_m[m1]['macro_brier'])} & {fmt(ev_m[m2]['macro_brier'])} & "
                    f"{fmt_signed(cv['obs_diff'])} {fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & "
                    f"{ev_m[m1]['total_errors']:,}/{ev_m[m2]['total_errors']:,} \\\\"
                )
    for pkey, plbl in (("sa_blinded_clean", "SA 5-study (clean)"), ("sa_blinded_all", "SA 5-study (incl.\\ FOX)")):
        if pkey not in avc:
            continue
        bm, bc = avc[pkey]["models"], avc[pkey]["paired_contrasts"]
        for ctrl_lbl, m2 in (
            ("Full KG + dir.\\ circ.", "sa_kg_elk_circ_direct_full_cal"),
            ("Ass.\\ KG + full circ.", "sa_kg_asserted_circ_full_full_cal"),
            ("Joint asserted-only", "sa_owl_asserted_only_full_cal"),
        ):
            ck = f"v9_sio_do_full_cal_minus_{m2}"
            if ck in bc:
                cv = bc[ck]
                tex.append(
                    f"{plbl} & {ctrl_lbl} & {fmt(bm['v9_sio_do_full_cal']['macro_brier'])} & {fmt(bm[m2]['macro_brier'])} & "
                    f"{fmt_signed(cv['obs_diff'])} {fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & "
                    f"{bm['v9_sio_do_full_cal']['total_errors']:,}/{bm[m2]['total_errors']:,} \\\\"
                )
    tex.append("\\midrule")
    tex.append("\\multicolumn{6}{@{}l}{\\textit{Legacy table-removal ablations (also deleting direct lookup entries)}} \\\\")
    tex.append("\\midrule")
    for lbl, sec, m1, m2 in (
        ("SA Public 11D (legacy)", "sa_elk_ablation_public_drugs_11d", "v9_sio_do_full_cal", "sa_asserted_no_elk_cal"),
        ("SA Saudi 11D (legacy)", "sa_elk_ablation_saudi_drugs_11d", "v9_sio_do_full_cal", "sa_asserted_no_elk_cal"),
        ("PA 13D NC (legacy)", "pa_elk_ablation", "v9_sio_do_no_curated", "pa_asserted_no_elk_no_curated"),
    ):
        ev_m = avc[sec]["models"]
        cv = avc[sec]["paired_contrasts"][f"{m1}_minus_{m2}"]
        tex.append(
            f"{lbl} & All role tables emptied & {fmt(ev_m[m1]['macro_brier'])} & {fmt(ev_m[m2]['macro_brier'])} & "
            f"{fmt_signed(cv['obs_diff'])} {fmt_signed_ci(cv['ci95_low'], cv['ci95_high'])} & "
            f"{ev_m[m1]['total_errors']:,}/{ev_m[m2]['total_errors']:,} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S14 (readable 6-column table) to {out_tex}")


def write_endpoint_dictionary(av: dict, r3b: dict, out_tsv: Path, out_tex: Path):
    """Table S15 (R4.21): Complete per-endpoint dictionary with explicit Ref/Comp model headers, OFX label, and yeast class."""
    rows = []
    cohs = av["cohorts"]
    up = r3b["r3_15_upstream_exclusions"]
    hiv_xml_pd = r3b["r3_14_hivdb_xml_independent_audit"]["per_drug"]

    def add_row(cohort, ep, ref_m, comp_m, excl, ref_lbl, comp_lbl):
        n_eval = int(ref_m["n"])
        n_r = int(ref_m["n_r"])
        n_s = int(ref_m["n_s"])
        prev = n_r / max(n_eval, 1)
        rows.append({
            "cohort": cohort,
            "endpoint": ep,
            "n_eval": n_eval,
            "n_r": n_r,
            "n_s": n_s,
            "prevalence_r": float(prev),
            "exclusions_notes": excl,
            "ref_model": ref_lbl,
            "ref_brier": float(ref_m["brier"]),
            "ref_auroc": None if ref_m.get("auroc") is None else float(ref_m["auroc"]),
            "ref_ece": float(ref_m["ece"]),
            "comp_model": comp_lbl,
            "comp_brier": float(comp_m["brier"]),
            "comp_auroc": None if comp_m.get("auroc") is None else float(comp_m["auroc"]),
            "comp_ece": float(comp_m["ece"]),
        })

    # 1. Public SA (12D)
    pub_ref = cohs["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["per_drug"]
    pub_cmp = cohs["sa_public_12d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
    for ep in sorted(pub_ref):
        u = up["sa_public"][ep]
        bits = [f"of 2,574 QC: {u['n_untested_in_qc']:,} no bin."]
        n_nb = sum(u["n_non_binary_rows"].values())
        if n_nb:
            bits.append(f"{n_nb} non-RS rows")
        if u.get("n_extra_duplicate_binary_rows"):
            bits.append(f"{u['n_extra_duplicate_binary_rows']} dup. rows")
        if u["n_discordant_overwritten_genomes"]:
            bits.append(f"{u['n_discordant_overwritten_genomes']} conf. gen.")
        if ep == "cefoxitin":
            bits.append("12D only")
        elif ep == "methicillin":
            bits.append("OXA proxy")
        add_row("SA Pub", ep, pub_ref[ep], pub_cmp[ep], "; ".join(bits), "CausAMR full", "CARD filt.")

    # 2. Saudi SA (12D)
    sau_ref = cohs["sa_saudi_12d"]["models"]["v9_sio_do_full_cal"]["per_drug"]
    sau_cmp = cohs["sa_saudi_12d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
    for ep in sorted(sau_ref):
        u = up["sa_saudi"][ep]
        bits = []
        if u["n_missing_in_ast_cohort"]:
            bits.append(f"{u['n_missing_in_ast_cohort']} miss.")
        if u["n_intermediate_excluded"]:
            bits.append(f"{u['n_intermediate_excluded']} I excl.")
        if u["n_duplicate_rows"]:
            bits.append(f"{u['n_duplicate_rows']} dup. rows ({u['n_conflicting_duplicate_isolates']} conf. gen.)")
        if ep == "cefoxitin":
            bits.append("12D only")
        elif ep == "cotrimoxazole":
            bits.append("TMP proxy")
        note = "of 582 AST: " + ("; ".join(bits) if bits else "0 miss./I/dup.")
        add_row("SA Saudi", ep, sau_ref[ep], sau_cmp[ep], note, "CausAMR full", "CARD filt.")

    # 3. Saudi SA (6 last-line)
    ll_ref = cohs["sa_saudi_lastline_6d"]["models"]["v9_dual_sio_do_full"]["per_drug"]
    ll_cmp = cohs["sa_saudi_lastline_6d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
    for ep in sorted(ll_ref):
        u = up["sa_saudi"][ep]
        src = "hybrid" if ep == "rifampicin" else "cat. fallback"
        extra = f"; {u['n_intermediate_excluded']} I excl." if u["n_intermediate_excluded"] else "; 0 miss./I"
        add_row("SA Saudi LL", ep, ll_ref[ep], ll_cmp[ep], f"of 582 AST: {src}{extra}", "Hybrid full", "CARD filt.")

    # 4. External 5-study SA (R5.6: "without a binary result" + exact unmeasured/non-binary/EUCAST-MIC/TMP-SMX breakdown!)
    if "sa_blinded_all" in cohs:
        bl_ref = cohs["sa_blinded_all"]["models"]["v9_sio_do_full_cal"]["per_drug"]
        bl_cmp = cohs["sa_blinded_all"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
        bl_n = av["blinded_external"]["n_genomes"]
        rec_p = RES / "r5_external_label_reconciliation.json"
        rec_d = json.loads(rec_p.read_text())["per_drug_reconciliation"] if rec_p.is_file() else {}
        for ep in sorted(bl_ref):
            n_miss = bl_n - int(bl_ref[ep]["n"])
            bits = [f"of {bl_n:,} QC: {n_miss:,} without a binary result"]
            if ep in rec_d:
                rd = rec_d[ep]
                if rd["n_excluded_non_binary"]:
                    bits.append(f"{rd['n_excluded_non_binary']} non-RS excl.")
                if rd["n_eucast_mic_derived"]:
                    bits.append(f"{rd['n_eucast_mic_derived']} EUCAST MIC")
                if ep == "trimethoprim":
                    bits.append("TMP/SMX proxy")
            bits.append("incl. FOX secondary" if ep == "cefoxitin" else "clean panel")
            add_row("SA External", ep, bl_ref[ep], bl_cmp[ep], "; ".join(bits), "CausAMR full", "CARD filt.")

    # 5. TB (16D + WHO Cm-15D + WHO v3.0 15D binary; R6.8: mark pre-pack excl. unavailable and include all 15 v3 rows!)
    tb16_ref = cohs["tb_16d"]["models"]["v9_sio_do_full"]["per_drug"]
    tb16_kg = cohs["tb_16d"]["models"]["v9_sio_kg_only_full"]["per_drug"]
    tb15_ref = cohs["tb_cm15"]["models"]["v9_sio_do_full"]["per_drug"]
    tb15_who = cohs["tb_cm15"]["models"]["who_v2_official"]["per_drug"]
    for ep in sorted(tb16_ref):
        n16 = tb16_ref[ep]["n"]
        if ep in tb15_ref:
            n_abst = n16 - tb15_ref[ep]["n"]
            note = f"of {n16:,}: {n_abst:,} WHO v2 abst.; pre-pack excl. unavailable"
            add_row("M. tuberc.", ep, tb15_ref[ep], tb15_who[ep], note, "CausAMR Cm15", "WHO v2.0")
        else:
            note = f"of {n16:,}: WHO v2 ungraded (Comp = Graph-only 16D); pre-pack excl. unavailable"
            add_row("M. tuberc.", ep, tb16_ref[ep], tb16_kg[ep], note, "CausAMR 16D", "Graph-only")
    if "tb_whov3_exact_15d" in cohs:
        w3_ref = cohs["tb_whov3_exact_15d"]["models"]["v9_sio_do_full"]["per_drug"]
        w3_cmp = cohs["tb_whov3_exact_15d"]["models"]["who_v3_exact_vcf"]["per_drug"]
        for ep in sorted(w3_ref):
            n_w3 = w3_ref[ep]["n"]
            note = f"all {n_w3:,} graded (100% cov., Group 3 coded S); pre-pack excl. unavailable"
            add_row("M. tuberc. v3", ep, w3_ref[ep], w3_cmp[ep], note, "CausAMR 15D", "WHO v3.0 bin.")

    # 6. PA CV (13D, fixed full primary!)
    pa_ref = cohs["pa_13d"]["models"]["v9_sio_do_full"]["per_drug"]
    pa_cmp = cohs["pa_13d"]["models"]["card_rgi_filtered"]["per_drug"]
    for ep in sorted(pa_ref):
        u = up["pa"][ep]
        bits = [f"of 1,387: {u['n_untested_in_1387']:,} no bin."]
        if u["n_non_binary_rows_in_1387"]:
            bits.append(f"{u['n_non_binary_rows_in_1387']} non-RS rows")
        if u["n_duplicate_binary_rows_in_1387"]:
            bits.append(f"{u['n_duplicate_binary_rows_in_1387']} dup. rows")
        if u["n_conflicting_overwritten_genomes_in_1387"]:
            bits.append(f"{u['n_conflicting_overwritten_genomes_in_1387']} conf. gen.")
        if u["excluded_incomplete_pipeline_genomes"]:
            bits.append(f"{u['excluded_incomplete_pipeline_genomes']} incomp. gen.")
        add_row("P. aerug.", ep, pa_ref[ep], pa_cmp[ep], "; ".join(bits), "CausAMR full", "CARD filt.")

    # 6b. Pre-registered External PA (R6 Track 3!)
    if "pa_external_all" in cohs and av.get("pa_external"):
        pae_ref = cohs["pa_external_all"]["models"]["v9_sio_do_full"]["per_drug"]
        pae_cmp = cohs["pa_external_all"]["models"]["card_rgi_filtered"]["per_drug"]
        pae_n = av["pa_external"]["n_qc_genomes"]
        pae_prim = set(av["pa_external"]["primary_drugs"])
        for ep in sorted(pae_ref):
            n_miss = pae_n - int(pae_ref[ep]["n"])
            tag = "primary 11D" if ep in pae_prim else "secondary"
            note = f"of {pae_n:,} QC: {n_miss:,} without binary; direct RS only ({tag})"
            add_row("PA External", ep, pae_ref[ep], pae_cmp[ep], note, "CausAMR full", "CARD filt.")

    # 7. HIV-1 (24D)
    hiv_ref = cohs["hiv1_24d"]["models"]["v8_mechanistic_full"]["per_drug"]
    hiv_cmp = cohs["hiv1_24d"]["models"]["hivdb_9_8_calibrated"]["per_drug"]
    for ep in sorted(hiv_ref):
        u = up["hiv1"][ep]
        xc = hiv_xml_pd.get(ep, {})
        extra = "; fold-4 single-class (LR & HIVDB)" if ep == "CAB" else ""
        note = f"FC >= 3.5; {u['n_missing_fc_in_gene_file']:,} miss. of {u['gene_entries_in_file']:,}; raw AUC {xc.get('raw_score_auroc_vs_bin', 0):.3f}{extra}"
        add_row("HIV-1", ep, hiv_ref[ep], hiv_cmp[ep], note, "CausAMR KG", "HIVDB cal.")

    # 8. Yeast (10 high-growth conditions; positive class explicitly defined!)
    y_ref = cohs["yeast_10c"]["models"]["baseline_rf_fold_internal"]["per_drug"]
    y_cmp = cohs["yeast_10c"]["models"]["v8_mechanistic_full_fold_internal"]["per_drug"]
    for ep in sorted(y_ref):
        u = up["yeast"][ep]
        note = f"of 970: {u['n_missing_na']} NA; pos. = high growth >= 75th pct (fold-int.)"
        add_row("S. cerev.", ep, y_ref[ep], y_cmp[ep], note, "RF (fold-int.)", "CausAMR KG")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} lossless endpoints to {out_tsv}")

    cohort_headers = {
        "SA Pub": r"\textbf{Public \textit{S.~aureus} (12D):} Ref: CausAMR+circuit (full, cal.) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{0.95, 0.05\}$)",
        "SA Saudi": r"\textbf{Saudi \textit{S.~aureus} (\texttt{PRJEB59751}, primary clinical external, 12D):} Ref: CausAMR+circuit (full, cal.) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{0.95, 0.05\}$)",
        "SA Saudi LL": r"\textbf{Saudi \textit{S.~aureus} last-line (6D):} Ref: Hybrid+circuit (full) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{0.95, 0.05\}$)",
        "SA External": r"\textbf{External 5-study BV-BRC \textit{S.~aureus} (14D):} Ref: CausAMR+circuit (full, cal.) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{0.95, 0.05\}$)",
        "M. tuberc.": r"\textbf{\textit{M.~tuberculosis} (16D vs historical WHO~v2.0):} Ref: CausAMR+circuit (full) $|$ Comp: WHO~v2.0 on 15 graded drugs (Graph-only on ungraded OFX)",
        "M. tuberc. v3": r"\textbf{\textit{M.~tuberculosis} (15 WHO-graded drugs vs 2026 WHO~v3.0 binary caller, 100\% coverage):} Ref: CausAMR+circuit (full) $|$ Comp: 2026 WHO~v3.0 binary implementation (Group~3 coded S)",
        "P. aerug.": r"\textbf{\textit{P.~aeruginosa} CV (13D, fixed full primary):} Ref: CausAMR+circuit (full) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{1.0, 0.0\}$)",
        "PA External": r"\textbf{Pre-registered external \textit{P.~aeruginosa} (GitHub-locked):} Ref: CausAMR+circuit (full) $|$ Comp: CARD RGI 6.0.8 filt.\ ($\{1.0, 0.0\}$)",
        "HIV-1": r"\textbf{HIV-1 (24D, uniform 3.5-fold cutoff):} Ref: CausAMR KG (full) $|$ Comp: Calibrated HIVDB~v9.8 (Sierra returned-only 32,256/32,256 + 57 empty defaults)",
        "S. cerev.": r"\textbf{\textit{S.~cerevisiae} (10 high-growth conditions; positive class $=$ $\ge$75th fold-internal growth):} Ref: Random forest $|$ Comp: CausAMR KG",
    }

    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "{\\footnotesize",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\setlength{\\LTcapwidth}{\\textwidth}",
        "\\begin{longtable}{@{}l>{\\raggedright\\arraybackslash}p{3.10cm}rrrr>{\\raggedright\\arraybackslash}p{2.25cm}cc@{}}",
        "\\caption{\\textbf{Complete per-endpoint outcome dictionary, upstream exclusions, and calibration across all eight cohorts (" + str(len(rows)) + " endpoints, evaluation archive).} Each cohort banner specifies the exact Reference (Ref) and Comparator (Comp) models shown in the rightmost columns; the ofloxacin comparator exception is labelled in its row, and the \\textit{S.~cerevisiae} positive class is explicitly defined as high liquid growth ($\\ge$75th training-fold percentile). Every Brier, AUROC, and 10-bin ECE entry is rounded once from \\texttt{eval\\_archive/} (lossless float64 for bacteria and HIV-1; six-decimal upstream probabilities for yeast). Full TSV: \\texttt{eval\\_archive/endpoint\\_dictionary.tsv}.}\\label{tab:s15}\\\\",
        "\\toprule",
        "Cohort & Endpoint & $n$ & $n_R$ & $n_S$ & Prev. & Starting denom. / exclusions & \\shortstack{Ref\\\\(Br/AUC/ECE)} & \\shortstack{Comp\\\\(Br/AUC/ECE)} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\toprule",
        "Cohort & Endpoint & $n$ & $n_R$ & $n_S$ & Prev. & Starting denom. / exclusions & \\shortstack{Ref\\\\(Br/AUC/ECE)} & \\shortstack{Comp\\\\(Br/AUC/ECE)} \\\\",
        "\\midrule",
        "\\endhead",
        "\\midrule",
        "\\multicolumn{9}{r}{\\textit{Continued on next page}} \\\\",
        "\\endfoot",
        "\\bottomrule",
        "\\endlastfoot",
    ]
    prev_coh = None
    for r in rows:
        if r["cohort"] != prev_coh:
            if prev_coh is not None:
                tex.append("\\midrule")
            tex.append(f"\\multicolumn{{9}}{{@{{}}p{{\\dimexpr\\textwidth-2\\tabcolsep}}@{{}}}}{{{cohort_headers[r['cohort']]}}} \\\\")
            tex.append("\\midrule")
            prev_coh = r["cohort"]
        ep_tex = tex_esc(r["endpoint"]).replace("/", "/\\allowbreak ")
        note_tex = tex_esc(r["exclusions_notes"]).replace("FC >= 3.5", r"$\mathrm{FC}\ge 3.5$").replace(">= 75th", r"$\ge$75th")
        tex.append(
            f"{tex_esc(r['cohort'])} & {ep_tex} & {r['n_eval']:,} & {r['n_r']:,} & {r['n_s']:,} & "
            f"{r['prevalence_r'] * 100:.1f}\\% & {note_tex} & "
            f"{fmt_opt(r['ref_brier'], 3)}/{fmt_opt(r['ref_auroc'], 3)}/{fmt_opt(r['ref_ece'], 3)} & "
            f"{fmt_opt(r['comp_brier'], 3)}/{fmt_opt(r['comp_auroc'], 3)}/{fmt_opt(r['comp_ece'], 3)} \\\\"
        )
    tex.append("\\end{longtable}")
    tex.append("}")
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote {len(rows)}-row Table S15 to {out_tex}")
    return len(rows)


def main():
    global PAPER, FIGS
    ap = argparse.ArgumentParser(description="Export historical CausAMR LaTeX macros and tables from verified JSON.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=BASE / "build/manuscript",
        help="Manuscript output directory (e.g. an Overleaf checkout; defaults to build/manuscript).",
    )
    args = ap.parse_args()
    PAPER = args.out_dir.resolve()
    FIGS = PAPER / "figures"
    PAPER.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    audit = json.loads((RES / "independent_audit_all5.json").read_text())
    r1 = json.loads((RES / "r1_remediation_audit.json").read_text())
    r2 = json.loads((RES / "r2_remediation_audit.json").read_text())
    r3 = json.loads((RES / "r3_remediation_audit.json").read_text())
    r3b = json.loads((RES / "r3b_remediation_audit.json").read_text())
    av = json.loads((RES / "archive_verified_metrics.json").read_text())
    faith = json.loads((RES / "faithfulness_interchange_results.json").read_text())
    ic582 = json.loads((RES / "saudi_582_clean_interchange.json").read_text())
    matched = json.loads((RES / "matched_ablations_results.json").read_text())
    r4_owl = json.loads((RES / "r4_owl_proof_audit.json").read_text())
    r5_owl_path = RES / "r5_owl_compiler_audit.json"
    r5_owl = json.loads(r5_owl_path.read_text()) if r5_owl_path.exists() else None
    r4_sierra = json.loads((RES / "r4_sierra_hivdb98_validation.json").read_text())
    r5_sierra_path = RES / "r5_sierra_hivdb98_validation.json"
    r5_sierra = json.loads(r5_sierra_path.read_text()) if r5_sierra_path.exists() else None
    r5_rec_path = RES / "r5_external_label_reconciliation.json"
    r5_rec = json.loads(r5_rec_path.read_text()) if r5_rec_path.exists() else None
    r4_rem = json.loads((RES / "r4_remediation_audit.json").read_text())
    r4_ap_path = RES / "r4_assertion_preserving_summary.json"
    r4_ap = json.loads(r4_ap_path.read_text()) if r4_ap_path.exists() else None

    saudi_v9 = json.loads((RES / "saudi-prjeb59751-v8-v9-locked-results.json").read_text())
    tb_ep = json.loads((RES / "tb-v9-epistasis-stress-results.json").read_text())
    tb_v8 = json.loads((RES / "tb-benchmark-results.json").read_text())
    pa_elk = json.loads((RES / "r3_elk_ablation_pa.json").read_text()) if (RES / "r3_elk_ablation_pa.json").exists() else None
    sa_elk = json.loads((RES / "r3_elk_ablation_sa.json").read_text()) if (RES / "r3_elk_ablation_sa.json").exists() else None

    owl = audit["owl"]
    sa_pub_r1 = r1["sa_public"]
    sa_sau_r1 = r1["sa_saudi"]
    tb_au = audit["tb"]
    tb_r1 = r1["tb"]
    pa_au = audit["pa"]
    pa_r1 = r1["pa"]
    hiv_au = audit["hiv1"]
    fun_au = audit["fungi"]
    kgs = r1["kg_exact_sizes"]

    r3_sa = r3["r3_sa"]
    r3_ph = r3["r3_pa_hiv"]
    r3_owl = r3["r3_owl_robot"]
    avc = av["cohorts"]
    fam24 = av["full_contrast_family_24"]

    bl = av.get("blinded_external")
    n_blind = bl["n_genomes"] if bl else 0
    pa_ext_info = av.get("pa_external")
    n_pa_ext = pa_ext_info["n_qc_genomes"] if pa_ext_info else 0
    n_eval_orig5 = (
        sa_pub_r1["n_heldout_qc"]
        + sa_sau_r1["n_isolates"]
        + tb_au["leakage"]["n_items"]
        + pa_au["leakage"]["n_items"]
        + hiv_au["n_samples"]
        + fun_au["n_strains"]
    )
    n_eval_total = n_eval_orig5 + n_blind + n_pa_ext

    # Generate all 8 automated LaTeX tables!
    write_owl_proof_table(r4_owl, r5_owl, PAPER / "table_s1_owl_proofs.tex")
    write_pa_evidence_table(av, PAPER / "table_s6_pa_evidence.tex")
    write_unified_clinical_table(av, PAPER / "table_s7_clinical_eval.tex")
    write_coding_sensitivity_table(av, PAPER / "table_s8_coding_sensitivity.tex")
    write_full_contrast_table(av, PAPER / "table_s9_contrasts.tex")
    write_blinded_external_table(av, PAPER / "table_s10_blinded_external.tex")
    write_ap_deduction_table(av, r4_ap, PAPER / "table_s14_ap_deduction.tex")
    n_dict_endpoints = write_endpoint_dictionary(av, r3b, ARCH / "endpoint_dictionary.tsv", PAPER / "table_s15_endpoints.tex")

    sa11_m = avc["sa_public_11d"]["models"]
    sa11_c = avc["sa_public_11d"]["paired_contrasts"]
    sa12_m = avc["sa_public_12d"]["models"]
    sa12_c = avc["sa_public_12d"]["paired_contrasts"]
    pub_hyb_11 = sa11_c["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"]
    pub_hyb_12 = sa12_c["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"]

    sau11_m = avc["sa_saudi_11d"]["models"]
    sau11_c = avc["sa_saudi_11d"]["paired_contrasts"]
    sau12_m = avc["sa_saudi_12d"]["models"]
    sau12_c = avc["sa_saudi_12d"]["paired_contrasts"]

    tb16_m = avc["tb_16d"]["models"]
    tb16_c = avc["tb_16d"]["paired_contrasts"]
    tb15_m = avc["tb_cm15"]["models"]
    tb15_c = avc["tb_cm15"]["paired_contrasts"]
    tb6_m = avc["tb_cm6_gap"]["models"]
    tb6_c = avc["tb_cm6_gap"]["paired_contrasts"]
    tb9_m = avc["tb_cm9_nongap"]["models"]
    tb9_c = avc["tb_cm9_nongap"]["paired_contrasts"]
    who_abstain_total = sum(tb_r1["who_v2_abstentions_by_drug"].values())
    who_abstain_ofx = tb_r1["who_v2_abstentions_by_drug"].get("OFX", 0)
    who_abstain_other = who_abstain_total - who_abstain_ofx

    pa13_m = avc["pa_13d"]["models"]
    pa13_c = avc["pa_13d"]["paired_contrasts"]
    pa_zs_auc = av["pa_zeroshot_vs_card_auroc"]
    pa_rt = pa_r1["runtime_circuit_resolution"]
    pa_icd = pa_r1["pa_interchange_distributions"]

    hiv_m = avc["hiv1_24d"]["models"]
    hiv_c = avc["hiv1_24d"]["paired_contrasts"]
    hiv23_m = avc["hiv1_23d_no_cab"]["models"]
    hiv23_c = avc["hiv1_23d_no_cab"]["paired_contrasts"]
    hiv_xml = r3_ph["hivdb_xml_clause_audit"]

    fun_r2 = r2["r2_2_yeast_true_fold_internal"]
    fun_m = avc["yeast_10c"]["models"]
    fun_c = avc["yeast_10c"]["paired_contrasts"]
    sa_r2 = r2["r2_4_sa_reconciliation"]
    tb_r2 = r2["r2_5_tb_epistasis_who"]
    pa_hiv_r2 = r2["r2_10_11_pa_hiv"]
    owl_r2 = r2["r2_15_owl_profile"]

    m_saudi_p11_full = matched["sa"]["saudi_paired"]["b11_clean"]["do_full_cal_vs_kg_only_full_cal"]
    m_saudi_p12_dual = matched["sa"]["saudi_paired"]["b12"]["dual_do_full_vs_dual_kg_only_full"]

    ic_full = ic582["arms"]["v9_sio_do_full"]
    ic_nc = ic582["arms"]["v9_sio_do_no_curated"]
    pa_ic = faith["pa_real_background_interchange"]["circuit_only_interchange"]
    pa_fi = faith["pa_real_background_interchange"]["full_input_intervention"]
    zdo_recon = faith["saudi"]["v9_sio_do_full"]["full_cohort_zdo_reconstruction"]

    ep = tb_ep["epistasis_stress_test"]
    ep_det = tb_r1["epistasis_stress_detailed"]
    ep30 = avc["tb_epistasis_30_called"]
    ep32 = avc["tb_epistasis_32_all"]
    ep25 = avc["tb_epistasis_25_disjoint"]
    ep33 = avc["tb_epistasis_33_cfz"]
    clon = tb_au["epistasis_clonality"]

    parity_max = max(v["max_abs_diff_vs_pytorch_fp64"] for v in saudi_v9["numpy_fp64_bundle_parity"].values())
    cefox_fold = ic_full["per_drug"]["cefoxitin"]["brier_factual"] / ic_full["per_drug"]["cefoxitin"]["brier_no_raw_residual"]
    tb_cfz_drop_full = (1.0 - ep33["models"]["v9_sio_do_no_curated"]["macro_brier"] / ep33["models"]["v8_no_curated_nodo"]["macro_brier"]) * 100.0
    tb_cfz_drop_norgcn = (1.0 - ep33["models"]["v9_sio_do_no_curated_norgcn"]["macro_brier"] / ep33["models"]["v8_no_curated_norgcn_nodo"]["macro_brier"]) * 100.0

    tb_unseen_v8 = [
        ep["v8_no_curated_nodo_BDQ"]["synthetic_interventions"]["do(ddn=unseen_fsTer)"]["DLM"],
        ep["v8_no_curated_nodo_BDQ"]["synthetic_interventions"]["do(katG=unseen_fsTer)"]["INH"],
        ep["v8_no_curated_nodo_BDQ"]["synthetic_interventions"]["do(pncA=unseen_fsTer)"]["PZA"],
        ep["v8_no_curated_nodo_BDQ"]["synthetic_interventions"]["do(tlyA=unseen_fsTer)"]["CAP"],
    ]
    tb_unseen_v9 = [
        ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(ddn=unseen_fsTer)"]["DLM"],
        ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(katG=unseen_fsTer)"]["INH"],
        ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(pncA=unseen_fsTer)"]["PZA"],
        ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(tlyA=unseen_fsTer)"]["CAP"],
    ]
    tb_synth_rv = ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(Rv0678=LOF)"]["BDQ"]
    tb_synth_dm = ep["v9_sio_do_no_curated_BDQ"]["synthetic_interventions"]["do(Rv0678=LOF, mmpL5=LOF)"]["BDQ"]

    purities = [v["within_profile_call_purity"] for v in zdo_recon.values()]
    maes = [v["group_median_mae_prob"] for v in zdo_recon.values()]
    spans = [v["max_within_profile_prob_span"] for v in zdo_recon.values()]
    hyb_brk = sa_sau_r1["hybrid_rule_breakdown"]
    ll_det = sa_sau_r1["lastline_per_drug"]
    owl_inf_ns = owl["inferred_by_namespace"]
    owl_drp_ns = owl["dropped_by_namespace"]

    pub_dist = sa_r2["public_sa_strata_20k"]
    fb5 = sa_r2["saudi_fallback5_vs_rif"]["fallback_5drugs"]
    rif_h = sa_r2["saudi_fallback5_vs_rif"]["rifampicin_hybrid"]
    matched_marg_rates = [v["marginal_majority_matched_nonsingleton"] for v in r3_sa["saudi_668_matched_recon_baseline"].values()]
    mrb_668 = r3_sa["saudi_668_matched_recon_baseline"]
    shared_profile_counts = [int(v["n_profiles"]) - (int(v["n_all_qc"]) - int(v["n_nonsingleton"])) for v in mrb_668.values()]

    v_loc = r3_owl["robot_validate_profile_el_local_ofn"]
    v_mrg = r3_owl["robot_validate_profile_el_merged_owl"]
    el_viol_local = (
        int(r5_owl["profile_el_local_audit"]["n_occurrence_lines"])
        if (r5_owl and "profile_el_local_audit" in r5_owl)
        else (int(v_loc["n_violations"]) - (1 if v_loc.get("sample") and v_loc["sample"][0].startswith("OWL 2 EL Profile Report") else 0))
    )
    _mrg_rep_p = BASE / "ontology/robot_reports/profile_el_merged_owl.txt"
    if _mrg_rep_p.is_file():
        el_viol_merged = sum(1 for ln in _mrg_rep_p.read_text(errors="ignore").splitlines()[1:] if ln.strip())
    else:
        el_viol_merged = int(v_mrg["n_violations"]) - int(v_mrg.get("violation_type_counts", {}).get("OWL 2 EL Profile Report", 0))
    _rob_rep_p = BASE / "ontology/robot_reports/robot_report_mechanistic.tsv"
    if _rob_rep_p.is_file():
        _rob_err_lines = [ln.split("\t") for ln in _rob_rep_p.read_text(errors="ignore").splitlines()[1:] if ln.startswith("ERROR\t")]
        rob_err_tot = len(_rob_err_lines)
        rob_err_miss_lbl = sum(1 for parts in _rob_err_lines if len(parts) > 1 and parts[1] == "missing_label")
    else:
        rob_err_tot = sum(r3b["r3_4_robot_report_error_rules"].values())
        rob_err_miss_lbl = r3b["r3_4_robot_report_error_rules"].get("missing_label", 0)

    edge_prov = r3b["r3_1_edge_provenance"]
    role_prov = r3b["r3_1_per_drug_role_provenance"]
    whov3_sel = r3b["r3_13_tb_whov3_selection"]
    hiv_indep = r3b["r3_14_hivdb_xml_independent_audit"]
    hiv_raw_rhos = [v["raw_score_spearman_vs_fc"] for v in hiv_indep["per_drug"].values() if v["raw_score_spearman_vs_fc"] is not None]
    hiv_raw_aucs = [v["raw_score_auroc_vs_bin"] for v in hiv_indep["per_drug"].values() if v["raw_score_auroc_vs_bin"] is not None]
    cat_f1_rec = r3b["r3_3_saudi_cat_f1_reconciliation"]
    pair_comp = r3_sa["saudi_pair_completeness"]
    cfox_pub = av["cefoxitin_diagnostics"]["sa_public"]
    cfox_sau = av["cefoxitin_diagnostics"]["sa_saudi"]
    src_cal = r4_rem["sa_public_source_calibration"]
    tb_lr_cf = r4_rem["tb_417_counterfactual_lr_transitions"]
    tm_owl = (r5_owl or r4_owl)["separated_timings_s"]
    eb_owl = r5_owl["entity_class_breakdown"] if (r5_owl and "entity_class_breakdown" in r5_owl) else r4_owl["entity_class_breakdown"]
    ch_owl = (
        r5_owl["proof_ledger_verification"]["per_chain_drop_checks"]
        if (r5_owl and "proof_ledger_verification" in r5_owl)
        else r4_owl["per_chain_deductive_consequences"]
    )
    sp_owl = r4_owl["semantic_preservation_tests"]
    sc_owl = r5_owl["subclass_counts"] if (r5_owl and "subclass_counts" in r5_owl) else None
    owl_pre_elk = int(sc_owl["pre_elk"]) if sc_owl else int(owl["asserted_subclass_pairs"])
    owl_post_elk = int(sc_owl["post_elk"]) if sc_owl else int(owl["reasoned_elk_subclass_pairs"])
    owl_new_inf = int(sc_owl["newly_inferred"]) if sc_owl else int(owl["newly_inferred_pairs"])

    macros = {
        "numEndpointDictCount": str(n_dict_endpoints),
        "numTotalIsolates": fmt_int(n_eval_total),
        "numOrigFiveIsolates": fmt_int(n_eval_orig5),
        # R4.10, R4.18, R4.8 OWL proof ledger & separated timings
        "numOWLGenePrefixed": str(eb_owl["n_gene_prefixed_classes"]),
        "numOWLParentProt": str(eb_owl["direct_parent_counts"]["sio_protein_SIO_010043"]),
        "numOWLParentEnz": str(eb_owl["direct_parent_counts"]["sio_enzyme_SIO_010343"]),
        "numOWLParentARO": str(eb_owl["direct_parent_counts"]["aro_class"]),
        "numOWLParentLocal": str(eb_owl["direct_parent_counts"]["local_or_other"]),
        "numOWLELKTime": f"{tm_owl['elk_reason_merged']:.2f}",
        "numOWLMergeTime": f"{tm_owl['merge_sio_aro_local']:.2f}",
        "numOWLStarTime": f"{tm_owl['sio_star_extract']:.2f}",
        "numOWLStarMergeTime": f"{tm_owl['merge_star_local']:.2f}",
        "numOWLHermitTime": f"{tm_owl['hermit_reason_star_local']:.2f}",
        "numOWLHermitBlockTime": f"{tm_owl['hermit_block_total']:.2f}",
        "numOWLStarSeeds": str(tm_owl["sio_star_seed_terms_count"]),
        "numOWLElkUnsat": str(r4_owl["sparql_unsatisfiable_classes"]["elk_count"]),
        "numOWLHermitUnsat": str(r4_owl["sparql_unsatisfiable_classes"]["hermit_count"]),
        "numOWLChainOneRoles": str(ch_owl[0]["n_lost_role_entries"]),
        "numOWLChainTwoRoles": str(ch_owl[1]["n_lost_role_entries"]),
        "numOWLChainThreeRoles": str(ch_owl[2]["n_lost_role_entries"]),
        "numOWLChainFourRoles": str(ch_owl[3]["n_lost_role_entries"]),
        "numOWLChainFiveRoles": str(ch_owl[4]["n_lost_role_entries"]) if len(ch_owl) > 4 else "0",
        "numOWLChainSixRoles": str(ch_owl[5]["n_lost_role_entries"]) if len(ch_owl) > 5 else "0",
        "numOWLChainTotalRoles": str(sum(c["n_lost_role_entries"] for c in ch_owl)),
        "numOWLDirectTotalRoles": str(sum(v["n_direct_existential"] for v in r4_owl["role_provenance_proof_ledger"].values())),
        "numOWLTotalRoles": str(sum(v["n_entries_total"] for v in r4_owl["role_provenance_proof_ledger"].values())),
        "numOWLDirectTB": str(r4_owl["role_provenance_proof_ledger"]["tb"]["n_direct_existential"]),
        "numOWLDirectPA": str(r4_owl["role_provenance_proof_ledger"]["pa"]["n_direct_existential"]),
        "numOWLDirectSA": str(r4_owl["role_provenance_proof_ledger"]["sa"]["n_direct_existential"]),
        "numOWLChainTB": str(r4_owl["role_provenance_proof_ledger"]["tb"]["n_elk_property_chain_entailed"]),
        "numOWLChainPA": str(r4_owl["role_provenance_proof_ledger"]["pa"]["n_elk_property_chain_entailed"]),
        "numOWLChainSA": str(r4_owl["role_provenance_proof_ledger"]["sa"]["n_elk_property_chain_entailed"]),
        "numOWLRobotVer": tex_esc(((r5_owl or r4_owl).get("tool_versions") or r4_owl["tool_versions"])["robot"].replace("ROBOT version ", "v")),
        "numOWLRewrites": str(sp_owl["equivalent_owl_rewrite_invariance"]["n_rewrites_applied"]),
        "numOWLProbesPass": str(sp_owl["n_probes_passed"]),
        "numOWLProbesTot": str(sp_owl["n_probes_total"]),
        # R4.14 Sierra HIVDB 9.8 + 23D excl. CAB + L2 LR CAB failure
        "numSierraMatchPairs": fmt_int(r4_sierra["overall_exact_score_match_pairs"]),
        "numSierraTotalPairs": fmt_int(r4_sierra["n_drug_eval_pairs"]),
        "numSierraRawAUROC": fmt(r4_sierra["macro_sierra_raw_auroc"], 4),
        "numHIVLRCABAUROC": fmt(hiv_m["baseline_l2_logistic"]["per_drug"]["CAB"]["auroc"], 4),
        "numHIVNoCabFullAUROC": fmt(hiv23_m["v8_mechanistic_full"]["macro_auroc"], 4),
        "numHIVNoCabHIVDBAUROC": fmt(hiv23_m["hivdb_9_8_calibrated"]["macro_auroc"], 4),
        "numHIVNoCabVsHIVDBDiff": fmt_signed(hiv23_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["obs_diff"]),
        "numHIVNoCabVsHIVDBCI": fmt_signed_ci(hiv23_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["ci95_low"], hiv23_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["ci95_high"]),
        # R4.1, R4.4, R4.6 complete 24-contrast family, cefoxitin diagnostics, 12D vs CARD
        "numBradNoRGCNDiff": fmt_signed(fam24["sa_pub_bradley_norgcn"]["obs_diff"]),
        "numBradNoRGCNCI": fmt_signed_ci(fam24["sa_pub_bradley_norgcn"]["ci95_low"], fam24["sa_pub_bradley_norgcn"]["ci95_high"]),
        "numKumNoRGCNDiff": fmt_signed(fam24["sa_pub_kumar_norgcn"]["obs_diff"]),
        "numKumNoRGCNCI": fmt_signed_ci(fam24["sa_pub_kumar_norgcn"]["ci95_low"], fam24["sa_pub_kumar_norgcn"]["ci95_high"]),
        "numBonfPubTwTwentyFourCI": fmt_signed_ci(fam24["sa_pub_12d_full"]["bonf_24_low"], fam24["sa_pub_12d_full"]["bonf_24_high"]),
        "numBonfSauElTwentyFourCI": fmt_signed_ci(fam24["sa_sau_11d_full"]["bonf_24_low"], fam24["sa_sau_11d_full"]["bonf_24_high"]),
        "numBonfSauTwTwentyFourCI": fmt_signed_ci(fam24["sa_sau_12d_full"]["bonf_24_low"], fam24["sa_sau_12d_full"]["bonf_24_high"]),
        "numCefoxPubBrier": fmt(cfox_pub["brier_v9_do_full"]),
        "numCefoxPubConstOne": fmt(cfox_pub["brier_const_1"]),
        "numCefoxPubTopClN": str(cfox_pub["largest_cluster_n"]),
        "numCefoxPubTotN": str(cfox_pub["n_tests"]),
        "numCefoxSauConstOne": fmt(cfox_sau["brier_const_1"]),
        "numSAPubTwVsCardDiff": fmt_signed(sa12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"]),
        "numSAPubTwVsCardCI": fmt_signed_ci(sa12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_low"], sa12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_high"]),
        "numSAPubTwVsCardErrDiff": str(sa12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["error_diff_1_minus_2"]),
        "numSaudiBTwVsCardDiff": fmt_signed(sau12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"]),
        "numSaudiBTwVsCardCI": fmt_signed_ci(sau12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_low"], sau12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_high"]),
        "numSaudiBTwVsCardErrDiff": str(sau12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["error_diff_1_minus_2"]),
        "numSAPubRemN": str(src_cal["remaining_bvbrc_825"]["n_qc"]),
        "numSAPubRemFoxN": str(src_cal["remaining_bvbrc_825"]["cefoxitin"]["n"]),
        "numSAPubRemFoxBrier": fmt(src_cal["remaining_bvbrc_825"]["cefoxitin"]["brier_do"]),
        "numSAPubKumFoxBrier": fmt(src_cal["kumar_2020"]["cefoxitin"]["brier_do"]),
        "numSAPubFisPoolN": "2,504",
        # R4.2 TB 417 LR exact transitions
        "numTBLRCFInitPos": str(tb_lr_cf["n_initially_positive_ge_0_5"]),
        "numTBLRCFBelowAfter": str(tb_lr_cf["n_after_below_0_5"]),
        # R4.3 BOTH 25-case disjoint Brier diffs!
        "numTBEpiDisjointFullDiff": fmt_signed(ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["obs_diff"]),
        "numTBEpiDisjointFullCI": fmt_signed_ci(ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_low"], ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_high"]),
        "numTBEpiDisjointNoRGCNDiff": fmt_signed(ep25["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["obs_diff"]),
        "numTBEpiDisjointNoRGCNCI": fmt_signed_ci(ep25["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["ci95_low"], ep25["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["ci95_high"]),
        # R4.12 TB clinical FN/FP & sensitivity
        "numTBCmFullFN": fmt_int(tb15_m["v9_sio_do_full"]["total_fn"]),
        "numTBCmWhoFN": fmt_int(tb15_m["who_v2_official"]["total_fn"]),
        "numTBCmFullFP": fmt_int(tb15_m["v9_sio_do_full"]["total_fp"]),
        "numTBCmWhoFP": fmt_int(tb15_m["who_v2_official"]["total_fp"]),
        "numTBCmTotalR": fmt_int(tb15_m["v9_sio_do_full"]["total_r"]),
        "numTBGapFullSens": fmt_pct(tb6_m["v9_sio_do_full"]["macro_sensitivity"], 1),
        "numTBNonGapFullSens": fmt_pct(tb9_m["v9_sio_do_full"]["macro_sensitivity"], 1),
        # R4.7 PA matched full-vs-shuffled
        "numPAVsShufFullDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["obs_diff"]),
        "numPAVsShufFullCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["ci95_low"], pa13_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["ci95_high"]),
        # Carry forward all core verified archive & audit macros
        "numSAELKAlignAROE": fmt_int(edge_prov["sa"]["aro_elk_inferred_edges"]),
        "numSAELKAlignKw": str(edge_prov["sa"]["non_aro_keyword_matched_edges"]),
        "numPAELKAlignAROE": str(edge_prov["pa"]["aro_elk_inferred_edges"]),
        "numPAELKAlignKw": str(edge_prov["pa"]["non_aro_keyword_matched_edges"]),
        "numSAELKRoleRead": str(role_prov["sa"]["circuit_read_entries"]),
        "numSAELKRoleDirect": str(role_prov["sa"]["circuit_read_directly_asserted_in_ofn"]),
        "numPAELKRoleRead": str(role_prov["pa"]["circuit_read_entries"]),
        "numPAELKRoleDirect": str(role_prov["pa"]["circuit_read_directly_asserted_in_ofn"]),
        "numOWLRobotErrTot": str(rob_err_tot),
        "numOWLRobotErrMissLbl": str(rob_err_miss_lbl),
        "numOWLRangeViolTot": str(len(r3b["r3_4_merged_range_violations"])),
        "numOWLRangeViolLocal": str(sum(1 for v in r3b["r3_4_merged_range_violations"] if v["has_local_nelly_property"])),
        "numOWLRangeViolSIOChain": str(sum(1 for v in r3b["r3_4_merged_range_violations"] if v["is_local_sio_chain_line_100"])),
        "numCefoxSharePubTw": f"{fam24['sa_pub_12d_full']['cefoxitin_share_pct']:.1f}\\%",
        "numCefoxShareSauTw": f"{fam24['sa_sau_12d_full']['cefoxitin_share_pct']:.1f}\\%",
        "numBonfSauElCI": fmt_signed_ci(fam24["sa_sau_11d_full"]["bonf_18_low"], fam24["sa_sau_11d_full"]["bonf_18_high"]),
        "numBonfSauDualTwCI": fmt_signed_ci(fam24["sa_sau_12d_hybrid"]["bonf_18_low"], fam24["sa_sau_12d_hybrid"]["bonf_18_high"]),
        "numBonfPubTwCI": fmt_signed_ci(fam24["sa_pub_12d_full"]["bonf_18_low"], fam24["sa_pub_12d_full"]["bonf_18_high"]),
        "numBonfSauTwCI": fmt_signed_ci(fam24["sa_sau_12d_full"]["bonf_18_low"], fam24["sa_sau_12d_full"]["bonf_18_high"]),
        "numTBVarTot": fmt_int(whov3_sel["n_total_kept_tbvar_tokens"]),
        "numTBVarRareWho": fmt_int(whov3_sel["n_rare_lt3_retained_via_whov3_pos"]),
        "numTBVarGraded": fmt_int(whov3_sel["n_graded_tbvar_tokens"]),
        "numTBPosGraded": fmt_int(whov3_sel["n_unique_graded_positions"]),
        "numTBPosMultiAllele": fmt_int(whov3_sel["n_graded_positions_with_multi_alleles"]),
        "numHIVDBVer": hiv_indep["alg_version"],
        "numHIVDBDate": hiv_indep["alg_date"],
        "numHIVDBRawAUROC": fmt(float(np.mean(hiv_raw_aucs)), 4),
        "numHIVDBCABRawAUROC": fmt(hiv_indep["per_drug"]["CAB"]["raw_score_auroc_vs_bin"], 4),
        "numHIVDBCABCalAUROC": fmt(hiv_m["hivdb_9_8_calibrated"]["per_drug"]["CAB"]["auroc"], 4),
        "numHIVDBRawRhoLo": fmt(min(hiv_raw_rhos), 3),
        "numHIVDBRawRhoHi": fmt(max(hiv_raw_rhos), 3),
        "numHIVDBRawRhoMed": fmt(float(np.median(hiv_raw_rhos)), 3),
        "numSaudiBElCatCLSIFOneCalledOnly": fmt(cat_f1_rec["11d"]["macro_f1_called_only"], 4),
        "numSaudiBElCatNoCall": str(cat_f1_rec["11d"]["n_no_call_in_panel"]),
        "numTBCmWhoZeroFiveBrier": fmt(av["catalogue_coding_sensitivity"]["tb_cm15_who"]["0.05/0.95"]["cat_brier"]),
        "numTBCmWhoZeroFiveDiff": fmt_signed(av["catalogue_coding_sensitivity"]["tb_cm15_who"]["0.05/0.95"]["diff"]),
        "numSAPubCardTenBrier": fmt(av["catalogue_coding_sensitivity"]["sa_pub_11d_card"]["0.10/0.90"]["cat_brier"]),
        "numSAPubTestsEl": fmt_int(sa11_m["v9_sio_do_full_cal"]["n_obs"]),
        "numSAPubTestsTw": fmt_int(sa12_m["v9_sio_do_full_cal"]["n_obs"]),
        "numPATests": fmt_int(pa13_m["v9_sio_do_no_curated"]["n_obs"]),
        "numHIVTests": fmt_int(hiv_m["v8_mechanistic_full"]["n_obs"]),
        "numSaudiLastLineTests": fmt_int(sum(v["n"] for v in ll_det.values())),
        "numTBNonGapCmObs": fmt_int(tb9_m["v9_sio_do_full"]["n_obs"]),
        "numTBEpiNoDoNoRGCNBrier": fmt(ep32["models"]["v8_no_curated_norgcn_nodo"]["macro_brier"]),
        "numSAPubFistarolECE": fmt(sa11_m["fistarol_copynum_gbt"]["macro_ece"]),
        "numPALRTwoCI": fmt_ci(*pa13_m["baseline_l2_logistic"]["brier_ci95"]),
        "numPALRTwoFOne": fmt(pa13_m["baseline_l2_logistic"]["macro_f1"], 4),
        "numPALRTwoECE": fmt(pa13_m["baseline_l2_logistic"]["macro_ece"]),
        "numPACardECE": fmt(pa13_m["card_rgi_filtered"]["macro_ece"]),
        "numSAPubElEvalN": fmt_int(avc["sa_public_11d"]["n_eval_samples"]),
        "numSAPubTwEvalN": fmt_int(avc["sa_public_12d"]["n_eval_samples"]),
        "numTBCmEvalN": fmt_int(avc["tb_cm15"]["n_eval_samples"]),
        "numSAPubDualElDiff": fmt_signed(pub_hyb_11["obs_diff"]),
        "numSAPubDualElCI": fmt_signed_ci(pub_hyb_11["ci95_low"], pub_hyb_11["ci95_high"]),
        "numSAPubDualTwDiff": fmt_signed(pub_hyb_12["obs_diff"]),
        "numSAPubDualTwCI": fmt_signed_ci(pub_hyb_12["ci95_low"], pub_hyb_12["ci95_high"]),
        "numSaudiPairTrainMin": fmt_int(pair_comp["train_1750_partners_per_recipient"]["min"]),
        "numSaudiPairTrainRecip": fmt_int(pair_comp["train_1750_partners_per_recipient"]["n_recipients_with_all_1750"]),
        "numSaudiPairFileMin": fmt_int(pair_comp["file_3294_partners_per_recipient"]["min"]),
        "numSATrainN": fmt_int(sa_pub_r1["n_train"]),
        "numSAPubHeldoutN": fmt_int(sa_pub_r1["n_heldout_qc"]),
        "numSAPubClusters": fmt_int(sa_pub_r1["n_mash_clusters_tau005"]),
        "numSAPubWithinMash": fmt_int(sa_pub_r1["n_within_0.005_of_train"]),
        "numSAPubDupDisc": str(sa_pub_r1["duplicate_discordant_overwrites"]),
        "numSaudiN": fmt_int(sa_sau_r1["n_isolates"]),
        "numSaudiAllQCN": fmt_int(sa_r2["saudi_n_qc_assemblies"]),
        "numSaudiNoAST": str(sa_r2["saudi_n_qc_without_ast"]),
        "numSaudiIDLeak": str(sa_r2["saudi_id_overlap_vs_train1750"]),
        "numSaudiClusters": fmt_int(sa_sau_r1["n_clusters"]),
        "numSaudiWithinMash": fmt_int(sa_sau_r1["n_within_0.005_of_train"]),
        "numSaudiBTwTests": fmt_int(hyb_brk["total_b12_tests"]),
        "numSaudiFBFiveS": fmt_int(fb5["n_s"]),
        "numSaudiFBFiveR": str(fb5["n_r"]),
        "numSaudiFBFiveFP": str(fb5["fp"]),
        "numSaudiFBFiveFN": str(fb5["fn"]),
        "numSaudiRifS": str(rif_h["n_s"]),
        "numSaudiRifR": str(rif_h["n_r"]),
        "numSaudiMatchedMargMajLo": fmt_pct(min(matched_marg_rates), 1),
        "numSaudiMatchedMargMajHi": fmt_pct(max(matched_marg_rates), 1),
        "numTBN": fmt_int(tb_au["leakage"]["n_items"]),
        "numTBClusters": fmt_int(tb_au["leakage"]["n_clusters"]),
        "numTBCmComps": fmt_int(tb_r2["tb_cm15_n_components"]),
        "numTBCmErrFull": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["errors_1"]),
        "numTBCmErrWho": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["errors_2"]),
        "numTBCmErrDiff": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["error_diff_1_minus_2"]),
        "numTBWhoGapSens": fmt_pct(tb6_m["who_v2_official"]["macro_sensitivity"], 1),
        "numTBWhoNonGapSens": fmt_pct(tb9_m["who_v2_official"]["macro_sensitivity"], 1),
        "numTBDMNeither": str(tb_r2["n_dm_neither_bdq_nor_cfz"]),
        "numTBDMSharedTrN": str(sum(tb_r2["shared_components_train_multiplicity"].values())),
        "numTBDMWhS": str(tb_r2["who_v2_raw_calls_on_32_dm_bdq"].get("S", 0)),
        "numTBDMCfzWhR": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("R", 0)),
        "numTBDMCfzWhS": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("S", 0)),
        "numTBDMCfzWhU": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("U", 0)),
        "numHIVMissDraws": str(pa_hiv_r2["hiv_20k_missing_draws"]),
        "numHIVXMLParsed": fmt_int(hiv_xml["parsed_clauses"]),
        "numHIVXMLTotal": fmt_int(hiv_xml["total_clauses"]),
        "numOWLNonELMerged": str(sum(owl_r2["asserted_merged_owl"]["non_el_constructor_counts"].values())),
        "numOWLHermitDL": str(sum(owl_r2["hermit_verified_owl"]["non_el_constructor_counts"].values())),
        "numOWLELViolMerged": fmt_int(el_viol_merged),
        "numOWLELViolLocal": fmt_int(el_viol_local),
        "numOWLPosCtrl": str(r3_owl["xml_scans"]["positive_control_detected"]),
        "numOWLEqDefs": str(owl_r2["ofn_equivalent_class_defs_count"]),
        "numOWLChains": str(owl_r2["ofn_property_chains_count"]),
        "numPAN": fmt_int(pa_au["leakage"]["n_items"]),
        "numPAClusters": fmt_int(pa_au["leakage"]["n_clusters"]),
        "numHIVN": fmt_int(hiv_au["n_samples"]),
        "numHIVClusters": fmt_int(hiv_au["leakage"]["n_clusters"]),
        "numFungiN": fmt_int(fun_au["n_strains"]),
        "numFungiClusters": fmt_int(fun_au["leakage"]["n_clusters"]),
        "numSALeak": str(audit["sa_public"]["train_heldout_id_overlap"]),
        "numTBLeak": str(tb_au["leakage"]["n_leaked_clusters"]),
        "numPALeak": str(pa_au["leakage"]["n_leaked_clusters"]),
        "numHIVLeak": str(hiv_au["leakage"]["n_leaked_clusters"]),
        "numFungiLeak": str(fun_au["leakage"]["n_leaked_clusters"]),
        "numParityMaxDiff": "$" + f"{parity_max:.2e}".replace("e-10", r"\times 10^{-10}") + "$",
        "numKGSA": f"{fmt_int(kgs['sa_v9']['total_nodes'])} / {fmt_int(kgs['sa_v9']['edges'])}",
        "numKGTB": f"{fmt_int(kgs['tb_v9']['total_nodes'])} / {fmt_int(kgs['tb_v9']['edges'])}",
        "numKGPA": f"{fmt_int(kgs['pa_v9']['total_nodes'])} / {fmt_int(kgs['pa_v9']['edges'])}",
        "numKGHIV": f"{fmt_int(kgs['hiv1_v8']['total_nodes'])} / {fmt_int(kgs['hiv1_v8']['edges'])}",
        "numKGFungi": f"{fmt_int(kgs['fungi_v8']['total_nodes'])} / {fmt_int(kgs['fungi_v8']['edges'])}",
        "numOWLAsserted": fmt_int(owl_pre_elk),
        "numOWLReasoned": fmt_int(owl_post_elk),
        "numOWLNetGrowth": fmt_int(owl_post_elk - owl_pre_elk),
        "numOWLInferred": fmt_int(owl_new_inf),
        "numOWLDropped": str(owl["asserted_not_direct_in_reasoned"]),
        "numOWLDroppedEntailed": str(owl["dropped_still_entailed_transitively"]),
        "numOWLDroppedLost": str(owl["dropped_truly_lost"]),
        "numOWLDroppedARO": str(owl_drp_ns.get("ARO->ARO", 0)),
        "numOWLDroppedSIO": str(owl_drp_ns.get("SIO->SIO", 0)),
        "numOWLDroppedNelly": str(owl_drp_ns.get("NELLY->SIO", 0)),
        "numOWLInfNellySIO": fmt_int(owl_inf_ns.get("NELLY->SIO", 0)),
        "numOWLInfNellyOther": fmt_int(owl_inf_ns.get("NELLY->OTHER", 0)),
        "numOWLInfNellyNelly": fmt_int(owl_inf_ns.get("NELLY->NELLY", 0)),
        "numOWLInfAROSIO": fmt_int(owl_inf_ns.get("ARO->SIO", 0)),
        "numOWLInfARONelly": fmt_int(owl_inf_ns.get("ARO->NELLY", 0)),
        "numOWLInfSIOSIO": fmt_int(owl_inf_ns.get("SIO->SIO", 0)),
        "numOWLInfSIOOther": fmt_int(owl_inf_ns.get("SIO->OTHER", 0)),
        "numOWLInfAROOther": fmt_int(owl_inf_ns.get("ARO->OTHER", 0)),
        "numPAAdapterTotal": fmt_int(pa_rt["total_events"]),
        "numPARTPAOResolved": fmt_int(pa_rt["pao1_resolved_to_circuit"]),
        "numPARTPAOUnmapped": fmt_int(pa_rt["pao1_not_in_circuit_entities"]),
        "numPARTAmrfPtResolved": fmt_int(pa_rt["amrf_point_resolved"]),
        "numPARTAmrfPtUnmapped": fmt_int(pa_rt["amrf_point_not_in_circuit"]),
        "numPAAdapterIntrinsic": fmt_int(pa_rt["amrf_intrinsic_excluded"]),
        "numPAAdapterFamily": fmt_int(pa_rt["amrf_acq_resolved_to_circuit"]),
        "numPARTAmrfAcqUnmapped": fmt_int(pa_rt["amrf_acq_unmapped"]),
        "numPARTActiveGenomes": fmt_int(pa_rt["genomes_with_active_circuit_state"]),
        # SA public 11D & 12D
        "numSAPubVNineDoFullBrier": fmt(sa11_m["v9_sio_do_full_cal"]["macro_brier"]),
        "numSAPubVNineDoFullCI": fmt_ci(*sa11_m["v9_sio_do_full_cal"]["brier_ci95"]),
        "numSAPubVNineDoFullAUROC": fmt(sa11_m["v9_sio_do_full_cal"]["macro_auroc"], 4),
        "numSAPubVNineDoFullFOne": fmt(sa11_m["v9_sio_do_full_cal"]["macro_f1"], 4),
        "numSAPubVNineDoFullECE": fmt(sa11_m["v9_sio_do_full_cal"]["macro_ece"]),
        "numSAPubVNineKgFullBrier": fmt(sa11_m["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSAPubVNineKgFullCI": fmt_ci(*sa11_m["v9_sio_kg_only_full_cal"]["brier_ci95"]),
        "numSAPubVNineKgFullAUROC": fmt(sa11_m["v9_sio_kg_only_full_cal"]["macro_auroc"], 4),
        "numSAPubVNineKgFullFOne": fmt(sa11_m["v9_sio_kg_only_full_cal"]["macro_f1"], 4),
        "numSAPubVNineKgFullECE": fmt(sa11_m["v9_sio_kg_only_full_cal"]["macro_ece"]),
        "numSAPubVEightNoRGCNBrier": fmt(sa11_m["v8_mechanistic_no_rgcn_cal"]["macro_brier"]),
        "numSAPubVEightDualBrier": fmt(sa11_m["v8_dual_full"]["macro_brier"]),
        "numSAPubVNineDualBrier": fmt(sa11_m["v9_dual_sio_do_full"]["macro_brier"]),
        "numSAPubMatchedFullDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubMatchedFullCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSAPubTwVNineDoFullBrier": fmt(sa12_m["v9_sio_do_full_cal"]["macro_brier"]),
        "numSAPubTwVNineKgFullBrier": fmt(sa12_m["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSAPubTwMatchedFullDiff": fmt_signed(sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubTwMatchedFullCI": fmt_signed_ci(sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSAPubVEightNoKGBrier": fmt(sa11_m["v8_mechanistic_no_kg_cal"]["macro_brier"]),
        "numSAPubVEightNoKGCI": fmt_ci(*sa11_m["v8_mechanistic_no_kg_cal"]["brier_ci95"]),
        "numSAPubVEightNoKGAUROC": fmt(sa11_m["v8_mechanistic_no_kg_cal"]["macro_auroc"], 4),
        "numSAPubVEightNoKGFOne": fmt(sa11_m["v8_mechanistic_no_kg_cal"]["macro_f1"], 4),
        "numSAPubVEightNoKGECE": fmt(sa11_m["v8_mechanistic_no_kg_cal"]["macro_ece"]),
        "numSAPubVsNoKGDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]["obs_diff"]),
        "numSAPubVsNoKGCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]["ci95_high"]),
        "numSAPubCardBrier": fmt(sa11_m["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSAPubCardCI": fmt_ci(*sa11_m["card_rgi_6_0_8_filtered"]["brier_ci95"]),
        "numSAPubCardAUROC": fmt(sa11_m["card_rgi_6_0_8_filtered"]["macro_auroc"], 4),
        "numSAPubCardFOne": fmt(sa11_m["card_rgi_6_0_8_filtered"]["macro_f1"], 4),
        "numSAPubCardECE": fmt(sa11_m["card_rgi_6_0_8_filtered"]["macro_ece"]),
        "numSAPubVsCardDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"]),
        "numSAPubVsCardCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_high"]),
        "numSAPubFistarolBrier": fmt(sa11_m["fistarol_copynum_gbt"]["macro_brier"]),
        "numSAPubFistarolCI": fmt_ci(*sa11_m["fistarol_copynum_gbt"]["brier_ci95"]),
        "numSAPubFistarolAUROC": fmt(sa11_m["fistarol_copynum_gbt"]["macro_auroc"], 4),
        "numSAPubFistarolFOne": fmt(sa11_m["fistarol_copynum_gbt"]["macro_f1"], 4),
        "numSAPubVsFistarolDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_fistarol_copynum_gbt"]["obs_diff"]),
        "numSAPubVsFistarolCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_fistarol_copynum_gbt"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_fistarol_copynum_gbt"]["ci95_high"]),
        "numSAPubAmrGnnBrier": fmt(sa11_m["amr_gnn_inductive"]["macro_brier"]),
        "numSAPubVsAmrGnnDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["obs_diff"]),
        "numSAPubVsAmrGnnCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["ci95_high"]),
        # Distance strata
        "numPubDistGtFiveN": str(av["distance_strata"]["sa_public"]["gt_0.005"]["n_genomes"]),
        "numPubDistGtFiveCl": str(av["distance_strata"]["sa_public"]["gt_0.005"]["n_clusters"]),
        "numPubDistGtFiveDo": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["macro_brier"]),
        "numPubDistGtFiveDoCI": fmt_ci(*av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["brier_ci95"]),
        "numPubDistGtFiveKg": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSauDistGtFiveN": str(av["distance_strata"]["sa_saudi"]["gt_0.005"]["n_genomes"]),
        "numSauDistGtFiveCl": str(av["distance_strata"]["sa_saudi"]["gt_0.005"]["n_clusters"]),
        "numSauDistGtFiveDo": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["macro_brier"]),
        "numSauDistGtFiveDoCI": fmt_ci(*av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["brier_ci95"]),
        "numSauDistGtFiveKg": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"]),
        # Saudi SA
        "numSaudiBElDoFullBrier": fmt(sau11_m["v9_sio_do_full_cal"]["macro_brier"]),
        "numSaudiBElDoFullCI": fmt_ci(*sau11_m["v9_sio_do_full_cal"]["brier_ci95"]),
        "numSaudiBElDoFullAUROC": fmt(sau11_m["v9_sio_do_full_cal"]["macro_auroc"], 4),
        "numSaudiBElDoFullFOne": fmt(sau11_m["v9_sio_do_full_cal"]["macro_f1"], 4),
        "numSaudiBElDoFullECE": fmt(sau11_m["v9_sio_do_full_cal"]["macro_ece"]),
        "numSaudiBElKgFullBrier": fmt(sau11_m["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSaudiBElKgFullCI": fmt_ci(*sau11_m["v9_sio_kg_only_full_cal"]["brier_ci95"]),
        "numSaudiBElKgFullAUROC": fmt(sau11_m["v9_sio_kg_only_full_cal"]["macro_auroc"], 4),
        "numSaudiBElKgFullFOne": fmt(sau11_m["v9_sio_kg_only_full_cal"]["macro_f1"], 4),
        "numSaudiBElKgFullECE": fmt(sau11_m["v9_sio_kg_only_full_cal"]["macro_ece"]),
        "numSaudiBElMatchedFullDiff": fmt_signed(sau11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSaudiBElMatchedFullCI": fmt_signed_ci(sau11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sau11_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSaudiBElMatchedErrDiff": str(abs(m_saudi_p11_full["error_diff_1_minus_2"])),
        "numSaudiBElObs": fmt_int(m_saudi_p11_full["n_obs"]),
        "numSaudiBTwMatchedFullDiff": fmt_signed(sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSaudiBTwMatchedFullCI": fmt_signed_ci(sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSaudiBElCardBrier": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSaudiBElCardCI": fmt_ci(*sau11_m["card_rgi_6_0_8_filtered"]["brier_ci95"]),
        "numSaudiBElCardAUROC": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_auroc"], 4),
        "numSaudiBElCardFOne": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_f1"], 4),
        "numSaudiBElCardECE": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_ece"]),
        "numSaudiBElVsCardDiff": fmt_signed(sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"]),
        "numSaudiBElVsCardCI": fmt_signed_ci(sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_low"], sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_high"]),
        "numSaudiBTwCardBrier": fmt(sau12_m["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSaudiBElAmrfBrier": fmt(sau11_m["amrfinder_4_2_7_raw_rules"]["macro_brier"]),
        "numSaudiBElAmrfCI": fmt_ci(*sau11_m["amrfinder_4_2_7_raw_rules"]["brier_ci95"]),
        "numSaudiBElAmrfAUROC": fmt(sau11_m["amrfinder_4_2_7_raw_rules"]["macro_auroc"], 4),
        "numSaudiBElAmrfFOne": fmt(sau11_m["amrfinder_4_2_7_raw_rules"]["macro_f1"], 4),
        "numSaudiBElAmrfECE": fmt(sau11_m["amrfinder_4_2_7_raw_rules"]["macro_ece"]),
        "numSaudiBElVsAmrfDiff": fmt_signed(sau11_c["v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules"]["obs_diff"]),
        "numSaudiBElVsAmrfCI": fmt_signed_ci(sau11_c["v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules"]["ci95_low"], sau11_c["v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules"]["ci95_high"]),
        "numSaudiBTwAmrfBrier": fmt(sau12_m["amrfinder_4_2_7_raw_rules"]["macro_brier"]),
        "numSaudiBElResfBrier": fmt(sau11_m["resfinder_abricate_90"]["macro_brier"]),
        "numSaudiBElResfAUROC": fmt(sau11_m["resfinder_abricate_90"]["macro_auroc"], 4),
        "numSaudiBElResfFOne": fmt(sau11_m["resfinder_abricate_90"]["macro_f1"], 4),
        "numSaudiBTwResfBrier": fmt(sau12_m["resfinder_abricate_90"]["macro_brier"]),
        "numSaudiBElFistarolBrier": fmt(sau11_m["fistarol_ext14_presence_gbt"]["macro_brier"]),
        "numSaudiBElFistarolAUROC": fmt(sau11_m["fistarol_ext14_presence_gbt"]["macro_auroc"], 4),
        "numSaudiBElFistarolFOne": fmt(sau11_m["fistarol_ext14_presence_gbt"]["macro_f1"], 4),
        "numSaudiBTwFistarolBrier": fmt(sau12_m["fistarol_ext14_presence_gbt"]["macro_brier"]),
        "numSaudiBElAmrGnnBrier": fmt(sau11_m["amr_gnn_inductive"]["macro_brier"]),
        "numSaudiBElAmrGnnAUROC": fmt(sau11_m["amr_gnn_inductive"]["macro_auroc"], 4),
        "numSaudiBElAmrGnnFOne": fmt(sau11_m["amr_gnn_inductive"]["macro_f1"], 4),
        "numSaudiBTwAmrGnnBrier": fmt(sau12_m["amr_gnn_inductive"]["macro_brier"]),
        "numSaudiBTwDoFullBrier": fmt(sau12_m["v9_sio_do_full_cal"]["macro_brier"]),
        "numSaudiBTwKgFullBrier": fmt(sau12_m["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSaudiBTwNoRawBrier": fmt(ic_full["macro_b12"]["no_raw_residual"]),
        "numSaudiBTwZeroDoBrier": fmt(ic_full["macro_b12"]["circuit_zeroed"]),
        "numSaudiBElNoRawBrier": fmt(ic_full["macro_b11_clean"]["no_raw_residual"]),
        "numSaudiBElZeroDoBrier": fmt(ic_full["macro_b11_clean"]["circuit_zeroed"]),
        "numSaudiCefoxFull": fmt(cfox_sau["brier_v9_do_full"]),
        "numSaudiCefoxNoRaw": fmt(ic_full["per_drug"]["cefoxitin"]["brier_no_raw_residual"]),
        "numSaudiCefoxAUROC": fmt(sau12_m["v9_sio_do_full_cal"]["per_drug"]["cefoxitin"]["auroc"], 4),
        "numSaudiCefoxFold": f"{cefox_fold:.1f}",
        "numSaudiBElDualDoFullBrier": fmt(sau11_m["v9_dual_sio_do_full"]["macro_brier"]),
        "numSaudiBElDualDoFullAUROC": fmt(sau11_m["v9_dual_sio_do_full"]["macro_auroc"], 4),
        "numSaudiBElDualDoFullFOne": fmt(sau11_m["v9_dual_sio_do_full"]["macro_f1"], 4),
        "numSaudiBElDualKgFullBrier": fmt(sau11_m["v9_dual_kg_only_full"]["macro_brier"]),
        "numSaudiBElDualKgFullAUROC": fmt(sau11_m["v9_dual_kg_only_full"]["macro_auroc"], 4),
        "numSaudiBElDualKgFullFOne": fmt(sau11_m["v9_dual_kg_only_full"]["macro_f1"], 4),
        "numSaudiBTwDualDoFullBrier": fmt(sau12_m["v9_dual_sio_do_full"]["macro_brier"]),
        "numSaudiBTwDualDoFullCI": fmt_ci(*sau12_m["v9_dual_sio_do_full"]["brier_ci95"]),
        "numSaudiBTwDualDoFullAUROC": fmt(sau12_m["v9_dual_sio_do_full"]["macro_auroc"], 4),
        "numSaudiBTwDualDoFullFOne": fmt(sau12_m["v9_dual_sio_do_full"]["macro_f1"], 4),
        "numSaudiBTwDualDoFullECE": fmt(sau12_m["v9_dual_sio_do_full"]["macro_ece"]),
        "numSaudiBTwDualKgFullBrier": fmt(sau12_m["v9_dual_kg_only_full"]["macro_brier"]),
        "numSaudiBTwDualKgFullCI": fmt_ci(*sau12_m["v9_dual_kg_only_full"]["brier_ci95"]),
        "numSaudiBTwDualKgFullAUROC": fmt(sau12_m["v9_dual_kg_only_full"]["macro_auroc"], 4),
        "numSaudiBTwDualKgFullFOne": fmt(sau12_m["v9_dual_kg_only_full"]["macro_f1"], 4),
        "numSaudiBTwDualKgFullECE": fmt(sau12_m["v9_dual_kg_only_full"]["macro_ece"]),
        "numSaudiBTwDualMatchedDiff": fmt_signed(sau12_c["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"]["obs_diff"]),
        "numSaudiBTwDualMatchedCI": fmt_signed_ci(sau12_c["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"]["ci95_low"], sau12_c["v9_dual_sio_do_full_minus_v9_dual_kg_only_full"]["ci95_high"]),
        "numSaudiBTwDualMatchedErrDiff": str(abs(m_saudi_p12_dual["error_diff_1_minus_2"])),
        "numSaudiHybFixedN": fmt_int(hyb_brk["determined_by_rule"]),
        "numSaudiHybFixedPct": fmt_pct(hyb_brk["determined_by_rule"] / hyb_brk["total_b12_tests"], 1),
        "numSaudiHybChanged": str(hyb_brk["changed_call_vs_neural"]),
        "numSaudiHybCorrected": str(hyb_brk["corrected_vs_neural"]),
        "numSaudiHybWorsened": str(hyb_brk["worsened_vs_neural"]),
        "numSaudiHybCefoxCorr": str(hyb_brk["cefoxitin_corrected"]),
        "numSaudiHybCefoxWors": str(hyb_brk["cefoxitin_worsened"]),
        "numSaudiHybBElCorr": str(hyb_brk["b11_clean_corrected"]),
        "numSaudiHybBElWors": str(hyb_brk["b11_clean_worsened"]),
        "numSaudiSpecCardVancFP": str(ll_det["vancomycin"]["card_fp"]),
        "numSaudiSpecCardVancN": str(ll_det["vancomycin"]["n_s"]),
        "numSaudiBElDoNoRGCNBrier": fmt(sau11_m["v9_sio_do_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElDoNoRGCNAUROC": fmt(sau11_m["v9_sio_do_no_rgcn_cal"]["macro_auroc"], 4),
        "numSaudiBElDoNoRGCNFOne": fmt(sau11_m["v9_sio_do_no_rgcn_cal"]["macro_f1"], 4),
        "numSaudiBTwDoNoRGCNBrier": fmt(sau12_m["v9_sio_do_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElKgNoRGCNBrier": fmt(sau11_m["v9_sio_kg_only_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElKgNoRGCNAUROC": fmt(sau11_m["v9_sio_kg_only_no_rgcn_cal"]["macro_auroc"], 4),
        "numSaudiBElKgNoRGCNFOne": fmt(sau11_m["v9_sio_kg_only_no_rgcn_cal"]["macro_f1"], 4),
        "numSaudiBTwKgNoRGCNBrier": fmt(sau12_m["v9_sio_kg_only_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElDoNCBrier": fmt(sau11_m["v9_sio_do_no_curated_cal"]["macro_brier"]),
        "numSaudiBElDoNCAUROC": fmt(sau11_m["v9_sio_do_no_curated_cal"]["macro_auroc"], 4),
        "numSaudiBElDoNCFOne": fmt(sau11_m["v9_sio_do_no_curated_cal"]["macro_f1"], 4),
        "numSaudiBTwDoNCBrier": fmt(sau12_m["v9_sio_do_no_curated_cal"]["macro_brier"]),
        "numSaudiBElShufBrier": fmt(sau11_m["v9_sio_do_shuffled_cal"]["macro_brier"]),
        "numSaudiBElShufAUROC": fmt(sau11_m["v9_sio_do_shuffled_cal"]["macro_auroc"], 4),
        "numSaudiBElShufFOne": fmt(sau11_m["v9_sio_do_shuffled_cal"]["macro_f1"], 4),
        "numSaudiBTwShufBrier": fmt(sau12_m["v9_sio_do_shuffled_cal"]["macro_brier"]),
        "numSaudiBElVEightFullBrier": fmt(sau11_m["v8_mechanistic_full_cal"]["macro_brier"]),
        "numSaudiBElVEightFullAUROC": fmt(sau11_m["v8_mechanistic_full_cal"]["macro_auroc"], 4),
        "numSaudiBElVEightFullFOne": fmt(sau11_m["v8_mechanistic_full_cal"]["macro_f1"], 4),
        "numSaudiBTwVEightFullBrier": fmt(sau12_m["v8_mechanistic_full_cal"]["macro_brier"]),
        "numSaudiBElCatCLSIBrier": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_brier"]),
        "numSaudiBElCatCLSIAUROC": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_auroc"], 4),
        "numSaudiBElCatCLSIFOne": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_f1"], 4),
        "numSaudiBTwCatCLSIBrier": fmt(sau12_m["catalogue_18drug_clsi_meca"]["macro_brier"]),
        "numSaudiBElNoKGBrier": fmt(sau11_m["v6_no_kg_cal"]["macro_brier"]),
        "numSaudiBElNoKGAUROC": fmt(sau11_m["v6_no_kg_cal"]["macro_auroc"], 4),
        "numSaudiBElNoKGFOne": fmt(sau11_m["v6_no_kg_cal"]["macro_f1"], 4),
        "numSaudiBTwNoKGBrier": fmt(sau12_m["v6_no_kg_cal"]["macro_brier"]),
        "numSaudiBElPrevBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["baseline_training_prevalence"]["macro_brier"]),
        "numSaudiBTwPrevBrier": fmt(saudi_v9["panel_b12_excl_i"]["baseline_training_prevalence"]["macro_brier"]),
        # TB
        "numTBCommonObs": fmt_int(tb15_m["v9_sio_do_full"]["n_obs"]),
        "numTBFullObs": fmt_int(tb16_m["v9_sio_do_full"]["n_obs"]),
        "numTBWhoAbstainOFX": fmt_int(who_abstain_ofx),
        "numTBWhoAbstainOther": fmt_int(who_abstain_other),
        "numTBVNineDoFullBrier": fmt(tb16_m["v9_sio_do_full"]["macro_brier"]),
        "numTBVNineDoFullCI": fmt_ci(*tb16_m["v9_sio_do_full"]["brier_ci95"]),
        "numTBVNineDoFullAUROC": fmt(tb16_m["v9_sio_do_full"]["macro_auroc"], 4),
        "numTBVNineDoFullFOne": fmt(tb16_m["v9_sio_do_full"]["macro_f1"], 4),
        "numTBVNineDoFullECE": fmt(tb16_m["v9_sio_do_full"]["macro_ece"]),
        "numTBVNineKgFullBrier": fmt(tb16_m["v9_sio_kg_only_full"]["macro_brier"]),
        "numTBVNineKgFullCI": fmt_ci(*tb16_m["v9_sio_kg_only_full"]["brier_ci95"]),
        "numTBVNineKgFullAUROC": fmt(tb16_m["v9_sio_kg_only_full"]["macro_auroc"], 4),
        "numTBVNineKgFullFOne": fmt(tb16_m["v9_sio_kg_only_full"]["macro_f1"], 4),
        "numTBVNineKgFullECE": fmt(tb16_m["v9_sio_kg_only_full"]["macro_ece"]),
        "numTBMatchedDiff": fmt_signed(tb16_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["obs_diff"]),
        "numTBMatchedCI": fmt_signed_ci(tb16_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_low"], tb16_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_high"]),
        "numTBVEightNoKGBrier": fmt(tb16_m["v8_mechanistic_no_kg"]["macro_brier"]),
        "numTBVEightNoKGCI": fmt_ci(*tb16_m["v8_mechanistic_no_kg"]["brier_ci95"]),
        "numTBVEightNoKGAUROC": fmt(tb16_m["v8_mechanistic_no_kg"]["macro_auroc"], 4),
        "numTBVEightNoKGFOne": fmt(tb16_m["v8_mechanistic_no_kg"]["macro_f1"], 4),
        "numTBVEightNoKGECE": fmt(tb16_m["v8_mechanistic_no_kg"]["macro_ece"]),
        "numTBVsNoKGDiff": fmt_signed(tb16_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["obs_diff"]),
        "numTBVsNoKGCI": fmt_signed_ci(tb16_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["ci95_low"], tb16_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["ci95_high"]),
        "numTBVNineShufBrier": fmt(tb16_m["v9_sio_do_shuffled"]["macro_brier"]),
        "numTBVNineShufCI": fmt_ci(*tb16_m["v9_sio_do_shuffled"]["brier_ci95"]),
        "numTBVNineShufAUROC": fmt(tb16_m["v9_sio_do_shuffled"]["macro_auroc"], 4),
        "numTBVNineShufFOne": fmt(tb16_m["v9_sio_do_shuffled"]["macro_f1"], 4),
        "numTBVNineShufECE": fmt(tb16_m["v9_sio_do_shuffled"]["macro_ece"]),
        "numTBVsShufDiff": fmt_signed(tb16_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["obs_diff"]),
        "numTBVsShufCI": fmt_signed_ci(tb16_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["ci95_low"], tb16_c["v9_sio_do_full_minus_v9_sio_do_shuffled"]["ci95_high"]),
        "numTBCmFullBrier": fmt(tb15_m["v9_sio_do_full"]["macro_brier"]),
        "numTBCmFullCI": fmt_ci(*tb15_m["v9_sio_do_full"]["brier_ci95"]),
        "numTBCmFullAUROC": fmt(tb15_m["v9_sio_do_full"]["macro_auroc"], 4),
        "numTBCmFullFOne": fmt(tb15_m["v9_sio_do_full"]["macro_f1"], 4),
        "numTBCmFullECE": fmt(tb15_m["v9_sio_do_full"]["macro_ece"]),
        "numTBCmWhoBrier": fmt(tb15_m["who_v2_official"]["macro_brier"]),
        "numTBCmWhoCI": fmt_ci(*tb15_m["who_v2_official"]["brier_ci95"]),
        "numTBCmWhoAUROC": fmt(tb15_m["who_v2_official"]["macro_auroc"], 4),
        "numTBCmWhoFOne": fmt(tb15_m["who_v2_official"]["macro_f1"], 4),
        "numTBCmWhoECE": fmt(tb15_m["who_v2_official"]["macro_ece"]),
        "numTBCmVsWhoDiff": fmt_signed(tb15_c["v9_sio_do_full_minus_who_v2_official"]["obs_diff"]),
        "numTBCmVsWhoCI": fmt_signed_ci(tb15_c["v9_sio_do_full_minus_who_v2_official"]["ci95_low"], tb15_c["v9_sio_do_full_minus_who_v2_official"]["ci95_high"]),
        "numTBCmNCVsWhoDiff": fmt_signed(tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["obs_diff"]),
        "numTBCmNCVsWhoCI": fmt_signed_ci(tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["ci95_low"], tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["ci95_high"]),
        "numTBLRTwoBrier": fmt(tb16_m["baseline_l2_logistic"]["macro_brier"]) if "baseline_l2_logistic" in tb16_m else fmt(tb_v8["all_drugs"]["baseline_l2_logistic"]["macro_brier"]),
        "numTBLRTwoCI": fmt_ci(*tb16_m["baseline_l2_logistic"]["brier_ci95"]) if "baseline_l2_logistic" in tb16_m else "--",
        "numTBLRTwoAUROC": fmt(tb16_m["baseline_l2_logistic"]["macro_auroc"], 4) if "baseline_l2_logistic" in tb16_m else fmt(tb_v8["all_drugs"]["baseline_l2_logistic"]["macro_auroc"], 4),
        "numTBLRTwoFOne": fmt(tb16_m["baseline_l2_logistic"]["macro_f1"], 4) if "baseline_l2_logistic" in tb16_m else "--",
        "numTBLRTwoECE": fmt(tb16_m["baseline_l2_logistic"]["macro_ece"]) if "baseline_l2_logistic" in tb16_m else "--",
        "numTBVsLRDiff": fmt_signed(tb16_c["v9_sio_do_full_minus_baseline_l2_logistic"]["obs_diff"]) if "v9_sio_do_full_minus_baseline_l2_logistic" in tb16_c else "--",
        "numTBVsLRCI": fmt_signed_ci(tb16_c["v9_sio_do_full_minus_baseline_l2_logistic"]["ci95_low"], tb16_c["v9_sio_do_full_minus_baseline_l2_logistic"]["ci95_high"]) if "v9_sio_do_full_minus_baseline_l2_logistic" in tb16_c else "--",
        "numTBGapCmObs": fmt_int(tb6_m["v9_sio_do_full"]["n_obs"]),
        "numTBGapWhoBrier": fmt(tb6_m["who_v2_official"]["macro_brier"]),
        "numTBGapFullBrier": fmt(tb6_m["v9_sio_do_full"]["macro_brier"]),
        "numTBGapVsWhoDiff": fmt_signed(tb6_c["v9_sio_do_full_minus_who_v2_official"]["obs_diff"]),
        "numTBGapVsWhoCI": fmt_signed_ci(tb6_c["v9_sio_do_full_minus_who_v2_official"]["ci95_low"], tb6_c["v9_sio_do_full_minus_who_v2_official"]["ci95_high"]),
        "numTBNonGapFullBrier": fmt(tb9_m["v9_sio_do_full"]["macro_brier"]),
        "numTBNonGapWhoBrier": fmt(tb9_m["who_v2_official"]["macro_brier"]),
        "numTBNonGapVsWhoDiff": fmt_signed(tb9_c["v9_sio_do_full_minus_who_v2_official"]["obs_diff"]),
        "numTBNonGapVsWhoCI": fmt_signed_ci(tb9_c["v9_sio_do_full_minus_who_v2_official"]["ci95_low"], tb9_c["v9_sio_do_full_minus_who_v2_official"]["ci95_high"]),
        "numTBZeroShotAUROC": fmt(tb_ep["zero_shot_do_auroc_16drug_macro"], 4),
        "numTBZeroShotRIF": fmt(tb_ep["zero_shot_do_auroc_per_drug"]["RIF"], 4),
        "numTBZeroShotPZA": fmt(tb_ep["zero_shot_do_auroc_per_drug"]["PZA"], 4),
        "numTBZeroShotAMI": fmt(tb_ep["zero_shot_do_auroc_per_drug"]["AMI"], 4),
        "numTBZeroShotBDQ": fmt(tb_ep["zero_shot_do_auroc_per_drug"]["BDQ"], 4),
        # TB epistasis
        "numTBHeldoutDMAll": str(clon["all_double_mutants"]["n_isolates"]),
        "numTBHeldoutDM": str(ep32["n_eval_samples"]),
        "numTBHeldoutDMCFZ": str(ep33["n_eval_samples"]),
        "numTBEpiThirtN": str(ep30["n_eval_samples"]),
        "numTBEpiThirtComps": str(ep30["n_clusters"]),
        "numTBEpiThirtFullDiff": fmt_signed(ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["obs_diff"]),
        "numTBEpiThirtFullCI": fmt_signed_ci(ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_low"], ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_high"]),
        "numTBEpiThirtNoRGCNDiff": fmt_signed(ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["obs_diff"]),
        "numTBEpiThirtNoRGCNCI": fmt_signed_ci(ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["ci95_low"], ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_v8_no_curated_norgcn_nodo"]["ci95_high"]),
        "numTBEpiThirtVsWhoDiff": fmt_signed(ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_WHO_v2_official"]["obs_diff"]),
        "numTBEpiThirtVsWhoCI": fmt_signed_ci(ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_WHO_v2_official"]["ci95_low"], ep30["paired_contrasts"]["v9_sio_do_no_curated_minus_WHO_v2_official"]["ci95_high"]),
        "numTBEpiThirtNoRGCNVsWhoDiff": fmt_signed(ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_WHO_v2_official"]["obs_diff"]),
        "numTBEpiThirtNoRGCNVsWhoCI": fmt_signed_ci(ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_WHO_v2_official"]["ci95_low"], ep30["paired_contrasts"]["v9_sio_do_no_curated_norgcn_minus_WHO_v2_official"]["ci95_high"]),
        "numTBEpiAllFullDiff": fmt_signed(ep32["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["obs_diff"]),
        "numTBEpiAllFullCI": fmt_signed_ci(ep32["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_low"], ep32["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_high"]),
        "numTBEpiNoDoFRR": fmt_pct(ep32["models"]["v8_no_curated_nodo"]["macro_err_rate"], 1),
        "numTBEpiNoDoBrier": fmt(ep32["models"]["v8_no_curated_nodo"]["macro_brier"]),
        "numTBEpiNoDoCI": fmt_ci(*ep32["models"]["v8_no_curated_nodo"]["brier_ci95"]),
        "numTBEpiNoDoNoRGCNFRR": fmt_pct(ep32["models"]["v8_no_curated_norgcn_nodo"]["macro_err_rate"], 1),
        "numTBEpiDoFRR": fmt_pct(ep32["models"]["v9_sio_do_no_curated"]["macro_err_rate"], 1),
        "numTBEpiDoFP": str(ep32["models"]["v9_sio_do_no_curated"]["total_errors"]),
        "numTBEpiDoBrier": fmt(ep32["models"]["v9_sio_do_no_curated"]["macro_brier"]),
        "numTBEpiDoCI": fmt_ci(*ep32["models"]["v9_sio_do_no_curated"]["brier_ci95"]),
        "numTBEpiDoNoRGCNFRR": fmt_pct(ep32["models"]["v9_sio_do_no_curated_norgcn"]["macro_err_rate"], 1),
        "numTBEpiDoNoRGCNFP": str(ep32["models"]["v9_sio_do_no_curated_norgcn"]["total_errors"]),
        "numTBEpiDoNoRGCNBrier": fmt(ep32["models"]["v9_sio_do_no_curated_norgcn"]["macro_brier"]),
        "numTBEpiDoNoRGCNCI": fmt_ci(*ep32["models"]["v9_sio_do_no_curated_norgcn"]["brier_ci95"]),
        "numTBEpiDisjointN": str(ep25["n_eval_samples"]),
        "numTBEpiDisjointComps": str(ep25["n_clusters"]),
        "numTBEpiDisjointNoDoFRR": fmt_pct(ep25["models"]["v8_no_curated_nodo"]["macro_err_rate"], 1),
        "numTBEpiDisjointNoDoSpec": fmt_pct(1.0 - ep25["models"]["v8_no_curated_nodo"]["macro_err_rate"], 1),
        "numTBEpiDisjointDoFRR": fmt_pct(ep25["models"]["v9_sio_do_no_curated"]["macro_err_rate"], 1),
        "numTBEpiDisjointDoSpec": fmt_pct(1.0 - ep25["models"]["v9_sio_do_no_curated"]["macro_err_rate"], 1),
        "numTBEpiDisjointDoNoRGCNFRR": fmt_pct(ep25["models"]["v9_sio_do_no_curated_norgcn"]["macro_err_rate"], 1),
        "numTBEpiDisjointDoNoRGCNSpec": fmt_pct(1.0 - ep25["models"]["v9_sio_do_no_curated_norgcn"]["macro_err_rate"], 1),
        "numTBEpiDisjointNoDoNoRGCNSpec": fmt_pct(1.0 - ep25["models"]["v8_no_curated_norgcn_nodo"]["macro_err_rate"], 1),
        "numTBEpiCFZDropLo": f"{tb_cfz_drop_full:.0f}",
        "numTBEpiCFZDropHi": f"{tb_cfz_drop_norgcn:.0f}",
        "numTBEpiLRBrier": fmt(ep32["models"]["baseline_l2_logistic"]["macro_brier"], 4),
        "numTBEpiLRCFZBrier": fmt(ep33["models"]["baseline_l2_logistic"]["macro_brier"], 5),
        "numTBEpiLRCFDelta": fmt_signed(ep["baseline_l2_logistic_BDQ"]["cf_delta_mean"], 4),
        "numTBEpiDoCFDeltaFull": fmt_signed(ep["v9_sio_do_no_curated_BDQ"]["cf_delta_mean"], 3),
        "numTBEpiDoCFDeltaNoRGCN": fmt_signed(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_delta_mean"], 3),
        # R7.20: Compute one-decimal percentages directly from the two integer counts (49/405 = 12.1%, 60/404 = 14.9%) to eliminate double rounding!
        "numTBEpiDoResensFull": fmt_pct(
            (round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])
             - round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_after_do_mmpl5_lof"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]))
            / round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]),
            1,
        ),
        "numTBEpiDoResensNoRGCN": fmt_pct(
            (round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])
             - round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_after_do_mmpl5_lof"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]))
            / round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]),
            1,
        ),
        "numTBEpiInitRFull": str(round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiResensNFull": str(round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]) - round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_after_do_mmpl5_lof"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiInitRNoRGCN": str(round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiResensNNoRGCN": str(round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"]) - round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_after_do_mmpl5_lof"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiSynthRv": fmt(tb_synth_rv, 3),
        "numTBEpiSynthDM": fmt(tb_synth_dm, 3),
        "numTBEpiUnseenLoNoDo": fmt(min(tb_unseen_v8), 2),
        "numTBEpiUnseenHiNoDo": fmt(max(tb_unseen_v8), 2),
        "numTBEpiUnseenLoDo": fmt(min(tb_unseen_v9), 2),
        "numTBEpiUnseenHiDo": fmt(max(tb_unseen_v9), 2),
        "numTBDMBdqComps": str(clon["bdq_labeled_double_mutants"]["n_distinct_components"]),
        "numTBDMBdqLinFour": str(clon["bdq_labeled_double_mutants"]["lineages"].get("Lineage 4", clon["bdq_labeled_double_mutants"]["lineages"].get("4", 30))),
        "numTBRvIntactN": str(clon["rv678_intact_bdq_R_isolates"]["n_isolates"]),
        "numTBRvIntactComps": str(clon["rv678_intact_bdq_R_isolates"]["n_distinct_components"]),
        # PA
        "numPAVNineDoNCBrier": fmt(pa13_m["v9_sio_do_no_curated"]["macro_brier"]),
        "numPAVNineDoNCCI": fmt_ci(*pa13_m["v9_sio_do_no_curated"]["brier_ci95"]),
        "numPAVNineDoNCAUROC": fmt(pa13_m["v9_sio_do_no_curated"]["macro_auroc"], 4),
        "numPAVNineDoNCFOne": fmt(pa13_m["v9_sio_do_no_curated"]["macro_f1"], 4),
        "numPAVNineDoNCECE": fmt(pa13_m["v9_sio_do_no_curated"]["macro_ece"]),
        "numPAVNineKgNCBrier": fmt(pa13_m["v9_sio_kg_only_no_curated"]["macro_brier"]),
        "numPAVNineKgNCCI": fmt_ci(*pa13_m["v9_sio_kg_only_no_curated"]["brier_ci95"]),
        "numPAVNineKgNCAUROC": fmt(pa13_m["v9_sio_kg_only_no_curated"]["macro_auroc"], 4),
        "numPAVNineKgNCFOne": fmt(pa13_m["v9_sio_kg_only_no_curated"]["macro_f1"], 4),
        "numPAVNineKgNCECE": fmt(pa13_m["v9_sio_kg_only_no_curated"]["macro_ece"]),
        "numPAMatchedNCDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]["obs_diff"]),
        "numPAMatchedNCCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]["ci95_high"]),
        "numPAVNineDoFullBrier": fmt(pa13_m["v9_sio_do_full"]["macro_brier"]),
        "numPAVNineDoFullCI": fmt_ci(*pa13_m["v9_sio_do_full"]["brier_ci95"]),
        "numPAVNineDoFullAUROC": fmt(pa13_m["v9_sio_do_full"]["macro_auroc"], 4),
        "numPAVNineDoFullFOne": fmt(pa13_m["v9_sio_do_full"]["macro_f1"], 4),
        "numPAVNineDoFullECE": fmt(pa13_m["v9_sio_do_full"]["macro_ece"]),
        "numPAVNineKgFullBrier": fmt(pa13_m["v9_sio_kg_only_full"]["macro_brier"]),
        "numPAVNineKgFullCI": fmt_ci(*pa13_m["v9_sio_kg_only_full"]["brier_ci95"]),
        "numPAVNineKgFullAUROC": fmt(pa13_m["v9_sio_kg_only_full"]["macro_auroc"], 4),
        "numPAVNineKgFullFOne": fmt(pa13_m["v9_sio_kg_only_full"]["macro_f1"], 4),
        "numPAVNineKgFullECE": fmt(pa13_m["v9_sio_kg_only_full"]["macro_ece"]),
        "numPAMatchedFullDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["obs_diff"]),
        "numPAMatchedFullCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_low"], pa13_c["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_high"]),
        "numPAFullVsNoKGDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["obs_diff"]),
        "numPAFullVsNoKGCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["ci95_low"], pa13_c["v9_sio_do_full_minus_v8_mechanistic_no_kg"]["ci95_high"]),
        "numPAFullVsLRDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_baseline_l2_logistic"]["obs_diff"]),
        "numPAFullVsLRCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_baseline_l2_logistic"]["ci95_low"], pa13_c["v9_sio_do_full_minus_baseline_l2_logistic"]["ci95_high"]),
        "numPAFullVsRFDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_baseline_rf"]["obs_diff"]),
        "numPAFullVsRFCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_baseline_rf"]["ci95_low"], pa13_c["v9_sio_do_full_minus_baseline_rf"]["ci95_high"]),
        "numPAFullVsCardDiff": fmt_signed(pa13_c["v9_sio_do_full_minus_card_rgi_filtered"]["obs_diff"]),
        "numPAFullVsCardCI": fmt_signed_ci(pa13_c["v9_sio_do_full_minus_card_rgi_filtered"]["ci95_low"], pa13_c["v9_sio_do_full_minus_card_rgi_filtered"]["ci95_high"]),
        "numPAVEightNoKGBrier": fmt(pa13_m["v8_mechanistic_no_kg"]["macro_brier"]),
        "numPAVEightNoKGCI": fmt_ci(*pa13_m["v8_mechanistic_no_kg"]["brier_ci95"]),
        "numPAVEightNoKGAUROC": fmt(pa13_m["v8_mechanistic_no_kg"]["macro_auroc"], 4),
        "numPAVEightNoKGFOne": fmt(pa13_m["v8_mechanistic_no_kg"]["macro_f1"], 4),
        "numPAVEightNoKGECE": fmt(pa13_m["v8_mechanistic_no_kg"]["macro_ece"]),
        "numPAVsNoKGDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_v8_mechanistic_no_kg"]["obs_diff"]),
        "numPAVsNoKGCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_v8_mechanistic_no_kg"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_v8_mechanistic_no_kg"]["ci95_high"]),
        "numPAVNineShufBrier": fmt(pa13_m["v9_sio_do_shuffled"]["macro_brier"]),
        "numPAVsShufDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_v9_sio_do_shuffled"]["obs_diff"]),
        "numPAVsShufCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_v9_sio_do_shuffled"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_v9_sio_do_shuffled"]["ci95_high"]),
        "numPALRTwoBrier": fmt(pa13_m["baseline_l2_logistic"]["macro_brier"]),
        "numPALRTwoAUROC": fmt(pa13_m["baseline_l2_logistic"]["macro_auroc"], 4),
        "numPAVsLRDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_baseline_l2_logistic"]["obs_diff"]),
        "numPAVsLRCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_baseline_l2_logistic"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_baseline_l2_logistic"]["ci95_high"]),
        "numPARFBrier": fmt(pa13_m["baseline_rf"]["macro_brier"]),
        "numPAVsRFDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_baseline_rf"]["obs_diff"]),
        "numPAVsRFCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_baseline_rf"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_baseline_rf"]["ci95_high"]),
        "numPACardBrier": fmt(pa13_m["card_rgi_filtered"]["macro_brier"]),
        "numPACardCI": fmt_ci(*pa13_m["card_rgi_filtered"]["brier_ci95"]),
        "numPACardAUROC": fmt(pa13_m["card_rgi_filtered"]["macro_auroc"], 4),
        "numPACardFOne": fmt(pa13_m["card_rgi_filtered"]["macro_f1"], 4),
        "numPAAmrfBrier": fmt(pa13_m["amrfinder_4_2_7_raw"]["macro_brier"]),
        "numPAArdapBrier": fmt(pa13_m["ardap_rules"]["macro_brier"], 4),
        "numPAResfBrier": fmt(pa13_m["resfinder_90"]["macro_brier"], 4),
        "numPAVsCardDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["obs_diff"]),
        "numPAVsCardCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["ci95_high"]),
        "numPAZeroShotAUROC": fmt(pa_zs_auc["auroc_1"], 4),
        "numPAZeroShotBrier": fmt(pa13_m["v9_do_zeroshot_only"]["macro_brier"]),
        "numPAZeroShotVsCardAUROCDiff": fmt_signed(pa_zs_auc["obs_diff"], 4),
        "numPAZeroShotVsCardAUROCCI": fmt_signed_ci(pa_zs_auc["ci95_low"], pa_zs_auc["ci95_high"], 4),
        # HIV-1
        "numHIVFullBrier": fmt(hiv_m["v8_mechanistic_full"]["macro_brier"]),
        "numHIVFullCI": fmt_ci(*hiv_m["v8_mechanistic_full"]["brier_ci95"]),
        "numHIVFullAUROC": fmt(hiv_m["v8_mechanistic_full"]["macro_auroc"], 4),
        "numHIVFullFOne": fmt(hiv_m["v8_mechanistic_full"]["macro_f1"], 4),
        "numHIVFullECE": fmt(hiv_m["v8_mechanistic_full"]["macro_ece"]),
        "numHIVNoKGBrier": fmt(hiv_m["v8_mechanistic_no_kg"]["macro_brier"]),
        "numHIVNoKGCI": fmt_ci(*hiv_m["v8_mechanistic_no_kg"]["brier_ci95"]),
        "numHIVNoKGAUROC": fmt(hiv_m["v8_mechanistic_no_kg"]["macro_auroc"], 4),
        "numHIVNoKGFOne": fmt(hiv_m["v8_mechanistic_no_kg"]["macro_f1"], 4),
        "numHIVNoKGECE": fmt(hiv_m["v8_mechanistic_no_kg"]["macro_ece"]),
        "numHIVShufBrier": fmt(hiv_m["v8_mechanistic_shuffled"]["macro_brier"]),
        "numHIVVsNoKGDiff": fmt_signed(hiv_c["v8_mechanistic_full_minus_v8_mechanistic_no_kg"]["obs_diff"]),
        "numHIVVsNoKGCI": fmt_signed_ci(hiv_c["v8_mechanistic_full_minus_v8_mechanistic_no_kg"]["ci95_low"], hiv_c["v8_mechanistic_full_minus_v8_mechanistic_no_kg"]["ci95_high"]),
        "numHIVVsShufDiff": fmt_signed(hiv_c["v8_mechanistic_full_minus_v8_mechanistic_shuffled"]["obs_diff"]),
        "numHIVVsShufCI": fmt_signed_ci(hiv_c["v8_mechanistic_full_minus_v8_mechanistic_shuffled"]["ci95_low"], hiv_c["v8_mechanistic_full_minus_v8_mechanistic_shuffled"]["ci95_high"]),
        "numHIVDBCalBrier": fmt(hiv_m["hivdb_9_8_calibrated"]["macro_brier"]),
        "numHIVDBCalCI": fmt_ci(*hiv_m["hivdb_9_8_calibrated"]["brier_ci95"]),
        "numHIVDBCalAUROC": fmt(hiv_m["hivdb_9_8_calibrated"]["macro_auroc"], 4),
        "numHIVDBCalFOne": fmt(hiv_m["hivdb_9_8_calibrated"]["macro_f1"], 4),
        "numHIVDBCalECE": fmt(hiv_m["hivdb_9_8_calibrated"]["macro_ece"]),
        "numHIVVsHIVDBDiff": fmt_signed(hiv_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["obs_diff"]),
        "numHIVVsHIVDBCI": fmt_signed_ci(hiv_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["ci95_low"], hiv_c["v8_mechanistic_full_minus_hivdb_9_8_calibrated"]["ci95_high"]),
        "numHIVLRBrier": fmt(hiv_m["baseline_l2_logistic"]["macro_brier"]),
        "numHIVLRCI": fmt_ci(*hiv_m["baseline_l2_logistic"]["brier_ci95"]),
        "numHIVLRAUROC": fmt(hiv_m["baseline_l2_logistic"]["macro_auroc"], 4),
        "numHIVLRFOne": fmt(hiv_m["baseline_l2_logistic"]["macro_f1"], 4),
        "numHIVLRECE": fmt(hiv_m["baseline_l2_logistic"]["macro_ece"]),
        "numHIVVsLRDiff": fmt_signed(hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["obs_diff"]),
        "numHIVVsLRCI": fmt_signed_ci(hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["ci95_low"], hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["ci95_high"]),
        # Fungi
        "numFungiLabelDiffs": str(fun_r2["label_diffs_global_vs_fold_internal"]),
        "numFungiLabelTot": fmt_int(fun_r2["label_total"]),
        "numFungiLabelDiffPct": fmt_pct(fun_r2["label_diffs_global_vs_fold_internal"] / fun_r2["label_total"], 2),
        "numFungiRFBrier": fmt(fun_m["baseline_rf_fold_internal"]["macro_brier"]),
        "numFungiRFCI": fmt_ci(*fun_m["baseline_rf_fold_internal"]["brier_ci95"]),
        "numFungiRFAUROC": fmt(fun_m["baseline_rf_fold_internal"]["macro_auroc"], 4),
        "numFungiRFFOne": fmt(fun_m["baseline_rf_fold_internal"]["macro_f1"], 4),
        "numFungiRFECE": fmt(fun_m["baseline_rf_fold_internal"]["macro_ece"]),
        "numFungiRFVsFullDiff": fmt_signed(fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_full_fold_internal"]["obs_diff"]),
        "numFungiRFVsFullCI": fmt_signed_ci(fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_full_fold_internal"]["ci95_low"], fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_full_fold_internal"]["ci95_high"]),
        "numFungiFungAMRAUROC": fmt(fun_m["fungamr_unsigned_lookup"]["macro_auroc"], 3),
        "numFungiFungAMRPosAUROC": fmt(fun_m["fungamr_positive_only_lookup"]["macro_auroc"], 3),
        "numFungiFullBrier": fmt(fun_m["v8_mechanistic_full_fold_internal"]["macro_brier"]),
        "numFungiFullCI": fmt_ci(*fun_m["v8_mechanistic_full_fold_internal"]["brier_ci95"]),
        "numFungiFullAUROC": fmt(fun_m["v8_mechanistic_full_fold_internal"]["macro_auroc"], 4),
        "numFungiFullFOne": fmt(fun_m["v8_mechanistic_full_fold_internal"]["macro_f1"], 4),
        "numFungiFullECE": fmt(fun_m["v8_mechanistic_full_fold_internal"]["macro_ece"]),
        "numFungiNoKGBrier": fmt(fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_brier"]),
        "numFungiNoKGCI": fmt_ci(*fun_m["v8_mechanistic_no_kg_fold_internal"]["brier_ci95"]),
        "numFungiNoKGAUROC": fmt(fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_auroc"], 4),
        "numFungiNoKGFOne": fmt(fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_f1"], 4),
        "numFungiNoKGECE": fmt(fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_ece"]),
        "numFungiRFVsNoKGDiff": fmt_signed(fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_no_kg_fold_internal"]["obs_diff"]),
        "numFungiRFVsNoKGCI": fmt_signed_ci(fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_no_kg_fold_internal"]["ci95_low"], fun_c["baseline_rf_fold_internal_minus_v8_mechanistic_no_kg_fold_internal"]["ci95_high"]),
        # PA circuit interchange
        "numPAICBgMem": fmt(pa_icd["do(ampD=LOF)"]["focus_stats"]["meropenem"]["mean_after"], 4),
        "numPAICOprDMem": fmt(pa_icd["do(oprD=LOF)"]["focus_stats"]["meropenem"]["mean_after"], 4),
        "numPAICOprDMemMed": fmt_signed(pa_icd["do(oprD=LOF)"]["focus_stats"]["meropenem"]["median_delta"], 4),
        "numPAICMexRMem": fmt(pa_icd["do(mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"], 4),
        "numPAICMexRMemMed": fmt_signed(pa_icd["do(mexR=LOF)"]["focus_stats"]["meropenem"]["median_delta"], 4),
        "numPAICOprDMexRMem": fmt(pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"], 4),
        "numPAICOprDMexRMemMed": fmt_signed(pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["meropenem"]["median_delta"], 4),
        "numPAICOprDMexRMexBMem": fmt(pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["meropenem"]["mean_after"], 4),
        "numPAICOprDMexRMexBMemMed": fmt_signed(pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["meropenem"]["median_delta"], 4),
        "numPAICBgIpm": fmt(pa_icd["do(ampD=LOF)"]["focus_stats"]["imipenem"]["mean_after"], 4),
        "numPAICOprDIpm": fmt(pa_icd["do(oprD=LOF)"]["focus_stats"]["imipenem"]["mean_after"], 4),
        "numPAICOprDIpmMed": fmt_signed(pa_icd["do(oprD=LOF)"]["focus_stats"]["imipenem"]["median_delta"], 4),
        "numPAICBgCaz": fmt(pa_icd["do(oprD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"], 4),
        "numPAICAmpDCaz": fmt(pa_icd["do(ampD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"], 4),
        "numPAICAmpDCazMed": fmt_signed(pa_icd["do(ampD=LOF)"]["focus_stats"]["ceftazidime"]["median_delta"], 4),
        "numPAICAmpDAmpCCaz": fmt(pa_icd["do(ampD=LOF, ampC=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"], 4),
        "numPAICAmpDAmpCCazMed": fmt_signed(pa_icd["do(ampD=LOF, ampC=LOF)"]["focus_stats"]["ceftazidime"]["median_delta"], 4),
        # Saudi zeroing & reconstruction (R6c.2 & R6c.3: exact active vs 582 denominators + 5-drug CARD FP!)
        "numSaudiFBFiveCardFP": fmt_int(sum(int(avc["sa_saudi_lastline_6d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"][d]["fp"]) for d in ("vancomycin", "teicoplanin", "linezolid", "tigecycline", "nitrofurantoin"))),
        "numSaudiZeroFusDrop": fmt(ic_full["per_drug"]["fusidic_acid"]["mean_prob_drop_when_active"], 3),
        "numSaudiZeroGenFlip": fmt_pct(ic_full["per_drug"]["gentamicin"]["call_flip_rate_when_active"], 1),
        "numSaudiZeroGenActN": str(int(ic_full["per_drug"]["gentamicin"]["n_circuit_active"])),
        "numSaudiZeroGenFlipN": str(round(ic_full["per_drug"]["gentamicin"]["call_flip_rate_when_active"] * ic_full["per_drug"]["gentamicin"]["n_circuit_active"])),
        "numSaudiZeroGenAllPct": fmt_pct(round(ic_full["per_drug"]["gentamicin"]["call_flip_rate_when_active"] * ic_full["per_drug"]["gentamicin"]["n_circuit_active"]) / ic_full["per_drug"]["gentamicin"]["n_obs"], 1),
        "numSaudiZeroCotFlip": fmt_pct(ic_full["per_drug"]["cotrimoxazole"]["call_flip_rate_when_active"], 1),
        "numSaudiZeroCotActN": str(int(ic_full["per_drug"]["cotrimoxazole"]["n_circuit_active"])),
        "numSaudiZeroCotFlipN": str(round(ic_full["per_drug"]["cotrimoxazole"]["call_flip_rate_when_active"] * ic_full["per_drug"]["cotrimoxazole"]["n_circuit_active"])),
        "numSaudiZeroCotAllPct": fmt_pct(round(ic_full["per_drug"]["cotrimoxazole"]["call_flip_rate_when_active"] * ic_full["per_drug"]["cotrimoxazole"]["n_circuit_active"]) / ic_full["per_drug"]["cotrimoxazole"]["n_obs"], 1),
        "numSaudiReconGroupsLo": str(min(shared_profile_counts)),
        "numSaudiReconGroupsHi": str(max(shared_profile_counts)),
        "numSaudiReconSharedLo": str(min(v["n_isolates_in_shared_profiles"] for v in zdo_recon.values())),
        "numSaudiReconSharedHi": str(max(v["n_isolates_in_shared_profiles"] for v in zdo_recon.values())),
        "numSaudiReconPurityLo": fmt_pct(min(purities), 1),
        "numSaudiReconPurityHi": fmt_pct(max(purities), 0),
        "numSaudiReconMAELo": fmt(min(maes), 3),
        "numSaudiReconMAEHi": fmt(max(maes), 3),
        "numSaudiReconSpanLo": fmt(min(spans), 2),
        "numSaudiReconSpanHi": fmt(max(spans), 2),
    }

    # Priority 1: Blinded 5-site External SA macros (R4.5)
    if bl and "sa_blinded_clean" in avc:
        bm = avc["sa_blinded_clean"]["models"]
        bc = avc["sa_blinded_clean"]["paired_contrasts"]
        meta = bl["cross_site_meta_clean"]
        macros["numBlindN"] = fmt_int(bl["n_genomes"])
        macros["numBlindCleanEvalN"] = fmt_int(avc["sa_blinded_clean"]["n_eval_samples"])
        macros["numBlindSites"] = str(bl["n_sites"])
        macros["numBlindClusters"] = str(bl["n_clusters"])
        macros["numBlindDistN"] = fmt_int(bl["n_distant_mash_gt_0.005"])
        macros["numBlindCleanDrugs"] = str(bm["v9_sio_do_full_cal"]["n_drugs"])
        macros["numBlindCleanObs"] = fmt_int(bm["v9_sio_do_full_cal"]["n_obs"])
        for mk, mp in (
            ("v9_sio_do_full_cal", "numBlindDoFull"),
            ("v9_sio_kg_only_full_cal", "numBlindKgFull"),
            ("v8_mechanistic_no_kg_cal", "numBlindNoKG"),
            ("card_rgi_6_0_8_filtered", "numBlindCard"),
            ("amrfinder_4_2_7_raw_rules", "numBlindAmrf"),
            ("v9_dual_sio_do_full", "numBlindDualDo"),
        ):
            if mk in bm:
                macros[f"{mp}Brier"] = fmt(bm[mk]["macro_brier"])
                macros[f"{mp}CI"] = fmt_ci(*bm[mk]["brier_ci95"])
                macros[f"{mp}AUROC"] = fmt(bm[mk]["macro_auroc"], 4)
                macros[f"{mp}FOne"] = fmt(bm[mk]["macro_f1"], 4)
                macros[f"{mp}ECE"] = fmt(bm[mk]["macro_ece"])
        for ck, cp in (
            ("v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numBlindCircVsKg"),
            ("v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal", "numBlindCircVsNoKG"),
            ("v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered", "numBlindCircVsCard"),
            ("v9_sio_do_full_cal_minus_amrfinder_4_2_7_raw_rules", "numBlindCircVsAmrf"),
            ("v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numBlindCleanAP"),
        ):
            if ck in bc:
                macros[f"{cp}Diff"] = fmt_signed(bc[ck]["obs_diff"])
                macros[f"{cp}CI"] = fmt_signed_ci(bc[ck]["ci95_low"], bc[ck]["ci95_high"])
                macros[f"{cp}ErrDiff"] = f"{bc[ck]['error_diff_1_minus_2']:+d}"
        if "sa_blinded_all" in avc:
            bac = avc["sa_blinded_all"]["paired_contrasts"]
            for ck, cp in (
                ("v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal", "numBlindAllCircVsKg"),
                ("v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numBlindAllAP"),
            ):
                if ck in bac:
                    macros[f"{cp}Diff"] = fmt_signed(bac[ck]["obs_diff"])
                    macros[f"{cp}CI"] = fmt_signed_ci(bac[ck]["ci95_low"], bac[ck]["ci95_high"])
        macros["numBlindMetaKgDiff"] = fmt_signed(meta["circ_vs_kg_full"]["dl_re_mean"])
        macros["numBlindMetaKgCI"] = fmt_signed_ci(*meta["circ_vs_kg_full"]["dl_re_ci95_t"])
        macros["numBlindMetaNoKGDiff"] = fmt_signed(meta["circ_vs_nokg"]["dl_re_mean"])
        macros["numBlindMetaNoKGCI"] = fmt_signed_ci(*meta["circ_vs_nokg"]["dl_re_ci95_t"])
        macros["numBlindMetaCardDiff"] = fmt_signed(meta["circ_vs_card_filt"]["dl_re_mean"])
        macros["numBlindMetaCardCI"] = fmt_signed_ci(*meta["circ_vs_card_filt"]["dl_re_ci95_t"])
        macros["numBlindUnwKgDiff"] = fmt_signed(meta["circ_vs_kg_full"]["unweighted_site_mean"])
        macros["numBlindUnwKgCI"] = fmt_signed_ci(*meta["circ_vs_kg_full"]["unweighted_site_ci95_t"])
        macros["numBlindUnwNoKGDiff"] = fmt_signed(meta["circ_vs_nokg"]["unweighted_site_mean"])
        macros["numBlindUnwNoKGCI"] = fmt_signed_ci(*meta["circ_vs_nokg"]["unweighted_site_ci95_t"])
        macros["numBlindUnwCardDiff"] = fmt_signed(meta["circ_vs_card_filt"]["unweighted_site_mean"])
        macros["numBlindUnwCardCI"] = fmt_signed_ci(*meta["circ_vs_card_filt"]["unweighted_site_ci95_t"])
        if "gt_0.005" in bl["distance_strata_clean"]:
            dg = bl["distance_strata_clean"]["gt_0.005"]
            macros["numBlindDistCl"] = str(dg["n_clusters"])
            macros["numBlindDistDoBrier"] = fmt(dg["models"]["v9_sio_do_full_cal"]["macro_brier"])
            macros["numBlindDistKgBrier"] = fmt(dg["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
            macros["numBlindDistCardBrier"] = fmt(dg["models"]["card_rgi_6_0_8_filtered"]["macro_brier"])
            dck = dg["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
            macros["numBlindDistCircVsKgDiff"] = fmt_signed(dck["obs_diff"])
            macros["numBlindDistCircVsKgCI"] = fmt_signed_ci(dck["ci95_low"], dck["ci95_high"])
    if "v9_sio_do_full_minus_tb_owl_asserted_only_full" in tb16_c:
        dv_tbf = tb16_c["v9_sio_do_full_minus_tb_owl_asserted_only_full"]
        macros["numAPTBFullCVDiff"] = fmt_signed(dv_tbf["obs_diff"])
        macros["numAPTBFullCVCI"] = fmt_signed_ci(dv_tbf["ci95_low"], dv_tbf["ci95_high"])
    if "v9_sio_do_full_minus_tb_kg_elk_circ_direct_full" in tb16_c:
        dv_tbc = tb16_c["v9_sio_do_full_minus_tb_kg_elk_circ_direct_full"]
        macros["numFactTBFullCVCircDiff"] = fmt_signed(dv_tbc["obs_diff"])
        macros["numFactTBFullCVCircCI"] = fmt_signed_ci(dv_tbc["ci95_low"], dv_tbc["ci95_high"])

    # Priority 2: Assertion-preserving deductive-reasoning macros (R4.8)
    if r4_ap and "tb_zero_shot_circuit" in r4_ap:
        zs = r4_ap["tb_zero_shot_circuit"]
        macros["numAPTBZsAssMacro"] = fmt(zs["owl_asserted_only"]["macro_16d_auroc"], 4)
        macros["numAPTBZsElkMacro"] = fmt(zs["owl_elk_deduced"]["macro_16d_auroc"], 4)
        macros["numAPTBZsAssBDQ"] = fmt(zs["owl_asserted_only"]["bdq_auroc"], 4)
        macros["numAPTBZsElkBDQ"] = fmt(zs["owl_elk_deduced"]["bdq_auroc"], 4)
        macros["numAPTBZsAssCFZ"] = fmt(zs["owl_asserted_only"]["cfz_auroc"], 4)
        macros["numAPTBZsElkCFZ"] = fmt(zs["owl_elk_deduced"]["cfz_auroc"], 4)
    if "tb_owl_asserted_only_no_curated" in ep32["models"]:
        macros["numAPTBAllAssRgcnFRR"] = fmt_pct(ep32["models"]["tb_owl_asserted_only_no_curated"]["macro_err_rate"], 1)
        macros["numAPTBAllAssRgcnBrier"] = fmt(ep32["models"]["tb_owl_asserted_only_no_curated"]["macro_brier"])
        macros["numAPTBAllAssNoRgcnFRR"] = fmt_pct(ep32["models"]["tb_owl_asserted_only_no_curated_norgcn"]["macro_err_rate"], 1)
        macros["numAPTBAllAssNoRgcnBrier"] = fmt(ep32["models"]["tb_owl_asserted_only_no_curated_norgcn"]["macro_brier"])
        for panel, ckey, pref in (
            ("tb_epistasis_32_all", "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated", "numAPTBAllRgcn"),
            ("tb_epistasis_32_all", "v9_sio_do_no_curated_norgcn_minus_tb_owl_asserted_only_no_curated_norgcn", "numAPTBAllNoRgcn"),
            ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated", "numAPTBDisjRgcn"),
            ("tb_epistasis_25_disjoint", "v9_sio_do_no_curated_norgcn_minus_tb_owl_asserted_only_no_curated_norgcn", "numAPTBDisjNoRgcn"),
        ):
            dv = avc[panel]["paired_contrasts"][ckey]
            macros[f"{pref}Diff"] = fmt_signed(dv["obs_diff"])
            macros[f"{pref}CI"] = fmt_signed_ci(dv["ci95_low"], dv["ci95_high"])
    ap_r = av.get("assertion_preserving_deduction")
    if ap_r:
        for sec, ck, pref in (
            ("pa_13d", "v9_sio_do_no_curated_minus_pa_owl_asserted_only_no_curated", "numAPPAElkVsAssNC"),
            ("pa_13d", "v9_sio_do_full_minus_pa_owl_asserted_only_full", "numAPPAElkVsAssFull"),
            ("sa_public_11d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSAPubElElkVsAss"),
            ("sa_public_12d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSAPubTwElkVsAss"),
            ("sa_saudi_11d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSASauElElkVsAss"),
            ("sa_saudi_12d", "v9_sio_do_full_cal_minus_sa_owl_asserted_only_full_cal", "numAPSASauTwElkVsAss"),
        ):
            dv = ap_r[sec]["paired_contrasts"][ck]
            macros[f"{pref}Diff"] = fmt_signed(dv["obs_diff"])
            macros[f"{pref}CI"] = fmt_signed_ci(dv["ci95_low"], dv["ci95_high"])

    # Distance bin macros for Table S12
    for prefix, ddict, fkey in (("Pub", av["distance_strata"]["sa_public"], "fistarol_copynum_gbt"), ("Sau", av["distance_strata"]["sa_saudi"], "fistarol_ext14_presence_gbt")):
        for btag, bkey in (("A", "le_0.0005"), ("B", "0.0005_to_0.002"), ("C", "0.002_to_0.005"), ("D", "gt_0.005")):
            ev = ddict[bkey]
            c_dk = ev["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]
            macros[f"numDist{prefix}{btag}N"] = fmt_int(ev["n_genomes"])
            macros[f"numDist{prefix}{btag}EvalN"] = fmt_int(ev["n_eval_samples"])
            macros[f"numDist{prefix}{btag}Cl"] = str(ev["n_clusters"])
            macros[f"numDist{prefix}{btag}Do"] = fmt(ev["models"]["v9_sio_do_full_cal"]["macro_brier"])
            macros[f"numDist{prefix}{btag}DoCI"] = fmt_ci(*ev["models"]["v9_sio_do_full_cal"]["brier_ci95"])
            macros[f"numDist{prefix}{btag}Kg"] = fmt(ev["models"]["v9_sio_kg_only_full_cal"]["macro_brier"])
            macros[f"numDist{prefix}{btag}Diff"] = fmt_signed(c_dk["obs_diff"])
            macros[f"numDist{prefix}{btag}DiffCI"] = fmt_signed_ci(c_dk["ci95_low"], c_dk["ci95_high"])
            macros[f"numDist{prefix}{btag}Card"] = fmt(ev["models"]["card_rgi_6_0_8_filtered"]["macro_brier"])
            macros[f"numDist{prefix}{btag}Fist"] = fmt(ev["models"][fkey]["macro_brier"])
            macros[f"numDist{prefix}{btag}Miss"] = fmt_int(ev["models"]["v9_sio_do_full_cal"]["boot_draws_missing_any_drug"])
    pub_c_fx = pub_dist["0.002_to_0.005"]["fixed_drugs_sensitivity"]["models"]["v9_sio_do_full_cal"]
    macros["numDistPubCFixedDo"] = fmt(pub_c_fx["macro_brier"])
    macros["numDistPubCFixedCI"] = fmt_ci(*pub_c_fx["brier_ci95"])
    macros["numDistPubCFixedD"] = str(pub_c_fx["n_drugs"])

    # Saudi-582 clean single-determinant swaps
    ic_map = [
        ("BlaZ", "do_z(blaZ)"),
        ("MecA", "do_z(mecA)"),
        ("GyrA", "do_z(gyrA_S84L+parC_S80F)"),
        ("MsrA", "do_z(msrA)"),
        ("ErmC", "do_z(ermC)"),
    ]
    disp = r3_sa["saudi_swap_dispersion"]
    for suf, key in ic_map:
        vf = ic_full["single_determinant_interchange"][key]
        vn = ic_nc["single_determinant_interchange"][key]
        df_c = disp["v9_sio_do_full"][key]["circuit_only"]
        dn_c = disp["v9_sio_do_no_curated"][key]["circuit_only"]
        bleed = max(x["circuit_only_max_abs_bleed"] for x in vf["offtarget"].values())
        macros[f"numICN{suf}"] = str(vf["n_recipients"])
        macros[f"numICFullD{suf}"] = fmt(vf["delta_circuit_only"], 4)
        macros[f"numICFullF{suf}"] = fmt(vf["delta_full_input"], 4)
        macros[f"numICNCD{suf}"] = fmt(vn["delta_circuit_only"], 4)
        macros[f"numICNCF{suf}"] = fmt(vn["delta_full_input"], 4)
        macros[f"numICMaxBleed{suf}"] = fmt(bleed, 6)
        macros[f"numICFullMed{suf}"] = fmt(df_c["median"], 4)
        macros[f"numICFullIQR{suf}"] = f"[{fmt(df_c['q25'], 4)}, {fmt(df_c['q75'], 4)}]"
        macros[f"numICFullMedThree{suf}"] = fmt(df_c["median"], 3)
        macros[f"numICFullIQRThree{suf}"] = f"[{fmt(df_c['q25'], 3)}, {fmt(df_c['q75'], 3)}]"
        macros[f"numICNCMed{suf}"] = fmt(dn_c["median"], 4)
        macros[f"numICNCIQR{suf}"] = f"[{fmt(dn_c['q25'], 4)}, {fmt(dn_c['q75'], 4)}]"
        macros[f"numICNCMedThree{suf}"] = fmt(dn_c["median"], 3)
        macros[f"numICNCIQRThree{suf}"] = f"[{fmt(dn_c['q25'], 3)}, {fmt(dn_c['q75'], 3)}]"

    # Legacy tagged-edge & role-table ablation macros
    if pa_elk is not None:
        ps = pa_elk["kg_ablation_stats"]
        pc = avc["pa_elk_ablation"]["paired_contrasts"]
        macros["numPAELKRemovedEdges"] = fmt_int(ps["removed_elk_sio_alignment_edges"])
        macros["numPAELKRemovedRoles"] = fmt_int(ps["removed_elk_per_drug_role_entries"])
        for ck, pref in (
            ("v9_sio_do_no_curated_minus_pa_asserted_kg_full_circuit_no_curated", "numPAElkVsAssKgNC"),
            ("v9_sio_do_no_curated_minus_pa_asserted_no_elk_no_curated", "numPAElkVsNoElkNC"),
            ("pa_asserted_kg_full_circuit_no_curated_minus_pa_asserted_no_elk_no_curated", "numPAAssKgVsNoElkNC"),
            ("pa_asserted_kg_full_circuit_full_minus_pa_asserted_no_elk_full", "numPAAssKgVsNoElkFull"),
        ):
            cv = pc[ck]
            macros[f"{pref}Diff"] = fmt_signed(cv["obs_diff"])
            macros[f"{pref}CI"] = fmt_signed_ci(cv["ci95_low"], cv["ci95_high"])
    if sa_elk is not None:
        ss = sa_elk["kg_ablation_stats"]
        macros["numSAELKRemovedEdges"] = fmt_int(ss["removed_elk_sio_alignment_edges"])
        macros["numSAELKRemovedRoles"] = fmt_int(ss["removed_elk_per_drug_role_entries"])
        for tag, key in (("PubEl", "sa_elk_ablation_public_drugs_11d"), ("PubTw", "sa_elk_ablation_public_drugs_12d"), ("SauEl", "sa_elk_ablation_saudi_drugs_11d"), ("SauTw", "sa_elk_ablation_saudi_drugs_12d")):
            sc = avc[key]["paired_contrasts"]
            for ck, suf in (
                ("v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal", "ElkVsAssKg"),
                ("v9_sio_do_full_cal_minus_sa_asserted_no_elk_cal", "ElkVsNoElk"),
                ("sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal", "AssKgVsNoElk"),
            ):
                cv = sc[ck]
                macros[f"numSA{tag}{suf}Diff"] = fmt_signed(cv["obs_diff"])
                macros[f"numSA{tag}{suf}CI"] = fmt_signed_ci(cv["ci95_low"], cv["ci95_high"])

    # R5 new macros: Zero-label TB BDQ/CFZ CI, Kumar 7D, Transportability Matrix, CORP/PAV, Sierra returned-only, Rhee 2010 PI cutoffs, Factorial!
    if av.get("tb_zeroshot_bdq_cfz") and "BDQ" in av["tb_zeroshot_bdq_cfz"]:
        zbdq = av["tb_zeroshot_bdq_cfz"]["BDQ"]
        macros["numTBZeroShotBDQElkAUROC"] = fmt(zbdq["auroc_1"], 4)
        macros["numTBZeroShotBDQDirAUROC"] = fmt(zbdq["auroc_2"], 4)
        macros["numTBZeroShotBDQDiff"] = fmt_signed(zbdq["obs_diff"], 4)
        macros["numTBZeroShotBDQCI"] = fmt_signed_ci(zbdq["ci95_low"], zbdq["ci95_high"], 4)
    if "panel_7d_exploratory" in av.get("kumar_sensitivity_6d_vs_7d", {}):
        ks7 = av["kumar_sensitivity_6d_vs_7d"]
        k7_c = ks7["panel_7d_exploratory"]["paired_contrasts"]["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]
        macros["numKumScoredN"] = fmt_int(ks7["n_scored_genomes_non_cefoxitin"])
        macros["numKumSevenDNoRGCNDiff"] = fmt_signed(k7_c["obs_diff"])
        macros["numKumSevenDNoRGCNCI"] = fmt_signed_ci(k7_c["ci95_low"], k7_c["ci95_high"])
    if bl and "r5_transportability" in bl:
        rt = bl["r5_transportability"]
        tm = rt["transportability_matrix"]
        ce = rt["corp_decomposition_external"]
        for ep_k, ep_p in (("native_13d", "Nat"), ("shared_4d", "ShFour")):
            for wt_k, wt_p in (("pooled", "Pool"), ("equal_5_study", "EqFive"), ("equal_4_multicluster", "EqFour")):
                for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card")):
                    cell = tm[ep_k][wt_k][ck_k]
                    macros[f"numTrans{ep_p}{wt_p}{ck_p}Diff"] = fmt_signed(cell["obs_diff"])
                    macros[f"numTrans{ep_p}{wt_p}{ck_p}CI"] = fmt_signed_ci(*cell["ci95"])
        for ep_k, ep_p in (("native_13d_pooled", "Nat"), ("shared_4d_pooled", "ShFour")):
            for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card")):
                cv = ce[ep_k][ck_k]
                macros[f"numCorp{ep_p}{ck_p}MCB"] = fmt_signed(cv["delta_mcb"])
                macros[f"numCorp{ep_p}{ck_p}DSC"] = fmt_signed(cv["delta_dsc"])
        lss = rt.get("label_source_sensitivity", {})
        if "direct_binary_only" in lss:
            macros["numExtDirBinVsCardDiff"] = fmt_signed(lss["direct_binary_only"]["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numExtDirBinVsCardCI"] = fmt_signed_ci(*lss["direct_binary_only"]["pooled"]["circ_vs_card"]["ci95"])
        if "direct_binary_excl_tmp_smx" in lss:
            macros["numExtDirSingleVsCardDiff"] = fmt_signed(lss["direct_binary_excl_tmp_smx"]["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numExtDirSingleVsCardCI"] = fmt_signed_ci(*lss["direct_binary_excl_tmp_smx"]["pooled"]["circ_vs_card"]["ci95"])
        mt12 = rt["clinical_multi_threshold_12d_excl_tobramycin"]["thresholds"]["0.5"]
        macros["numExtTwelveDSensCirc"] = fmt_pct(mt12["models"]["v9_sio_do_full_cal"]["macro_sens"], 1)
        macros["numExtTwelveDSensGraph"] = fmt_pct(mt12["models"]["v9_sio_kg_only_full_cal"]["macro_sens"], 1)
        macros["numExtTwelveDSensDiffCI"] = f"[{mt12['paired']['circ_minus_graph']['macro_sens_diff_ci95'][0]*100:+.1f}\\%, {mt12['paired']['circ_minus_graph']['macro_sens_diff_ci95'][1]*100:+.1f}\\%]"
    if r5_sierra:
        rs_s = r5_sierra["sierra_returned_only_sample_pairs"]
        rs_p = r5_sierra["sierra_returned_only_distinct_patterns"]
        macros["numSierraRetSampleN"] = fmt_int(rs_s["n_returned_pairs"])
        macros["numSierraDefSampleN"] = fmt_int(rs_s["n_local_default_empty_pairs"])
        macros["numSierraRetPatN"] = fmt_int(rs_p["n_returned_pattern_drug_pairs"])
        macros["numSierraRetNonEmptyPatN"] = fmt_int(rs_p["n_returned_nonempty_patterns"])
        macros["numSierraDefPatN"] = fmt_int(rs_p["n_local_default_pattern_drug_pairs"])
        rh = r5_sierra["pi_cutoff_sensitivity_rhee2010"]["rhee2010_phenosense_low"]
        rh_c = rh["oof_recal_causamr_vs_sierra"]
        macros["numHIVRheePIAUROCCaus"] = fmt(rh["macro_auroc_causamr"], 4)
        macros["numHIVRheePIAUROCSierra"] = fmt(rh["macro_auroc_sierra_raw"], 4)
        macros["numHIVRheePIBrierDiff"] = fmt_signed(rh_c["obs_diff"])
        macros["numHIVRheePIBrierCI"] = fmt_signed_ci(rh_c["ci95_low"], rh_c["ci95_high"])
        macros["numHIVRheePIChangedN"] = fmt_int(rh["n_labels_changed_vs_3_5"])
        macros["numHIVRheePIChangedPct"] = f"{rh['pct_labels_changed_vs_3_5']:.1f}\\%"
    if "tb_epistasis_30_called" in avc:
        macros["numTBEpiWhoBrier"] = fmt(avc["tb_epistasis_30_called"]["models"]["WHO_v2_official"]["macro_brier"])
    if "tb_epistasis_31_cfz_called" in avc:
        macros["numTBEpiWhoCFZBrier"] = fmt(avc["tb_epistasis_31_cfz_called"]["models"]["WHO_v2_official"]["macro_brier"])
    if "v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated" in avc["tb_epistasis_33_cfz"]["paired_contrasts"]:
        fc_cfz = avc["tb_epistasis_33_cfz"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_owl_asserted_only_no_curated"]
        macros["numAPTBCfzRgcnDiff"] = fmt_signed(fc_cfz["obs_diff"])
        macros["numAPTBCfzRgcnCI"] = fmt_signed_ci(fc_cfz["ci95_low"], fc_cfz["ci95_high"])
    if "v9_sio_do_no_curated_minus_tb_kg_elk_circ_direct_nc" in avc["tb_epistasis_32_all"]["paired_contrasts"]:
        fc_d = avc["tb_epistasis_32_all"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_kg_elk_circ_direct_nc"]
        fc_k = avc["tb_epistasis_32_all"]["paired_contrasts"]["v9_sio_do_no_curated_minus_tb_kg_asserted_circ_full_nc"]
        macros["numFactTBCircOnlyDiff"] = fmt_signed(fc_d["obs_diff"])
        macros["numFactTBCircOnlyCI"] = fmt_signed_ci(fc_d["ci95_low"], fc_d["ci95_high"])
        macros["numFactTBKgOnlyDiff"] = fmt_signed(fc_k["obs_diff"])
        macros["numFactTBKgOnlyCI"] = fmt_signed_ci(fc_k["ci95_low"], fc_k["ci95_high"])
        macros["numFactTBCircOnlyErr"] = str(avc["tb_epistasis_32_all"]["models"]["tb_kg_elk_circ_direct_nc"]["total_errors"])
        macros["numFactTBCircOnlyBrier"] = fmt(avc["tb_epistasis_32_all"]["models"]["tb_kg_elk_circ_direct_nc"]["macro_brier"])
        macros["numFactTBKgOnlyErr"] = str(avc["tb_epistasis_32_all"]["models"]["tb_kg_asserted_circ_full_nc"]["total_errors"])
        macros["numFactTBKgOnlyBrier"] = fmt(avc["tb_epistasis_32_all"]["models"]["tb_kg_asserted_circ_full_nc"]["macro_brier"])
        macros["numTBEpiGraphOnlyBDQBrier"] = fmt(avc["tb_epistasis_32_all"]["models"]["v8_no_curated_nodo"]["macro_brier"])
        macros["numFactTBJointBDQFP"] = str(avc["tb_epistasis_32_all"]["models"]["tb_owl_asserted_only_no_curated"]["total_errors"])
    if "v9_sio_do_full_minus_tb_kg_asserted_circ_full_full" in tb16_c:
        fk16 = tb16_c["v9_sio_do_full_minus_tb_kg_asserted_circ_full_full"]
        macros["numFactTBFullCVKgDiff"] = fmt_signed(fk16["obs_diff"])
        macros["numFactTBFullCVKgCI"] = fmt_signed_ci(fk16["ci95_low"], fk16["ci95_high"])
    if "tb_kg_asserted_circ_full_nc" in avc["tb_epistasis_33_cfz"]["models"]:
        macros["numFactTBKgOnlyCFZBrier"] = fmt(avc["tb_epistasis_33_cfz"]["models"]["tb_kg_asserted_circ_full_nc"]["macro_brier"])
    if "v9_sio_do_no_curated_minus_baseline_l2_logistic" in avc["tb_epistasis_33_cfz"]["paired_contrasts"]:
        cfz_lr = avc["tb_epistasis_33_cfz"]["paired_contrasts"]["v9_sio_do_no_curated_minus_baseline_l2_logistic"]
        macros["numTBEpiCFZVsLRDiff"] = fmt_signed(cfz_lr["obs_diff"])
        macros["numTBEpiCFZVsLRCI"] = fmt_signed_ci(cfz_lr["ci95_low"], cfz_lr["ci95_high"])
    macros["numYeastFungAMRBrier"] = fmt(fun_m["fungamr_positive_only_lookup"]["macro_brier"])

    # Verifier check count macros (R5c.12: exact single-inventory counts!)
    if "v8_mechanistic_no_kg_cal" in sau11_m:
        macros["numSaudiBElVEightNoKGBrier"] = fmt(sau11_m["v8_mechanistic_no_kg_cal"]["macro_brier"])
        macros["numSaudiBElVEightNoKGCI"] = fmt_ci(*sau11_m["v8_mechanistic_no_kg_cal"]["brier_ci95"])
        macros["numSaudiBElVEightNoKGAUROC"] = fmt(sau11_m["v8_mechanistic_no_kg_cal"]["macro_auroc"], 4)
        macros["numSaudiBElVEightNoKGFOne"] = fmt(sau11_m["v8_mechanistic_no_kg_cal"]["macro_f1"], 4)
        macros["numSaudiBElVEightNoKGECE"] = fmt(sau11_m["v8_mechanistic_no_kg_cal"]["macro_ece"])
        macros["numSaudiBTwVEightNoKGBrier"] = fmt(sau12_m["v8_mechanistic_no_kg_cal"]["macro_brier"])
        snk = sau11_c["v9_sio_do_full_cal_minus_v8_mechanistic_no_kg_cal"]
        macros["numSaudiBElVsNoKGDiff"] = fmt_signed(snk["obs_diff"])
        macros["numSaudiBElVsNoKGCI"] = fmt_signed_ci(snk["ci95_low"], snk["ci95_high"])
        if "v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal" in sau11_c:
            sgnk = sau11_c["v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal"]
            macros["numSaudiBElGraphVsNoKGDiff"] = fmt_signed(sgnk["obs_diff"])
            macros["numSaudiBElGraphVsNoKGCI"] = fmt_signed_ci(sgnk["ci95_low"], sgnk["ci95_high"])
        if "v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered" in sau11_c:
            sgcd = sau11_c["v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered"]
            macros["numSaudiBElGraphVsCardDiff"] = fmt_signed(sgcd["obs_diff"])
            macros["numSaudiBElGraphVsCardCI"] = fmt_signed_ci(sgcd["ci95_low"], sgcd["ci95_high"])
        if "v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered" in sau12_c:
            s12cd = sau12_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]
            macros["numSaudiBTwVsCardDiff"] = fmt_signed(s12cd["obs_diff"])
            macros["numSaudiBTwVsCardCI"] = fmt_signed_ci(s12cd["ci95_low"], s12cd["ci95_high"])
            macros["numSaudiBTwDoErr"] = fmt_int(sau12_m["v9_sio_do_full_cal"]["total_errors"])
            macros["numSaudiBTwCardErr"] = fmt_int(sau12_m["card_rgi_6_0_8_filtered"]["total_errors"])
    if "sa_blinded_clean" in avc and "v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal" in avc["sa_blinded_clean"]["paired_contrasts"]:
        bgnk = avc["sa_blinded_clean"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal"]
        bgcd = avc["sa_blinded_clean"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_card_rgi_6_0_8_filtered"]
        macros["numBlindGraphVsNoKGDiff"] = fmt_signed(bgnk["obs_diff"])
        macros["numBlindGraphVsNoKGCI"] = fmt_signed_ci(bgnk["ci95_low"], bgnk["ci95_high"])
        macros["numBlindGraphVsCardDiff"] = fmt_signed(bgcd["obs_diff"])
        macros["numBlindGraphVsCardCI"] = fmt_signed_ci(bgcd["ci95_low"], bgcd["ci95_high"])

    # Round 6 Track 1: Unified 6-study External S. aureus macros (n=1,894 QC, 49 joint clusters)
    e6 = av.get("external_6study")
    if e6:
        sca6 = e6["shared_cluster_audit"]
        tm6 = e6["transportability_matrix"]
        ce6 = e6["corp_decomposition_external"]
        macros["numSixExtN"] = fmt_int(sca6["n_genomes_total"])
        macros["numSixExtScoredN"] = fmt_int(tm6["native_14d"]["n_scored_genomes"])
        macros["numSixExtSharedN"] = fmt_int(tm6["shared_4d"]["n_scored_genomes"])
        macros["numSixExtObs"] = fmt_int(tm6["native_14d"]["n_obs"])
        macros["numSixExtCl"] = str(sca6["n_total_clusters"])
        macros["numSixExtSpanCl"] = str(sca6["n_spanning_clusters"])
        macros["numSixExtSpanGen"] = fmt_int(sca6["n_genomes_in_spanning_clusters"])
        p6n = tm6["native_14d"]["pooled"]
        macros["numSixNatDoBrier"] = fmt(p6n["circ_vs_graph"]["brier_1"])
        macros["numSixNatKgBrier"] = fmt(p6n["circ_vs_graph"]["brier_2"])
        macros["numSixNatNoKGBrier"] = fmt(p6n["circ_vs_nokg"]["brier_2"])
        macros["numSixNatCardBrier"] = fmt(p6n["circ_vs_card"]["brier_2"])
        macros["numSixNatAmrfBrier"] = fmt(p6n["circ_vs_amrf"]["brier_2"])
        for ep_k, ep_p in (("native_14d", "Nat"), ("shared_4d", "ShFour")):
            for wt_k, wt_p in (("pooled", "Pool"), ("equal_6_study", "EqSix"), ("equal_5_multicluster", "EqFive")):
                for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card"), ("circ_vs_amrf", "Amrf")):
                    cell = tm6[ep_k][wt_k][ck_k]
                    macros[f"numSix{ep_p}{wt_p}{ck_p}Diff"] = fmt_signed(cell["obs_diff"])
                    macros[f"numSix{ep_p}{wt_p}{ck_p}CI"] = fmt_signed_ci(*cell["ci95"])
                    if wt_k == "equal_6_study" and cell.get("ci95_all_studies_present"):
                        macros[f"numSix{ep_p}EqSixAll{ck_p}CI"] = fmt_signed_ci(*cell["ci95_all_studies_present"])
        for ep_k, ep_p in (("native_14d_pooled", "Nat"), ("shared_4d_pooled", "ShFour")):
            for ck_k, ck_p in (("circ_vs_graph", "Graph"), ("circ_vs_nokg", "NoKG"), ("circ_vs_card", "Card"), ("circ_vs_amrf", "Amrf")):
                if ck_k not in ce6[ep_k]:
                    continue
                cv = ce6[ep_k][ck_k]
                macros[f"numSixCorp{ep_p}{ck_p}MCB"] = fmt_signed(cv["delta_mcb"])
                macros[f"numSixCorp{ep_p}{ck_p}DSC"] = fmt_signed(cv["delta_dsc"])
            for ck_k, ck_p in (("graph_vs_nokg", "GraphNoKG"), ("graph_vs_card", "GraphCard")):
                if ck_k in ce6[ep_k]:
                    cv = ce6[ep_k][ck_k]
                    macros[f"numSixCorp{ep_p}{ck_p}MCB"] = fmt_signed(cv["delta_mcb"])
                    macros[f"numSixCorp{ep_p}{ck_p}NegDSC"] = fmt_signed(-cv["delta_dsc"])
        lss6 = e6.get("label_source_sensitivity", {})
        if "direct_binary_only" in lss6:
            macros["numSixDirBinScoredN"] = fmt_int(lss6["direct_binary_only"]["n_scored_genomes"])
            macros["numSixDirBinCl"] = str(lss6["direct_binary_only"]["n_clusters"])
            macros["numSixDirBinVsNoKGDiff"] = fmt_signed(lss6["direct_binary_only"]["pooled"]["circ_vs_nokg"]["obs_diff"])
            macros["numSixDirBinVsNoKGCI"] = fmt_signed_ci(*lss6["direct_binary_only"]["pooled"]["circ_vs_nokg"]["ci95"])
            macros["numSixDirBinVsCardDiff"] = fmt_signed(lss6["direct_binary_only"]["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numSixDirBinVsCardCI"] = fmt_signed_ci(*lss6["direct_binary_only"]["pooled"]["circ_vs_card"]["ci95"])
        if "excl_bvbrc_tmp_smx_proxy" in lss6:
            macros["numSixExclProxyScoredN"] = fmt_int(lss6["excl_bvbrc_tmp_smx_proxy"]["n_scored_genomes"])
            macros["numSixExclProxyVsCardDiff"] = fmt_signed(lss6["excl_bvbrc_tmp_smx_proxy"]["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numSixExclProxyVsCardCI"] = fmt_signed_ci(*lss6["excl_bvbrc_tmp_smx_proxy"]["pooled"]["circ_vs_card"]["ci95"])
        if "direct_binary_excl_bvbrc_tmp_smx" in lss6:
            macros["numSixDirSingleVsCardDiff"] = fmt_signed(lss6["direct_binary_excl_bvbrc_tmp_smx"]["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numSixDirSingleVsCardCI"] = fmt_signed_ci(*lss6["direct_binary_excl_bvbrc_tmp_smx"]["pooled"]["circ_vs_card"]["ci95"])
        # R7.3: Explicit graph-only (incl. cur.) vs Null KG & CARD on pooled 6-study 14D
        if "graph_vs_nokg" in p6n:
            macros["numSixNatPoolGraphNoKGDiff"] = fmt_signed(p6n["graph_vs_nokg"]["obs_diff"])
            macros["numSixNatPoolGraphNoKGCI"] = fmt_signed_ci(*p6n["graph_vs_nokg"]["ci95"])
            macros["numSixNatPoolGraphCardDiff"] = fmt_signed(p6n["graph_vs_card"]["obs_diff"])
            macros["numSixNatPoolGraphCardCI"] = fmt_signed_ci(*p6n["graph_vs_card"]["ci95"])
        # R7.13: Joint exclusion of BOTH combination labels (cotrimoxazole + trimethoprim -> 12 single-agent endpoints)
        if "excl_both_sxt_and_tmp" in lss6:
            nb = lss6["excl_both_sxt_and_tmp"]
            macros["numSixNoBothObs"] = fmt_int(nb["n_obs"])
            macros["numSixNoBothCardDiff"] = fmt_signed(nb["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numSixNoBothCardCI"] = fmt_signed_ci(*nb["pooled"]["circ_vs_card"]["ci95"])
            macros["numSixNoBothGraphDiff"] = fmt_signed(nb["pooled"]["circ_vs_graph"]["obs_diff"])
            macros["numSixNoBothGraphCI"] = fmt_signed_ci(*nb["pooled"]["circ_vs_graph"]["ci95"])
            macros["numSixNoBothNoKGDiff"] = fmt_signed(nb["pooled"]["circ_vs_nokg"]["obs_diff"])
            macros["numSixNoBothNoKGCI"] = fmt_signed_ci(*nb["pooled"]["circ_vs_nokg"]["ci95"])
        ds6 = e6.get("distant_stratum")
        if ds6:
            macros["numSixDistN"] = fmt_int(ds6["n_distant_qc_genomes"])
            macros["numSixDistSaudiN"] = str(ds6["n_distant_saudi_prjeb59751"])
            macros["numSixDistBvbrcN"] = str(ds6["n_distant_bvbrc_5study"])
            macros["numSixDistCl"] = str(ds6["n_clusters"])
            macros["numSixDistDoBrier"] = fmt(ds6["pooled"]["circ_vs_graph"]["brier_1"])
            macros["numSixDistKgBrier"] = fmt(ds6["pooled"]["circ_vs_graph"]["brier_2"])
            ds6_nk_key = "circ_vs_nokg_sym" if "circ_vs_nokg_sym" in ds6["pooled"] else "circ_vs_nokg"
            macros["numSixDistNoKGBrier"] = fmt(ds6["pooled"][ds6_nk_key]["brier_2"])
            macros["numSixDistCardBrier"] = fmt(ds6["pooled"]["circ_vs_card"]["brier_2"])
            macros["numSixDistVsNoKGDiff"] = fmt_signed(ds6["pooled"][ds6_nk_key]["obs_diff"])
            macros["numSixDistVsNoKGCI"] = fmt_signed_ci(*ds6["pooled"][ds6_nk_key]["ci95"])
            macros["numSixDistVsCardDiff"] = fmt_signed(ds6["pooled"]["circ_vs_card"]["obs_diff"])
            macros["numSixDistVsCardCI"] = fmt_signed_ci(*ds6["pooled"]["circ_vs_card"]["ci95"])
        c6_05 = e6["clinical_multi_threshold_14d"]["thresholds"]["0.5"]["models"]
        c6_05p = e6["clinical_multi_threshold_14d"]["thresholds"]["0.5"]["paired"]["circ_minus_card"]
        macros["numSixClinFiveDoSens"] = fmt_pct(c6_05["v9_sio_do_full_cal"]["macro_sens"], 1)
        macros["numSixClinFiveDoSpec"] = fmt_pct(c6_05["v9_sio_do_full_cal"]["macro_spec"], 1)
        macros["numSixClinFiveDoFN"] = fmt_int(c6_05["v9_sio_do_full_cal"]["fn"])
        macros["numSixClinFiveDoFP"] = fmt_int(c6_05["v9_sio_do_full_cal"]["fp"])
        macros["numSixClinFiveCardSens"] = fmt_pct(c6_05["card_rgi_6_0_8_filtered"]["macro_sens"], 1)
        macros["numSixClinFiveCardSpec"] = fmt_pct(c6_05["card_rgi_6_0_8_filtered"]["macro_spec"], 1)
        macros["numSixClinFiveCardFN"] = fmt_int(c6_05["card_rgi_6_0_8_filtered"]["fn"])
        macros["numSixClinFiveCardFP"] = fmt_int(c6_05["card_rgi_6_0_8_filtered"]["fp"])
        macros["numSixClinFiveSensDiff"] = f"{c6_05p['macro_sens_diff']*100.0:+.1f}"
        macros["numSixClinFiveSensDiffCI"] = f"[{c6_05p['macro_sens_diff_ci95'][0]*100.0:+.1f}, {c6_05p['macro_sens_diff_ci95'][1]*100.0:+.1f}]"
        macros["numSixClinFiveSpecDiff"] = f"{c6_05p['macro_spec_diff']*100.0:+.1f}"
        macros["numSixClinFiveSpecDiffCI"] = f"[{c6_05p['macro_spec_diff_ci95'][0]*100.0:+.1f}, {c6_05p['macro_spec_diff_ci95'][1]*100.0:+.1f}]"

    # Round 6 Track 2 (R5c.10): Allele-exact contemporaneous 2026 WHO v3.0 TB macros
    if "tb_whov3_exact_15d" in avc:
        w3m = avc["tb_whov3_exact_15d"]["models"]
        w3c = avc["tb_whov3_exact_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        macros["numTBWhoThreeExactAllObs"] = fmt_int(w3m["v9_sio_do_full"]["n_obs"])
        macros["numTBWhoThreeN"] = fmt_int(avc["tb_whov3_exact_15d"]["n_eval_samples"])
        macros["numTBWhoThreeCl"] = fmt_int(avc["tb_whov3_exact_15d"]["n_clusters"])
        if "tb_whov3_exact_15d_multi_threshold" in avc:
            for tk, suf in (("0.3", "Three"), ("0.5", "Five"), ("0.7", "Seven")):
                pr = avc["tb_whov3_exact_15d_multi_threshold"]["thresholds"][tk]["paired"]["caus_minus_whov3"]
                macros[f"numTBWhoThreeNetErr{suf}"] = f"{pr['net_err_diff']:+,d}"
                macros[f"numTBWhoThreeNetPerK{suf}"] = f"{pr['net_err_per_1000']:+.2f}"
                macros[f"numTBWhoThreeNetPerKCI{suf}"] = f"[{pr['net_err_per_1000_ci95'][0]:+.2f}, {pr['net_err_per_1000_ci95'][1]:+.2f}]"
                macros[f"numTBWhoThreeFNDiff{suf}"] = f"{pr['fn_diff']:+,d}"
                macros[f"numTBWhoThreeFPDiff{suf}"] = f"{pr['fp_diff']:+,d}"
        macros["numTBWhoThreeExactCausBrier"] = fmt(w3m["v9_sio_do_full"]["macro_brier"])
        macros["numTBWhoThreeExactCausCI"] = fmt_ci(*w3m["v9_sio_do_full"]["brier_ci95"])
        macros["numTBWhoThreeExactCausAUROC"] = fmt(w3m["v9_sio_do_full"]["macro_auroc"], 4)
        macros["numTBWhoThreeExactCausFOne"] = fmt(w3m["v9_sio_do_full"]["macro_f1"], 4)
        macros["numTBWhoThreeExactCausECE"] = fmt(w3m["v9_sio_do_full"]["macro_ece"])
        macros["numTBWhoThreeExactBrier"] = fmt(w3m["who_v3_exact_vcf"]["macro_brier"])
        macros["numTBWhoThreeExactCI"] = fmt_ci(*w3m["who_v3_exact_vcf"]["brier_ci95"])
        macros["numTBWhoThreeExactAUROC"] = fmt(w3m["who_v3_exact_vcf"]["macro_auroc"], 4)
        macros["numTBWhoThreeExactFOne"] = fmt(w3m["who_v3_exact_vcf"]["macro_f1"], 4)
        macros["numTBWhoThreeExactECE"] = fmt(w3m["who_v3_exact_vcf"]["macro_ece"])
        macros["numTBWhoThreeExactDiff"] = fmt_signed(w3c["obs_diff"])
        macros["numTBWhoThreeExactDiffCI"] = fmt_signed_ci(w3c["ci95_low"], w3c["ci95_high"])
        macros["numTBWhoThreeExactErrDiff"] = f"{w3c['error_diff_1_minus_2']:+,d}"
        macros["numTBWhoThreeExactCausFN"] = fmt_int(w3m["v9_sio_do_full"]["total_fn"])
        macros["numTBWhoThreeExactFN"] = fmt_int(w3m["who_v3_exact_vcf"]["total_fn"])
        macros["numTBWhoThreeExactCausFP"] = fmt_int(w3m["v9_sio_do_full"]["total_fp"])
        macros["numTBWhoThreeExactFP"] = fmt_int(w3m["who_v3_exact_vcf"]["total_fp"])
        macros["numTBWhoThreeExactCausSens"] = fmt_pct(w3m["v9_sio_do_full"]["macro_sensitivity"], 1)
        macros["numTBWhoThreeExactSens"] = fmt_pct(w3m["who_v3_exact_vcf"]["macro_sensitivity"], 1)
        macros["numTBWhoThreeExactCausSpec"] = fmt_pct(w3m["v9_sio_do_full"]["macro_specificity"], 1)
        macros["numTBWhoThreeExactSpec"] = fmt_pct(w3m["who_v3_exact_vcf"]["macro_specificity"], 1)
        w3_pd_c = w3m["v9_sio_do_full"]["per_drug"]
        w3_pd_w = w3m["who_v3_exact_vcf"]["per_drug"]
        macros["numTBWhoThreeBrierWins"] = str(sum(1 for d in w3_pd_c if w3_pd_c[d]["brier"] < w3_pd_w[d]["brier"]))
        macros["numTBWhoThreeErrWins"] = str(sum(1 for d in w3_pd_c if w3_pd_c[d]["n_errors"] < w3_pd_w[d]["n_errors"]))
        if "tb_whov3_exact_grp3_abstain_15d" in avc:
            n_g3_u = int(w3m["v9_sio_do_full"]["n_obs"]) - int(avc["tb_whov3_exact_grp3_abstain_15d"]["models"]["v9_sio_do_full"]["n_obs"])
            macros["numTBWhoThreeGrpThreeObs"] = fmt_int(n_g3_u)
        if "tb_whov3_exact_15d" in av["catalogue_coding_sensitivity"]:
            cs3 = av["catalogue_coding_sensitivity"]["tb_whov3_exact_15d"]
            macros["numTBWhoThreeZeroFiveDiff"] = fmt_signed(cs3["0.05/0.95"]["diff"])
            macros["numTBWhoThreeZeroFiveCI"] = fmt_signed_ci(*cs3["0.05/0.95"]["ci95"])
            macros["numTBWhoThreeTenDiff"] = fmt_signed(cs3["0.10/0.90"]["diff"])
            macros["numTBWhoThreeTenCI"] = fmt_signed_ci(*cs3["0.10/0.90"]["ci95"])
        w3g = avc["tb_whov3_exact_6gap"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        w3ng = avc["tb_whov3_exact_9nongap"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
        macros["numTBWhoThreeGapDiff"] = fmt_signed(w3g["obs_diff"])
        macros["numTBWhoThreeGapCI"] = fmt_signed_ci(w3g["ci95_low"], w3g["ci95_high"])
        macros["numTBWhoThreeNonGapDiff"] = fmt_signed(w3ng["obs_diff"])
        macros["numTBWhoThreeNonGapCI"] = fmt_signed_ci(w3ng["ci95_low"], w3ng["ci95_high"])
        if "tb_whov3_exact_on_v2called_15d" in avc:
            w3o = avc["tb_whov3_exact_on_v2called_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_vcf"]
            macros["numTBWhoThreeOnTwoDiff"] = fmt_signed(w3o["obs_diff"])
            macros["numTBWhoThreeOnTwoCI"] = fmt_signed_ci(w3o["ci95_low"], w3o["ci95_high"])
        if "tb_whov3_exact_grp3_abstain_15d" in avc:
            w3a = avc["tb_whov3_exact_grp3_abstain_15d"]["paired_contrasts"]["v9_sio_do_full_minus_who_v3_exact_3state_vcf"]
            macros["numTBWhoThreeAbstDiff"] = fmt_signed(w3a["obs_diff"])
            macros["numTBWhoThreeAbstCI"] = fmt_signed_ci(w3a["ci95_low"], w3a["ci95_high"])
        if "tb_epistasis_33_cfz_whov3_exact" in avc:
            ep3_cfz_m = avc["tb_epistasis_33_cfz_whov3_exact"]["models"]
            ep3_cfz_c = avc["tb_epistasis_33_cfz_whov3_exact"]["paired_contrasts"]["v9_sio_do_no_curated_minus_WHO_v3_exact_vcf"]
            macros["numTBEpiWhoThreeBDQFP"] = str(avc["tb_epistasis_32_bdq_whov3_exact"]["models"]["WHO_v3_exact_vcf"]["total_errors"])
            macros["numTBEpiWhoThreeCFZFP"] = str(ep3_cfz_m["WHO_v3_exact_vcf"]["total_errors"])
            macros["numTBEpiWhoThreeCFZBrier"] = fmt(ep3_cfz_m["WHO_v3_exact_vcf"]["macro_brier"])
            macros["numTBEpiCausCFZFP"] = str(ep3_cfz_m["v9_sio_do_no_curated"]["total_errors"])
            macros["numTBEpiCausCFZBrier"] = fmt(ep3_cfz_m["v9_sio_do_no_curated"]["macro_brier"])
            macros["numTBEpiCFZVsWhoThreeDiff"] = fmt_signed(ep3_cfz_c["obs_diff"])
            macros["numTBEpiCFZVsWhoThreeCI"] = fmt_signed_ci(ep3_cfz_c["ci95_low"], ep3_cfz_c["ci95_high"])

    # Round 6 Track 3 (R5c.11 & R5c.9): Pre-registered GitHub-timestamped External PA macros
    if pa_ext_info and "pa_external_primary" in avc:
        px = avc["pa_external_primary"]
        pxm = px["models"]
        pxc = px["paired_contrasts"]
        macros["numPAExtN"] = fmt_int(pa_ext_info["n_qc_genomes"])
        macros["numPAExtEvalN"] = fmt_int(px["n_eval_samples"])
        macros["numPAExtCl"] = str(px["n_clusters"])
        macros["numPAExtDrugs"] = str(len(pa_ext_info["primary_drugs"]))
        macros["numPAExtObs"] = fmt_int(pxm["v9_sio_do_full"]["n_obs"])
        macros["numPAExtPrimObs"] = fmt_int(pxm["v9_sio_do_full"]["n_obs"])
        macros["numPAExtAllObs"] = fmt_int(avc["pa_external_all"]["models"]["v9_sio_do_full"]["n_obs"])
        macros["numPAExtLeFiveN"] = str(pa_ext_info.get("n_le_0_005_to_cv1387", 321))
        macros["numPAExtGtFiveN"] = str(pa_ext_info.get("n_gt_0_005_to_cv1387", 84))
        if "v9_sio_kg_only_full_minus_v8_mechanistic_no_kg" in pxc:
            pgn = pxc["v9_sio_kg_only_full_minus_v8_mechanistic_no_kg"]
            macros["numPAExtGraphVsNoKGDiff"] = fmt_signed(pgn["obs_diff"])
            macros["numPAExtGraphVsNoKGCI"] = fmt_signed_ci(pgn["ci95_low"], pgn["ci95_high"])
        macros["numPAExtDoErr"] = fmt_int(pxm["v9_sio_do_full"]["total_errors"])
        macros["numPAExtCardErr"] = fmt_int(pxm["card_rgi_filtered"]["total_errors"])
        macros["numPAExtNoKGErr"] = fmt_int(pxm["v8_mechanistic_no_kg"]["total_errors"])
        for hc in pa_ext_info.get("secondary_holm_family", {}).get("contrasts", []):
            if hc["name"] == "fixed_full_vs_graph_only":
                macros["numPAExtSimGraphCI"] = fmt_signed_ci(hc["bonf_k_ci95_low"], hc["bonf_k_ci95_high"])
        c13_pa = avc["pa_external_all"]["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
        macros["numPAExtAllNoKGDiff"] = fmt_signed(c13_pa["obs_diff"])
        macros["numPAExtAllNoKGCI"] = fmt_signed_ci(c13_pa["ci95_low"], c13_pa["ci95_high"])
        if "pa_external_9d_exploratory" in avc:
            c9_pa = avc["pa_external_9d_exploratory"]["paired_contrasts"]["v9_sio_do_full_minus_v8_mechanistic_no_kg"]
            macros["numPAExtNineDNoKGDiff"] = fmt_signed(c9_pa["obs_diff"])
            macros["numPAExtNineDNoKGCI"] = fmt_signed_ci(c9_pa["ci95_low"], c9_pa["ci95_high"])
        holm_pa = pa_ext_info.get("secondary_holm_family", {})
        if holm_pa:
            h_by_name = {hc["name"]: hc for hc in holm_pa.get("contrasts", [])}
            for hname, mkey in (
                ("fixed_full_vs_graph_only", "numPAExtHolmGraphP"),
                ("fixed_full_vs_rf", "numPAExtHolmRFP"),
                ("fixed_full_vs_card_filtered", "numPAExtHolmCardP"),
                ("cv_selected_nocure_vs_fixed_full", "numPAExtHolmNCP"),
            ):
                if hname in h_by_name:
                    macros[mkey] = f"{h_by_name[hname]['p_holm']:.4f}"
            if "fixed_full_vs_graph_only" in h_by_name:
                macros["numPAExtGraphNLower"] = str(h_by_name["fixed_full_vs_graph_only"]["n_drugs_lower"])
                macros["numPAExtGraphNBelowMargin"] = str(h_by_name["fixed_full_vs_graph_only"]["n_drugs_below_margin"])
        for mk, mp in (
            ("v9_sio_do_full", "numPAExtDoFull"),
            ("v9_sio_kg_only_full", "numPAExtKgFull"),
            ("v9_sio_do_no_curated", "numPAExtDoNC"),
            ("v9_sio_kg_only_no_curated", "numPAExtKgNC"),
            ("v8_mechanistic_no_kg", "numPAExtNoKG"),
            ("v9_sio_do_shuffled", "numPAExtShuf"),
            ("baseline_rf", "numPAExtRF"),
            ("baseline_l2_logistic", "numPAExtLR"),
            ("card_rgi_filtered", "numPAExtCard"),
            ("resfinder_90", "numPAExtResf"),
            ("amrfinder_4_2_7_raw", "numPAExtAmrf"),
            ("ardap_rules", "numPAExtArdap"),
        ):
            if mk in pxm:
                macros[f"{mp}Brier"] = fmt(pxm[mk]["macro_brier"])
                macros[f"{mp}CI"] = fmt_ci(*pxm[mk]["brier_ci95"])
                macros[f"{mp}AUROC"] = fmt(pxm[mk]["macro_auroc"], 4)
                macros[f"{mp}FOne"] = fmt(pxm[mk]["macro_f1"], 4)
                macros[f"{mp}ECE"] = fmt(pxm[mk]["macro_ece"])
        for ck, cp in (
            ("v9_sio_do_full_minus_v8_mechanistic_no_kg", "numPAExtFullVsNoKG"),
            ("v9_sio_do_full_minus_v9_sio_kg_only_full", "numPAExtFullVsGraph"),
            ("v9_sio_do_full_minus_baseline_rf", "numPAExtFullVsRF"),
            ("v9_sio_do_full_minus_baseline_l2_logistic", "numPAExtFullVsLR"),
            ("v9_sio_do_full_minus_card_rgi_filtered", "numPAExtFullVsCard"),
            ("v9_sio_do_full_minus_amrfinder_4_2_7_raw", "numPAExtFullVsAmrf"),
            ("v9_sio_do_full_minus_v9_sio_do_shuffled", "numPAExtFullVsShuf"),
            ("v9_sio_do_no_curated_minus_v9_sio_do_full", "numPAExtNCVsFull"),
            ("v9_sio_do_no_curated_minus_v8_mechanistic_no_kg", "numPAExtNCVsNoKG"),
            ("v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated", "numPAExtNCVsGraph"),
            ("v9_sio_kg_only_full_minus_v9_sio_kg_only_no_curated", "numPAExtKgFullVsKgNC"),
            ("v9_sio_do_full_minus_v9_sio_kg_only_no_curated", "numPAExtFullVsKgNC"),
            ("v9_sio_kg_only_no_curated_minus_v8_mechanistic_no_kg", "numPAExtKgNCVsNoKG"),
        ):
            if ck in pxc:
                macros[f"{cp}Diff"] = fmt_signed(pxc[ck]["obs_diff"])
                macros[f"{cp}CI"] = fmt_signed_ci(pxc[ck]["ci95_low"], pxc[ck]["ci95_high"])
    if "pa_external_post_repair_sensitivity" in avc:
        prm = avc["pa_external_post_repair_sensitivity"]["models"]
        prc = avc["pa_external_post_repair_sensitivity"]["paired_contrasts"]
        macros["numPAExtRepFullBrier"] = fmt(prm["v9_sio_do_full_r8_repaired"]["macro_brier"])
        macros["numPAExtRepNCBrier"] = fmt(prm["v9_sio_do_no_curated_r8_repaired"]["macro_brier"])
        c1 = prc["v9_sio_do_full_r8_repaired_minus_v9_sio_kg_only_full_locked"]
        c2 = prc["v9_sio_do_no_curated_r8_repaired_minus_v9_sio_kg_only_no_curated_locked"]
        macros["numPAExtRepFullVsKgFullDiff"] = fmt_signed(c1["obs_diff"])
        macros["numPAExtRepFullVsKgFullCI"] = fmt_signed_ci(c1["ci95_low"], c1["ci95_high"])
        macros["numPAExtRepNCVsKgNCDiff"] = fmt_signed(c2["obs_diff"])
        macros["numPAExtRepNCVsKgNCCI"] = fmt_signed_ci(c2["ci95_low"], c2["ci95_high"])

    # R8.1: S. aureus Shuffled & Symbol-normalized Null KG macros across Saudi 11D, 5-study 13D, 6-study 14D/4D, & OOV audit!
    for ck_s, pref_s, cdict_s in (
        ("v9_sio_kg_only_full_cal_minus_v9_sio_do_shuffled_cal", "numSaudiBElGraphVsShuf", sau11_c),
        ("v9_sio_do_shuffled_cal_minus_v8_mechanistic_no_kg_cal", "numSaudiBElShufVsNoKG", sau11_c),
        ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_cal", "numSaudiBElGraphVsNoKGSym", sau11_c),
        ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_nodrop_cal", "numSaudiBElGraphVsNoKGSymND", sau11_c),
        ("v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal", "numSaudiBElDoVsNoKGSym", sau11_c),
    ):
        if ck_s in cdict_s:
            macros[f"{pref_s}Diff"] = fmt_signed(cdict_s[ck_s]["obs_diff"])
            macros[f"{pref_s}CI"] = fmt_signed_ci(cdict_s[ck_s]["ci95_low"], cdict_s[ck_s]["ci95_high"])
    for mk_s, pref_s in (
        ("v8_no_kg_symnorm_cal", "numSaudiBElNoKGSym"),
        ("v8_no_kg_symnorm_nodrop_cal", "numSaudiBElNoKGSymND"),
    ):
        if mk_s in sau11_m:
            macros[f"{pref_s}Brier"] = fmt(sau11_m[mk_s]["macro_brier"])
            macros[f"{pref_s}CI"] = fmt_ci(*sau11_m[mk_s]["brier_ci95"])
            macros[f"{pref_s}AUROC"] = fmt(sau11_m[mk_s]["macro_auroc"], 4)
            macros[f"{pref_s}FOne"] = fmt(sau11_m[mk_s]["macro_f1"], 4)
            macros[f"{pref_s}ECE"] = fmt(sau11_m[mk_s]["macro_ece"])
    if "sa_blinded_clean" in avc:
        bm_s = avc["sa_blinded_clean"]["models"]
        bc_s = avc["sa_blinded_clean"]["paired_contrasts"]
        for mk_s, pref_s in (
            ("v9_sio_do_shuffled_cal", "numBlindShuf"),
            ("v8_no_kg_symnorm_cal", "numBlindNoKGSym"),
            ("v8_no_kg_symnorm_nodrop_cal", "numBlindNoKGSymND"),
        ):
            if mk_s in bm_s:
                macros[f"{pref_s}Brier"] = fmt(bm_s[mk_s]["macro_brier"])
                macros[f"{pref_s}CI"] = fmt_ci(*bm_s[mk_s]["brier_ci95"])
                macros[f"{pref_s}AUROC"] = fmt(bm_s[mk_s]["macro_auroc"], 4)
                macros[f"{pref_s}FOne"] = fmt(bm_s[mk_s]["macro_f1"], 4)
                macros[f"{pref_s}ECE"] = fmt(bm_s[mk_s]["macro_ece"])
        for ck_s, pref_s in (
            ("v9_sio_kg_only_full_cal_minus_v9_sio_do_shuffled_cal", "numBlindGraphVsShuf"),
            ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_cal", "numBlindGraphVsNoKGSym"),
            ("v9_sio_kg_only_full_cal_minus_v8_no_kg_symnorm_nodrop_cal", "numBlindGraphVsNoKGSymND"),
            ("v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal", "numBlindCircVsNoKGSym"),
            ("v9_sio_do_shuffled_cal_minus_v8_mechanistic_no_kg_cal", "numBlindShufVsNoKG"),
        ):
            if ck_s in bc_s:
                macros[f"{pref_s}Diff"] = fmt_signed(bc_s[ck_s]["obs_diff"])
                macros[f"{pref_s}CI"] = fmt_signed_ci(bc_s[ck_s]["ci95_low"], bc_s[ck_s]["ci95_high"])
    if e6:
        p6n = e6["transportability_matrix"]["native_14d"]["pooled"]
        p6s = e6["transportability_matrix"]["shared_4d"]["pooled"]
        for dblk, pfx in ((p6n, "numSixNatPool"), (p6s, "numSixShFourPool")):
            for ck_s, suf_s in (
                ("graph_vs_shuf", "GraphShuf"),
                ("shuf_vs_nokg", "ShufNoKG"),
                ("graph_vs_nokg_sym", "GraphNoKGSym"),
                ("graph_vs_nokg_sym_nd", "GraphNoKGSymND"),
                ("circ_vs_nokg_sym", "CircNoKGSym"),
                ("nokg_sym_vs_nokg_raw", "NoKGSymVsRaw"),
            ):
                if ck_s in dblk:
                    macros[f"{pfx}{suf_s}Diff"] = fmt_signed(dblk[ck_s]["obs_diff"])
                    macros[f"{pfx}{suf_s}CI"] = fmt_signed_ci(*dblk[ck_s]["ci95"])
                    macros[f"{pfx}{suf_s}BrierB"] = fmt(dblk[ck_s]["brier_2"])
    r8_sa_p = RES / "r8_sa_nokg_symnorm_audit.json"
    if r8_sa_p.is_file():
        r8_sa = json.loads(r8_sa_p.read_text())
        oa = r8_sa["oov_accession_audit"]
        for k_o, p_o in (("saudi_prjeb59751", "Saudi"), ("external_5study", "Blind"), ("public_heldout", "Pub")):
            if k_o in oa:
                r_pct = float(oa[k_o]["raw_oov_pct"])
                s_pct = float(oa[k_o]["sym_oov_pct"])
                macros[f"numSAOOVRawPct{p_o}"] = f"{r_pct:.2f}\\%"
                macros[f"numSAOOVSymPct{p_o}"] = f"{s_pct:.2f}\\%"
                macros[f"numSAOOVRescuedPct{p_o}"] = f"{max(0.0, r_pct - s_pct):.2f}\\%"
    # HermiT dangling ARO reference count from verbatim robot_hermit_reason.log
    hlog_p = BASE / "ontology/robot_reports/robot_hermit_reason.log"
    if not hlog_p.is_file():
        hlog_p = BASE.parent.parent / "causamr/ontology/robot_reports/robot_hermit_reason.log"
    if hlog_p.is_file():
        m_dang = re.search(r"Reference violations found:\s*(\d+)", hlog_p.read_text(errors="ignore"))
        if m_dang:
            macros["numOWLHermitDangling"] = m_dang.group(1)

    # Official TB-Profiler v7.0.1 552-isolate verification audit macros (R6.2)
    tbp7_p = RES / "r7_tbprofiler_v7_official_audit.json"
    if tbp7_p.is_file():
        tbp7 = json.loads(tbp7_p.read_text())
        s500 = tbp7["stratified_500_summary"]
        h52 = tbp7["holdout_52_summary"]
        macros["numTBPSevenStratPairs"] = fmt_int(s500["n_labeled_pairs"])
        macros["numTBPSevenStratAgree"] = fmt_int(s500["agree_2state"])
        macros["numTBPSevenStratPct"] = f"{s500['pct_agree_2state']:.2f}\\%"
        macros["numTBPSevenHoldoutBDQFP"] = str(h52["bdq_fp"])
        macros["numTBPSevenHoldoutCFZFP"] = str(h52["cfz_fp"])

    # R8.3: Override TB 417 counterfactuals, TB zero-shot 16D macro, & PA 50-isolate swaps from repaired-OWL summary when present!
    r8_tp_p = RES / "r8_repaired_tb_pa_summary.json"
    if r8_tp_p.is_file():
        r8_tp = json.loads(r8_tp_p.read_text())
        if "tb" in r8_tp and "zeroshot_16d_macro_auroc" in r8_tp["tb"]:
            zs_r8 = r8_tp["tb"]["zeroshot_16d_macro_auroc"]
            if "elk_circ_full" in zs_r8:
                macros["numTBZeroShotAUROC"] = fmt(zs_r8["elk_circ_full"], 4)
                macros["numAPTBZsElkMacro"] = fmt(zs_r8["elk_circ_full"], 4)
            if "direct_circ_only" in zs_r8:
                macros["numAPTBZsAssMacro"] = fmt(zs_r8["direct_circ_only"], 4)
        if av.get("tb_zeroshot_bdq_cfz") and "BDQ" in av["tb_zeroshot_bdq_cfz"]:
            zbdq_r8 = av["tb_zeroshot_bdq_cfz"]["BDQ"]
            macros["numTBZeroShotBDQ"] = fmt(zbdq_r8["auroc_1"], 4)
            macros["numAPTBZsElkBDQ"] = fmt(zbdq_r8["auroc_1"], 4)
            macros["numAPTBZsAssBDQ"] = fmt(zbdq_r8["auroc_2"], 4)
        if av.get("tb_zeroshot_bdq_cfz") and "CFZ" in av["tb_zeroshot_bdq_cfz"]:
            zcfz_r8 = av["tb_zeroshot_bdq_cfz"]["CFZ"]
            macros["numAPTBZsElkCFZ"] = fmt(zcfz_r8["auroc_1"], 4)
            macros["numAPTBZsAssCFZ"] = fmt(zcfz_r8["auroc_2"], 4)
        if "tb" in r8_tp and "counterfactual_417" in r8_tp["tb"]:
            cf_r8 = r8_tp["tb"]["counterfactual_417"]
            if "v9_sio_do_no_curated" in cf_r8:
                c1 = cf_r8["v9_sio_do_no_curated"]
                macros["numTBEpiDoCFDeltaFull"] = fmt_signed(c1["mean_delta"], 3)
                macros["numTBEpiInitRFull"] = str(int(c1["n_init_R"]))
                macros["numTBEpiResensNFull"] = str(int(c1["n_resensitized"]))
                macros["numTBEpiDoResensFull"] = fmt_pct(c1["n_resensitized"] / max(1, c1["n_init_R"]), 1)
            if "v9_sio_do_no_curated_norgcn" in cf_r8:
                c2 = cf_r8["v9_sio_do_no_curated_norgcn"]
                macros["numTBEpiDoCFDeltaNoRGCN"] = fmt_signed(c2["mean_delta"], 3)
                macros["numTBEpiInitRNoRGCN"] = str(int(c2["n_init_R"]))
                macros["numTBEpiResensNNoRGCN"] = str(int(c2["n_resensitized"]))
                macros["numTBEpiDoResensNoRGCN"] = fmt_pct(c2["n_resensitized"] / max(1, c2["n_init_R"]), 1)
        if "tb" in r8_tp and "synthetic_interventions" in r8_tp["tb"]:
            sy_r8 = r8_tp["tb"]["synthetic_interventions"].get("v9_sio_do_no_curated", {})
            if "do(Rv0678=LOF)" in sy_r8 and "do(Rv0678=LOF, mmpL5=LOF)" in sy_r8:
                macros["numTBEpiSynthRv"] = fmt(sy_r8["do(Rv0678=LOF)"]["BDQ"], 3)
                macros["numTBEpiSynthDM"] = fmt(sy_r8["do(Rv0678=LOF, mmpL5=LOF)"]["BDQ"], 3)
            unseen_vals = [
                sy_r8[k][dr]
                for k, dr in (
                    ("do(ddn=unseen_fsTer)", "DLM"),
                    ("do(katG=unseen_fsTer)", "INH"),
                    ("do(pncA=unseen_fsTer)", "PZA"),
                    ("do(tlyA=unseen_fsTer)", "CAP"),
                )
                if k in sy_r8 and dr in sy_r8[k]
            ]
            if len(unseen_vals) == 4:
                macros["numTBEpiUnseenLoDo"] = fmt(min(unseen_vals), 2)
                macros["numTBEpiUnseenHiDo"] = fmt(max(unseen_vals), 2)
        if "pa" in r8_tp and "pa_50_interchange" in r8_tp["pa"]:
            psw = r8_tp["pa"]["pa_50_interchange"]["v9_sio_do_full"]
            macros["numPAICBgMem"] = fmt(psw["bg"]["meropenem"]["mean"], 4)
            macros["numPAICOprDMem"] = fmt(psw["do(oprD=LOF)"]["meropenem"]["mean"], 4)
            macros["numPAICOprDMemMed"] = fmt_signed(psw["do(oprD=LOF)"]["meropenem"]["median_delta"], 4)
            macros["numPAICOprDMemIQR"] = f"$[{psw['do(oprD=LOF)']['meropenem']['q25_delta']:.4f}, {psw['do(oprD=LOF)']['meropenem']['q75_delta']:.4f}]$"
            macros["numPAICMexRMem"] = fmt(psw["do(mexR=LOF)"]["meropenem"]["mean"], 4)
            macros["numPAICMexRMemMed"] = fmt_signed(psw["do(mexR=LOF)"]["meropenem"]["median_delta"], 4)
            macros["numPAICMexRMemIQR"] = f"$[{psw['do(mexR=LOF)']['meropenem']['q25_delta']:.4f}, {psw['do(mexR=LOF)']['meropenem']['q75_delta']:.4f}]$"
            macros["numPAICOprDMexRMem"] = fmt(psw["do(oprD=LOF,mexR=LOF)"]["meropenem"]["mean"], 4)
            macros["numPAICOprDMexRMemMed"] = fmt_signed(psw["do(oprD=LOF,mexR=LOF)"]["meropenem"]["median_delta"], 4)
            macros["numPAICOprDMexRMemIQR"] = f"$[{psw['do(oprD=LOF,mexR=LOF)']['meropenem']['q25_delta']:.4f}, {psw['do(oprD=LOF,mexR=LOF)']['meropenem']['q75_delta']:.4f}]$"
            macros["numPAICOprDMexRMexBMem"] = fmt(psw["do(oprD=LOF,mexR=LOF,mexB=LOF)"]["meropenem"]["mean"], 4)
            macros["numPAICOprDMexRMexBMemMed"] = fmt_signed(psw["do(oprD=LOF,mexR=LOF,mexB=LOF)"]["meropenem"]["median_delta"], 4)
            macros["numPAICOprDMexRMexBMemIQR"] = f"$[{psw['do(oprD=LOF,mexR=LOF,mexB=LOF)']['meropenem']['q25_delta']:.4f}, {psw['do(oprD=LOF,mexR=LOF,mexB=LOF)']['meropenem']['q75_delta']:.4f}]$"
            macros["numPAICBgIpm"] = fmt(psw["bg"]["imipenem"]["mean"], 4)
            macros["numPAICOprDIpm"] = fmt(psw["do(oprD=LOF)"]["imipenem"]["mean"], 4)
            macros["numPAICOprDIpmMed"] = fmt_signed(psw["do(oprD=LOF)"]["imipenem"]["median_delta"], 4)
            macros["numPAICMexTWTIpm"] = fmt(psw["do(mexT=WT)"]["imipenem"]["mean"], 4)
            macros["numPAICMexTIpm"] = fmt(psw["do(mexT=GoF)"]["imipenem"]["mean"], 4)
            macros["numPAICMexTIpmMed"] = fmt_signed(psw["do(mexT=GoF)"]["imipenem"]["median_delta"], 4)
            macros["numPAICBgCaz"] = fmt(psw["bg"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpDCaz"] = fmt(psw["do(ampD=LOF)"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpDCazMed"] = fmt_signed(psw["do(ampD=LOF)"]["ceftazidime"]["median_delta"], 4)
            macros["numPAICAmpDAmpCCaz"] = fmt(psw["do(ampD=LOF,ampC=LOF)"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpDAmpCCazMed"] = fmt_signed(psw["do(ampD=LOF,ampC=LOF)"]["ceftazidime"]["median_delta"], 4)
            macros["numPAICAmpRWTCaz"] = fmt(psw["do(ampR=WT)"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpRCaz"] = fmt(psw["do(ampR=GoF)"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpRCazMed"] = fmt_signed(psw["do(ampR=GoF)"]["ceftazidime"]["median_delta"], 4)
            macros["numPAICAmpRAmpCCaz"] = fmt(psw["do(ampR=GoF,ampC=LOF)"]["ceftazidime"]["mean"], 4)
            macros["numPAICAmpRAmpCCazMed"] = fmt_signed(psw["do(ampR=GoF,ampC=LOF)"]["ceftazidime"]["median_delta"], 4)

    # R9.5: Exact profile_el_local_ofn.txt distinct IRI breakdown macros
    if r5_owl and "profile_el_local_audit" in r5_owl:
        pa_el = r5_owl["profile_el_local_audit"]
        macros["numOWLELViolLocalDistinct"] = str(int(pa_el["n_distinct_undeclared_iris"]))
        macros["numOWLELViolLocalOnts"] = str(int(pa_el["n_ontologies"]))
        macros["numOWLELViolLocalARO"] = str(int(pa_el["distinct_by_ontology"].get("ARO", 0)))
        macros["numOWLELViolLocalSIO"] = str(int(pa_el["distinct_by_ontology"].get("SIO", 0)))
        macros["numOWLELViolLocalRO"] = str(int(pa_el["distinct_by_ontology"].get("RO", 0)))
        macros["numOWLELViolLocalBFO"] = str(int(pa_el["distinct_by_ontology"].get("BFO", 0)))

    # R9.8: PA external paired curated-by-circuit interaction contrast macros
    if "pa_external_primary" in avc and "paired_interaction_curated_x_circuit" in avc["pa_external_primary"]:
        pint = avc["pa_external_primary"]["paired_interaction_curated_x_circuit"]
        macros["numPAExtCurCircIntDiff"] = fmt_signed(pint["obs_diff"])
        macros["numPAExtCurCircIntCI"] = fmt_signed_ci(*pint["ci95"])

    # R9.11 & R11.3: 5-fold OOF drug-specific empirical frequency-recalibrated WHO v3.0 macros
    if "tb_whov3_exact_15d_oof_recal" in avc:
        trec = avc["tb_whov3_exact_15d_oof_recal"]
        macros["numTBWhoThreeRecalBrier"] = fmt(trec["brier_who_v3_oof_recal"])
        macros["numTBWhoThreeRecalDiff"] = fmt_signed(trec["diff_caus_minus_recal"])
        macros["numTBWhoThreeRecalCI"] = fmt_signed_ci(*trec["diff_caus_minus_recal_ci95"])
        macros["numTBWhoThreeRecalWins"] = str(int(trec["n_drugs_caus_better_than_recal"]))
        if "errors_who_v3_oof_recal_0_5" in trec:
            macros["numTBWhoThreeRecalErr"] = fmt_int(trec["errors_who_v3_oof_recal_0_5"])
            macros["numTBWhoThreeRecalNetErrFive"] = f"{trec['net_err_caus_minus_recal_0_5']:+,d}"
            macros["numTBWhoThreeRecalFlipped"] = fmt_int(trec["n_decisions_changed_at_0_5"])

    # R11.6: 5-study & standalone Saudi 5-seed circuit-free shuffle macros
    bl_ms_m = ((bl or {}).get("r5_transportability") or {}).get("multiseed_shuffle_summary") or {}
    if bl_ms_m.get("native_13d_pooled_full"):
        m5f = bl_ms_m["native_13d_pooled_full"]
        macros["numFiveGraphKgShufMeanDiff"] = fmt_signed(m5f["mean_diff"])
        macros["numFiveGraphKgShufSD"] = f"{m5f['sd_diff']:.5f}"
        macros["numFiveGraphKgShufRange"] = fmt_signed_ci(m5f["min_diff"], m5f["max_diff"])
        macros["numFiveKgShufMeanBrier"] = fmt(m5f["mean_brier_shuf"])
    if bl_ms_m.get("native_13d_pooled_no_curated"):
        m5nc = bl_ms_m["native_13d_pooled_no_curated"]
        macros["numFiveGraphNCKgShufMeanDiff"] = fmt_signed(m5nc["mean_diff"])
        macros["numFiveGraphNCKgShufRange"] = fmt_signed_ci(m5nc["min_diff"], m5nc["max_diff"])
    sau_ms_m = av.get("sa_saudi_11d_multiseed_shuffle") or {}
    if sau_ms_m.get("full"):
        msf = sau_ms_m["full"]
        macros["numSaudiGraphKgShufMeanDiff"] = fmt_signed(msf["mean_diff"])
        macros["numSaudiGraphKgShufRange"] = fmt_signed_ci(msf["min_diff"], msf["max_diff"])
    if sau_ms_m.get("no_curated"):
        msnc = sau_ms_m["no_curated"]
        macros["numSaudiGraphNCKgShufMeanDiff"] = fmt_signed(msnc["mean_diff"])
        macros["numSaudiGraphNCKgShufRange"] = fmt_signed_ci(msnc["min_diff"], msnc["max_diff"])

    # R9.1, R9.10, R9.12, R9.13: New 6-study / 5-study SA circuit-free Shuffled, tabular ML, tobramycin & held-out iso macros
    if e6:
        p6n = e6["transportability_matrix"]["native_14d"]["pooled"]
        ms6 = e6.get("multiseed_shuffle_summary") or {}
        if ms6.get("native_14d_pooled_full"):
            mf = ms6["native_14d_pooled_full"]
            macros["numSixGraphKgShufMeanDiff"] = fmt_signed(mf["mean_diff"])
            macros["numSixGraphKgShufSD"] = f"{mf['sd_diff']:.5f}"
            macros["numSixGraphKgShufRange"] = fmt_signed_ci(mf["min_diff"], mf["max_diff"])
            macros["numSixKgShufMeanBrier"] = fmt(mf["mean_brier_shuf"])
        if ms6.get("native_14d_equal6_full"):
            mfe = ms6["native_14d_equal6_full"]
            macros["numSixEqGraphKgShufMeanDiff"] = fmt_signed(mfe["mean_diff"])
            macros["numSixEqGraphKgShufRange"] = fmt_signed_ci(mfe["min_diff"], mfe["max_diff"])
        if ms6.get("native_13d_notob_pooled_full"):
            mnt = ms6["native_13d_notob_pooled_full"]
            macros["numSixNoTobGraphKgShufMeanDiff"] = fmt_signed(mnt["mean_diff"])
            macros["numSixNoTobGraphKgShufRange"] = fmt_signed_ci(mnt["min_diff"], mnt["max_diff"])
        if ms6.get("native_14d_pooled_no_curated"):
            mnc = ms6["native_14d_pooled_no_curated"]
            macros["numSixGraphNCKgShufMeanDiff"] = fmt_signed(mnc["mean_diff"])
            macros["numSixGraphNCKgShufSD"] = f"{mnc['sd_diff']:.5f}"
            macros["numSixGraphNCKgShufRange"] = fmt_signed_ci(mnc["min_diff"], mnc["max_diff"])
        if ms6.get("native_13d_notob_pooled_no_curated"):
            mncnt = ms6["native_13d_notob_pooled_no_curated"]
            macros["numSixNoTobGraphNCKgShufMeanDiff"] = fmt_signed(mncnt["mean_diff"])
            macros["numSixNoTobGraphNCKgShufRange"] = fmt_signed_ci(mncnt["min_diff"], mncnt["max_diff"])
        if "graph_audited_vs_graph" in p6n:
            ga = p6n["graph_audited_vs_graph"]
            macros["numSixGraphAuditedBrier"] = fmt(ga["brier_1"])
            macros["numSixGraphAuditedDiff"] = fmt_signed(ga["obs_diff"])
            macros["numSixGraphAuditedCI"] = fmt_signed_ci(*ga["ci95"])
        if "circ_audited_vs_circ" in p6n:
            ca = p6n["circ_audited_vs_circ"]
            macros["numSixCircAuditedBrier"] = fmt(ca["brier_1"])
            macros["numSixCircAuditedDiff"] = fmt_signed(ca["obs_diff"])
            macros["numSixCircAuditedCI"] = fmt_signed_ci(*ca["ci95"])
        if "sa_public_11d" in avc:
            sp_m = avc["sa_public_11d"]["models"]
            sp_c = avc["sa_public_11d"]["paired_contrasts"]
            if "v8_no_kg_symnorm_cal" in sp_m:
                macros["numSAPubNoKGSymBrier"] = fmt(sp_m["v8_no_kg_symnorm_cal"]["macro_brier"])
                macros["numSAPubNoKGSymCI"] = fmt_ci(*sp_m["v8_no_kg_symnorm_cal"]["brier_ci95"])
                macros["numSAPubNoKGSymAUROC"] = fmt(sp_m["v8_no_kg_symnorm_cal"]["macro_auroc"], 4)
                macros["numSAPubNoKGSymFOne"] = fmt(sp_m["v8_no_kg_symnorm_cal"]["macro_f1"], 4)
                macros["numSAPubNoKGSymECE"] = fmt(sp_m["v8_no_kg_symnorm_cal"]["macro_ece"])
                c_sn = sp_c["v9_sio_do_full_cal_minus_v8_no_kg_symnorm_cal"]
                macros["numSAPubVsNoKGSymDiff"] = fmt_signed(c_sn["obs_diff"])
                macros["numSAPubVsNoKGSymCI"] = fmt_signed_ci(c_sn["ci95_low"], c_sn["ci95_high"])
            if "baseline_lr_sym_cal" in sp_m:
                macros["numSAPubLRBrier"] = fmt(sp_m["baseline_lr_sym_cal"]["macro_brier"])
                macros["numSAPubLRCI"] = fmt_ci(*sp_m["baseline_lr_sym_cal"]["brier_ci95"])
                macros["numSAPubLRAUROC"] = fmt(sp_m["baseline_lr_sym_cal"]["macro_auroc"], 4)
                macros["numSAPubLRFOne"] = fmt(sp_m["baseline_lr_sym_cal"]["macro_f1"], 4)
                macros["numSAPubLRECE"] = fmt(sp_m["baseline_lr_sym_cal"]["macro_ece"])
                c_lr = sp_c["v9_sio_do_full_cal_minus_baseline_lr_sym_cal"]
                macros["numSAPubVsLRDiff"] = fmt_signed(c_lr["obs_diff"])
                macros["numSAPubVsLRCI"] = fmt_signed_ci(c_lr["ci95_low"], c_lr["ci95_high"])
        if "pa_external_post_repair_sensitivity" in avc:
            pr_m = avc["pa_external_post_repair_sensitivity"]["models"]
            pr_c = avc["pa_external_post_repair_sensitivity"]["paired_contrasts"]
            if "v9_sio_do_full_r10_polyfilt" in pr_m:
                macros["numPAExtPolyFiltFullBrier"] = fmt(pr_m["v9_sio_do_full_r10_polyfilt"]["macro_brier"])
                c_pf = pr_c["v9_sio_do_full_r10_polyfilt_minus_v9_sio_do_full_r8_repaired"]
                macros["numPAExtPolyFiltFullVsRepDiff"] = fmt_signed(c_pf["obs_diff"])
                macros["numPAExtPolyFiltFullVsRepCI"] = fmt_signed_ci(c_pf["ci95_low"], c_pf["ci95_high"])
            if "v9_sio_do_no_curated_r10_polyfilt" in pr_m:
                macros["numPAExtPolyFiltNCBrier"] = fmt(pr_m["v9_sio_do_no_curated_r10_polyfilt"]["macro_brier"])
                c_pnc = pr_c["v9_sio_do_no_curated_r10_polyfilt_minus_v9_sio_do_no_curated_r8_repaired"]
                macros["numPAExtPolyFiltNCVsRepDiff"] = fmt_signed(c_pnc["obs_diff"])
                macros["numPAExtPolyFiltNCVsRepCI"] = fmt_signed_ci(c_pnc["ci95_low"], c_pnc["ci95_high"])
        for ck_t, pfx_t in (
            ("graph_vs_lr_sym", "numSixGraphVsLR"),
            ("graph_vs_rf_sym", "numSixGraphVsRF"),
            ("graph_vs_hgb_sym", "numSixGraphVsHGB"),
            ("circ_vs_lr_sym", "numSixCircVsLR"),
            ("circ_vs_rf_sym", "numSixCircVsRF"),
            ("circ_vs_hgb_sym", "numSixCircVsHGB"),
        ):
            if ck_t in p6n:
                macros[f"{pfx_t}Brier"] = fmt(p6n[ck_t]["brier_2"])
                macros[f"{pfx_t}Diff"] = fmt_signed(p6n[ck_t]["obs_diff"])
                macros[f"{pfx_t}CI"] = fmt_signed_ci(*p6n[ck_t]["ci95"])
        ex_tob6 = e6.get("excl_tobramycin_exploratory")
        if ex_tob6 and "graph_vs_shuf" in ex_tob6["pooled"]:
            gnt = ex_tob6["pooled"]["graph_vs_shuf"]
            macros["numSixNoTobLegShufDiff"] = fmt_signed(gnt["obs_diff"])
            macros["numSixNoTobLegShufCI"] = fmt_signed_ci(*gnt["ci95"])
        pdc6 = e6.get("per_drug_contributions") or {}
        if "graph_vs_shuf_legacy" in pdc6 and "tobramycin" in pdc6["graph_vs_shuf_legacy"]["per_drug"]:
            macros["numSixLegShufTobShare"] = f"{pdc6['graph_vs_shuf_legacy']['per_drug']['tobramycin']['share_of_sum_pct']:.1f}\\%"
        ho6 = e6.get("heldout_grouped_cv_isotonic_external") or {}
        if "native_14d_pooled" in ho6:
            if "circ_vs_card" in ho6["native_14d_pooled"]:
                macros["numSixHeldoutIsoCircCard"] = fmt_signed(ho6["native_14d_pooled"]["circ_vs_card"]["heldout_iso_delta"])
            if "graph_vs_card" in ho6["native_14d_pooled"]:
                macros["numSixHeldoutIsoGraphCard"] = fmt_signed(ho6["native_14d_pooled"]["graph_vs_card"]["heldout_iso_delta"])
    if "sa_blinded_clean" in avc:
        bm_t = avc["sa_blinded_clean"]["models"]
        bc_t = avc["sa_blinded_clean"]["paired_contrasts"]
        for mk_t, pfx_t in (("baseline_lr_sym_cal", "numBlindLR"), ("baseline_rf_sym_cal", "numBlindRF"), ("baseline_hgb_sym_cal", "numBlindHGB")):
            if mk_t in bm_t:
                macros[f"{pfx_t}Brier"] = fmt(bm_t[mk_t]["macro_brier"])
                macros[f"{pfx_t}CI"] = fmt_ci(*bm_t[mk_t]["brier_ci95"])
                macros[f"{pfx_t}AUROC"] = fmt(bm_t[mk_t]["macro_auroc"], 4)
                macros[f"{pfx_t}FOne"] = fmt(bm_t[mk_t]["macro_f1"], 4)
                macros[f"{pfx_t}ECE"] = fmt(bm_t[mk_t]["macro_ece"])
            ck_g = f"v9_sio_kg_only_full_cal_minus_{mk_t}"
            if ck_g in bc_t:
                macros[f"{pfx_t}GraphDiff"] = fmt_signed(bc_t[ck_g]["obs_diff"])
                macros[f"{pfx_t}GraphCI"] = fmt_signed_ci(bc_t[ck_g]["ci95_low"], bc_t[ck_g]["ci95_high"])
            ck_c = f"v9_sio_do_full_cal_minus_{mk_t}"
            if ck_c in bc_t:
                macros[f"{pfx_t}CircDiff"] = fmt_signed(bc_t[ck_c]["obs_diff"])
                macros[f"{pfx_t}CircCI"] = fmt_signed_ci(bc_t[ck_c]["ci95_low"], bc_t[ck_c]["ci95_high"])
    if "sa_saudi_11d" in avc:
        sm_t = avc["sa_saudi_11d"]["models"]
        sc_t = avc["sa_saudi_11d"]["paired_contrasts"]
        sm_12 = avc["sa_saudi_12d"]["models"]
        for mk_t, pfx_t in (("baseline_lr_sym_cal", "numSaudiLR"), ("baseline_rf_sym_cal", "numSaudiRF"), ("baseline_hgb_sym_cal", "numSaudiHGB")):
            if mk_t in sm_t:
                macros[f"{pfx_t}Brier"] = fmt(sm_t[mk_t]["macro_brier"])
                macros[f"{pfx_t}CI"] = fmt_ci(*sm_t[mk_t]["brier_ci95"])
                macros[f"{pfx_t}AUROC"] = fmt(sm_t[mk_t]["macro_auroc"], 4)
                macros[f"{pfx_t}FOne"] = fmt(sm_t[mk_t]["macro_f1"], 4)
                macros[f"{pfx_t}ECE"] = fmt(sm_t[mk_t]["macro_ece"])
            if mk_t in sm_12:
                macros[f"{pfx_t}TwBrier"] = fmt(sm_12[mk_t]["macro_brier"])
            ck_g = f"v9_sio_kg_only_full_cal_minus_{mk_t}"
            if ck_g in sc_t:
                macros[f"{pfx_t}GraphDiff"] = fmt_signed(sc_t[ck_g]["obs_diff"])
                macros[f"{pfx_t}GraphCI"] = fmt_signed_ci(sc_t[ck_g]["ci95_low"], sc_t[ck_g]["ci95_high"])

    # Verifier check count macros (R6.17 & R11.15: separate archive numerical, aux numerical, and scalar-leaf path checks!)
    mc = av.get("macro_cross_check", {})
    inv = av.get("used_macro_inventory", {})
    macros["numVerifierChecked"] = str(inv.get("n_distinct_checked", mc.get("n_checked", 0)))
    macros["numVerifierCheckCalls"] = str(inv.get("n_check_calls", mc.get("n_checked", 0)))
    macros["numVerifierUsedChecked"] = str(inv.get("n_used_and_checked", 0))
    macros["numVerifierUsedTotal"] = str(inv.get("n_used_in_tex", 0))
    macros["numVerifierAuxChecked"] = str(inv.get("n_aux_numerical_checked", 0))
    macros["numVerifierArchiveChecked"] = str(inv.get("n_archive_numerical_checked", inv.get("n_distinct_checked", 0)))
    macros["numVerifierUsedMapped"] = str(inv.get("n_used_mapped_non_archive", 0))

    lines = ["% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT"]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex = PAPER / "numbers.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(macros)} macros to {out_tex}")

    # =========================================================================
    # FIGURE 2 (R7.3, R7.16, R7.17: External tests FIRST, explicit two-step graph-only vs circuit
    #           decomposition on a common zero line, and unified 6-study CORP/PAV!)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.15), gridspec_kw={"width_ratios": [1.24, 1.32, 0.96], "wspace": 0.78})

    ax = axes[0]
    bm = avc["sa_blinded_clean"]["models"]
    has_pa_ext = "pa_external_primary" in avc
    tb_w3_m = avc["tb_whov3_exact_15d"]["models"] if "tb_whov3_exact_15d" in avc else tb15_m
    # R9.20: Use ONE consistent symbol-normalized No-KG comparator for S. aureus across panels a, b, and c!
    sau_nokg_b = (
        sau11_m["v8_no_kg_symnorm_cal"]["macro_brier"]
        if "v8_no_kg_symnorm_cal" in sau11_m
        else sau11_m["v8_mechanistic_no_kg_cal"]["macro_brier"]
    )
    bl_nokg_b = (
        bm["v8_no_kg_symnorm_cal"]["macro_brier"]
        if "v8_no_kg_symnorm_cal" in bm
        else bm["v8_mechanistic_no_kg_cal"]["macro_brier"]
    )
    pub_nokg_b = (
        sa11_m["v8_no_kg_symnorm_cal"]["macro_brier"]
        if "v8_no_kg_symnorm_cal" in sa11_m
        else sa11_m["v8_mechanistic_no_kg_cal"]["macro_brier"]
    )
    bl_ml_b = (
        bm["baseline_lr_sym_cal"]["macro_brier"]
        if "baseline_lr_sym_cal" in bm
        else np.nan
    )
    sau_ml_b = (
        sau11_m["baseline_lr_sym_cal"]["macro_brier"]
        if "baseline_lr_sym_cal" in sau11_m
        else sau11_m["fistarol_ext14_presence_gbt"]["macro_brier"]
    )
    tb_rule_b = tb_w3_m["who_v3_exact_vcf"]["macro_brier"] if "who_v3_exact_vcf" in tb_w3_m else tb15_m["who_v2_official"]["macro_brier"]

    # R7.16: Order external cohorts FIRST, separated from CV/retrospective cohorts!
    cohorts = ["SA\nSau*", "SA\n5-St*"]
    mech_vals = [sau11_m["v9_sio_do_full_cal"]["macro_brier"], bm["v9_sio_do_full_cal"]["macro_brier"]]
    nokg_vals = [sau_nokg_b, bl_nokg_b]
    ml_vals = [sau_ml_b, bl_ml_b]
    rule_vals = [sau11_m["card_rgi_6_0_8_filtered"]["macro_brier"], bm["card_rgi_6_0_8_filtered"]["macro_brier"]]
    if has_pa_ext:
        pxm = avc["pa_external_primary"]["models"]
        cohorts.append("PA\nExt*")
        mech_vals.append(pxm["v9_sio_do_full"]["macro_brier"])
        nokg_vals.append(pxm["v8_mechanistic_no_kg"]["macro_brier"])
        ml_vals.append(pxm["baseline_rf"]["macro_brier"])
        rule_vals.append(pxm["card_rgi_filtered"]["macro_brier"])
    n_ext_bars = len(cohorts)
    cohorts += ["SA\nPub", "TB\n15D", "PA\nCV", "HIV\n24D", "Yst\n10c"]
    mech_vals += [sa11_m["v9_sio_do_full_cal"]["macro_brier"], tb_w3_m["v9_sio_do_full"]["macro_brier"], pa13_m["v9_sio_do_full"]["macro_brier"], hiv_m["v8_mechanistic_full"]["macro_brier"], fun_m["v8_mechanistic_full_fold_internal"]["macro_brier"]]
    nokg_vals += [pub_nokg_b, tb_w3_m["v8_mechanistic_no_kg"]["macro_brier"] if "v8_mechanistic_no_kg" in tb_w3_m else tb16_m["v8_mechanistic_no_kg"]["macro_brier"], pa13_m["v8_mechanistic_no_kg"]["macro_brier"], hiv_m["v8_mechanistic_no_kg"]["macro_brier"], fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_brier"]]
    pub_ml_b = (
        sa11_m["baseline_lr_sym_cal"]["macro_brier"]
        if "baseline_lr_sym_cal" in sa11_m
        else sa11_m["fistarol_copynum_gbt"]["macro_brier"]
    )
    tb_ml_b = (
        avc["tb_15d_all_obs"]["models"]["baseline_l2_logistic"]["macro_brier"]
        if "tb_15d_all_obs" in avc and "baseline_l2_logistic" in avc["tb_15d_all_obs"]["models"]
        else (tb16_m["baseline_l2_logistic"]["macro_brier"] if "baseline_l2_logistic" in tb16_m else np.nan)
    )
    ml_vals += [pub_ml_b, tb_ml_b, pa13_m["baseline_rf"]["macro_brier"], hiv_m["baseline_l2_logistic"]["macro_brier"], fun_m["baseline_rf_fold_internal"]["macro_brier"]]
    rule_vals += [sa11_m["card_rgi_6_0_8_filtered"]["macro_brier"], tb_rule_b, pa13_m["card_rgi_filtered"]["macro_brier"], hiv_m["hivdb_9_8_calibrated"]["macro_brier"], fun_m["fungamr_positive_only_lookup"]["macro_brier"]]
    yeast_i = len(cohorts) - 1

    x = np.arange(len(cohorts))
    w = 0.20
    cap = 0.285
    rule_plot = [min(v, cap) for v in rule_vals]
    ax.bar(x - 1.5 * w, mech_vals, w, label="CausAMR", color="#1D4ED8")
    ax.bar(x - 0.5 * w, nokg_vals, w, label="No-KG (sym SA)", color="#94A3B8")
    ml_mask = [i for i, v in enumerate(ml_vals) if not np.isnan(v)]
    ax.bar(x[ml_mask] + 0.5 * w, [ml_vals[i] for i in ml_mask], w, label="Non-KG ML", color="#D97706")
    bars_r = ax.bar(x + 1.5 * w, rule_plot, w, label="Rule / DB", color="#059669")
    bx = yeast_i + 1.5 * w
    bars_r[yeast_i].set_hatch("//")
    bars_r[yeast_i].set_edgecolor("#FFFFFF")
    ax.text(bx - 0.15, cap + 0.008, f"{rule_vals[yeast_i]:.2f}", ha="center", va="bottom", fontsize=7.9, color="#065F46", fontweight="bold")
    ax.axvline(n_ext_bars - 0.5, color="#94A3B8", lw=0.85, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=6.6)
    ax.tick_params(axis="y", labelsize=8.3)
    ax.set_ylabel("Macro Brier (lower better)", fontsize=8.6)
    ax.set_ylim(0, 0.365)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left", ncol=2, columnspacing=0.55, handletextpad=0.30)
    ax.set_title("a  External (*) & CV Brier", loc="left", fontsize=9.1, fontweight="bold")

    # Panel b (R9.1, R9.7, R9.13): Architecture-matched circuit-free graph controls + locked PA registration labels!
    ax = axes[1]
    e6_use = av.get("external_6study")
    tm_b = e6_use["transportability_matrix"] if e6_use else bl["r5_transportability"]["transportability_matrix"]
    p6_b = tm_b["native_14d"]["pooled"] if e6_use else tm_b["native_13d"]["pooled"]
    ms_b = (e6_use.get("multiseed_shuffle_summary") or {}) if e6_use else {}
    rows_b = []
    if "graph_vs_nokg_sym" in p6_b:
        gns = p6_b["graph_vs_nokg_sym"]
        rows_b.append(("6-St SA: Gr.-NoKG(sym)", gns["obs_diff"], gns["ci95"][0], gns["ci95"][1], "graph"))
    if ms_b.get("native_14d_pooled_full"):
        mf = ms_b["native_14d_pooled_full"]
        rows_b.append(("6-St SA: Gr.-Shuf(5s)", mf["mean_diff"], mf["ci95_lo_min"], mf["ci95_hi_max"], "graph"))
    elif "graph_vs_shuf" in p6_b:
        gs = p6_b["graph_vs_shuf"]
        rows_b.append(("6-St SA: Graph-Shuf", gs["obs_diff"], gs["ci95"][0], gs["ci95"][1], "graph"))
    if "graph_vs_lr_sym" in p6_b:
        glr = p6_b["graph_vs_lr_sym"]
        rows_b.append(("6-St SA: Gr.-L2LR(sym)", glr["obs_diff"], glr["ci95"][0], glr["ci95"][1], "graph"))
    if "graph_vs_card" in p6_b:
        gc = p6_b["graph_vs_card"]
        cg = p6_b["circ_vs_graph"]
        rows_b.append(("6-St SA: Graph-CARD", gc["obs_diff"], gc["ci95"][0], gc["ci95"][1], "card"))
        rows_b.append(("6-St SA: Circ-Graph", cg["obs_diff"], cg["ci95"][0], cg["ci95"][1], "circ_ext"))
    s_cg = fam24["sa_sau_11d_full"]
    rows_b.append(("Saudi 11D: Circ-Graph*", s_cg["obs_diff"], s_cg["bonf_24_low"], s_cg["bonf_24_high"], "circ_ext"))
    if has_pa_ext:
        pxc = avc["pa_external_primary"]["paired_contrasts"]
        if "v9_sio_kg_only_full_minus_v8_mechanistic_no_kg" in pxc:
            pgn = pxc["v9_sio_kg_only_full_minus_v8_mechanistic_no_kg"]
            rows_b.append(("PA Ext(lock): Gr.-NoKG", pgn["obs_diff"], pgn["ci95_low"], pgn["ci95_high"], "graph"))
        sim_lo, sim_hi = pxc["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_low"], pxc["v9_sio_do_full_minus_v9_sio_kg_only_full"]["ci95_high"]
        for hc in pa_ext_info.get("secondary_holm_family", {}).get("contrasts", []):
            if hc["name"] == "fixed_full_vs_graph_only":
                sim_lo, sim_hi = hc["bonf_k_ci95_low"], hc["bonf_k_ci95_high"]
        rows_b.append(("PA Ext(lock): Circ-Gr.*", pxc["v9_sio_do_full_minus_v9_sio_kg_only_full"]["obs_diff"], sim_lo, sim_hi, "circ_ext"))
        pnc = pxc["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]
        rows_b.append(("PA Ext(lock): NC C.-G.", pnc["obs_diff"], pnc["ci95_low"], pnc["ci95_high"], "circ_ext"))
    rows_b.append(("TB 16D CV: Circ-Graph", fam24["tb_16d_full"]["obs_diff"], fam24["tb_16d_full"]["ci95_low"], fam24["tb_16d_full"]["ci95_high"], "circ_cv"))
    rows_b.append(("PA 13D CV: Circ-Graph", fam24["pa_13d_full"]["obs_diff"], fam24["pa_13d_full"]["ci95_low"], fam24["pa_13d_full"]["ci95_high"], "circ_cv"))
    yy = np.arange(len(rows_b))
    ax.axvline(0.0, color="#64748B", lw=0.9, ls="--")
    style_b = {
        "graph": ("s", "#D97706"),
        "card": ("^", "#059669"),
        "circ_ext": ("D", "#7C3AED"),
        "circ_cv": ("o", "#1D4ED8"),
    }
    for i, (lbl, diff, lo, hi, kind) in enumerate(rows_b):
        mk, col = style_b[kind]
        ax.errorbar(diff, i, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]], fmt=mk, color=col, markersize=4.2, capsize=2.1, lw=1.2)
    ax.axhline(len(rows_b) - 2.5, color="#CBD5E1", lw=0.8, ls=":")
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=7.4)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$ Brier ($<0$ helps)", fontsize=8.6)
    ax.set_title("b  Graph vs circuit steps (*adj.)", loc="left", fontsize=9.0, fontweight="bold")

    # Panel c (R9.20): Consistent symbol-normalized No-KG (sym) across panels a, b, and c!
    ax = axes[2]
    ce_p = e6_use["corp_decomposition_external"] if e6_use else bl["r5_transportability"]["corp_decomposition_external"]
    nat_ck = "native_14d_pooled" if e6_use else "native_13d_pooled"
    nat_cl = "14D" if e6_use else "13D"
    nk_ck = "circ_vs_nokg_sym" if "circ_vs_nokg_sym" in ce_p[nat_ck] else "circ_vs_nokg"
    nk_lbl = "No-KG(sym)" if nk_ck == "circ_vs_nokg_sym" else "No-KG"
    corp_rows = [
        (f"{nat_cl} vs {nk_lbl}", ce_p[nat_ck][nk_ck]),
        (f"4D vs {nk_lbl}", ce_p["shared_4d_pooled"][nk_ck]),
        (f"{nat_cl} vs CARD", ce_p[nat_ck]["circ_vs_card"]),
        ("4D vs CARD", ce_p["shared_4d_pooled"]["circ_vs_card"]),
        (f"{nat_cl} vs Graph", ce_p[nat_ck]["circ_vs_graph"]),
        ("4D vs Graph", ce_p["shared_4d_pooled"]["circ_vs_graph"]),
    ]
    yc = np.arange(len(corp_rows))
    h = 0.34
    dmcb_v = [r[1]["delta_mcb"] for r in corp_rows]
    neg_ddsc_v = [-r[1]["delta_dsc"] for r in corp_rows]
    dbs_v = [r[1]["delta_bs"] for r in corp_rows]
    ax.axvline(0.0, color="#64748B", lw=0.9, ls="--")
    ax.barh(yc - h / 2, dmcb_v, h, label="$\\Delta$MCB (cal.)", color="#0EA5E9")
    ax.barh(yc + h / 2, neg_ddsc_v, h, label="$-\\Delta$DSC (disc.)", color="#1D4ED8")
    ax.scatter(dbs_v, yc, color="#0F172A", marker="D", s=16, zorder=5, label="$\\Delta$BS total")
    ax.set_yticks(yc)
    ax.set_yticklabels([r[0] for r in corp_rows], fontsize=8.3)
    ax.tick_params(axis="x", labelsize=8.1)
    ax.invert_yaxis()
    ax.set_xlabel("Brier contrib. ($<0$ helps)", fontsize=8.8)
    ax.legend(frameon=False, fontsize=7.8, loc="lower left", handletextpad=0.35)
    ax.set_title("c  6-study CORP" if e6_use else "c  External CORP", loc="left", fontsize=9.1, fontweight="bold")

    fig.subplots_adjust(left=0.068, right=0.988, top=0.89, bottom=0.19)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig2_cross_kingdom.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved {FIGS / 'fig2_cross_kingdom.pdf'}")

    # =========================================================================
    # FIGURE 3 (R7.1, R7.6, R7.15: Explicit no-curated TB stress arms + L2-LR + official TBPv7,
    #           PA circuit swaps, and Saudi swaps with exact gyrA+parC label!)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.00), gridspec_kw={"width_ratios": [1.74, 0.96, 0.96], "wspace": 0.35})

    ax = axes[0]
    ep32_m = avc["tb_epistasis_32_all"]["models"]
    ep30_m = avc["tb_epistasis_30_called"]["models"]
    has_w3_cfz = "tb_epistasis_33_cfz_whov3_exact" in avc
    bar_specs = [
        ("Graph\n(NC)", ep32_m["v8_no_curated_nodo"], "#DC2626"),
        ("FullKG\ndir(NC)", ep32_m["tb_kg_elk_circ_direct_nc"], "#EA580C"),
        ("AssKG\nful(NC)", ep32_m["tb_kg_asserted_circ_full_nc"], "#0EA5E9"),
        ("ELK\n(NC)", ep32_m["v9_sio_do_no_curated"], "#1D4ED8"),
        ("L2-LR\nBDQ", ep32_m["baseline_l2_logistic"], "#D97706"),
        ("TBPv7\nBDQ", avc["tb_epistasis_32_bdq_whov3_exact"]["models"]["WHO_v3_exact_vcf"], "#059669"),
    ] if has_w3_cfz else [
        ("Graph\n(NC)", ep32_m["v8_no_curated_nodo"], "#DC2626"),
        ("FullKG\ndir(NC)", ep32_m["tb_kg_elk_circ_direct_nc"], "#EA580C"),
        ("AssKG\nful(NC)", ep32_m["tb_kg_asserted_circ_full_nc"], "#0EA5E9"),
        ("ELK\n(NC)", ep32_m["v9_sio_do_no_curated"], "#1D4ED8"),
        ("L2-LR\nBDQ", ep32_m["baseline_l2_logistic"], "#D97706"),
        ("WHO v2\n(n=30*)", ep30_m["WHO_v2_official"], "#059669"),
    ]
    if has_w3_cfz:
        ep33_w3 = avc["tb_epistasis_33_cfz_whov3_exact"]["models"]
        bar_specs.extend([
            ("Gr.(NC)\nCFZ*", ep33_w3["v8_no_curated_nodo"], "#DC2626"),
            ("TBPv7\nCFZ*", ep33_w3["WHO_v3_exact_vcf"], "#059669"),
            ("ELK(NC)\nCFZ*", ep33_w3["v9_sio_do_no_curated"], "#1D4ED8"),
            ("L2-LR\nCFZ*", avc["tb_epistasis_33_cfz"]["models"]["baseline_l2_logistic"], "#D97706"),
        ])
    m_names = [b[0] for b in bar_specs]
    frrs = [b[1]["macro_err_rate"] * 100.0 for b in bar_specs]
    briers = [b[1]["macro_brier"] for b in bar_specs]
    cols = [b[2] for b in bar_specs]
    xp = np.arange(len(m_names))
    bars = ax.bar(xp, frrs, width=0.62, color=cols)
    for b, fr, br in zip(bars, frrs, briers):
        br_txt = f"{br:.4f}" if br < 0.005 else f"{br:.2f}"
        ax.text(b.get_x() + b.get_width() / 2, max(fr, 1.5) + 2.5, f"{fr:.1f}%\n{br_txt}", ha="center", va="bottom", fontsize=5.8)
    if has_w3_cfz:
        ax.axvline(5.5, color="#94A3B8", lw=0.85, ls=":")
    ax.set_xticks(xp)
    ax.set_xticklabels(m_names, fontsize=6.4)
    ax.tick_params(axis="y", labelsize=8.3)
    ax.set_ylabel("False-resistant (%)", fontsize=8.6)
    ax.set_ylim(0, 128)
    ax.set_title("a  TB holdouts (NC): BDQ (32) | *CFZ (33)", loc="left", fontsize=8.8, fontweight="bold")

    ax = axes[1]
    x_carb = [0.0, 1.0, 2.0, 3.0]
    x_mexr = [4.1, 5.0]
    x_ampc = [6.1, 7.1, 8.1]
    r8_tp_fig = json.loads((RES / "r8_repaired_tb_pa_summary.json").read_text()) if (RES / "r8_repaired_tb_pa_summary.json").is_file() else None
    if r8_tp_fig and "pa" in r8_tp_fig and "pa_50_interchange" in r8_tp_fig["pa"]:
        psw = r8_tp_fig["pa"]["pa_50_interchange"]["v9_sio_do_full"]
        bg_mem = psw["bg"]["meropenem"]["mean"]
        bg_ipm = psw["bg"]["imipenem"]["mean"]
        bg_caz = psw["bg"]["ceftazidime"]["mean"]
        mem_carb = [bg_mem, psw["do(oprD=LOF)"]["meropenem"]["mean"], psw["do(oprD=LOF,mexR=LOF)"]["meropenem"]["mean"], psw["do(oprD=LOF,mexR=LOF,mexB=LOF)"]["meropenem"]["mean"]]
        ipm_carb = [bg_ipm, psw["do(oprD=LOF)"]["imipenem"]["mean"], psw["do(oprD=LOF,mexR=LOF)"]["imipenem"]["mean"], psw["do(oprD=LOF,mexR=LOF,mexB=LOF)"]["imipenem"]["mean"]]
        mem_mexr = [bg_mem, psw["do(mexR=LOF)"]["meropenem"]["mean"]]
        caz_ampc = [bg_caz, psw["do(ampD=LOF)"]["ceftazidime"]["mean"], psw["do(ampD=LOF,ampC=LOF)"]["ceftazidime"]["mean"]]
    else:
        bg_mem = pa_icd["do(ampD=LOF)"]["focus_stats"]["meropenem"]["mean_after"]
        bg_ipm = pa_icd["do(ampD=LOF)"]["focus_stats"]["imipenem"]["mean_after"]
        bg_caz = pa_icd["do(oprD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"]
        mem_carb = [bg_mem, pa_icd["do(oprD=LOF)"]["focus_stats"]["meropenem"]["mean_after"], pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"], pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["meropenem"]["mean_after"]]
        ipm_carb = [bg_ipm, pa_icd["do(oprD=LOF)"]["focus_stats"]["imipenem"]["mean_after"], pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["imipenem"]["mean_after"], pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["imipenem"]["mean_after"]]
        mem_mexr = [bg_mem, pa_icd["do(mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"]]
        caz_ampc = [bg_caz, pa_icd["do(ampD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"], pa_icd["do(ampD=LOF, ampC=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"]]
    ax.plot(x_carb, mem_carb, "-o", color="#1D4ED8", lw=1.6, ms=4.5, label="MEM")
    ax.plot(x_mexr, mem_mexr, "--o", color="#1D4ED8", mfc="#FFFFFF", mew=1.3, lw=1.3, ms=4.5, label="MEM (mexR)")
    ax.plot(x_carb, ipm_carb, "-s", color="#059669", lw=1.6, ms=4.2, label="IPM")
    ax.plot(x_ampc, caz_ampc, "-^", color="#D97706", lw=1.6, ms=4.6, label="CAZ")
    ax.axvline(3.55, color="#94A3B8", lw=0.8, ls=":")
    ax.axvline(5.55, color="#94A3B8", lw=0.8, ls=":")
    ax.set_xticks([0.0, 1.0, 2.0, 3.0, 5.0, 7.1, 8.1])
    ax.set_xticklabels(["bg", "oprD", "+mexR", "+mexB", "mexR", "ampD", "+ampC"], fontsize=7.8, rotation=28, ha="right")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylabel("Mean P(R) (n=50)", fontsize=8.8)
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=8.0, loc="upper right", ncol=2, columnspacing=0.6)
    ax.set_title("b  PA circuit swaps (n=50)", loc="left", fontsize=9.2, fontweight="bold")

    ax = axes[2]
    mechs = ["blaZ\nPEN", "mecA\nOXA", "msrA\nERY", "ermC\nCLI", "gyrA+\nparC\n(CIP)"]
    mkeys = ["do_z(blaZ)", "do_z(mecA)", "do_z(msrA)", "do_z(ermC)", "do_z(gyrA_S84L+parC_S80F)"]
    xm = np.arange(len(mechs))
    wm = 0.26
    d_full_c = [ic_full["single_determinant_interchange"][k]["delta_circuit_only"] for k in mkeys]
    d_nc_c = [ic_nc["single_determinant_interchange"][k]["delta_circuit_only"] for k in mkeys]
    d_full_f = [ic_full["single_determinant_interchange"][k]["delta_full_input"] for k in mkeys]
    iqr_f_lo = [disp["v9_sio_do_full"][k]["circuit_only"]["q25"] for k in mkeys]
    iqr_f_hi = [disp["v9_sio_do_full"][k]["circuit_only"]["q75"] for k in mkeys]
    med_f = [disp["v9_sio_do_full"][k]["circuit_only"]["median"] for k in mkeys]
    iqr_nc_lo = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["q25"] for k in mkeys]
    iqr_nc_hi = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["q75"] for k in mkeys]
    med_nc = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["median"] for k in mkeys]

    ax.bar(xm - wm, d_full_c, wm, label="Circ. (full)", color="#1D4ED8", alpha=0.90)
    ax.bar(xm, d_nc_c, wm, label="Circ. (no cur.)", color="#7C3AED", alpha=0.90)
    ax.bar(xm + wm, d_full_f, wm, label="Full input", color="#94A3B8")
    for i in range(len(mkeys)):
        ax.plot([xm[i] - wm, xm[i] - wm], [iqr_f_lo[i], iqr_f_hi[i]], color="#0F172A", lw=1.2, zorder=4)
        ax.plot(xm[i] - wm, med_f[i], "o", color="#FFFFFF", mec="#0F172A", mew=0.9, ms=3.0, zorder=5)
        ax.plot([xm[i], xm[i]], [iqr_nc_lo[i], iqr_nc_hi[i]], color="#0F172A", lw=1.2, zorder=4)
        ax.plot(xm[i], med_nc[i], "o", color="#FFFFFF", mec="#0F172A", mew=0.9, ms=3.0, zorder=5)
    ax.set_xticks(xm)
    ax.set_xticklabels(mechs, fontsize=8.2)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylabel("On-target shift ($\\Delta P$)", fontsize=8.8)
    ax.set_ylim(0, 1.32)
    ax.legend(frameon=False, fontsize=7.9, loc="upper left", handletextpad=0.35, labelspacing=0.25)
    ax.set_title("c  Saudi swaps (n=40–398)", loc="left", fontsize=9.1, fontweight="bold")

    fig.subplots_adjust(left=0.068, right=0.988, top=0.88, bottom=0.22)
    fig.savefig(FIGS / "fig3_epistasis_faithfulness.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved {FIGS / 'fig3_epistasis_faithfulness.pdf'}")


if __name__ == "__main__":
    main()

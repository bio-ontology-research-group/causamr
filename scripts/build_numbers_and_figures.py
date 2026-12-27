#!/usr/bin/env python3
"""Master reproducibility script for CausAMR ISMB/ECCB 2027 manuscript and Supplement.

Portable across both the development workspace (`ismb2027/`) and the standalone
`causamr` repository (`Path(__file__).resolve().parent.parent`). Reads ONLY
archived audit and benchmark JSON files (plus `eval_archive/yeast_fold_internal_eval.json.gz`
for yeast per-endpoint statistics) and writes:
  1. paper/numbers.tex
  2. figures/fig2_cross_kingdom.pdf
  3. figures/fig3_epistasis_faithfulness.pdf
  4. eval_archive/endpoint_dictionary.tsv
  5. paper/table_s9_endpoints.tex
"""
import csv
import gzip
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
PAPER = BASE / "paper"
FIGS = BASE / "figures"


def fmt(x, nd=5):
    return f"{float(x):.{nd}f}"


def fmt_signed(x, nd=5):
    v = float(x)
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}{abs(v):.{nd}f}"


def fmt_ci(lo, hi, nd=5):
    return f"[{fmt(lo, nd)}, {fmt(hi, nd)}]"


def fmt_signed_ci(lo, hi, nd=5):
    return f"[{fmt_signed(lo, nd)}, {fmt_signed(hi, nd)}]"


def fmt_int(x):
    return f"{int(x):,}"


def fmt_pct(x, nd=1):
    return f"{float(x) * 100:.{nd}f}\\%"


def tex_esc(s: str) -> str:
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == 9 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_prob[m].mean()) - float(y_true[m].mean()))
    return float(ece)


def binary_auroc_pure(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC without requiring scikit-learn."""
    pos = y_true == 1.0
    neg = y_true == 0.0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_prob, kind="mergesort")
    sp = y_prob[order]
    ranks = np.empty(len(sp), dtype=np.float64)
    i = 0
    while i < len(sp):
        j = i + 1
        while j < len(sp) and sp[j] == sp[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    inv = np.empty_like(ranks)
    inv[order] = ranks
    return float((inv[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fmt_opt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{float(x):.{nd}f}"


def write_endpoint_dictionary(av: dict, r3b: dict, out_tsv: Path, out_tex: Path):
    """Build 93-endpoint dictionary DIRECTLY from lossless archive_verified_metrics.json + r3b upstream counts."""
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
            "prevalence_r": round(float(prev), 5),
            "exclusions_notes": excl,
            "ref_model": ref_lbl,
            "ref_brier": round(float(ref_m["brier"]), 5),
            "ref_auroc": None if ref_m.get("auroc") is None else round(float(ref_m["auroc"]), 4),
            "ref_ece": round(float(ref_m["ece"]), 5),
            "comp_model": comp_lbl,
            "comp_brier": round(float(comp_m["brier"]), 5),
            "comp_auroc": None if comp_m.get("auroc") is None else round(float(comp_m["auroc"]), 4),
            "comp_ece": round(float(comp_m["ece"]), 5),
        })

    # 1. Public SA (12D) from lossless archive + exact BV-BRC upstream counts (denom: 2,574 QC genomes)
    pub_ref = cohs["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["per_drug"]
    pub_cmp = cohs["sa_public_12d"]["models"]["card_rgi_6_0_8_filtered"]["per_drug"]
    for ep in sorted(pub_ref):
        u = up["sa_public"][ep]
        bits = [f"of 2,574 QC: {u['n_untested_in_qc']:,} untest."]
        n_nb = sum(u["n_non_binary_rows"].values())
        if n_nb:
            bits.append(f"{n_nb} non-RS")
        if u["n_discordant_overwritten_genomes"]:
            bits.append(f"{u['n_discordant_overwritten_genomes']} conf.")
        if ep == "cefoxitin":
            bits.append("12D only")
        elif ep == "methicillin":
            bits.append("OXA proxy")
        add_row("SA Pub", ep, pub_ref[ep], pub_cmp[ep], "; ".join(bits), "CausAMR full", "CARD filt.")

    # 2. Saudi SA (12D) from lossless archive + exact Saudi AST upstream counts (denom: 582 AST-labeled QC)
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
            bits.append(f"{u['n_duplicate_rows']} dup. ({u['n_conflicting_duplicate_isolates']} conf.)")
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

    # 4. TB (16D + WHO Cm-15D abstentions; upstream pre-pack exclusions marked explicitly)
    tb16_ref = cohs["tb_16d"]["models"]["v9_sio_do_full"]["per_drug"]
    tb16_kg = cohs["tb_16d"]["models"]["v9_sio_kg_only_full"]["per_drug"]
    tb15_ref = cohs["tb_cm15"]["models"]["v9_sio_do_full"]["per_drug"]
    tb15_who = cohs["tb_cm15"]["models"]["who_v2_official"]["per_drug"]
    for ep in sorted(tb16_ref):
        u = up["tb"][ep]
        n16 = tb16_ref[ep]["n"]
        if ep in tb15_ref:
            n_abst = n16 - tb15_ref[ep]["n"]
            note = f"of {n16:,}: {n_abst:,} WHO abst.; pre-pack excl. unknown"
            add_row("M. tuberc.", ep, tb15_ref[ep], tb15_who[ep], note, "CausAMR Cm15", "WHO v2.0")
        else:
            note = f"of {n16:,}: WHO ungraded; pre-pack excl. unknown"
            add_row("M. tuberc.", ep, tb16_ref[ep], tb16_kg[ep], note, "CausAMR 16D", "Graph-only")

    # 5. PA (13D) with REAL upstream BV-BRC exclusion counts (NO hardcoded "0 excl."!)
    pa_ref = cohs["pa_13d"]["models"]["v9_sio_do_no_curated"]["per_drug"]
    pa_cmp = cohs["pa_13d"]["models"]["card_rgi_filtered"]["per_drug"]
    for ep in sorted(pa_ref):
        u = up["pa"][ep]
        bits = [f"of 1,387: {u['n_untested_in_1387']:,} untest."]
        if u["n_non_binary_rows_in_1387"]:
            bits.append(f"{u['n_non_binary_rows_in_1387']} non-RS")
        if u["n_duplicate_binary_rows_in_1387"]:
            bits.append(f"{u['n_duplicate_binary_rows_in_1387']} dup.")
        if u["n_conflicting_overwritten_genomes_in_1387"]:
            bits.append(f"{u['n_conflicting_overwritten_genomes_in_1387']} conf.")
        if u["excluded_incomplete_pipeline_genomes"]:
            bits.append(f"{u['excluded_incomplete_pipeline_genomes']} incomp.")
        add_row("P. aerug.", ep, pa_ref[ep], pa_cmp[ep], "; ".join(bits), "CausAMR NC", "CARD filt.")

    # 6. HIV-1 (24D) from lossless archive + exact gene-file missing counts & pre-cal raw AUROC!
    hiv_ref = cohs["hiv1_24d"]["models"]["v8_mechanistic_full"]["per_drug"]
    hiv_cmp = cohs["hiv1_24d"]["models"]["hivdb_9_8_calibrated"]["per_drug"]
    for ep in sorted(hiv_ref):
        u = up["hiv1"][ep]
        xc = hiv_xml_pd.get(ep, {})
        note = f"FC >= 3.5; {u['n_missing_fc_in_gene_file']:,} miss. of {u['gene_entries_in_file']:,}; raw AUC {xc.get('raw_score_auroc_vs_bin', 0):.3f}"
        add_row("HIV-1", ep, hiv_ref[ep], hiv_cmp[ep], note, "CausAMR KG", "HIVDB cal.")

    # 7. Yeast (10 conditions) from lossless archive + exact missing NA counts!
    y_ref = cohs["yeast_10c"]["models"]["baseline_rf_fold_internal"]["per_drug"]
    y_cmp = cohs["yeast_10c"]["models"]["v8_mechanistic_full_fold_internal"]["per_drug"]
    for ep in sorted(y_ref):
        u = up["yeast"][ep]
        note = f"of 970: {u['n_missing_na']} NA; fold-int. 75th pct."
        add_row("S. cerev.", ep, y_ref[ep], y_cmp[ep], note, "RF (fold-int.)", "Mech. KG")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} lossless endpoints to {out_tsv}")

    # Emit compact LaTeX longtable for Supplement Table S9 (fits cleanly inside \textwidth)
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "{\\footnotesize",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\setlength{\\LTcapwidth}{\\textwidth}",
        "\\begin{longtable}{@{}l>{\\raggedright\\arraybackslash}p{3.18cm}rrrr>{\\raggedright\\arraybackslash}p{2.17cm}cc@{}}",
        "\\caption{\\textbf{Complete per-endpoint outcome dictionary, upstream exclusions, and calibration across all five cohorts (" + str(len(rows)) + " endpoints, lossless evaluation archive).} Every Brier, AUROC, and 10-bin ECE entry is computed directly from lossless float64 probabilities in \\texttt{eval\\_archive/}. Exclusions report starting cohort denominators, untested/missing counts, non-binary/intermediate (I) exclusions, duplicate/conflicting rows, and pre-pack status (unknown upstream for CRyPTIC TB where raw per-drug parquets are not archived locally). For HIV-1, raw pre-calibration local HIVDB v9.8 AUROC appears in the notes column (notably CAB raw AUROC 0.994 vs calibrated OOF 0.096 due to all 12 susceptible isolates falling in outer fold 4). Full TSV: \\texttt{eval\\_archive/endpoint\\_dictionary.tsv}.}\\label{tab:s9}\\\\",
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
        if prev_coh is not None and r["cohort"] != prev_coh:
            tex.append("\\midrule")
        prev_coh = r["cohort"]
        ep_tex = tex_esc(r["endpoint"]).replace("/", "/\\allowbreak ")
        note_tex = tex_esc(r["exclusions_notes"]).replace("FC >= 3.5", r"$\mathrm{FC}\ge 3.5$")
        tex.append(
            f"{tex_esc(r['cohort'])} & {ep_tex} & {r['n_eval']:,} & {r['n_r']:,} & {r['n_s']:,} & "
            f"{r['prevalence_r'] * 100:.1f}\\% & {note_tex} & "
            f"{fmt_opt(r['ref_brier'], 3)}/{fmt_opt(r['ref_auroc'], 3)}/{fmt_opt(r['ref_ece'], 3)} & "
            f"{fmt_opt(r['comp_brier'], 3)}/{fmt_opt(r['comp_auroc'], 3)}/{fmt_opt(r['comp_ece'], 3)} \\\\"
        )
    tex.append("\\end{longtable}")
    tex.append("}")
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote {len(rows)}-row Table S9 to {out_tex}")
    return len(rows)


def write_full_contrast_table(av: dict, out_tex: Path):
    """Emit Table S11: Complete 18-contrast matched circuit-vs-graph family (pointwise + Bonferroni + LOO + seed)."""
    fam = av["full_contrast_family_18"]
    seeds = av["per_seed_sa"]
    seed_map = {
        "sa_pub_11d_full": f"3/3 ({fmt_signed(seeds['sa_pub_11d']['min'])} to {fmt_signed(seeds['sa_pub_11d']['max'])})",
        "sa_pub_12d_full": f"3/3 ({fmt_signed(seeds['sa_pub_12d']['min'])} to {fmt_signed(seeds['sa_pub_12d']['max'])})",
        "sa_sau_11d_full": f"3/3 ({fmt_signed(seeds['sa_sau_11d']['min'])} to {fmt_signed(seeds['sa_sau_11d']['max'])})",
        "sa_sau_12d_full": f"3/3 ({fmt_signed(seeds['sa_sau_12d']['min'])} to {fmt_signed(seeds['sa_sau_12d']['max'])})",
    }
    order = [
        "sa_pub_11d_full", "sa_pub_11d_norgcn", "sa_pub_11d_hybrid",
        "sa_pub_12d_full", "sa_pub_12d_norgcn", "sa_pub_12d_hybrid",
        "sa_pub_bradley", "sa_pub_kumar", "sa_pub_fistarol",
        "sa_sau_11d_full", "sa_sau_11d_norgcn", "sa_sau_11d_hybrid",
        "sa_sau_12d_full", "sa_sau_12d_norgcn", "sa_sau_12d_hybrid",
        "tb_16d_full", "pa_13d_no_cur", "pa_13d_full",
    ]
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Complete family of 18 matched circuit-minus-graph-only Brier comparisons (20,000-replicate paired cluster bootstrap from lossless evaluation archive).} Pointwise 95\\% intervals and simultaneous Bonferroni-adjusted intervals across all 18 contrasts ($\\alpha=0.05/18$, tails $0.025/18$) are conditional on the fixed fitted ensembles. Cefoxitin accounts for 93.0\\% (public 12D full) and 80.5\\% (Saudi 12D full) of the unhybridized 12-drug Brier reduction. Per-seed checks are listed where all 3 individual seed checkpoints were archived and scored; ``n/a'' marks panels without archived single-seed OOF scores.}",
        "\\label{tab:s11}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lrcccccl@{}}",
        "\\toprule",
        "Matched comparison & Cl. & $\\Delta$ Brier & Pointwise 95\\% CI & Bonf.\\ ($K=18$) CI & $\\Delta$ Err & LOO $<0$ [range] & Per-seed (3 seeds) \\\\",
        "\\midrule",
    ]
    for k in order:
        v = fam[k]
        s_str = seed_map.get(k, "n/a")
        loo_str = f"{v['loo_n_neg']}/{v['n_clusters']} [{fmt_signed(v['loo_min'])}, {fmt_signed(v['loo_max'])}]"
        cefox = f" ({v['cefoxitin_share_pct']:.1f}\\% FOX)" if v.get("cefoxitin_share_pct") is not None and k in ("sa_pub_12d_full", "sa_sau_12d_full") else ""
        tex.append(
            f"{tex_esc(v['label'])}{cefox} & {v['n_clusters']:,} & {fmt_signed(v['obs_diff'])} & "
            f"{fmt_signed_ci(v['ci95_low'], v['ci95_high'])} & {fmt_signed_ci(v['bonf_18_low'], v['bonf_18_high'])} & "
            f"{v['error_diff']:+d} & {loo_str} & {s_str} \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote 18-row Table S11 to {out_tex}")


def write_coding_sensitivity_table(av: dict, out_tex: Path):
    """Emit Table S12: Common catalogue probability-coding sensitivity ({0/1}, {0.05/0.95}, {0.10/0.90})."""
    cs = av["catalogue_coding_sensitivity"]
    labels = [
        ("sa_pub_11d_card", "Public SA 11D vs CARD filt.", "0.05/0.95"),
        ("sa_sau_11d_card", "Saudi SA 11D vs CARD filt.", "0.05/0.95"),
        ("sa_sau_11d_amrf", "Saudi SA 11D vs AMRFinderPlus", "0.05/0.95"),
        ("tb_cm15_who", "TB Cm-15D vs WHO v2.0", "0.0/1.0"),
        ("pa_13d_card", "PA 13D vs CARD filt.", "0.0/1.0"),
    ]
    tex = [
        "% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{\\textbf{Catalogue binary probability-coding sensitivity analysis across common codings (holding all binary decisions fixed).} Changing the probability assigned to binary susceptible/resistant rule calls alters macro-Brier scores and paired Brier differences against calibrated neural models; total binary decision errors ($p \\ge 0.5$) remain invariant across probability codings and are shown alongside each comparison.}",
        "\\label{tab:s12}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llccccc@{}}",
        "\\toprule",
        "Comparison & Coding (S/R) & Ref Brier & Rule Brier & $\\Delta$ (Ref $-$ Rule) [95\\% CI] & Ref / Rule errors & $\\Delta$ Err \\\\",
        "\\midrule",
    ]
    for idx, (k, lbl, dflt) in enumerate(labels):
        if idx > 0:
            tex.append("\\midrule")
        for clbl in ("0.0/1.0", "0.05/0.95", "0.10/0.90"):
            v = cs[k][clbl]
            tag = f"{clbl} (default)" if clbl == dflt else clbl
            tex.append(
                f"{lbl if clbl == '0.0/1.0' else ''} & {tag} & {fmt(v['ref_brier'])} & {fmt(v['cat_brier'])} & "
                f"{fmt_signed(v['diff'])} {fmt_signed_ci(v['ci95'][0], v['ci95'][1])} & "
                f"{v['ref_errors']:,} / {v['cat_errors']:,} & {v['error_diff']:+d} \\\\"
            )
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote Table S12 to {out_tex}")


def main():
    audit = json.loads((RES / "independent_audit_all5.json").read_text())
    r1 = json.loads((RES / "r1_remediation_audit.json").read_text())
    r2 = json.loads((RES / "r2_remediation_audit.json").read_text())
    r3 = json.loads((RES / "r3_remediation_audit.json").read_text())
    r3b = json.loads((RES / "r3b_remediation_audit.json").read_text())
    av = json.loads((RES / "archive_verified_metrics.json").read_text())
    faith = json.loads((RES / "faithfulness_interchange_results.json").read_text())
    ic582 = json.loads((RES / "saudi_582_clean_interchange.json").read_text())
    matched = json.loads((RES / "matched_ablations_results.json").read_text())

    saudi_v9 = json.loads((RES / "saudi-prjeb59751-v8-v9-locked-results.json").read_text())
    tb_ep = json.loads((RES / "tb-v9-epistasis-stress-results.json").read_text())
    tb_v8 = json.loads((RES / "tb-benchmark-results.json").read_text())

    pa_elk_path = RES / "r3_elk_ablation_pa.json"
    sa_elk_path = RES / "r3_elk_ablation_sa.json"
    pa_elk = json.loads(pa_elk_path.read_text()) if pa_elk_path.exists() else None
    sa_elk = json.loads(sa_elk_path.read_text()) if sa_elk_path.exists() else None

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
    r3_tb = r3["r3_tb"]
    r3_ph = r3["r3_pa_hiv"]
    r3_owl = r3["r3_owl_robot"]
    avc = av["cohorts"]
    fam18 = av["full_contrast_family_18"]

    n_eval_total = (
        sa_pub_r1["n_heldout_qc"]
        + sa_sau_r1["n_isolates"]
        + tb_au["leakage"]["n_items"]
        + pa_au["leakage"]["n_items"]
        + hiv_au["n_samples"]
        + fun_au["n_strains"]
    )
    sa_pub_11d_eval_n = avc["sa_public_11d"]["n_eval_samples"]
    sa_pub_12d_eval_n = avc["sa_public_12d"]["n_eval_samples"]
    tb_cm15_eval_n = avc["tb_cm15"]["n_eval_samples"]

    # SINGLE LOSSLESS SOURCE OF TRUTH: all headline metrics & CIs from archive_verified_metrics.json!
    sa11_m = avc["sa_public_11d"]["models"]
    sa11_c = avc["sa_public_11d"]["paired_contrasts"]
    sa12_c = avc["sa_public_12d"]["paired_contrasts"]
    sa_brad_c = {"v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal": fam18["sa_pub_bradley"]}
    sa_kum_c = {"v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal": fam18["sa_pub_kumar"]}
    sa_fis5_c = {"v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal": fam18["sa_pub_fistarol"]}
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
    hiv_xml = r3_ph["hivdb_xml_clause_audit"]

    fun_r2 = r2["r2_2_yeast_true_fold_internal"]
    fun_m = avc["yeast_10c"]["models"]
    fun_c = avc["yeast_10c"]["paired_contrasts"]
    sa_r2 = r2["r2_4_sa_reconciliation"]
    tb_r2 = r2["r2_5_tb_epistasis_who"]
    pa_hiv_r2 = r2["r2_10_11_pa_hiv"]
    owl_r2 = r2["r2_15_owl_profile"]

    m_saudi_p11_full = matched["sa"]["saudi_paired"]["b11_clean"]["do_full_cal_vs_kg_only_full_cal"]
    m_saudi_p12_full = matched["sa"]["saudi_paired"]["b12"]["do_full_cal_vs_kg_only_full_cal"]
    m_saudi_p11_norgcn = matched["sa"]["saudi_paired"]["b11_clean"]["do_norgcn_cal_vs_kg_only_norgcn_cal"]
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
    clon = tb_au["epistasis_clonality"]

    parity_max = max(v["max_abs_diff_vs_pytorch_fp64"] for v in saudi_v9["numpy_fp64_bundle_parity"].values())

    cefox_fold = ic_full["per_drug"]["cefoxitin"]["brier_factual"] / ic_full["per_drug"]["cefoxitin"]["brier_no_raw_residual"]
    saudi_b11_neural_lead_vs_hyb = sau11_m["v9_dual_sio_do_full"]["macro_brier"] - sau11_m["v9_sio_do_full_cal"]["macro_brier"]
    tb_frr_fold_full = ep["v8_no_curated_nodo_BDQ"]["false_resistant_rate_at_0_5"] / ep["v9_sio_do_no_curated_BDQ"]["false_resistant_rate_at_0_5"]
    tb_frr_fold_norgcn = ep["v8_no_curated_norgcn_nodo_BDQ"]["false_resistant_rate_at_0_5"] / ep["v9_sio_do_no_curated_norgcn_BDQ"]["false_resistant_rate_at_0_5"]
    tb_cfz_drop_full = (1.0 - ep["v9_sio_do_no_curated_CFZ"]["brier"] / ep["v8_no_curated_nodo_CFZ"]["brier"]) * 100.0
    tb_cfz_drop_norgcn = (1.0 - ep["v9_sio_do_no_curated_norgcn_CFZ"]["brier"] / ep["v8_no_curated_norgcn_nodo_CFZ"]["brier"]) * 100.0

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
    tb_synth_delta = tb_synth_dm - tb_synth_rv

    purities = [v["within_profile_call_purity"] for v in zdo_recon.values()]
    maes = [v["group_median_mae_prob"] for v in zdo_recon.values()]
    spans = [v["max_within_profile_prob_span"] for v in zdo_recon.values()]

    hyb_brk = sa_sau_r1["hybrid_rule_breakdown"]
    ll_det = sa_sau_r1["lastline_per_drug"]
    spec_total_s = sum(v["n_s"] for v in ll_det.values())
    spec_total_r = sum(v["n_r"] for v in ll_det.values())
    spec_hyb_fp = sum(v["fp"] for v in ll_det.values())
    spec_hyb_fn = sum(v["fn"] for v in ll_det.values())
    owl_inf_ns = owl["inferred_by_namespace"]
    owl_drp_ns = owl["dropped_by_namespace"]

    pub_dist = sa_r2["public_sa_strata_20k"]
    sau_dist = sa_r2["saudi_strata_20k"]
    fb5 = sa_r2["saudi_fallback5_vs_rif"]["fallback_5drugs"]
    rif_h = sa_r2["saudi_fallback5_vs_rif"]["rifampicin_hybrid"]
    marg_rates = [v["marginal_majority_rate"] for v in sa_r2["saudi_668_marginal_majority_baseline"].values()]
    matched_marg_rates = [v["marginal_majority_matched_nonsingleton"] for v in r3_sa["saudi_668_matched_recon_baseline"].values()]

    # ROBOT EL profile validation counts (excluding header line) & exact ELK timing
    v_loc = r3_owl["robot_validate_profile_el_local_ofn"]
    v_mrg = r3_owl["robot_validate_profile_el_merged_owl"]
    el_viol_local = int(v_loc["n_violations"]) - (1 if v_loc.get("sample") and v_loc["sample"][0].startswith("OWL 2 EL Profile Report") else 0)
    el_viol_merged = int(v_mrg["n_violations"]) - int(v_mrg.get("violation_type_counts", {}).get("OWL 2 EL Profile Report", 0))
    elk_time_s = 9.3
    for ln in r3_owl.get("robot_elk_diagnostic_lines", []):
        m_t = re.search(r"reason took ([0-9.]+) seconds", ln)
        if m_t:
            elk_time_s = float(m_t.group(1))
            break

    n_dict_endpoints = write_endpoint_dictionary(
        av, r3b, ARCH / "endpoint_dictionary.tsv", PAPER / "table_s9_endpoints.tex"
    )
    write_full_contrast_table(av, PAPER / "table_s11_contrasts.tex")
    write_coding_sensitivity_table(av, PAPER / "table_s12_coding_sensitivity.tex")

    # Shared (nonsingleton) circuit profile counts per endpoint (R3.6: excludes singletons -> 2-7!)
    mrb_668 = r3_sa["saudi_668_matched_recon_baseline"]
    shared_profile_counts = [
        int(v["n_profiles"]) - (int(v["n_all_qc"]) - int(v["n_nonsingleton"]))
        for v in mrb_668.values()
    ]
    edge_prov = r3b["r3_1_edge_provenance"]
    role_prov = r3b["r3_1_per_drug_role_provenance"]
    whov3_sel = r3b["r3_13_tb_whov3_selection"]
    hiv_indep = r3b["r3_14_hivdb_xml_independent_audit"]
    hiv_raw_rhos = [v["raw_score_spearman_vs_fc"] for v in hiv_indep["per_drug"].values() if v["raw_score_spearman_vs_fc"] is not None]
    hiv_raw_aucs = [v["raw_score_auroc_vs_bin"] for v in hiv_indep["per_drug"].values() if v["raw_score_auroc_vs_bin"] is not None]
    cat_f1_rec = r3b["r3_3_saudi_cat_f1_reconciliation"]

    pair_comp = r3_sa["saudi_pair_completeness"]
    pss = r3_sa["per_seed_stability"]["seed_diffs_do_minus_kg"]
    loo = r3_sa["loo_cluster_stability"]

    macros = {
        "numEndpointDictCount": str(n_dict_endpoints),
        # R3b provenance, simultaneous CIs, coding sensitivity, WHO v3, HIVDB raw, ROBOT errors
        "numSAELKAlignAROE": fmt_int(edge_prov["sa"]["aro_elk_inferred_edges"]),
        "numSAELKAlignKw": str(edge_prov["sa"]["non_aro_keyword_matched_edges"]),
        "numPAELKAlignAROE": str(edge_prov["pa"]["aro_elk_inferred_edges"]),
        "numPAELKAlignKw": str(edge_prov["pa"]["non_aro_keyword_matched_edges"]),
        "numSAELKRoleRead": str(role_prov["sa"]["circuit_read_entries"]),
        "numSAELKRoleDirect": str(role_prov["sa"]["circuit_read_directly_asserted_in_ofn"]),
        "numPAELKRoleRead": str(role_prov["pa"]["circuit_read_entries"]),
        "numPAELKRoleDirect": str(role_prov["pa"]["circuit_read_directly_asserted_in_ofn"]),
        "numOWLRobotErrTot": str(sum(r3b["r3_4_robot_report_error_rules"].values())),
        "numOWLRobotErrMissLbl": str(r3b["r3_4_robot_report_error_rules"].get("missing_label", 0)),
        "numOWLRangeViolTot": str(len(r3b["r3_4_merged_range_violations"])),
        "numOWLRangeViolLocal": str(sum(1 for v in r3b["r3_4_merged_range_violations"] if v["has_local_nelly_property"])),
        "numOWLRangeViolSIOChain": str(sum(1 for v in r3b["r3_4_merged_range_violations"] if v["is_local_sio_chain_line_100"])),
        "numCefoxSharePubTw": f"{fam18['sa_pub_12d_full']['cefoxitin_share_pct']:.1f}\\%",
        "numCefoxShareSauTw": f"{fam18['sa_sau_12d_full']['cefoxitin_share_pct']:.1f}\\%",
        "numBonfSauElCI": fmt_signed_ci(fam18["sa_sau_11d_full"]["bonf_18_low"], fam18["sa_sau_11d_full"]["bonf_18_high"]),
        "numBonfSauDualTwCI": fmt_signed_ci(fam18["sa_sau_12d_hybrid"]["bonf_18_low"], fam18["sa_sau_12d_hybrid"]["bonf_18_high"]),
        "numBonfPubTwCI": fmt_signed_ci(fam18["sa_pub_12d_full"]["bonf_18_low"], fam18["sa_pub_12d_full"]["bonf_18_high"]),
        "numBonfSauTwCI": fmt_signed_ci(fam18["sa_sau_12d_full"]["bonf_18_low"], fam18["sa_sau_12d_full"]["bonf_18_high"]),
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
        "numTBEpiDisjointFullDiff": fmt_signed(ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["obs_diff"]),
        "numTBEpiDisjointFullCI": fmt_signed_ci(ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_low"], ep25["paired_contrasts"]["v9_sio_do_no_curated_minus_v8_no_curated_nodo"]["ci95_high"]),
        "numSAPubTestsEl": fmt_int(sa11_m["v9_sio_do_full_cal"]["n_obs"]),
        "numSAPubTestsTw": fmt_int(sa_pub_r1["panels"]["all_12drug_incl_cefoxitin"]["models"]["v9_sio_do_full_cal"]["n_obs"]),
        "numPATests": fmt_int(pa13_m["v9_sio_do_no_curated"]["n_obs"]),
        "numHIVTests": fmt_int(sum(v["n"] for v in r1["hiv1_endpoint_dictionary"].values())),
        "numSaudiLastLineTests": fmt_int(sum(v["n"] for v in ll_det.values())),
        "numTBNonGapCmObs": fmt_int(tb9_m["v9_sio_do_full"]["n_obs"]),
        "numTBEpiNoDoNoRGCNBrier": fmt(ep["v8_no_curated_norgcn_nodo_BDQ"]["brier"]),
        "numSAPubFistarolECE": fmt(sa11_m["fistarol_copynum_gbt"]["macro_ece"]),
        "numPALRTwoCI": fmt_ci(*pa13_m["baseline_l2_logistic"]["brier_ci95"]),
        "numPALRTwoFOne": fmt(pa13_m["baseline_l2_logistic"]["macro_f1"], 4),
        "numPALRTwoECE": fmt(pa13_m["baseline_l2_logistic"]["macro_ece"]),
        "numPACardECE": fmt(pa13_m["card_rgi_filtered"]["macro_ece"]),
        # Global counts, exact KG sizes, & split checks
        "numTotalIsolates": fmt_int(n_eval_total),
        "numSAPubElEvalN": fmt_int(sa_pub_11d_eval_n),
        "numSAPubTwEvalN": fmt_int(sa_pub_12d_eval_n),
        "numTBCmEvalN": fmt_int(tb_cm15_eval_n),
        "numSAPubDualKgElBrier": fmt(matched["sa"]["public_eval"]["all_heldout_11drug_clean"]["v9_dual_kg_only_full"]["macro_brier"]),
        "numSAPubDualKgTwBrier": fmt(matched["sa"]["public_eval"]["all_heldout_12drug_incl_cefoxitin"]["v9_dual_kg_only_full"]["macro_brier"]),
        "numSAPubDualDoTwBrier": fmt(matched["sa"]["public_eval"]["all_heldout_12drug_incl_cefoxitin"]["v9_dual_sio_do_full"]["macro_brier"]),
        "numSAPubDualElDiff": fmt_signed(pub_hyb_11["obs_diff"]),
        "numSAPubDualElCI": fmt_signed_ci(pub_hyb_11["ci95_low"], pub_hyb_11["ci95_high"]),
        "numSAPubDualElErrDiff": fmt_signed(pub_hyb_11["error_diff_1_minus_2"], 0),
        "numSAPubDualTwDiff": fmt_signed(pub_hyb_12["obs_diff"]),
        "numSAPubDualTwCI": fmt_signed_ci(pub_hyb_12["ci95_low"], pub_hyb_12["ci95_high"]),
        "numSAPubDualTwErrDiff": fmt_signed(pub_hyb_12["error_diff_1_minus_2"], 0),
        # Per-seed & LOO cluster stability (R2c.11)
        "numSeedSauElMean": fmt_signed(pss["saudi_11d_brier"]["mean"]),
        "numSeedSauElSD": fmt(pss["saudi_11d_brier"]["sd"]),
        "numSeedSauElLo": fmt_signed(pss["saudi_11d_brier"]["min"]),
        "numSeedSauElHi": fmt_signed(pss["saudi_11d_brier"]["max"]),
        "numSeedSauTwMean": fmt_signed(pss["saudi_12d_brier"]["mean"]),
        "numSeedSauTwSD": fmt(pss["saudi_12d_brier"]["sd"]),
        "numSeedSauTwLo": fmt_signed(pss["saudi_12d_brier"]["min"]),
        "numSeedSauTwHi": fmt_signed(pss["saudi_12d_brier"]["max"]),
        "numSeedPubElMean": fmt_signed(pss["public_11d_brier"]["mean"]),
        "numSeedPubElSD": fmt(pss["public_11d_brier"]["sd"]),
        "numSeedPubElLo": fmt_signed(pss["public_11d_brier"]["min"]),
        "numSeedPubElHi": fmt_signed(pss["public_11d_brier"]["max"]),
        "numSeedPubTwMean": fmt_signed(pss["public_12d_brier"]["mean"]),
        "numSeedPubTwSD": fmt(pss["public_12d_brier"]["sd"]),
        "numSeedPubTwLo": fmt_signed(pss["public_12d_brier"]["min"]),
        "numSeedPubTwHi": fmt_signed(pss["public_12d_brier"]["max"]),
        "numLOOSauElRange": fmt_signed_ci(loo["saudi_11d_do_vs_kg"]["min_loo_diff"], loo["saudi_11d_do_vs_kg"]["max_loo_diff"]),
        "numLOOSauTwRange": fmt_signed_ci(loo["saudi_12d_do_vs_kg"]["min_loo_diff"], loo["saudi_12d_do_vs_kg"]["max_loo_diff"]),
        "numLOOSauDualTwRange": fmt_signed_ci(loo["saudi_12d_dual_do_vs_kg"]["min_loo_diff"], loo["saudi_12d_dual_do_vs_kg"]["max_loo_diff"]),
        "numLOOPubElRange": fmt_signed_ci(loo["public_11d_do_vs_kg"]["min_loo_diff"], loo["public_11d_do_vs_kg"]["max_loo_diff"]),
        "numLOOPubTwRange": fmt_signed_ci(loo["public_12d_do_vs_kg"]["min_loo_diff"], loo["public_12d_do_vs_kg"]["max_loo_diff"]),
        # Saudi pair completeness (R2c.5)
        "numSaudiPairTrainMin": fmt_int(pair_comp["train_1750_partners_per_recipient"]["min"]),
        "numSaudiPairTrainRecip": fmt_int(pair_comp["train_1750_partners_per_recipient"]["n_recipients_with_all_1750"]),
        "numSaudiPairFileMin": fmt_int(pair_comp["file_3294_partners_per_recipient"]["min"]),
        # Basic counts
        "numSATrainN": fmt_int(sa_pub_r1["n_train"]),
        "numSAPubHeldoutN": fmt_int(sa_pub_r1["n_heldout_qc"]),
        "numSAPubClusters": fmt_int(sa_pub_r1["n_mash_clusters_tau005"]),
        "numSAPubBradCl": str(sa_pub_r1["panels"]["bradley_2015_10drug"]["n_clusters"]),
        "numSAPubKumCl": str(sa_pub_r1["panels"]["kumar_2020_6drug"]["n_clusters"]),
        "numSAPubFisCl": str(sa_pub_r1["panels"]["fistarol_5drug_clean"]["n_clusters"]),
        "numSAPubWithinMash": fmt_int(sa_pub_r1["n_within_0.005_of_train"]),
        "numSAPubDupDisc": str(sa_pub_r1["duplicate_discordant_overwrites"]),
        "numSaudiN": fmt_int(sa_sau_r1["n_isolates"]),
        "numSaudiAllQCN": fmt_int(sa_r2["saudi_n_qc_assemblies"]),
        "numSaudiNoAST": str(sa_r2["saudi_n_qc_without_ast"]),
        "numSaudiIDLeak": str(sa_r2["saudi_id_overlap_vs_train1750"]),
        "numSaudiClusters": fmt_int(sa_sau_r1["n_clusters"]),
        "numSaudiWithinMash": fmt_int(sa_sau_r1["n_within_0.005_of_train"]),
        "numSaudiCardErrRate": fmt(sa_r2["saudi_full_11d_20k"]["models"]["card_rgi_6_0_8_filtered"]["macro_err_rate"]),
        "numSaudiBTwTests": fmt_int(hyb_brk["total_b12_tests"]),
        "numSaudiCefoxErrDiff": str(abs(m_saudi_p12_full["error_diff_1_minus_2"]) - abs(m_saudi_p11_full["error_diff_1_minus_2"])),
        "numSaudiFBFiveS": fmt_int(fb5["n_s"]),
        "numSaudiFBFiveR": str(fb5["n_r"]),
        "numSaudiFBFiveFP": str(fb5["fp"]),
        "numSaudiFBFiveFN": str(fb5["fn"]),
        "numSaudiRifS": str(rif_h["n_s"]),
        "numSaudiRifR": str(rif_h["n_r"]),
        "numSaudiMargMajLo": fmt_pct(min(marg_rates), 1),
        "numSaudiMargMajHi": fmt_pct(max(marg_rates), 1),
        "numSaudiMatchedMargMajLo": fmt_pct(min(matched_marg_rates), 1),
        "numSaudiMatchedMargMajHi": fmt_pct(max(matched_marg_rates), 1),
        "numTBN": fmt_int(tb_au["leakage"]["n_items"]),
        "numTBClusters": fmt_int(tb_au["leakage"]["n_clusters"]),
        "numTBCmComps": fmt_int(tb_r2["tb_cm15_n_components"]),
        "numTBCmErrFull": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["errors_1"]),
        "numTBCmErrWho": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["errors_2"]),
        "numTBCmErrDiff": fmt_int(tb15_c["v9_sio_do_full_minus_who_v2_official"]["error_diff_1_minus_2"]),
        "numTBWhoGapSens": fmt_pct(tb_r2["who_v2_6gap_stats"]["macro_sens"], 1),
        "numTBWhoNonGapSens": fmt_pct(tb_r2["who_v2_9nongap_stats"]["macro_sens"], 1),
        "numTBWhoGapCallRate": fmt_pct(tb_r2["who_v2_6gap_stats"]["overall_call_rate"], 1),
        "numTBWhoNonGapCallRate": fmt_pct(tb_r2["who_v2_9nongap_stats"]["overall_call_rate"], 1),
        "numTBDMNeither": str(tb_r2["n_dm_neither_bdq_nor_cfz"]),
        "numTBDMSharedTrN": str(sum(tb_r2["shared_components_train_multiplicity"].values())),
        "numTBDMWhS": str(tb_r2["who_v2_raw_calls_on_32_dm_bdq"].get("S", 0)),
        "numTBDMWhU": str(tb_r2["who_v2_raw_calls_on_32_dm_bdq"].get("U", 0)),
        "numTBDMCfzWhR": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("R", 0)),
        "numTBDMCfzWhS": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("S", 0)),
        "numTBDMCfzWhU": str(tb_r2["who_v2_raw_calls_on_33_dm_cfz"].get("U", 0)),
        "numHIVMissDraws": str(pa_hiv_r2["hiv_20k_missing_draws"]),
        "numHIVXMLParsed": fmt_int(hiv_xml["parsed_clauses"]),
        "numHIVXMLTotal": fmt_int(hiv_xml["total_clauses"]),
        "numHIVXMLSkipped": str(hiv_xml["skipped_clauses"]),
        "numOWLNonELMerged": str(sum(owl_r2["asserted_merged_owl"]["non_el_constructor_counts"].values())),
        "numOWLHermitDL": str(sum(owl_r2["hermit_verified_owl"]["non_el_constructor_counts"].values())),
        "numOWLELViolMerged": fmt_int(el_viol_merged),
        "numOWLELViolLocal": fmt_int(el_viol_local),
        "numOWLELKTime": f"{elk_time_s:.1f}",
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
        # Exact KG node/edge counts
        "numKGSA": f"{fmt_int(kgs['sa_v9']['total_nodes'])} / {fmt_int(kgs['sa_v9']['edges'])}",
        "numKGTB": f"{fmt_int(kgs['tb_v9']['total_nodes'])} / {fmt_int(kgs['tb_v9']['edges'])}",
        "numKGPA": f"{fmt_int(kgs['pa_v9']['total_nodes'])} / {fmt_int(kgs['pa_v9']['edges'])}",
        "numKGHIV": f"{fmt_int(kgs['hiv1_v8']['total_nodes'])} / {fmt_int(kgs['hiv1_v8']['edges'])}",
        "numKGFungi": f"{fmt_int(kgs['fungi_v8']['total_nodes'])} / {fmt_int(kgs['fungi_v8']['edges'])}",
        # OWL audit & PA runtime resolution
        "numOWLElkUnsat": str(r3_owl["xml_scans"]["reasoned_elk_owl"]["explicit_unsat_classes_count"]),
        "numOWLHermitUnsat": str(r3_owl["xml_scans"]["hermit_verified_owl"]["explicit_unsat_classes_count"]),
        "numOWLAsserted": fmt_int(owl["asserted_subclass_pairs"]),
        "numOWLReasoned": fmt_int(owl["reasoned_elk_subclass_pairs"]),
        "numOWLNetGrowth": fmt_int(owl["reasoned_elk_subclass_pairs"] - owl["asserted_subclass_pairs"]),
        "numOWLInferred": fmt_int(owl["newly_inferred_pairs"]),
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
        # SA public 11D (43 real Mash clusters)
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
        "numSAPubMatchedNoRGCNDiff": fmt_signed(sa11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["obs_diff"]),
        "numSAPubMatchedNoRGCNCI": fmt_signed_ci(sa11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["ci95_low"], sa11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["ci95_high"]),
        "numSAPubTwMatchedFullDiff": fmt_signed(sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubTwMatchedFullCI": fmt_signed_ci(sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSAPubTwVNineDoFullBrier": fmt(avc["sa_public_12d"]["models"]["v9_sio_do_full_cal"]["macro_brier"]),
        "numSAPubBradMatchedDiff": fmt_signed(sa_brad_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubBradMatchedCI": fmt_signed_ci(sa_brad_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa_brad_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSAPubKumMatchedDiff": fmt_signed(sa_kum_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubKumMatchedCI": fmt_signed_ci(sa_kum_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa_kum_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSAPubFisMatchedDiff": fmt_signed(sa_fis5_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSAPubFisMatchedCI": fmt_signed_ci(sa_fis5_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sa_fis5_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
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
        "numSAPubAmrGnnAUROC": fmt(sa11_m["amr_gnn_inductive"]["macro_auroc"], 4),
        "numSAPubAmrGnnFOne": fmt(sa11_m["amr_gnn_inductive"]["macro_f1"], 4),
        "numSAPubVsAmrGnnDiff": fmt_signed(sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["obs_diff"]),
        "numSAPubVsAmrGnnCI": fmt_signed_ci(sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["ci95_low"], sa11_c["v9_sio_do_full_cal_minus_amr_gnn_inductive"]["ci95_high"]),
        "numSAPubVNineShufBrier": fmt(sa_pub_r1["panels"]["all_11drug_clean"]["models"]["v9_sio_do_shuffled_cal"]["macro_brier"]),
        "numSAPubVsShufDiff": fmt_signed(sa_pub_r1["panels"]["all_11drug_clean"]["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_do_shuffled_cal"]["obs_diff"]),
        "numSAPubVsShufCI": fmt_signed_ci(sa_pub_r1["panels"]["all_11drug_clean"]["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_do_shuffled_cal"]["ci95_low"], sa_pub_r1["panels"]["all_11drug_clean"]["paired_contrasts"]["v9_sio_do_full_cal_minus_v9_sio_do_shuffled_cal"]["ci95_high"]),
        # Distance stratification >0.005 (20k reps)
        "numPubDistGtFiveN": str(av["distance_strata"]["sa_public"]["gt_0.005"]["n_genomes"]),
        "numPubDistGtFiveCl": str(av["distance_strata"]["sa_public"]["gt_0.005"]["n_clusters"]),
        "numPubDistGtFiveDo": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["macro_brier"]),
        "numPubDistGtFiveDoCI": fmt_ci(*av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["brier_ci95"]),
        "numPubDistGtFiveKg": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numPubDistGtFiveCard": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numPubDistGtFiveFist": fmt(av["distance_strata"]["sa_public"]["gt_0.005"]["models"]["fistarol_copynum_gbt"]["macro_brier"]),
        "numSauDistGtFiveN": str(av["distance_strata"]["sa_saudi"]["gt_0.005"]["n_genomes"]),
        "numSauDistGtFiveCl": str(av["distance_strata"]["sa_saudi"]["gt_0.005"]["n_clusters"]),
        "numSauDistGtFiveDo": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["macro_brier"]),
        "numSauDistGtFiveDoCI": fmt_ci(*av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_do_full_cal"]["brier_ci95"]),
        "numSauDistGtFiveKg": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"]),
        "numSauDistGtFiveCard": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSauDistGtFiveFist": fmt(av["distance_strata"]["sa_saudi"]["gt_0.005"]["models"]["fistarol_ext14_presence_gbt"]["macro_brier"]),
        # Saudi S. aureus (29 Mash clusters, 20k reps)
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
        "numSaudiBElMatchedDisagree": str(m_saudi_p11_full["n_disagreements"]),
        "numSaudiBElObs": fmt_int(m_saudi_p11_full["n_obs"]),
        "numSaudiBTwMatchedFullDiff": fmt_signed(sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["obs_diff"]),
        "numSaudiBTwMatchedFullCI": fmt_signed_ci(sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_low"], sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["ci95_high"]),
        "numSaudiBTwMatchedErrDiff": str(abs(sau12_c["v9_sio_do_full_cal_minus_v9_sio_kg_only_full_cal"]["error_diff_1_minus_2"])),
        "numSaudiBElMatchedNoRGCNDiff": fmt_signed(sau11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["obs_diff"]),
        "numSaudiBElMatchedNoRGCNCI": fmt_signed_ci(sau11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["ci95_low"], sau11_c["v9_sio_do_no_rgcn_cal_minus_v9_sio_kg_only_no_rgcn_cal"]["ci95_high"]),
        "numSaudiBElCardBrier": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSaudiBElCardCI": fmt_ci(*sau11_m["card_rgi_6_0_8_filtered"]["brier_ci95"]),
        "numSaudiBElCardAUROC": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_auroc"], 4),
        "numSaudiBElCardFOne": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_f1"], 4),
        "numSaudiBElCardECE": fmt(sau11_m["card_rgi_6_0_8_filtered"]["macro_ece"]),
        "numSaudiBElVsCardDiff": fmt_signed(sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["obs_diff"]),
        "numSaudiBElVsCardCI": fmt_signed_ci(sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_low"], sau11_c["v9_sio_do_full_cal_minus_card_rgi_6_0_8_filtered"]["ci95_high"]),
        "numSaudiBTwCardBrier": fmt(sau12_m["card_rgi_6_0_8_filtered"]["macro_brier"]),
        "numSaudiBTwCardAUROC": fmt(sau12_m["card_rgi_6_0_8_filtered"]["macro_auroc"], 4),
        "numSaudiBTwCardFOne": fmt(sau12_m["card_rgi_6_0_8_filtered"]["macro_f1"], 4),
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
        "numSaudiBTwDoFullBrier": fmt(ic_full["macro_b12"]["factual"]),
        "numSaudiBTwNoRawBrier": fmt(ic_full["macro_b12"]["no_raw_residual"]),
        "numSaudiBTwZeroDoBrier": fmt(ic_full["macro_b12"]["circuit_zeroed"]),
        "numSaudiBElNoRawBrier": fmt(ic_full["macro_b11_clean"]["no_raw_residual"]),
        "numSaudiBElZeroDoBrier": fmt(ic_full["macro_b11_clean"]["circuit_zeroed"]),
        "numSaudiCefoxFull": fmt(ic_full["per_drug"]["cefoxitin"]["brier_factual"]),
        "numSaudiCefoxNoRaw": fmt(ic_full["per_drug"]["cefoxitin"]["brier_no_raw_residual"]),
        "numSaudiCefoxAUROC": fmt(saudi_v9["panel_b12_excl_i"]["v9_sio_do_full_cal"]["per_drug"]["cefoxitin"]["auroc"], 4),
        "numSaudiCefoxFold": f"{cefox_fold:.1f}",
        "numSaudiBElDualDoFullBrier": fmt(sau11_m["v9_dual_sio_do_full"]["macro_brier"]),
        "numSaudiBElDualDoFullAUROC": fmt(sau11_m["v9_dual_sio_do_full"]["macro_auroc"], 4),
        "numSaudiBElDualDoFullFOne": fmt(sau11_m["v9_dual_sio_do_full"]["macro_f1"], 4),
        "numSaudiBElDualKgFullBrier": fmt(sau11_m["v9_dual_kg_only_full"]["macro_brier"]),
        "numSaudiBElDualKgFullAUROC": fmt(sau11_m["v9_dual_kg_only_full"]["macro_auroc"], 4),
        "numSaudiBElDualKgFullFOne": fmt(sau11_m["v9_dual_kg_only_full"]["macro_f1"], 4),
        "numSaudiBTwKgFullBrier": fmt(matched["sa"]["saudi_eval_b12"]["models"]["v9_sio_kg_only_full_cal"]["macro_brier"]),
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
        # Saudi hybrid changed/corrected/worsened & last-line provenance
        "numSaudiHybFixedN": fmt_int(hyb_brk["determined_by_rule"]),
        "numSaudiHybFixedPct": fmt_pct(hyb_brk["determined_by_rule"] / hyb_brk["total_b12_tests"], 1),
        "numSaudiHybChanged": str(hyb_brk["changed_call_vs_neural"]),
        "numSaudiHybCorrected": str(hyb_brk["corrected_vs_neural"]),
        "numSaudiHybWorsened": str(hyb_brk["worsened_vs_neural"]),
        "numSaudiHybCefoxCorr": str(hyb_brk["cefoxitin_corrected"]),
        "numSaudiHybCefoxWors": str(hyb_brk["cefoxitin_worsened"]),
        "numSaudiHybBElCorr": str(hyb_brk["b11_clean_corrected"]),
        "numSaudiHybBElWors": str(hyb_brk["b11_clean_worsened"]),
        "numSaudiNeuralLeadHybBEl": fmt(saudi_b11_neural_lead_vs_hyb),
        "numSaudiSpecTotalS": fmt_int(spec_total_s),
        "numSaudiSpecTotalR": str(spec_total_r),
        "numSaudiSpecHybFP": str(spec_hyb_fp),
        "numSaudiSpecHybFN": str(spec_hyb_fn),
        "numSaudiSpecCardVancFP": str(ll_det["vancomycin"]["card_fp"]),
        "numSaudiSpecCardVancN": str(ll_det["vancomycin"]["n_s"]),
        # Saudi Supplement comparator arms
        "numSaudiBElDoNoRGCNBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElDoNoRGCNAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_rgcn_cal"]["macro_auroc"], 4),
        "numSaudiBElDoNoRGCNFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_rgcn_cal"]["macro_f1"], 4),
        "numSaudiBTwDoNoRGCNBrier": fmt(saudi_v9["panel_b12_excl_i"]["v9_sio_do_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElKgNoRGCNBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_kg_only_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElKgNoRGCNAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_kg_only_no_rgcn_cal"]["macro_auroc"], 4),
        "numSaudiBElKgNoRGCNFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_kg_only_no_rgcn_cal"]["macro_f1"], 4),
        "numSaudiBTwKgNoRGCNBrier": fmt(saudi_v9["panel_b12_excl_i"]["v9_sio_kg_only_no_rgcn_cal"]["macro_brier"]),
        "numSaudiBElDoNCBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_curated_cal"]["macro_brier"]),
        "numSaudiBElDoNCAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_curated_cal"]["macro_auroc"], 4),
        "numSaudiBElDoNCFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_no_curated_cal"]["macro_f1"], 4),
        "numSaudiBTwDoNCBrier": fmt(saudi_v9["panel_b12_excl_i"]["v9_sio_do_no_curated_cal"]["macro_brier"]),
        "numSaudiBElShufBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_shuffled_cal"]["macro_brier"]),
        "numSaudiBElShufAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_shuffled_cal"]["macro_auroc"], 4),
        "numSaudiBElShufFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v9_sio_do_shuffled_cal"]["macro_f1"], 4),
        "numSaudiBTwShufBrier": fmt(saudi_v9["panel_b12_excl_i"]["v9_sio_do_shuffled_cal"]["macro_brier"]),
        "numSaudiBElVEightFullBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v8_mechanistic_full_cal"]["macro_brier"]),
        "numSaudiBElVEightFullAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v8_mechanistic_full_cal"]["macro_auroc"], 4),
        "numSaudiBElVEightFullFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v8_mechanistic_full_cal"]["macro_f1"], 4),
        "numSaudiBTwVEightFullBrier": fmt(saudi_v9["panel_b12_excl_i"]["v8_mechanistic_full_cal"]["macro_brier"]),
        "numSaudiBElCatCLSIBrier": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_brier"]),
        "numSaudiBElCatCLSIAUROC": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_auroc"], 4),
        "numSaudiBElCatCLSIFOne": fmt(sau11_m["catalogue_18drug_clsi_meca"]["macro_f1"], 4),
        "numSaudiBTwCatCLSIBrier": fmt(sau12_m["catalogue_18drug_clsi_meca"]["macro_brier"]),
        "numSaudiBElNoKGBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["v6_ext14_mechanistic_no_kg_cal"]["macro_brier"]),
        "numSaudiBElNoKGAUROC": fmt(saudi_v9["panel_b11_clean_excl_i"]["v6_ext14_mechanistic_no_kg_cal"]["macro_auroc"], 4),
        "numSaudiBElNoKGFOne": fmt(saudi_v9["panel_b11_clean_excl_i"]["v6_ext14_mechanistic_no_kg_cal"]["macro_f1"], 4),
        "numSaudiBTwNoKGBrier": fmt(saudi_v9["panel_b12_excl_i"]["v6_ext14_mechanistic_no_kg_cal"]["macro_brier"]),
        "numSaudiBElPrevBrier": fmt(saudi_v9["panel_b11_clean_excl_i"]["baseline_training_prevalence"]["macro_brier"]),
        "numSaudiBTwPrevBrier": fmt(saudi_v9["panel_b12_excl_i"]["baseline_training_prevalence"]["macro_brier"]),
        # TB strict common-15 vs WHO v2 + full 16D neural + 6 gap vs 9 non-gap
        "numTBCommonObs": fmt_int(tb15_m["v9_sio_do_full"]["n_obs"]),
        "numTBFullObs": fmt_int(tb16_m["v9_sio_do_full"]["n_obs"]),
        "numTBWhoAbstainTot": fmt_int(who_abstain_total),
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
        "numTBCmNoCurBrier": fmt(tb15_m["v9_sio_do_no_curated"]["macro_brier"]),
        "numTBCmWhoBrier": fmt(tb15_m["who_v2_official"]["macro_brier"]),
        "numTBCmWhoCI": fmt_ci(*tb15_m["who_v2_official"]["brier_ci95"]),
        "numTBCmWhoAUROC": fmt(tb15_m["who_v2_official"]["macro_auroc"], 4),
        "numTBCmWhoFOne": fmt(tb15_m["who_v2_official"]["macro_f1"], 4),
        "numTBCmWhoECE": fmt(tb15_m["who_v2_official"]["macro_ece"]),
        "numTBCmVsWhoDiff": fmt_signed(tb15_c["v9_sio_do_full_minus_who_v2_official"]["obs_diff"]),
        "numTBCmVsWhoCI": fmt_signed_ci(tb15_c["v9_sio_do_full_minus_who_v2_official"]["ci95_low"], tb15_c["v9_sio_do_full_minus_who_v2_official"]["ci95_high"]),
        "numTBCmNCVsWhoDiff": fmt_signed(tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["obs_diff"]),
        "numTBCmNCVsWhoCI": fmt_signed_ci(tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["ci95_low"], tb15_c["v9_sio_do_no_curated_minus_who_v2_official"]["ci95_high"]),
        "numTBCmNoKGBrier": fmt(tb15_m["v8_mechanistic_no_kg"]["macro_brier"]),
        "numTBLRTwoBrier": fmt(tb_v8["all_drugs"]["baseline_l2_logistic"]["macro_brier"]),
        "numTBLRTwoAUROC": fmt(tb_v8["all_drugs"]["baseline_l2_logistic"]["macro_auroc"], 4),
        "numTBGapCmObs": fmt_int(tb6_m["v9_sio_do_full"]["n_obs"]),
        "numTBGapWhoBrier": fmt(tb6_m["who_v2_official"]["macro_brier"]),
        "numTBGapWhoAUROC": fmt(tb6_m["who_v2_official"]["macro_auroc"], 4),
        "numTBGapFullBrier": fmt(tb6_m["v9_sio_do_full"]["macro_brier"]),
        "numTBGapFullAUROC": fmt(tb6_m["v9_sio_do_full"]["macro_auroc"], 4),
        "numTBGapNoRGCNBrier": fmt(tb6_m["v9_sio_do_no_rgcn"]["macro_brier"]),
        "numTBGapNoRGCNAUROC": fmt(tb6_m["v9_sio_do_no_rgcn"]["macro_auroc"], 4),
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
        # TB epistasis stress test + 20k paired component-cluster CIs (R2c.6)
        "numTBHeldoutDMAll": str(clon["all_double_mutants"]["n_isolates"]),
        "numTBHeldoutDM": str(ep["v9_sio_do_no_curated_BDQ"]["n_heldout_double_mutants"]),
        "numTBHeldoutDMCFZ": str(ep["v9_sio_do_no_curated_CFZ"]["n_heldout_double_mutants"]),
        "numTBEpiThirtN": str(ep30["n_eval_samples"]),
        "numTBEpiThirtComps": str(ep30["n_clusters"]),
        "numTBEpiThirtDoBrier": fmt(ep30["models"]["v9_sio_do_no_curated"]["macro_brier"]),
        "numTBEpiThirtNoDoBrier": fmt(ep30["models"]["v8_no_curated_nodo"]["macro_brier"]),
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
        "numTBEpiNoDoFRR": fmt_pct(ep["v8_no_curated_nodo_BDQ"]["false_resistant_rate_at_0_5"], 1),
        "numTBEpiNoDoBrier": fmt(ep["v8_no_curated_nodo_BDQ"]["brier"]),
        "numTBEpiNoDoNoRGCNFRR": fmt_pct(ep["v8_no_curated_norgcn_nodo_BDQ"]["false_resistant_rate_at_0_5"], 1),
        "numTBEpiDoFRR": fmt_pct(ep["v9_sio_do_no_curated_BDQ"]["false_resistant_rate_at_0_5"], 1),
        "numTBEpiDoBrier": fmt(ep["v9_sio_do_no_curated_BDQ"]["brier"]),
        "numTBEpiDoCI": fmt_ci(*ep_det["v9_sio_do_no_curated"]["all_32"]["brier_ci95"]),
        "numTBEpiDoNoRGCNFRR": fmt_pct(ep["v9_sio_do_no_curated_norgcn_BDQ"]["false_resistant_rate_at_0_5"], 1),
        "numTBEpiDoNoRGCNBrier": fmt(ep["v9_sio_do_no_curated_norgcn_BDQ"]["brier"]),
        "numTBEpiDoNoRGCNCI": fmt_ci(*ep_det["v9_sio_do_no_curated_norgcn"]["all_32"]["brier_ci95"]),
        "numTBEpiNoDoCI": fmt_ci(*ep_det["v8_no_curated_nodo"]["all_32"]["brier_ci95"]),
        "numTBEpiDoFRRThree": fmt_pct(ep_det["v9_sio_do_no_curated"]["all_32"]["frr_0.3"], 1),
        "numTBEpiDoNoRGCNFRRThree": fmt_pct(ep_det["v9_sio_do_no_curated_norgcn"]["all_32"]["frr_0.3"], 1),
        "numTBEpiDisjointN": str(ep_det["v9_sio_do_no_curated"]["disjoint_25_no_train_comp_mate"]["n"]),
        "numTBEpiDisjointComps": str(ep_det["v9_sio_do_no_curated"]["disjoint_25_no_train_comp_mate"]["n_components"]),
        "numTBEpiDisjointNoDoFRR": fmt_pct(ep_det["v8_no_curated_nodo"]["disjoint_25_no_train_comp_mate"]["frr_0.5"], 1),
        "numTBEpiDisjointDoFRR": fmt_pct(ep_det["v9_sio_do_no_curated"]["disjoint_25_no_train_comp_mate"]["frr_0.5"], 1),
        "numTBEpiDisjointDoNoRGCNFRR": fmt_pct(ep_det["v9_sio_do_no_curated_norgcn"]["disjoint_25_no_train_comp_mate"]["frr_0.5"], 1),
        "numTBEpiFRRFoldLo": f"{tb_frr_fold_full:.1f}",
        "numTBEpiFRRFoldHi": f"{tb_frr_fold_norgcn:.1f}",
        "numTBEpiCFZDropLo": f"{tb_cfz_drop_full:.0f}",
        "numTBEpiCFZDropHi": f"{tb_cfz_drop_norgcn:.0f}",
        "numTBEpiLRBrier": fmt(ep["baseline_l2_logistic_BDQ"]["brier"], 4),
        "numTBEpiLRCFZBrier": fmt(ep["baseline_l2_logistic_CFZ"]["brier"], 5),
        "numTBEpiLRCFDelta": fmt_signed(ep["baseline_l2_logistic_BDQ"]["cf_delta_mean"], 4),
        "numTBEpiDoCFDeltaFull": fmt_signed(ep["v9_sio_do_no_curated_BDQ"]["cf_delta_mean"], 3),
        "numTBEpiDoCFDeltaNoRGCN": fmt_signed(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_delta_mean"], 3),
        "numTBEpiDoResensFull": fmt_pct(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_resensitized"], 1),
        "numTBEpiDoResensNoRGCN": fmt_pct(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_resensitized"], 1),
        "numTBEpiInitRFull": str(round(ep["v9_sio_do_no_curated_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiInitRNoRGCN": str(round(ep["v9_sio_do_no_curated_norgcn_BDQ"]["cf_pct_called_R_before"] * clon["rv678_intact_bdq_R_isolates"]["n_isolates"])),
        "numTBEpiSynthRv": fmt(tb_synth_rv, 3),
        "numTBEpiSynthDM": fmt(tb_synth_dm, 3),
        "numTBEpiSynthDelta": fmt_signed(tb_synth_delta, 3),
        "numTBEpiUnseenLoNoDo": fmt(min(tb_unseen_v8), 2),
        "numTBEpiUnseenHiNoDo": fmt(max(tb_unseen_v8), 2),
        "numTBEpiUnseenLoDo": fmt(min(tb_unseen_v9), 2),
        "numTBEpiUnseenHiDo": fmt(max(tb_unseen_v9), 2),
        "numTBDMBdqComps": str(clon["bdq_labeled_double_mutants"]["n_distinct_components"]),
        "numTBDMBdqTopComp": str(clon["bdq_labeled_double_mutants"]["top_component_sizes"][0]),
        "numTBDMBdqLinFour": str(clon["bdq_labeled_double_mutants"]["lineages"].get("Lineage 4", clon["bdq_labeled_double_mutants"]["lineages"].get("4", 30))),
        "numTBRvIntactN": str(clon["rv678_intact_bdq_R_isolates"]["n_isolates"]),
        "numTBRvIntactComps": str(clon["rv678_intact_bdq_R_isolates"]["n_distinct_components"]),
        # PA (strict 20k Mash cluster bootstrap)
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
        "numPAAmrfAUROC": fmt(pa13_m["amrfinder_4_2_7_raw"]["macro_auroc"], 4),
        "numPAAmrfFOne": fmt(pa13_m["amrfinder_4_2_7_raw"]["macro_f1"], 4),
        "numPAArdapBrier": fmt(pa13_m["ardap_rules"]["macro_brier"], 4),
        "numPAArdapAUROC": fmt(pa13_m["ardap_rules"]["macro_auroc"], 4),
        "numPAResfBrier": fmt(pa13_m["resfinder_90"]["macro_brier"], 4),
        "numPAResfAUROC": fmt(pa13_m["resfinder_90"]["macro_auroc"], 4),
        "numPAVsCardDiff": fmt_signed(pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["obs_diff"]),
        "numPAVsCardCI": fmt_signed_ci(pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["ci95_low"], pa13_c["v9_sio_do_no_curated_minus_card_rgi_filtered"]["ci95_high"]),
        "numPAZeroShotAUROC": fmt(pa_zs_auc["auroc_1"], 4),
        "numPAZeroShotBrier": fmt(pa13_m["v9_do_zeroshot_only"]["macro_brier"]),
        "numPAZeroShotVsCardAUROCDiff": fmt_signed(pa_zs_auc["obs_diff"], 4),
        "numPAZeroShotVsCardAUROCCI": fmt_signed_ci(pa_zs_auc["ci95_low"], pa_zs_auc["ci95_high"], 4),
        # HIV-1 STRICT 20,000-rep exact 4,451 Jaccard cluster bootstrap (per-draw estimable denominator!)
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
        "numHIVDeltaAUROCHIVDB": fmt_signed(hiv_m["v8_mechanistic_full"]["macro_auroc"] - hiv_m["hivdb_9_8_calibrated"]["macro_auroc"], 3),
        "numHIVDeltaFOneHIVDB": fmt_signed(hiv_m["v8_mechanistic_full"]["macro_f1"] - hiv_m["hivdb_9_8_calibrated"]["macro_f1"], 3),
        "numHIVLRBrier": fmt(hiv_m["baseline_l2_logistic"]["macro_brier"]),
        "numHIVLRCI": fmt_ci(*hiv_m["baseline_l2_logistic"]["brier_ci95"]),
        "numHIVLRAUROC": fmt(hiv_m["baseline_l2_logistic"]["macro_auroc"], 4),
        "numHIVLRFOne": fmt(hiv_m["baseline_l2_logistic"]["macro_f1"], 4),
        "numHIVLRECE": fmt(hiv_m["baseline_l2_logistic"]["macro_ece"]),
        "numHIVVsLRDiff": fmt_signed(hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["obs_diff"]),
        "numHIVVsLRCI": fmt_signed_ci(hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["ci95_low"], hiv_c["v8_mechanistic_full_minus_baseline_l2_logistic"]["ci95_high"]),
        # Fungi (strictly fold-internal retrain of ALL models, 20k reps)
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
        "numFungiFullVsNoKGDiff": fmt_signed(fun_c["v8_mechanistic_full_fold_internal_minus_v8_mechanistic_no_kg_fold_internal"]["obs_diff"]),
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
        "numPAOrigOprDIpm": fmt(pa_ic["do(oprD=LOF)"]["imipenem"], 4),
        "numPAFIMexBIpm": fmt(pa_fi["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["imipenem"], 4),
        # Saudi zeroing & reconstruction faithfulness metrics
        "numSaudiZeroFusDrop": fmt(ic_full["per_drug"]["fusidic_acid"]["mean_prob_drop_when_active"], 3),
        "numSaudiZeroGenFlip": fmt_pct(ic_full["per_drug"]["gentamicin"]["call_flip_rate_when_active"], 1),
        "numSaudiZeroCotFlip": fmt_pct(ic_full["per_drug"]["cotrimoxazole"]["call_flip_rate_when_active"], 1),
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

    # Distance bin macros for Supplement Table S7 directly from lossless archive!
    av_pub_dist = av["distance_strata"]["sa_public"]
    av_sau_dist = av["distance_strata"]["sa_saudi"]
    for prefix, ddict, fkey in (("Pub", av_pub_dist, "fistarol_copynum_gbt"), ("Sau", av_sau_dist, "fistarol_ext14_presence_gbt")):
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

    # Saudi-582 clean single-determinant interchange + per-recipient dispersion (R2c.10)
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
    macros["numSaudiICShareBlaZ"] = fmt_pct(ic_full["single_determinant_interchange"]["do_z(blaZ)"]["circuit_share_of_full_delta"], 1)
    macros["numSaudiICShareMecA"] = fmt_pct(ic_full["single_determinant_interchange"]["do_z(mecA)"]["circuit_share_of_full_delta"], 1)
    macros["numSaudiICNoCurShareBlaZ"] = fmt_pct(ic_nc["single_determinant_interchange"]["do_z(blaZ)"]["circuit_share_of_full_delta"], 1)
    macros["numSaudiICNoCurShareMecA"] = fmt_pct(ic_nc["single_determinant_interchange"]["do_z(mecA)"]["circuit_share_of_full_delta"], 1)

    # Tagged-edge & role-table ablations directly from lossless archive (PA & SA)
    if pa_elk is not None:
        ps = pa_elk["kg_ablation_stats"]
        pm = avc["pa_elk_ablation"]["models"]
        pc = avc["pa_elk_ablation"]["paired_contrasts"]
        macros["numPAELKRemovedEdges"] = fmt_int(ps["removed_elk_sio_alignment_edges"])
        macros["numPAELKRemovedRoles"] = fmt_int(ps["removed_elk_per_drug_role_entries"])
        macros["numPAAssertedKgNCBrier"] = fmt(pm["pa_asserted_kg_full_circuit_no_curated"]["macro_brier"])
        macros["numPAAssertedKgNCAUROC"] = fmt(pm["pa_asserted_kg_full_circuit_no_curated"]["macro_auroc"], 4)
        macros["numPAAssertedNoElkNCBrier"] = fmt(pm["pa_asserted_no_elk_no_curated"]["macro_brier"])
        macros["numPAAssertedNoElkNCAUROC"] = fmt(pm["pa_asserted_no_elk_no_curated"]["macro_auroc"], 4)
        macros["numPAAssertedKgFullBrier"] = fmt(pm["pa_asserted_kg_full_circuit_full"]["macro_brier"])
        macros["numPAAssertedKgFullAUROC"] = fmt(pm["pa_asserted_kg_full_circuit_full"]["macro_auroc"], 4)
        macros["numPAAssertedNoElkFullBrier"] = fmt(pm["pa_asserted_no_elk_full"]["macro_brier"])
        macros["numPAAssertedNoElkFullAUROC"] = fmt(pm["pa_asserted_no_elk_full"]["macro_auroc"], 4)
        c1 = pc["v9_sio_do_no_curated_minus_pa_asserted_kg_full_circuit_no_curated"]
        c2 = pc["v9_sio_do_no_curated_minus_pa_asserted_no_elk_no_curated"]
        c3 = pc["v9_sio_do_full_minus_pa_asserted_kg_full_circuit_full"]
        c4 = pc["v9_sio_do_full_minus_pa_asserted_no_elk_full"]
        macros["numPAElkVsAssKgNCDiff"] = fmt_signed(c1["obs_diff"])
        macros["numPAElkVsAssKgNCCI"] = fmt_signed_ci(c1["ci95_low"], c1["ci95_high"])
        macros["numPAElkVsNoElkNCDiff"] = fmt_signed(c2["obs_diff"])
        macros["numPAElkVsNoElkNCCI"] = fmt_signed_ci(c2["ci95_low"], c2["ci95_high"])
        macros["numPAElkVsAssKgFullDiff"] = fmt_signed(c3["obs_diff"])
        macros["numPAElkVsAssKgFullCI"] = fmt_signed_ci(c3["ci95_low"], c3["ci95_high"])
        macros["numPAElkVsNoElkFullDiff"] = fmt_signed(c4["obs_diff"])
        macros["numPAElkVsNoElkFullCI"] = fmt_signed_ci(c4["ci95_low"], c4["ci95_high"])
        if "pa_asserted_kg_full_circuit_no_curated_minus_pa_asserted_no_elk_no_curated" in pc:
            c5 = pc["pa_asserted_kg_full_circuit_no_curated_minus_pa_asserted_no_elk_no_curated"]
            c6 = pc["pa_asserted_kg_full_circuit_full_minus_pa_asserted_no_elk_full"]
            macros["numPAAssKgVsNoElkNCDiff"] = fmt_signed(c5["obs_diff"])
            macros["numPAAssKgVsNoElkNCCI"] = fmt_signed_ci(c5["ci95_low"], c5["ci95_high"])
            macros["numPAAssKgVsNoElkFullDiff"] = fmt_signed(c6["obs_diff"])
            macros["numPAAssKgVsNoElkFullCI"] = fmt_signed_ci(c6["ci95_low"], c6["ci95_high"])

    if sa_elk is not None:
        ss = sa_elk["kg_ablation_stats"]
        macros["numSAELKRemovedEdges"] = fmt_int(ss["removed_elk_sio_alignment_edges"])
        macros["numSAELKRemovedRoles"] = fmt_int(ss["removed_elk_per_drug_role_entries"])
        for tag, key in (("PubEl", "sa_elk_ablation_public_drugs_11d"), ("PubTw", "sa_elk_ablation_public_drugs_12d"), ("SauEl", "sa_elk_ablation_saudi_drugs_11d"), ("SauTw", "sa_elk_ablation_saudi_drugs_12d")):
            sm = avc[key]["models"]
            sc = avc[key]["paired_contrasts"]
            macros[f"numSA{tag}AssKgBrier"] = fmt(sm["sa_asserted_kg_full_circuit_cal"]["macro_brier"])
            macros[f"numSA{tag}AssKgAUROC"] = fmt(sm["sa_asserted_kg_full_circuit_cal"]["macro_auroc"], 4)
            macros[f"numSA{tag}NoElkBrier"] = fmt(sm["sa_asserted_no_elk_cal"]["macro_brier"])
            macros[f"numSA{tag}NoElkAUROC"] = fmt(sm["sa_asserted_no_elk_cal"]["macro_auroc"], 4)
            c_ak = sc["v9_sio_do_full_cal_minus_sa_asserted_kg_full_circuit_cal"]
            c_ne = sc["v9_sio_do_full_cal_minus_sa_asserted_no_elk_cal"]
            c_rn = sc["sa_asserted_kg_full_circuit_cal_minus_sa_asserted_no_elk_cal"]
            macros[f"numSA{tag}ElkVsAssKgDiff"] = fmt_signed(c_ak["obs_diff"])
            macros[f"numSA{tag}ElkVsAssKgCI"] = fmt_signed_ci(c_ak["ci95_low"], c_ak["ci95_high"])
            macros[f"numSA{tag}ElkVsNoElkDiff"] = fmt_signed(c_ne["obs_diff"])
            macros[f"numSA{tag}ElkVsNoElkCI"] = fmt_signed_ci(c_ne["ci95_low"], c_ne["ci95_high"])
            macros[f"numSA{tag}AssKgVsNoElkDiff"] = fmt_signed(c_rn["obs_diff"])
            macros[f"numSA{tag}AssKgVsNoElkCI"] = fmt_signed_ci(c_rn["ci95_low"], c_rn["ci95_high"])

    lines = ["% Auto-generated by scripts/build_numbers_and_figures.py -- DO NOT HAND-EDIT"]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out_tex = PAPER / "numbers.tex"
    out_tex.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(macros)} macros to {out_tex}")

    # =========================================================================
    # FIGURE 2: Cross-cohort Brier + Full Matched Ablation Family + Saudi Decomposition
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), gridspec_kw={"width_ratios": [1.30, 1.15, 1.0], "wspace": 0.52})

    # Panel a: exact Table 2 reference models + explicit broken-bar truncation on yeast rule
    ax = axes[0]
    cohorts = ["S. aureus\nPub 11D", "S. aureus\nSaudi 11D", "M. tuberc.\nCm-15D", "P. aerug.\n13D", "HIV-1\n24D", "S. cerev.\n10 cond."]
    x = np.arange(len(cohorts))
    w = 0.20
    mech_vals = [
        sa11_m["v9_sio_do_full_cal"]["macro_brier"],
        sau11_m["v9_sio_do_full_cal"]["macro_brier"],
        tb15_m["v9_sio_do_full"]["macro_brier"],
        pa13_m["v9_sio_do_no_curated"]["macro_brier"],
        hiv_m["v8_mechanistic_full"]["macro_brier"],
        fun_m["v8_mechanistic_full_fold_internal"]["macro_brier"],
    ]
    nokg_vals = [
        sa11_m["v8_mechanistic_no_kg_cal"]["macro_brier"],
        saudi_v9["panel_b11_clean_excl_i"]["v6_ext14_mechanistic_no_kg_cal"]["macro_brier"],
        tb15_m["v8_mechanistic_no_kg"]["macro_brier"],
        pa13_m["v8_mechanistic_no_kg"]["macro_brier"],
        hiv_m["v8_mechanistic_no_kg"]["macro_brier"],
        fun_m["v8_mechanistic_no_kg_fold_internal"]["macro_brier"],
    ]
    ml_vals = [
        sa11_m["fistarol_copynum_gbt"]["macro_brier"],
        sau11_m["fistarol_ext14_presence_gbt"]["macro_brier"],
        np.nan,
        pa13_m["baseline_l2_logistic"]["macro_brier"],
        hiv_m["baseline_l2_logistic"]["macro_brier"],
        fun_m["baseline_rf_fold_internal"]["macro_brier"],
    ]
    rule_vals = [
        sa11_m["card_rgi_6_0_8_filtered"]["macro_brier"],
        sau11_m["card_rgi_6_0_8_filtered"]["macro_brier"],
        tb15_m["who_v2_official"]["macro_brier"],
        pa13_m["card_rgi_filtered"]["macro_brier"],
        hiv_m["hivdb_9_8_calibrated"]["macro_brier"],
        fun_m["fungamr_positive_only_lookup"]["macro_brier"],
    ]
    cap = 0.295
    rule_plot = [min(v, cap) for v in rule_vals]

    ax.bar(x - 1.5 * w, mech_vals, w, label="CausAMR ref. arm", color="#1D4ED8")
    ax.bar(x - 0.5 * w, nokg_vals, w, label="No-KG neural control", color="#94A3B8")
    ml_mask = [i for i, v in enumerate(ml_vals) if not np.isnan(v)]
    ax.bar(x[ml_mask] + 0.5 * w, [ml_vals[i] for i in ml_mask], w, label="Non-KG ML comparator", color="#D97706")
    bars_r = ax.bar(x + 1.5 * w, rule_plot, w, label="Rule / DB comparator", color="#059669")
    bx = 5 + 1.5 * w
    bars_r[5].set_hatch("//")
    bars_r[5].set_edgecolor("#FFFFFF")
    ax.plot([bx - w * 0.55, bx + w * 0.55], [cap - 0.014, cap - 0.008], color="#FFFFFF", lw=1.6, zorder=5)
    ax.plot([bx - w * 0.55, bx + w * 0.55], [cap - 0.022, cap - 0.016], color="#FFFFFF", lw=1.6, zorder=5)
    ax.text(bx, cap + 0.005, f"{rule_vals[5]:.2f}\n(trunc.)", ha="center", va="bottom", fontsize=5.8, color="#065F46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=6.4)
    ax.set_ylabel("Macro Brier score (lower is better)")
    ax.set_ylim(0, 0.355)
    ax.legend(frameon=False, fontsize=6.4, loc="upper left", ncol=2)
    ax.set_title("a  Five-cohort predictive accuracy", loc="left", fontsize=8.6, fontweight="bold")

    # Panel b: COMPLETE family of all 18 matched circuit-minus-graph contrasts (zero selection!)
    ax = axes[1]
    order18 = [
        "sa_pub_11d_full", "sa_pub_11d_norgcn", "sa_pub_11d_hybrid",
        "sa_pub_12d_full", "sa_pub_12d_norgcn", "sa_pub_12d_hybrid",
        "sa_pub_bradley", "sa_pub_kumar", "sa_pub_fistarol",
        "sa_sau_11d_full", "sa_sau_11d_norgcn", "sa_sau_11d_hybrid",
        "sa_sau_12d_full", "sa_sau_12d_norgcn", "sa_sau_12d_hybrid",
        "tb_16d_full", "pa_13d_no_cur", "pa_13d_full",
    ]
    pairs = [
        (f"{fam18[k]['label']} ({fam18[k]['n_clusters']})", fam18[k]["obs_diff"], fam18[k]["ci95_low"], fam18[k]["ci95_high"])
        for k in order18
    ]
    yy = np.arange(len(pairs))
    ax.axvline(0.0, color="#64748B", lw=0.9, ls="--")
    for i, (lbl, diff, lo, hi) in enumerate(pairs):
        excl0 = (lo > 0) or (hi < 0)
        col = "#1D4ED8" if (diff < 0 and excl0) else ("#64748B" if not excl0 else "#B91C1C")
        ax.errorbar(diff, i, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, markersize=3.0, capsize=1.6, lw=0.95)
    ax.set_yticks(yy)
    ax.set_yticklabels([p[0] for p in pairs], fontsize=5.1)
    ax.set_xticks([-0.012, -0.008, -0.004, 0.0, 0.004, 0.008])
    ax.set_xticklabels(["-0.012", "-0.008", "-0.004", "0", "0.004", "0.008"], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel("Brier diff: circuit - graph-only\n(pointwise 95% CI; blue < 0, grey spans 0)")
    ax.set_title("b  All 18 matched circuit contrasts", loc="left", fontsize=8.4, fontweight="bold")

    # Panel c: Saudi decomposition
    ax = axes[2]
    cats = ["Cefoxitin\n(discordant)", "11 Clean\nEndpoints", "All 12\nEndpoints"]
    xc = np.arange(len(cats))
    wc = 0.20
    v_fact = [ic_full["per_drug"]["cefoxitin"]["brier_factual"], ic_full["macro_b11_clean"]["factual"], ic_full["macro_b12"]["factual"]]
    v_noraw = [ic_full["per_drug"]["cefoxitin"]["brier_no_raw_residual"], ic_full["macro_b11_clean"]["no_raw_residual"], ic_full["macro_b12"]["no_raw_residual"]]
    v_z0 = [ic_full["per_drug"]["cefoxitin"]["brier_circuit_zeroed"], ic_full["macro_b11_clean"]["circuit_zeroed"], ic_full["macro_b12"]["circuit_zeroed"]]
    v_hyb = [
        saudi_v9["panel_b12_excl_i"]["v9_dual_sio_do_full"]["per_drug"]["cefoxitin"]["brier"],
        sau11_m["v9_dual_sio_do_full"]["macro_brier"],
        sau12_m["v9_dual_sio_do_full"]["macro_brier"],
    ]

    ax.bar(xc - 1.5 * wc, v_fact, wc, label="Pure neural (full)", color="#1D4ED8")
    ax.bar(xc - 0.5 * wc, v_noraw, wc, label="No linear event res.", color="#0EA5E9")
    ax.bar(xc + 0.5 * wc, v_z0, wc, label="Circuit zeroed", color="#DC2626")
    ax.bar(xc + 1.5 * wc, v_hyb, wc, label="Hybrid + CLSI rule", color="#059669")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=6.9)
    ax.set_ylabel("Saudi Brier score")
    ax.set_ylim(0, 0.58)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    ax.set_title("c  Saudi S. aureus decomposition", loc="left", fontsize=8.6, fontweight="bold")

    fig.subplots_adjust(left=0.055, right=0.99, top=0.90, bottom=0.18)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig2_cross_kingdom.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved {FIGS / 'fig2_cross_kingdom.pdf'}")

    # =========================================================================
    # FIGURE 3: TB Held-out Epistasis (ALL 6 comparators) + PA Split Trajectories + Saudi Swaps
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.45), gridspec_kw={"width_ratios": [1.15, 1.25, 1.05], "wspace": 0.34})

    ax = axes[0]
    m_names = ["Graph\n(no cur.,\n+R-GCN)", "Graph\n(no cur.,\nno R-GCN)", "Circuit\n(no cur.,\n+R-GCN)", "Circuit\n(no cur.,\nno R-GCN)", "L2-LR\n(C=0.5)", "WHO\nv2.0"]
    frrs = [
        ep["v8_no_curated_nodo_BDQ"]["false_resistant_rate_at_0_5"] * 100,
        ep["v8_no_curated_norgcn_nodo_BDQ"]["false_resistant_rate_at_0_5"] * 100,
        ep["v9_sio_do_no_curated_BDQ"]["false_resistant_rate_at_0_5"] * 100,
        ep["v9_sio_do_no_curated_norgcn_BDQ"]["false_resistant_rate_at_0_5"] * 100,
        ep["baseline_l2_logistic_BDQ"]["false_resistant_rate_at_0_5"] * 100,
        ep["WHO_v2_BDQ"]["false_resistant_rate_at_0_5"] * 100,
    ]
    briers = [
        ep["v8_no_curated_nodo_BDQ"]["brier"],
        ep["v8_no_curated_norgcn_nodo_BDQ"]["brier"],
        ep["v9_sio_do_no_curated_BDQ"]["brier"],
        ep["v9_sio_do_no_curated_norgcn_BDQ"]["brier"],
        ep["baseline_l2_logistic_BDQ"]["brier"],
        ep["WHO_v2_BDQ"]["brier"],
    ]
    cols = ["#DC2626", "#F87171", "#1D4ED8", "#3B82F6", "#D97706", "#059669"]
    xp = np.arange(len(m_names))
    bars = ax.bar(xp, frrs, width=0.62, color=cols)
    for b, fr, br in zip(bars, frrs, briers):
        ax.text(b.get_x() + b.get_width() / 2, max(fr, 1.0) + 2.2, f"{fr:.1f}%\n({br:.2f})", ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(m_names, fontsize=6.1)
    ax.set_ylabel("BDQ false-resistant rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title(f"a  TB double-mutants (n={ep['v9_sio_do_no_curated_BDQ']['n_heldout_double_mutants']}, {clon['bdq_labeled_double_mutants']['n_distinct_components']} comp.)", loc="left", fontsize=8.4, fontweight="bold")

    ax = axes[1]
    x_carb = [0.0, 1.0, 2.0, 3.0]
    x_mexr = [4.1, 5.0]
    x_ampc = [6.1, 7.1, 8.1]
    bg_mem = pa_icd["do(ampD=LOF)"]["focus_stats"]["meropenem"]["mean_after"]
    bg_ipm = pa_icd["do(ampD=LOF)"]["focus_stats"]["imipenem"]["mean_after"]
    bg_caz = pa_icd["do(oprD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"]

    mem_carb = [
        bg_mem,
        pa_icd["do(oprD=LOF)"]["focus_stats"]["meropenem"]["mean_after"],
        pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"],
        pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["meropenem"]["mean_after"],
    ]
    ipm_carb = [
        bg_ipm,
        pa_icd["do(oprD=LOF)"]["focus_stats"]["imipenem"]["mean_after"],
        pa_icd["do(oprD=LOF, mexR=LOF)"]["focus_stats"]["imipenem"]["mean_after"],
        pa_icd["do(oprD=LOF, mexR=LOF, mexB=LOF)"]["focus_stats"]["imipenem"]["mean_after"],
    ]
    mem_mexr = [bg_mem, pa_icd["do(mexR=LOF)"]["focus_stats"]["meropenem"]["mean_after"]]
    caz_ampc = [
        bg_caz,
        pa_icd["do(ampD=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"],
        pa_icd["do(ampD=LOF, ampC=LOF)"]["focus_stats"]["ceftazidime"]["mean_after"],
    ]
    ax.plot(x_carb, mem_carb, "-o", color="#1D4ED8", lw=1.5, ms=4.2, label="Meropenem (circuit)")
    ax.plot(x_mexr, mem_mexr, "--o", color="#1D4ED8", mfc="#FFFFFF", mew=1.3, lw=1.2, ms=4.5, label="Meropenem (mexR only)")
    ax.plot(x_carb, ipm_carb, "-s", color="#059669", lw=1.5, ms=4.0, label="Imipenem (circuit)")
    ax.plot(x_ampc, caz_ampc, "-^", color="#D97706", lw=1.5, ms=4.5, label="Ceftazidime (circuit)")
    ax.axvline(3.55, color="#94A3B8", lw=0.8, ls=":")
    ax.axvline(5.55, color="#94A3B8", lw=0.8, ls=":")
    ax.set_xticks(x_carb + x_mexr + x_ampc)
    ax.set_xticklabels(["bg", "oprD", "oprD+\nmexR", "+mexB", "bg", "mexR", "bg", "ampD", "ampD+\nampC"], fontsize=5.6)
    ax.set_ylabel("Mean P(R) on n=50 training S")
    ax.set_ylim(0, 0.82)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=5.8, loc="upper right")
    ax.set_title("b  PA sequential circuit swaps (n=50)", loc="left", fontsize=8.4, fontweight="bold")

    ax = axes[2]
    mechs = ["blaZ\n(PEN)", "mecA\n(OXA)", "msr(A)\n(ERY)", "erm(C)\n(CLI)", "gyrA+parC\n(CIP)"]
    mkeys = ["do_z(blaZ)", "do_z(mecA)", "do_z(msrA)", "do_z(ermC)", "do_z(gyrA_S84L+parC_S80F)"]
    xm = np.arange(len(mechs))
    wm = 0.25
    d_full_c = [ic_full["single_determinant_interchange"][k]["delta_circuit_only"] for k in mkeys]
    d_nc_c = [ic_nc["single_determinant_interchange"][k]["delta_circuit_only"] for k in mkeys]
    d_full_f = [ic_full["single_determinant_interchange"][k]["delta_full_input"] for k in mkeys]
    # Overlay IQR vertical bars on the two circuit-only bars to show per-recipient dispersion (R2c.10)
    iqr_f_lo = [disp["v9_sio_do_full"][k]["circuit_only"]["q25"] for k in mkeys]
    iqr_f_hi = [disp["v9_sio_do_full"][k]["circuit_only"]["q75"] for k in mkeys]
    iqr_n_lo = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["q25"] for k in mkeys]
    iqr_n_hi = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["q75"] for k in mkeys]
    med_f = [disp["v9_sio_do_full"][k]["circuit_only"]["median"] for k in mkeys]
    med_n = [disp["v9_sio_do_no_curated"][k]["circuit_only"]["median"] for k in mkeys]
    bleeds = [max(x["circuit_only_max_abs_bleed"] for x in ic_full["single_determinant_interchange"][k]["offtarget"].values()) for k in mkeys]

    ax.bar(xm - wm, d_full_c, wm, label="Circuit only (full)", color="#1D4ED8", alpha=0.88)
    ax.bar(xm, d_nc_c, wm, label="Circuit only (no cur.)", color="#7C3AED", alpha=0.88)
    ax.bar(xm + wm, d_full_f, wm, label="Full input (full)", color="#94A3B8")
    # Plot median + IQR whiskers on circuit-only bars
    for i in range(len(mkeys)):
        ax.plot([xm[i] - wm, xm[i] - wm], [iqr_f_lo[i], iqr_f_hi[i]], color="#0F172A", lw=1.1, zorder=4)
        ax.plot(xm[i] - wm, med_f[i], "o", color="#FFFFFF", mec="#0F172A", mew=0.8, ms=2.6, zorder=5)
        ax.plot([xm[i], xm[i]], [iqr_n_lo[i], iqr_n_hi[i]], color="#0F172A", lw=1.1, zorder=4)
        ax.plot(xm[i], med_n[i], "o", color="#FFFFFF", mec="#0F172A", mew=0.8, ms=2.6, zorder=5)
    max_all_bleed = max(bleeds)
    ax.text(0.98, 0.96, f"Max shift on 4 tested\nnon-target drugs: {max_all_bleed:.6f}\n(dots/bars: median & IQR)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.7, color="#065F46",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#059669", lw=0.6))
    ax.set_xticks(xm)
    ax.set_xticklabels(mechs, fontsize=6.5)
    ax.set_ylabel("On-target shift ($\\Delta P$)")
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, fontsize=5.9, loc="upper left")
    ax.set_title("c  Saudi circuit swaps (n=40–398)", loc="left", fontsize=8.4, fontweight="bold")

    fig.subplots_adjust(left=0.055, right=0.99, top=0.89, bottom=0.19)
    fig.savefig(FIGS / "fig3_epistasis_faithfulness.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved {FIGS / 'fig3_epistasis_faithfulness.pdf'}")


if __name__ == "__main__":
    main()

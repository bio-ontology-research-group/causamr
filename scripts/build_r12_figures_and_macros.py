#!/usr/bin/env python3
"""Generate publication-grade R12 figures (`fig2_external_transfer_and_scaling.pdf`,
`fig3_circuit_epistasis_and_pa.pdf`) and machine-generated LaTeX macros (`paper/numbers_r12.tex`)
strictly from verified JSON files (`causamr/results/r12_verified_metrics.json`,
`r12_owl_compiler_method_eval.json`, `pa_38loci_v2_audit.json`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SCRIPT_ROOT = Path(__file__).resolve().parent.parent

# Okabe-Ito colorblind-safe palette
C_MONO = "#0072B2"    # Strong blue: CausAMR-Monotone (full)
C_MNC  = "#56B4E9"    # Sky blue: CausAMR-Monotone (NC)
C_GRF  = "#009E73"    # Bluish green: Graph-only
C_ASS  = "#E69F00"    # Orange: Asserted-only / Direct circuit
C_NKG  = "#D55E00"    # Vermilion: Null KG / Shuffled
C_TAB  = "#64748B"    # Slate: L2-LR / Tabular
C_CAT  = "#CC79A7"    # Reddish purple: CARD / WHO / ARDaP


def f5(x: float) -> str:
    return f"{float(x):.5f}"


def f4(x: float) -> str:
    return f"{float(x):.4f}"


def f3(x: float) -> str:
    return f"{float(x):.3f}"


def f1(x: float) -> str:
    return f"{float(x):.1f}"


def fs5(x: float) -> str:
    v = float(x)
    return f"{'+' if v > 0 else '-'}{abs(v):.5f}"


def fci5(c: dict) -> str:
    return f"[{fs5(c['ci_lo'])}, {fs5(c['ci_hi'])}]"


def compute_r12_macros(m: dict, owl_m: dict, pa_aud: dict) -> dict[str, str]:
    sa = m["sa"]
    tb = m["tb"]
    pa = m["pa"]
    out: dict[str, str] = {}

    def add(name: str, val: str):
        out[name] = val

    # --- OWL compiler scaling ---
    agg = owl_m["aggregate_derived_compression"]
    add("numOWLScalAtomic", str(agg["atomic_axioms_plus_chains"]))
    add("numOWLScalDeduced", str(agg["deduced_circuit_roles"]))
    add("numOWLScalRatio", f"{agg['compression_ratio']:.2f}")
    add("numOWLScalPerDrug", f"{agg['mean_roles_per_new_drug_assertion']:.1f}")
    by_mod = {x["module"]: x for x in owl_m["module_scaling"]}
    add("numOWLMexABRatio", f"{by_mod['PA_MexAB_OprM']['compression_ratio']:.2f}")
    add("numOWLMexABRoles", str(by_mod["PA_MexAB_OprM"]["total_deduced_roles"]))
    add("numOWLMexABAtomic", str(by_mod["PA_MexAB_OprM"]["atomic_axioms_needed"]))
    add("numOWLMexABPerDrug", str(by_mod["PA_MexAB_OprM"]["roles_per_new_drug_axiom"]))
    add("numOWLMexXYRatio", f"{by_mod['PA_MexXY_OprM']['compression_ratio']:.2f}")
    add("numOWLAmpCRatio", f"{by_mod['ampC']['compression_ratio']:.2f}")

    # --- Zero-label untrained OWL circuit (N=0) across all 3 bacteria ---
    add("numSAZeroLabelFiveFourAUC", f4(sa["zeroshot"]["5study_4d"]["macro_auroc"]))
    add("numSAZeroLabelFiveThirtAUC", f4(sa["zeroshot"]["5study_13d"]["macro_auroc"]))
    add("numSAZeroLabelSaudiAUC", f4(sa["zeroshot"]["saudi_11d"]["macro_auroc"]))
    tb_zs = tb["zeroshot_16d_summary"]
    add("numTBZeroLabelBDQElkAUC", f4(tb_zs["BDQ"]["auroc_elk"]))
    add("numTBZeroLabelBDQDirAUC", f4(tb_zs["BDQ"]["auroc_direct"]))
    add("numTBZeroLabelBDQElkAP", f4(tb_zs["BDQ"]["ap_elk"]))
    add("numTBZeroLabelBDQWhoAUC", f4(tb["zeroshot_who_v3_cmp"]["BDQ"]["who_v3_auroc"]))
    add("numTBZeroLabelBDQWhoAP", f4(tb["zeroshot_who_v3_cmp"]["BDQ"]["who_v3_ap"]))
    add("numTBZeroLabelBDQVsWhoGain", f"+{tb_zs['BDQ']['auroc_elk'] - tb['zeroshot_who_v3_cmp']['BDQ']['who_v3_auroc']:.4f}")
    add("numTBZeroLabelCFZElkAUC", f4(tb_zs["CFZ"]["auroc_elk"]))
    add("numTBZeroLabelCFZWhoAUC", f4(tb["zeroshot_who_v3_cmp"]["CFZ"]["who_v3_auroc"]))
    add("numTBZeroLabelRIFElkAUC", f4(tb_zs["RIF"]["auroc_elk"]))
    add("numTBZeroLabelPZAElkAUC", f4(tb_zs["PZA"]["auroc_elk"]))
    add("numTBZeroLabelAMIElkAUC", f4(tb_zs["AMI"]["auroc_elk"]))
    add("numTBZeroLabelLZDElkAUC", f4(tb_zs["LZD"]["auroc_elk"]))
    add("numTBZeroLabelLEVElkAUC", f4(tb_zs["LEV"]["auroc_elk"]))
    add("numTBZeroLabelOFXElkAUC", f4(tb_zs["OFX"]["auroc_elk"]))
    pa_zs = pa["zeroshot_circuit"]
    add("numPAZeroLabelCVElkAUC", f4(pa_zs["cv13"]["elk_auroc"]))
    add("numPAZeroLabelCVDirAUC", f4(pa_zs["cv13"]["dir_auroc"]))
    add("numPAZeroLabelExtElkAUC", f4(pa_zs["ext11"]["elk_auroc"]))
    add("numPAZeroLabelExtDirAUC", f4(pa_zs["ext11"]["dir_auroc"]))
    add("numPAZeroLabelExtGain", f"+{pa_zs['ext11']['elk_auroc'] - pa_zs['ext11']['dir_auroc']:.4f}")

    # --- SA Canonical Audited Suite ---
    s_arms = sa["arms"]
    for tag, key in [
        ("SAMono", "v9_sio_do_audited_monotone_cal"),
        ("SAUnres", "v9_sio_do_audited_sio_cal"),
        ("SAGraph", "v9_sio_kg_only_audited_sio_cal"),
        ("SAMonoNC", "v9_sio_do_audited_monotone_no_curated_cal"),
        ("SAGraphNC", "v9_sio_kg_only_audited_no_curated_cal"),
        ("SANullKG", "v8_no_kg_symnorm_cal"),
        ("SACard", "card_rgi_6_0_8_filtered"),
        ("SALR", "baseline_lr_sym_cal"),
        ("SARF", "baseline_rf_sym_cal"),
        ("SAHGB", "baseline_hgb_sym_cal"),
    ]:
        if key in s_arms:
            r = s_arms[key]
            add(f"num{tag}Pub", f5(r["pub14"]["brier"]))
            add(f"num{tag}Saudi", f5(r["saudi11"]["brier"]))
            add(f"num{tag}FourD", f5(r["bl_4d"]["brier"]))
            add(f"num{tag}FourDAUC", f4(r["bl_4d"]["auroc"]))
            add(f"num{tag}ThirtD", f5(r["bl_13d"]["brier"]))
            add(f"num{tag}ThirtDAUC", f4(r["bl_13d"]["auroc"]))

    # Audited 5-seed shuffles mean/range
    shuf_4d = [s_arms[f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["bl_4d"]["brier"] for i in range(5)]
    shuf_sau = [s_arms[f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["saudi11"]["brier"] for i in range(5)]
    shuf_13d = [s_arms[f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["bl_13d"]["brier"] for i in range(5)]
    shuf_nc_4d = [s_arms[f"v9_sio_kg_only_audited_no_curated_shuffled_s{i}_cal"]["bl_4d"]["brier"] for i in range(5)]
    add("numSAShufFourDMean", f5(np.mean(shuf_4d)))
    add("numSAShufFourDRange", f"{min(shuf_4d):.5f}--{max(shuf_4d):.5f}")
    add("numSAShufSaudiMean", f5(np.mean(shuf_sau)))
    add("numSAShufSaudiRange", f"{min(shuf_sau):.5f}--{max(shuf_sau):.5f}")
    add("numSAShufThirtDMean", f5(np.mean(shuf_13d)))
    add("numSAShufNCFourDMean", f5(np.mean(shuf_nc_4d)))

    # Key SA 20k contrasts
    sc = sa["contrasts"]
    for panel_tag, pkey in [("FourD", "5st_4d"), ("ThirtD", "5st_13d"), ("Saudi", "saudi_11d")]:
        for ctag, a, b in [
            ("MonoVsLR", "v9_sio_do_audited_monotone_cal", "baseline_lr_sym_cal"),
            ("MonoVsCard", "v9_sio_do_audited_monotone_cal", "card_rgi_6_0_8_filtered"),
            ("MonoVsNull", "v9_sio_do_audited_monotone_cal", "v8_no_kg_symnorm_cal"),
            ("MonoVsRF", "v9_sio_do_audited_monotone_cal", "baseline_rf_sym_cal"),
            ("MonoVsHGB", "v9_sio_do_audited_monotone_cal", "baseline_hgb_sym_cal"),
            ("MonoVsGraph", "v9_sio_do_audited_monotone_cal", "v9_sio_kg_only_audited_sio_cal"),
            ("MonoNCVsGraphNC", "v9_sio_do_audited_monotone_no_curated_cal", "v9_sio_kg_only_audited_no_curated_cal"),
        ]:
            k = f"{a}__vs__{b}"
            if k in sc[pkey]:
                c = sc[pkey][k]
                add(f"numSA{panel_tag}{ctag}Diff", fs5(c["diff"]))
                add(f"numSA{panel_tag}{ctag}CI", fci5(c))
    shuf_diffs = [sc["5st_4d"][f"v9_sio_do_audited_monotone_cal__vs__v9_sio_kg_only_audited_shuffled_s{i}_cal"] for i in range(5)]
    add("numSAFourDMonoVsShufMean", fs5(np.mean([x["diff"] for x in shuf_diffs])))
    add("numSAFourDMonoVsShufMaxHi", fs5(max(x["ci_hi"] for x in shuf_diffs)))

    # SA Leave-Determinant-Out
    ldo = sa["leave_det_out"]
    for gname, dr, coh, pfx in [
        ("ermB", "clindamycin", "5study", "SALDOErmBCli"),
        ("ermB", "erythromycin", "5study", "SALDOErmBEry"),
        ("fus_family", "fusidic_acid", "saudi", "SALDOFusSau"),
        ("tetL", "tetracycline", "5study", "SALDOTetL"),
        ("lnu_lsa", "clindamycin", "5study", "SALDOLnuFive"),
        ("lnu_lsa", "clindamycin", "saudi", "SALDOLnuSau"),
    ]:
        rec = ldo[gname]["per_drug"][dr][coh]
        add(f"num{pfx}N", str(rec["n"]))
        add(f"num{pfx}NR", str(rec["n_R"]))
        add(f"num{pfx}NS", str(rec["n_S"]))
        for am, atag in [
            ("audited_causamr_monotone", "Mono"),
            ("audited_graph_only", "Graph"),
            ("audited_graph_nc", "GraphNC"),
            ("null_kg_sym", "Null"),
            ("l2_lr", "LR"),
            ("rf", "RF"),
            ("hgb", "HGB"),
        ]:
            add(f"num{pfx}{atag}Br", f5(rec["arms"][am]["brier"]))
            s05 = rec["arms"][am]["sens_05"]
            add(f"num{pfx}{atag}Sens", f"{100.0 * s05:.1f}\\%" if s05 is not None else "--")

    # SA LC highlights (strictly alphabetic LaTeX macro names -- no digits!)
    num_words = {"50": "Fifty", "100": "Hundred", "250": "TwoFifty", "500": "FiveHun", "1000": "OneK", "1750": "Full", "2500": "TwoFiveK", "5000": "FiveK"}
    if "audited_causamr_monotone" in sa["lc"]:
        for n_str in ("50", "100", "250", "500", "1000", "1750"):
            nw = num_words[n_str]
            for arm, atag in [
                ("audited_causamr_monotone", "Mono"),
                ("audited_graph_only", "Graph"),
                ("null_kg_sym", "Null"),
                ("l2_lr", "LR"),
                ("rf", "RF"),
            ]:
                if arm in sa["lc"] and n_str in sa["lc"][arm]:
                    rs = sa["lc"][arm][n_str]
                    add(f"numSALC{atag}{nw}Br", f4(np.mean([r["bl_4d_brier"] for r in rs])))
                    add(f"numSALC{atag}{nw}AUC", f4(np.mean([r["bl_4d_auroc"] for r in rs])))

    # --- TB Decisive Zero-Shot Subunit Epistasis & Canonical 16D Monotone CV ---
    zm = tb["zsub_metrics"]["BDQ"]
    zc = tb["zsub_contrasts"]["BDQ"]
    for sname, stag in [("all_locus", "AllLoc"), ("all_rv0678", "AllRv"), ("double_mut", "DM"), ("full_oof", "FullOOF")]:
        add(f"numTBZ{stag}N", f"{zm[sname]['n']:,}")
        add(f"numTBZ{stag}NR", f"{zm[sname]['n_R']:,}")
        add(f"numTBZ{stag}NS", f"{zm[sname]['n_S']:,}")
        add(f"numTBZ{stag}Comps", f"{zm[sname]['n_components']:,}")
        for akey, atag in [
            ("causamr_monotone_full", "MonoFull"),
            ("graph_only_full", "GraphFull"),
            ("causamr_monotone_nc", "MonoNC"),
            ("causamr_full_nc", "UnresNC"),
            ("asserted_circ_nc", "AssNC"),
            ("graph_only_nc", "GraphNC"),
            ("null_kg", "Null"),
            ("l2_lr", "LR"),
            ("rf", "RF"),
        ]:
            if akey in zm[sname]["arms"]:
                r = zm[sname]["arms"][akey]
                add(f"numTBZ{stag}{atag}Br", f5(r["brier"]))
                add(f"numTBZ{stag}{atag}FP", str(r["fp05"]))
                if r["auroc"] is not None:
                    add(f"numTBZ{stag}{atag}AUC", f4(r["auroc"]))
        for ctag, a, b in [
            ("MonoNCVsGraphNC", "causamr_monotone_nc", "graph_only_nc"),
            ("MonoNCVsAssNC", "causamr_monotone_nc", "asserted_circ_nc"),
            ("MonoNCVsUnresNC", "causamr_monotone_nc", "causamr_full_nc"),
            ("MonoFullVsGraphFull", "causamr_monotone_full", "graph_only_full"),
            ("MonoFullVsNull", "causamr_monotone_full", "null_kg"),
            ("MonoFullVsLR", "causamr_monotone_full", "l2_lr"),
        ]:
            k = f"{a}__vs__{b}"
            if k in zc[sname]:
                c = zc[sname][k]
                add(f"numTBZ{stag}{ctag}Diff", fs5(c["diff"]))
                add(f"numTBZ{stag}{ctag}CI", fci5(c))

    # TB Canonical 16D Monotone CV + TB LC
    add("numTBMonoCVSixteenBr", f5(tb["cv16d"]["causamr_monotone_full"]["brier_16d"]))
    add("numTBMonoCVSixteenAUC", f4(tb["cv16d"]["causamr_monotone_full"]["auroc_16d"]))
    add("numTBMonoCVFifteenBr", f5(tb["cv16d"]["causamr_monotone_full"]["brier_15d"]))
    add("numTBMonoCVBDQBr", f5(tb["cv16d"]["causamr_monotone_full"]["bdq"]["brier"]))
    add("numTBMonoNCCVSixteenBr", f5(tb["cv16d"]["causamr_monotone_nc"]["brier_16d"]))
    add("numTBMonoNCCVSixteenAUC", f4(tb["cv16d"]["causamr_monotone_nc"]["auroc_16d"]))
    for arm, atag in [("causamr_monotone_full", "Mono"), ("graph_only_full", "Graph"), ("null_kg", "Null"), ("l2_lr", "LR")]:
        for n_str in ("250", "500", "1000", "2500", "5000"):
            nw = num_words[n_str]
            rs = tb["lc"][arm][n_str]
            add(f"numTBLC{atag}{nw}MBr", f5(np.mean([r["macro15_brier"] for r in rs])))
            add(f"numTBLC{atag}{nw}BDQBr", f5(np.mean([r["bdq_brier"] for r in rs])))
            add(f"numTBLC{atag}{nw}BDQAUC", f4(np.mean([r["bdq_auroc"] for r in rs])))

    # --- PA Clean 38-Locus Exact-ORF ---
    pa_arms = pa["arms"]
    for akey, atag in [
        ("causamr_monotone_full", "MonoFull"),
        ("causamr_full", "UnresFull"),
        ("graph_only_full", "GraphFull"),
        ("causamr_monotone_nc", "MonoNC"),
        ("graph_only_nc", "GraphNC"),
        ("asserted_circ_nc", "AssNC"),
        ("causamr_monotone_polyfilt", "MonoPoly"),
        ("causamr_monotone_nc_polyfilt", "MonoNCPoly"),
        ("null_kg", "Null"),
        ("l2_lr", "LR"),
        ("rf", "RF"),
        ("hgb", "HGB"),
    ]:
        if akey in pa_arms:
            r = pa_arms[akey]
            add(f"numPAVTwo{atag}CVBr", f5(r["cv13_brier"]))
            add(f"numPAVTwo{atag}CVAUC", f4(r["cv13_auroc"]))
            add(f"numPAVTwo{atag}ExtRawBr", f5(r["ext11_raw_brier"]))
            add(f"numPAVTwo{atag}ExtCalBr", f5(r["ext11_cal_brier"]))
            add(f"numPAVTwo{atag}ExtAUC", f4(r["ext11_auroc"]))

    pa_shuf_cv = [pa_arms[f"graph_shuffled_s{i}"]["cv13_brier"] for i in range(5) if f"graph_shuffled_s{i}" in pa_arms]
    pa_shuf_ex = [pa_arms[f"graph_shuffled_s{i}"]["ext11_cal_brier"] for i in range(5) if f"graph_shuffled_s{i}" in pa_arms]
    pa_shuf_ex_raw = [pa_arms[f"graph_shuffled_s{i}"]["ext11_raw_brier"] for i in range(5) if f"graph_shuffled_s{i}" in pa_arms]
    if pa_shuf_cv:
        add("numPAVTwoShufCVMean", f5(np.mean(pa_shuf_cv)))
        add("numPAVTwoShufCVRange", f"{min(pa_shuf_cv):.5f}--{max(pa_shuf_cv):.5f}")
        add("numPAVTwoShufExtCalMean", f5(np.mean(pa_shuf_ex)))
        add("numPAVTwoShufExtRawMean", f5(np.mean(pa_shuf_ex_raw)))

    add("numPAVTwoArdapCVBr", f5(pa["ardap_v2"]["cv"]["brier"]))
    add("numPAVTwoArdapCVAUC", f4(pa["ardap_v2"]["cv"]["auroc"]))
    add("numPAVTwoArdapExtBr", f5(pa["ardap_v2"]["ext11"]["brier"]))
    add("numPAVTwoArdapExtAUC", f4(pa["ardap_v2"]["ext11"]["auroc"]))
    add("numPAVTwoCardExtBr", f5(pa["card_filt"]["ext11"]["brier"]))
    add("numPAVTwoCardExtAUC", f4(pa["card_filt"]["ext11"]["auroc"]))

    pc = pa["contrasts"]
    for ptag, pkey in [("CV", "cv13"), ("ExtRaw", "ext11_raw"), ("ExtCal", "ext11_cal")]:
        for ctag, a, b in [
            ("MonoVsGraph", "causamr_monotone_full", "graph_only_full"),
            ("MonoVsUnres", "causamr_monotone_full", "causamr_full"),
            ("MonoVsPoly", "causamr_monotone_full", "causamr_monotone_polyfilt"),
            ("MonoVsNull", "causamr_monotone_full", "null_kg"),
            ("MonoVsLR", "causamr_monotone_full", "l2_lr"),
            ("MonoVsRF", "causamr_monotone_full", "rf"),
            ("MonoVsHGB", "causamr_monotone_full", "hgb"),
            ("MonoNCVsGraphNC", "causamr_monotone_nc", "graph_only_nc"),
            ("MonoNCVsAssNC", "causamr_monotone_nc", "asserted_circ_nc"),
        ]:
            k = f"{a}__vs__{b}"
            if k in pc[pkey]:
                c = pc[pkey][k]
                add(f"numPAVTwo{ptag}{ctag}Diff", fs5(c["diff"]))
                add(f"numPAVTwo{ptag}{ctag}CI", fci5(c))

    # PA LC N=100 highlights
    for arm, atag in [("causamr_monotone_full", "Mono"), ("graph_only_full", "Graph"), ("null_kg", "Null"), ("l2_lr", "LR"), ("rf", "RF")]:
        if arm in pa["lc"] and "100" in pa["lc"][arm]:
            rs = pa["lc"][arm]["100"]
            add(f"numPALC{atag}HundredAUC", f3(np.mean([r["ext11_auroc"] for r in rs])))
            add(f"numPALC{atag}HundredBr", f4(np.mean([r["ext11_brier"] for r in rs])))

    return out


def write_r12_macros(m: dict, owl_m: dict, pa_aud: dict, out_paths: list[Path]):
    macros = compute_r12_macros(m, owl_m, pa_aud)
    lines = ["% Auto-generated by build_r12_figures_and_macros.py -- DO NOT HAND-EDIT"]
    for name, val in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    text = "\n".join(lines) + "\n"
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"Wrote {len(macros)} R12 macros -> {p}")


def build_fig2(m: dict, out_paths: list[Path]):
    """Figure 2: External transfer, phenotype-blind leave-determinant-out, & low-label learning curves."""
    sa, tb = m["sa"], m["tb"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.75), gridspec_kw={"wspace": 0.30, "hspace": 0.38})

    # Panel a: SA canonical audited external transfer (5-study 4D shared & Saudi 11D)
    ax = axes[0, 0]
    models = [
        ("CausAMR-Mono", "v9_sio_do_audited_monotone_cal", C_MONO),
        ("Graph-only", "v9_sio_kg_only_audited_sio_cal", C_GRF),
        ("Mono (NC)", "v9_sio_do_audited_monotone_no_curated_cal", C_MNC),
        ("Graph (NC)", "v9_sio_kg_only_audited_no_curated_cal", "#6EE7B7"),
        ("CARD RGI", "card_rgi_6_0_8_filtered", C_CAT),
        ("Shuf KG (5s)", None, "#F59E0B"),
        ("L2-LR", "baseline_lr_sym_cal", C_TAB),
        ("Null KG", "v8_no_kg_symnorm_cal", C_NKG),
    ]
    y_pos = np.arange(len(models))
    h = 0.36
    v4, vsau = [], []
    for lbl, key, _ in models:
        if key is None:
            v4.append(np.mean([sa["arms"][f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["bl_4d"]["brier"] for i in range(5)]))
            vsau.append(np.mean([sa["arms"][f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["saudi11"]["brier"] for i in range(5)]))
        else:
            v4.append(sa["arms"][key]["bl_4d"]["brier"])
            vsau.append(sa["arms"][key]["saudi11"]["brier"])
    ax.barh(y_pos - h / 2, v4, height=h, color=C_MONO, alpha=0.90, label="5-study 4D (n=1,287)")
    ax.barh(y_pos + h / 2, vsau, height=h, color=C_ASS, alpha=0.88, label="Saudi 11D (n=582)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in models], fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlabel("Macro Brier score (lower is better)", fontsize=7.2)
    ax.set_xlim(0, 0.225)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right")
    ax.set_title("a   S. aureus audited external transfer", loc="left", fontsize=7.6, fontweight="bold", pad=5)

    # Panel b: SA phenotype-blind leave-determinant-out zero-shot transfer
    ax = axes[0, 1]
    ldo = sa["leave_det_out"]
    groups = [
        ("erm(B)\nCLI (225)", ldo["ermB"]["per_drug"]["clindamycin"]["5study"]["arms"]),
        ("erm(B)\nERY (222)", ldo["ermB"]["per_drug"]["erythromycin"]["5study"]["arms"]),
        ("fus fam.\nFUS (359)", ldo["fus_family"]["per_drug"]["fusidic_acid"]["saudi"]["arms"]),
        ("tet(L)\nTET (71)", ldo["tetL"]["per_drug"]["tetracycline"]["5study"]["arms"]),
        ("lnu/lsa\nCLI (141)", ldo["lnu_lsa"]["per_drug"]["clindamycin"]["5study"]["arms"]),
    ]
    x = np.arange(len(groups))
    w = 0.19
    series = [
        ("CausAMR-Mono", "audited_causamr_monotone", C_MONO),
        ("Graph (NC)", "audited_graph_nc", C_GRF),
        ("Null KG", "null_kg_sym", C_NKG),
        ("L2-LR", "l2_lr", C_TAB),
    ]
    for si, (slbl, skey, col) in enumerate(series):
        vals = [g[1][skey]["brier"] for g in groups]
        ax.bar(x + (si - 1.5) * w, vals, width=w, color=col, label=slbl)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax.set_ylabel("Brier on unseen carriers", fontsize=7.2)
    ax.set_ylim(0, 1.18)
    ax.legend(frameon=False, fontsize=6.2, ncol=2, loc="upper left")
    ax.set_title("b   Leave-determinant-out transfer", loc="left", fontsize=7.6, fontweight="bold", pad=5)

    # Panel c: SA low-label learning curve (5-study 4D shared AUROC & N=0 circuit!)
    ax = axes[1, 0]
    ns_sa = [50, 100, 250, 500, 1000, 1750]
    for arm, lbl, col, mk in [
        ("audited_causamr_monotone", "CausAMR-Mono", C_MONO, "o"),
        ("audited_graph_only", "Graph-only", C_GRF, "s"),
        ("null_kg_sym", "Null KG", C_NKG, "^"),
        ("l2_lr", "L2-LR", C_TAB, "D"),
        ("rf", "RF", "#94A3B8", "v"),
    ]:
        if arm in sa["lc"]:
            ys = [np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm][str(n)]]) for n in ns_sa]
            ax.plot(ns_sa, ys, marker=mk, ms=4.0, lw=1.4, color=col, label=lbl)
    zs_auc = sa["zeroshot"]["5study_4d"]["macro_auroc"]
    ax.axhline(zs_auc, color=C_ASS, ls="--", lw=1.2, label=f"Untrained circuit (N=0): {zs_auc:.3f}")
    ax.set_xscale("log")
    ax.set_xticks(ns_sa)
    ax.set_xticklabels([str(n) for n in ns_sa], fontsize=6.8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Cluster-blocked training genomes (N)", fontsize=7.2)
    ax.set_ylabel("5-study 4D macro AUROC", fontsize=7.2)
    ax.set_ylim(0.48, 0.94)
    ax.legend(frameon=False, fontsize=5.6, loc="lower right", ncol=2, columnspacing=1.0)
    ax.set_title("c   S. aureus low-label scaling (5-study 4D)", loc="left", fontsize=7.6, fontweight="bold", pad=5)

    # Panel d: TB Fold-0 low-label BDQ learning curve (N=250..5000)
    ax = axes[1, 1]
    ns_tb = [250, 500, 1000, 2500, 5000]
    for arm, lbl, col, mk in [
        ("causamr_monotone_full", "CausAMR-Mono", C_MONO, "o"),
        ("graph_only_full", "Graph-only", C_GRF, "s"),
        ("l2_lr", "L2-LR", C_TAB, "D"),
        ("null_kg", "Null KG", C_NKG, "^"),
    ]:
        if arm in tb["lc"]:
            ys = [np.mean([r["bdq_brier"] for r in tb["lc"][arm][str(n)]]) for n in ns_tb]
            ax.plot(ns_tb, ys, marker=mk, ms=4.0, lw=1.4, color=col, label=lbl)
            if arm == "null_kg" and ys[1] > 0.056:
                ax.annotate(f"0.089", xy=(500, 0.0555), xytext=(620, 0.0535),
                            fontsize=6.1, color=C_NKG, fontweight="bold",
                            arrowprops=dict(arrowstyle="->", color=C_NKG, lw=0.8))
    ax.set_xscale("log")
    ax.set_xticks(ns_tb)
    ax.set_xticklabels([str(n) for n in ns_tb], fontsize=6.8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Cluster-blocked TB training isolates (N)", fontsize=7.2)
    ax.set_ylabel("Fold-0 BDQ Brier (lower is better)", fontsize=7.2)
    ax.set_ylim(0.029, 0.057)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    ax.set_title("d   M. tuberculosis BDQ low-label scaling", loc="left", fontsize=7.6, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.145, right=0.978, top=0.935, bottom=0.105)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved {p}")
    plt.close(fig)


def build_fig3(m: dict, out_paths: list[Path]):
    """Figure 3: Zero-label OWL circuit, TB ELK-chain epistasis isolation, & clean 38-locus PA."""
    sa, tb, pa = m["sa"], m["tb"], m["pa"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.34})

    # Panel a: Zero-label (N=0) untrained OWL circuit vs Direct circuit & catalogues
    ax = axes[0]
    cats = ["SA 5-st.\n13D", "SA 5-st.\n4D", "TB BDQ\n(12k)", "PA Ext\n11D"]
    x = np.arange(len(cats))
    w = 0.25
    elk_v = [
        sa["zeroshot"]["5study_13d"]["macro_auroc"],
        sa["zeroshot"]["5study_4d"]["macro_auroc"],
        tb["zeroshot_16d_summary"]["BDQ"]["auroc_elk"],
        pa["zeroshot_circuit"]["ext11"]["elk_auroc"],
    ]
    dir_v = [
        sa["arms"]["baseline_lr_sym_cal"]["bl_13d"]["auroc"],  # L2-LR N=1750 benchmark for 13D
        sa["arms"]["baseline_lr_sym_cal"]["bl_4d"]["auroc"],   # L2-LR N=1750 benchmark for 4D
        tb["zeroshot_16d_summary"]["BDQ"]["auroc_direct"],
        pa["zeroshot_circuit"]["ext11"]["dir_auroc"],
    ]
    cat_v = [
        sa["arms"]["card_rgi_6_0_8_filtered"]["bl_13d"]["auroc"],
        sa["arms"]["card_rgi_6_0_8_filtered"]["bl_4d"]["auroc"],
        tb["zeroshot_who_v3_cmp"]["BDQ"]["who_v3_auroc"],
        pa["card_filt"]["ext11"]["auroc"],
    ]
    ax.bar(x - w, elk_v, width=w, color=C_MONO, label="ELK circuit (N=0)")
    ax.bar(x, [0 if np.isnan(v) else v for v in dir_v], width=w, color=C_ASS, label="Direct / L2-LR*")
    ax.bar(x + w, cat_v, width=w, color=C_CAT, label="CARD / WHO v3")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.4)
    ax.set_ylabel("Macro AUROC (N = 0 labels)", fontsize=7.0)
    ax.set_ylim(0.45, 1.12)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax.set_title("a   Zero-label OWL ranking", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    # Panel b: TB phenotype-blind zero-shot subunit epistasis holdout (BDQ)
    ax = axes[1]
    zm = tb["zsub_metrics"]["BDQ"]
    arms_b = [
        ("Mono (Full)", "causamr_monotone_full", C_MONO),
        ("Mono (NC)", "causamr_monotone_nc", C_MNC),
        ("Unres (NC)", "causamr_full_nc", "#93C5FD"),
        ("Asserted (NC)", "asserted_circ_nc", C_ASS),
        ("Graph (NC)", "graph_only_nc", C_GRF),
        ("Null KG", "null_kg", C_NKG),
        ("L2-LR", "l2_lr", C_TAB),
    ]
    y = np.arange(len(arms_b))
    h = 0.36
    b_loc = [zm["all_locus"]["arms"][k]["brier"] for _, k, _ in arms_b]
    b_dm = [zm["double_mut"]["arms"][k]["brier"] for _, k, _ in arms_b]
    fp_dm = [zm["double_mut"]["arms"][k]["fp05"] for _, k, _ in arms_b]
    ax.barh(y - h / 2, b_loc, height=h, color=C_MONO, alpha=0.9, label="All locus (885)")
    ax.barh(y + h / 2, b_dm, height=h, color=C_NKG, alpha=0.85, label="Double mut (32)")
    for i, (bv, fp) in enumerate(zip(b_dm, fp_dm)):
        ax.text(bv + 0.012, i + h / 2, f"{fp}/32", va="center", ha="left", fontsize=5.9, color="#7C2D12")
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in arms_b], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("BDQ Brier (FP/32 annotated)", fontsize=7.0)
    ax.set_xlim(0, 0.59)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax.set_title("b   TB zero-shot subunit holdout", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    # Panel c: Clean 38-locus exact-ORF PA (batch_size=64, CV13 & EXT11 OOF-cal)
    ax = axes[2]
    pa_a = pa["arms"]
    shuf_cv = float(np.mean([pa_a[f"graph_shuffled_s{i}"]["cv13_brier"] for i in range(5) if f"graph_shuffled_s{i}" in pa_a]))
    shuf_ex = float(np.mean([pa_a[f"graph_shuffled_s{i}"]["ext11_cal_brier"] for i in range(5) if f"graph_shuffled_s{i}" in pa_a]))
    pa_rows = [
        ("Mono (Full)", pa_a["causamr_monotone_full"]["cv13_brier"], pa_a["causamr_monotone_full"]["ext11_cal_brier"]),
        ("Mono (NC)", pa_a["causamr_monotone_nc"]["cv13_brier"], pa_a["causamr_monotone_nc"]["ext11_cal_brier"]),
        ("Graph (Full)", pa_a["graph_only_full"]["cv13_brier"], pa_a["graph_only_full"]["ext11_cal_brier"]),
        ("Unres (Full)", pa_a["causamr_full"]["cv13_brier"], pa_a["causamr_full"]["ext11_cal_brier"]),
        ("Null KG", pa_a["null_kg"]["cv13_brier"], pa_a["null_kg"]["ext11_cal_brier"]),
        ("Shuf (5s)", shuf_cv, shuf_ex),
        ("L2-LR", pa_a["l2_lr"]["cv13_brier"], pa_a["l2_lr"]["ext11_raw_brier"]),
        ("RF", pa_a["rf"]["cv13_brier"], pa_a["rf"]["ext11_raw_brier"]),
    ]
    y = np.arange(len(pa_rows))
    ax.barh(y - h / 2, [r[1] for r in pa_rows], height=h, color=C_GRF, alpha=0.9, label="CV-1387 (13D)")
    ax.barh(y + h / 2, [r[2] for r in pa_rows], height=h, color=C_MONO, alpha=0.9, label="Ext-405 (11D cal)")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in pa_rows], fontsize=6.5)
    ax.set_ylim(len(pa_rows) - 0.5, -1.65)
    ax.set_xlabel("Macro Brier (batch size 64)", fontsize=7.0)
    ax.set_xlim(0, 0.225)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", ncol=1)
    ax.set_title("c   Clean 38-locus P. aeruginosa", loc="left", fontsize=7.4, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.068, right=0.978, top=0.885, bottom=0.175)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved {p}")
    plt.close(fig)


def write_table_s16(m: dict, out_paths: list[Path]):
    """Auto-generate Table S16 (`table_s16_r12_complete.tex`) directly from `r12_verified_metrics.json`."""
    sa, tb, pa = m["sa"], m["tb"], m["pa"]
    lines = [
        "% Auto-generated by build_r12_figures_and_macros.py -- DO NOT HAND-EDIT",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{\textbf{Complete canonical-audited bacterial evaluations (312-role ontology, monotone drug-local readout, clean 38-locus \textit{P.~aeruginosa} at batch size 64) and cross-kingdom KG-only controls.} All intervals use 20,000 paired cluster-bootstrap draws. Bold marks lowest Brier per panel.}",
        r"\label{tab:s16}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{@{}p{4.3cm}cccc@{}}",
        r"\toprule",
        r"\multicolumn{5}{@{}l}{\textbf{a. \textit{S.~aureus} canonical audited 312-role ontology suite (macro Brier [AUROC])}} \\",
        r"\midrule",
        r"Model & 5-st.\ 4D (1,287) & 5-st.\ 13D (1,296) & Saudi 11D (582) & Public 14D (2,574) \\",
        r"\midrule",
    ]
    sa_rows = [
        ("CausAMR-Monotone (full, cal.)", "v9_sio_do_audited_monotone_cal", True),
        ("CausAMR-Unrestricted (audited, cal.)", "v9_sio_do_audited_sio_cal", False),
        ("Graph-only (audited full, cal.)", "v9_sio_kg_only_audited_sio_cal", False),
        ("CausAMR-Monotone (NC, cal.)", "v9_sio_do_audited_monotone_no_curated_cal", False),
        ("Graph-only (audited NC, cal.)", "v9_sio_kg_only_audited_no_curated_cal", False),
        ("CARD RGI 6.0.8 filtered", "card_rgi_6_0_8_filtered", False),
        ("Null KG (sym-norm., cal.)", "v8_no_kg_symnorm_cal", False),
        ("L2-LR (sym., cal.)", "baseline_lr_sym_cal", False),
        ("Random forest (sym., cal.)", "baseline_rf_sym_cal", False),
        ("HistGradientBoosting (sym., cal.)", "baseline_hgb_sym_cal", False),
    ]
    for lbl, k, bold in sa_rows:
        r = sa["arms"][k]
        b4 = f"\\textbf{{{r['bl_4d']['brier']:.5f}}}" if bold else f"{r['bl_4d']['brier']:.5f}"
        b13 = f"\\textbf{{{r['bl_13d']['brier']:.5f}}}" if bold else f"{r['bl_13d']['brier']:.5f}"
        bsau = f"\\textbf{{{r['saudi11']['brier']:.5f}}}" if bold else f"{r['saudi11']['brier']:.5f}"
        bpub = f"\\textbf{{{r['pub14']['brier']:.5f}}}" if bold else f"{r['pub14']['brier']:.5f}"
        lines.append(
            f"{lbl} & {b4} [{r['bl_4d']['auroc']:.4f}] & {b13} [{r['bl_13d']['auroc']:.4f}] & "
            f"{bsau} [{r['saudi11']['auroc']:.4f}] & {bpub} [{r['pub14']['auroc']:.4f}] \\\\"
        )
    for grp_lbl, pfx in [
        ("Audited Shuffled (full, 5s mean)", "v9_sio_kg_only_audited_shuffled_s"),
        ("Audited Shuffled (NC, 5s mean)", "v9_sio_kg_only_audited_no_curated_shuffled_s"),
    ]:
        s4 = [sa["arms"][f"{pfx}{i}_cal"]["bl_4d"]["brier"] for i in range(5)]
        s13 = [sa["arms"][f"{pfx}{i}_cal"]["bl_13d"]["brier"] for i in range(5)]
        ssau = [sa["arms"][f"{pfx}{i}_cal"]["saudi11"]["brier"] for i in range(5)]
        spub = [sa["arms"][f"{pfx}{i}_cal"]["pub14"]["brier"] for i in range(5)]
        lines.append(
            f"{grp_lbl} & {np.mean(s4):.5f} [{min(s4):.3f}--{max(s4):.3f}] & "
            f"{np.mean(s13):.5f} [{min(s13):.3f}--{max(s13):.3f}] & "
            f"{np.mean(ssau):.5f} [{min(ssau):.3f}--{max(ssau):.3f}] & "
            f"{np.mean(spub):.5f} [{min(spub):.3f}--{max(spub):.3f}] \\\\"
        )
    # SA LC summary row if neural SA LC is present
    if "audited_causamr_monotone" in sa.get("lc", {}):
        lc_cells = []
        for arm, albl in [
            ("audited_causamr_monotone", "CausAMR-Mono"),
            ("audited_graph_only", "Graph-only"),
            ("null_kg_sym", "Null KG"),
            ("l2_lr", "L2-LR"),
            ("rf", "RF"),
        ]:
            if arm in sa["lc"] and "50" in sa["lc"][arm] and "100" in sa["lc"][arm]:
                a50 = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["50"]])
                a100 = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["100"]])
                a250 = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["250"]])
                lc_cells.append(f"{albl}: {a50:.3f} / {a100:.3f} / {a250:.3f}")
        lines.append(r"\midrule")
        lines.append(
            r"\multicolumn{5}{@{}p{15.8cm}}{\textit{Cluster-blocked 5-study 4D low-label AUROC ($N=50 / 100 / 250$):} "
            + "; ".join(lc_cells) + r".} \\"
        )

    # Part b: TB zero-shot subunit epistasis holdout (all 9 arms across all 4 views)
    zm = tb["zsub_metrics"]["BDQ"]
    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textbf{b. \textit{M.~tuberculosis} zero-shot subunit holdout (505 \textit{mmpL5}/\textit{S5} LoFs withheld; BDQ Brier)}} \\",
        r"\midrule",
        r"Model & All locus (885) & \textit{Rv0678} (645) & Double mut.\ (32) & Full OOF (12,015) \\",
        r"\midrule",
    ])
    for lbl, k, bold in [
        ("CausAMR-Monotone (full)", "causamr_monotone_full", True),
        ("Graph-only (full)", "graph_only_full", False),
        ("CausAMR-Monotone (NC)", "causamr_monotone_nc", False),
        ("CausAMR-Unrestricted (NC)", "causamr_full_nc", False),
        ("Asserted-only (NC, no Chains 1--6)", "asserted_circ_nc", False),
        ("Graph-only (NC)", "graph_only_nc", False),
        ("Null KG", "null_kg", False),
        ("L2-LR", "l2_lr", False),
        ("Random forest", "rf", False),
    ]:
        al = zm["all_locus"]["arms"][k]
        rv = zm["all_rv0678"]["arms"][k]
        dm = zm["double_mut"]["arms"][k]
        fo = zm["full_oof"]["arms"][k]
        fmt = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
        al_b = f"{al['brier']:.5f}"
        rv_b = f"{rv['brier']:.5f}"
        dm_b = f"{dm['brier']:.5f}"
        fo_b = f"{fo['brier']:.5f}"
        lines.append(
            f"{lbl} & {fmt(al_b)} ({al['auroc']:.4f}) & "
            f"{fmt(rv_b)} ({rv['auroc']:.4f}) & "
            f"{fmt(dm_b)} [{dm['fp05']}/32] & "
            f"{fmt(fo_b)} ({fo['auroc']:.4f}) \\\\"
        )

    # Part c: Clean 38-locus PA exact-ORF at batch size 64
    pa_a = pa["arms"]
    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textbf{c. Clean 38-locus exact-ORF \textit{P.~aeruginosa} at matched batch size 64 (CV-1387 13D and External-405 11D)}} \\",
        r"\midrule",
        r"Model & CV-1387 (AUROC) & Ext-405 Raw & Ext-405 OOF-Cal. & Ext-405 AUROC \\",
        r"\midrule",
    ])
    for lbl, k, bcv, bex in [
        ("CausAMR-Monotone (full)", "causamr_monotone_full", False, True),
        ("CausAMR-Monotone (NC)", "causamr_monotone_nc", True, False),
        ("CausAMR-Unrestricted (full)", "causamr_full", False, False),
        ("Graph-only (full)", "graph_only_full", False, False),
        ("Graph-only (NC)", "graph_only_nc", False, False),
        ("Asserted-only circuit (NC)", "asserted_circ_nc", False, False),
        ("CausAMR-Monotone (25\\% polyfilt)", "causamr_monotone_polyfilt", False, False),
        ("Null KG", "null_kg", False, False),
        ("L2-LR", "l2_lr", False, False),
        ("Random forest", "rf", False, False),
        ("HistGradientBoosting", "hgb", False, False),
    ]:
        r = pa_a[k]
        cv_s = f"\\textbf{{{r['cv13_brier']:.5f}}}" if bcv else f"{r['cv13_brier']:.5f}"
        cal_s = f"\\textbf{{{r['ext11_cal_brier']:.5f}}}" if bex else f"{r['ext11_cal_brier']:.5f}"
        lines.append(
            f"{lbl} & {cv_s} ({r['cv13_auroc']:.4f}) & {r['ext11_raw_brier']:.5f} & {cal_s} & {r['ext11_auroc']:.4f} \\\\"
        )
    sh_cv = [pa_a[f"graph_shuffled_s{i}"]["cv13_brier"] for i in range(5)]
    sh_raw = [pa_a[f"graph_shuffled_s{i}"]["ext11_raw_brier"] for i in range(5)]
    sh_cal = [pa_a[f"graph_shuffled_s{i}"]["ext11_cal_brier"] for i in range(5)]
    sh_auc = [pa_a[f"graph_shuffled_s{i}"]["ext11_auroc"] for i in range(5)]
    lines.append(
        f"Shuffled (5s mean [range]) & {np.mean(sh_cv):.5f} [{min(sh_cv):.3f}--{max(sh_cv):.3f}] & "
        f"{np.mean(sh_raw):.5f} & {np.mean(sh_cal):.5f} [{min(sh_cal):.3f}--{max(sh_cal):.3f}] & {np.mean(sh_auc):.4f} \\\\"
    )
    card_cv_s = f"{pa['card_filt']['cv']['brier']:.5f}" if "cv" in pa["card_filt"] else "--"
    lines.append(
        f"CARD RGI filtered / ARDaP~v2 & {card_cv_s} / {pa['ardap_v2']['cv']['brier']:.5f} & "
        f"{pa['card_filt']['ext11']['brier']:.5f} / {pa['ardap_v2']['ext11']['brier']:.5f} & -- & "
        f"{pa['card_filt']['ext11']['auroc']:.4f} / {pa['ardap_v2']['ext11']['auroc']:.4f} \\\\"
    )

    # Part d: Cross-kingdom KG-only controls (HIV-1 & S. cerevisiae) using verified macros from numbers.tex
    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textbf{d. Cross-kingdom KG-only controls (no biophysical circuit; 5-fold cluster-blocked CV)}} \\",
        r"\midrule",
        r"Cohort (endpoints) & CausAMR KG-only & Null KG & L2-LR / RF & Rule comparator \\",
        r"\midrule",
        r"HIV-1 (24D; $n=\numHIVN{}$) & \textbf{\numHIVFullBrier{}} (\numHIVFullAUROC{}) & \numHIVNoKGBrier{} (\numHIVNoKGAUROC{}) & \numHIVLRBrier{} (\numHIVLRAUROC{}) & Sierra \numHIVDBCalBrier{} (\numHIVDBRawAUROC{}) \\",
        r"HIV-1 (23D excl.\ CAB) & \numHIVNoCabFullAUROC{} AUROC & -- & -- & Sierra \numHIVNoCabHIVDBAUROC{} (\numHIVNoCabVsHIVDBDiff{}) \\",
        r"\textit{S.~cerevisiae} (10 cond.; \numFungiN{}) & \numFungiFullBrier{} (\numFungiFullAUROC{}) & \numFungiNoKGBrier{} (\numFungiNoKGAUROC{}) & \textbf{\numFungiRFBrier{}} (RF) & FungAMR \numFungiFungAMRAUROC{} (pos.\ \numFungiFungAMRPosAUROC{}) \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    text = "\n".join(lines)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"Wrote Table S16 -> {p}")


def main():
    ap = argparse.ArgumentParser(description="Build R12 figures, LaTeX macros, and Table S16 from verified JSON.")
    ap.add_argument("--causamr-dir", type=Path, default=SCRIPT_ROOT)
    ap.add_argument("--ismb-dir", type=Path, default=None, help="Optional secondary manuscript mirror directory.")
    args = ap.parse_args()

    causamr_root = args.causamr_dir.resolve()
    m = json.loads((causamr_root / "results/r12_verified_metrics.json").read_text())
    owl_m = json.loads((causamr_root / "results/r12_owl_compiler_method_eval.json").read_text())
    pa_aud = json.loads((causamr_root / "results/pa_38loci_v2_audit.json").read_text())

    macro_outs = [causamr_root / "paper/numbers_r12.tex"]
    fig2_outs = [causamr_root / "figures/fig2_external_transfer_and_scaling.pdf"]
    fig3_outs = [causamr_root / "figures/fig3_circuit_epistasis_and_pa.pdf"]
    s16_outs = [causamr_root / "paper/table_s16_r12_complete.tex"]
    if args.ismb_dir is not None:
        ismb = args.ismb_dir.resolve()
        macro_outs.append(ismb / "paper/numbers_r12.tex")
        fig2_outs.append(ismb / "figures/fig2_external_transfer_and_scaling.pdf")
        fig3_outs.append(ismb / "figures/fig3_circuit_epistasis_and_pa.pdf")
        s16_outs.append(ismb / "paper/table_s16_r12_complete.tex")

    write_r12_macros(m, owl_m, pa_aud, macro_outs)
    build_fig2(m, fig2_outs)
    build_fig3(m, fig3_outs)
    write_table_s16(m, s16_outs)


if __name__ == "__main__":
    main()

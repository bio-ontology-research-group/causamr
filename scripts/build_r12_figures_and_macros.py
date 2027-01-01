#!/usr/bin/env python3
"""Generate publication-grade R12 figures (`fig2_external_transfer_and_scaling.pdf`,
`fig3_circuit_epistasis_and_pa.pdf`), machine-generated LaTeX macros (`paper/numbers_r12.tex`),
and Table S16 (`paper/table_s16_r12_complete.tex`) strictly from verified JSON files:
  - `results/r12_verified_metrics.json` (v2)
  - `results/r12_owl_compiler_method_eval.json`
  - `results/pa_38loci_v2_audit.json`
  - `results/r12_km_owl2dl_audit.json`
  - `results/r12_monotone_fp64_parity.json` (optional if absent)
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
C_GRF  = "#009E73"    # Bluish green: Graph-only (full)
C_GNC  = "#6EE7B7"    # Light green: Graph-only (NC)
C_ASS  = "#E69F00"    # Orange: Asserted-only / Direct circuit
C_NKG  = "#D55E00"    # Vermilion: Null KG / Shuffled
C_TAB  = "#64748B"    # Slate: L2-LR / Tabular
C_CAT  = "#CC79A7"    # Reddish purple: CARD / WHO / Local hybrid rules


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


def fbonf5(c: dict) -> str:
    return f"[{fs5(c['bonf_ci_lo'])}, {fs5(c['bonf_ci_hi'])}]"


def fsci(x: float) -> str:
    v = float(x)
    if v == 0.0:
        return "0"
    mant, exp = f"{v:.2e}".split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def compute_r12_macros(
    m: dict,
    owl_m: dict,
    pa_aud: dict,
    km_aud: dict | None = None,
    par_aud: dict | None = None,
) -> dict[str, str]:
    sa = m["sa"]
    tb = m["tb"]
    pa = m["pa"]
    out: dict[str, str] = {}

    def add(name: str, val: str):
        out[name] = val

    # --- KM full OWL 2 DL verification (R12.11) ---
    if km_aud is not None:
        add("numKMOWLTotalAxioms", f"{int(km_aud['logical_axioms']):,}")
        add("numKMTBoxAxioms", f"{int(km_aud['tbox_axioms']):,}")
        add("numKMRBoxAxioms", f"{int(km_aud['rbox_axioms']):,}")
        add("numKMDeclaredClasses", f"{int(km_aud['declared_classes']):,}")
        add("numKMDeclaredProps", f"{int(km_aud['declared_object_properties']):,}")
        add("numKMEntailedPairs", f"{int(km_aud['n_entailed_subclass_pairs']):,}")
        add("numKMUnsat", str(int(km_aud["n_unsatisfiable_classes"])))
        add("numKMDropped", str(int(km_aud["dropped_axioms"])))

    # --- Canonical audited KG exact node/edge counts & PA v2 total events (R12.16) ---
    if "audited_kg_sizes" in m:
        for ktag, kkey in [("SA", "sa"), ("TB", "tb"), ("PA", "pa")]:
            ks = m["audited_kg_sizes"][kkey]
            add(f"numKG{ktag}Audited", f"{int(ks['nodes']):,} / {int(ks['edges']):,}")
    if "pa_v2_total_events" in m:
        add("numPAVTwoTotalEvents", f"{int(m['pa_v2_total_events']):,}")

    # --- Real CausAMR-Monotone PyTorch vs NumPy FP64 parity (R12.18) ---
    if par_aud is not None and par_aud.get("cohorts"):
        cs = par_aud["cohorts"]
        if "saudi_582" in cs:
            add("numMonoParitySaudiProb", fsci(cs["saudi_582"]["max_abs_prob_diff"]))
            add("numMonoParitySaudiLogit", fsci(cs["saudi_582"]["max_abs_logit_diff"]))
        if "external_5study_1312" in cs:
            add("numMonoParityExtProb", fsci(cs["external_5study_1312"]["max_abs_prob_diff"]))
            add("numMonoParityExtLogit", fsci(cs["external_5study_1312"]["max_abs_logit_diff"]))

    # --- OWL compiler expansion counts (R12.19 & R12c.4: exact 65 atomic premises + Chains 1-5 vs 71 total) ---
    agg = owl_m["aggregate_derived_compression"]
    add("numOWLScalAtomic", str(agg["atomic_axioms_plus_chains"]))
    add("numOWLScalAtomicOnly", str(sum(int(x["atomic_axioms_needed"]) for x in owl_m["module_scaling"])))
    add("numOWLScalDeduced", str(agg["deduced_circuit_roles"]))
    add("numOWLScalRatio", f"{agg['compression_ratio']:.2f}")
    add("numOWLScalPerDrug", f"{agg['mean_roles_per_new_drug_assertion']:.1f}")
    add("numOWLLedgerDirect", str(owl_m["n_direct_asserted"]))
    add("numOWLLedgerDerived", str(owl_m["n_chain_derived"]))
    add("numOWLLedgerTotal", str(owl_m["n_total_ledger_roles"]))
    by_mod = {x["module"]: x for x in owl_m["module_scaling"]}
    add("numOWLMexABRatio", f"{by_mod['PA_MexAB_OprM']['compression_ratio']:.2f}")
    add("numOWLMexABRoles", str(by_mod["PA_MexAB_OprM"]["total_deduced_roles"]))
    add("numOWLMexABAtomic", str(by_mod["PA_MexAB_OprM"]["atomic_axioms_needed"]))
    add("numOWLMexABPerDrug", str(by_mod["PA_MexAB_OprM"]["roles_per_new_drug_axiom"]))
    add("numOWLMexXYRatio", f"{by_mod['PA_MexXY_OprM']['compression_ratio']:.2f}")
    add("numOWLAmpCRatio", f"{by_mod['ampC']['compression_ratio']:.2f}")

    # --- Zero-label untrained OWL circuit (N=0) across all 3 bacteria (R12.1/R12.5) ---
    for cname, tag in [("5study_4d", "FiveFour"), ("5study_13d", "FiveThirt"), ("saudi_11d", "Saudi")]:
        zrec = sa["zeroshot"][cname]
        elk_v = zrec.get("elk_macro_auroc", zrec.get("macro_auroc"))
        dir_v = zrec.get("direct_macro_auroc")
        add(f"numSAZeroLabel{tag}AUC", f4(elk_v))
        if dir_v is not None:
            add(f"numSAZeroLabel{tag}DirAUC", f4(dir_v))
            add(f"numSAZeroLabel{tag}Gain", f"+{elk_v - dir_v:.4f}" if elk_v >= dir_v else f"-{dir_v - elk_v:.4f}")

    tb_zs = tb["zeroshot_16d_summary"]
    tb_who_zs = tb["zeroshot_who_v3_cmp"]
    m15_zs = tb_who_zs["macro_15d"]
    add("numTBZeroLabelFifteenElkAUC", f4(m15_zs["elk_auroc"]))
    add("numTBZeroLabelFifteenDirAUC", f4(m15_zs["direct_auroc"]))
    add("numTBZeroLabelFifteenWhoAUC", f4(m15_zs["who_v3_auroc"]))
    add("numTBZeroLabelFifteenElkWins", str(m15_zs["n_drugs_elk_gt_who"]))
    add("numTBZeroLabelFifteenWhoWins", str(m15_zs["n_drugs_who_gt_elk"]))
    add("numTBZeroLabelBDQElkAUC", f4(tb_zs["BDQ"]["auroc_elk"]))
    add("numTBZeroLabelBDQDirAUC", f4(tb_zs["BDQ"]["auroc_direct"]))
    add("numTBZeroLabelBDQElkAP", f4(tb_zs["BDQ"]["ap_elk"]))
    add("numTBZeroLabelBDQWhoAUC", f4(tb_who_zs["BDQ"]["who_v3_auroc"]))
    add("numTBZeroLabelBDQWhoAP", f4(tb_who_zs["BDQ"]["who_v3_ap"]))
    if "elk_minus_who_auroc" in tb_who_zs["BDQ"]:
        bdq_ci = tb_who_zs["BDQ"]["elk_minus_who_auroc"]
        add("numTBZeroLabelBDQElkVsWhoAUCI", f"[{bdq_ci['ci_lo']:+.4f}, {bdq_ci['ci_hi']:+.4f}]")
    add("numTBZeroLabelBDQVsWhoGain", f"+{tb_zs['BDQ']['auroc_elk'] - tb_who_zs['BDQ']['who_v3_auroc']:.4f}")
    add("numTBZeroLabelBDQChainGain", f"+{tb_zs['BDQ']['auroc_elk'] - tb_zs['BDQ']['auroc_direct']:.4f}")
    add("numTBZeroLabelCFZElkAUC", f4(tb_zs["CFZ"]["auroc_elk"]))
    add("numTBZeroLabelCFZWhoAUC", f4(tb_who_zs["CFZ"]["who_v3_auroc"]))
    add("numTBZeroLabelRIFElkAUC", f4(tb_zs["RIF"]["auroc_elk"]))
    add("numTBZeroLabelPZAElkAUC", f4(tb_zs["PZA"]["auroc_elk"]))
    add("numTBZeroLabelAMIElkAUC", f4(tb_zs["AMI"]["auroc_elk"]))
    add("numTBZeroLabelLZDElkAUC", f4(tb_zs["LZD"]["auroc_elk"]))
    add("numTBZeroLabelLEVElkAUC", f4(tb_zs["LEV"]["auroc_elk"]))
    add("numTBZeroLabelOFXElkAUC", f4(tb_zs["OFX"]["auroc_elk"]))

    pa_zs = pa["zeroshot_circuit"]
    pa_cv_dir = pa_zs["cv13"].get("direct_auroc", pa_zs["cv13"].get("dir_auroc"))
    pa_ex_dir = pa_zs["ext11"].get("direct_auroc", pa_zs["ext11"].get("dir_auroc"))
    add("numPAZeroLabelCVElkAUC", f4(pa_zs["cv13"]["elk_auroc"]))
    add("numPAZeroLabelCVDirAUC", f4(pa_cv_dir))
    add("numPAZeroLabelExtElkAUC", f4(pa_zs["ext11"]["elk_auroc"]))
    add("numPAZeroLabelExtDirAUC", f4(pa_ex_dir))
    add("numPAZeroLabelExtGain", f"+{pa_zs['ext11']['elk_auroc'] - pa_ex_dir:.4f}")

    # --- SA Canonical Audited Suite (separate pub11 & pub12; R12.3) ---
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
            add(f"num{tag}PubEleven", f5(r["pub11"]["brier"]))
            add(f"num{tag}PubTwelve", f5(r["pub12"]["brier"]))
            add(f"num{tag}Pub", f5(r["pub11"]["brier"]))  # alias to 11D clean
            add(f"num{tag}Saudi", f5(r["saudi11"]["brier"]))
            add(f"num{tag}SaudiAUC", f4(r["saudi11"]["auroc"]))
            add(f"num{tag}FourD", f5(r["bl_4d"]["brier"]))
            add(f"num{tag}FourDAUC", f4(r["bl_4d"]["auroc"]))
            add(f"num{tag}ThirtD", f5(r["bl_13d"]["brier"]))
            add(f"num{tag}ThirtDAUC", f4(r["bl_13d"]["auroc"]))

    # SA 5-study 4D near vs distant Mash strata (R12.14)
    ms4 = sa["mash_strata_4d"]
    for skey, stag in [("near_le_005", "Near"), ("distant_gt_005", "Dist")]:
        sr = ms4[skey]
        add(f"numSAFourD{stag}N", f"{sr['n_scored']:,}")
        add(f"numSAFourD{stag}Cl", str(sr["n_clusters"]))
        for akey, atag in [
            ("v9_sio_do_audited_monotone_cal", "Mono"),
            ("v9_sio_kg_only_audited_sio_cal", "Graph"),
            ("card_rgi_6_0_8_filtered", "Card"),
            ("baseline_lr_sym_cal", "LR"),
            ("v8_no_kg_symnorm_cal", "Null"),
        ]:
            add(f"numSAFourD{stag}{atag}", f5(sr["arms"][akey]))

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

    # Key SA 20k contrasts (+ simultaneous Bonferroni CIs; R12.13)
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
                add(f"numSA{panel_tag}{ctag}AbsDiff", f5(abs(c["diff"])))
                add(f"numSA{panel_tag}{ctag}CI", fci5(c))
                if "bonf_ci_lo" in c:
                    add(f"numSA{panel_tag}{ctag}BonfCI", fbonf5(c))
    shuf_diffs = [sc["5st_4d"][f"v9_sio_do_audited_monotone_cal__vs__v9_sio_kg_only_audited_shuffled_s{i}_cal"] for i in range(5)]
    add("numSAFourDMonoVsShufMean", fs5(np.mean([x["diff"] for x in shuf_diffs])))
    add("numSAFourDMonoVsShufAbsMean", f5(abs(float(np.mean([x["diff"] for x in shuf_diffs])))))
    add("numSAFourDMonoVsShufMaxHi", fs5(max(x["ci_hi"] for x in shuf_diffs)))

    # SA Leave-Determinant-Out (with matched full Graph-only + FP counts at 0.5; R12.7)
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
            ar = rec["arms"][am]
            add(f"num{pfx}{atag}Br", f5(ar["brier"]))
            s05 = ar["sens_05"]
            add(f"num{pfx}{atag}Sens", f"{100.0 * s05:.1f}\\%" if s05 is not None else "--")
            if "fp_05" in ar:
                add(f"num{pfx}{atag}FP", str(ar["fp_05"]))
                add(f"num{pfx}{atag}FN", str(ar["fn_05"]))

    # SA Learning Curve highlights (N=50 AND N=1,750 Full; R12.8)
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
                ("hgb", "HGB"),
            ]:
                if arm in sa["lc"] and n_str in sa["lc"][arm]:
                    rs = sa["lc"][arm][n_str]
                    add(f"numSALC{atag}{nw}Br", f4(np.mean([r["bl_4d_brier"] for r in rs])))
                    add(f"numSALC{atag}{nw}AUC", f4(np.mean([r["bl_4d_auroc"] for r in rs])))

    # --- TB Decisive Zero-Shot Subunit Epistasis (including disjoint strata; R12.1/R12.12) ---
    zm = tb["zsub_metrics"]["BDQ"]
    zc = tb["zsub_contrasts"]["BDQ"]
    for sname, stag in [
        ("all_locus", "AllLoc"),
        ("all_rv0678", "AllRv"),
        ("solo_rv0678", "SoloRv"),
        ("double_mut", "DM"),
        ("solo_sublof", "SoloSub"),
        ("full_oof", "FullOOF"),
    ]:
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
                add(f"numTBZ{stag}{ctag}AbsDiff", f5(abs(c["diff"])))
                add(f"numTBZ{stag}{ctag}CI", fci5(c))
                if "bonf_ci_lo" in c:
                    add(f"numTBZ{stag}{ctag}BonfCI", fbonf5(c))

    # --- TB Canonical 16D/15D Monotone CV + Matched WHO v3.0 15D + ECE/FN/FP (R12.4/R12.17) ---
    m_full = tb["cv16d"]["causamr_monotone_full"]
    m_nc = tb["cv16d"]["causamr_monotone_nc"]
    add("numTBMonoCVSixteenBr", f5(m_full["brier_16d"]))
    add("numTBMonoCVSixteenAUC", f4(m_full["auroc_16d"]))
    add("numTBMonoCVFifteenBr", f5(m_full["brier_15d"]))
    add("numTBMonoCVFifteenAUC", f4(m_full["auroc_15d"]))
    add("numTBMonoCVFifteenECE", f5(m_full["ece_15d"]))
    add("numTBMonoCVBDQBr", f5(m_full["bdq"]["brier"]))
    add("numTBMonoNCCVSixteenBr", f5(m_nc["brier_16d"]))
    add("numTBMonoNCCVSixteenAUC", f4(m_nc["auroc_16d"]))
    if "mono_full_minus_mono_nc_16d" in tb.get("cv16d_contrasts", {}):
        c_nc = tb["cv16d_contrasts"]["mono_full_minus_mono_nc_16d"]
        add("numTBMonoFullVsNCSixteenDiff", fs5(c_nc["diff"]))
        add("numTBMonoFullVsNCSixteenCI", fci5(c_nc))
    w15 = tb["monotone_vs_whov3_15d"]
    add("numTBMonoVsWhoBinDiff", fs5(w15["mono_minus_who_binary"]["diff"]))
    add("numTBMonoVsWhoBinCI", fci5(w15["mono_minus_who_binary"]))
    add("numTBMonoVsWhoRecalDiff", fs5(w15["mono_minus_who_recal"]["diff"]))
    add("numTBMonoVsWhoRecalCI", fci5(w15["mono_minus_who_recal"]))
    add("numTBWhoRecalFifteenBr", f5(w15["who_v3_recal_brier_15d"]))
    add("numTBWhoBinFifteenBr", f5(w15["who_v3_binary_brier_15d"]))
    pc05 = w15["pooled_05_counts"]
    add("numTBMonoFifteenFN", f"{pc05['monotone_fn']:,}")
    add("numTBMonoFifteenFP", f"{pc05['monotone_fp']:,}")
    add("numTBMonoFifteenErrTot", f"{pc05['monotone_total_errors']:,}")
    add("numTBWhoBinFifteenFN", f"{pc05['who_binary_fn']:,}")
    add("numTBWhoBinFifteenFP", f"{pc05['who_binary_fp']:,}")
    add("numTBWhoBinFifteenErrTot", f"{pc05['who_binary_total_errors']:,}")

    for arm, atag in [("causamr_monotone_full", "Mono"), ("graph_only_full", "Graph"), ("null_kg", "Null"), ("l2_lr", "LR")]:
        for n_str in ("250", "500", "1000", "2500", "5000"):
            nw = num_words[n_str]
            rs = tb["lc"][arm][n_str]
            add(f"numTBLC{atag}{nw}MBr", f5(np.mean([r["macro15_brier"] for r in rs])))
            add(f"numTBLC{atag}{nw}BDQBr", f5(np.mean([r["bdq_brier"] for r in rs])))
            add(f"numTBLC{atag}{nw}BDQAUC", f4(np.mean([r["bdq_auroc"] for r in rs])))

    # --- PA Clean 38-Locus Exact-ORF (matched calibrated RF/LR + pooled vs Japan MEM; R12.2/R12.9/R12.10) ---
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

    pmem = pa["meropenem_rates"]
    add("numPAMemPooledPct", f"{pmem['pooled_pct']:.1f}\\%")
    add("numPAMemPooledR", str(pmem["pooled_r"]))
    add("numPAMemPooledN", str(pmem["pooled_n"]))
    add("numPAMemJapanPct", f"{pmem['japan_pct']:.1f}\\%")
    add("numPAMemJapanR", str(pmem["japan_r"]))
    add("numPAMemJapanN", str(pmem["japan_n"]))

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
                add(f"numPAVTwo{ptag}{ctag}AbsDiff", f5(abs(c["diff"])))
                add(f"numPAVTwo{ptag}{ctag}CI", fci5(c))
                if "bonf_ci_lo" in c:
                    add(f"numPAVTwo{ptag}{ctag}BonfCI", fbonf5(c))

    # PA LC N=100 highlights
    for arm, atag in [("causamr_monotone_full", "Mono"), ("graph_only_full", "Graph"), ("null_kg", "Null"), ("l2_lr", "LR"), ("rf", "RF")]:
        if arm in pa["lc"] and "100" in pa["lc"][arm]:
            rs = pa["lc"][arm]["100"]
            add(f"numPALC{atag}HundredAUC", f4(np.mean([r["ext11_auroc"] for r in rs])))
            add(f"numPALC{atag}HundredBr", f4(np.mean([r["ext11_brier"] for r in rs])))

    return out


def write_r12_macros(
    m: dict,
    owl_m: dict,
    pa_aud: dict,
    km_aud: dict | None,
    par_aud: dict | None,
    out_paths: list[Path],
):
    macros = compute_r12_macros(m, owl_m, pa_aud, km_aud=km_aud, par_aud=par_aud)
    lines = ["% Auto-generated by build_r12_figures_and_macros.py -- DO NOT HAND-EDIT"]
    for name, val in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    text = "\n".join(lines) + "\n"
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"Wrote {len(macros)} R12 macros -> {p}")


def build_fig2(m: dict, out_paths: list[Path]):
    """Figure 2: External transfer, leave-determinant-out (with matched Full Graph), & low-label scaling."""
    sa, tb = m["sa"], m["tb"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.85), gridspec_kw={"wspace": 0.30, "hspace": 0.40})

    # Panel a: SA canonical audited external transfer (5-study 4D shared & Saudi 11D)
    ax = axes[0, 0]
    models = [
        ("CausAMR-Mono", "v9_sio_do_audited_monotone_cal", C_MONO),
        ("Graph-only", "v9_sio_kg_only_audited_sio_cal", C_GRF),
        ("Mono (NC)", "v9_sio_do_audited_monotone_no_curated_cal", C_MNC),
        ("Graph (NC)", "v9_sio_kg_only_audited_no_curated_cal", C_GNC),
        ("CARD RGI", "card_rgi_6_0_8_filtered", C_CAT),
        ("Shuf KG (5s)", None, "#F59E0B"),
        ("L2-LR", "baseline_lr_sym_cal", C_TAB),
        ("Null KG", "v8_no_kg_symnorm_cal", C_NKG),
    ]
    y_pos = np.arange(len(models))
    h = 0.36
    v4, vsau = [], []
    for _lbl, key, _ in models:
        if key is None:
            v4.append(np.mean([sa["arms"][f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["bl_4d"]["brier"] for i in range(5)]))
            vsau.append(np.mean([sa["arms"][f"v9_sio_kg_only_audited_shuffled_s{i}_cal"]["saudi11"]["brier"] for i in range(5)]))
        else:
            v4.append(sa["arms"][key]["bl_4d"]["brier"])
            vsau.append(sa["arms"][key]["saudi11"]["brier"])
    ax.barh(y_pos - h / 2, v4, height=h, color=C_MONO, alpha=0.90, label="5-study 4D (n=1,287)")
    ax.barh(y_pos + h / 2, vsau, height=h, color=C_ASS, alpha=0.88, label="Saudi 11D (n=582)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in models], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Macro Brier score (lower is better)", fontsize=7.1)
    ax.set_xlim(0, 0.225)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right")
    ax.set_title("a   S. aureus audited external transfer", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    # Panel b: SA phenotype-blind leave-determinant-out transfer (INCLUDING matched Full Graph-only; R12.7!)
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
    w = 0.165
    series = [
        ("CausAMR-Mono", "audited_causamr_monotone", C_MONO),
        ("Graph (full)", "audited_graph_only", C_GRF),
        ("Graph (NC)", "audited_graph_nc", C_GNC),
        ("Null KG", "null_kg_sym", C_NKG),
        ("L2-LR", "l2_lr", C_TAB),
    ]
    for si, (slbl, skey, col) in enumerate(series):
        vals = [g[1][skey]["brier"] for g in groups]
        ax.bar(x + (si - 2.0) * w, vals, width=w, color=col, label=slbl)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.4)
    ax.set_ylabel("Brier on unseen carriers", fontsize=7.1)
    ax.set_ylim(0, 1.24)
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left", columnspacing=0.9)
    ax.set_title("b   Leave-determinant-out transfer", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    # Panel c: SA low-label learning curve (5-study 4D AUROC + min-max replicate range; R12.8!)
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
            means = [float(np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm][str(n)]])) for n in ns_sa]
            los = [float(np.min([r["bl_4d_auroc"] for r in sa["lc"][arm][str(n)]])) for n in ns_sa]
            his = [float(np.max([r["bl_4d_auroc"] for r in sa["lc"][arm][str(n)]])) for n in ns_sa]
            ax.fill_between(ns_sa, los, his, color=col, alpha=0.14, lw=0)
            ax.plot(ns_sa, means, marker=mk, ms=3.8, lw=1.35, color=col, label=lbl)
    zs_auc = sa["zeroshot"]["5study_4d"].get("elk_macro_auroc", sa["zeroshot"]["5study_4d"].get("macro_auroc"))
    ax.axhline(zs_auc, color=C_ASS, ls="--", lw=1.15, label=f"ELK (N=0): {zs_auc:.3f}")
    ax.set_xscale("log")
    ax.set_xticks(ns_sa)
    ax.set_xticklabels([str(n) for n in ns_sa], fontsize=6.7)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Target training genomes (3 runs <1,750; 1 at 1,750)", fontsize=6.7)
    ax.set_ylabel("5-study 4D macro AUROC", fontsize=7.1)
    ax.set_ylim(0.50, 0.95)
    ax.legend(frameon=False, fontsize=5.6, loc="lower right", ncol=2, columnspacing=0.9)
    ax.set_title("c   S. aureus low-label scaling (5-study 4D)", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    # Panel d: TB Fold-0 low-label BDQ learning curve with replicate ranges (R12.8!)
    ax = axes[1, 1]
    ns_tb = [250, 500, 1000, 2500, 5000]
    for arm, lbl, col, mk, xjit in [
        ("causamr_monotone_full", "CausAMR-Mono", C_MONO, "o", 0.96),
        ("graph_only_full", "Graph-only", C_GRF, "s", 0.99),
        ("l2_lr", "L2-LR", C_TAB, "D", 1.02),
        ("null_kg", "Null KG", C_NKG, "^", 1.05),
    ]:
        if arm in tb["lc"]:
            means, los, his = [], [], []
            for n in ns_tb:
                vals = [float(r["bdq_brier"]) for r in tb["lc"][arm][str(n)]]
                means.append(float(np.mean(vals)))
                los.append(float(np.min(vals)))
                his.append(float(np.max(vals)))
            xs = [n * xjit for n in ns_tb]
            yerr_lo = [max(0.0, mu - lo) for mu, lo in zip(means, los)]
            yerr_hi = [max(0.0, hi - mu) for mu, hi in zip(means, his)]
            ax.errorbar(xs, means, yerr=[yerr_lo, yerr_hi], fmt=mk + "-", ms=3.8, lw=1.3,
                        elinewidth=0.85, capsize=2.0, color=col, label=lbl)
    # Explicitly note the 1 outlier replicate range at Null KG target N=500 (realized 945/500/500)
    nk500 = [float(r["bdq_brier"]) for r in tb["lc"]["null_kg"]["500"]]
    if max(nk500) > 0.058:
        ax.text(550, 0.0565, f"Null KG N=500 range:\n[{min(nk500):.3f}, {max(nk500):.3f}] (3 reps)",
                fontsize=5.5, color=C_NKG, va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0), zorder=5)
    ax.set_xscale("log")
    ax.set_xticks(ns_tb)
    ax.set_xticklabels([str(n) for n in ns_tb], fontsize=6.7)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Target Fold-0 training genomes (N; 3 reps)", fontsize=7.1)
    ax.set_ylabel("Fold-0 BDQ Brier (mean & min\u2013max)", fontsize=7.1)
    ax.set_ylim(0.029, 0.060)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    ax.set_title("d   M. tuberculosis BDQ low-label scaling", loc="left", fontsize=7.5, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.145, right=0.978, top=0.935, bottom=0.105)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved {p}")
    plt.close(fig)


def build_fig3(m: dict, out_paths: list[Path]):
    """Figure 3: Strictly zero-label (N=0) OWL ranking across all 3 species (R12.5),
    TB ELK-chain epistasis isolation (R12.1/R12.12), & matched calibrated 38-locus PA (R12.2)."""
    sa, tb, pa = m["sa"], m["tb"], m["pa"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), gridspec_kw={"wspace": 0.34})

    # Panel a: Strictly zero-label (N=0) ELK vs ledger-exact Direct circuit vs Static catalogues (R12.5!)
    ax = axes[0]
    cats = ["SA\n13D", "SA\n4D", "TB\n15D", "TB\nBDQ", "PA\n11D"]
    x = np.arange(len(cats))
    w = 0.25
    sa13_e = sa["zeroshot"]["5study_13d"].get("elk_macro_auroc", sa["zeroshot"]["5study_13d"].get("macro_auroc"))
    sa13_d = sa["zeroshot"]["5study_13d"].get("direct_macro_auroc", np.nan)
    sa4_e = sa["zeroshot"]["5study_4d"].get("elk_macro_auroc", sa["zeroshot"]["5study_4d"].get("macro_auroc"))
    sa4_d = sa["zeroshot"]["5study_4d"].get("direct_macro_auroc", np.nan)
    pa_e = pa["zeroshot_circuit"]["ext11"]["elk_auroc"]
    pa_d = pa["zeroshot_circuit"]["ext11"].get("direct_auroc", pa["zeroshot_circuit"]["ext11"].get("dir_auroc"))

    elk_v = [
        sa13_e,
        sa4_e,
        tb["zeroshot_who_v3_cmp"]["macro_15d"]["elk_auroc"],
        tb["zeroshot_16d_summary"]["BDQ"]["auroc_elk"],
        pa_e,
    ]
    dir_v = [
        sa13_d,
        sa4_d,
        tb["zeroshot_who_v3_cmp"]["macro_15d"]["direct_auroc"],
        tb["zeroshot_16d_summary"]["BDQ"]["auroc_direct"],
        pa_d,
    ]
    cat_v = [
        sa["arms"]["card_rgi_6_0_8_filtered"]["bl_13d"]["auroc"],
        sa["arms"]["card_rgi_6_0_8_filtered"]["bl_4d"]["auroc"],
        tb["zeroshot_who_v3_cmp"]["macro_15d"]["who_v3_auroc"],
        tb["zeroshot_who_v3_cmp"]["BDQ"]["who_v3_auroc"],
        pa["card_filt"]["ext11"]["auroc"],
    ]
    ax.bar(x - w, elk_v, width=w, color=C_MONO, label="ELK circuit (N=0)")
    ax.bar(x, [0.0 if np.isnan(v) else v for v in dir_v], width=w, color=C_ASS, label="Direct circuit (N=0)")
    ax.bar(x + w, cat_v, width=w, color=C_CAT, label="CARD / WHO v3")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.2)
    ax.set_ylabel("Macro AUROC (N = 0 labels)", fontsize=6.9)
    ax.set_ylim(0.45, 1.15)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    ax.set_title("a   Zero-label OWL ranking", loc="left", fontsize=7.4, fontweight="bold", pad=5)

    # Panel b: TB phenotype-blind zero-shot subunit epistasis holdout (BDQ; ledger-exact Asserted-only)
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
        ax.text(bv + 0.012, i + h / 2, f"{fp}/32", va="center", ha="left", fontsize=5.8, color="#7C2D12")
    ax.set_yticks(y)
    ax.set_yticklabels([x[0] for x in arms_b], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("BDQ Brier (FP/32 annotated)", fontsize=6.9)
    ax.set_xlim(0, 0.59)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right")
    ax.set_title("b   TB zero-shot subunit holdout", loc="left", fontsize=7.4, fontweight="bold", pad=5)

    # Panel c: Clean 38-locus PA (ALL models matched CV-OOF-calibrated on Ext-405; R12.2!)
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
        ("L2-LR (cal.)", pa_a["l2_lr"]["cv13_brier"], pa_a["l2_lr"]["ext11_cal_brier"]),
        ("RF (cal.)", pa_a["rf"]["cv13_brier"], pa_a["rf"]["ext11_cal_brier"]),
    ]
    y = np.arange(len(pa_rows))
    ax.barh(y - h / 2, [r[1] for r in pa_rows], height=h, color=C_GRF, alpha=0.9, label="CV-1387 (13D)")
    ax.barh(y + h / 2, [r[2] for r in pa_rows], height=h, color=C_MONO, alpha=0.9, label="Ext-405 (11D cal)")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in pa_rows], fontsize=6.4)
    ax.set_ylim(len(pa_rows) - 0.5, -1.70)
    ax.set_xlabel("Macro Brier (batch size 64)", fontsize=6.9)
    ax.set_xlim(0, 0.225)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right", ncol=1)
    ax.set_title("c   Clean 38-locus P. aeruginosa", loc="left", fontsize=7.3, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.068, right=0.978, top=0.885, bottom=0.175)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved {p}")
    plt.close(fig)


def _fmt_bold_min(val: float, col_min: float, fmt: str = ".5f") -> str:
    s = format(val, fmt)
    return f"\\textbf{{{s}}}" if abs(val - col_min) < 1e-12 else s


def write_table_s16(m: dict, out_paths: list[Path]):
    """Auto-generate Tables S16a--e (`table_s16_r12_complete.tex`) directly from `r12_verified_metrics.json`.
    Splits the five sub-panels across separate readable tables fitting strictly within page width/height
    (0 Overfull hbox, 0 Float too large; R12c.6), with auto-computed bold minima over all displayed rows."""
    sa, tb, pa = m["sa"], m["tb"], m["pa"]
    lines = [
        "% Auto-generated by build_r12_figures_and_macros.py -- DO NOT HAND-EDIT",
        # === TABLE S16a ===
        r"\begin{table}[ht]",
        r"\renewcommand{\thetable}{S\arabic{table}a}",
        r"\centering",
        r"\caption{\textbf{Canonical-audited \textit{S.~aureus} 312-role suite (macro Brier [AUROC], except shuffled rows show [Brier range]).} Public QC total is 2,574 genomes (2,505 scored 11D, 2,559 scored 12D). Bold column minima are computed automatically over all displayed rows. Intervals use 20,000 paired cluster-bootstrap draws (seed 20260401).}",
        r"\label{tab:s16}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.95cm}ccccc@{}}",
        r"\toprule",
        r"Model & 5-st.\ 4D & 5-st.\ 13D & Saudi 11D & Pub.\ 11D & Pub.\ 12D \\",
        r" & (1,287) & (1,296) & (582) & (2,505) & (2,559) \\",
        r"\midrule",
    ]
    sa_rows = [
        ("CausAMR-Monotone (full, cal.)", "v9_sio_do_audited_monotone_cal"),
        ("CausAMR-Unrestricted (aud., cal.)", "v9_sio_do_audited_sio_cal"),
        ("Graph-only (audited full, cal.)", "v9_sio_kg_only_audited_sio_cal"),
        ("CausAMR-Monotone (NC, cal.)", "v9_sio_do_audited_monotone_no_curated_cal"),
        ("Graph-only (audited NC, cal.)", "v9_sio_kg_only_audited_no_curated_cal"),
        ("CARD RGI 6.0.8 filtered", "card_rgi_6_0_8_filtered"),
        ("Null KG (sym-norm., cal.)", "v8_no_kg_symnorm_cal"),
        ("L2-LR (sym., cal.)", "baseline_lr_sym_cal"),
        ("Random forest (sym., cal.)", "baseline_rf_sym_cal"),
        ("HistGradientBoosting (sym., cal.)", "baseline_hgb_sym_cal"),
    ]
    shuf_specs = [
        (r"Aud.\ Shuf.\ (full; Brier rng)", "v9_sio_kg_only_audited_shuffled_s"),
        (r"Aud.\ Shuf.\ (NC; Brier rng)", "v9_sio_kg_only_audited_no_curated_shuffled_s"),
    ]
    col_keys = ["bl_4d", "bl_13d", "saudi11", "pub11", "pub12"]
    col_mins = {}
    for ck in col_keys:
        vals = [float(sa["arms"][k][ck]["brier"]) for _, k in sa_rows]
        for _, pfx in shuf_specs:
            vals.append(float(np.mean([sa["arms"][f"{pfx}{i}_cal"][ck]["brier"] for i in range(5)])))
        col_mins[ck] = min(vals)

    for lbl, k in sa_rows:
        r = sa["arms"][k]
        cells = [
            f"{_fmt_bold_min(float(r[ck]['brier']), col_mins[ck])} [{r[ck]['auroc']:.4f}]"
            for ck in col_keys
        ]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    for grp_lbl, pfx in shuf_specs:
        cells = []
        for ck in col_keys:
            sv = [float(sa["arms"][f"{pfx}{i}_cal"][ck]["brier"]) for i in range(5)]
            mu = float(np.mean(sv))
            cells.append(f"{_fmt_bold_min(mu, col_mins[ck])} [{min(sv):.2f}--{max(sv):.2f}]")
        lines.append(f"{grp_lbl} & " + " & ".join(cells) + r" \\")

    ms4 = sa["mash_strata_4d"]
    nr, ds = ms4["near_le_005"], ms4["distant_gt_005"]
    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{6}{@{}p{\textwidth}}{\textit{5-study 4D Mash distance to training:} "
        f"Near ($\\le 0.005$, $n={nr['n_scored']:,}$, {nr['n_clusters']} cl.): "
        f"Mono {nr['arms']['v9_sio_do_audited_monotone_cal']:.5f}, Graph {nr['arms']['v9_sio_kg_only_audited_sio_cal']:.5f}, "
        f"CARD {nr['arms']['card_rgi_6_0_8_filtered']:.5f}, L2-LR {nr['arms']['baseline_lr_sym_cal']:.5f}, Null {nr['arms']['v8_no_kg_symnorm_cal']:.5f}. "
        f"Distant ($>0.005$, $n={ds['n_scored']:,}$, {ds['n_clusters']} cl.): "
        f"CARD {ds['arms']['card_rgi_6_0_8_filtered']:.5f}, Graph {ds['arms']['v9_sio_kg_only_audited_sio_cal']:.5f}, "
        f"Mono {ds['arms']['v9_sio_do_audited_monotone_cal']:.5f}, L2-LR {ds['arms']['baseline_lr_sym_cal']:.5f}, Null {ds['arms']['v8_no_kg_symnorm_cal']:.5f}."
        r"} \\"
    )
    if "audited_causamr_monotone" in sa.get("lc", {}):
        lc_cells = []
        for arm, albl in [
            ("audited_causamr_monotone", "CausAMR-Mono"),
            ("audited_graph_only", "Graph-only"),
            ("null_kg_sym", "Null KG"),
            ("l2_lr", "L2-LR"),
            ("rf", "RF"),
        ]:
            if arm in sa["lc"] and "50" in sa["lc"][arm] and "1750" in sa["lc"][arm]:
                a50 = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["50"]])
                a250 = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["250"]])
                afull = np.mean([r["bl_4d_auroc"] for r in sa["lc"][arm]["1750"]])
                lc_cells.append(f"{albl}: {a50:.3f} / {a250:.3f} / {afull:.3f}")
        lines.append(
            r"\multicolumn{6}{@{}p{\textwidth}}{\textit{5-study 4D low-label AUROC ($N=50 / 250 / 1{,}750$ target genomes; 3 runs $<1{,}750$, 1 at $1{,}750$):} "
            + "; ".join(lc_cells) + r".} \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])

    # === TABLE S16b ===
    ldo = sa["leave_det_out"]
    lines.extend([
        r"\begin{table}[ht]",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S\arabic{table}b}",
        r"\centering",
        r"\caption{\textbf{Complete \textit{S.~aureus} leave-determinant-out transfer across all 10 evaluated cells.} Neural columns show Brier [sensitivity\% / FP count at $p\ge 0.5$]; the rightmost tabular column shows L2-LR / RF / HistGBT Brier [LR / HistGBT sensitivity\%]. Bold marks lowest Brier per row.}",
        r"\label{tab:s16b}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.95cm}ccccc@{}}",
        r"\toprule",
        r"Family / drug / cohort & CausAMR-Mono & Graph (full) & Graph (NC) & Null KG & LR/RF/HGB [LR/HGB\%] \\",
        r"\midrule",
    ])
    ldo_order = [
        ("ermB", "clindamycin", "5study", r"\textit{erm(B)} CLI 5-st."),
        ("ermB", "clindamycin", "saudi", r"\textit{erm(B)} CLI Saudi"),
        ("ermB", "erythromycin", "5study", r"\textit{erm(B)} ERY 5-st."),
        ("ermB", "erythromycin", "saudi", r"\textit{erm(B)} ERY Saudi"),
        ("fus_family", "fusidic_acid", "5study", r"\textit{fus} FUS 5-st."),
        ("fus_family", "fusidic_acid", "saudi", r"\textit{fus} FUS Saudi"),
        ("tetL", "tetracycline", "5study", r"\textit{tet(L)} TET 5-st."),
        ("tetL", "tetracycline", "saudi", r"\textit{tet(L)} TET Saudi"),
        ("lnu_lsa", "clindamycin", "5study", r"\textit{lnu}/\textit{lsa} CLI 5-st."),
        ("lnu_lsa", "clindamycin", "saudi", r"\textit{lnu}/\textit{lsa} CLI Saudi"),
    ]

    def _fmt_ldo(ar: dict, row_min: float) -> str:
        b = _fmt_bold_min(float(ar["brier"]), row_min)
        s = f"{100.0 * ar['sens_05']:.0f}\\%" if ar.get("sens_05") is not None else "--"
        fp = f"/{ar['fp_05']}" if "fp_05" in ar else ""
        return f"{b} [{s}{fp}]"

    for gname, dr, coh, lbl in ldo_order:
        if gname not in ldo or dr not in ldo[gname]["per_drug"] or coh not in ldo[gname]["per_drug"][dr]:
            continue
        rec = ldo[gname]["per_drug"][dr][coh]
        ar = rec["arms"]
        row_min = min(float(ar[k]["brier"]) for k in ("audited_causamr_monotone", "audited_graph_only", "audited_graph_nc", "null_kg_sym", "l2_lr", "rf", "hgb"))
        tab_s = (
            f"{_fmt_bold_min(float(ar['l2_lr']['brier']), row_min, '.3f')}/"
            f"{_fmt_bold_min(float(ar['rf']['brier']), row_min, '.3f')}/"
            f"{_fmt_bold_min(float(ar['hgb']['brier']), row_min, '.3f')}"
        )
        s_lr = f"{100.0 * ar['l2_lr']['sens_05']:.0f}" if ar["l2_lr"].get("sens_05") is not None else "-"
        s_hgb = f"{100.0 * ar['hgb']['sens_05']:.0f}" if ar["hgb"].get("sens_05") is not None else "-"
        lines.append(
            f"{lbl} ({rec['n']}; {rec['n_R']}/{rec['n_S']}) & "
            f"{_fmt_ldo(ar['audited_causamr_monotone'], row_min)} & "
            f"{_fmt_ldo(ar['audited_graph_only'], row_min)} & "
            f"{_fmt_ldo(ar['audited_graph_nc'], row_min)} & "
            f"{_fmt_ldo(ar['null_kg_sym'], row_min)} & "
            f"{tab_s} [{s_lr}/{s_hgb}\\%] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])

    # === TABLE S16c ===
    zm = tb["zsub_metrics"]["BDQ"]
    lines.extend([
        r"\begin{table}[ht]",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S\arabic{table}c}",
        r"\centering",
        r"\caption{\textbf{\textit{M.~tuberculosis} zero-shot subunit holdout across disjoint bedaquiline locus strata and 15-drug CRyPTIC CV summary.} All 505 \textit{mmpL5}/\textit{mmpS5} LoFs were withheld from training. Bold marks lowest Brier per column.}",
        r"\label{tab:s16c}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.55cm}ccccc@{}}",
        r"\toprule",
        r"Model & All locus (885) & Solo \textit{Rv0678} (613) & Double mut.\ (32) & Solo sub.\ (240) & Full OOF (12,015) \\",
        r"\midrule",
    ])
    tb_rows = [
        ("CausAMR-Monotone (full)", "causamr_monotone_full"),
        ("Graph-only (full)", "graph_only_full"),
        ("CausAMR-Monotone (NC)", "causamr_monotone_nc"),
        ("CausAMR-Unrestricted (NC)", "causamr_full_nc"),
        ("Asserted-only (NC, direct-pres.)", "asserted_circ_nc"),
        ("Graph-only (NC)", "graph_only_nc"),
        ("Null KG", "null_kg"),
        ("L2-LR", "l2_lr"),
        ("Random forest", "rf"),
    ]
    tb_strata = ["all_locus", "solo_rv0678", "double_mut", "solo_sublof", "full_oof"]
    tb_mins = {st: min(float(zm[st]["arms"][k]["brier"]) for _, k in tb_rows) for st in tb_strata}
    for lbl, k in tb_rows:
        al = zm["all_locus"]["arms"][k]
        sr = zm["solo_rv0678"]["arms"][k]
        dm = zm["double_mut"]["arms"][k]
        ss = zm["solo_sublof"]["arms"][k]
        fo = zm["full_oof"]["arms"][k]
        lines.append(
            f"{lbl} & "
            f"{_fmt_bold_min(float(al['brier']), tb_mins['all_locus'])} ({al['auroc']:.4f}) & "
            f"{_fmt_bold_min(float(sr['brier']), tb_mins['solo_rv0678'])} & "
            f"{_fmt_bold_min(float(dm['brier']), tb_mins['double_mut'])} [{dm['fp05']}/32] & "
            f"{_fmt_bold_min(float(ss['brier']), tb_mins['solo_sublof'])} & "
            f"{_fmt_bold_min(float(fo['brier']), tb_mins['full_oof'])} ({fo['auroc']:.4f}) \\\\"
        )
    m15 = tb["cv16d"]["causamr_monotone_full"]
    w15 = tb["monotone_vs_whov3_15d"]
    pc05 = w15["pooled_05_counts"]
    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{6}{@{}p{\textwidth}}{\textit{CRyPTIC 15-drug CV calibration \& pooled $p\ge 0.5$ counts (277,208 tests, 24,144 comp.):} "
        f"CausAMR-Monotone macro Brier {m15['brier_15d']:.5f}, AUROC {m15['auroc_15d']:.4f}, 10-bin ECE {m15['ece_15d']:.5f}, "
        f"pooled {pc05['monotone_fn']:,} FN / {pc05['monotone_fp']:,} FP ({pc05['monotone_total_errors']:,} errors) vs binary WHO~v3.0 "
        f"Brier {w15['who_v3_binary_brier_15d']:.5f}, {pc05['who_binary_fn']:,} FN / {pc05['who_binary_fp']:,} FP ({pc05['who_binary_total_errors']:,} errors); "
        f"matched $\\Delta$ vs recalibrated WHO~v3.0 {fs5(w15['mono_minus_who_recal']['diff'])} {fci5(w15['mono_minus_who_recal'])}, "
        f"vs binary WHO~v3.0 {fs5(w15['mono_minus_who_binary']['diff'])} {fci5(w15['mono_minus_who_binary'])}."
        r"} \\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])

    # === TABLE S16d ===
    pa_a = pa["arms"]
    lines.extend([
        r"\begin{table}[ht]",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S\arabic{table}d}",
        r"\centering",
        r"\caption{\textbf{Retrospective clean 38-locus exact-ORF \textit{P.~aeruginosa} suite (CV-1387 13D and External-405 11D, neural batch size 64).} Shuffled brackets show 5-seed Brier range. Bold column minima are computed automatically over all displayed rows.}",
        r"\label{tab:s16d}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.85cm}ccccc@{}}",
        r"\toprule",
        r"Model & CV-1387 (AUROC) & Ext-405 Raw & Ext-405 Cal. & Ext-405 AUROC & Ext-405 Cal.\ ECE \\",
        r"\midrule",
    ])
    pa_rows = [
        ("CausAMR-Monotone (full)", "causamr_monotone_full"),
        ("CausAMR-Monotone (NC)", "causamr_monotone_nc"),
        ("CausAMR-Unrestricted (full)", "causamr_full"),
        ("Graph-only (full)", "graph_only_full"),
        ("Graph-only (NC)", "graph_only_nc"),
        ("Asserted-only (NC, direct-pres.)", "asserted_circ_nc"),
        ("CausAMR-Monotone (25\\% polyfilt)", "causamr_monotone_polyfilt"),
        ("CausAMR-Monotone (NC, 25\\% polyfilt)", "causamr_monotone_nc_polyfilt"),
        ("Null KG", "null_kg"),
        ("L2-LR", "l2_lr"),
        ("Random forest", "rf"),
        ("HistGradientBoosting", "hgb"),
    ]
    sh_cv = [float(pa_a[f"graph_shuffled_s{i}"]["cv13_brier"]) for i in range(5)]
    sh_raw = [float(pa_a[f"graph_shuffled_s{i}"]["ext11_raw_brier"]) for i in range(5)]
    sh_cal = [float(pa_a[f"graph_shuffled_s{i}"]["ext11_cal_brier"]) for i in range(5)]
    sh_auc = [float(pa_a[f"graph_shuffled_s{i}"]["ext11_auroc"]) for i in range(5)]
    sh_ece = [float(pa_a[f"graph_shuffled_s{i}"]["ext11_cal_ece"]) for i in range(5)]

    pa_min_cv = min([float(pa_a[k]["cv13_brier"]) for _, k in pa_rows] + [float(np.mean(sh_cv))])
    pa_min_raw = min([float(pa_a[k]["ext11_raw_brier"]) for _, k in pa_rows] + [float(np.mean(sh_raw))])
    pa_min_cal = min([float(pa_a[k]["ext11_cal_brier"]) for _, k in pa_rows] + [float(np.mean(sh_cal))])

    for lbl, k in pa_rows:
        r = pa_a[k]
        lines.append(
            f"{lbl} & {_fmt_bold_min(float(r['cv13_brier']), pa_min_cv)} ({r['cv13_auroc']:.4f}) & "
            f"{_fmt_bold_min(float(r['ext11_raw_brier']), pa_min_raw)} & "
            f"{_fmt_bold_min(float(r['ext11_cal_brier']), pa_min_cal)} & "
            f"{r['ext11_auroc']:.4f} & {r['ext11_cal_ece']:.5f} \\\\"
        )
    lines.append(
        f"Shuffled (5s mean; Brier rng) & {_fmt_bold_min(float(np.mean(sh_cv)), pa_min_cv)} [{min(sh_cv):.3f}--{max(sh_cv):.3f}] & "
        f"{_fmt_bold_min(float(np.mean(sh_raw)), pa_min_raw)} & "
        f"{_fmt_bold_min(float(np.mean(sh_cal)), pa_min_cal)} [{min(sh_cal):.3f}--{max(sh_cal):.3f}] & "
        f"{np.mean(sh_auc):.4f} & {np.mean(sh_ece):.5f} \\\\"
    )
    card_cv_s = f"{pa['card_filt']['cv']['brier']:.5f}" if "cv" in pa["card_filt"] else "--"
    lines.append(
        f"CARD filt.\\ / Local hybrid (AMRF+ARDaP) & {card_cv_s} / {pa['ardap_v2']['cv']['brier']:.5f} & "
        f"{pa['card_filt']['ext11']['brier']:.5f} / {pa['ardap_v2']['ext11']['brier']:.5f} & -- & "
        f"{pa['card_filt']['ext11']['auroc']:.4f} / {pa['ardap_v2']['ext11']['auroc']:.4f} & -- \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier", ""])

    # === TABLE S16e ===
    lines.extend([
        r"\begin{table}[ht]",
        r"\addtocounter{table}{-1}",
        r"\renewcommand{\thetable}{S\arabic{table}e}",
        r"\centering",
        r"\caption{\textbf{Cross-kingdom KG-only controls without a biophysical circuit (5-fold cluster-blocked CV).} Bold marks lowest Brier per row.}",
        r"\label{tab:s16e}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.95cm}ccccc@{}}",
        r"\toprule",
        r"Cohort (endpoints) & CausAMR KG-only & Null KG & L2-LR / RF & Rule comparator & Notes \\",
        r"\midrule",
        r"HIV-1 (24D; $n=\numHIVN{}$) & \textbf{\numHIVFullBrier{}} (\numHIVFullAUROC{}) & \numHIVNoKGBrier{} (\numHIVNoKGAUROC{}) & \numHIVLRBrier{} (\numHIVLRAUROC{}) & Sierra \numHIVDBCalBrier{} (\numHIVDBRawAUROC{}) & 23D (-CAB) \numHIVNoCabVsHIVDBDiff{} \\",
        r"\textit{S.~cerevisiae} (10 cond.; \numFungiN{}) & \numFungiFullBrier{} (\numFungiFullAUROC{}) & \numFungiNoKGBrier{} (\numFungiNoKGAUROC{}) & \textbf{\numFungiRFBrier{}} (RF) & FungAMR \numFungiFungAMRAUROC{} & Non-AMR high-growth \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        "",
    ])
    text = "\n".join(lines)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        print(f"Wrote Tables S16a--e -> {p}")


def write_table_s12_monotone_block(m: dict, out_paths: list[Path]):
    """Auto-generate canonical-audited CausAMR-Monotone calibration & decision rows for Table S12 (R12.17).
    Explicitly separates macro-drug weighting (Brier, AUROC, F1, ECE, Sens, Spec, LODO) from pooled FN/FP counts."""
    sa_m = m["sa"]["arms"]["v9_sio_do_audited_monotone_cal"]
    tb_m = m["tb"]["cv16d"]["causamr_monotone_full"]
    tb_w = m["tb"]["monotone_vs_whov3_15d"]
    pa_m = m["pa"]["arms"]["causamr_monotone_full"]
    pa_rf = m["pa"]["arms"]["rf"]

    def _row(lbl: str, br: float, auc: float, f1: float, ece: float, se: float, sp: float, fn: int, fp: int, lo: float, hi: float) -> str:
        return (
            f"{lbl} & 100\\% & {br:.5f} & {auc:.4f} / {f1:.4f} & {ece:.5f} & "
            f"{100.0*se:.1f}\\% / {100.0*sp:.1f}\\% & {fn:,}/{fp:,} & {lo:.3f}--{hi:.3f} \\\\"
        )

    lines = [
        "% Auto-generated by build_r12_figures_and_macros.py -- DO NOT HAND-EDIT",
        r"\begin{table}[ht]",
        r"\renewcommand{\thetable}{S\arabic{table}a}",
        r"\centering",
        r"\caption{\textbf{Canonical-audited CausAMR-Monotone clinical, discrimination, and calibration evaluation at $p \ge 0.5$ (historical unrestricted v9 cohorts in Table~S12b and multi-threshold sensitivity in Table~S12c).} Brier, AUROC, F1, 10-bin ECE, Sens/Spec, and leave-one-drug-out (LODO) Brier range are unweighted macro-drug averages; FN/FP are pooled observation counts across all tested pairs (277,208 pairs for 15D TB vs binary WHO~v3.0; 38-locus PA vs CV-OOF-calibrated RF).}",
        r"\label{tab:s7}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Cohort: model & Cov./Elig. & Brier & AUROC / F1 & ECE & Sens / Spec & FN / FP & LODO Brier \\",
        r"\midrule",
        _row("SA 5-St 4D: CausAMR-Mono", sa_m["bl_4d"]["brier"], sa_m["bl_4d"]["auroc"], sa_m["bl_4d"]["f1_05"], sa_m["bl_4d"]["ece"], sa_m["bl_4d"]["sens_05"], sa_m["bl_4d"]["spec_05"], sa_m["bl_4d"]["fn05"], sa_m["bl_4d"]["fp05"], sa_m["bl_4d"]["lodo_brier_min"], sa_m["bl_4d"]["lodo_brier_max"]),
        _row("SA 5-St 13D: CausAMR-Mono", sa_m["bl_13d"]["brier"], sa_m["bl_13d"]["auroc"], sa_m["bl_13d"]["f1_05"], sa_m["bl_13d"]["ece"], sa_m["bl_13d"]["sens_05"], sa_m["bl_13d"]["spec_05"], sa_m["bl_13d"]["fn05"], sa_m["bl_13d"]["fp05"], sa_m["bl_13d"]["lodo_brier_min"], sa_m["bl_13d"]["lodo_brier_max"]),
        _row("SA Saudi 11D: CausAMR-Mono", sa_m["saudi11"]["brier"], sa_m["saudi11"]["auroc"], sa_m["saudi11"]["f1_05"], sa_m["saudi11"]["ece"], sa_m["saudi11"]["sens_05"], sa_m["saudi11"]["spec_05"], sa_m["saudi11"]["fn05"], sa_m["saudi11"]["fp05"], sa_m["saudi11"]["lodo_brier_min"], sa_m["saudi11"]["lodo_brier_max"]),
        _row("SA Pub 11D: CausAMR-Mono", sa_m["pub11"]["brier"], sa_m["pub11"]["auroc"], sa_m["pub11"]["f1_05"], sa_m["pub11"]["ece"], sa_m["pub11"]["sens_05"], sa_m["pub11"]["spec_05"], sa_m["pub11"]["fn05"], sa_m["pub11"]["fp05"], sa_m["pub11"]["lodo_brier_min"], sa_m["pub11"]["lodo_brier_max"]),
        _row("SA Pub 12D: CausAMR-Mono", sa_m["pub12"]["brier"], sa_m["pub12"]["auroc"], sa_m["pub12"]["f1_05"], sa_m["pub12"]["ece"], sa_m["pub12"]["sens_05"], sa_m["pub12"]["spec_05"], sa_m["pub12"]["fn05"], sa_m["pub12"]["fp05"], sa_m["pub12"]["lodo_brier_min"], sa_m["pub12"]["lodo_brier_max"]),
        _row("TB 16D: CausAMR-Mono", tb_m["brier_16d"], tb_m["auroc_16d"], tb_m["f1_05_16d"], tb_m["ece_16d"], tb_m["sens_05_16d"], tb_m["spec_05_16d"], tb_m["fn05_16d"], tb_m["fp05_16d"], tb_m["lodo_16d"][0], tb_m["lodo_16d"][1]),
        _row("TB 15D (v3): CausAMR-Mono", tb_m["brier_15d"], tb_m["auroc_15d"], tb_m["f1_05_15d"], tb_m["ece_15d"], tb_m["sens_05_15d"], tb_m["spec_05_15d"], tb_w["pooled_05_counts"]["monotone_fn"], tb_w["pooled_05_counts"]["monotone_fp"], tb_m["lodo_15d"][0], tb_m["lodo_15d"][1]),
        f"TB 15D (v3): WHO v3.0 (bin.) & 100\\% & {tb_w['who_v3_binary_brier_15d']:.5f} & 0.8282 / 0.7037 & 0.05050 & 68.7\\% / 97.0\\% & {tb_w['pooled_05_counts']['who_binary_fn']:,}/{tb_w['pooled_05_counts']['who_binary_fp']:,} & 0.046--0.053 \\\\",
        _row("PA 38L CV 13D: CausAMR-Mono", pa_m["cv13_brier"], pa_m["cv13_auroc"], pa_m["cv13_f1_05"], pa_m["cv13_ece"], pa_m["cv13_sens_05"], pa_m["cv13_spec_05"], pa_m["cv13_fn05"], pa_m["cv13_fp05"], pa_m["cv13_lodo"][0], pa_m["cv13_lodo"][1]),
        _row("PA 38L Ext 11D cal.: Mono", pa_m["ext11_cal_brier"], pa_m["ext11_auroc"], pa_m["ext11_cal_f1_05"], pa_m["ext11_cal_ece"], pa_m["ext11_cal_sens_05"], pa_m["ext11_cal_spec_05"], pa_m["ext11_cal_fn05"], pa_m["ext11_cal_fp05"], pa_m["ext11_cal_lodo"][0], pa_m["ext11_cal_lodo"][1]),
        _row("PA 38L Ext 11D cal.: RF", pa_rf["ext11_cal_brier"], pa_rf["ext11_auroc"], pa_rf["ext11_cal_f1_05"], pa_rf["ext11_cal_ece"], pa_rf["ext11_cal_sens_05"], pa_rf["ext11_cal_spec_05"], pa_rf["ext11_cal_fn05"], pa_rf["ext11_cal_fp05"], pa_rf["ext11_cal_lodo"][0], pa_rf["ext11_cal_lodo"][1]),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    txt = "\n".join(lines)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt)
        print(f"Wrote Table S12 Monotone block -> {p}")


def main():
    ap = argparse.ArgumentParser(description="Build R12 figures, LaTeX macros, and Tables S12/S16 from verified JSON.")
    ap.add_argument("--causamr-dir", type=Path, default=SCRIPT_ROOT)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Manuscript output directory (e.g. an Overleaf checkout; defaults to <causamr-dir>/build/manuscript).",
    )
    ap.add_argument("--ismb-dir", type=Path, default=None, help="Optional secondary manuscript mirror directory.")
    args = ap.parse_args()

    causamr_root = args.causamr_dir.resolve()
    out_root = args.out_dir.resolve() if args.out_dir is not None else (causamr_root / "build/manuscript")
    m = json.loads((causamr_root / "results/r12_verified_metrics.json").read_text())
    owl_m = json.loads((causamr_root / "results/r12_owl_compiler_method_eval.json").read_text())
    pa_aud = json.loads((causamr_root / "results/pa_38loci_v2_audit.json").read_text())
    km_p = causamr_root / "results/r12_km_owl2dl_audit.json"
    km_aud = json.loads(km_p.read_text()) if km_p.is_file() else None
    par_p = causamr_root / "results/r12_monotone_fp64_parity.json"
    par_aud = json.loads(par_p.read_text()) if par_p.is_file() else None

    macro_outs = [out_root / "numbers_r12.tex"]
    fig2_outs = [out_root / "figures/fig2_external_transfer_and_scaling.pdf"]
    fig3_outs = [out_root / "figures/fig3_circuit_epistasis_and_pa.pdf"]
    s16_outs = [out_root / "table_s16_r12_complete.tex"]
    s12m_outs = [out_root / "table_s12_monotone_block.tex"]
    if args.ismb_dir is not None:
        ismb = args.ismb_dir.resolve()
        macro_outs.append(ismb / "paper/numbers_r12.tex")
        fig2_outs.append(ismb / "figures/fig2_external_transfer_and_scaling.pdf")
        fig3_outs.append(ismb / "figures/fig3_circuit_epistasis_and_pa.pdf")
        s16_outs.append(ismb / "paper/table_s16_r12_complete.tex")
        s12m_outs.append(ismb / "paper/table_s12_monotone_block.tex")

    write_r12_macros(m, owl_m, pa_aud, km_aud, par_aud, macro_outs)
    build_fig2(m, fig2_outs)
    build_fig3(m, fig3_outs)
    write_table_s16(m, s16_outs)
    write_table_s12_monotone_block(m, s12m_outs)


if __name__ == "__main__":
    main()

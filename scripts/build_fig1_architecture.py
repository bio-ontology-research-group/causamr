#!/usr/bin/env python3
"""Generate Figure 1 (fig1_architecture.pdf): Clean publication-grade two-panel architecture diagram.

Reads empirical counts dynamically from archived audit JSONs rather than hardcoding values.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, title, body="", fc="#F7F9FC", ec="#2B4C7E", lw=1.1,
        title_size=8.4, body_size=6.9, title_y=0.75, body_y=0.33):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#0F172A", zorder=3)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_size, color="#334155", linespacing=1.32, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#0F172A", zorder=3)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.15, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=10,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=4,
    )
    ax.add_patch(arr)


def build_fig1(out_path: Path):
    base = Path(__file__).resolve().parent.parent
    res_dir = base / "results"
    owl_dir = base / "owl_robot_reports"
    if not owl_dir.exists():
        owl_dir = base / "ontology"
    audit = json.loads((res_dir / "independent_audit_all5.json").read_text())
    r1 = json.loads((res_dir / "r1_remediation_audit.json").read_text())
    r2 = json.loads((res_dir / "r2_remediation_audit.json").read_text())
    cc_spec = json.loads((owl_dir / "causal-circuit-spec-sio.json").read_text())
    saudi_v9 = json.loads((res_dir / "saudi-prjeb59751-v8-v9-locked-results.json").read_text())

    owl = audit["owl"]
    kgs = r1["kg_exact_sizes"]
    n_chains = int(r2["r2_15_owl_profile"]["ofn_property_chains_count"])
    drugs_all = [iri for p in cc_spec["circuits"].values() for iri in p["drugs"].values()]
    n_aro_maps = len(drugs_all)
    n_aro_distinct = len(set(drugs_all))
    n_inf = int(owl["newly_inferred_pairs"])
    n_drop = int(owl["asserted_not_direct_in_reasoned"])
    n_ent = int(owl["dropped_still_entailed_transitively"])
    n_lost = int(owl["dropped_truly_lost"])
    n_unsat = int(owl["elk_unsatisfiable_classes"])
    sa_k = kgs["sa_v9"]["total_nodes"] / 1000.0
    tb_k = kgs["tb_v9"]["total_nodes"] / 1000.0
    pa_k = kgs["pa_v9"]["total_nodes"] / 1000.0
    parity_dict = saudi_v9["numpy_fp64_bundle_parity"]
    parity_max = max(v["max_abs_diff_vs_pytorch_fp64"] for v in parity_dict.values())
    n_bundles = len(parity_dict)
    parity_str = f"{parity_max:.2e}".replace("e-10", r"\times 10^{-10}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.15),
        gridspec_kw={"width_ratios": [1.0, 1.36], "wspace": 0.045},
    )
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel a
    ax1.text(0.01, 0.975, "a", fontsize=12.5, fontweight="bold", va="top", ha="left", color="#0F172A")
    ax1.text(0.055, 0.972, "Offline SIO-ARO ontology compilation (zero runtime reasoning)",
             fontsize=9.4, fontweight="bold", va="top", ha="left", color="#0F172A")
    ax1.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.89,
                                 boxstyle="round,pad=0.008,rounding_size=0.02",
                                 fc="#FAFBFD", ec="#CBD5E1", lw=0.8, zorder=0))

    box(ax1, 0.04, 0.69, 0.43, 0.18, "SIO + ARO Ontologies",
        f"SIO upper classes & properties\n{n_aro_distinct} distinct ARO IRIs ({n_aro_maps} maps)",
        fc="#EFF6FF", ec="#1D4ED8")
    box(ax1, 0.53, 0.69, 0.43, 0.18, "Atomic Molecular Facts",
        "is part of (SIO_000068)\nregulates (SIO_001401/1402)",
        fc="#EFF6FF", ec="#1D4ED8")

    box(ax1, 0.05, 0.37, 0.90, 0.23, "ROBOT + ELK (merged) & HermiT (SIO STAR + local)",
        f"ELK classifies merged ontology (outside EL profile; {n_chains} chains)\n"
        f"{n_unsat} explicit owl:Nothing links (2 XML forms)  |  +{n_inf:,} inferred pairs\n"
        f"{n_ent}/{n_drop} removed named edges remain reachable ({n_lost} lost)",
        fc="#FEF3C7", ec="#B45309", title_y=0.80, body_y=0.36, body_size=6.55)

    box(ax1, 0.04, 0.06, 0.43, 0.22, "Static Mechanistic KG",
        f"SA: {sa_k:.1f}k  |  TB: {tb_k:.1f}k  |  PA: {pa_k:.1f}k\nTyped MoA, GO, ChEBI, ARO\nand signed curated edges",
        fc="#ECFDF5", ec="#047857", title_y=0.79, body_y=0.35, body_size=6.7)
    box(ax1, 0.53, 0.06, 0.43, 0.22, "Directed Circuit Spec",
        "Curated complex gates +\ncompiled per-drug role tables\n(porins, enzymes, targets, bypass)",
        fc="#F3E8FF", ec="#7E22CE", title_y=0.79, body_y=0.35, body_size=6.5)

    arrow(ax1, 0.255, 0.69, 0.33, 0.60, color="#1D4ED8")
    arrow(ax1, 0.745, 0.69, 0.67, 0.60, color="#1D4ED8")
    arrow(ax1, 0.33, 0.37, 0.255, 0.28, color="#B45309")
    arrow(ax1, 0.67, 0.37, 0.745, 0.28, color="#B45309")

    # Panel b
    ax2.text(0.01, 0.975, "b", fontsize=12.5, fontweight="bold", va="top", ha="left", color="#0F172A")
    ax2.text(0.048, 0.972, "Runtime mechanistic cross-attention and biophysical intervention circuit",
             fontsize=9.4, fontweight="bold", va="top", ha="left", color="#0F172A")
    ax2.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.89,
                                 boxstyle="round,pad=0.008,rounding_size=0.02",
                                 fc="#FAFBFD", ec="#CBD5E1", lw=0.8, zorder=0))

    # Row 1
    box(ax2, 0.035, 0.70, 0.25, 0.17, "Genomic Events V",
        "Acquired genes, SNPs,\nLoF and promoter variants",
        fc="#F1F5F9", ec="#475569", title_size=8.2, body_size=6.7)
    box(ax2, 0.345, 0.70, 0.30, 0.17, "Typed KG Cross-Attention",
        "Optional 2-layer R-GCN\n4-head drug-MoA attn + $\\phi$",
        fc="#ECFDF5", ec="#047857", title_size=8.2, body_size=6.7)
    box(ax2, 0.705, 0.70, 0.255, 0.17, "Auxiliary Logit Terms",
        "Curated skip $s_{\\mathrm{cur}}(V)$\nLinear event residual $r_{\\mathrm{raw}}(V)$",
        fc="#FFF7ED", ec="#C2410C", title_size=8.1, body_size=6.5)

    # Row 2
    box(ax2, 0.035, 0.365, 0.25, 0.225, "Consequence Parser",
        "$\\mathbf{u}_g = [u_{\\mathrm{lof}}, u_{\\mathrm{mis}}, u_{\\mathrm{acq}}, u_{\\mathrm{prom}}]$\n"
        "Atomic molecular states\n(wild type: $\\mathrm{do}(\\emptyset) \\rightarrow \\mathbf{0}$)",
        fc="#F3E8FF", ec="#7E22CE", title_size=8.1, body_size=6.4, title_y=0.80, body_y=0.35)
    box(ax2, 0.345, 0.35, 0.615, 0.255, "Biophysical Circuit (Bounded Efficacy, Signed Weights)",
        "Efflux AND-gate:  $F_{\\mathrm{comp}}(p) = E_{\\mathrm{expr}}(p)\\,\\prod_{c \\in \\mathrm{Sub}(p)}(1 - \\eta\\,u_{\\mathrm{lof},c})$\n"
        "Drug efficacy:  $\\mathcal{E}_d(\\mathrm{do}(V)) = [F_{\\mathrm{in}} F_{\\mathrm{act}} / (1 + \\gamma_E F_{\\mathrm{eff}} + \\gamma_C C_{\\mathrm{inact}})]\\,V_{\\mathrm{targ}}$\n"
        "Output $\\mathbf{z}_{\\mathrm{do}} \\in \\mathbb{R}^6$: total shift $\\Delta_{\\mathrm{do}}$ + 5 SIO process channels",
        fc="#EDE9FE", ec="#6D28D9", title_size=7.9, body_size=6.45, title_y=0.82, body_y=0.36)

    # Row 3
    box(ax2, 0.035, 0.06, 0.59, 0.20, "Logit Fusion and Optional Temperature Scaling",
        "$z_d = f_{\\mathrm{dec}}(\\mathbf{h}_d, \\phi, \\mathbf{z}_{\\mathrm{do}}) + r_{\\mathrm{raw}} + s_{\\mathrm{cur}} + b_d + \\mathrm{softplus}(w_{\\mathrm{do}})\\,\\Delta_{\\mathrm{do}}$\n"
        "Positive additive slope in $\\Delta_{\\mathrm{do}}$; unrestricted $f_{\\mathrm{dec}}$ weights on $\\mathbf{z}_{\\mathrm{do}}$",
        fc="#E0F2FE", ec="#0369A1", title_size=8.2, body_size=6.35, title_y=0.77, body_y=0.34)
    box(ax2, 0.685, 0.06, 0.275, 0.20, "Pure-NumPy FP64 Export",
        f"Max diff ${parity_str}$ ({n_bundles} bundles)\nZero PyTorch runtime dep.\nStandalone JSON + .npz weights",
        fc="#F0FDF4", ec="#15803D", title_size=8.1, body_size=6.5, title_y=0.78, body_y=0.34)

    # Arrows routed in whitespace corridors
    arrow(ax2, 0.285, 0.785, 0.345, 0.785, color="#047857")
    arrow(ax2, 0.645, 0.785, 0.705, 0.785, color="#C2410C")
    arrow(ax2, 0.160, 0.70, 0.160, 0.59, color="#7E22CE")
    arrow(ax2, 0.285, 0.478, 0.345, 0.478, color="#6D28D9")
    ax2.plot([0.495, 0.495, 0.315, 0.315], [0.70, 0.655, 0.655, 0.26], color="#047857", lw=1.15, zorder=3)
    arrow(ax2, 0.315, 0.30, 0.315, 0.26, color="#047857")
    ax2.plot([0.835, 0.835, 0.976, 0.976, 0.575, 0.575], [0.70, 0.655, 0.655, 0.305, 0.305, 0.26],
             color="#C2410C", lw=1.1, ls="--", zorder=3)
    arrow(ax2, 0.575, 0.295, 0.575, 0.26, color="#C2410C")
    arrow(ax2, 0.495, 0.35, 0.495, 0.26, color="#6D28D9")
    arrow(ax2, 0.625, 0.16, 0.685, 0.16, color="#15803D")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_fig1(Path(__file__).resolve().parent.parent / "figures/fig1_architecture.pdf")

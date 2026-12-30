"""Standalone NumPy float64 tests for the CausAMR biophysical causal circuit."""
import numpy as np

from causamr.do_intervention import (
    compile_do_circuit_spec,
    extract_sample_do_state,
    forward_do_circuit_numpy_fp64,
)


def _demo_circuit():
    return {
        "drugs": {
            "BDQ": "http://purl.obolibrary.org/obo/ARO_3007128",
            "MEM": "http://purl.obolibrary.org/obo/ARO_0000073",
            "INH": "http://purl.obolibrary.org/obo/ARO_3007152",
        },
        "complexes": {
            "MmpSL5": {
                "subunits": ["Rv0676c", "Rv0677c"],
                "repressors": ["Rv0678"],
                "activators": [],
                "drugs": ["BDQ"],
            },
            "MexAB_OprM": {
                "subunits": ["mexA", "mexB", "oprM"],
                "repressors": ["mexR"],
                "activators": [],
                "drugs": ["MEM"],
            },
        },
        "chromosomal_inactivators": {},
        "per_drug_roles": {
            "BDQ": {},
            "MEM": {"porin": ["oprD"]},
            "INH": {"prodrug_activator": ["katG"]},
        },
    }


def _init_params(spec):
    n_g = spec["num_entities"]
    n_d = spec["num_drugs"]
    return {
        "do_raw_eta_pump_lof": np.array(1.5),
        "do_raw_eta_rep_lof": np.array(1.5),
        "do_raw_eta_porin_lof": np.array(1.2),
        "do_raw_eta_act_lof": np.array(1.6),
        "do_raw_eta_acq": np.array(1.5),
        "do_raw_eta_mis": np.full((n_g,), -1.0),
        "do_raw_eta_prom": np.full((n_g,), 0.0),
        "do_raw_entity_w": np.full((n_g,), 0.55),
        "do_raw_alpha_porin": np.full((n_d,), -1.0),
        "do_raw_beta_act": np.full((n_d,), -1.5),
        "do_raw_gamma_efflux": np.full((n_d,), 1.2),
        "do_raw_gamma_inact": np.full((n_d,), 2.2),
        "do_raw_gamma_bypass": np.full((n_d,), 2.5),
    }


def test_wild_type_is_exact_zero():
    cc = _demo_circuit()
    diris = [cc["drugs"]["BDQ"], cc["drugs"]["MEM"], cc["drugs"]["INH"]]
    spec = compile_do_circuit_spec(cc, diris)
    params = _init_params(spec)
    z_wt = forward_do_circuit_numpy_fp64(extract_sample_do_state([], spec), spec, params)
    assert z_wt.shape == (3, 6)
    assert np.all(z_wt == 0.0)


def test_multiplicative_efflux_epistasis_and_offtarget_zero():
    cc = _demo_circuit()
    diris = [cc["drugs"]["BDQ"], cc["drugs"]["MEM"], cc["drugs"]["INH"]]
    spec = compile_do_circuit_spec(cc, diris)
    params = _init_params(spec)

    z_rv = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}], spec),
        spec, params,
    )
    z_dm = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([
            {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"},
            {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"},
        ], spec),
        spec, params,
    )
    # Rv0678 LoF increases BDQ Delta_do; adding mmpL5 (Rv0676c) LoF suppresses it sharply
    assert z_rv[0, 0] > 0.3
    assert z_dm[0, 0] < z_rv[0, 0] * 0.25
    # Structural zero shift on non-substrate drugs (MEM, INH)
    assert np.all(z_rv[1:] == 0.0)
    assert np.all(z_dm[1:] == 0.0)


def test_porin_plus_efflux_synergy_and_prodrug_lof():
    cc = _demo_circuit()
    diris = [cc["drugs"]["BDQ"], cc["drugs"]["MEM"], cc["drugs"]["INH"]]
    spec = compile_do_circuit_spec(cc, diris)
    params = _init_params(spec)

    z_oprd = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}], spec),
        spec, params,
    )
    z_mexr = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}], spec),
        spec, params,
    )
    z_both = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([
            {"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"},
        ], spec),
        spec, params,
    )
    z_katg = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "TBVAR:katG|W999fsTer", "subtype": "POINT_DISRUPT"}], spec),
        spec, params,
    )
    assert z_both[1, 0] > z_oprd[1, 0] > 0.0
    assert z_both[1, 0] > z_mexr[1, 0] > 0.0
    assert np.isclose(z_both[1, 0], z_oprd[1, 0] + z_mexr[1, 0], atol=1e-3)
    assert z_katg[2, 0] > 0.5 and np.all(z_katg[:2] == 0.0)


def test_repaired_ampr_ampc_epistasis_and_mext_oprd_repression():
    """R8.3: ampR activates AmpC (suppressed by ampC LoF) and mexT represses OprD porin influx."""
    cc = {
        "taxon": "NCBITaxon:287",
        "drugs": {
            "CAZ": "http://purl.obolibrary.org/obo/ARO_0000060",
            "IPM": "http://purl.obolibrary.org/obo/ARO_3000170",
            "CIP": "http://purl.obolibrary.org/obo/ARO_0000036",
        },
        "complexes": {
            "PA_MexEF_OprN": {
                "subunits": ["mexE", "mexF", "oprN"],
                "repressors": ["mexS"],
                "activators": ["mexT"],
                "drugs": ["CIP"],
            }
        },
        "chromosomal_inactivators": {
            "ampC": {"repressors": ["ampD"], "activators": ["ampR"], "drugs": ["CAZ"]},
        },
        "porin_repressors": {"oprD": ["mexT"]},
        "per_drug_roles": {
            "CAZ": {"chr_inactivator": ["ampC"], "chr_inact_repressor": ["ampD"], "chr_inact_activator": ["ampR"]},
            "IPM": {"porin": ["oprD"], "porin_repressor": ["mexT"]},
            "CIP": {"efflux_pump": ["mexE", "mexF", "oprN"], "efflux_repressor": ["mexS"], "efflux_activator": ["mexT"]},
        },
    }
    spec = compile_do_circuit_spec(cc, [cc["drugs"]["CAZ"], cc["drugs"]["IPM"], cc["drugs"]["CIP"]])
    params = _init_params(spec)

    # 1. ampR gain-of-function raises CAZ Delta_do; adding ampC LoF suppresses it sharply (epistasis!)
    z_ampr = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "PAO1_VAR:ampR|D135N", "subtype": "POINT"}], spec),
        spec, params,
    )
    z_ampr_ko = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([
            {"feature": "PAO1_VAR:ampR|D135N", "subtype": "POINT"},
            {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"},
        ], spec),
        spec, params,
    )
    assert z_ampr[0, 0] > 0.2 and z_ampr_ko[0, 0] < z_ampr[0, 0] * 0.25
    assert z_ampr[1, 0] == 0.0 and z_ampr[2, 0] == 0.0

    # 2. mexT activation represses OprD (raising IPM via influx shift, NOT efflux) and activates MexEF-OprN for CIP
    z_mext = forward_do_circuit_numpy_fp64(
        extract_sample_do_state([{"feature": "PAO1_VAR:mexT|G257S", "subtype": "POINT"}], spec),
        spec, params,
    )
    assert z_mext[1, 0] > 0.1 and z_mext[1, 1] > 0.1 and z_mext[1, 3] == 0.0  # IPM via influx, zero efflux!
    assert z_mext[2, 0] > 0.1 and z_mext[2, 3] > 0.1  # CIP via MexEF-OprN efflux!


def test_pa_intrinsic_fosa_exclusion_case_insensitive():
    """R8.11: Intrinsic fosA must be excluded case-insensitively in both do_intervention and pa_pack_and_benchmark."""
    from pathlib import Path
    src = Path(__file__).resolve().parent.parent / "causamr/pa_pack_and_benchmark.py"
    txt = src.read_text(encoding="utf-8")
    assert '"fosA"' not in txt, "Uppercase 'fosA' in sym.lower().startswith(...) is unreachable!"
    assert '"fosa"' in txt
    from causamr.do_intervention import _PA_INTRINSIC_PREFIXES
    assert any("fosA".lower().startswith(p) for p in _PA_INTRINSIC_PREFIXES)


def test_r9_6_reindexed_circuit_retains_exact_input_to_role_incidence():
    """R9.6: Quantify exact input-to-role incidence before and after `compile_do_circuit_spec(..., shuffle_seed=0)`.

    Because `ent_to_idx` is shared by both role topology and `extract_sample_do_state`, permuting
    `ent_to_idx` is a basis reindexing that retains 100% of exact entity-to-role assignments
    (whereas `compile_kg_prior` independently permutes graph bundles across features).
    """
    cc = _demo_circuit()
    diris = [cc["drugs"]["BDQ"], cc["drugs"]["MEM"], cc["drugs"]["INH"]]
    spec_orig = compile_do_circuit_spec(cc, diris, shuffle_seed=None)
    spec_reidx = compile_do_circuit_spec(cc, diris, shuffle_seed=0)

    # Permutation actually moves slot indices
    assert spec_reidx["entity_to_idx"] != spec_orig["entity_to_idx"]

    def _incidence_edges(spec: dict) -> set[tuple[str, str, int]]:
        idx_to_ent = {idx: ent for ent, idx in spec["entity_to_idx"].items()}
        edges: set[tuple[str, str, int]] = set()
        for comp in spec["complexes"]:
            for d_idx in comp["drug_indices"]:
                for g_idx in comp["subunits"]:
                    edges.add((idx_to_ent[g_idx], "efflux_subunit", d_idx))
                for g_idx in comp["repressors"]:
                    edges.add((idx_to_ent[g_idx], "efflux_repressor", d_idx))
                for g_idx in comp["activators"]:
                    edges.add((idx_to_ent[g_idx], "efflux_activator", d_idx))
        for d_idx, dspec in enumerate(spec["per_drug"]):
            for rk in ("porin", "prodrug_activator", "sensitivity_activator", "target", "acq_inactivator", "acq_efflux", "target_bypass"):
                for g_idx in dspec[rk]:
                    edges.add((idx_to_ent[g_idx], rk, d_idx))
        return edges

    orig_edges = _incidence_edges(spec_orig)
    reidx_edges = _incidence_edges(spec_reidx)
    assert orig_edges == reidx_edges and len(orig_edges) > 0

    # Forward biophysical output with uniform entity parameters is bit-for-bit invariant under reindexing
    params_orig = _init_params(spec_orig)
    params_reidx = _init_params(spec_reidx)
    for evs in (
        [{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}],
        [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}],
        [{"feature": "TBVAR:katG|W999fsTer", "subtype": "POINT_DISRUPT"}],
    ):
        z0 = forward_do_circuit_numpy_fp64(extract_sample_do_state(evs, spec_orig), spec_orig, params_orig)
        z1 = forward_do_circuit_numpy_fp64(extract_sample_do_state(evs, spec_reidx), spec_reidx, params_reidx)
        assert float(np.max(np.abs(z0 - z1))) == 0.0


def test_r10_5_benign_pao1_variants_guard():
    """R10.5: Configured benign PAO1 lineage polymorphisms skip u_mis/u_prom while preserving LoF and unmasked variants."""
    cc = {
        "taxon": "NCBITaxon:287",
        "drugs": {
            "CAZ": "http://purl.obolibrary.org/obo/ARO_0000060",
            "IPM": "http://purl.obolibrary.org/obo/ARO_3000170",
            "CIP": "http://purl.obolibrary.org/obo/ARO_0000036",
        },
        "complexes": {
            "PA_MexEF_OprN": {
                "subunits": ["mexE", "mexF", "oprN"],
                "repressors": ["mexS"],
                "activators": ["mexT"],
                "drugs": ["CIP"],
            }
        },
        "chromosomal_inactivators": {
            "ampC": {"repressors": ["ampD"], "activators": ["ampR"], "drugs": ["CAZ"]},
        },
        "porin_repressors": {"oprD": ["mexT"]},
        "per_drug_roles": {
            "CAZ": {"chr_inactivator": ["ampC"], "chr_inact_repressor": ["ampD"], "chr_inact_activator": ["ampR"]},
            "IPM": {"porin": ["oprD"], "porin_repressor": ["mexT"]},
            "CIP": {"efflux_pump": ["mexE", "mexF", "oprN"], "efflux_repressor": ["mexS"], "efflux_activator": ["mexT"]},
        },
    }
    diris = [cc["drugs"]["CAZ"], cc["drugs"]["IPM"], cc["drugs"]["CIP"]]
    spec = compile_do_circuit_spec(cc, diris)
    spec["benign_pao1_variants"] = ["PAO1_VAR:mexT|F172I", "PAO1_VAR:ampR|G283E"]
    idx = spec["entity_to_idx"]

    # Masked ubiquitous lineage polymorphisms produce zero activator gain / missense signal
    st_poly = extract_sample_do_state(
        [
            {"feature": "PAO1_VAR:mexT|F172I", "subtype": "POINT"},
            {"feature": "PAO1_VAR:ampR|G283E", "subtype": "POINT"},
        ],
        spec,
    )
    assert float(st_poly[idx["mexT"]].sum()) == 0.0
    assert float(st_poly[idx["ampR"]].sum()) == 0.0

    # Unmasked putative activating missense and LoF disruptions still trigger as expected
    st_real = extract_sample_do_state(
        [
            {"feature": "PAO1_VAR:mexT|G257S", "subtype": "POINT"},
            {"feature": "PAO1_VAR:ampR|D135N", "subtype": "POINT"},
            {"feature": "PAO1_VAR:mexT|F172I", "subtype": "POINT_DISRUPT"},
        ],
        spec,
    )
    assert st_real[idx["mexT"], 0] == 1.0  # LoF always preserved even on masked feature string
    assert st_real[idx["mexT"], 1] == 1.0 and st_real[idx["mexT"], 3] == 1.0
    assert st_real[idx["ampR"], 1] == 1.0 and st_real[idx["ampR"], 3] == 1.0


def test_monotone_circuit_readout_guarantees_sign_and_zero_cross_drug_bleed():
    """R12: Strictly monotone drug-local circuit readout guarantees positive sensitivity to Delta_do
    and bit-for-bit zero cross-drug bleed under arbitrary negative MLP decision-head weights."""
    from causamr.numpy_fp64 import _forward_member_fp64

    cc = _demo_circuit()
    diris = [cc["drugs"]["BDQ"], cc["drugs"]["MEM"], cc["drugs"]["INH"]]
    spec = compile_do_circuit_spec(cc, diris)
    rng = np.random.default_rng(7)
    width, num_heads, phi_dim = 8, 2, 8
    n_d = len(diris)
    manifest = {
        "width": width,
        "num_heads": num_heads,
        "phi_dim": phi_dim,
        "feature_channel_names": (
            "mapped_to_determinant", "participates_in_mechanism", "acts_on_target",
            "confers_resistance_to", "regulates", "part_of_operon", "annotated_with_go",
        ),
        "drug_iris": diris,
        "raw_vocab": {},
        "feature_channels": {},
        "feature_phi_keys": {},
        "feature_subtypes": {},
        "term_labels": {},
        "sym_to_canonical": {},
        "do_circuit_spec": spec,
    }
    ev_in_dim = width + width + 7 * width
    dec_in_dim = width + 2 * phi_dim  # z_do excluded from MLP!
    mw = _init_params(spec)
    mw.update({
        "kg_h": rng.normal(size=(4, width)),
        "drug_q": rng.normal(size=(n_d, width)),
        "raw_emb": np.zeros((1, width)),
        "subtype_emb": np.zeros((7, width // 2)),
        "qual_proj_w": np.zeros((width // 2, 4)),
        "qual_proj_b": np.zeros((width // 2,)),
        "ev_fc1_w": np.zeros((width, ev_in_dim)),
        "ev_fc1_b": np.zeros((width,)),
        "ev_ln_w": np.ones((width,)),
        "ev_ln_b": np.zeros((width,)),
        "ev_fc2_w": np.zeros((width, width)),
        "ev_fc2_b": np.zeros((width,)),
        "key_w": rng.normal(size=(width, width)),
        "key_b": np.zeros((width,)),
        "val_w": rng.normal(size=(width, width)),
        "val_b": np.zeros((width,)),
        "query_w": rng.normal(size=(width, width)),
        "query_b": np.zeros((width,)),
        "phi_fc1_w": rng.normal(size=(width // 2, phi_dim)),
        "phi_fc1_b": np.zeros((width // 2,)),
        "phi_fc2_w": rng.normal(size=(num_heads, width // 2)),
        "phi_fc2_b": np.zeros((num_heads,)),
        # Adversarial strongly negative MLP weights cannot invert the circuit!
        "dec_fc1_w": -5.0 * np.ones((width // 2, dec_in_dim)),
        "dec_fc1_b": np.zeros((width // 2,)),
        "dec_fc2_w": -5.0 * np.ones((1, width // 2)),
        "dec_fc2_b": np.zeros((1,)),
        "raw_res_w": np.zeros((n_d, width)),
        "intercept": np.zeros((n_d,)),
        "empty_event": np.zeros((width,)),
        "do_skip_weight": np.full((n_d,), 0.5),
        "do_channel_weights": np.full((n_d, 5), -1.0),
    })
    phi_table = np.zeros((0, n_d, phi_dim), dtype=np.float64)

    z_wt, _, _, _, _ = _forward_member_fp64([], manifest, mw, phi_table)
    z_rv, _, _, _, _ = _forward_member_fp64(
        [{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}], manifest, mw, phi_table
    )
    z_dm, _, _, _, _ = _forward_member_fp64(
        [
            {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"},
            {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"},
        ],
        manifest, mw, phi_table,
    )
    # 1. Strict monotonicity on BDQ (drug 0): WT < double-mutant < Rv0678 solo LoF
    assert z_rv[0] > z_dm[0] > z_wt[0]
    assert (z_rv[0] - z_dm[0]) > 0.3
    # 2. Exact zero cross-drug bleed on non-substrate drugs (MEM=1, INH=2)
    assert np.allclose(z_rv[1:], z_wt[1:], atol=0.0)
    assert np.allclose(z_dm[1:], z_wt[1:], atol=0.0)

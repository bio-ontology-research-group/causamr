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

"""Portable semantic, monotone-circuit, and archive-schema tests for CausAMR (R4.8, R4.11, R4.16, R4.17)."""
import copy
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from causamr.do_intervention import compile_do_circuit_spec, extract_sample_do_state, forward_do_circuit_numpy_fp64


def _toy_tb_circuit_spec():
    """Minimal abstract TB MmpSL5 + katG circuit matching the ELK-deduced topology."""
    raw_circuit = {
        "taxon": "NCBITaxon:77643",
        "drugs": {
            "BDQ": "http://purl.obolibrary.org/obo/ARO_3004492",
            "INH": "http://purl.obolibrary.org/obo/ARO_3000520",
        },
        "complexes": {
            "TB_MmpSL5": {
                "subunits": ["Rv0676c", "Rv0677c"],
                "repressors": ["Rv0678"],
                "activators": [],
                "drugs": ["BDQ"],
            }
        },
        "chromosomal_inactivators": {},
        "per_drug_roles": {
            "BDQ": {"efflux_pump": ["Rv0676c", "Rv0677c"], "efflux_repressor": ["Rv0678"]},
            "INH": {"prodrug_activator": ["Rv1908c"]},
        },
    }
    drug_iris = [raw_circuit["drugs"]["BDQ"], raw_circuit["drugs"]["INH"]]
    return compile_do_circuit_spec(raw_circuit, drug_iris)


def _default_numpy_params(n_g: int, n_d: int):
    """Positive biophysical parameters matching MechanisticDoCircuit default initialization."""
    return {
        "do_raw_eta_pump_lof": np.array(1.5, dtype=np.float64),
        "do_raw_eta_rep_lof": np.array(1.5, dtype=np.float64),
        "do_raw_eta_porin_lof": np.array(1.2, dtype=np.float64),
        "do_raw_eta_act_lof": np.array(1.6, dtype=np.float64),
        "do_raw_eta_acq": np.array(1.5, dtype=np.float64),
        "do_raw_eta_mis": np.full((n_g,), -1.0, dtype=np.float64),
        "do_raw_eta_prom": np.zeros((n_g,), dtype=np.float64),
        "do_raw_entity_w": np.full((n_g,), 0.55, dtype=np.float64),
        "do_raw_alpha_porin": np.full((n_d,), -1.0, dtype=np.float64),
        "do_raw_beta_act": np.full((n_d,), -1.5, dtype=np.float64),
        "do_raw_gamma_efflux": np.full((n_d,), 1.2, dtype=np.float64),
        "do_raw_gamma_inact": np.full((n_d,), 2.2, dtype=np.float64),
        "do_raw_gamma_bypass": np.full((n_d,), 2.5, dtype=np.float64),
    }


def test_circuit_monotone_epistasis_and_wildtype_baseline():
    """R4.11: Abstract sign-guarantee verification on the bounded efficacy circuit Delta_do."""
    spec = _toy_tb_circuit_spec()
    params = _default_numpy_params(spec["num_entities"], spec["num_drugs"])

    def eval_events(events):
        u = extract_sample_do_state(events, spec).astype(np.float64)
        return forward_do_circuit_numpy_fp64(u, spec, params)

    z_wt = eval_events([])
    # Wild-type baseline has exact zero log-efficacy shift Delta_do = 0 for all drugs
    np.testing.assert_allclose(z_wt[:, 0], 0.0, atol=1e-12)

    # Repressor LoF (Rv0678) strictly increases BDQ efflux shift Delta_do > 0 and leaves INH at 0
    z_rep = eval_events([{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}])
    assert z_rep[0, 0] > 0.25, f"Expected positive BDQ Delta_do under Rv0678 LoF, got {z_rep[0, 0]}"
    assert abs(z_rep[1, 0]) < 1e-12, "Rv0678 LoF must not perturb unrelated INH circuit"

    # Co-occurring efflux pump subunit LoF (mmpL5 = Rv0676c) cancels derepressed efflux (AND-gate epistasis!)
    z_double = eval_events([
        {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"},
        {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"},
    ])
    assert z_double[0, 0] < z_rep[0, 0], "mmpL5 subunit LoF must strictly reduce derepressed BDQ Delta_do"
    assert z_double[0, 0] < 0.05, f"Double knockout should collapse near wild-type efficacy, got {z_double[0, 0]}"

    # Prodrug activator LoF (katG = Rv1908c) strictly increases INH Delta_do > 0 and leaves BDQ at 0
    z_katg = eval_events([{"feature": "TBGENE:Rv1908c|LOF", "subtype": "POINT_DISRUPT"}])
    assert z_katg[1, 0] > 0.5, f"Expected positive INH Delta_do under katG LoF, got {z_katg[1, 0]}"
    assert abs(z_katg[0, 0]) < 1e-12, "katG LoF must not perturb unrelated BDQ circuit"


def test_owl_proof_audit_semantic_preservation():
    """R4.8: Verify archived OWL semantic-preservation & broken-entailment tests pass."""
    audit_path = REPO_ROOT / "results/r4_owl_proof_audit.json"
    if not audit_path.is_file():
        pytest.skip("r4_owl_proof_audit.json not staged in this working tree")
    data = json.loads(audit_path.read_text())
    assert data["sparql_unsatisfiable_classes"]["elk_count"] == 0
    assert data["sparql_unsatisfiable_classes"]["hermit_count"] == 0
    sp = data["semantic_preservation_tests"]
    assert sp["equivalent_owl_rewrite_invariance"]["exact_compiled_role_match"] is True
    assert sp["n_probes_passed"] == sp["n_probes_total"] == 5
    for probe in sp["broken_entailment_probes"]:
        assert probe["detected"] is True, f"Broken entailment probe not detected: {probe}"


def test_split_and_manifest_guards_reject_incomplete_inputs():
    """R4.16: Negative regression tests verifying incomplete manifests/folds/IDs are rejected."""
    import verify_evaluation_archive as vea

    # Empty train or eval set must fail
    with pytest.raises(AssertionError):
        vea.check_split_manifest_overlap({"train_id_hashes": [], "eval_id_hashes": ["a"]}, "empty_train")
    with pytest.raises(AssertionError):
        vea.check_split_manifest_overlap({"train_id_hashes": ["a"], "eval_id_hashes": []}, "empty_eval")

    # Single-fold CV assignment must fail when 5 folds are expected
    with pytest.raises(AssertionError):
        vea.check_cv_group_overlap({"s1": "c1", "s2": "c2"}, {"s1": 0, "s2": 0}, "single_fold", expected_folds=5)

    # Dropped ID in simultaneous contrast helper must fail
    y = {"d1": {"s1": 1.0, "s2": 0.0}}
    p1 = {"d1": {"s1": 0.9, "s2": 0.1}}
    p2_missing = {"d1": {"s1": 0.8}}
    cl = {"s1": "c1", "s2": "c2"}
    with pytest.raises(AssertionError):
        vea.contrast_with_simultaneous_and_loo(y, p1, p2_missing, ["d1"], cl, n_boot=10)


def test_portable_archive_export_roundtrip_regeneration(tmp_path):
    """R4.17: Verify portable exporters regenerate conforming lossless PA & SA ablation archives."""
    from causamr.archive_export import build_pa_ablation_archive, build_sa_ablation_archive, write_gz_json
    import verify_evaluation_archive as vea

    arch_dir = REPO_ROOT / "eval_archive"
    if not (arch_dir / "pa_elk_ablation_eval.json.gz").is_file():
        pytest.skip("eval_archive not staged in this working tree")

    pa_parent = vea.load_gz(arch_dir / "pa_eval.json.gz")
    pa_ship = vea.load_gz(arch_dir / "pa_elk_ablation_eval.json.gz")
    pa_regen = build_pa_ablation_archive(
        cohort=pa_ship["cohort"],
        drugs=pa_ship["drugs"],
        clusters=pa_ship["clusters"],
        fold_of=pa_ship["fold_of"],
        labels=pa_ship["labels"],
        probs=pa_ship["probs"],
        parent_fold_of=pa_parent["fold_of"],
    )
    out_pa = tmp_path / "pa_elk_ablation_eval.json.gz"
    write_gz_json(pa_regen, out_pa)
    pa_reload = vea.load_gz(out_pa)
    assert pa_reload["fold_of"] == pa_parent["fold_of"]
    assert pa_reload["labels"] == pa_ship["labels"]
    # Verify exact float64 preservation (0.0 diff across all probabilities)
    for m in pa_ship["probs"]:
        for d in pa_ship["drugs"]:
            for s, v in pa_ship["probs"][m][d].items():
                assert pa_reload["probs"][m][d][s] == v
    vea.check_cv_group_overlap(pa_reload["clusters"], pa_reload["fold_of"], "pa_regen", expected_folds=5)

    sa_pub_parent = vea.load_gz(arch_dir / "sa_public_eval.json.gz")
    sa_sau_parent = vea.load_gz(arch_dir / "sa_saudi_eval.json.gz")
    sa_ship = vea.load_gz(arch_dir / "sa_elk_ablation_eval.json.gz")
    sa_regen = build_sa_ablation_archive(
        cohort=sa_ship["cohort"],
        public_block=sa_ship["public"],
        saudi_block=sa_ship["saudi"],
        parent_public_manifest=sa_pub_parent["split_manifest"],
        parent_saudi_manifest=sa_sau_parent["split_manifest"],
    )
    out_sa = tmp_path / "sa_elk_ablation_eval.json.gz"
    write_gz_json(sa_regen, out_sa)
    sa_reload = vea.load_gz(out_sa)
    assert sa_reload["public"]["split_manifest"] == sa_pub_parent["split_manifest"]
    assert sa_reload["saudi"]["split_manifest"] == sa_sau_parent["split_manifest"]
    for sub in ("public", "saudi"):
        for m in sa_ship[sub]["probs"]:
            for d in sa_ship[sub]["drugs_12d"]:
                for s, v in sa_ship[sub]["probs"][m][d].items():
                    assert sa_reload[sub]["probs"][m][d][s] == v


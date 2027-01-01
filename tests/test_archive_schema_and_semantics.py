"""Portable semantic, randomized-parameter monotonicity, and archive-completeness tests (R5.1-R5.18)."""
from __future__ import annotations

import gzip
import hashlib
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


def _sample_random_numpy_params(rng: np.random.Generator, n_g: int, n_d: int):
    """Sample unconstrained biophysical parameters uniformly from [-4, +4]."""
    return {
        "do_raw_eta_pump_lof": np.array(rng.uniform(-4.0, 4.0), dtype=np.float64),
        "do_raw_eta_rep_lof": np.array(rng.uniform(-4.0, 4.0), dtype=np.float64),
        "do_raw_eta_porin_lof": np.array(rng.uniform(-4.0, 4.0), dtype=np.float64),
        "do_raw_eta_act_lof": np.array(rng.uniform(-4.0, 4.0), dtype=np.float64),
        "do_raw_eta_acq": np.array(rng.uniform(-4.0, 4.0), dtype=np.float64),
        "do_raw_eta_mis": rng.uniform(-4.0, 4.0, size=(n_g,)).astype(np.float64),
        "do_raw_eta_prom": rng.uniform(-4.0, 4.0, size=(n_g,)).astype(np.float64),
        "do_raw_entity_w": rng.uniform(-4.0, 4.0, size=(n_g,)).astype(np.float64),
        "do_raw_alpha_porin": rng.uniform(-4.0, 4.0, size=(n_d,)).astype(np.float64),
        "do_raw_beta_act": rng.uniform(-4.0, 4.0, size=(n_d,)).astype(np.float64),
        "do_raw_gamma_efflux": rng.uniform(-4.0, 4.0, size=(n_d,)).astype(np.float64),
        "do_raw_gamma_inact": rng.uniform(-4.0, 4.0, size=(n_d,)).astype(np.float64),
        "do_raw_gamma_bypass": rng.uniform(-4.0, 4.0, size=(n_d,)).astype(np.float64),
    }


def test_circuit_monotone_epistasis_over_200_random_parameter_draws():
    """R5.4: Verify directional circuit properties & domain boundaries across 200 random parameter draws."""
    spec = _toy_tb_circuit_spec()
    u_wt = extract_sample_do_state([], spec).astype(np.float64)
    u_rep = extract_sample_do_state([{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}], spec).astype(np.float64)
    u_dbl = extract_sample_do_state([
        {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"},
        {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"},
    ], spec).astype(np.float64)
    u_katg = extract_sample_do_state([{"feature": "TBGENE:Rv1908c|LOF", "subtype": "POINT_DISRUPT"}], spec).astype(np.float64)
    u_unrel = extract_sample_do_state([{"feature": "TBGENE:Rv9999|LOF", "subtype": "POINT_DISRUPT"}], spec).astype(np.float64)

    rng = np.random.default_rng(20261228)
    for _ in range(200):
        params = _sample_random_numpy_params(rng, spec["num_entities"], spec["num_drugs"])
        z_wt = forward_do_circuit_numpy_fp64(u_wt, spec, params)
        z_rep = forward_do_circuit_numpy_fp64(u_rep, spec, params)
        z_dbl = forward_do_circuit_numpy_fp64(u_dbl, spec, params)
        z_katg = forward_do_circuit_numpy_fp64(u_katg, spec, params)
        z_unrel = forward_do_circuit_numpy_fp64(u_unrel, spec, params)

        # 1. Exact wild-type invariance and exact zero perturbation on unlinked genes/drugs
        np.testing.assert_allclose(z_wt[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(z_unrel[:, 0], 0.0, atol=1e-12)
        assert abs(z_rep[1, 0]) < 1e-12, "Rv0678 LoF must give exact equality (0) on unrelated INH"
        assert abs(z_katg[0, 0]) < 1e-12, "katG LoF must give exact equality (0) on unrelated BDQ"

        # 2. Strict directional inequalities on linked non-saturated paths for every finite draw
        assert z_rep[0, 0] > 0.0, f"Repressor LoF must strictly increase BDQ Delta_do, got {z_rep[0, 0]}"
        assert z_dbl[0, 0] < z_rep[0, 0], f"Subunit LoF must strictly reduce derepressed BDQ Delta_do: {z_dbl[0, 0]} vs {z_rep[0, 0]}"
        assert z_katg[1, 0] > 0.0, f"Prodrug activator LoF must strictly increase INH Delta_do, got {z_katg[1, 0]}"


def test_owl_compiler_audit_specific_witnesses_and_rewrites():
    """Verify archived R5 OWL compiler audit, 312/312 proof ledger, rewrites, and exact HermiT witness."""
    audit_path = REPO_ROOT / "results/r5_owl_compiler_audit.json"
    if not audit_path.is_file():
        pytest.skip("r5_owl_compiler_audit.json not staged in this working tree")
    data = json.loads(audit_path.read_text())
    assert data["sparql_unsatisfiable_classes"]["elk_count"] == 0
    assert data["sparql_unsatisfiable_classes"]["hermit_count"] == 0
    assert data["proof_ledger_verification"]["all_verified"] is True
    assert data["proof_ledger_verification"]["n_entries_verified"] == data["proof_ledger_verification"]["n_entries_total"]
    assert data["all_individual_rewrites_passed_complete_compiler"] is True
    assert data["inert_synthetic_owl_test"]["exact_match_vs_hidden_expected"] is True
    assert data["inert_synthetic_owl_test"]["bridge_rewrite_exact_match"] is True
    # Probe E must identify the exact ProbeUnsatClass witness, never just rc != 0
    assert data["hermit_contradiction_probe_e"]["specific_witness_verified"] is True


def test_split_and_completeness_guards_reject_incomplete_inputs():
    """R5.17: Negative regression tests for simultaneous endpoint omission, undersized manifests, and bad folds."""
    import verify_evaluation_archive as vea

    # Empty or undersized train/eval partitions must fail
    with pytest.raises(AssertionError):
        vea.check_split_manifest_overlap({"train_id_hashes": [], "eval_id_hashes": ["a"]}, "empty_train")
    with pytest.raises(AssertionError):
        vea.check_split_manifest_overlap({"train_id_hashes": ["a"], "eval_id_hashes": []}, "empty_eval")
    with pytest.raises(AssertionError):
        vea.check_split_manifest_overlap(
            {"train_id_hashes": ["a"], "eval_id_hashes": ["b"]},
            "undersized_train",
            min_train=10,
        )

    # Single-fold CV assignment must fail when 5 folds are expected
    with pytest.raises(AssertionError):
        vea.check_cv_group_overlap({"s1": "c1", "s2": "c2"}, {"s1": 0, "s2": 0}, "single_fold", expected_folds=5)

    # Simultaneous omission of a labelled endpoint by BOTH models must fail (R5.17!)
    y = {"d1": {"s1": 1.0, "s2": 0.0}, "d2": {"s1": 0.0, "s2": 1.0}}
    p_both_drop_d2 = {"m1": {"d1": {"s1": 0.9, "s2": 0.1}}, "m2": {"d1": {"s1": 0.8, "s2": 0.2}}}
    cl = {"s1": "c1", "s2": "c2"}
    with pytest.raises(AssertionError):
        vea.evaluate_strict_panel(y, p_both_drop_d2, ["d1", "d2"], cl, [("m1", "m2")], n_boot=10)

    # Dropped ID in simultaneous contrast helper must fail
    p1 = {"d1": {"s1": 0.9, "s2": 0.1}}
    p2_missing = {"d1": {"s1": 0.8}}
    with pytest.raises(AssertionError):
        vea.contrast_with_simultaneous_and_loo({"d1": y["d1"]}, p1, p2_missing, ["d1"], cl, n_boot=10)


def test_portable_archive_export_on_independent_synthetic_inputs(tmp_path):
    """R5.18: Test portable archive writers on independent synthetic data (not reserializing shipped archives)."""
    from causamr.archive_export import build_pa_ablation_archive, build_sa_ablation_archive, write_gz_json
    import verify_evaluation_archive as vea

    # Independent synthetic 5-fold PA archive
    sids = [f"syn_pa_{i:02d}" for i in range(10)]
    clusters = {s: f"cl_{i // 2}" for i, s in enumerate(sids)}
    fold_of = {s: (i // 2) % 5 for i, s in enumerate(sids)}
    labels = {"drugA": {s: float(i % 2) for i, s in enumerate(sids)}, "drugB": {s: float((i + 1) % 2) for i, s in enumerate(sids)}}
    probs = {
        "m_full": {
            "drugA": {s: (0.8123456789012345 if i % 2 else 0.1234567890123456) for i, s in enumerate(sids)},
            "drugB": {s: (0.2111111111111111 if i % 2 else 0.7888888888888888) for i, s in enumerate(sids)},
        }
    }
    pa_obj = build_pa_ablation_archive(
        cohort="synthetic_pa",
        drugs=["drugA", "drugB"],
        clusters=clusters,
        fold_of=fold_of,
        labels=labels,
        probs=probs,
        parent_fold_of=fold_of,
    )
    out_pa = tmp_path / "syn_pa.json.gz"
    write_gz_json(pa_obj, out_pa)
    pa_reload = vea.load_gz(out_pa)
    assert pa_reload["fold_of"] == fold_of
    assert pa_reload["probs"]["m_full"]["drugA"]["syn_pa_01"] == 0.8123456789012345
    vea.check_cv_group_overlap(pa_reload["clusters"], pa_reload["fold_of"], "syn_pa", expected_folds=5)

    # Independent synthetic SA split-manifest archive
    pub_manifest = {"train_id_hashes": [f"tr_{i}" for i in range(5)], "eval_id_hashes": ["ev_0", "ev_1"]}
    sau_manifest = {"train_id_hashes": [f"tr_{i}" for i in range(5)], "eval_id_hashes": ["sv_0", "sv_1"]}
    pub_blk = {
        "drugs_11d": ["d1"], "drugs_12d": ["d1"],
        "clusters": {"ev_0": "c0", "ev_1": "c1"},
        "labels": {"d1": {"ev_0": 1.0, "ev_1": 0.0}},
        "probs": {"m1": {"d1": {"ev_0": 0.9123456789012345, "ev_1": 0.0987654321098765}}},
    }
    sau_blk = {
        "drugs_11d": ["d1"], "drugs_12d": ["d1"],
        "clusters": {"sv_0": "c2", "sv_1": "c3"},
        "labels": {"d1": {"sv_0": 0.0, "sv_1": 1.0}},
        "probs": {"m1": {"d1": {"sv_0": 0.1111111111111111, "sv_1": 0.8888888888888888}}},
    }
    sa_obj = build_sa_ablation_archive(
        cohort="synthetic_sa",
        public_block=pub_blk,
        saudi_block=sau_blk,
        parent_public_manifest=pub_manifest,
        parent_saudi_manifest=sau_manifest,
    )
    out_sa = tmp_path / "syn_sa.json.gz"
    write_gz_json(sa_obj, out_sa)
    sa_reload = vea.load_gz(out_sa)
    assert sa_reload["public"]["split_manifest"] == pub_manifest
    assert sa_reload["saudi"]["split_manifest"] == sau_manifest
    assert sa_reload["public"]["probs"]["m1"]["d1"]["ev_0"] == 0.9123456789012345


def test_locked_external_predictions_match_receipt_and_archive():
    """R5.10 & R5.18: Verify locked predictions SHA-256 matches lock receipt and archived probabilities."""
    locked_gz = REPO_ROOT / "eval_archive/blinded_external_predictions_locked.json.gz"
    receipt_p = REPO_ROOT / "results/blinded_predictions_lock_receipt.json"
    arch_gz = REPO_ROOT / "eval_archive/sa_blinded_external_eval.json.gz"
    if not (locked_gz.is_file() and receipt_p.is_file() and arch_gz.is_file()):
        pytest.skip("External lock artifacts not staged in this working tree")
    receipt = json.loads(receipt_p.read_text())
    h = hashlib.sha256(locked_gz.read_bytes()).hexdigest()
    assert h == receipt["predictions_sha256"]
    locked = json.loads(gzip.open(locked_gz, "rt").read())
    arch = json.loads(gzip.open(arch_gz, "rt").read())
    for m in set(locked["models"]) & set(arch["probs"]):
        for d in arch["drugs_all"]:
            if d not in arch["probs"][m]:
                continue
            for g, v in arch["probs"][m][d].items():
                assert locked["models"][m][d][g] == v


def test_verifier_catches_archive_macro_mutation(tmp_path):
    """R5.16, R5c.12, & R6.17: Mutating verified archive-derived macros (incl. counts & distance strata) must fail."""
    import verify_evaluation_archive as vea

    metrics_src = REPO_ROOT / "results/archive_verified_metrics.json"
    if not metrics_src.is_file():
        pytest.skip("results/archive_verified_metrics.json not staged")
    res = json.loads(metrics_src.read_text())
    for mname, bad_val in (
        ("numTBGapFullBrier", "0.99999"),
        ("numExtDirBinVsCardDiff", "+0.99999"),
        ("numFactTBCircOnlyErr", "999"),
        ("numSixNatPoolNoKGDiff", "+0.99999"),
        ("numTBWhoThreeExactDiff", "+0.99999"),
        ("numPAExtFullVsNoKGDiff", "-0.99999"),
        ("numTBWhoThreeExactAllObs", "999"),
        ("numSixDistCl", "999"),
        ("numDistPubAFist", "0.99999"),
    ):
        mut_path = tmp_path / f"numbers_mutated_{mname}.tex"
        mut_path.write_text(f"\\newcommand{{\\{mname}}}{{{bad_val}}}\n")
        _, mismatches, _ = vea.verify_numbers_tex(mut_path, res, repo_root=REPO_ROOT)
        assert any(mname in m for m in mismatches), f"Mutation of {mname} was NOT caught! mismatches={mismatches}"


def test_verifier_catches_aux_non_json_and_kg_pair_mutations(tmp_path):
    """R11.15: Tampering non-JSON counts (e.g. numEndpointDictCount 135->999) or KG node/edge pairs (numKGSA -> 0 / 0) MUST fail."""
    import verify_evaluation_archive as vea

    metrics_src = REPO_ROOT / "results/archive_verified_metrics.json"
    if not metrics_src.is_file():
        pytest.skip("results/archive_verified_metrics.json not staged")
    res = json.loads(metrics_src.read_text())

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    probe_tex = paper_dir / "probe.tex"
    probe_tex.write_text(
        "\\numEndpointDictCount{} \\numKGSA{} \\numOWLELViolMerged{} \\numOWLRobotErrTot{} \\numOWLRobotErrMissLbl{} \\numOWLHermitDangling{}\n"
    )

    for mname, bad_val in (
        ("numEndpointDictCount", "999"),
        ("numKGSA", "0 / 0"),
        ("numKGSA", "31,740 / 0"),
        ("numOWLELViolMerged", "999"),
        ("numOWLRobotErrTot", "999"),
        ("numOWLRobotErrMissLbl", "999"),
        ("numOWLHermitDangling", "999"),
    ):
        mut_path = paper_dir / "numbers.tex"
        mut_path.write_text(f"\\newcommand{{\\{mname}}}{{{bad_val}}}\n")
        _, mismatches, _ = vea.verify_numbers_tex(mut_path, res, tex_files=[probe_tex], repo_root=REPO_ROOT)
        assert any(m[0] == mname for m in mismatches), f"R11.15 mutation of {mname} -> {bad_val!r} was NOT caught! mismatches={mismatches}"


def test_verifier_catches_unmapped_and_undefined_used_macros(tmp_path):
    """R6.17: Any used macro lacking either archive verification or an explicit source-map entry must fail."""
    import verify_evaluation_archive as vea

    metrics_src = REPO_ROOT / "results/archive_verified_metrics.json"
    if not metrics_src.is_file():
        pytest.skip("results/archive_verified_metrics.json not staged")
    res = json.loads(metrics_src.read_text())

    # 1. Defined in numbers.tex and used in TeX, but neither archive-verified nor in non_archive_source_map
    fake_num = tmp_path / "numbers_extra.tex"
    fake_num.write_text("\\newcommand{\\numFakeUnmappedMetric}{42}\n")
    fake_tex = tmp_path / "fake.tex"
    fake_tex.write_text("Value is \\numFakeUnmappedMetric{} and undefined \\numMissingFromDef{}.\n")
    _, mismatches, inv = vea.verify_numbers_tex(fake_num, res, tex_files=[fake_tex], repo_root=REPO_ROOT)
    assert "numFakeUnmappedMetric" in inv["unmapped_used_macros"]
    assert "numMissingFromDef" in inv["missing_from_numbers_tex"]
    assert any(m[0] == "numFakeUnmappedMetric" for m in mismatches)
    assert any(m[0] == "numMissingFromDef" for m in mismatches)


def test_evaluate_owl_compiler_scaling_matches_archived_report():
    """Verify scripts/evaluate_owl_compiler_scaling.py reproduces results/r12_owl_compiler_method_eval.json exactly."""
    import evaluate_owl_compiler_scaling as eocs

    got = eocs.evaluate_compiler_scaling(
        REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn",
        REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz",
        REPO_ROOT / "results/r5_owl_proof_ledger.json",
    )
    expected = json.loads((REPO_ROOT / "results/r12_owl_compiler_method_eval.json").read_text())
    assert got == expected


def test_run_r12_km_owl2dl_audit_offline_and_parsers(tmp_path):
    """Verify scripts/run_r12_km_owl2dl_audit.py offline consistency check and OFN/line parsers."""
    import run_r12_km_owl2dl_audit as km_aud

    audit = km_aud.verify_archived(REPO_ROOT)
    assert audit["expressivity"] == "SRIQ(D)"
    assert audit["logical_axioms"] == 19773
    assert audit["probe_unsat_detected"] is True

    in_ofn = tmp_path / "in.ofn"
    out_ofn = tmp_path / "out.ofn"
    in_ofn.write_text(
        'Prefix(:=<https://w3id.org/nelly/amr#>)\n'
        'Ontology(<https://example.org/o>\n'
        'Annotation(dcterms:issued "2010-03-29"^^xsd:date)\n'
        'Declaration(Datatype(xsd:date))\n'
        'SubClassOf(:A :B)\n'
        ')\n'
    )
    n_removed = km_aud.strip_unused_header_dates(in_ofn, out_ofn)
    assert n_removed == 2
    assert "SubClassOf(:A :B)" in out_ofn.read_text()
    assert "xsd:date" not in out_ofn.read_text()

    prefixes = km_aud.parse_ofn_prefixes(out_ofn)
    consistent, dropped, unsat, pairs = km_aud.parse_km_classify_lines(
        [
            "CONSISTENT 1",
            "DROPPED 0",
            "SUB\t:A\t:B",
            "UNSAT\t:ProbeUnsatClass",
        ],
        prefixes,
    )
    assert consistent is True and dropped == 0
    assert ("https://w3id.org/nelly/amr#A", "https://w3id.org/nelly/amr#B") in pairs
    assert unsat == ["https://w3id.org/nelly/amr#ProbeUnsatClass"]


def test_verifier_rejects_deleted_endpoint_labels_and_predictions():
    """R5c.13: Deleting both labels and predictions for an expected endpoint must raise AssertionError."""
    import verify_evaluation_archive as vea

    y = {"d1": {"s1": 1.0, "s2": 0.0}}
    probs = {
        "m1": {"d1": {"s1": 0.9, "s2": 0.1}},
        "m2": {"d1": {"s1": 0.8, "s2": 0.2}},
    }
    clusters = {"s1": "c1", "s2": "c2"}
    with pytest.raises(AssertionError, match="Missing ground-truth labels"):
        vea.evaluate_strict_panel(y, probs, ["d1", "d2"], clusters, [("m1", "m2")], n_boot=50)


def test_external_pa_entry_point_rejects_deleted_endpoint_and_model(tmp_path):
    """R6.16: Deleting a primary drug or locked model must fail verify_external_pa_archive() BEFORE filtering."""
    import verify_evaluation_archive as vea

    pa_ext_p = REPO_ROOT / "eval_archive/pa_external_eval.json.gz"
    pa_lock_p = REPO_ROOT / "eval_archive/pa_external_predictions_locked.json.gz"
    pa_cv_p = REPO_ROOT / "eval_archive/pa_eval.json.gz"
    proto_p = REPO_ROOT / "results/pa_external_preregistered_protocol.json"
    rec_p = REPO_ROOT / "results/r6_pa_external_label_reconciliation.json"
    if not all(p.is_file() for p in (pa_ext_p, pa_lock_p, pa_cv_p, proto_p, rec_p)):
        pytest.skip("External PA archives/manifests not staged in this working tree")

    pa_cv = vea.load_gz(pa_cv_p)
    cv_ids = set(pa_cv["clusters"].keys())
    proto = json.loads(proto_p.read_text())
    rec = json.loads(rec_p.read_text())
    locked_obj = vea.load_gz(pa_lock_p)
    locked_sha = hashlib.sha256(pa_lock_p.read_bytes()).hexdigest()

    # Case 1: Simultaneously delete a primary drug from labels, probs, drugs_evaluated, and primary_drugs_preregistered
    pa_ext_bad = vea.load_gz(pa_ext_p)
    pa_ext_bad["labels"].pop("ceftazidime", None)
    for m in pa_ext_bad["probs"]:
        pa_ext_bad["probs"][m].pop("ceftazidime", None)
    pa_ext_bad["primary_drugs_preregistered"] = [d for d in pa_ext_bad["primary_drugs_preregistered"] if d != "ceftazidime"]
    pa_ext_bad["drugs_evaluated"] = [d for d in pa_ext_bad["drugs_evaluated"] if d != "ceftazidime"]
    with pytest.raises(AssertionError):
        vea.verify_external_pa_archive(pa_ext_bad, proto, cv_ids, locked_obj, locked_sha, rec, n_boot=50, n_boot_corp=50)

    # Case 2: Drop a locked model from probs
    pa_ext_bad2 = vea.load_gz(pa_ext_p)
    pa_ext_bad2["probs"].pop("baseline_rf", None)
    with pytest.raises(AssertionError):
        vea.verify_external_pa_archive(pa_ext_bad2, proto, cv_ids, locked_obj, locked_sha, rec, n_boot=50, n_boot_corp=50)

    # Case 3 (R6c.6): Swap two cluster assignments while preserving n_clusters == 143
    pa_ext_bad3 = vea.load_gz(pa_ext_p)
    cl_keys = sorted(pa_ext_bad3["clusters"].keys())
    g_a = cl_keys[0]
    g_b = next(g for g in cl_keys[1:] if pa_ext_bad3["clusters"][g] != pa_ext_bad3["clusters"][g_a])
    pa_ext_bad3["clusters"][g_a], pa_ext_bad3["clusters"][g_b] = pa_ext_bad3["clusters"][g_b], pa_ext_bad3["clusters"][g_a]
    with pytest.raises(AssertionError, match="cluster assignments disagree"):
        vea.verify_external_pa_archive(pa_ext_bad3, proto, cv_ids, locked_obj, locked_sha, rec, n_boot=50, n_boot_corp=50)

    # Case 4 (R6c.6): Swap one positive and one negative outcome on the same drug (identical n, n_pos, n_neg)
    pa_ext_bad4 = vea.load_gz(pa_ext_p)
    mer_lbl = pa_ext_bad4["labels"]["meropenem"]
    pos_g = next(g for g, v in sorted(mer_lbl.items()) if float(v) >= 0.5)
    neg_g = next(g for g, v in sorted(mer_lbl.items()) if float(v) < 0.5)
    mer_lbl[pos_g], mer_lbl[neg_g] = mer_lbl[neg_g], mer_lbl[pos_g]
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        vea.verify_external_pa_archive(pa_ext_bad4, proto, cv_ids, locked_obj, locked_sha, rec, n_boot=50, n_boot_corp=50)


def test_blinded_sa_crosswalk_rejects_dropped_model_and_swapped_clusters():
    """R6c.6: Five-study SA lock audit must reject dropped locked models or swapped cluster assignments."""
    import verify_evaluation_archive as vea

    bl_p = REPO_ROOT / "eval_archive/sa_blinded_external_eval.json.gz"
    lock_p = REPO_ROOT / "eval_archive/blinded_external_predictions_locked.json.gz"
    rec5_p = REPO_ROOT / "results/r5_external_label_reconciliation.json"
    if not all(p.is_file() for p in (bl_p, lock_p, rec5_p)):
        pytest.skip("5-study external SA archives/manifests not staged in this working tree")

    bl = vea.load_gz(bl_p)
    locked = vea.load_gz(lock_p)
    h_lock = hashlib.sha256(lock_p.read_bytes()).hexdigest()
    rec5 = json.loads(rec5_p.read_text())

    # Baseline passes with exact 185,488 bit-verified probabilities and exact cluster verification
    ok = vea.verify_blinded_sa_locked_crosswalk(bl, locked, h_lock, rec5)
    assert ok["n_probabilities_bit_verified"] == 185488
    assert ok["clusters_verified_against_lock"] is True
    assert ok["exact_crosswalk_verified"] is True

    # Dropping a locked-and-archived model (e.g. card_rgi_6_0_8_raw) must fail
    bl_bad_model = vea.load_gz(bl_p)
    bl_bad_model["probs"].pop("card_rgi_6_0_8_raw")
    with pytest.raises(AssertionError, match="archived model set disagrees"):
        vea.verify_blinded_sa_locked_crosswalk(bl_bad_model, locked, h_lock, rec5)

    # Swapping two cluster assignments must fail
    bl_bad_cl = vea.load_gz(bl_p)
    ks = sorted(bl_bad_cl["clusters"].keys())
    g0 = ks[0]
    g1 = next(g for g in ks[1:] if bl_bad_cl["clusters"][g] != bl_bad_cl["clusters"][g0])
    bl_bad_cl["clusters"][g0], bl_bad_cl["clusters"][g1] = bl_bad_cl["clusters"][g1], bl_bad_cl["clusters"][g0]
    with pytest.raises(AssertionError, match="cluster assignments disagree"):
        vea.verify_blinded_sa_locked_crosswalk(bl_bad_cl, locked, h_lock, rec5)


def test_live_source_field_verifier_passes_and_rejects_missing_field(tmp_path):
    """R6c.7: Every non-archive used macro must resolve to an existing file AND JSON key path on disk."""
    import verify_evaluation_archive as vea

    metrics_src = REPO_ROOT / "results/archive_verified_metrics.json"
    if not metrics_src.is_file():
        pytest.skip("results/archive_verified_metrics.json not staged in this working tree")

    res = json.loads(metrics_src.read_text())
    probe_numbers_txt = (
        "\\newcommand{\\numOWLGenePrefixed}{518}\n"
        "\\newcommand{\\numPAICOprDMemIQR}{[0.01, 0.02]}\n"
    )
    ok_dir = tmp_path / "ok_paper"
    ok_dir.mkdir()
    ok_num = ok_dir / "numbers.tex"
    ok_tex = ok_dir / "probe.tex"
    ok_num.write_text(probe_numbers_txt)
    ok_tex.write_text("Used macro: \\numOWLGenePrefixed{} and \\numPAICOprDMemIQR{}.\n")
    _, _, inv = vea.verify_numbers_tex(ok_num, res, tex_files=[ok_tex], repo_root=REPO_ROOT)
    assert inv["source_field_errors"] == []
    assert inv["unmapped_used_macros"] == []
    assert inv["missing_from_numbers_tex"] == []
    assert set(inv["used_non_archive_source_map"]) == {"numOWLGenePrefixed", "numPAICOprDMemIQR"}

    # Build a minimal tmp repo layout where a mapped JSON file lacks the cited field -> MUST fail!
    fake_paper = tmp_path / "paper"
    fake_results = tmp_path / "results"
    fake_paper.mkdir()
    fake_results.mkdir()
    (fake_paper / "numbers.tex").write_text(probe_numbers_txt)
    (fake_paper / "probe.tex").write_text("Used macro: \\numOWLGenePrefixed{} and \\numPAICOprDMemIQR{}.\n")
    (fake_results / "r4_owl_proof_audit.json").write_text(json.dumps({"entity_class_breakdown": {}}))
    # R9.16 regression test: emptying a nested leaf under a previously container-mapped path MUST fail!
    (fake_results / "r8_repaired_tb_pa_summary.json").write_text(
        json.dumps({"pa": {"pa_50_interchange": {"v9_sio_do_full": {}}}})
    )
    _, bad_mismatches, bad_inv = vea.verify_numbers_tex(
        fake_paper / "numbers.tex", res, tex_files=[fake_paper / "probe.tex"]
    )
    assert any(e[0] == "numOWLGenePrefixed" for e in bad_inv["source_field_errors"])
    assert any(e[0] == "numPAICOprDMemIQR" for e in bad_inv["source_field_errors"])
    assert any(m[0] == "numOWLGenePrefixed" for m in bad_mismatches)
    assert any(m[0] == "numPAICOprDMemIQR" for m in bad_mismatches)


def test_bundled_data_manifest_and_r12_archives():
    """Verify all 7 bundled derived packs match data/MANIFEST.sha256.json and all 3 R12 eval archives load cleanly."""
    man_p = REPO_ROOT / "data/MANIFEST.sha256.json"
    assert man_p.is_file(), "Missing bundled data/MANIFEST.sha256.json"
    man = json.loads(man_p.read_text())
    assert len(man["files"]) == 10
    for fn, meta in man["files"].items():
        fp = REPO_ROOT / "data" / fn
        assert fp.is_file(), f"Missing bundled derived pack: {fn}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"], f"SHA-256 mismatch on {fn}"

    sa_a = json.loads(gzip.open(REPO_ROOT / "eval_archive/r12_sa_audited_eval.json.gz", "rt").read())
    assert sa_a["schema"] == "causamr-r12-sa-audited-eval-v1"
    assert "v9_sio_do_audited_monotone_cal" in sa_a["arms"]
    assert "v9_sio_do_audited_monotone_no_curated_cal" in sa_a["arms"]
    assert set(sa_a["leave_det_out"].keys()) >= {"ermB", "fus_family", "tetL", "lnu_lsa"}

    tb_a = json.loads(gzip.open(REPO_ROOT / "eval_archive/r12_tb_decisive_eval.json.gz", "rt").read())
    assert tb_a["schema"] == "causamr-r12-tb-decisive-eval-v1"
    assert set(tb_a["zsub_bdq_cfz"].keys()) >= {
        "causamr_monotone_full", "causamr_monotone_nc", "asserted_circ_nc", "graph_only_nc", "l2_lr", "null_kg"
    }
    assert "causamr_monotone_full" in tb_a["cv16d"]

    pa_a = json.loads(gzip.open(REPO_ROOT / "eval_archive/r12_pa_v2_eval.json.gz", "rt").read())
    assert pa_a["schema"] == "causamr-r12-pa-v2-38loci-eval-v1"
    assert set(pa_a["arms"].keys()) >= {
        "causamr_monotone_full", "causamr_monotone_nc", "graph_only_full", "asserted_circ_nc", "null_kg", "l2_lr", "rf"
    }
    assert pa_a["arms"]["causamr_monotone_full"]["batch_size"] == 64


def test_km_owl2dl_audit_and_direct_preserving_asserted_only():
    """Verify full OWL 2 DL km verification artifact (R12.11) and 100% direct ledger retention in Asserted-only (R12.1)."""
    km_p = REPO_ROOT / "results/r12_km_owl2dl_audit.json"
    assert km_p.is_file(), "Missing results/r12_km_owl2dl_audit.json"
    km = json.loads(km_p.read_text())
    assert km["consistent"] is True
    assert km["dropped_axioms"] == 0
    assert km["n_unsatisfiable_classes"] == 0
    assert km["compiled_circuit_exact_match_with_elk"] is True
    assert km["probe_unsat_detected"] is True
    assert any("ProbeUnsatClass" in ln for ln in km["probe_unsat_lines"])

    # Verify direct-preserving Asserted-only retains 100% of direct ledger assertions (37 TB, 50 PA, 78 SA)
    from causamr.owl_circuit_compiler import compile_circuits_from_owl
    ofn_p = REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn"
    elk_p = REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz"
    pairs = set()
    with gzip.open(elk_p, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("child\t"):
                continue
            parts = ln.split("\t")
            if len(parts) >= 2:
                pairs.add((parts[0].strip("<>"), parts[1].strip("<>")))
    led = json.loads((REPO_ROOT / "results/r5_owl_proof_ledger.json").read_text())
    compiled, _ = compile_circuits_from_owl(ofn_p, pairs)
    compiled_no_chains, led_no_chains = compile_circuits_from_owl(ofn_p, pairs, include_chain_roles=False)
    assert len(led_no_chains) == 165
    for sp, expected_direct in [("tb", 37), ("pa", 50), ("sa", 78)]:
        direct_entries = [e for e in led["entries"] if e["pathogen"] == sp and e["derivation_rule"] == "direct_existential_axiom"]
        assert len(direct_entries) == expected_direct
        # Direct roles live in per_drug_roles (excluding chain-derived role types) PLUS chromosomal_inactivators enzymes
        c = compiled_no_chains[sp]
        kept = set()
        for dr, roles in c["per_drug_roles"].items():
            for rt, ents in roles.items():
                for e in ents:
                    kept.add((dr, rt, e))
        for enz, meta in c.get("chromosomal_inactivators", {}).items():
            for dr in meta.get("drugs", []):
                kept.add((dr, "chr_inactivator", enz))
        for e in direct_entries:
            assert (e["drug"], e["role_type"], e["entity"]) in kept, f"Missing direct role in {sp}: {e}"

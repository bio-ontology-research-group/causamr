"""Portable tests for the independent pure-OWL circuit compiler & inert-graph factorial deduction (R5.1-R5.3)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from causamr.do_intervention import compile_do_circuit_spec, extract_sample_do_state, forward_do_circuit_numpy_fp64
from causamr.owl_circuit_compiler import (
    build_direct_assertion_subclass_pairs,
    compile_circuits_from_owl,
    diff_circuits_bidirectional,
    materialize_chain_roles_ofn,
)

INERT = "https://example.org/inert#"

INERT_OFN = """Prefix(:=<https://example.org/inert#>)
Prefix(sio:=<http://semanticscience.org/resource/>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)

Ontology(<https://example.org/inert#kb>
SubObjectPropertyOf(ObjectPropertyChain(sio:SIO_000068 :mediates_efflux_of) :mediates_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :mediates_efflux_of) :represses_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:positively_regulates_expression_of :mediates_efflux_of) :activates_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :inactivates_drug) :represses_inactivation_of)

EquivalentClasses(:EffluxPumpOf_xx_D1 ObjectSomeValuesFrom(:mediates_efflux_of :Drug_1))
EquivalentClasses(:EffluxRepressorOf_xx_D1 ObjectSomeValuesFrom(:represses_efflux_of :Drug_1))
EquivalentClasses(:EffluxActivatorOf_xx_D1 ObjectSomeValuesFrom(:activates_efflux_of :Drug_1))
EquivalentClasses(:PorinOf_xx_D2 ObjectSomeValuesFrom(:mediates_influx_of :Drug_2))
EquivalentClasses(:ChrInactivatorOf_xx_D2 ObjectSomeValuesFrom(:inactivates_drug :Drug_2))
EquivalentClasses(:ChrInactRepressorOf_xx_D2 ObjectSomeValuesFrom(:represses_inactivation_of :Drug_2))

AnnotationAssertion(rdfs:label :Complex_xx_C_pump "xx:C_pump"@en)
SubClassOf(:Complex_xx_C_pump ObjectSomeValuesFrom(:mediates_efflux_of :Drug_1))

AnnotationAssertion(rdfs:label :Gene_xx_G_sub1 "xx:G_sub1"@en)
SubClassOf(:Gene_xx_G_sub1 ObjectSomeValuesFrom(sio:SIO_000068 :Complex_xx_C_pump))

AnnotationAssertion(rdfs:label :Gene_xx_G_sub2 "xx:G_sub2"@en)
SubClassOf(:Gene_xx_G_sub2 ObjectSomeValuesFrom(sio:SIO_000068 :Complex_xx_C_pump))

AnnotationAssertion(rdfs:label :Gene_xx_G_rep "xx:G_rep"@en)
SubClassOf(:Gene_xx_G_rep ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_xx_C_pump))

AnnotationAssertion(rdfs:label :Gene_xx_G_act "xx:G_act"@en)
SubClassOf(:Gene_xx_G_act ObjectSomeValuesFrom(:positively_regulates_expression_of :Complex_xx_C_pump))

AnnotationAssertion(rdfs:label :Gene_xx_G_porin "xx:G_porin"@en)
SubClassOf(:Gene_xx_G_porin ObjectSomeValuesFrom(:mediates_influx_of :Drug_2))

AnnotationAssertion(rdfs:label :Gene_xx_G_enz "xx:G_enz"@en)
SubClassOf(:Gene_xx_G_enz ObjectSomeValuesFrom(:inactivates_drug :Drug_2))

AnnotationAssertion(rdfs:label :Gene_xx_G_enz_rep "xx:G_enz_rep"@en)
SubClassOf(:Gene_xx_G_enz_rep ObjectSomeValuesFrom(:negatively_regulates_expression_of :Gene_xx_G_enz))

AnnotationAssertion(rdfs:label :Gene_xx_G_unrel "xx:G_unrel"@en)
)
"""


def _inert_elk_pairs() -> set[tuple[str, str]]:
    """Exact ELK SubClassOf consequences of INERT_OFN."""
    return {
        (INERT + "Gene_xx_G_sub1", INERT + "EffluxPumpOf_xx_D1"),
        (INERT + "Gene_xx_G_sub2", INERT + "EffluxPumpOf_xx_D1"),
        (INERT + "Complex_xx_C_pump", INERT + "EffluxPumpOf_xx_D1"),
        (INERT + "Gene_xx_G_rep", INERT + "EffluxRepressorOf_xx_D1"),
        (INERT + "Gene_xx_G_act", INERT + "EffluxActivatorOf_xx_D1"),
        (INERT + "Gene_xx_G_porin", INERT + "PorinOf_xx_D2"),
        (INERT + "Gene_xx_G_enz", INERT + "ChrInactivatorOf_xx_D2"),
        (INERT + "Gene_xx_G_enz_rep", INERT + "ChrInactRepressorOf_xx_D2"),
    }


def _expected_inert_circuit() -> dict:
    return {
        "drugs": {"D1": INERT + "Drug_1", "D2": INERT + "Drug_2"},
        "complexes": {
            "C_pump": {
                "subunits": ["G_sub1", "G_sub2"],
                "repressors": ["G_rep"],
                "activators": ["G_act"],
                "drugs": ["D1"],
            }
        },
        "chromosomal_inactivators": {
            "G_enz": {"repressors": ["G_enz_rep"], "activators": [], "drugs": ["D2"]}
        },
        "porin_repressors": {},
        "per_drug_roles": {
            "D1": {
                "efflux_activator": ["G_act"],
                "efflux_pump": ["G_sub1", "G_sub2"],
                "efflux_repressor": ["G_rep"],
            },
            "D2": {
                "chr_inact_repressor": ["G_enz_rep"],
                "chr_inactivator": ["G_enz"],
                "porin": ["G_porin"],
            },
        },
    }


def test_independent_compilation_and_proof_ledger_on_inert_fixture(tmp_path):
    """R5.1 & R5.2: Independent compiler reconstructs full circuit strictly from OWL without species dicts."""
    ofn_file = tmp_path / "inert.ofn"
    ofn_file.write_text(INERT_OFN)

    compiled, ledger = compile_circuits_from_owl(ofn_file, _inert_elk_pairs(), include_chain_roles=True)
    assert list(compiled.keys()) == ["xx"]
    expected = _expected_inert_circuit()
    assert compiled["xx"] == expected

    # Every ledger entry must carry non-empty OWL premises literally present in INERT_OFN
    assert len(ledger) == 7
    rules = {x["entity"]: x["derivation_rule"] for x in ledger}
    assert rules["G_sub1"] == "property_chain_1"
    assert rules["G_rep"] == "property_chain_2"
    assert rules["G_act"] == "property_chain_3"
    assert rules["G_enz_rep"] == "property_chain_4"
    assert rules["G_porin"] == "direct_existential_axiom"
    assert rules["G_enz"] == "direct_existential_axiom"
    for entry in ledger:
        assert all(p and (p in INERT_OFN) for p in entry["premises"]), f"Unchecked premise: {entry}"


def test_complete_compiler_invariance_under_individual_bridge_rewrites(tmp_path):
    """R5.2: Individual equivalent bridge rewrites preserve FULL compiled circuit (complexes + chr_inact + roles)."""
    rewrites = [
        ("G_rep_bridge", ":Gene_xx_G_rep", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_xx_C_pump)"),
        ("G_sub1_bridge", ":Gene_xx_G_sub1", "ObjectSomeValuesFrom(sio:SIO_000068 :Complex_xx_C_pump)"),
        ("G_enz_rep_bridge", ":Gene_xx_G_enz_rep", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Gene_xx_G_enz)"),
        ("C_pump_drug_bridge", ":Complex_xx_C_pump", "ObjectSomeValuesFrom(:mediates_efflux_of :Drug_1)"),
    ]
    expected = _expected_inert_circuit()
    for name, subj, expr in rewrites:
        old_ax = f"SubClassOf({subj} {expr})"
        assert old_ax in INERT_OFN
        bname = f":Bridge_{name}"
        rw_ofn = INERT_OFN.replace(
            old_ax,
            f"EquivalentClasses({bname} {expr})\nSubClassOf({subj} {bname})",
        )
        p = tmp_path / f"{name}.ofn"
        p.write_text(rw_ofn)
        # ELK closure under the equivalent bridge adds SubClassOf(subj, Bridge) while preserving all role entailments
        pairs = set(_inert_elk_pairs())
        pairs.add((INERT + subj[1:], INERT + bname[1:]))
        compiled, _ = compile_circuits_from_owl(p, pairs, include_chain_roles=True)
        assert compiled["xx"] == expected, f"Complete compiler failed invariance on {name}"


def test_bidirectional_diff_detects_missing_extra_and_empty_placeholders():
    """R5.1: Bidirectional diff exposes missing fields, extra fields, and empty placeholder keys."""
    base = _expected_inert_circuit()
    shipped = {
        "taxon": "NCBITaxon:0",
        "drugs": dict(base["drugs"]),
        "complexes": {
            "C_pump": {
                "subunits": ["G_sub1", "G_sub2", "G_missing_in_compiled"],
                "repressors": ["G_rep"],
                "activators": ["G_act"],
                "drugs": ["D1"],
            }
        },
        "chromosomal_inactivators": dict(base["chromosomal_inactivators"]),
        "per_drug_roles": {
            "D1": {**base["per_drug_roles"]["D1"], "porin": []},  # empty placeholder key
            "D2": {"chr_inactivator": ["G_enz"], "porin": ["G_porin"]},  # missing G_enz_rep -> extra in compiled!
        },
    }
    diff = diff_circuits_bidirectional(base, shipped)
    assert diff["nonempty_semantics_identical"] is False
    assert diff["aro_iri_semantics_identical"] is False
    assert diff["top_level_missing_in_compiled"] == ["taxon"]
    assert diff["complexes_field_diffs"]["C_pump"]["subunits"]["missing_in_compiled"] == ["G_missing_in_compiled"]
    assert diff["role_nonempty_diffs"]["D2:chr_inact_repressor"]["extra_in_compiled"] == ["G_enz_rep"]
    assert diff["role_empty_placeholder_keys_in_shipped_only"] == ["D1:porin"]

    # R5c.6: Drug-name spelling alias ('D1_alias' vs 'D1') with identical ARO IRI must expose raw diff
    # while certifying exact ARO-IRI semantic identity across ALL roles (including aliased drug)!
    aliased = {
        "drugs": {"D1_alias": base["drugs"]["D1"], "D2": base["drugs"]["D2"]},
        "complexes": {
            "C_pump": {
                **base["complexes"]["C_pump"],
                "drugs": ["D1_alias"],
            }
        },
        "chromosomal_inactivators": dict(base["chromosomal_inactivators"]),
        "per_drug_roles": {"D1_alias": base["per_drug_roles"]["D1"], "D2": base["per_drug_roles"]["D2"]},
    }
    diff_alias = diff_circuits_bidirectional(base, aliased)
    assert diff_alias["raw_spelling_identical"] is False
    assert diff_alias["aro_iri_semantics_identical"] is True
    assert base["drugs"]["D1"] in diff_alias["aro_iri_aliases"]
    assert diff_alias["n_aliased_roles_verified_by_aro_iri"] == 4
    assert diff_alias["n_roles_verified_by_aro_iri"] == 7


def test_inert_factorial_deduction_isolates_chain_wiring(tmp_path):
    """R5.3: Holding direct assertions fixed on an inert ontology, toggling ONLY Chains 1-4 isolates epistasis."""
    ofn_file = tmp_path / "inert.ofn"
    ofn_file.write_text(INERT_OFN)
    pairs = _inert_elk_pairs()
    circ_full, _ = compile_circuits_from_owl(ofn_file, pairs, include_chain_roles=True)
    circ_dir, _ = compile_circuits_from_owl(ofn_file, pairs, include_chain_roles=False)

    drug_iris = [INERT + "Drug_1", INERT + "Drug_2"]
    spec_full = compile_do_circuit_spec(circ_full["xx"], drug_iris)
    spec_dir = compile_do_circuit_spec(circ_dir["xx"], drug_iris)

    rng = np.random.default_rng(20261228)
    for _ in range(50):
        def _rand_params(spec):
            ng, nd = spec["num_entities"], spec["num_drugs"]
            return {
                "do_raw_eta_pump_lof": np.array(rng.uniform(-1.0, 3.0), dtype=np.float64),
                "do_raw_eta_rep_lof": np.array(rng.uniform(-1.0, 3.0), dtype=np.float64),
                "do_raw_eta_porin_lof": np.array(rng.uniform(-1.0, 3.0), dtype=np.float64),
                "do_raw_eta_act_lof": np.array(rng.uniform(-1.0, 3.0), dtype=np.float64),
                "do_raw_eta_acq": np.array(rng.uniform(-1.0, 3.0), dtype=np.float64),
                "do_raw_eta_mis": rng.uniform(-2.0, 2.0, size=(ng,)).astype(np.float64),
                "do_raw_eta_prom": rng.uniform(-2.0, 2.0, size=(ng,)).astype(np.float64),
                "do_raw_entity_w": rng.uniform(-1.0, 2.0, size=(ng,)).astype(np.float64),
                "do_raw_alpha_porin": rng.uniform(-2.0, 2.0, size=(nd,)).astype(np.float64),
                "do_raw_beta_act": rng.uniform(-2.0, 2.0, size=(nd,)).astype(np.float64),
                "do_raw_gamma_efflux": rng.uniform(-1.0, 3.0, size=(nd,)).astype(np.float64),
                "do_raw_gamma_inact": rng.uniform(-1.0, 3.0, size=(nd,)).astype(np.float64),
                "do_raw_gamma_bypass": rng.uniform(-1.0, 3.0, size=(nd,)).astype(np.float64),
            }

        pf = _rand_params(spec_full)
        pd = _rand_params(spec_dir)
        # Direct assertion (porin LoF on D2) remains active in BOTH circuits!
        ev_porin = [{"feature": "TBGENE:G_porin|LOF", "subtype": "POINT_DISRUPT"}]
        zf_p = forward_do_circuit_numpy_fp64(extract_sample_do_state(ev_porin, spec_full).astype(np.float64), spec_full, pf)
        zd_p = forward_do_circuit_numpy_fp64(extract_sample_do_state(ev_porin, spec_dir).astype(np.float64), spec_dir, pd)
        assert zf_p[1, 0] > 0.0 and zd_p[1, 0] > 0.0
        assert abs(zf_p[0, 0]) < 1e-12 and abs(zd_p[0, 0]) < 1e-12

        # Chain-deduced repressor + subunit epistasis on D1 activates ONLY in full ELK circuit; zero in direct-only!
        ev_rep = [{"feature": "TBGENE:G_rep|LOF", "subtype": "POINT_DISRUPT"}]
        ev_dbl = ev_rep + [{"feature": "TBGENE:G_sub1|LOF", "subtype": "POINT_DISRUPT"}]
        zf_r = forward_do_circuit_numpy_fp64(extract_sample_do_state(ev_rep, spec_full).astype(np.float64), spec_full, pf)
        zf_d = forward_do_circuit_numpy_fp64(extract_sample_do_state(ev_dbl, spec_full).astype(np.float64), spec_full, pf)
        zd_r = forward_do_circuit_numpy_fp64(extract_sample_do_state(ev_rep, spec_dir).astype(np.float64), spec_dir, pd)
        assert zf_r[0, 0] > 0.0 and zf_d[0, 0] < zf_r[0, 0]
        assert abs(zd_r[0, 0]) < 1e-12
        # Unrelated drug D2 stays strictly invariant (0.0)
        assert abs(zf_r[1, 0]) < 1e-12 and abs(zf_d[1, 0]) < 1e-12


def test_label_only_edit_invariance_on_inert_fixture(tmp_path):
    """R7.4: Editing or deleting rdfs:label annotations must never drop entailed OWL roles."""
    expected = _expected_inert_circuit()
    # Case 1: Strip pathogen prefix from display label ('xx:G_porin' -> 'G_porin')
    ofn_no_prefix = INERT_OFN.replace('"xx:G_porin"@en', '"G_porin"@en')
    p1 = tmp_path / "inert_no_prefix.ofn"
    p1.write_text(ofn_no_prefix)
    c1, l1 = compile_circuits_from_owl(p1, _inert_elk_pairs(), include_chain_roles=True)
    assert c1["xx"] == expected
    assert len(l1) == 7

    # Case 2: Delete rdfs:label annotation completely while keeping Declaration(Class(...))
    ofn_decl_no_label = INERT_OFN.replace(
        'AnnotationAssertion(rdfs:label :Gene_xx_G_porin "xx:G_porin"@en)',
        "Declaration(Class(:Gene_xx_G_porin))",
    )
    p2 = tmp_path / "inert_no_label.ofn"
    p2.write_text(ofn_decl_no_label)
    c2, l2 = compile_circuits_from_owl(p2, _inert_elk_pairs(), include_chain_roles=True)
    assert c2["xx"] == expected
    assert len(l2) == 7

    # Case 3 (R7c.1): Duplicate prefixed label across two distinct declared IRIs must never merge entities
    ofn_dup_lbl = INERT_OFN.replace('"xx:G_sub2"@en', '"xx:G_sub1"@en')
    p3 = tmp_path / "inert_dup_label.ofn"
    p3.write_text(ofn_dup_lbl)
    c3, l3 = compile_circuits_from_owl(p3, _inert_elk_pairs(), include_chain_roles=True)
    assert c3["xx"] == expected
    assert c3["xx"]["complexes"]["C_pump"]["subunits"] == ["G_sub1", "G_sub2"]
    assert c3["xx"]["per_drug_roles"]["D1"]["efflux_pump"] == ["G_sub1", "G_sub2"]
    assert len(l3) == 7

    # Case 4 (R7c.1): Cross-collision where G_sub1 loses its label and G_sub2 takes "xx:G_sub1"
    ofn_cross_dup = INERT_OFN.replace(
        'AnnotationAssertion(rdfs:label :Gene_xx_G_sub1 "xx:G_sub1"@en)',
        "Declaration(Class(:Gene_xx_G_sub1))",
    ).replace('"xx:G_sub2"@en', '"xx:G_sub1"@en')
    p4 = tmp_path / "inert_cross_dup.ofn"
    p4.write_text(ofn_cross_dup)
    c4, l4 = compile_circuits_from_owl(p4, _inert_elk_pairs(), include_chain_roles=True)
    assert c4["xx"] == expected
    assert len(l4) == 7


def test_r9_3_label_fallback_collision_dda_and_label_swap_bac_counterexamples(tmp_path):
    """R9.3: Explicit DDA (fallback collision onto a third unique label) and BAC (label swap) counterexamples.

    Distinct declared IRIs A, B, C must retain exact 1-to-1 IRI identity under ANY rdfs:label edits,
    never merging roles (DDA) or swapping entity identities (BAC), while still restoring punctuation
    when sanitize_id(label) matches the declared IRI suffix.
    """
    template = """Prefix(:=<https://example.org/inert#>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)

Ontology(<https://example.org/inert#kb>
Declaration(Class(:Drug_1))
Declaration(Class(:TargetOf_xx_D1))
EquivalentClasses(:TargetOf_xx_D1 ObjectSomeValuesFrom(:is_molecular_target_of :Drug_1))
Declaration(Class(:Gene_xx_A))
AnnotationAssertion(rdfs:label :Gene_xx_A "xx:{la}"@en)
SubClassOf(:Gene_xx_A ObjectSomeValuesFrom(:is_molecular_target_of :Drug_1))
Declaration(Class(:Gene_xx_B))
AnnotationAssertion(rdfs:label :Gene_xx_B "xx:{lb}"@en)
SubClassOf(:Gene_xx_B ObjectSomeValuesFrom(:is_molecular_target_of :Drug_1))
Declaration(Class(:Gene_xx_C))
AnnotationAssertion(rdfs:label :Gene_xx_C "xx:{lc}"@en)
SubClassOf(:Gene_xx_C ObjectSomeValuesFrom(:is_molecular_target_of :Drug_1))
Declaration(Class(:Gene_xx_erm_A_))
AnnotationAssertion(rdfs:label :Gene_xx_erm_A_ "xx:erm(A)"@en)
SubClassOf(:Gene_xx_erm_A_ ObjectSomeValuesFrom(:is_molecular_target_of :Drug_1))
)
"""
    pairs = {
        (INERT + "Gene_xx_A", INERT + "TargetOf_xx_D1"),
        (INERT + "Gene_xx_B", INERT + "TargetOf_xx_D1"),
        (INERT + "Gene_xx_C", INERT + "TargetOf_xx_D1"),
        (INERT + "Gene_xx_erm_A_", INERT + "TargetOf_xx_D1"),
    }
    for tag, (la, lb, lc) in (
        ("ABC", ("A", "B", "C")),
        ("DDA", ("D", "D", "A")),
        ("BAC", ("B", "A", "C")),
        ("DDD", ("D", "D", "D")),
    ):
        ofn_p = tmp_path / f"case_{tag}.ofn"
        ofn_p.write_text(template.format(la=la, lb=lb, lc=lc), encoding="utf-8")
        compiled, ledger = compile_circuits_from_owl(ofn_p, pairs, include_chain_roles=True)
        # All 4 distinct IRIs preserved with exact identity (no DDA merge, no BAC swap, erm(A) punctuation restored!)
        assert compiled["xx"]["per_drug_roles"]["D1"]["target"] == ["A", "B", "C", "erm(A)"], f"Failed on {tag}"
        by_iri = {row["entity_iri"]: row["entity"] for row in ledger}
        assert by_iri == {
            INERT + "Gene_xx_A": "A",
            INERT + "Gene_xx_B": "B",
            INERT + "Gene_xx_C": "C",
            INERT + "Gene_xx_erm_A_": "erm(A)",
        }, f"Identity swap/merge on {tag}: {by_iri}"


def test_inferred_vs_materialized_chain_parity_and_offline_closure_audit(tmp_path):
    """R7.5 & R7.14: Bundled offline ELK closure reproduces 312/312 ARO-IRI roles, ledger, and exact materialized parity."""
    import gzip
    import json

    ofn_p = REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn"
    closure_p = REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz"
    shipped_p = REPO_ROOT / "ontology/causal-circuit-spec-sio.json"
    ledger_p = REPO_ROOT / "results/r5_owl_proof_ledger.json"
    if not all(p.is_file() for p in (ofn_p, closure_p, shipped_p, ledger_p)):
        pytest.skip("Bundled ontology closure or spec files not present")

    pairs: set[tuple[str, str]] = set()
    with gzip.open(closure_p, "rt", encoding="utf-8") as f:
        for line in f:
            parts = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0].startswith("http") and parts[1].startswith("http"):
                pairs.add((parts[0], parts[1]))
    assert len(pairs) >= 12000
    compiled_elk, ledger_elk = compile_circuits_from_owl(ofn_p, pairs, include_chain_roles=True)
    shipped = json.loads(shipped_p.read_text(encoding="utf-8"))
    ref_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))

    # 1. Exact 312/312 ARO-IRI equivalence against shipped spec and proof ledger
    total_roles = 0
    for pk in ("tb", "pa", "sa"):
        d = diff_circuits_bidirectional(compiled_elk[pk], shipped["circuits"][pk])
        assert d["aro_iri_semantics_identical"] is True, f"ARO-IRI mismatch in {pk}: {d}"
        total_roles += d["n_roles_verified_by_aro_iri"]
    assert total_roles == 312
    assert len(ledger_elk) == len(ref_ledger["entries"]) == 312

    # 2. Exact inferred-vs-materialized parity (explicit chain-free assertions produce identical circuits + fp64 outputs)
    mat_ofn_text = materialize_chain_roles_ofn(ofn_p.read_text(encoding="utf-8"), ledger_elk)
    mat_ofn = tmp_path / "materialized.ofn"
    mat_ofn.write_text(mat_ofn_text, encoding="utf-8")
    mat_pairs = build_direct_assertion_subclass_pairs(mat_ofn_text)
    compiled_mat, _ = compile_circuits_from_owl(mat_ofn, mat_pairs, include_chain_roles=True)
    assert compiled_mat == compiled_elk

    rng = np.random.default_rng(20261229)
    probe_events = {
        "tb": [[{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}], [{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}, {"feature": "TBGENE:mmpS5|LOF", "subtype": "POINT_DISRUPT"}]],
        "pa": [[{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}], [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}]],
        "sa": [[{"feature": "GENE:mecA", "subtype": "ACQUIRED"}], [{"feature": "GENE:blaZ", "subtype": "ACQUIRED"}]],
    }
    for pk in ("tb", "pa", "sa"):
        drug_iris = list(compiled_elk[pk]["drugs"].values())
        s_elk = compile_do_circuit_spec(compiled_elk[pk], drug_iris)
        s_mat = compile_do_circuit_spec(compiled_mat[pk], drug_iris)
        ng, nd = s_elk["num_entities"], s_elk["num_drugs"]
        params = {
            "do_raw_eta_pump_lof": np.array(1.2, dtype=np.float64),
            "do_raw_eta_rep_lof": np.array(1.1, dtype=np.float64),
            "do_raw_eta_porin_lof": np.array(0.9, dtype=np.float64),
            "do_raw_eta_act_lof": np.array(0.8, dtype=np.float64),
            "do_raw_eta_acq": np.array(1.0, dtype=np.float64),
            "do_raw_eta_mis": rng.uniform(-1.0, 1.0, size=(ng,)).astype(np.float64),
            "do_raw_eta_prom": rng.uniform(-1.0, 1.0, size=(ng,)).astype(np.float64),
            "do_raw_entity_w": rng.uniform(-0.5, 1.5, size=(ng,)).astype(np.float64),
            "do_raw_alpha_porin": rng.uniform(-1.0, 1.0, size=(nd,)).astype(np.float64),
            "do_raw_beta_act": rng.uniform(-1.0, 1.0, size=(nd,)).astype(np.float64),
            "do_raw_gamma_efflux": rng.uniform(-0.5, 2.0, size=(nd,)).astype(np.float64),
            "do_raw_gamma_inact": rng.uniform(-0.5, 2.0, size=(nd,)).astype(np.float64),
            "do_raw_gamma_bypass": rng.uniform(-0.5, 2.0, size=(nd,)).astype(np.float64),
        }
        for evs in probe_events[pk]:
            z_e = forward_do_circuit_numpy_fp64(extract_sample_do_state(evs, s_elk).astype(np.float64), s_elk, params)
            z_m = forward_do_circuit_numpy_fp64(extract_sample_do_state(evs, s_mat).astype(np.float64), s_mat, params)
            assert float(np.max(np.abs(z_e - z_m))) == 0.0

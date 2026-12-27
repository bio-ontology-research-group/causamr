"""Tests for MechanisticPairedModel and v6 mechanistic KG prior."""
from pathlib import Path
import numpy as np
import pytest
import torch

from causamr.kg_prior import (
    MODES, OBO, compile_kg_prior, load_mechanistic_kg,
)
from causamr.model import (
    MechanisticPairedModel, encode_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[6]
V6 = REPO_ROOT / "pathogen-data/mrsa/knowledge-ontology/mechanistic-kg-v6.json"

BENCHMARK_DRUGS = [
    OBO + "ARO_0000008",  # cefoxitin
    OBO + "ARO_0000036",  # ciprofloxacin
    OBO + "ARO_0000066",  # clindamycin
    OBO + "ARO_0000006",  # erythromycin
    OBO + "ARO_0000056",  # oxacillin
]


@pytest.mark.skipif(not V6.exists(), reason="v6 mechanistic KG required")
def test_pairwise_mechanistic_phi_specificity():
    kg, _ = load_mechanistic_kg(V6)
    prior = compile_kg_prior(kg, BENCHMARK_DRUGS, mode="mechanistic_full")
    phi = prior["pairwise_phi"]

    meca = next(k for k in phi if k.endswith("|mecA"))
    blaz = next(k for k in phi if k.endswith("|blaZ"))
    gyra = next(k for k in phi if k.endswith("|gyrA_S84L"))
    erma = next(k for k in phi if k.endswith("|erm(A)"))
    msra = next(k for k in phi if k.endswith("|msr(A)"))
    lnua = next(k for k in phi if k.endswith("|lnu(A)"))

    # Drug indices: 0=cefoxitin, 1=ciprofloxacin, 2=clindamycin, 3=erythromycin, 4=oxacillin
    # mecA: exact_drug + direct_target_overlap + target_mech_match on cefoxitin (0) & oxacillin (4), NOT cipro (1)
    assert phi[meca][0, 0] == 1.0 and phi[meca][0, 2] == 1.0 and phi[meca][0, 5] == 1.0
    assert phi[meca][4, 0] == 1.0 and phi[meca][4, 2] == 1.0 and phi[meca][4, 5] == 1.0
    assert phi[meca][1, 0] == 0.0 and phi[meca][1, 2] == 0.0

    # blaZ: penicillinase does NOT match beta-lactamase-resistant cefoxitin (0) or oxacillin (4)
    assert phi[blaz][0, 0] == 0.0 and phi[blaz][0, 1] == 0.0
    assert phi[blaz][4, 0] == 0.0 and phi[blaz][4, 1] == 0.0

    # gyrA_S84L: matches ciprofloxacin (1) via exact drug + direct target (gyrA) + target_mech
    assert phi[gyra][1, 0] == 1.0 and phi[gyra][1, 2] == 1.0 and phi[gyra][1, 5] == 1.0
    assert phi[gyra][0, 0] == 0.0 and phi[gyra][3, 0] == 0.0

    # erm(A): matches BOTH clindamycin (2) and erythromycin (3) via exact drug + 23S rRNA target
    assert phi[erma][2, 0] == 1.0 and phi[erma][2, 2] == 1.0
    assert phi[erma][3, 0] == 1.0 and phi[erma][3, 2] == 1.0

    # msr(A): matches erythromycin (3) ONLY (not clindamycin 2)
    assert phi[msra][3, 0] == 1.0 and phi[msra][2, 0] == 0.0 and phi[msra][2, 1] == 0.0

    # lnu(A): matches clindamycin (2) via lincosamide class + inactivation, NOT erythromycin (3)
    assert phi[lnua][2, 1] == 1.0 and phi[lnua][2, 6] == 1.0
    assert phi[lnua][3, 0] == 0.0 and phi[lnua][3, 1] == 0.0


@pytest.mark.skipif(not V6.exists(), reason="v6 mechanistic KG required")
def test_all_ablation_modes_permutation_invariance_unseen_mutation_and_fp64():
    kg, _ = load_mechanistic_kg(V6)
    meca = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|mecA"))
    gyra = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|gyrA_S84L"))
    uhpt_base = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|uhpT"))
    uhpt_dynamic = uhpt_base + "_W221Ter"  # Unseen runtime POINT_DISRUPT mutation!

    raw_vocab = {meca: 1, gyra: 2}
    s1 = {"events": [
        {"feature": meca, "subtype": "AMR", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"},
        {"feature": gyra, "subtype": "POINT", "identity": 99.5, "coverage": 100.0, "method": "POINTX"},
        {"feature": uhpt_dynamic, "subtype": "POINT_DISRUPT", "identity": 99.0, "coverage": 100.0, "method": "POINTX"},
    ], "labels": {BENCHMARK_DRUGS[0]: "R", BENCHMARK_DRUGS[1]: "R", BENCHMARK_DRUGS[4]: "R"}}
    s1_perm = {"events": list(reversed(s1["events"])), "labels": s1["labels"]}
    s_empty = {"events": [], "labels": {BENCHMARK_DRUGS[0]: "S"}}

    for mode in MODES:
        torch.manual_seed(0)
        prior = compile_kg_prior(kg, BENCHMARK_DRUGS, mode=mode, shuffle_seed=7)
        model = MechanisticPairedModel(prior, raw_vocab, width=32, num_heads=4, dropout=0.0, raw_dropout=0.0)
        model.eval()

        b1 = encode_samples([s1, s_empty], prior, raw_vocab)
        b2 = encode_samples([s1_perm, s_empty], prior, raw_vocab)

        # Verify dynamic unseen mutation uhpT_W221Ter inherits KG channels in mechanistic_full
        if mode == "mechanistic_full":
            assert b1["chan_bags"]["mapped_to_determinant"][1][-1] > b1["chan_bags"]["mapped_to_determinant"][1][-2]

        with torch.no_grad():
            out1, attn1 = model(
                b1["raw_ids"], b1["subtype_ids"], b1["qual_feats"],
                b1["event_sample"], b1["event_slot"], b1["valid_mask"],
                b1["chan_bags"], b1["event_phi"], return_attention=True,
            )
            out2 = model(
                b2["raw_ids"], b2["subtype_ids"], b2["qual_feats"],
                b2["event_sample"], b2["event_slot"], b2["valid_mask"],
                b2["chan_bags"], b2["event_phi"],
            )
        assert torch.isfinite(out1).all()
        assert tuple(out1.shape) == (2, len(BENCHMARK_DRUGS))
        assert tuple(attn1.shape) == (2, 3, len(BENCHMARK_DRUGS))
        assert torch.allclose(out1[0], out2[0], atol=1e-5), f"Permutation invariance failed in {mode}"

        # Backward gradient check
        model.train()
        logits = model(
            b1["raw_ids"], b1["subtype_ids"], b1["qual_feats"],
            b1["event_sample"], b1["event_slot"], b1["valid_mask"],
            b1["chan_bags"], b1["event_phi"],
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[b1["ymask"]], b1["y"][b1["ymask"]]
        )
        loss.backward()
        grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0, f"Zero gradient in {mode}"

    # Verify exact CPU float64 lifting matches float32 within <1e-5 and is deterministic
    prior = compile_kg_prior(kg, BENCHMARK_DRUGS, mode="mechanistic_full")
    model32 = MechanisticPairedModel(prior, raw_vocab, width=32, num_heads=4, dropout=0.0, raw_dropout=0.0).eval()
    b = encode_samples([s1], prior, raw_vocab)
    with torch.no_grad():
        p32 = torch.sigmoid(model32(
            b["raw_ids"], b["subtype_ids"], b["qual_feats"],
            b["event_sample"], b["event_slot"], b["valid_mask"],
            b["chan_bags"], b["event_phi"],
        ))
        model64 = model32.double().eval()
        p64_a = torch.sigmoid(model64(
            b["raw_ids"], b["subtype_ids"], b["qual_feats"],
            b["event_sample"], b["event_slot"], b["valid_mask"],
            b["chan_bags"], b["event_phi"],
        ))
        p64_b = torch.sigmoid(model64(
            b["raw_ids"], b["subtype_ids"], b["qual_feats"],
            b["event_sample"], b["event_slot"], b["valid_mask"],
            b["chan_bags"], b["event_phi"],
        ))
    assert torch.equal(p64_a, p64_b)
    assert torch.max(torch.abs(p32.double() - p64_a)).item() < 1e-6


@pytest.mark.skipif(not V6.exists(), reason="v6 mechanistic KG required")
def test_numpy_fp64_export_matches_pytorch_fp64(tmp_path):
    from causamr.numpy_fp64 import (
        export_checkpoint_to_numpy_bundle,
        load_numpy_bundle,
        predict_isolate_numpy_fp64,
    )
    torch.manual_seed(42)
    kg, kg_sha = load_mechanistic_kg(V6)
    prior = compile_kg_prior(kg, BENCHMARK_DRUGS, mode="mechanistic_full")
    meca = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|mecA"))
    gyra = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|gyrA_S84L"))
    uhpt_base = next(n["feature"] for n in kg["nodes"] if n["kind"] == "feature" and n["feature"].endswith("|uhpT"))
    raw_vocab = {meca: 1, gyra: 2}
    model = MechanisticPairedModel(prior, raw_vocab, width=32, num_heads=4, dropout=0.0, raw_dropout=0.0).eval()

    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({
        "mode": "mechanistic_full",
        "width": 32,
        "num_heads": 4,
        "kg_sha256": kg_sha,
        "drug_iris": BENCHMARK_DRUGS,
        "raw_vocab": raw_vocab,
        "state_dict": model.state_dict(),
    }, ckpt_path)

    bundle_dir = tmp_path / "bundle"
    _, _, bsha = export_checkpoint_to_numpy_bundle(
        ckpt_path, V6, bundle_dir,
        temperatures={"cefoxitin": 1.1, "ciprofloxacin": 0.9, "clindamycin": 1.0, "erythromycin": 1.2, "oxacillin": 0.85},
        drug_names=["cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "oxacillin"],
    )
    manifest, weights = load_numpy_bundle(bundle_dir, expected_sha256=bsha)

    events_rich = [
        {"feature": meca, "subtype": "AMR", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"},
        {"feature": gyra, "subtype": "POINT", "identity": 99.5, "coverage": 100.0, "method": "POINTX"},
        {"feature": uhpt_base + "_W221Ter", "subtype": "POINT_DISRUPT", "identity": 99.0, "coverage": 100.0, "method": "POINTX"},
    ]
    model64 = model.double().eval()
    for evs in (events_rich, []):
        b = encode_samples([{"events": evs}], prior, raw_vocab)
        with torch.no_grad():
            pt_logits, pt_attn = model64(
                b["raw_ids"], b["subtype_ids"], b["qual_feats"],
                b["event_sample"], b["event_slot"], b["valid_mask"],
                b["chan_bags"], b["event_phi"], return_attention=True,
            )
            pt_probs = torch.sigmoid(pt_logits)[0].numpy()
            pt_attn_np = pt_attn[0].numpy()
        np_res = predict_isolate_numpy_fp64(evs, manifest, weights)
        np_probs = np.asarray(np_res["probabilities_raw"], dtype=np.float64)
        np_attn = np.asarray(np_res["mean_attention"], dtype=np.float64)
        assert np.max(np.abs(pt_probs - np_probs)) < 1e-10
        assert np.max(np.abs(pt_attn_np - np_attn)) < 1e-10


def _synthetic_v8_kg():
    """Minimal cross-kingdom v8 KG with positive curated resistance AND negative epistatic resensitization."""
    d_pos = OBO + "ARO_0000001"
    d_neg = OBO + "ARO_0000002"
    cls = OBO + "ARO_1000001"
    targ = OBO + "ARO_2000001"
    mech = OBO + "ARO_3000001"
    f_res = "feature:NCBITaxon:1280:AMR|gene_res"
    f_sup = "feature:NCBITaxon:1280:POINT|gene_sup"
    nodes = [
        {"id": d_pos, "kind": "term", "category": "drug", "label": "drug_a"},
        {"id": d_neg, "kind": "term", "category": "drug", "label": "drug_b"},
        {"id": cls, "kind": "term", "category": "drug_class", "label": "class_ab"},
        {"id": targ, "kind": "term", "category": "antibiotic_target", "label": "target_x"},
        {"id": mech, "kind": "term", "category": "resistance_mechanism", "label": "antibiotic target alteration"},
        {"id": f_res, "kind": "feature", "taxon": "NCBITaxon:1280", "feature": "AMR|gene_res", "label": "gene_res", "feature_subtype": "AMR"},
        {"id": f_sup, "kind": "feature", "taxon": "NCBITaxon:1280", "feature": "POINT|gene_sup", "label": "gene_sup", "feature_subtype": "POINT"},
    ]
    edges = [
        {"subject": d_pos, "relation": "is_a", "object": cls},
        {"subject": d_neg, "relation": "is_a", "object": cls},
        {"subject": d_pos, "relation": "inhibits_target", "object": targ},
        {"subject": f_res, "relation": "acts_on_target", "object": targ},
        {"subject": f_res, "relation": "participates_in_mechanism", "object": mech},
        {"subject": f_res, "relation": "curated_confers_resistance_to", "object": d_pos, "weight": 1.0},
        {"subject": f_sup, "relation": "curated_confers_resistance_to", "object": d_pos, "weight": -1.0},
        {"subject": f_sup, "relation": "curated_confers_resistance_to", "object": d_neg, "weight": 0.75},
    ]
    return {"schema": "nelly-amr-mechanistic-kg-v8", "nodes": nodes, "edges": edges}, [d_pos, d_neg]


def test_v8_signed_curated_channels_modes_and_numpy_fp64_parity(tmp_path):
    import json
    from causamr.numpy_fp64 import (
        export_checkpoint_to_numpy_bundle,
        load_numpy_bundle,
        predict_isolate_numpy_fp64,
    )

    kg, drugs = _synthetic_v8_kg()
    kg_path = tmp_path / "v8_kg.json"
    kg_path.write_text(json.dumps(kg))

    prior_full = compile_kg_prior(kg, drugs, mode="mechanistic_full")
    prior_no_cur = compile_kg_prior(kg, drugs, mode="mechanistic_no_curated")
    prior_cur_only = compile_kg_prior(kg, drugs, mode="mechanistic_curated_only")

    assert prior_full["phi_dim"] == 10
    assert prior_full["pairwise_phi"]["AMR|gene_res"][0, 8] == 1.0
    assert prior_full["pairwise_phi"]["POINT|gene_sup"][0, 8] == -1.0
    assert prior_full["pairwise_phi"]["POINT|gene_sup"][1, 8] == pytest.approx(0.75)

    # mechanistic_no_curated zeros curated channels 8-9 while preserving ontology channels
    assert prior_no_cur["pairwise_phi"]["AMR|gene_res"][0, 8] == 0.0
    assert prior_no_cur["pairwise_phi"]["AMR|gene_res"][0, 2] == 1.0
    # mechanistic_curated_only preserves curated channels 8-9 while zeroing ontology channels
    assert prior_cur_only["pairwise_phi"]["AMR|gene_res"][0, 8] == 1.0
    assert prior_cur_only["pairwise_phi"]["AMR|gene_res"][0, 2] == 0.0

    # Verify all 8 ablation modes run forward+backward cleanly and export bit-exact NumPy FP64
    raw_vocab = {"AMR|gene_res": 1}
    events = [
        {"feature": "AMR|gene_res", "subtype": "AMR", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"},
        {"feature": "POINT|gene_sup", "subtype": "POINT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"},
    ]
    for mode in MODES:
        torch.manual_seed(11)
        prior = compile_kg_prior(kg, drugs, mode=mode, shuffle_seed=3)
        model = MechanisticPairedModel(prior, raw_vocab, width=16, num_heads=2, dropout=0.0, raw_dropout=0.0).eval()
        assert model.use_curated_skip is True
        b = encode_samples([{"events": events}], prior, raw_vocab)
        with torch.no_grad():
            pt_logits, pt_attn = model.double()(
                b["raw_ids"], b["subtype_ids"], b["qual_feats"],
                b["event_sample"], b["event_slot"], b["valid_mask"],
                b["chan_bags"], b["event_phi"], return_attention=True,
            )
            pt_probs = torch.sigmoid(pt_logits)[0].numpy()

        ckpt_path = tmp_path / f"{mode}.pt"
        torch.save({
            "mode": mode, "width": 16, "num_heads": 2,
            "drug_iris": drugs, "raw_vocab": raw_vocab,
            "state_dict": model.float().state_dict(),
        }, ckpt_path)
        bundle_dir = tmp_path / f"bundle_{mode}"
        _, _, bsha = export_checkpoint_to_numpy_bundle(
            ckpt_path, kg_path, bundle_dir, drug_names=["drug_a", "drug_b"],
        )
        manifest, weights = load_numpy_bundle(bundle_dir, expected_sha256=bsha)
        np_res = predict_isolate_numpy_fp64(events, manifest, weights)
        assert np.max(np.abs(pt_probs - np.asarray(np_res["probabilities_raw"]))) < 1e-10
        assert np.max(np.abs(pt_attn[0].numpy() - np.asarray(np_res["mean_attention"]))) < 1e-10


def _synthetic_v9_sio_kg():
    """Minimal SIO-grounded v9 KG with ELK-reasoned causal circuit covering:
      - TB-style efflux repressor x obligate pump subunit epistasis (Rv0678 x mmpL5/mmpS5 on BDQ)
      - PA-style porin x efflux combinatorial synergy (oprD x mexR on MEM)
      - Prodrug bioactivation loss (katG on INH)
      - Chromosomal AmpC derepression gated by intact AmpC (ampD x ampC on CAZ)
    """
    SIO = "http://semanticscience.org/resource/"
    d_bdq = OBO + "ARO_3004492"
    d_mem = OBO + "ARO_0000073"
    d_inh = OBO + "ARO_3000520"
    d_caz = OBO + "ARO_0000060"
    drugs = [d_bdq, d_mem, d_inh, d_caz]
    nodes = [
        {"id": SIO + "SIO_010038", "kind": "term", "category": "sio_upper_class", "label": "drug"},
        {"id": d_bdq, "kind": "term", "category": "drug", "label": "bedaquiline"},
        {"id": d_mem, "kind": "term", "category": "drug", "label": "meropenem"},
        {"id": d_inh, "kind": "term", "category": "drug", "label": "isoniazid"},
        {"id": d_caz, "kind": "term", "category": "drug", "label": "ceftazidime"},
        {"id": "feature:Rv0678_lof", "kind": "feature", "taxon": "NCBITaxon:77643", "feature": "TBGENE:Rv0678|LOF", "label": "Rv0678|LOF", "feature_subtype": "POINT_DISRUPT"},
        {"id": "feature:mmpL5_lof", "kind": "feature", "taxon": "NCBITaxon:77643", "feature": "TBGENE:Rv0676c|LOF", "label": "Rv0676c|LOF", "feature_subtype": "POINT_DISRUPT"},
    ]
    edges = [
        {"subject": d, "relation": "is_a", "object": SIO + "SIO_010038"} for d in drugs
    ]
    causal_circuit = {
        "taxon": "NCBITaxon:77643",
        "drugs": {"BDQ": d_bdq, "MEM": d_mem, "INH": d_inh, "CAZ": d_caz},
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
                "drugs": ["MEM", "CAZ"],
            },
        },
        "chromosomal_inactivators": {
            "ampC": {"repressors": ["ampD", "dacB"], "drugs": ["CAZ"]},
        },
        "per_drug_roles": {
            "BDQ": {"efflux_pump": ["Rv0676c", "Rv0677c"], "efflux_repressor": ["Rv0678"], "target": ["Rv1305"]},
            "MEM": {"efflux_pump": ["mexA", "mexB", "oprM"], "efflux_repressor": ["mexR"], "porin": ["oprD"]},
            "INH": {"prodrug_activator": ["Rv1908c"]},
            "CAZ": {"chr_inactivator": ["ampC"], "chr_inact_repressor": ["ampD", "dacB"]},
        },
    }
    kg = {
        "schema": "nelly-amr-mechanistic-kg-v9-sio",
        "causal_circuit": causal_circuit,
        "nodes": nodes,
        "edges": edges,
    }
    return kg, drugs


def test_v9_sio_do_intervention_epistasis_synergy_and_fp64_parity(tmp_path):
    import json
    from causamr.do_intervention import (
        MechanisticDoCircuit,
        extract_batch_do_state,
    )
    from causamr.numpy_fp64 import (
        export_checkpoint_to_numpy_bundle,
        load_numpy_bundle,
        predict_isolate_numpy_fp64,
    )

    kg, drugs = _synthetic_v9_sio_kg()
    d_bdq, d_mem, d_inh, d_caz = drugs
    kg_path = tmp_path / "v9_sio_kg.json"
    kg_path.write_text(json.dumps(kg))

    prior = compile_kg_prior(kg, drugs, mode="mechanistic_full", taxon="NCBITaxon:77643")
    spec = prior["do_circuit_spec"]
    assert spec is not None

    circuit = MechanisticDoCircuit(spec).double().eval()

    # 1. Exact WT identity: do(∅) == 0.0 across all 6 channels and all 4 drugs!
    samples = [
        {"events": []},  # 0: WT
        {"events": [{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"}]},  # 1: Rv0678 LoF -> BDQ R!
        {"events": [
            {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT"},
            {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"},
        ]},  # 2: Rv0678 + mmpL5 LoF -> EPISTATIC CANCELLATION (resensitized)!
        {"events": [{"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT"}]},  # 3: mmpL5 LoF alone -> hypersusceptible (< 0)!
        {"events": [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}]},  # 4: oprD LoF -> MEM R
        {"events": [{"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}]},  # 5: mexR LoF -> MEM R
        {"events": [
            {"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"},
        ]},  # 6: oprD + mexR LoF -> multiplicative synergy (log-additive compound shift)!
        {"events": [{"feature": "TBVAR:Rv1908c|unseen_fsTer99", "subtype": "POINT_DISRUPT"}]},  # 7: unseen katG LoF -> INH R zero-shot!
        {"events": [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}]},  # 8: ampD LoF -> CAZ R
        {"events": [
            {"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"},
        ]},  # 9: ampD + ampC LoF -> cancels AmpC derepression!
    ]
    st = torch.from_numpy(extract_batch_do_state(samples, spec)).double()
    with torch.no_grad():
        z_do = circuit(st).numpy()

    # Exact WT identity
    assert np.allclose(z_do[0], 0.0, atol=1e-12)
    # Epistatic cancellation: Rv0678 LoF strongly elevates BDQ (drug 0), Rv0678 + mmpL5 LoF CANCELS it (<= 0)!
    assert z_do[1, 0, 0] > 0.5, f"Expected strong BDQ resistance shift for Rv0678 LoF, got {z_do[1, 0, 0]}"
    assert z_do[2, 0, 0] <= 0.05, f"Expected epistatic cancellation for Rv0678+mmpL5 LoF, got {z_do[2, 0, 0]}"
    assert z_do[3, 0, 0] < 0.0, f"Expected hypersusceptibility for mmpL5 LoF alone, got {z_do[3, 0, 0]}"
    # Cross-drug specificity: Rv0678 does NOT alter INH (drug 2) or MEM (drug 1)
    assert abs(z_do[1, 1, 0]) < 1e-10 and abs(z_do[1, 2, 0]) < 1e-10
    # Combinatorial synergy: oprD + mexR on MEM (drug 1) equals sum of log-shifts (> either single hit!)
    assert z_do[4, 1, 0] > 0.5 and z_do[5, 1, 0] > 0.3
    assert z_do[6, 1, 0] == pytest.approx(z_do[4, 1, 0] + z_do[5, 1, 0], rel=1e-3)
    # Zero-shot unseen prodrug frameshift on katG -> INH (drug 2)
    assert z_do[7, 2, 0] > 0.8 and abs(z_do[7, 0, 0]) < 1e-10
    # AmpC epistasis: ampD LoF elevates CAZ (drug 3), ampD + ampC LoF cancels it!
    assert z_do[8, 3, 0] > 0.5 and z_do[9, 3, 0] <= 0.05

    # 2. Full MechanisticPairedModel v9 forward + backward + bit-exact NumPy FP64 export parity!
    torch.manual_seed(17)
    raw_vocab = {"TBGENE:Rv0678|LOF": 1}
    model = MechanisticPairedModel(prior, raw_vocab, width=16, num_heads=2, dropout=0.0, raw_dropout=0.0)
    assert model.use_do_circuit is True

    # Backward gradient reaches do_circuit parameters!
    b_train = encode_samples([
        {"events": samples[1]["events"], "labels": {d_bdq: "R", d_mem: "S", d_inh: "S", d_caz: "S"}},
        {"events": samples[2]["events"], "labels": {d_bdq: "S", d_mem: "S", d_inh: "S", d_caz: "S"}},
    ], prior, raw_vocab)
    logits_tr = model(
        b_train["raw_ids"], b_train["subtype_ids"], b_train["qual_feats"],
        b_train["event_sample"], b_train["event_slot"], b_train["valid_mask"],
        b_train["chan_bags"], b_train["event_phi"], do_state=b_train["do_state"],
    )
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits_tr[b_train["ymask"]], b_train["y"][b_train["ymask"]])
    loss.backward()
    do_grad = sum(p.grad.abs().sum().item() for p in model.do_circuit.parameters() if p.grad is not None)
    assert do_grad > 0.0 and model.do_skip_weight.grad.abs().sum().item() > 0.0

    # Export to NumPy FP64 bundle and verify < 1e-10 parity on WT, single-hit, and epistatic double-hit!
    model.eval()
    ckpt_path = tmp_path / "v9_ckpt.pt"
    torch.save({
        "mode": "mechanistic_full", "width": 16, "num_heads": 2,
        "drug_iris": drugs, "raw_vocab": raw_vocab, "use_do_circuit": True,
        "state_dict": model.float().state_dict(),
    }, ckpt_path)
    bundle_dir = tmp_path / "v9_bundle"
    _, _, bsha = export_checkpoint_to_numpy_bundle(
        ckpt_path, kg_path, bundle_dir, drug_names=["BDQ", "MEM", "INH", "CAZ"],
    )
    manifest, weights = load_numpy_bundle(bundle_dir, expected_sha256=bsha)
    assert manifest["do_circuit_spec"] is not None

    model64 = model.double().eval()
    for idx in (0, 1, 2, 6, 7):
        evs = samples[idx]["events"]
        b = encode_samples([{"events": evs}], prior, raw_vocab)
        with torch.no_grad():
            pt_logits, pt_attn = model64(
                b["raw_ids"], b["subtype_ids"], b["qual_feats"].double(),
                b["event_sample"], b["event_slot"], b["valid_mask"],
                b["chan_bags"], b["event_phi"].double(),
                return_attention=True, do_state=b["do_state"].double(),
            )
            pt_probs = torch.sigmoid(pt_logits)[0].numpy()
        np_res = predict_isolate_numpy_fp64(evs, manifest, weights)
        assert np.max(np.abs(pt_probs - np.asarray(np_res["probabilities_raw"]))) < 1e-10
        assert np.max(np.abs(pt_attn[0].numpy() - np.asarray(np_res["mean_attention"]))) < 1e-10
        assert "do_intervention_shifts" in np_res["drugs"]["BDQ"]

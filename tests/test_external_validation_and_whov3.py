"""Round 6 portable verification tests:
1. Unified 6-study external S. aureus joint Mash clustering (Saudi PRJEB59751 + 5 BV-BRC cohorts, n=1,894).
2. Allele-exact 2026 WHO v3.0 TB parent-obs consistency & live mmpR5_rule clofazimine epistasis gap.
3. GitHub-pre-registered external P. aeruginosa cohort (n=405, 143 clusters, tag pa-ext-lock-v1) timestamp & SHA-256 invariants.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_gz(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def test_sa_6study_joint_clusters_and_saudi_external_invariants():
    """Track 1: Verify Saudi PRJEB59751 + 5 BV-BRC cohorts form 1,894 disjoint QC genomes across 49 joint Mash clusters."""
    sau_p = REPO_ROOT / "eval_archive/sa_saudi_eval.json.gz"
    bl_p = REPO_ROOT / "eval_archive/sa_blinded_external_eval.json.gz"
    jcl_p = REPO_ROOT / "eval_archive/sa_6study_joint_clusters.json.gz"
    if not (sau_p.is_file() and bl_p.is_file() and jcl_p.is_file()):
        pytest.skip("6-study external SA archives not yet synced into this working tree")

    sau = _load_gz(sau_p)
    bl = _load_gz(bl_p)
    jcl = _load_gz(jcl_p)

    # Zero overlap between Saudi PRJEB59751 and 5 BV-BRC cohorts
    assert len(set(sau["eval_ids"]) & set(bl["qc_ids"])) == 0
    assert "v8_mechanistic_no_kg_cal" in sau["probs"], "Matched public-1,750 v8 No-KG arm must be archived on Saudi PRJEB59751"
    assert jcl["n_total_genomes"] == len(sau["eval_ids"]) + len(bl["qc_ids"]) == 1894
    assert len(jcl["joint_cluster_of"]) == 1894
    assert len(set(jcl["joint_cluster_of"].values())) == jcl["n_joint_clusters"]
    assert jcl["n_joint_clusters"] > 20
    # At least one Mash cluster must span Saudi PRJEB59751 and another study
    by_cl: dict[str, set[str]] = {}
    for g, c in jcl["joint_cluster_of"].items():
        by_cl.setdefault(c, set()).add(jcl["site_of"][g])
    n_span = sum(1 for st in by_cl.values() if len(st) >= 2)
    assert n_span == jcl["n_spanning_clusters"] >= 1


def test_sa_6study_offline_joint_cluster_replay():
    """R6.18: Reconstruct exact 49 joint Mash clusters (31 spanning) offline from bundled cross-cohort edges."""
    sau_p = REPO_ROOT / "eval_archive/sa_saudi_eval.json.gz"
    bl_p = REPO_ROOT / "eval_archive/sa_blinded_external_eval.json.gz"
    jcl_p = REPO_ROOT / "eval_archive/sa_6study_joint_clusters.json.gz"
    edges_p = REPO_ROOT / "results/saudi_to_blinded_le005_edges.tsv.gz"
    if not all(p.is_file() for p in (sau_p, bl_p, jcl_p, edges_p)):
        pytest.skip("6-study offline edge list or archives not staged in this working tree")

    sau = _load_gz(sau_p)
    bl = _load_gz(bl_p)
    jcl = _load_gz(jcl_p)
    all_ids = sorted(set(sau["eval_ids"]) | set(bl["qc_ids"]))
    parent = {g: g for g in all_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Within-study existing Mash <= 0.005 clusters
    by_cl: dict[str, list[str]] = {}
    for g, c in sau["clusters"].items():
        if g in parent:
            by_cl.setdefault(f"sau:{c}", []).append(g)
    for g, c in bl["clusters"].items():
        if g in parent:
            by_cl.setdefault(f"bl:{c}", []).append(g)
    for members in by_cl.values():
        for m in members[1:]:
            union(members[0], m)

    # Cross-cohort Mash <= 0.005 edges from bundled results/saudi_to_blinded_le005_edges.tsv.gz
    with gzip.open(edges_p, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            g1, g2, d = parts[0], parts[1], float(parts[2])
            if d <= 0.005 and g1 in parent and g2 in parent:
                union(g1, g2)

    # Check exact partition equality with sa_6study_joint_clusters.json.gz
    rebuilt_parts: dict[str, set[str]] = {}
    for g in all_ids:
        rebuilt_parts.setdefault(find(g), set()).add(g)
    archived_parts: dict[str, set[str]] = {}
    for g, c in jcl["joint_cluster_of"].items():
        archived_parts.setdefault(c, set()).add(g)
    assert len(rebuilt_parts) == jcl["n_joint_clusters"] == 49
    assert {frozenset(v) for v in rebuilt_parts.values()} == {frozenset(v) for v in archived_parts.values()}


def test_tb_whov3_exact_parent_obs_and_official_tbp7_holdout_parity():
    """Track 2 (R5c.10 & R6.2): Verify WHO v3.0 calls across 38,422 TB isolates and exact parity with official TB-Profiler v7.0.1."""
    tb_p = REPO_ROOT / "eval_archive/tb_cryptic_eval.json.gz"
    if not tb_p.is_file():
        pytest.skip("tb_cryptic_eval.json.gz not yet synced into this working tree")

    tb = _load_gz(tb_p)
    assert "who_v3_exact" in tb["obs"]["BDQ"]
    assert "who_v3_exact_3state" in tb["obs"]["BDQ"]
    graded15 = list(tb["drugs_cm15"])
    assert len(graded15) == 15
    for d in graded15:
        vals = set(tb["obs"][d]["who_v3_exact"])
        assert vals <= {0, 1}, f"Unexpected values in {d} who_v3_exact: {vals}"
        assert len(tb["obs"][d]["who_v3_exact"]) == len(tb["obs"][d]["y"])

    # Verify parent-obs agreement on all 52 held-out Rv0678--mmpL5/S5 double-mutants
    e52 = tb["epistasis_all_52"]
    assert "who_v3_exact_raw_bdq" in e52 and "who_v3_exact_raw_cfz" in e52
    parent_bdq = dict(zip(tb["obs"]["BDQ"]["idx"], tb["obs"]["BDQ"]["who_v3_exact"]))
    parent_cfz = dict(zip(tb["obs"]["CFZ"]["idx"], tb["obs"]["CFZ"]["who_v3_exact"]))
    n_bdq_r = 0
    for s in e52["y_bdq"]:
        v = int(parent_bdq[e52["idx_of_sid"][s]])
        assert v == (1 if e52["who_v3_exact_raw_bdq"][s] == "R" else 0)
        n_bdq_r += v
    n_cfz_r = 0
    for s in e52["y_cfz"]:
        v = int(parent_cfz[e52["idx_of_sid"][s]])
        assert v == (1 if e52["who_v3_exact_raw_cfz"][s] == "R" else 0)
        n_cfz_r += v
    # Official TB-Profiler v7.0.1 produces 0/32 BDQ FP and 1/33 CFZ FP (mmpS5 LoF omitted by rules.yml)
    assert n_bdq_r == 0, f"Expected 0/32 BDQ FP matching official TB-Profiler v7.0.1, got {n_bdq_r}"
    assert n_cfz_r == 1, f"Expected 1/33 CFZ FP matching official TB-Profiler v7.0.1 (mmpS5 LoF), got {n_cfz_r}"

    # Verify bit-exact parity against official TB-Profiler v7.0.1 archived 552-isolate calls
    tbp7_p = REPO_ROOT / "eval_archive/tb_tbp7_552_official_calls.json.gz"
    if tbp7_p.is_file():
        tbp7 = _load_gz(tbp7_p)
        c2 = tbp7["calls_2state"]
        for s in e52["y_bdq"]:
            assert (1 if c2[s]["BDQ"] == "R" else 0) == int(parent_bdq[e52["idx_of_sid"][s]])
        for s in e52["y_cfz"]:
            assert (1 if c2[s]["CFZ"] == "R" else 0) == int(parent_cfz[e52["idx_of_sid"][s]])


def test_pa_external_preregistered_github_lock_and_zero_cv_overlap():
    """Track 3 (R5c.11 & R5c.9): Verify GitHub-timestamped pre-registration invariant and bit-exact locked PA predictions."""
    pa_cv_p = REPO_ROOT / "eval_archive/pa_eval.json.gz"
    pa_ext_p = REPO_ROOT / "eval_archive/pa_external_eval.json.gz"
    pa_lock_p = REPO_ROOT / "eval_archive/pa_external_predictions_locked.json.gz"
    if not (pa_cv_p.is_file() and pa_ext_p.is_file() and pa_lock_p.is_file()):
        pytest.skip("Pre-registered external PA archives not yet synced into this working tree")

    pa_cv = _load_gz(pa_cv_p)
    pa_ext = _load_gz(pa_ext_p)
    pa_lock = _load_gz(pa_lock_p)

    # 1. Zero genome overlap with 1,387 PA CV cohort
    assert len(set(pa_ext["qc_ids"]) & set(pa_cv["clusters"].keys())) == 0
    assert len(pa_ext["qc_ids"]) == 405
    assert pa_ext["n_clusters"] == 143

    # 2. Strict third-party GitHub timestamp precedes BV-BRC label retrieval
    proof = pa_ext["preregistration_proof"]
    assert proof["github_tag"] == "pa-ext-lock-v1"
    assert proof["strictly_post_github_lock"] is True
    assert proof["labels_retrieved_utc"] > proof["github_commit_utc"]
    assert proof["github_commit_utc"] >= proof["predictions_locked_utc"]

    # 3. SHA-256 and bit-exact float64 parity between GitHub-locked predictions and evaluated archive
    h = hashlib.sha256(pa_lock_p.read_bytes()).hexdigest()
    assert h == proof["predictions_sha256"]
    n_checked = 0
    for m in set(pa_lock["models"]) & set(pa_ext["probs"]):
        for d in pa_ext["drugs_all"]:
            if d not in pa_ext["probs"][m]:
                continue
            for g, v in pa_ext["probs"][m][d].items():
                assert pa_lock["models"][m][d][g] == v
                n_checked += 1
    assert n_checked >= 40_000


def test_tb_tbp7_offline_500_isolate_concordance_from_two_archives():
    """R6c.8: Independently reproduce 4,734/4,735 stratified TB-Profiler v7.0.1 agreement & 65/65 holdout parity from the two archives alone."""
    tb_p = REPO_ROOT / "eval_archive/tb_cryptic_eval.json.gz"
    tbp7_p = REPO_ROOT / "eval_archive/tb_tbp7_552_official_calls.json.gz"
    if not (tb_p.is_file() and tbp7_p.is_file()):
        pytest.skip("TB evaluation or official TB-Profiler v7.0.1 archive not staged")

    tb = _load_gz(tb_p)
    tbp7 = _load_gz(tbp7_p)
    idx_of_sid = tbp7.get("idx_of_sid")
    assert isinstance(idx_of_sid, dict) and len(idx_of_sid) == 552

    strat_sids = set(tbp7["stratified_500_sids"])
    assert len(strat_sids) == 500
    c2 = tbp7["calls_2state"]
    agree, total = 0, 0
    disc_by_drug = {}
    for d in tb["drugs_cm15"]:
        local_map = dict(zip(tb["obs"][d]["idx"], tb["obs"][d]["who_v3_exact"]))
        d_disc = 0
        for s in strat_sids:
            idx = idx_of_sid[s]
            if idx not in local_map:
                continue
            total += 1
            if (1 if c2[s][d] == "R" else 0) == int(local_map[idx]):
                agree += 1
            else:
                d_disc += 1
        disc_by_drug[d] = d_disc
    assert total == 4735
    assert agree == 4734
    assert sum(disc_by_drug.values()) == 1 and disc_by_drug["INH"] == 1


def test_no_private_home_paths_in_shipped_scripts():
    """R6c.8 & R7.14: Shipped scripts must never contain private home dirs, and offline/refactored scripts must stay fully portable."""
    scripts_dir = REPO_ROOT / "scripts"
    if not scripts_dir.is_dir():
        pytest.skip("scripts/ directory not present")
    offenders = []
    for p in sorted(scripts_dir.rglob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "/home/leechuck" in txt:
            offenders.append(f"{p.relative_to(REPO_ROOT)}:/home/leechuck")
        if "common.knowledge.neural.mechanistic" in txt:
            offenders.append(f"{p.relative_to(REPO_ROOT)}:common.knowledge.neural.mechanistic")
    portable_scripts = (
        "scripts/verify_evaluation_archive.py",
        "scripts/build_numbers_and_figures.py",
        "scripts/build_fig1_architecture.py",
        "scripts/r5_transportability_and_corp.py",
        "scripts/run_r5_owl_proof_and_compiler_audit.py",
        "scripts/run_r5_factorial_deduction_and_zeroshot.py",
        "scripts/merge_r8_retrained_archives.py",
    )
    for rel in portable_scripts:
        p = REPO_ROOT / rel
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for forbidden in ("/mnt/data/u/hohndor", "from common.knowledge"):
                if forbidden in txt:
                    offenders.append(f"{rel}:{forbidden}")
    assert offenders == [], f"Private host paths or non-portable imports found in scripts: {offenders}"


def test_r7_graph_vs_nokg_tb_net_errors_and_joint_sxt_tmp_metrics():
    """R7.3, R7.7, R7.13: Verify two-step graph-vs-Null-KG contrasts, TB net errors/1k, and 12-drug SXT+TMP exclusion."""
    av_p = REPO_ROOT / "results/archive_verified_metrics.json"
    if not av_p.is_file():
        pytest.skip("archive_verified_metrics.json not present")
    av = json.loads(av_p.read_text(encoding="utf-8"))
    # R7.3: Graph-only vs Null KG across external SA and external PA
    sau11_c = av["cohorts"]["sa_saudi_11d"]["paired_contrasts"]
    assert "v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal" in sau11_c
    assert sau11_c["v9_sio_kg_only_full_cal_minus_v8_mechanistic_no_kg_cal"]["obs_diff"] < -0.05
    pa_ext_c = av["cohorts"]["pa_external_primary"]["paired_contrasts"]
    assert "v9_sio_kg_only_full_minus_v8_mechanistic_no_kg" in pa_ext_c
    assert pa_ext_c["v9_sio_kg_only_full_minus_v8_mechanistic_no_kg"]["obs_diff"] > 0.03
    tr = av["external_6study"]
    pool_g = tr["transportability_matrix"]["native_14d"]["pooled"]["graph_vs_nokg"]
    assert pool_g["obs_diff"] < -0.05
    # R7.13: Joint exclusion of both cotrimoxazole and trimethoprim (12 single-agent endpoints, 15,249 tests)
    ls = tr["label_source_sensitivity"]
    assert "excl_both_sxt_and_tmp" in ls
    assert ls["excl_both_sxt_and_tmp"]["n_obs"] == 15249
    assert ls["excl_both_sxt_and_tmp"]["n_drugs"] == 12
    # R7.7 / R8.3: TB 15D multi-threshold net classification errors vs binary WHO v3.0 (repaired OWL)
    tb_mt = av["cohorts"]["tb_whov3_exact_15d_multi_threshold"]["thresholds"]
    assert tb_mt["0.5"]["paired"]["caus_minus_whov3"]["net_err_diff"] == 474
    assert tb_mt["0.3"]["paired"]["caus_minus_whov3"]["net_err_diff"] == 1344
    assert tb_mt["0.7"]["paired"]["caus_minus_whov3"]["net_err_diff"] == 1665


def test_r8_sa_symnorm_pa_2x2_and_repaired_owl_tb_epistasis():
    """R8.1, R8.2, R8.3: Verify SA symbol-normalized/Shuffled controls, PA external 2x2 + post-repair sensitivity, and repaired TB holdout specificity."""
    av_p = REPO_ROOT / "results/archive_verified_metrics.json"
    if not av_p.is_file():
        pytest.skip("archive_verified_metrics.json not present")
    av = json.loads(av_p.read_text(encoding="utf-8"))
    c = av["cohorts"]
    # R8.1: Symbol-normalized Null KG & Shuffled controls on Saudi 11D, 5-study clean, and pooled 6-study
    sau11_m = c["sa_saudi_11d"]["models"]
    assert "v8_no_kg_symnorm_cal" in sau11_m and "v8_no_kg_symnorm_nodrop_cal" in sau11_m
    assert c["sa_saudi_11d"]["paired_contrasts"]["v9_sio_kg_only_full_cal_minus_v9_sio_do_shuffled_cal"]["obs_diff"] < -0.02
    pool14 = av["external_6study"]["transportability_matrix"]["native_14d"]["pooled"]
    assert pool14["graph_vs_shuf"]["obs_diff"] < -0.015
    assert pool14["graph_vs_nokg_sym"]["obs_diff"] < -0.04
    # R8.2: Full 2x2 PA external matrix & separate post-repair sensitivity (without modifying pa-ext-lock-v1)
    pa_c = c["pa_external_primary"]["paired_contrasts"]
    assert "v9_sio_kg_only_full_minus_v9_sio_kg_only_no_curated" in pa_c
    assert pa_c["v9_sio_kg_only_full_minus_v9_sio_kg_only_no_curated"]["obs_diff"] > 0.005
    assert abs(pa_c["v9_sio_do_no_curated_minus_v9_sio_kg_only_no_curated"]["obs_diff"]) < 0.002
    assert "pa_external_post_repair_sensitivity" in c
    # R8.3: Repaired TB holdouts achieve 0/32 BDQ FP and 0/33 CFZ FP; repaired OWL has 312/312 verified proof entries
    assert c["tb_epistasis_32_all"]["models"]["v9_sio_do_no_curated"]["total_errors"] == 0
    assert c["tb_epistasis_33_cfz"]["models"]["v9_sio_do_no_curated"]["total_errors"] == 0
    r5 = json.loads((REPO_ROOT / "results/r5_owl_compiler_audit.json").read_text(encoding="utf-8"))
    assert r5["proof_ledger_verification"]["n_entries_total"] == 312
    assert r5["proof_ledger_verification"]["n_entries_verified"] == 312

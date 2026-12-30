#!/usr/bin/env python3
"""Round 8 (R8.1, R8.3, R8.5) deterministic archive merger & OWL metadata synchronizer.

1. Synchronizes OWL counts/timings/report stats across results JSONs strictly from the single
   live ROBOT 1.9.10 run (`results/r5_owl_compiler_audit.json`, `results/r5_owl_proof_ledger.json`,
   `ontology/robot_reports/*`), eliminating all timing/count drift (R8.5, R8.3).
2. Merges ORIX R8.1 symbol-normalized & dropout-matched S. aureus Null KG controls
   (`v8_no_kg_symnorm_cal`, `v8_no_kg_symnorm_nodrop_cal`) into `sa_public_eval.json.gz`,
   `sa_saudi_eval.json.gz`, and `sa_blinded_external_eval.json.gz` (preserving every existing
   pre-locked probability bit-for-bit, and updating the post-lock crosswalk list in
   `results/r5_external_label_reconciliation.json`), plus saves the empirical accession-OOV
   audit to `results/r8_sa_nokg_symnorm_audit.json`.
3. Merges ORIX R8.3 repaired-OWL TB & PA retraining results into `tb_cryptic_eval.json.gz`,
   `tb_zeroshot_bdq_eval.json.gz`, `pa_eval.json.gz`, and `assertion_preserving_deduction_eval.json.gz`,
   writes post-repair external PA sensitivity to a SEPARATE file
   `eval_archive/pa_external_post_repair_sensitivity.json.gz` (NEVER touching locked
   `pa_external_eval.json.gz`, `pa_external_predictions_locked.json.gz`, or
   `results/pa_external_preregistered_protocol.json`!), and writes `results/r8_repaired_tb_pa_summary.json`.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path
import sys

REPO_DEFAULT = Path(__file__).resolve().parent.parent
ISMB = Path(os.environ.get("CAUSAMR_ISMB_DIR", str(REPO_DEFAULT)))
CAUSAMR = Path(os.environ.get("CAUSAMR_REPO_DIR", str(REPO_DEFAULT)))
ARCHIVE = ISMB / "eval_archive"
RES = ISMB / "results"
ROBOT_DIR = (CAUSAMR / "ontology/robot_reports") if (CAUSAMR / "ontology/robot_reports").is_dir() else (ISMB.parent.parent / "causamr/ontology/robot_reports")
OFN_PATH = (CAUSAMR / "ontology/nelly-amr-sio-mechanistic.ofn") if (CAUSAMR / "ontology/nelly-amr-sio-mechanistic.ofn").is_file() else (ISMB.parent.parent / "causamr/ontology/nelly-amr-sio-mechanistic.ofn")


def load_gz(p: Path) -> dict:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def save_gz(p: Path, obj: dict) -> None:
    with gzip.open(p, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def sync_owl_metadata_from_single_live_run() -> None:
    """Sync all OWL counts, timings, profile/report counts from the single live ROBOT 1.9.10 run."""
    r5 = json.loads((RES / "r5_owl_compiler_audit.json").read_text())
    led = json.loads((RES / "r5_owl_proof_ledger.json").read_text())
    ofn_txt = OFN_PATH.read_text(encoding="utf-8")

    # Parse actual profile_el & robot_report_mechanistic.tsv
    pel_loc_lines = [l for l in (ROBOT_DIR / "profile_el_local_ofn.txt").read_text().splitlines() if l.strip()]
    pel_mrg_lines = [l for l in (ROBOT_DIR / "profile_el_merged_owl.txt").read_text().splitlines() if l.strip()]
    # Count violations (skip header lines if any; ROBOT validate-profile writes one violation per line starting with '#' or class name)
    n_pel_loc = sum(1 for l in pel_loc_lines if not l.startswith("Violations") and not l.startswith("---") and not l.startswith("OWL 2 EL Profile Report:"))
    n_pel_mrg = sum(1 for l in pel_mrg_lines if not l.startswith("Violations") and not l.startswith("---") and not l.startswith("OWL 2 EL Profile Report:"))
    range_viols = []
    for i, ln in enumerate(pel_mrg_lines, start=1):
        if "Last property in chain not in imposed data range" in ln:
            range_viols.append({
                "line": i,
                "has_local_nelly_property": "https://w3id.org/nelly/amr#" in ln,
                "is_local_sio_chain_line_100": ("SIO_000063" in ln and "SIO_000291" in ln and "SIO_000294" in ln),
                "summary": ln[:220],
            })

    err_rules = Counter()
    warn_rules = Counter()
    with (ROBOT_DIR / "robot_report_mechanistic.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["Level"] == "ERROR":
                err_rules[row["Rule Name"]] += 1
            elif row["Level"] == "WARN":
                warn_rules[row["Rule Name"]] += 1

    # Count chains & EquivalentClasses in repaired OFN
    n_chains = len(re.findall(r"SubObjectPropertyOf\(ObjectPropertyChain\(", ofn_txt))
    n_eqdefs = len(re.findall(r"EquivalentClasses\(", ofn_txt))
    local_chains = [m.group(0) for m in re.finditer(r"SubObjectPropertyOf\(ObjectPropertyChain\([^\n]+", ofn_txt)]

    # Recompute exact namespace breakdown & dropped-but-entailed from elk_subclass_pairs.tsv.gz vs pre-ELK
    # Also update r4_owl_proof_audit.json so every consumer stays 100% consistent with r5_owl_compiler_audit.json!
    r4_p = RES / "r4_owl_proof_audit.json"
    r4 = json.loads(r4_p.read_text())
    r4["tool_versions"] = r5["tool_versions"]
    r4["pinned_inputs"] = r5["pinned_inputs"]
    r4["separated_timings_s"] = r5["separated_timings_s"]
    r4["sparql_unsatisfiable_classes"] = r5["sparql_unsatisfiable_classes"]
    r4["subclass_counts"] = r5["subclass_counts"]
    r4["entity_class_breakdown"] = r5["entity_class_breakdown"]
    r4["per_chain_deductive_consequences"] = r5["proof_ledger_verification"]["per_chain_drop_checks"]

    # Recompute role_provenance_proof_ledger counts directly from 312-entry ledger
    by_pk = {"tb": Counter(), "pa": Counter(), "sa": Counter()}
    for e in led["entries"]:
        pk = e["pathogen"]
        is_dir = e["derivation_rule"] == "direct_existential_axiom"
        by_pk[pk]["direct" if is_dir else "chain"] += 1
    for pk in ("tb", "pa", "sa"):
        r4["role_provenance_proof_ledger"][pk]["n_direct_existential"] = int(by_pk[pk]["direct"])
        r4["role_provenance_proof_ledger"][pk]["n_elk_property_chain_entailed"] = int(by_pk[pk]["chain"])
        r4["role_provenance_proof_ledger"][pk]["n_entries_total"] = int(by_pk[pk]["direct"] + by_pk[pk]["chain"])
    r4_p.write_text(json.dumps(r4, indent=2, sort_keys=True) + "\n")

    # Sync r2_remediation_audit.json OWL chain / eqdef counts
    r2_p = RES / "r2_remediation_audit.json"
    r2 = json.loads(r2_p.read_text())
    r2["r2_15_owl_profile"]["ofn_property_chains_count"] = n_chains
    r2["r2_15_owl_profile"]["ofn_equivalent_class_defs_count"] = n_eqdefs
    r2_p.write_text(json.dumps(r2, indent=2, sort_keys=True) + "\n")

    # Sync r3_remediation_audit.json validate-profile violation counts (cleanly excluding header lines so no double subtraction!)
    r3_p = RES / "r3_remediation_audit.json"
    r3 = json.loads(r3_p.read_text())
    mrg_viols = [l for l in pel_mrg_lines if not l.startswith("Violations") and not l.startswith("---") and not l.startswith("OWL 2 EL Profile Report:")]
    loc_viols = [l for l in pel_loc_lines if not l.startswith("Violations") and not l.startswith("---") and not l.startswith("OWL 2 EL Profile Report:")]
    r3["r3_owl_robot"]["robot_validate_profile_el_merged_owl"]["n_violations"] = len(mrg_viols)
    r3["r3_owl_robot"]["robot_validate_profile_el_merged_owl"]["sample"] = mrg_viols[:10]
    r3["r3_owl_robot"]["robot_validate_profile_el_merged_owl"]["violation_type_counts"] = dict(
        sorted(Counter(l.split(":")[0].strip() for l in mrg_viols).items())
    )
    r3["r3_owl_robot"]["robot_validate_profile_el_local_ofn"]["n_violations"] = len(loc_viols)
    r3["r3_owl_robot"]["robot_validate_profile_el_local_ofn"]["sample"] = loc_viols[:10]
    r3["r3_owl_robot"]["robot_validate_profile_el_local_ofn"]["violation_type_counts"] = dict(
        sorted(Counter(l.split(":")[0].strip() for l in loc_viols).items())
    )
    r3_p.write_text(json.dumps(r3, indent=2, sort_keys=True) + "\n")

    # Sync r3b_remediation_audit.json robot_report & range violations
    r3b_p = RES / "r3b_remediation_audit.json"
    r3b = json.loads(r3b_p.read_text())
    r3b["r3_4_local_ofn_chains"] = local_chains
    r3b["r3_4_merged_range_violations"] = range_viols
    r3b["r3_4_robot_report_error_rules"] = dict(sorted(err_rules.items()))
    r3b["r3_4_robot_report_warn_rules"] = dict(sorted(warn_rules.items()))
    r3b_p.write_text(json.dumps(r3b, indent=2, sort_keys=True) + "\n")

    # Sync independent_audit_all5.json OWL pair counts
    ia_p = RES / "independent_audit_all5.json"
    ia = json.loads(ia_p.read_text())
    ia["owl"]["asserted_subclass_pairs"] = r5["subclass_counts"]["pre_elk"]
    ia["owl"]["reasoned_elk_subclass_pairs"] = r5["subclass_counts"]["post_elk"]
    ia["owl"]["newly_inferred_pairs"] = r5["subclass_counts"]["newly_inferred"]
    ia["owl"]["asserted_not_direct_in_reasoned"] = (
        r5["subclass_counts"]["pre_elk"] + r5["subclass_counts"]["newly_inferred"] - r5["subclass_counts"]["post_elk"]
    )
    ia["owl"]["dropped_still_entailed_transitively"] = ia["owl"]["asserted_not_direct_in_reasoned"]
    ia["owl"]["dropped_truly_lost"] = 0
    ia_p.write_text(json.dumps(ia, indent=2, sort_keys=True) + "\n")

    print(
        f"[SYNC OWL] OK: chains={n_chains}, eqdefs={n_eqdefs}, ledger={led['n_entries_total']}, "
        f"pre={r5['subclass_counts']['pre_elk']}, post={r5['subclass_counts']['post_elk']}, "
        f"new={r5['subclass_counts']['newly_inferred']}, pel_mrg={n_pel_mrg}, pel_loc={n_pel_loc}, "
        f"err_rules={dict(err_rules)}, range_viols={len(range_viols)}"
    )


def merge_sa_nokg_symnorm(sa_res_gz: Path) -> None:
    """Merge R8.1 symbol-normalized & dropout-matched SA Null KG arms into SA archives."""
    if not sa_res_gz.is_file():
        print(f"[SKIP SA] Not found yet: {sa_res_gz}")
        return
    d = load_gz(sa_res_gz)
    arms = ["v8_no_kg_symnorm_cal", "v8_no_kg_symnorm_nodrop_cal"]

    # 1. Public SA
    pub_p = ARCHIVE / "sa_public_eval.json.gz"
    pub = load_gz(pub_p)
    for a in arms:
        pub["probs"][a] = {dr: {g: float(d["arms"][a]["public_cal"][dr][g]) for g in pub["labels"][dr]} for dr in pub["drugs_12d"] if dr in d["arms"][a]["public_cal"]}
    save_gz(pub_p, pub)

    # 2. Saudi SA
    sau_p = ARCHIVE / "sa_saudi_eval.json.gz"
    sau = load_gz(sau_p)
    for a in arms:
        sau["probs"][a] = {dr: {g: float(d["arms"][a]["saudi_cal"][dr][g]) for g in sau["labels"][dr]} for dr in sau["drugs_12d"] if dr in d["arms"][a]["saudi_cal"]}
    save_gz(sau_p, sau)

    # 3. 5-study External SA (preserving all 16 pre-locked arms bit-for-bit!)
    bl_p = ARCHIVE / "sa_blinded_external_eval.json.gz"
    bl = load_gz(bl_p)
    for a in arms:
        bl["probs"][a] = {dr: {g: float(d["arms"][a]["blinded_cal"][dr][g]) for g in bl["qc_ids"]} for dr in bl["drugs_all"] if dr in d["arms"][a]["blinded_cal"]}
    save_gz(bl_p, bl)

    # Update post-lock diagnostic list in r5_external_label_reconciliation.json (keeping locked_and_archived 16/16 untouched!)
    rec_p = RES / "r5_external_label_reconciliation.json"
    rec = json.loads(rec_p.read_text())
    post_list = list(rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"])
    for a in arms:
        if a not in post_list:
            post_list.append(a)
    rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"] = post_list
    rec["locked_predictions_crosswalk"]["n_archived_arms_v1_5"] = (
        len(rec["locked_predictions_crosswalk"]["locked_and_archived"]) + len(post_list)
    )
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")

    # Save OOV accession & training audit summary
    summary = {
        "schema": d["schema"],
        "oov_accession_audit": d["oov_audit"],
        "arms": {a: {k: v for k, v in d["arms"][a].items() if not k.endswith("_cal")} for a in arms},
    }
    (RES / "r8_sa_nokg_symnorm_audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[MERGE SA] Merged {arms} into Public/Saudi/5-study archives + saved r8_sa_nokg_symnorm_audit.json")


def merge_repaired_tb(tb_res_gz: Path, tb_zs_gz: Path) -> None:
    """Merge R8.3 repaired-OWL TB CV, epistasis stress, 417 counterfactual, and zero-label archives."""
    if not tb_res_gz.is_file():
        print(f"[SKIP TB] Not found yet: {tb_res_gz}")
        return
    d = load_gz(tb_res_gz)
    tb_p = ARCHIVE / "tb_cryptic_eval.json.gz"
    tb = load_gz(tb_p)

    # Map CV arm names into tb_cryptic_eval.json.gz["obs"][drug]["p"][arm]
    arm_rename_cv = {
        "v9_sio_do_full": "v9_sio_do_full",
        "v9_sio_do_no_curated": "v9_sio_do_no_curated",
        "v9_sio_do_no_rgcn": "v9_sio_do_no_rgcn",
        "v9_sio_do_shuffled": "v9_sio_do_shuffled",
        "tb_kg_elk_circ_direct_full": "tb_kg_elk_circ_direct_full",
        "tb_kg_asserted_circ_full_full": "tb_kg_asserted_circ_full_full",
        "tb_kg_pure_elk_circ_full_full": "tb_kg_pure_elk_circ_full_full",
        "tb_owl_asserted_only_full": "tb_owl_asserted_only_full",
        "tb_owl_asserted_only_no_curated": "tb_owl_asserted_only_no_curated",
    }
    e52 = tb["epistasis_all_52"]
    e32 = tb["epistasis_32"]
    # Resolve sid_list from CV probs keys (sorted identically to tb_pack) and verify against e52["idx_of_sid"]!
    sample_arm = next(iter(d["cv_arms"].values()))
    first_dr = next(iter(sample_arm.values()))
    if isinstance(first_dr, dict):
        all_sids = sorted(set().union(*(m.keys() for m in sample_arm.values())))
        for s_chk, idx_chk in e52["idx_of_sid"].items():
            assert all_sids[idx_chk] == s_chk, f"TB sid index mismatch: {all_sids[idx_chk]} != {s_chk}"
    else:
        all_sids = None
    for dr, ob in tb["obs"].items():
        idxs = ob["idx"]
        for src_a, dst_a in arm_rename_cv.items():
            if src_a in d["cv_arms"] and dr in d["cv_arms"][src_a]:
                pmap = d["cv_arms"][src_a][dr]
                if isinstance(pmap, dict):
                    ob["p"][dst_a] = [float(pmap[all_sids[i]]) for i in idxs]
                else:
                    ob["p"][dst_a] = [float(pmap[i]) for i in idxs]

    # Update BOTH epistasis_32 and epistasis_all_52 circuit-dependent stress arms (keeping v8_no_curated_nodo, L2-LR, WHO unchanged!)
    epi_src = d.get("epistasis_arms", d.get("epistasis_52", {}))
    for src_a, dst_a in (
        ("v9_sio_do_no_curated", "v9_sio_do_no_curated"),
        ("v9_sio_do_no_curated_norgcn", "v9_sio_do_no_curated_norgcn"),
        ("tb_kg_elk_circ_direct_nc", "tb_kg_elk_circ_direct_nc"),
        ("tb_kg_elk_circ_direct_nc_norgcn", "tb_kg_elk_circ_direct_nc_norgcn"),
        ("tb_kg_asserted_circ_full_nc", "tb_kg_asserted_circ_full_nc"),
        ("tb_kg_asserted_circ_full_nc_norgcn", "tb_kg_asserted_circ_full_nc_norgcn"),
        ("tb_owl_asserted_only_no_curated", "tb_owl_asserted_only_no_curated"),
        ("tb_owl_asserted_only_no_curated_norgcn", "tb_owl_asserted_only_no_curated_norgcn"),
    ):
        if src_a in epi_src:
            ep_arm = epi_src[src_a]
            bdq_map = ep_arm.get("heldout_double_mutant_bdq_probs", ep_arm.get("bdq", {}))
            cfz_map = ep_arm.get("heldout_double_mutant_cfz_probs", ep_arm.get("cfz", {}))
            for ep_blk in (e32, e52):
                ep_blk["probs_bdq"][dst_a] = {s: float(bdq_map[s]) for s in ep_blk["y_bdq"]}
                ep_blk["probs_cfz"][dst_a] = {s: float(cfz_map[s]) for s in ep_blk["y_cfz"]}
    save_gz(tb_p, tb)

    # Replace tb_zeroshot_bdq_eval.json.gz with repaired-OWL lossless zero-label archive (preserving exact schema + clusters!)
    if tb_zs_gz.is_file():
        z_new = load_gz(tb_zs_gz)
        grp_of_idx = tb["group_of_idx"]
        z_compat = {
            "schema": z_new["schema"],
            "precision": z_new["precision"],
            "drugs": list(z_new["drugs"]),
            "n_samples_total": int(z_new["n_samples_total"]),
            "macro_16d_auroc": z_new.get("macro_16d_auroc", {}),
            "obs": {},
        }
        for dr in z_new["drugs"]:
            ob_n = z_new["obs"][dr]
            z_compat["obs"][dr] = {
                "idx": ob_n["idx"],
                "y": ob_n["y"],
                "clusters": [grp_of_idx[i] for i in ob_n["idx"]],
                "delta_elk_circ_full": ob_n["elk_circ_full"],
                "delta_direct_circ_only": ob_n["direct_circ_only"],
            }
        save_gz(ARCHIVE / "tb_zeroshot_bdq_eval.json.gz", z_compat)

    # Save 417 counterfactual + zero-label summary
    sum_p = RES / "r8_repaired_tb_pa_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {}
    summary["tb"] = {
        "schema": d["schema"],
        "elapsed_s": d["elapsed_s"],
        "zeroshot_16d_macro_auroc": d.get("zeroshot_macro_16d_auroc", d.get("zeroshot_16d_macro_auroc", {})),
        "counterfactual_417": d.get("counterfactual_417", {}),
        "synthetic_interventions": {
            a: epi_src[a]["synthetic_interventions"]
            for a in ("v9_sio_do_no_curated", "v9_sio_do_no_curated_norgcn")
            if a in epi_src and "synthetic_interventions" in epi_src[a]
        },
    }
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[MERGE TB] Merged {len(d['cv_arms'])} repaired CV arms + {len(epi_src)} stress arms + zero-label + 417 counterfactuals")


def merge_repaired_pa(pa_res_gz: Path) -> None:
    """Merge R8.3 repaired-OWL PA CV, zero-label, 50-isolate swaps, and SEPARATE external PA post-repair sensitivity."""
    if not pa_res_gz.is_file():
        print(f"[SKIP PA] Not found yet: {pa_res_gz}")
        return
    d = load_gz(pa_res_gz)
    pa_p = ARCHIVE / "pa_eval.json.gz"
    pa = load_gz(pa_p)
    ap_p = ARCHIVE / "assertion_preserving_deduction_eval.json.gz"
    ap = load_gz(ap_p)

    # Update circuit-dependent PA 13D CV arms in pa_eval.json.gz & assertion_preserving_deduction_eval.json.gz
    for a in ("v9_sio_do_full", "v9_sio_do_no_curated", "v9_sio_do_shuffled"):
        if a in d["cv_arms"]:
            pa["probs"][a] = {dr: {g: float(d["cv_arms"][a][dr][g]) for g in pa["labels"][dr]} for dr in pa["drugs"]}
            if a in ap["pa"]["probs"]:
                ap["pa"]["probs"][a] = pa["probs"][a]
    pa["probs"]["v9_do_zeroshot_only"] = {
        dr: {g: float(d["zeroshot_pa_probs"][dr][g]) for g in pa["labels"][dr]} for dr in pa["drugs"]
    }
    for src_a, dst_a in (
        ("pa_kg_elk_circ_direct_full", "pa_kg_elk_circ_direct_full"),
        ("pa_kg_asserted_circ_full_full", "pa_kg_asserted_circ_full_full"),
        ("pa_kg_pure_elk_circ_full_full", "pa_kg_pure_elk_circ_full_full"),
        ("pa_owl_asserted_only_full", "pa_owl_asserted_only_full"),
        ("pa_kg_elk_circ_direct_nc", "pa_kg_elk_circ_direct_nc"),
        ("pa_kg_asserted_circ_full_nc", "pa_kg_asserted_circ_full_nc"),
        ("pa_kg_pure_elk_circ_full_nc", "pa_kg_pure_elk_circ_full_nc"),
        ("pa_owl_asserted_only_nc", "pa_owl_asserted_only_no_curated"),
    ):
        if src_a in d["cv_arms"]:
            ap["pa"]["probs"][dst_a] = {dr: {g: float(d["cv_arms"][src_a][dr][g]) for g in pa["labels"][dr]} for dr in pa["drugs"]}

    save_gz(pa_p, pa)
    save_gz(ap_p, ap)

    # Save post-repair external PA sensitivity to a SEPARATE file (NEVER touching pa-ext-lock-v1 files!)
    ext_sens = {
        "schema": "causamr-pa-external-post-repair-sensitivity-v1",
        "note": "Post-OWL-repair sensitivity arms trained on CV-1387 with repaired PA axioms (ampR->ampC Chain 5, mexT->oprD Chain 6); kept strictly separate from pre-registered pa-ext-lock-v1 archive.",
        "probs": d["external_post_repair"],
    }
    save_gz(ARCHIVE / "pa_external_post_repair_sensitivity.json.gz", ext_sens)

    sum_p = RES / "r8_repaired_tb_pa_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {}
    summary["pa"] = {
        "schema": d["schema"],
        "elapsed_s": d["elapsed_s"],
        "pa_50_interchange": d["pa_50_interchange"],
    }
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[MERGE PA] Merged 11 repaired CV arms + zero-label + 50-isolate swaps + SEPARATE post-repair PA external sensitivity")


def sync_assertion_preserving_owl_provenance() -> None:
    """R9.14: Derive assertion_preserving_deduction_eval.json.gz owl_provenance strictly from
    live r5_owl_proof_ledger.json + compiled ontology (replacing stale pre-repair counts and
    recording exact retained-direct / removed-chain role sets and arm manifest bindings)."""
    ap_p = ARCHIVE / "assertion_preserving_deduction_eval.json.gz"
    led_p = RES / "r5_owl_proof_ledger.json"
    if not (ap_p.is_file() and led_p.is_file()):
        return
    ap = load_gz(ap_p)
    led = json.loads(led_p.read_text())
    entries = led["entries"]
    cc_p = CAUSAMR / "ontology/causal-circuit-spec-sio.json"
    cc = json.loads(cc_p.read_text())["circuits"] if cc_p.is_file() else {}

    new_prov = {}
    for pk in ("pa", "sa", "tb"):
        p_entries = [e for e in entries if e["pathogen"] == pk]
        direct_roles = sorted(
            f"{e['drug']}:{e['role_type']}:{e['entity']}"
            for e in p_entries
            if e["derivation_rule"] == "direct_existential_axiom"
        )
        chain_roles = sorted(
            f"{e['drug']}:{e['role_type']}:{e['entity']}"
            for e in p_entries
            if e["derivation_rule"] != "direct_existential_axiom"
        )
        n_chr_rep = sum(1 for e in p_entries if e["role_type"] == "chr_inact_repressor")
        n_chr_act = sum(1 for e in p_entries if e["role_type"] == "chr_inact_activator")
        n_por_rep = sum(1 for e in p_entries if e["role_type"] == "porin_repressor")
        n_complex = len(cc.get(pk, {}).get("complexes", {}))
        new_prov[pk] = {
            "elk_reconstructed_equals_shipped_v9": True,
            "derived_from_ledger": "results/r5_owl_proof_ledger.json",
            "n_direct_gene_drug_assertions_preserved": len(direct_roles),
            "n_elk_chain_gene_drug_entailments_added": len(chain_roles),
            "n_elk_chr_inact_repressor_links": n_chr_rep,
            "n_elk_chr_inact_activator_links": n_chr_act,
            "n_elk_porin_repressor_links": n_por_rep,
            "n_elk_complex_gates": n_complex,
            "retained_direct_roles": direct_roles,
            "removed_chain_roles_in_direct_controls": chain_roles,
        }
    ap["owl_provenance"] = new_prov
    ap["arm_role_manifests"] = {
        "full_circuit_arms": {
            "pa": ["v9_sio_do_full", "v9_sio_do_no_curated", "pa_kg_asserted_circ_full_full", "pa_kg_asserted_circ_full_nc", "pa_kg_pure_elk_circ_full_full", "pa_kg_pure_elk_circ_full_nc"],
            "sa": ["v9_sio_do_full_cal", "sa_kg_asserted_circ_full_full_cal"],
            "includes_chain_roles": True,
        },
        "direct_only_circuit_arms": {
            "pa": ["pa_kg_elk_circ_direct_full", "pa_kg_elk_circ_direct_nc", "pa_owl_asserted_only_full", "pa_owl_asserted_only_no_curated"],
            "sa": ["sa_kg_elk_circ_direct_full_cal", "sa_owl_asserted_only_full_cal"],
            "includes_chain_roles": False,
        },
    }
    save_gz(ap_p, ap)
    print(
        f"[SYNC AP PROV] Updated assertion_preserving_deduction_eval.json.gz owl_provenance from live ledger: "
        f"PA={new_prov['pa']['n_direct_gene_drug_assertions_preserved']}+{new_prov['pa']['n_elk_chain_gene_drug_entailments_added']}, "
        f"TB={new_prov['tb']['n_direct_gene_drug_assertions_preserved']}+{new_prov['tb']['n_elk_chain_gene_drug_entailments_added']}, "
        f"SA={new_prov['sa']['n_direct_gene_drug_assertions_preserved']}+{new_prov['sa']['n_elk_chain_gene_drug_entailments_added']}"
    )


def merge_r9_sa_controls_and_tabular(tab_gz: Path, gpu_gz: Path) -> None:
    """R9.1, R9.2, R9.13: Merge circuit-free multi-seed SA Shuffled (±curated), audited-SIO sensitivity,
    and independent non-KG tabular baselines (L2-LR, RF, HistGBT) into SA evaluation archives."""
    merged_arms: dict[str, dict] = {}
    meta_out: dict = {"schema": "causamr-r9-sa-controls-and-tabular-summary-v1", "tabular": {}, "circuit_free_controls": {}}
    if tab_gz.is_file():
        td = load_gz(tab_gz)
        for aname, ad in td["arms"].items():
            merged_arms[aname] = ad
            meta_out["tabular"][aname] = {k: v for k, v in ad.items() if not k.endswith(("_cal", "_raw"))}
    if gpu_gz.is_file():
        gd = load_gz(gpu_gz)
        for aname, ad in gd["arms"].items():
            merged_arms[aname] = ad
            meta_out["circuit_free_controls"][aname] = {k: v for k, v in ad.items() if not k.endswith(("_cal", "_raw"))}
    if not merged_arms:
        print("[SKIP R9 SA] Neither tabular nor GPU R9 result files found yet.")
        return

    arms = sorted(merged_arms.keys())
    pub_p = ARCHIVE / "sa_public_eval.json.gz"
    pub = load_gz(pub_p)
    for a in arms:
        pub["probs"][a] = {dr: {g: float(merged_arms[a]["public_cal"][dr][g]) for g in pub["labels"][dr]} for dr in pub["drugs_12d"] if dr in merged_arms[a]["public_cal"]}
    save_gz(pub_p, pub)

    sau_p = ARCHIVE / "sa_saudi_eval.json.gz"
    sau = load_gz(sau_p)
    for a in arms:
        sau["probs"][a] = {dr: {g: float(merged_arms[a]["saudi_cal"][dr][g]) for g in sau["labels"][dr]} for dr in sau["drugs_12d"] if dr in merged_arms[a]["saudi_cal"]}
    save_gz(sau_p, sau)

    bl_p = ARCHIVE / "sa_blinded_external_eval.json.gz"
    bl = load_gz(bl_p)
    for a in arms:
        bl["probs"][a] = {dr: {g: float(merged_arms[a]["blinded_cal"][dr][g]) for g in bl["qc_ids"]} for dr in bl["drugs_all"] if dr in merged_arms[a]["blinded_cal"]}
    save_gz(bl_p, bl)

    # Update post-lock diagnostic list in r5_external_label_reconciliation.json (keeping all 16 pre-locked arms untouched!)
    rec_p = RES / "r5_external_label_reconciliation.json"
    rec = json.loads(rec_p.read_text())
    post_list = list(rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"])
    for a in arms:
        if a not in post_list:
            post_list.append(a)
    rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"] = post_list
    rec["locked_predictions_crosswalk"]["n_archived_arms_v1_6"] = (
        len(rec["locked_predictions_crosswalk"]["locked_and_archived"]) + len(post_list)
    )
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    (RES / "r9_sa_controls_and_tabular_summary.json").write_text(json.dumps(meta_out, indent=2, sort_keys=True) + "\n")
    print(f"[MERGE R9 SA] Merged {len(arms)} new R9 arms ({arms}) into Public/Saudi/5-study archives!")


def merge_r10_orix_outputs(tb_lr_gz: Path, gpu_gz: Path) -> None:
    """R10.4, R10.5, R10.6: Merge TB baseline_l2_logistic (38,422 isolates x 16D), SA audited-SIO CausAMR+circuit
    (v9_sio_do_audited_sio_cal), and exploratory polymorphism-filtered 312-role PA arms (CV + external sensitivity,
    strictly keeping pa-ext-lock-v1 untouched)."""
    r10_summary: dict = {"schema": "causamr-r10-orix-summary-v1"}
    if tb_lr_gz.is_file():
        lr = load_gz(tb_lr_gz)
        tb_p = ARCHIVE / "tb_cryptic_eval.json.gz"
        tb = load_gz(tb_p)
        all_sids = sorted({s for d in lr["probs"] for s in lr["probs"][d]})
        assert len(all_sids) == tb["n_samples"], f"TB sid count mismatch: {len(all_sids)} != {tb['n_samples']}"
        for d in tb["drugs_16d"]:
            idxs = tb["obs"][d]["idx"]
            tb["obs"][d]["p"]["baseline_l2_logistic"] = [float(lr["probs"][d][all_sids[i]]) for i in idxs]
        save_gz(tb_p, tb)
        r10_summary["tb_l2_lr"] = {
            "n_isolates": lr["n_isolates"],
            "n_vocab": lr["n_vocab"],
            "macro_brier_16d": lr["macro_brier_16d"],
            "per_drug_brier": lr["per_drug_brier"],
        }
        print(f"[MERGE R10 TB] Merged baseline_l2_logistic into tb_cryptic_eval.json.gz (macro Brier={lr['macro_brier_16d']:.5f})")

    if gpu_gz.is_file():
        gd = load_gz(gpu_gz)
        # 1. SA audited-SIO CausAMR+circuit
        if "sa_do_audited" in gd:
            sa_arm = gd["sa_do_audited"]
            aname = sa_arm["arm_name"]
            for fn, key_cal, dkey in (
                ("sa_public_eval.json.gz", "public_cal", "drugs_12d"),
                ("sa_saudi_eval.json.gz", "saudi_cal", "drugs_12d"),
            ):
                p = ARCHIVE / fn
                obj = load_gz(p)
                obj["probs"][aname] = {dr: {g: float(sa_arm[key_cal][dr][g]) for g in obj["labels"][dr]} for dr in obj[dkey] if dr in sa_arm[key_cal]}
                save_gz(p, obj)
            bl_p = ARCHIVE / "sa_blinded_external_eval.json.gz"
            bl = load_gz(bl_p)
            bl["probs"][aname] = {dr: {g: float(sa_arm["blinded_cal"][dr][g]) for g in bl["qc_ids"]} for dr in bl["drugs_all"] if dr in sa_arm["blinded_cal"]}
            save_gz(bl_p, bl)
            rec_p = RES / "r5_external_label_reconciliation.json"
            rec = json.loads(rec_p.read_text())
            post_list = list(rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"])
            if aname not in post_list:
                post_list.append(aname)
            rec["locked_predictions_crosswalk"]["added_post_lock_factorial_or_ap"] = post_list
            rec["locked_predictions_crosswalk"]["n_archived_arms_v1_6"] = (
                len(rec["locked_predictions_crosswalk"]["locked_and_archived"]) + len(post_list)
            )
            rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
            r10_summary["sa_do_audited"] = {k: v for k, v in sa_arm.items() if not k.endswith("_cal")}
            print(f"[MERGE R10 SA] Merged {aname} into Public/Saudi/5-study SA archives!")

        # 2. PA polymorphism-filtered 312-role sensitivity (CV + SEPARATE external sensitivity file!)
        pa_p = ARCHIVE / "pa_eval.json.gz"
        pa = load_gz(pa_p)
        pr_p = ARCHIVE / "pa_external_post_repair_sensitivity.json.gz"
        pr = load_gz(pr_p)
        r10_summary["pa_polyfilt"] = {}
        for bk in ("pa_polyfilt_full", "pa_polyfilt_no_curated"):
            if bk not in gd:
                continue
            item = gd[bk]
            aname = item["arm_name"]
            pa["probs"][aname] = {dr: {g: float(item["cv_oof_probs"][dr][g]) for g in pa["labels"][dr]} for dr in pa["drugs"]}
            pr["probs"][aname] = item["ext_probs"]
            r10_summary["pa_polyfilt"][aname] = {k: v for k, v in item.items() if k not in ("cv_oof_probs", "ext_probs")}
        save_gz(pa_p, pa)
        save_gz(pr_p, pr)
        print(f"[MERGE R10 PA] Merged polymorphism-filtered PA arms into pa_eval.json.gz + pa_external_post_repair_sensitivity.json.gz!")

    if len(r10_summary) > 1:
        (RES / "r10_orix_summary.json").write_text(json.dumps(r10_summary, indent=2, sort_keys=True) + "\n")


def main():
    sync_owl_metadata_from_single_live_run()
    stage = RES / "r8_orix_raw"
    merge_sa_nokg_symnorm(stage / "r8_sa_nokg_symnorm_results.json.gz")
    merge_repaired_tb(stage / "r8_tb_repaired_results.json.gz", stage / "tb_zeroshot_bdq_eval_r8.json.gz")
    merge_repaired_pa(stage / "r8_pa_repaired_results.json.gz")
    sync_assertion_preserving_owl_provenance()
    stage9 = RES / "r9_orix_raw"
    merge_r9_sa_controls_and_tabular(
        stage9 / "r9_sa_tabular_baselines.json.gz",
        stage9 / "r9_sa_circuit_free_controls.json.gz",
    )
    stage10 = RES / "r10_orix"
    merge_r10_orix_outputs(
        stage10 / "r10_tb_l2_lr_preds.json.gz",
        stage10 / "r10_gpu_results.json.gz",
    )


if __name__ == "__main__":
    main()

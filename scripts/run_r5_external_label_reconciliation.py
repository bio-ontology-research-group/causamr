#!/usr/bin/env python3
"""Round 5 (R5.6 & R5.10): Full External 5-Study Label Reconciliation, Assay/Unit Audit,
Direct-Binary vs EUCAST-MIC & TMP/SMX Proxy Flags, and Locked Predictions Crosswalk.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request

AB_NORM = {
    "penicillin": "benzylpenicillin",
    "benzylpenicillin": "benzylpenicillin",
    "cefoxitin": "cefoxitin",
    "ciprofloxacin": "ciprofloxacin",
    "clindamycin": "clindamycin",
    "erythromycin": "erythromycin",
    "fusidic acid": "fusidic_acid",
    "fusidic_acid": "fusidic_acid",
    "gentamicin": "gentamicin",
    "levofloxacin": "levofloxacin",
    "methicillin": "methicillin",
    "moxifloxacin": "moxifloxacin",
    "mupirocin": "mupirocin",
    "oxacillin": "oxacillin",
    "rifampin": "rifampicin",
    "rifampicin": "rifampicin",
    "tetracycline": "tetracycline",
    "tobramycin": "tobramycin",
    "trimethoprim": "trimethoprim",
    "trimethoprim/sulfamethoxazole": "trimethoprim",
    "sulfamethoxazole/trimethoprim": "trimethoprim",
    "cotrimoxazole": "trimethoprim",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bvbrc_query(endpoint: str, query_str: str) -> list:
    url = f"https://www.bv-brc.org/api/{endpoint}/?{query_str}&http_accept=application/json"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CausAMR-R5-LabelAudit/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    return []


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Reconcile 5-study external S. aureus BV-BRC AST labels and locked predictions.")
    ap.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent, help="Repository/ismb2027 root directory")
    args = ap.parse_args()
    root = args.base_dir.resolve()
    proto = json.loads((root / "results/blinded_external_protocol.json").read_text())
    receipt = json.loads((root / "results/blinded_predictions_lock_receipt.json").read_text())
    lbls_once = json.loads((root / "results/blinded_external_labels_once.json").read_text())
    bl_arch = json.loads(gzip.open(root / "eval_archive/sa_blinded_external_eval.json.gz", "rt").read())
    locked_gz = root / "eval_archive/blinded_external_predictions_locked.json.gz"

    # 1. Verify locked predictions file SHA-256 against lock receipt & build 24->16 crosswalk!
    locked_sha = sha256_file(locked_gz)
    assert locked_sha == receipt["predictions_sha256"], (
        f"Locked predictions SHA mismatch: {locked_sha} != {receipt['predictions_sha256']}"
    )
    locked_obj = json.loads(gzip.open(locked_gz, "rt").read())
    locked_arms = sorted(locked_obj["models"].keys())
    archived_arms = sorted(bl_arch["probs"].keys())
    # Verify exact float64 bit equality for every overlapping locked arm vs archived arm!
    max_diff_locked_vs_arch = 0.0
    n_compared = 0
    for m in sorted(set(locked_arms) & set(archived_arms)):
        for d in bl_arch["drugs_all"]:
            if d not in bl_arch["probs"][m]:
                continue
            for g, v_arch in bl_arch["probs"][m][d].items():
                v_lock = locked_obj["models"][m][d][g]
                max_diff_locked_vs_arch = max(max_diff_locked_vs_arch, abs(float(v_arch) - float(v_lock)))
                n_compared += 1

    crosswalk = {
        "locked_predictions_file": locked_gz.name,
        "locked_predictions_sha256": locked_sha,
        "matches_lock_receipt": (locked_sha == receipt["predictions_sha256"]),
        "n_locked_arms": len(locked_arms),
        "n_archived_arms_v1_2": len(archived_arms),
        "n_archived_arms_v1_3": len(archived_arms),
        "locked_and_archived": sorted(set(locked_arms) & set(archived_arms)),
        "locked_only_auxiliary": sorted(set(locked_arms) - set(archived_arms)),
        "added_post_lock_factorial_or_ap": sorted(set(archived_arms) - set(locked_arms)),
        "n_locked_vs_archived_probs_checked": n_compared,
        "max_abs_diff_locked_vs_archived": max_diff_locked_vs_arch,
    }
    print("Locked predictions crosswalk:", json.dumps(crosswalk, indent=2), flush=True)

    # 2. Query BV-BRC read-only metadata for all 1,312 locked genomes to audit assay/unit/proxy provenance
    gids = sorted(proto["genomes"].keys())
    rows = []
    for st in range(0, len(gids), 80):
        chunk = gids[st:st + 80]
        q = (
            f"and(in(genome_id,({','.join(chunk)})),eq(evidence,Laboratory%20Method))"
            f"&select(genome_id,antibiotic,evidence,resistant_phenotype,laboratory_typing_method,"
            f"testing_standard,measurement_sign,measurement,measurement_unit,source)&limit(25000)"
        )
        rows.extend(bvbrc_query("genome_amr", q))

    site_of = bl_arch["site_of"]
    by_drug_raw_ab = defaultdict(Counter)
    by_drug_method = defaultdict(Counter)
    by_drug_standard = defaultdict(Counter)
    by_drug_unit = defaultdict(Counter)
    by_study_assay = defaultdict(lambda: defaultdict(Counter))

    # Track per (drug, gid) provenance: direct_binary vs eucast_mic_derived vs non_binary vs conflict
    direct_binary_gids = defaultdict(set)
    eucast_mic_gids = defaultdict(set)
    eucast_mic_units = Counter()
    eucast_mic_methods = Counter()
    tmp_smx_proxy_gids = set()
    tmp_direct_gids = set()
    non_binary_gids = defaultdict(lambda: defaultdict(set))  # drug -> pheno -> {gid}
    any_row_gids = defaultdict(set)

    for r in rows:
        gid = str(r.get("genome_id") or "").strip()
        if gid not in proto["genomes"]:
            continue
        ab_raw = str(r.get("antibiotic") or "").strip().lower()
        ab = AB_NORM.get(ab_raw)
        if not ab:
            continue
        site = site_of[gid]
        any_row_gids[ab].add(gid)
        by_drug_raw_ab[ab][ab_raw] += 1
        meth = str(r.get("laboratory_typing_method") or "unrecorded").strip()
        std = str(r.get("testing_standard") or "unrecorded").strip()
        unit = str(r.get("measurement_unit") or "unrecorded").strip()
        by_drug_method[ab][meth] += 1
        by_drug_standard[ab][std] += 1
        by_drug_unit[ab][unit] += 1
        by_study_assay[site]["typing_method"][meth] += 1
        by_study_assay[site]["testing_standard"][std] += 1
        by_study_assay[site]["measurement_unit"][unit] += 1

        ph = str(r.get("resistant_phenotype") or "").strip().lower()
        if ab == "trimethoprim":
            if "sulfamethoxazole" in ab_raw or "cotrimoxazole" in ab_raw:
                tmp_smx_proxy_gids.add(gid)
            else:
                tmp_direct_gids.add(gid)
        if ph in ("resistant", "susceptible"):
            direct_binary_gids[ab].add(gid)
        elif not ph and std.upper() == "EUCAST" and r.get("measurement"):
            eucast_mic_gids[ab].add(gid)
            eucast_mic_units[unit] += 1
            eucast_mic_methods[meth] += 1
        elif ph:
            non_binary_gids[ab][ph].add(gid)

    # Reconcile every single one of the 14 archived drugs!
    reconciliation = {}
    for d in sorted(bl_arch["drugs_all"]):
        scored = set(bl_arch["labels"][d].keys())
        n_direct = len(scored & direct_binary_gids[d])
        n_eucast = len(scored - direct_binary_gids[d])
        # Verify n_eucast equals scored & eucast_mic_gids[d]
        assert n_eucast == len(scored & eucast_mic_gids[d] - direct_binary_gids[d])
        excl_nonbin = {ph: len(gs - scored) for ph, gs in non_binary_gids[d].items() if len(gs - scored) > 0}
        n_nonbin = len(set().union(*(gs - scored for gs in non_binary_gids[d].values())) if non_binary_gids[d] else set())
        n_conf = int(lbls_once["conflicts_masked_by_drug"].get(d, 0))
        n_other_unparsed = len(any_row_gids[d] - scored) - n_nonbin - n_conf
        n_unmeasured = len(gids) - len(any_row_gids[d])
        n_without_binary = len(gids) - len(scored)
        assert n_without_binary == n_unmeasured + n_nonbin + n_conf + n_other_unparsed
        reconciliation[d] = {
            "n_eligible": len(gids),
            "n_scored_binary": len(scored),
            "n_direct_binary_rs": n_direct,
            "n_eucast_mic_derived": n_eucast,
            "n_without_binary_result": n_without_binary,
            "n_unmeasured": n_unmeasured,
            "n_excluded_non_binary": n_nonbin,
            "excluded_non_binary_breakdown": excl_nonbin,
            "n_excluded_conflict": n_conf,
            "n_other_unparsed_rows": n_other_unparsed,
            "raw_antibiotic_names": dict(by_drug_raw_ab[d]),
            "typing_methods": dict(by_drug_method[d]),
            "testing_standards": dict(by_drug_standard[d]),
            "measurement_units": dict(by_drug_unit[d]),
        }

    n_mapped_14 = sum(sum(v.values()) for v in by_drug_raw_ab.values())
    n_non_model = len(rows) - n_mapped_14
    clean_13_drugs = set(bl_arch["drugs_clean"])
    n_eucast_clean_13d = sum(
        len(bl_arch["labels"][d].keys() & eucast_mic_gids[d] - direct_binary_gids[d])
        for d in clean_13_drugs
    )

    out = {
        "schema": "causamr-r5-external-label-reconciliation-v1",
        "n_genomes_eligible": len(gids),
        "n_raw_rows_fetched": len(rows),
        "n_raw_rows_mapped_to_14_model_drugs": n_mapped_14,
        "n_raw_rows_non_model_drugs": n_non_model,
        "locked_predictions_crosswalk": crosswalk,
        "eucast_mic_audit": {
            "total_eucast_mic_rows": int(sum(eucast_mic_units.values())),
            "n_eucast_mic_rows_in_clean_13d": int(n_eucast_clean_13d),
            "units_observed": dict(eucast_mic_units),
            "methods_observed": dict(eucast_mic_methods),
            "all_units_mg_per_L": (set(eucast_mic_units.keys()) == {"mg/L"}),
            "per_drug_eucast_derived_gids": {d: sorted(bl_arch["labels"][d].keys() & eucast_mic_gids[d] - direct_binary_gids[d]) for d in sorted(bl_arch["drugs_all"]) if (bl_arch["labels"][d].keys() & eucast_mic_gids[d] - direct_binary_gids[d])},
        },
        "trimethoprim_proxy_audit": {
            "n_scored_trimethoprim_total": len(bl_arch["labels"]["trimethoprim"]),
            "n_direct_trimethoprim": len(set(bl_arch["labels"]["trimethoprim"]) & tmp_direct_gids),
            "n_tmp_smx_combo_proxy": len(set(bl_arch["labels"]["trimethoprim"]) & tmp_smx_proxy_gids - tmp_direct_gids),
            "tmp_smx_proxy_gids": sorted(set(bl_arch["labels"]["trimethoprim"]) & tmp_smx_proxy_gids - tmp_direct_gids),
            "raw_names_counts": dict(by_drug_raw_ab["trimethoprim"]),
        },
        "per_study_assay_summary": {
            s: {k: dict(v) for k, v in dmap.items()} for s, dmap in sorted(by_study_assay.items())
        },
        "per_drug_reconciliation": reconciliation,
    }
    out_path = root / "results/r5_external_label_reconciliation.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"Saved {out_path}", flush=True)
    print("EUCAST MIC units/methods:", out["eucast_mic_audit"]["units_observed"], out["eucast_mic_audit"]["methods_observed"])
    print("Trimethoprim direct vs TMP/SMX proxy:", out["trimethoprim_proxy_audit"]["n_direct_trimethoprim"], "vs", out["trimethoprim_proxy_audit"]["n_tmp_smx_combo_proxy"])


if __name__ == "__main__":
    main()

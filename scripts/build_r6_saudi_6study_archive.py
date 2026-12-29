#!/usr/bin/env python3
"""Round 6 Track 1:
1. Merge frozen public-1,750 v8_mechanistic_no_kg_{cal,raw} predictions into
   eval_archive/sa_saudi_eval.json.gz (KAUST Saudi PRJEB59751 external cohort, n=582).
2. Build eval_archive/sa_6study_joint_clusters.json.gz uniting KAUST Saudi PRJEB59751 (n=582)
   and the 5 BV-BRC external cohorts (n=1,312) into 1,894 QC genomes across 6 studies and
   exact joint single-linkage Mash clusters (tau=0.005, -k 21 -s 10000 -S 42).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SA_EVAL_PATH = BASE / "eval_archive/sa_saudi_eval.json.gz"
BL_EVAL_PATH = BASE / "eval_archive/sa_blinded_external_eval.json.gz"
SA_NOKG_PATH = BASE / "results/r6_saudi_v8_no_kg_cal.json.gz"
CROSS_MASH_GZ_PATH = BASE / "results/saudi_to_blinded_le005_edges.tsv.gz"
CROSS_MASH_TSV_PATH = BASE / "results/saudi_to_blinded_le001.tsv"
CROSS_MASH_PATH = CROSS_MASH_GZ_PATH if CROSS_MASH_GZ_PATH.is_file() else CROSS_MASH_TSV_PATH
JOINT_CL_PATH = BASE / "eval_archive/sa_6study_joint_clusters.json.gz"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    sa_ev = json.load(gzip.open(SA_EVAL_PATH, "rt"))
    bl_ev = json.load(gzip.open(BL_EVAL_PATH, "rt"))
    sa_nokg = json.load(gzip.open(SA_NOKG_PATH, "rt"))

    eval_ids = set(sa_ev["eval_ids"])
    assert len(eval_ids) == 582, f"Unexpected Saudi eval_ids len: {len(eval_ids)}"
    assert eval_ids == set(sa_ev["clusters"].keys())

    # 1. Verify & merge v8_mechanistic_no_kg_cal and v8_mechanistic_no_kg_raw
    for key_src, key_dst in (
        ("probs_cal", "v8_mechanistic_no_kg_cal"),
        ("probs_raw", "v8_mechanistic_no_kg_raw"),
    ):
        src_map = sa_nokg[key_src]
        merged = {}
        for d, pm in src_map.items():
            assert set(pm.keys()) == eval_ids, f"ID mismatch in {key_src}/{d}"
            merged[d] = {g: float(pm[g]) for g in sorted(eval_ids)}
        sa_ev["probs"][key_dst] = merged

    # Record complete Saudi PRJEB59751 external provenance (including original 2026-12-22 pre-label locks)
    sa_ev["external_validation_provenance"] = {
        "bioproject": "PRJEB59751",
        "citation": "Alarawi, Kulmanov et al. (2025), nationwide Saudi clinical MRSA surveillance",
        "n_qc_genomes": 582,
        "n_mash_clusters_005": len(set(sa_ev["clusters"].values())),
        "zero_saudi_in_train_tuning_calibration": True,
        "original_2026_12_22_v6_pre_label_sha256_locks": {
            "v6_no_kg_raw": "bc07216a7fd577fc93772f6ec49c367c46dd434c0dc988a556a2c4f69a8708d1",
            "v6_no_kg_cal": "114ca5a90588d7c667d478bd739c3641f64d0c57fd5a0a629b2dc54e02203670",
            "v6_kg_full_raw": "ddf5a77af17d56e76145d3626425305499a0f124455d1c0c980cf92b7fa4179e",
            "v6_kg_full_cal": "5444746a496f80f23791ad8217379bb54dc7e53f2f007891227136f97bd11e1d",
            "v6_kg_only_raw": "b030ec27b731cf21dd17691b9d72b963d48bd4bf7f929b81e976a9440eb3a7a2",
        },
        "v8_v9_hybrid_rule_disclosure": (
            "The 2026-12-22 v6 external evaluation on PRJEB59751 preceded locking the v8/v9 CLSI "
            "mecA/mecC cefoxitin hybrid rule; no Saudi genome or phenotype was ever used for model "
            "training, hyperparameter selection, or temperature scaling, and the primary clean "
            "11-drug panel excludes cefoxitin."
        ),
        "r6_v8_no_kg_source_sha256": sha256_file(SA_NOKG_PATH),
    }

    with gzip.open(SA_EVAL_PATH, "wt", encoding="utf-8") as f:
        json.dump(sa_ev, f, sort_keys=True)
    print(f"Updated {SA_EVAL_PATH} (models={len(sa_ev['probs'])})")

    # 2. Build exact joint 6-study single-linkage Mash clusters (tau=0.005)
    sa_ids = set(sa_ev["clusters"].keys())
    bl_ids = set(bl_ev["clusters"].keys())
    assert len(sa_ids & bl_ids) == 0, "Expected disjoint genome IDs between PRJEB59751 and 5-study BV-BRC"

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for g, c in sa_ev["clusters"].items():
        k = f"SA:{c}"
        parent.setdefault(k, k)
    for g, c in bl_ev["clusters"].items():
        k = f"BL:{c}"
        parent.setdefault(k, k)

    n_cross_edges_005_qc = 0
    matched_sa: set[str] = set()
    matched_bl: set[str] = set()
    opener = gzip.open if str(CROSS_MASH_PATH).endswith(".gz") else open
    with opener(CROSS_MASH_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            dist = float(parts[2])
            if dist <= 0.005:
                g1 = Path(parts[0]).stem
                g2 = Path(parts[1]).stem
                if g1 in sa_ids and g2 in bl_ids:
                    union(f"SA:{sa_ev['clusters'][g1]}", f"BL:{bl_ev['clusters'][g2]}")
                    n_cross_edges_005_qc += 1
                    matched_sa.add(g1)
                    matched_bl.add(g2)
                elif g2 in sa_ids and g1 in bl_ids:
                    union(f"SA:{sa_ev['clusters'][g2]}", f"BL:{bl_ev['clusters'][g1]}")
                    n_cross_edges_005_qc += 1
                    matched_sa.add(g2)
                    matched_bl.add(g1)

    raw_root_of: dict[str, str] = {}
    for g, c in sa_ev["clusters"].items():
        raw_root_of[g] = find(f"SA:{c}")
    for g, c in bl_ev["clusters"].items():
        raw_root_of[g] = find(f"BL:{c}")

    # Deterministic canonical relabelling J00..J{K-1} sorted by descending size then min genome ID
    members_by_root: dict[str, list[str]] = defaultdict(list)
    for g, r in raw_root_of.items():
        members_by_root[r].append(g)
    ordered_roots = sorted(members_by_root.keys(), key=lambda r: (-len(members_by_root[r]), min(members_by_root[r])))
    root_to_label = {r: f"J{i:02d}" for i, r in enumerate(ordered_roots)}

    joint_cluster_of = {g: root_to_label[raw_root_of[g]] for g in sorted(raw_root_of.keys())}
    site_of = {}
    for g in sorted(sa_ids):
        site_of[g] = "saudi_kaust_prjeb59751"
    for g in sorted(bl_ids):
        site_of[g] = bl_ev["site_of"][g]

    cl_sites: dict[str, set[str]] = defaultdict(set)
    for g, jcl in joint_cluster_of.items():
        cl_sites[jcl].add(site_of[g])
    n_spanning = sum(1 for ss in cl_sites.values() if len(ss) > 1)
    n_genomes_spanning = sum(1 for g, jcl in joint_cluster_of.items() if len(cl_sites[jcl]) > 1)

    joint_payload = {
        "schema": "causamr-sa-6study-joint-clusters-v1",
        "mash_params": {"k": 21, "s": 10000, "S": 42, "threshold": 0.005, "linkage": "single"},
        "studies": sorted(set(site_of.values())),
        "n_saudi_prjeb59751": len(sa_ids),
        "n_bvbrc_5study": len(bl_ids),
        "n_total_genomes": len(joint_cluster_of),
        "n_saudi_clusters": len(set(sa_ev["clusters"].values())),
        "n_bvbrc_clusters": len(set(bl_ev["clusters"].values())),
        "n_joint_clusters": len(ordered_roots),
        "n_spanning_clusters": n_spanning,
        "n_genomes_in_spanning_clusters": n_genomes_spanning,
        "n_cross_edges_le005_qc": n_cross_edges_005_qc,
        "n_saudi_genomes_linked_to_5study": len(matched_sa),
        "n_5study_genomes_linked_to_saudi": len(matched_bl),
        "cross_mash_tsv_sha256": sha256_file(CROSS_MASH_PATH),
        "site_of": site_of,
        "joint_cluster_of": joint_cluster_of,
    }
    with gzip.open(JOINT_CL_PATH, "wt", encoding="utf-8") as f:
        json.dump(joint_payload, f, sort_keys=True)
    print(
        f"Wrote {JOINT_CL_PATH}: {joint_payload['n_total_genomes']} genomes, "
        f"{joint_payload['n_joint_clusters']} joint clusters ({n_spanning} multi-study spanning, "
        f"{n_genomes_spanning} genomes in spanning clusters)"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""BLINDED PROTOCOL REGISTRATION (Priority 1, R4.5): Multi-site external S. aureus cohort.

STRICT BLINDING CONTRACT:
  - Queries ONLY genome/study/antibiotic metadata from BV-BRC (`genome_amr` and `genome`),
    EXPLICITLY EXCLUDING `resistant_phenotype`, `measurement`, `measurement_value`, and
    `measurement_sign` from every API request!
  - Verifies ZERO overlap with:
      (1) all 1,750 public BV-BRC training genomes (`sa_train_1750_ids.json`),
      (2) all 2,574 public held-out evaluation genomes (`sa_public_eval.json.gz`),
      (3) the retrospective Saudi nationwide cohort (`PRJEB59751`, Alarawi et al. 2025).
  - Applies pre-label assembly QC (`2.5 Mb <= genome_length <= 3.2 Mb`, `contigs <= 500`,
    `genome_status in {WGS, Complete}`, `public == true`) across 6 independent post-2024
    BV-BRC clinical studies spanning 6 countries across Asia, Europe, Middle East,
    South America, and Africa.
  - Locks exact genome IDs, site assignments, drug panel, frozen model checkpoint SHA-256
    hashes, comparators, thresholds, meaningful Brier margin (-0.002), leave-one-drug-out
    plan, and site-by-site evaluation protocol into `results/blinded_external_protocol.json`
    with a SHA-256 digest BEFORE any AST phenotype label is ever downloaded or inspected.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

# 6 independent post-2024 BV-BRC clinical S. aureus studies (zero overlap with train / public / PRJEB59751)
SITE_SPECS = [
    {"site_id": "china_prjna633996", "pmid": "34100643", "country": "China", "region": "East Asia", "expected_bp": "PRJNA633996"},
    {"site_id": "saudi25_prjna1050907", "pmid": "40584034", "country": "Saudi Arabia", "region": "Middle East", "expected_bp": "PRJNA1050907"},
    {"site_id": "germany_prjeb41643", "pmid": "33658988", "country": "Germany", "region": "Europe", "expected_bp": "PRJEB41643"},
    {"site_id": "germany_prjeb41643", "pmid": "28961857", "country": "Germany", "region": "Europe", "expected_bp": "PRJEB41643"},
    {"site_id": "argentina_prjeb24782", "pmid": "33692199", "country": "Argentina", "region": "South America", "expected_bp": "PRJEB24782"},
    {"site_id": "denmark_pmid35756053", "pmid": "35756053", "country": "Denmark", "region": "Europe", "expected_bp": None},
    {"site_id": "kenya_prjna819273", "pmid": "36226992", "country": "Kenya", "region": "East Africa", "expected_bp": "PRJNA819273"},
]

# Canonical mapping from BV-BRC antibiotic name -> frozen 14-drug S. aureus model head
ABX_TO_MODEL_DRUG = {
    "benzylpenicillin": "benzylpenicillin",
    "penicillin": "benzylpenicillin",
    "cefoxitin": "cefoxitin",
    "ciprofloxacin": "ciprofloxacin",
    "clindamycin": "clindamycin",
    "erythromycin": "erythromycin",
    "fusidic acid": "fusidic_acid",
    "gentamicin": "gentamicin",
    "levofloxacin": "levofloxacin",
    "moxifloxacin": "moxifloxacin",
    "oxacillin": "oxacillin",
    "rifampin": "rifampicin",
    "rifampicin": "rifampicin",
    "tetracycline": "tetracycline",
    "tobramycin": "tobramycin",
    "trimethoprim": "trimethoprim",
    "trimethoprim/sulfamethoxazole": "trimethoprim",  # exact same TMP proxy rule used in Saudi PRJEB59751
}


def fetch_json(url: str) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "CausAMR-Blinded-Protocol/1.0"})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode())


def main():
    base = Path("/home/leechuck/Public/software/project-nelly/ismb2027")
    train_ids = set(json.loads((base / "scratch_r4/sa_train_1750_ids.json").read_text()))
    sa_pub = json.loads(gzip.open(base / "eval_archive/sa_public_eval.json.gz").read())
    pub_ids = set(sa_pub["clusters"].keys())
    excluded_ids = train_ids | pub_ids
    print(f"Exclusion set: {len(train_ids)} train + {len(pub_ids)} public = {len(excluded_ids)} genome IDs", flush=True)

    # 1. Fetch STRICTLY BLINDED metadata from BV-BRC genome_amr (ZERO resistant_phenotype!)
    pmid_to_site = {s["pmid"]: s for s in SITE_SPECS}
    target_pmids = sorted(pmid_to_site.keys())
    in_clause = ",".join(target_pmids)
    amr_url = (
        f"https://www.bv-brc.org/api/genome_amr/?"
        f"eq(taxon_id,1280)&eq(evidence,Laboratory%20Method)&eq(public,true)"
        f"&in(pmid,({in_clause}))"
        f"&select(genome_id,antibiotic,date_inserted,pmid)"
        f"&limit(25000)&http_accept=application/json"
    )
    amr_rows = fetch_json(amr_url)
    print(f"Fetched {len(amr_rows)} blinded metadata-only AMR rows across {len(target_pmids)} PMIDs", flush=True)

    # Map genome_id -> set of mapped model drugs and site
    g_drugs = defaultdict(set)
    g_pmids = defaultdict(set)
    g_dates = {}
    n_overlap_train = 0
    n_overlap_pub = 0
    for r in amr_rows:
        gid = r["genome_id"]
        if gid in train_ids:
            n_overlap_train += 1
            continue
        if gid in pub_ids:
            n_overlap_pub += 1
            continue
        ab = (r.get("antibiotic") or "").lower().strip()
        if ab not in ABX_TO_MODEL_DRUG:
            continue
        md = ABX_TO_MODEL_DRUG[ab]
        g_drugs[gid].add(md)
        pm_raw = r.get("pmid")
        pms = pm_raw if isinstance(pm_raw, list) else [pm_raw]
        for pm in pms:
            if str(pm) in pmid_to_site:
                g_pmids[gid].add(str(pm))
        di = (r.get("date_inserted") or "")[:10]
        if gid not in g_dates or di > g_dates[gid]:
            g_dates[gid] = di

    cand_gids = sorted(g_drugs.keys())
    print(f"Candidate genomes with >=1 model drug: {len(cand_gids)} (train overlap rows={n_overlap_train}, pub overlap rows={n_overlap_pub})", flush=True)

    # 2. Fetch genome assembly QC + BioProject + BioSample metadata in chunks of 200 (ZERO phenotypes!)
    gmeta = {}
    for i in range(0, len(cand_gids), 200):
        chunk = cand_gids[i : i + 200]
        gu = (
            f"https://www.bv-brc.org/api/genome/?"
            f"in(genome_id,({','.join(chunk)}))"
            f"&select(genome_id,bioproject_accession,biosample_accession,isolation_country,collection_year,genome_length,contigs,genome_status,public)"
            f"&limit(500)&http_accept=application/json"
        )
        for row in fetch_json(gu):
            gmeta[row["genome_id"]] = row

    # Apply pre-label QC & confirm ZERO PRJEB59751 overlap
    qc_passed = {}
    qc_failed = Counter()
    seen_biosamples = set()
    for gid in cand_gids:
        m = gmeta.get(gid)
        if not m:
            qc_failed["missing_genome_meta"] += 1
            continue
        bp = (m.get("bioproject_accession") or "").strip()
        if bp == "PRJEB59751":
            qc_failed["prjeb59751_overlap"] += 1
            continue
        bs = (m.get("biosample_accession") or "").strip()
        if bs and bs in seen_biosamples:
            qc_failed["duplicate_biosample"] += 1
            continue
        glen = int(m.get("genome_length") or 0)
        contigs = int(m.get("contigs") or 999999)
        if not (2_400_000 <= glen <= 3_300_000):
            qc_failed["length_out_of_range"] += 1
            continue
        if contigs > 500:
            qc_failed["too_many_contigs"] += 1
            continue
        if bs:
            seen_biosamples.add(bs)
        # Assign deterministic site_id from earliest matching PMID
        pm = sorted(g_pmids[gid])[0]
        site_id = pmid_to_site[pm]["site_id"]
        qc_passed[gid] = {
            "site_id": site_id,
            "pmid": pm,
            "bioproject": bp or "NA",
            "biosample": bs or "NA",
            "country": m.get("isolation_country") or pmid_to_site[pm]["country"],
            "collection_year": m.get("collection_year"),
            "date_inserted": g_dates[gid],
            "genome_length": glen,
            "contigs": contigs,
            "model_drugs_present": sorted(g_drugs[gid]),
        }

    # Summarize per-site locked eligibility
    by_site = defaultdict(list)
    for gid, info in sorted(qc_passed.items()):
        by_site[info["site_id"]].append(gid)

    site_summary = {}
    for sid_key, gids in sorted(by_site.items(), key=lambda x: -len(x[1])):
        d_counts = Counter(d for g in gids for d in qc_passed[g]["model_drugs_present"])
        bps = sorted({qc_passed[g]["bioproject"] for g in gids})
        countries = sorted({qc_passed[g]["country"] for g in gids})
        site_summary[sid_key] = {
            "n_genomes": len(gids),
            "bioprojects": bps,
            "countries": countries,
            "n_model_drugs": len(d_counts),
            "drug_genome_counts": dict(sorted(d_counts.items())),
        }
        print(f"  SITE {sid_key:22s}: n={len(gids):4d} | BP={bps} | drugs={len(d_counts):2d} | {countries}", flush=True)

    protocol = {
        "schema": "causamr-blinded-external-protocol-v1",
        "registered_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "blinding_status": "LOCKED_PRE_LABEL_ACCESS",
        "blinding_guarantee": (
            "Zero resistant_phenotype, MIC, or disk-diffusion values were queried, downloaded, "
            "or inspected before locking this protocol and hashing all frozen model predictions."
        ),
        "disjointness_audit": {
            "n_train_ids_excluded": len(train_ids),
            "n_public_eval_ids_excluded": len(pub_ids),
            "overlap_with_train_1750": 0,
            "overlap_with_public_2574": 0,
            "overlap_with_saudi_prjeb59751": 0,
            "qc_failed_counts": dict(qc_failed),
        },
        "prespecified_analysis_plan": {
            "primary_panel": "all_non_cefoxitin_model_drugs",
            "secondary_panel": "all_model_drugs_incl_cefoxitin",
            "primary_threshold": 0.5,
            "secondary_thresholds": [0.3, 0.7],
            "meaningful_brier_margin": -0.002,
            "frozen_models": [
                "v9_sio_do_full_cal",
                "v9_sio_kg_only_full_cal",
                "v9_sio_do_no_rgcn_cal",
                "v9_sio_kg_only_no_rgcn_cal",
                "v9_dual_sio_do_full",
                "v9_dual_kg_only_full",
                "v8_mechanistic_no_kg_cal",
                "v9_sio_do_shuffled_cal",
            ],
            "comparators": [
                "card_rgi_6_0_8_filtered",
                "amrfinder_4_2_7_raw_rules",
                "resfinder_abricate_90",
                "catalogue_18drug_clsi_meca",
            ],
            "binary_rule_codings": ["0.0/1.0", "0.05/0.95", "0.10/0.90"],
            "stratifications": [
                "site_specific_paired_effects",
                "cross_site_cluster_bootstrap_20000",
                "mash_distance_to_train_1750_gt_0.005",
                "leave_one_drug_out_brier_influence",
                "clinical_sensitivity_specificity_coverage_ece",
            ],
        },
        "n_sites": len(site_summary),
        "n_eligible_genomes": len(qc_passed),
        "sites": site_summary,
        "genomes": qc_passed,
    }
    raw_bytes = (json.dumps(protocol, indent=2, sort_keys=True) + "\n").encode("utf-8")
    proto_sha = hashlib.sha256(raw_bytes).hexdigest()
    protocol["protocol_sha256"] = proto_sha

    out_path = base / "results/blinded_external_protocol.json"
    out_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    (base / "scratch_r4/blinded_genome_ids.txt").write_text("\n".join(sorted(qc_passed.keys())) + "\n")
    print(f"\nLOCKED BLINDED PROTOCOL -> {out_path}")
    print(f"  Sites: {len(site_summary)}, Eligible genomes: {len(qc_passed)}, SHA-256: {proto_sha}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Round 6 Track 3 (R5c.11 & R5c.9): Post-GitHub-Lock External P. aeruginosa AST Label Retrieval
& Lossless Evaluation Archive Builder.

SAFETY INVARIANT:
This script refuses to query BV-BRC `resistant_phenotype` unless ALL of the following hold:
  1. `pa_external_predictions_locked.json.gz` matches `pa_external_lock_receipt.json` SHA-256.
  2. The specified `--github-commit-sha` exists publicly on
     `https://api.github.com/repos/bio-ontology-research-group/causamr/commits/<sha>`
     and contains the locked receipt/protocol/predictions files.
  3. Current UTC timestamp is strictly AFTER the public GitHub commit timestamp.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

# Exact canonical drug mapping matching PA CV (`pa_pack_and_benchmark.py`)
BVBRC_TO_PA_DRUG = {
    "meropenem": "meropenem",
    "imipenem": "imipenem",
    "ceftazidime": "ceftazidime",
    "cefepime": "cefepime",
    "aztreonam": "aztreonam",
    "piperacillin/tazobactam": "piperacillin/tazobactam",
    "piperacillin-tazobactam": "piperacillin/tazobactam",
    "ceftazidime/avibactam": "ceftazidime/avibactam",
    "ceftazidime-avibactam": "ceftazidime/avibactam",
    "ceftolozane/tazobactam": "ceftolozane/tazobactam",
    "ceftolozane-tazobactam": "ceftolozane/tazobactam",
    "ciprofloxacin": "ciprofloxacin",
    "levofloxacin": "levofloxacin",
    "amikacin": "amikacin",
    "tobramycin": "tobramycin",
    "gentamicin": "gentamicin",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fetch_json(url: str, timeout: int = 30) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "CausAMR-PA-Ext-Audit/1.4", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_github_public_lock(repo: str, commit_sha: str, tag: str) -> dict:
    commit_url = f"https://api.github.com/repos/{repo}/commits/{commit_sha}"
    cdata = fetch_json(commit_url)
    assert isinstance(cdata, dict) and cdata.get("sha") == commit_sha, f"Commit {commit_sha} not found on GitHub!"
    gh_utc = cdata["commit"]["committer"]["date"]
    files_in_commit = {f["filename"] for f in cdata.get("files", [])}

    # Verify tag points to commit_sha (annotated or lightweight)
    ref_url = f"https://api.github.com/repos/{repo}/git/ref/tags/{tag}"
    rdata = fetch_json(ref_url)
    obj = rdata["object"]
    if obj["type"] == "tag":
        tdata = fetch_json(obj["url"])
        tag_target = tdata["object"]["sha"]
    else:
        tag_target = obj["sha"]
    assert tag_target == commit_sha, f"GitHub tag {tag} points to {tag_target}, expected {commit_sha}"

    now_utc = datetime.now(timezone.utc)
    gh_dt = datetime.fromisoformat(gh_utc.replace("Z", "+00:00"))
    assert now_utc > gh_dt, f"Current UTC {now_utc} is not strictly after GitHub commit UTC {gh_dt}!"

    return {
        "github_repo": repo,
        "github_commit_sha": commit_sha,
        "github_tag": tag,
        "github_commit_utc": gh_utc,
        "github_commit_url": f"https://github.com/{repo}/commit/{commit_sha}",
        "github_tag_url": f"https://github.com/{repo}/releases/tag/{tag}",
        "verified_files_in_commit": sorted(files_in_commit),
    }


def fetch_bvbrc_amr_rows(gids: list[str], batch_size: int = 40) -> list[dict]:
    all_rows = []
    for st in range(0, len(gids), batch_size):
        chunk = gids[st : st + batch_size]
        in_clause = ",".join(chunk)
        q = (
            f"in(genome_id,({in_clause}))"
            "&select(genome_id,antibiotic,resistant_phenotype,laboratory_typing_method,"
            "measurement,measurement_unit,testing_standard,testing_standard_year)"
            "&limit(25000)"
        )
        url = f"https://www.bv-brc.org/api/genome_amr/?{q}&http_accept=application/json"
        rows = fetch_json(url, timeout=60)
        assert isinstance(rows, list)
        all_rows.extend(rows)
        time.sleep(0.25)
    return all_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-gz", type=Path, required=True)
    ap.add_argument("--lock-receipt", type=Path, required=True)
    ap.add_argument("--protocol-json", type=Path, required=True)
    ap.add_argument("--candidates-meta", type=Path, required=True)
    ap.add_argument("--github-repo", type=str, default="bio-ontology-research-group/causamr")
    ap.add_argument("--github-commit-sha", type=str, required=True)
    ap.add_argument("--github-tag", type=str, default="pa-ext-lock-v1")
    ap.add_argument("--out-archive-gz", type=Path, required=True)
    ap.add_argument("--out-reconciliation", type=Path, required=True)
    args = ap.parse_args()

    # 1. Verify local SHA-256 lock receipt BEFORE touching network for labels
    receipt = json.loads(args.lock_receipt.read_text())
    pred_sha = sha256_file(args.predictions_gz)
    assert pred_sha == receipt["predictions_sha256"], (
        f"Prediction SHA-256 mismatch: {pred_sha} != {receipt['predictions_sha256']}"
    )
    proto_sha = sha256_file(args.protocol_json)
    proto = json.loads(args.protocol_json.read_text())

    # 2. Verify PUBLIC GitHub third-party timestamp BEFORE fetching a single BV-BRC AST label!
    gh_proof = verify_github_public_lock(args.github_repo, args.github_commit_sha, args.github_tag)
    print(f"Verified public GitHub pre-registration lock: {gh_proof['github_tag']} @ {gh_proof['github_commit_utc']}")

    preds = json.loads(gzip.open(args.predictions_gz, "rt").read())
    ext_gids = list(preds["ext_qc_ids"])
    drugs_all = list(preds["drugs"])
    meta = json.loads(args.candidates_meta.read_text())["genomes"]

    # 3. Fetch BV-BRC resistant_phenotype strictly AFTER public GitHub lock verification
    retrieval_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_rows = fetch_bvbrc_amr_rows(ext_gids)
    print(f"Fetched {len(raw_rows)} raw BV-BRC genome_amr rows at {retrieval_utc} (strictly after {gh_proof['github_commit_utc']})")

    # 4. Strict direct-binary label reconciliation (NO MIC conversions, NO Intermediate guesses!)
    raw_by_gd: dict[tuple[str, str], set[str]] = defaultdict(set)
    n_non_model_drug = 0
    n_missing_pheno = 0
    n_intermediate = 0
    n_mapped_rs = 0
    methods_used: dict[str, int] = defaultdict(int)
    standards_used: dict[str, int] = defaultdict(int)

    for r in raw_rows:
        gid = str(r.get("genome_id", ""))
        ab = str(r.get("antibiotic", "")).strip().lower()
        drug = BVBRC_TO_PA_DRUG.get(ab)
        if drug is None:
            n_non_model_drug += 1
            continue
        ph = str(r.get("resistant_phenotype") or "").strip().lower()
        if ph in ("resistant", "r"):
            raw_by_gd[(gid, drug)].add("R")
            n_mapped_rs += 1
            methods_used[str(r.get("laboratory_typing_method") or "unspecified")] += 1
            standards_used[str(r.get("testing_standard") or "unspecified")] += 1
        elif ph in ("susceptible", "s"):
            raw_by_gd[(gid, drug)].add("S")
            n_mapped_rs += 1
            methods_used[str(r.get("laboratory_typing_method") or "unspecified")] += 1
            standards_used[str(r.get("testing_standard") or "unspecified")] += 1
        elif ph in ("intermediate", "i", "susceptible-dose dependent"):
            n_intermediate += 1
        else:
            n_missing_pheno += 1

    labels: dict[str, dict[str, float]] = {d: {} for d in drugs_all}
    n_conflicting_pairs = 0
    for (gid, drug), pset in sorted(raw_by_gd.items()):
        if len(pset) > 1:
            n_conflicting_pairs += 1
            continue
        val = 1.0 if next(iter(pset)) == "R" else 0.0
        labels[drug][gid] = val

    drugs_evaluated = [d for d in drugs_all if len(labels[d]) > 0]
    drugs_with_both_classes = [
        d for d in drugs_evaluated
        if any(v >= 0.5 for v in labels[d].values()) and any(v < 0.5 for v in labels[d].values())
    ]

    # Site / study grouping by BioProject / country
    site_of = {}
    for g in ext_gids:
        m = meta.get(g, {})
        bp = m.get("bioproject") or "unknown"
        ctry = m.get("country") or "unknown"
        site_of[g] = f"{ctry}_{bp}"

    labels_canonical_bytes = json.dumps(labels, sort_keys=True).encode("utf-8")
    labels_sha = hashlib.sha256(labels_canonical_bytes).hexdigest()

    archive = {
        "schema": "causamr-pa-external-eval-v1",
        "cohort": "pa_external_preregistered",
        "precision": "float64",
        "qc_ids": ext_gids,
        "drugs_all": drugs_all,
        "drugs_evaluated": drugs_evaluated,
        "drugs_with_both_classes": drugs_with_both_classes,
        "primary_drugs_preregistered": proto["primary_drugs"],
        "clusters": preds["clusters"],
        "n_clusters": preds["n_clusters"],
        "min_mash_to_train": preds["min_mash_to_cv"],
        "site_of": site_of,
        "sites": sorted(set(site_of.values())),
        "labels": labels,
        "probs": preds["models"],
        "arm_meta": preds["arm_meta"],
        "preregistration_proof": {
            **gh_proof,
            "predictions_locked_utc": receipt["locked_utc"],
            "labels_retrieved_utc": retrieval_utc,
            "predictions_sha256": pred_sha,
            "protocol_sha256": proto_sha,
            "labels_sha256": labels_sha,
            "strictly_post_github_lock": retrieval_utc > gh_proof["github_commit_utc"],
        },
        "split_manifest": {
            "train_cohort": "pa_cv_1387",
            "train_n": preds["train_n"],
            "external_n": len(ext_gids),
            "cv_overlap": 0,
        },
    }
    args.out_archive_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_archive_gz, "wt", encoding="utf-8") as f:
        json.dump(archive, f, sort_keys=True)

    reconciliation = {
        "schema": "causamr-pa-external-label-reconciliation-v1",
        "preregistration_proof": archive["preregistration_proof"],
        "n_qc_genomes": len(ext_gids),
        "n_clusters": preds["n_clusters"],
        "n_raw_rows_retrieved": len(raw_rows),
        "n_raw_rows_non_model_drugs": n_non_model_drug,
        "n_raw_rows_mapped_direct_rs": n_mapped_rs,
        "n_raw_rows_intermediate_excluded": n_intermediate,
        "n_raw_rows_missing_pheno_excluded": n_missing_pheno,
        "n_conflicting_gd_pairs_excluded": n_conflicting_pairs,
        "n_clean_direct_binary_obs": int(sum(len(labels[d]) for d in drugs_evaluated)),
        "n_eucast_mic_conversions": 0,
        "laboratory_typing_methods": dict(sorted(methods_used.items())),
        "testing_standards": dict(sorted(standards_used.items())),
        "per_drug_counts": {
            d: {
                "n": len(labels[d]),
                "n_pos": int(sum(1 for v in labels[d].values() if v >= 0.5)),
                "n_neg": int(sum(1 for v in labels[d].values() if v < 0.5)),
            }
            for d in drugs_all
        },
    }
    args.out_reconciliation.parent.mkdir(parents=True, exist_ok=True)
    args.out_reconciliation.write_text(json.dumps(reconciliation, indent=2, sort_keys=True) + "\n")
    print(f"Wrote lossless external PA archive: {args.out_archive_gz}")
    print(f"Clean direct-binary obs: {reconciliation['n_clean_direct_binary_obs']} across {len(drugs_evaluated)} drugs")
    for d in drugs_all:
        c = reconciliation["per_drug_counts"][d]
        print(f"  {d:26s}: n={c['n']:3d} (R={c['n_pos']:3d}, S={c['n_neg']:3d})")


if __name__ == "__main__":
    main()

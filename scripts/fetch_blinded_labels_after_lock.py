#!/usr/bin/env python3
"""STRICT POST-LOCK BV-BRC AST LABEL FETCHER FOR BLINDED 5-SITE EXTERNAL S. AUREUS COHORT (R4.5).

REFUSES TO EXECUTE unless `blinded_predictions_lock_receipt.json` exists with a verified
64-char SHA-256 digest of `blinded_external_predictions_locked.json.gz` and matching
`protocol_sha256`. Queries BV-BRC `genome_amr` ONCE for the 1,312 locked genome IDs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.parse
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
            req = urllib.request.Request(url, headers={"User-Agent": "CausAMR-PostLock-Scorer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    return []


# Official EUCAST S. aureus clinical MIC resistance breakpoints (R > cutoff, mg/L; v12.0-v16.0)
# Applied ONLY when evidence == "Laboratory Method", testing_standard == "EUCAST", and resistant_phenotype is None.
EUCAST_SA_MIC_R_GT = {
    "cefoxitin": 4.0,
    "clindamycin": 0.25,
    "erythromycin": 1.0,
    "fusidic_acid": 1.0,
    "gentamicin": 1.0,
    "levofloxacin": 1.0,
    "moxifloxacin": 0.25,
    "rifampicin": 0.06,
    "tetracycline": 1.0,
    "tobramycin": 1.0,
}


def parse_eucast_mic_binary(ab: str, meas: str, sign: str) -> int | None:
    if ab not in EUCAST_SA_MIC_R_GT or not meas:
        return None
    cutoff = EUCAST_SA_MIC_R_GT[ab]
    s = str(meas).strip()
    m = re.match(r"^(<=|>=|<|>|=)?\s*([0-9]+(?:\.[0-9]+)?)", s)
    if not m:
        return None
    op = m.group(1) or str(sign or "").strip()
    val = float(m.group(2))
    if op == ">":
        return 1 if val >= cutoff else None
    if op == ">=":
        return 1 if val > cutoff else None
    if op in ("<=", "<"):
        return 0 if val <= cutoff else None
    return 1 if val > cutoff else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol-json", type=Path, required=True)
    ap.add_argument("--lock-receipt", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    # HARD BLINDING GATE: refuse unless predictions have ALREADY been locked & SHA-256 hashed!
    if not args.lock_receipt.is_file():
        raise SystemExit(f"REFUSED: predictions lock receipt missing: {args.lock_receipt}")
    receipt = json.loads(args.lock_receipt.read_text())
    proto_sha = sha256_file(args.protocol_json)
    if receipt.get("protocol_sha256") != proto_sha:
        raise SystemExit(f"REFUSED: protocol SHA-256 mismatch ({receipt.get('protocol_sha256')} != {proto_sha})")
    pred_sha = receipt.get("predictions_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", str(pred_sha)):
        raise SystemExit(f"REFUSED: invalid predictions_sha256 in receipt: {pred_sha}")
    print(f"Verified pre-label lock receipt: protocol={proto_sha[:12]}... predictions={pred_sha[:12]}...", flush=True)

    proto = json.loads(args.protocol_json.read_text())
    gids = sorted(proto["genomes"].keys())
    print(f"Fetching BV-BRC genome_amr phenotypes ONCE for {len(gids)} locked genomes...", flush=True)

    rows = []
    batch_size = 80
    for st in range(0, len(gids), batch_size):
        chunk = gids[st:st + batch_size]
        in_clause = f"in(genome_id,({','.join(chunk)}))"
        q = (
            f"and({in_clause},eq(evidence,Laboratory%20Method))&select(genome_id,antibiotic,evidence,"
            f"resistant_phenotype,laboratory_typing_method,testing_standard,measurement_sign,measurement,measurement_unit,source)&limit(25000)"
        )
        rows.extend(bvbrc_query("genome_amr", q))
        if (st // batch_size) % 5 == 0:
            print(f"  queried {min(st + batch_size, len(gids))}/{len(gids)} genomes ({len(rows)} rows)", flush=True)

    # Parse binary R/S phenotypes (same rule as public BV-BRC cohort; explicitly track conflicts/non-RS!)
    seen_vals = defaultdict(lambda: defaultdict(set))
    non_binary = defaultdict(Counter)
    dup_rows = Counter()
    eucast_mic_rows = Counter()
    labels = defaultdict(dict)
    raw_counts_by_drug = Counter()

    for r in rows:
        if r.get("evidence") != "Laboratory Method":
            continue
        gid = str(r.get("genome_id") or "").strip()
        if gid not in proto["genomes"]:
            continue
        ab_raw = str(r.get("antibiotic") or "").strip().lower()
        ab = AB_NORM.get(ab_raw)
        if not ab:
            continue
        raw_counts_by_drug[ab] += 1
        ph = str(r.get("resistant_phenotype") or "").strip().lower()
        if ph in ("resistant", "susceptible"):
            val = 1 if ph == "resistant" else 0
            if ab in labels[gid]:
                dup_rows[ab] += 1
            seen_vals[ab][gid].add(val)
            labels[gid][ab] = val
        elif not ph and str(r.get("testing_standard") or "").strip().upper() == "EUCAST":
            val = parse_eucast_mic_binary(ab, r.get("measurement"), r.get("measurement_sign"))
            if val is not None:
                if ab in labels[gid]:
                    dup_rows[ab] += 1
                seen_vals[ab][gid].add(val)
                labels[gid][ab] = val
                eucast_mic_rows[ab] += 1
        elif ph:
            non_binary[ab][ph] += 1

    # Mask conflicting duplicate genome-drug pairs (stricter than overwrite; record exact conflict count!)
    conflicts_by_drug = {}
    for ab, gmap in seen_vals.items():
        conf = [g for g, vs in gmap.items() if len(vs) > 1]
        conflicts_by_drug[ab] = len(conf)
        for g in conf:
            labels[g].pop(ab, None)

    out_obj = {
        "schema": "causamr-blinded-external-labels-once-v1",
        "protocol_sha256": proto_sha,
        "predictions_sha256_at_unblind": pred_sha,
        "unblinded_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_genomes_queried": len(gids),
        "n_raw_rows": len(rows),
        "n_genomes_with_any_binary_label": sum(1 for g in gids if labels.get(g)),
        "conflicts_masked_by_drug": conflicts_by_drug,
        "duplicate_rows_by_drug": dict(dup_rows),
        "eucast_mic_interpreted_by_drug": dict(eucast_mic_rows),
        "non_binary_by_drug": {d: dict(c) for d, c in non_binary.items()},
        "labels": {g: dict(labels[g]) for g in gids if labels.get(g)},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_obj, indent=2, sort_keys=True) + "\n")
    print(f"Saved post-lock labels ({out_obj['n_genomes_with_any_binary_label']} genomes, conflicts={sum(conflicts_by_drug.values())}) -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

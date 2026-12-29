#!/usr/bin/env python3
"""Round 6 Track 2 (R5c.10): Merge allele-exact 2026 WHO v3.0 clinical calls (from raw CRyPTIC
VCFs via source-cache.sqlite + TB-Profiler who_v3 mutations.json + rules.yml + genome.fasta/gff)
into eval_archive/tb_cryptic_eval.json.gz with exact 38,422-isolate alignment verification.

Encoding matches official WHO v2 (`obs[d]["who"]`):
  1  = Resistant (WHO Group 1 or Group 2, after rules.yml epistasis/compensatory/lineage rules)
  0  = Susceptible (no Group 1/2/3 hits)
 -1  = Abstain (Group 3 Uncertain significance, NOT scored as 0!)
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

BASE = Path("/home/leechuck/Public/software/project-nelly/ismb2027")
TB_EVAL_PATH = BASE / "eval_archive/tb_cryptic_eval.json.gz"
SIDS_PATH = BASE / "results/tb_cryptic_sids_38422.json.gz"
CALLS_PATH = BASE / "results/tb_whov3_exact_calls.json.gz"
AUDIT_PATH = BASE / "results/r6_tb_whov3_exact_audit.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    tb = json.load(gzip.open(TB_EVAL_PATH, "rt"))
    sids_data = json.load(gzip.open(SIDS_PATH, "rt"))
    calls_data = json.load(gzip.open(CALLS_PATH, "rt"))
    audit = json.loads(AUDIT_PATH.read_text())

    sids = sids_data["sids_sorted"]
    assert len(sids) == tb["n_samples"] == 38422
    calls = calls_data["calls"]
    assert len(calls) == 38422, f"Expected 38,422 isolates in WHO v3 exact calls, got {len(calls)}"

    # Verify exact 38,422 index alignment against group_of_idx and fold_of_idx!
    for i, sid in enumerate(sids):
        assert str(sids_data["group_of"][sid]) == str(tb["group_of_idx"][i])
        assert int(sids_data["fold_of"][sid]) == int(tb["fold_of_idx"][i])
        assert sid in calls, f"Missing sid {sid} in who_v3_exact_calls"

    code_3state = {"R": 1, "S": 0, "U": -1}
    code_100pct = {"R": 1, "S": 0, "U": 0}
    graded_15 = list(tb["drugs_cm15"])
    for d in graded_15:
        ob = tb["obs"][d]
        arr_100 = []
        arr_3st = []
        for si in ob["idx"]:
            sid = sids[si]
            c = calls[sid][d]
            arr_100.append(code_100pct[c])
            arr_3st.append(code_3state[c])
        ob["who_v3_exact"] = arr_100
        ob["who_v3_exact_3state"] = arr_3st
        n_r = sum(1 for v in arr_3st if v == 1)
        n_s = sum(1 for v in arr_3st if v == 0)
        n_u = sum(1 for v in arr_3st if v == -1)
        print(f"  {d:4s}: n={len(arr_3st):5d}  R={n_r:5d}  S={n_s:5d}  U(Grp3)={n_u:5d}  100%-R={n_r/len(arr_3st)*100:5.1f}%")

    # Also embed exact WHO v3.0 calls for all 52 held-out Rv0678+mmpL5/S5 double mutants!
    e52 = tb["epistasis_all_52"]
    e52["who_v3_exact_raw_bdq"] = {}
    e52["who_v3_exact_raw_cfz"] = {}
    for s in e52["sids_all_52"]:
        if s in e52["y_bdq"]:
            e52["who_v3_exact_raw_bdq"][s] = calls[s]["BDQ"]
        if s in e52["y_cfz"]:
            e52["who_v3_exact_raw_cfz"][s] = calls[s]["CFZ"]

    tb["who_v3_exact_provenance"] = {
        "schema": "causamr-tb-whov3-exact-vcf-v1",
        "contemporaneous_comparator": True,
        "allele_exact_hgvs": True,
        "rules_yml_applied": ["mmpR5_rule", "eis_rule", "katG_ahpC_compensatory_rule", "bovis_bcg_pza_rule", "canettii_pza_rule"],
        "group3_uncertain_abstention": True,
        "rule_counts": audit["rule_counts"],
        "calls_file_sha256": sha256_file(CALLS_PATH),
        "audit_file_sha256": sha256_file(AUDIT_PATH),
        "source": "TB-Profiler v7.0.1 who_v3 (mutations.json + rules.yml + genome.fasta + genome.gff) evaluated directly on raw CRyPTIC VCF records from source-cache.sqlite",
        "overlap_note": "WHO 3rd edition draws on >71,000 paired isolates including CRyPTIC; exact isolate-level overlap is unquantified in the public catalogue.",
    }

    with gzip.open(TB_EVAL_PATH, "wt", encoding="utf-8") as f:
        json.dump(tb, f, sort_keys=True)
    print(f"Updated {TB_EVAL_PATH} with lossless allele-exact 2026 WHO v3.0 calls!")
    print("Epistasis 52 BDQ WHO v3 exact calls:", {c: sum(1 for v in e52["who_v3_exact_raw_bdq"].values() if v == c) for c in ("R", "S", "U")})
    print("Epistasis 52 CFZ WHO v3 exact calls:", {c: sum(1 for v in e52["who_v3_exact_raw_cfz"].values() if v == c) for c in ("R", "S", "U")})


if __name__ == "__main__":
    main()

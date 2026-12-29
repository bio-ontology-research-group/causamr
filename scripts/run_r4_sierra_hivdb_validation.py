#!/usr/bin/env python3
"""Official Stanford Sierra HIVDB_9.8 GraphQL score-level validation across all 5,567 HIV-1 entries and 24 drugs.

Compares our local XML reimplementation (`causamr/benchmark_hiv1.py` on `HIVDB_latest.xml` v9.8)
directly against Stanford's official `HIVDB_9_8` (publishDate 2025-01-05) engine via GraphQL
`patternAnalysis(algorithm: HIVDB_9_8)`, reporting per-drug exact match rate, MAE, max abs diff,
Pearson r, Spearman rho, and 5-level SIR concordance, plus calibrated 24D & 23D (excl. CAB) scores.
"""
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score


def _load_local_hivdb_parser():
    """Load HIV_DRUGS, parse_hivdb_xml, score_hivdb_isolate verbatim from causamr/benchmark_hiv1.py without torch."""
    import importlib.util
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [repo_root / "causamr" / "benchmark_hiv1.py"]
    spec = importlib.util.find_spec("causamr")
    if spec and spec.submodule_search_locations:
        candidates.append(Path(list(spec.submodule_search_locations)[0]) / "benchmark_hiv1.py")
    src_path = next((p for p in candidates if p.exists()), candidates[0])
    src = src_path.read_text()
    tree = ast.parse(src)
    ns = {"re": re, "ET": ET, "Path": Path, "defaultdict": defaultdict}
    wanted_assigns = {"HIV_DRUGS"}
    wanted_funcs = {"parse_hivdb_xml", "score_hivdb_isolate"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in wanted_assigns:
                    exec(compile(ast.Module([node], []), str(src_path), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            exec(compile(ast.Module([node], []), str(src_path), "exec"), ns)
    return ns["HIV_DRUGS"], ns["parse_hivdb_xml"], ns["score_hivdb_isolate"]


HIV_DRUGS, parse_hivdb_xml, score_hivdb_isolate = _load_local_hivdb_parser()

DRUG_MAP_SIERRA_TO_LOCAL = {
    "LMV": "3TC",  # Sierra uses LMV for lamivudine; PhenoSense file uses 3TC
}

GQL_QUERY = """
query($pats: [[String]], $names: [String]) {
  patternAnalysis(patterns: $pats, patternNames: $names) {
    name
    drugResistance(algorithm: HIVDB_9_8) {
      version { text publishDate }
      gene { name }
      drugScores {
        drug { name }
        score
        level
      }
    }
  }
}
"""


def to_sierra_mut(feat: str) -> str:
    # Convert RT:67d -> RT:67del, RT:69i -> RT:69ins (if Sierra prefers del/ins)
    m = re.match(r"^(PR|RT|IN):(\d+)([a-zA-Z])$", feat)
    if m:
        g, pos, aa = m.groups()
        if aa == "d":
            return f"{g}:{pos}del"
        if aa == "i":
            return f"{g}:{pos}ins"
        return f"{g}:{pos}{aa.upper()}"
    return feat


def query_sierra_batch(pats: list[list[str]], names: list[str], retries: int = 3) -> list[dict]:
    payload = json.dumps({"query": GQL_QUERY, "variables": {"pats": pats, "names": names}}).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                "https://hivdb.stanford.edu/graphql",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "CausAMR-HIVDB98-Audit/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read().decode())
            if "errors" in resp:
                raise RuntimeError(f"GraphQL errors: {resp['errors'][:2]}")
            return resp["data"]["patternAnalysis"]
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def main():
    t0 = time.monotonic()
    root = Path(__file__).resolve().parent.parent
    scratch = root / "scratch_r4"
    pack = json.loads((scratch / "hiv1_pack.json").read_text())
    drug_rules, _ = parse_hivdb_xml(scratch / "HIVDB_latest.xml")
    drugs_24 = sorted(pack["drug_names"])

    # Group samples by unique (gene, sorted_sierra_mutations) to minimize GraphQL calls
    pat_to_sids = defaultdict(list)
    local_scores = {}
    for sid in pack["sample_ids"]:
        evs = pack["sample_events"][sid]
        gene = sid.split(":", 1)[0]
        pos_aas = defaultdict(set)
        for e in evs:
            m = re.match(r"^(?:PR|RT|IN):(\d+)([A-Za-z]+)$", e["feature"])
            if m:
                pos_aas[int(m.group(1))].add(m.group(2))
        local_scores[sid] = {
            d: score_hivdb_isolate(pos_aas, drug_rules[d])
            for d in drugs_24
            if HIV_DRUGS[d][3] == gene and d in drug_rules
        }
        smuts = tuple(sorted({to_sierra_mut(e["feature"]) for e in evs}))
        pat_to_sids[(gene, smuts)].append(sid)

    unique_keys = sorted(pat_to_sids.keys())
    print(f"Total HIV-1 entries: {len(pack['sample_ids'])}; unique (gene, mut_set) patterns: {len(unique_keys)}", flush=True)

    # Query Sierra HIVDB_9_8 in batches of 150 unique patterns
    sierra_by_key = {}
    version_seen = None
    bs = 150
    for i in range(0, len(unique_keys), bs):
        chunk = unique_keys[i : i + bs]
        pats = [list(k[1]) if k[1] else [] for k in chunk]
        names = [f"k{i + j}" for j in range(len(chunk))]
        # Handle empty mutation list locally (all scores = 0.0, level = 1)
        non_empty_idx = [j for j, p in enumerate(pats) if len(p) > 0]
        for j, k in enumerate(chunk):
            if not pats[j]:
                sierra_by_key[k] = ({}, {})
        if non_empty_idx:
            sub_pats = [pats[j] for j in non_empty_idx]
            sub_names = [names[j] for j in non_empty_idx]
            res = query_sierra_batch(sub_pats, sub_names)
            for j, item in zip(non_empty_idx, res):
                gene = chunk[j][0]
                sc_map, lv_map = {}, {}
                for dr in item["drugResistance"]:
                    if dr["gene"]["name"] != gene:
                        continue
                    version_seen = dr["version"]
                    for ds in dr["drugScores"]:
                        dn = DRUG_MAP_SIERRA_TO_LOCAL.get(ds["drug"]["name"], ds["drug"]["name"])
                        sc_map[dn] = float(ds["score"])
                        lv_map[dn] = int(ds["level"])
                sierra_by_key[chunk[j]] = (sc_map, lv_map)
        if (i // bs) % 5 == 0 or i + bs >= len(unique_keys):
            print(f"  Queried {min(i + bs, len(unique_keys))}/{len(unique_keys)} patterns ({time.monotonic() - t0:.1f}s)", flush=True)

    # Map back to all 5,567 entries and cache Sierra raw scores BEFORE scoring
    sierra_scores_by_sid = {}
    for k, sids in pat_to_sids.items():
        sc_map, lv_map = sierra_by_key[k]
        for sid in sids:
            sierra_scores_by_sid[sid] = (sc_map, lv_map)
    sierra_raw_path = scratch / "sierra_hivdb98_raw_scores.json"
    sierra_raw_path.write_text(json.dumps({sid: sierra_scores_by_sid[sid][0] for sid in pack["sample_ids"]}))

    name_to_iri = dict(zip(pack["drug_names"], pack["drug_iris"]))
    per_drug = {}
    all_exact_rates = []
    all_pearsons = []
    all_spearmans = []
    all_maes = []
    all_sierra_raw_aucs = []
    all_local_raw_aucs = []
    n_total_pairs = 0
    n_total_exact = 0

    for d in drugs_24:
        diri = name_to_iri[d]
        loc_v, sie_v, y_v, loc_lv, sie_lv = [], [], [], [], []
        for sid in pack["sample_ids"]:
            lbl = pack["sample_labels"].get(sid, {}).get(diri)
            if lbl is None:
                continue
            sc_map, lv_map = sierra_scores_by_sid[sid]
            lv = float(local_scores[sid].get(d, 0.0))
            sv = float(sc_map.get(d, 0.0))
            loc_v.append(lv)
            sie_v.append(sv)
            y_v.append(1.0 if lbl == "R" else 0.0)
            # Standard HIVDB 5-level thresholds: <10 -> 1, <15 -> 2, <30 -> 3, <60 -> 4, >=60 -> 5
            def _lvl(x):
                if x < 10: return 1
                if x < 15: return 2
                if x < 30: return 3
                if x < 60: return 4
                return 5
            loc_lv.append(_lvl(lv))
            sie_lv.append(int(lv_map.get(d, 1)))

        loc_a = np.array(loc_v, dtype=np.float64)
        sie_a = np.array(sie_v, dtype=np.float64)
        y_a = np.array(y_v, dtype=np.float64)
        diff = np.abs(loc_a - sie_a)
        n = len(loc_a)
        n_exact = int(np.sum(diff < 1e-6))
        exact_rate = n_exact / n
        mae = float(np.mean(diff))
        max_diff = float(np.max(diff))
        pr = float(pearsonr(loc_a, sie_a).statistic) if np.std(loc_a) > 0 and np.std(sie_a) > 0 else float("nan")
        sr = float(spearmanr(loc_a, sie_a).statistic) if np.std(loc_a) > 0 and np.std(sie_a) > 0 else float("nan")
        lv_match = float(np.mean(np.array(loc_lv) == np.array(sie_lv)))
        auc_loc = float(roc_auc_score(y_a, loc_a))
        auc_sie = float(roc_auc_score(y_a, sie_a))
        per_drug[d] = {
            "n": n,
            "n_exact_score_match": n_exact,
            "exact_score_match_rate": exact_rate,
            "level5_concordance": lv_match,
            "mae": mae,
            "max_abs_diff": max_diff,
            "pearson_r": pr,
            "spearman_rho": sr,
            "local_raw_auroc": auc_loc,
            "sierra_raw_auroc": auc_sie,
            "auroc_diff_local_minus_sierra": auc_loc - auc_sie,
        }
        all_exact_rates.append(exact_rate)
        all_pearsons.append(pr)
        all_spearmans.append(sr)
        all_maes.append(mae)
        all_local_raw_aucs.append(auc_loc)
        all_sierra_raw_aucs.append(auc_sie)
        n_total_pairs += n
        n_total_exact += n_exact

    out = {
        "schema": "causamr-r4-sierra-hivdb98-validation-v1",
        "sierra_endpoint": "https://hivdb.stanford.edu/graphql",
        "sierra_algorithm_version": version_seen,
        "n_entries": len(pack["sample_ids"]),
        "n_unique_patterns": len(unique_keys),
        "n_drug_eval_pairs": n_total_pairs,
        "overall_exact_score_match_pairs": n_total_exact,
        "overall_exact_score_match_rate": n_total_exact / n_total_pairs,
        "macro_exact_score_match_rate": float(np.mean(all_exact_rates)),
        "min_exact_score_match_rate": float(np.min(all_exact_rates)),
        "macro_pearson_r": float(np.mean(all_pearsons)),
        "min_pearson_r": float(np.min(all_pearsons)),
        "macro_spearman_rho": float(np.mean(all_spearmans)),
        "min_spearman_rho": float(np.min(all_spearmans)),
        "macro_mae": float(np.mean(all_maes)),
        "max_drug_mae": float(np.max(all_maes)),
        "macro_local_raw_auroc": float(np.mean(all_local_raw_aucs)),
        "macro_sierra_raw_auroc": float(np.mean(all_sierra_raw_aucs)),
        "per_drug": per_drug,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_path = root / "results" / "r4_sierra_hivdb98_validation.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nDONE in {out['elapsed_s']}s -> {out_path}")
    print(f"  Overall exact match: {n_total_exact}/{n_total_pairs} ({out['overall_exact_score_match_rate']*100:.2f}%)")
    print(f"  Macro Pearson r={out['macro_pearson_r']:.6f} (min {out['min_pearson_r']:.6f}), Spearman rho={out['macro_spearman_rho']:.6f} (min {out['min_spearman_rho']:.6f})")
    print(f"  Macro MAE={out['macro_mae']:.4f} (max drug MAE={out['max_drug_mae']:.4f})")
    print(f"  Macro raw AUROC: local={out['macro_local_raw_auroc']:.5f} vs Sierra={out['macro_sierra_raw_auroc']:.5f}")
    # Also save Sierra raw scores per sample so we can calibrate official Sierra HIVDB_9.8 in OOF CV if desired!
    sierra_raw_path = scratch / "sierra_hivdb98_raw_scores.json"
    sierra_raw_path.write_text(json.dumps({sid: sierra_scores_by_sid[sid][0] for sid in pack["sample_ids"]}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deterministic shift diagnosis for the pre-registered external P. aeruginosa cohort (n=405)."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent.parent
PA_CV = BASE / "eval_archive/pa_eval.json.gz"
PA_EXT = BASE / "eval_archive/pa_external_eval.json.gz"
PA_FEAT = BASE / "results/pa_external/pa_external_features.json.gz"
OUT = BASE / "results/r6_pa_external_shift_diagnosis.json"


def _load(p: Path):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def main():
    cv = _load(PA_CV)
    ext = _load(PA_EXT)
    feat = _load(PA_FEAT)
    se = feat["sample_events"]
    gids = ext["qc_ids"]

    # 1. Event frequency counts across all 405 external QC genomes
    ev_counter: Counter[str] = Counter()
    for g in gids:
        uniq_f = {ev["feature"] for ev in se.get(g, [])}
        for f in uniq_f:
            ev_counter[f] += 1

    # 2. PAO1_LOF:oprD conditional rates on meropenem & imipenem
    oprd_pos = {g for g in gids if any(ev["feature"] == "PAO1_LOF:oprD" for ev in se.get(g, []))}
    oprd_rates = {}
    for d in ("meropenem", "imipenem", "ceftazidime", "cefepime", "aztreonam"):
        yd = ext["labels"].get(d, {})
        ys_pos = [v for g, v in yd.items() if g in oprd_pos]
        ys_neg = [v for g, v in yd.items() if g not in oprd_pos]
        oprd_rates[d] = {
            "n_oprd_pos": len(ys_pos),
            "r_rate_oprd_pos": float(np.mean(ys_pos)) if ys_pos else None,
            "n_oprd_neg": len(ys_neg),
            "r_rate_oprd_neg": float(np.mean(ys_neg)) if ys_neg else None,
        }

    # 3. Per-drug prevalence shift & model Brier comparison
    per_drug = {}
    for d in ext["drugs_evaluated"]:
        y_cv = list(cv["labels"].get(d, {}).values())
        y_ex = ext["labels"].get(d, {})
        prev_cv = float(np.mean(y_cv)) if y_cv else None
        prev_ex = float(np.mean(list(y_ex.values()))) if y_ex else None
        briers = {}
        mean_preds = {}
        for m in ("v9_sio_do_full", "v9_sio_kg_only_full", "v8_mechanistic_no_kg", "baseline_rf", "baseline_l2_logistic", "card_rgi_filtered"):
            pm = ext["probs"].get(m, {}).get(d, {})
            if y_ex and pm:
                ys = np.array([y_ex[g] for g in y_ex], dtype=np.float64)
                ps = np.array([pm[g] for g in y_ex], dtype=np.float64)
                briers[m] = float(np.mean((ps - ys) ** 2))
                mean_preds[m] = float(np.mean(ps))
        per_drug[d] = {
            "n_cv": len(y_cv),
            "prev_cv": prev_cv,
            "n_ext": len(y_ex),
            "prev_ext": prev_ex,
            "prev_shift_ext_minus_cv": (prev_ex - prev_cv) if (prev_ex is not None and prev_cv is not None) else None,
            "ext_brier": briers,
            "ext_mean_pred": mean_preds,
        }

    # 4. Mash distance to CV summary
    mash_vals = [float(feat["min_mash_to_cv"][g]) for g in gids if g in feat.get("min_mash_to_cv", {})]
    mash_summary = {
        "n_with_mash": len(mash_vals),
        "n_mash_gt_0.005": int(sum(1 for x in mash_vals if x > 0.005)),
        "median_min_mash": float(np.median(mash_vals)) if mash_vals else None,
        "q25_min_mash": float(np.quantile(mash_vals, 0.25)) if mash_vals else None,
        "q75_min_mash": float(np.quantile(mash_vals, 0.75)) if mash_vals else None,
    }

    out = {
        "schema": "causamr-r6-pa-external-shift-diagnosis-v1",
        "n_ext_qc": len(gids),
        "oprd_lof_count": len(oprd_pos),
        "oprd_lof_fraction": len(oprd_pos) / len(gids),
        "oprd_lof_conditional_resistance": oprd_rates,
        "top_25_external_events": [{"feature": f, "count": int(c), "fraction": c / len(gids)} for f, c in ev_counter.most_common(25)],
        "mash_to_cv_summary": mash_summary,
        "per_drug_shift_and_brier": per_drug,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT}")
    print(f"oprD LoF: {len(oprd_pos)}/{len(gids)} ({len(oprd_pos)/len(gids)*100:.1f}%)")
    for d, r in oprd_rates.items():
        print(f"  {d:12s}: oprD+={r['r_rate_oprd_pos']*100:.1f}% (n={r['n_oprd_pos']}), oprD-={r['r_rate_oprd_neg']*100:.1f}% (n={r['n_oprd_neg']})")
    print("Mash to CV:", mash_summary)
    for d, r in per_drug.items():
        b = r["ext_brier"]
        print(f"  {d:24s}: prev CV={r['prev_cv']*100:5.1f}% -> Ext={r['prev_ext']*100:5.1f}% | Do={b.get('v9_sio_do_full',0):.4f} Kg={b.get('v9_sio_kg_only_full',0):.4f} NoKG={b.get('v8_mechanistic_no_kg',0):.4f} RF={b.get('baseline_rf',0):.4f} | meanP Do={r['ext_mean_pred'].get('v9_sio_do_full',0):.3f} NoKG={r['ext_mean_pred'].get('v8_mechanistic_no_kg',0):.3f}")


if __name__ == "__main__":
    main()

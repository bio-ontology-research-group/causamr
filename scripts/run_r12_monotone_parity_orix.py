#!/usr/bin/env python3
"""Verify PyTorch float64 vs pure-NumPy float64 bundle export & inference parity specifically
on a trained CausAMR-Monotone (`monotone_circuit_readout=True`) model across ALL 582 Saudi
clinical isolates and ALL 1,312 five-study external S. aureus isolates (R12.18).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from causamr.benchmark_v9_sio_do import SA_TAXON, forward_batch, set_seed
from causamr.evaluate_saudi_v8_v9_locked import extract_saudi_events
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples
from causamr.numpy_fp64 import (
    export_checkpoint_to_numpy_bundle,
    load_numpy_bundle,
    predict_isolate_numpy_fp64,
)


def _load_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "eval_archive")
    ap.add_argument("--sa-kg", type=Path, default=REPO_ROOT / "data/kg_sa_audited.json.gz")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kg, kg_sha = load_mechanistic_kg(args.sa_kg)
    pack = _load_json(args.data_dir / "sa_public_ext14_pack.json.gz")
    sau_arch = _load_json(args.eval_dir / "sa_saudi_eval.json.gz")
    bl_arch = _load_json(args.eval_dir / "sa_blinded_external_eval.json.gz")
    subtypes_map = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg["nodes"] if n["kind"] == "feature"}
    sau_raw = _load_json(args.data_dir / "sa_saudi_features.json.gz")
    bl_raw = _load_json(args.data_dir / "sa_blinded_5study_features.json.gz")

    drug_iris = list(pack["drugs"])
    drug_names = list(pack["drug_names"])
    prior = compile_kg_prior(kg, drug_iris, mode="mechanistic_full", taxon=SA_TAXON, use_do_circuit=True)

    tr_ids = sorted(pack["sample_events"].keys())
    tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in tr_ids]
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}

    set_seed(0)
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35,
        monotone_circuit_readout=True,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=3e-4)
    rng = random.Random(0)
    for _ep in range(15):
        model.train()
        order = list(range(len(tr_s)))
        rng.shuffle(order)
        for st in range(0, len(tr_s), 64):
            b = batch_to_device(encode_samples([tr_s[i] for i in order[st:st + 64]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            mask = b["ymask"] > 0
            loss = F.binary_cross_entropy_with_logits(logits[mask], b["y"][mask])
            loss.backward()
            opt.step()

    model_cpu_f64 = model.cpu().double().eval()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ckpt_p = tdp / "monotone_seed0.pt"
        torch.save({
            "mode": "mechanistic_full",
            "taxon": SA_TAXON,
            "width": 64,
            "num_heads": 4,
            "drug_iris": drug_iris,
            "drug_names": drug_names,
            "raw_vocab": raw_vocab,
            "use_do_circuit": True,
            "monotone_circuit_readout": True,
            "state_dict": {k: v.detach().cpu() for k, v in model_cpu_f64.state_dict().items()},
        }, ckpt_p)
        bundle_dir = tdp / "bundle"
        export_checkpoint_to_numpy_bundle(ckpt_p, args.sa_kg, bundle_dir, drug_names=drug_names)
        manifest, weights = load_numpy_bundle(bundle_dir)

        results = {
            "schema": "causamr-monotone-fp64-parity-v1",
            "monotone_circuit_readout": True,
            "kg_sha256": kg_sha,
            "bundle_sha256": manifest["bundle_sha256"],
            "cohorts": {},
        }
        for cname, ids, raw_map in [
            ("saudi_582", list(sau_arch["eval_ids"]), sau_raw),
            ("external_5study_1312", list(bl_arch["qc_ids"]), bl_raw),
        ]:
            samps = [{"events": extract_saudi_events(raw_map[g], subtypes_map)} for g in ids]
            b = encode_samples(samps, prior, raw_vocab)
            with torch.no_grad():
                pt_logits = forward_batch(model_cpu_f64, b).numpy()
                pt_probs = 1.0 / (1.0 + np.exp(-pt_logits))
            np_logits = np.zeros_like(pt_logits)
            np_probs = np.zeros_like(pt_probs)
            for i, s in enumerate(samps):
                out = predict_isolate_numpy_fp64(s["events"], manifest, weights)
                np_probs[i] = np.array(out["probabilities_raw"], dtype=np.float64)
                np_logits[i] = np.array([out["drugs"][dn]["logit"] for dn in drug_names], dtype=np.float64)
            max_logit_diff = float(np.max(np.abs(pt_logits - np_logits)))
            max_prob_diff = float(np.max(np.abs(pt_probs - np_probs)))
            results["cohorts"][cname] = {
                "n_isolates": len(ids),
                "n_drugs": len(drug_iris),
                "n_predictions": int(len(ids) * len(drug_iris)),
                "max_abs_logit_diff": max_logit_diff,
                "max_abs_prob_diff": max_prob_diff,
            }
            print(f"[Monotone-FP64-Parity] {cname:22s} n={len(ids)} max_logit_diff={max_logit_diff:.3e} max_prob_diff={max_prob_diff:.3e}", flush=True)

        w_skip = np.log1p(np.exp(weights["do_skip_weight"]))
        w_ch = np.log1p(np.exp(weights["do_channel_weights"]))
        assert np.all(w_skip > 0.0) and np.all(w_ch > 0.0)
        results["min_softplus_circuit_weight"] = float(min(np.min(w_skip), np.min(w_ch)))
        results["all_circuit_weights_strictly_positive"] = True

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved Monotone FP64 parity audit -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

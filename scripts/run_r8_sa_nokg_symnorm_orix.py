#!/usr/bin/env python3
"""Round 8 (R8.1): Symbol-normalized and dropout-matched Null KG controls on S. aureus.

Eliminates the accession-keyed OOV lookup and `raw_dropout=0.35` asymmetry between
`v8_mechanistic_no_kg` and the KG/circuit/Shuffled arms:
  - `v8_no_kg_symnorm_cal`: Null KG (`use_kg=False`, `raw_dropout=0.35`) with symbol-normalized
    event keys (`<ns>:<acc>|<sym>` -> `SYM:<sym>`), identical to `_fallback_feature_key`.
  - `v8_no_kg_symnorm_nodrop_cal`: Same symbol-normalized Null KG with `raw_dropout=0.0`,
    matching the zero `raw_dropout` on KG/circuit/Shuffled channels.

Trains strictly on frozen public-1,750 splits (5-fold lineage-blocked inner CV for LR/epoch,
public OOF temperature scaling, 3 seeds [0, 1, 2], ZERO external genomes/labels) and scores
Public (n=2,574), Saudi PRJEB59751 (n=582), and 5-study external BV-BRC (n=1,312) in CPU float64,
plus computes exact empirical accession-OOV rates across all three cohorts.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CK = Path(os.environ.get("CAUSAMR_CK_DIR", "/mnt/data/u/hohndor/project-nelly/cross-kingdom"))
V6 = Path(os.environ.get("CAUSAMR_V6_DIR", "/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6"))
sys.path.insert(0, str(CK / "code"))
sys.path.append(str(V6 / "code"))
sys.path.append(str(V6 / "saudi-external/scripts"))

from causamr.benchmark_v9_sio_do import (
    SA_TAXON,
    fit_temperature,
    forward_batch,
    predict_fp64,
    set_seed,
)
from causamr.evaluate_saudi_v8_v9_locked import extract_saudi_events
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples


def norm_sa_symbol(feat: str) -> str:
    """Strip accession prefix (`<ns>:<acc>|<sym>` -> `SYM:<sym>`) matching `_fallback_feature_key`."""
    sym = feat.split("|", 1)[1] if "|" in feat else feat
    return f"SYM:{sym}"


def normalize_events(evs: list[dict]) -> list[dict]:
    best: dict[str, tuple[float, dict]] = {}
    for ev in evs:
        nf = norm_sa_symbol(str(ev["feature"]))
        score = float(ev.get("identity", 100.0)) * float(ev.get("coverage", 100.0))
        if nf not in best or score > best[nf][0]:
            ne = dict(ev)
            ne["feature"] = nf
            best[nf] = (score, ne)
    return [best[k][1] for k in sorted(best)]


def extract_pub_heldout_events(rec: dict) -> list[dict]:
    seen_f: dict[str, tuple[float, dict]] = {}
    for o in rec.get("observations", []):
        if o.get("status", "accepted") != "accepted":
            continue
        feat = o.get("feature_id") or o.get("feature")
        if not feat:
            continue
        raw_d = o.get("raw") or {}
        st = raw_d.get("Subtype") or o.get("subtype") or raw_d.get("Type") or "UNKNOWN"
        ident, cov = float(o.get("identity_pct", 100.0)), float(o.get("coverage_pct", 100.0))
        method = str(raw_d.get("Method") or "EXACTX")
        if feat not in seen_f or ident * cov > seen_f[feat][0]:
            seen_f[feat] = (ident * cov, {"feature": feat, "subtype": str(st), "identity": ident, "coverage": cov, "method": method})
    return [seen_f[f][1] for f in sorted(seen_f)]


def _train_sa_nokg_one(
    prior: dict,
    sample_events: dict,
    train_ids: list[str],
    train_labels: dict,
    val_ids: list[str],
    val_labels: dict,
    drug_iris: list[str],
    lr: float,
    epochs: int,
    seed: int,
    device,
    raw_dropout: float,
    select_best: bool = True,
):
    set_seed(seed)
    feats = sorted({e["feature"] for s in train_ids for e in sample_events[s]})
    raw_vocab = {f: i + 1 for i, f in enumerate(feats)}
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=raw_dropout
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_all = [{"events": sample_events[s], "labels": train_labels.get(s, {})} for s in train_ids]
    va_b = (
        batch_to_device(
            encode_samples([{"events": sample_events[s], "labels": val_labels.get(s, {})} for s in val_ids], prior, raw_vocab),
            device,
        )
        if val_ids
        else None
    )
    rng = random.Random(seed)
    best_b, best_ep, best_vl, best_st = float("inf"), epochs, None, None

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_ids)))
        rng.shuffle(order)
        for st in range(0, len(train_ids), 128):
            b = batch_to_device(encode_samples([tr_all[i] for i in order[st : st + 128]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            losses = [
                F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                for d in range(b["y"].shape[1])
                if b["ymask"][:, d].any()
            ]
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()
        if va_b is not None and select_best:
            model.eval()
            with torch.no_grad():
                vl = forward_batch(model, va_b)
                vp = torch.sigmoid(vl).cpu().numpy()
            y, ym = va_b["y"].cpu().numpy(), va_b["ymask"].cpu().numpy()
            mb = float(
                np.mean(
                    [
                        float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2))
                        for d in range(len(drug_iris))
                        if ym[:, d].sum() > 0
                    ]
                )
            )
            if mb < best_b - 1e-6:
                best_b, best_ep = mb, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_vl = vl.detach().cpu().numpy()
    final_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {
        "raw_vocab": raw_vocab,
        "best_epoch": best_ep,
        "best_brier": best_b,
        "val_logits": best_vl,
        "state_dict": best_st if (best_st is not None and select_best) else final_st,
    }


def _score_cohort(ckpts: list[dict], prior: dict, temps: dict, drug_names: list[str], ids: list[str], evs_by_id: dict):
    samples = [{"events": evs_by_id[g]} for g in ids]
    logits = np.zeros((len(ids), len(drug_names)), dtype=np.float64)
    for ck in ckpts:
        logits += predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples)
    logits /= len(ckpts)
    raw_p, cal_p = {d: {} for d in drug_names}, {d: {} for d in drug_names}
    for di, dn in enumerate(drug_names):
        t_opt = temps[dn]
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits[:, di], -40.0, 40.0)))
        pc = 1.0 / (1.0 + np.exp(-np.clip(logits[:, di] / t_opt, -40.0, 40.0)))
        for i, gid in enumerate(ids):
            raw_p[dn][gid] = float(pr[i])
            cal_p[dn][gid] = float(pc[i])
    for pm in (raw_p, cal_p):
        if "cotrimoxazole" not in pm and "trimethoprim" in pm:
            pm["cotrimoxazole"] = dict(pm["trimethoprim"])
        if "methicillin" not in pm and "oxacillin" in pm:
            pm["methicillin"] = dict(pm["oxacillin"])
    return raw_p, cal_p


def _compute_oov_audit(train_raw_vocab: set[str], train_sym_vocab: set[str], raw_evs_by_id: dict, ids: list[str]) -> dict:
    n_raw_tot = 0
    n_raw_oov = 0
    n_sym_tot = 0
    n_sym_oov = 0
    rescued_syms = Counter()
    still_oov_syms = Counter()
    for g in ids:
        evs = raw_evs_by_id[g]
        for ev in evs:
            f = str(ev["feature"])
            nf = norm_sa_symbol(f)
            n_raw_tot += 1
            in_raw = f in train_raw_vocab
            in_sym = nf in train_sym_vocab
            if not in_raw:
                n_raw_oov += 1
                if in_sym:
                    rescued_syms[nf.split(":", 1)[1]] += 1
                else:
                    still_oov_syms[nf.split(":", 1)[1]] += 1
        for ev in normalize_events(evs):
            n_sym_tot += 1
            if ev["feature"] not in train_sym_vocab:
                n_sym_oov += 1
    return {
        "n_genomes": len(ids),
        "n_raw_events": n_raw_tot,
        "n_raw_oov_events": n_raw_oov,
        "raw_oov_pct": round(100.0 * n_raw_oov / max(n_raw_tot, 1), 2),
        "n_sym_events": n_sym_tot,
        "n_sym_oov_events": n_sym_oov,
        "sym_oov_pct": round(100.0 * n_sym_oov / max(n_sym_tot, 1), 2),
        "top_rescued_symbols": dict(rescued_syms.most_common(15)),
        "top_still_oov_symbols": dict(still_oov_syms.most_common(10)),
    }


def _worker_arm(args_tuple):
    arm_name, raw_dropout, out_dir_str, gpu_idx = args_tuple
    t0 = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device(f"cuda:{gpu_idx % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu")

    pack = json.loads((V6 / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    kg_v8, _ = load_mechanistic_kg(CK / "saureus_v8/mechanistic-kg-v8.json")
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}

    drug_names, drug_iris = pack["drug_names"], pack["drugs"]
    all_labels = pack["all_public_labels"]
    all_ids = sorted(pack["sample_events"].keys())
    sym_train_events = {s: normalize_events(pack["sample_events"][s]) for s in all_ids}

    prior = compile_kg_prior(kg_v8, drug_iris, mode="mechanistic_no_kg", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=False)

    # 1. Frozen 5-fold lineage-blocked public-1,750 CV for (lr, epochs) and OOF temperature scaling
    best_cv, best_lr, best_ep_med, best_oof = float("inf"), 0.005, 25, None
    for lr in (0.002, 0.005, 0.01):
        fbs, eps, oof_m = [], [], {}
        for fn in sorted(pack["folds"].keys()):
            fp = pack["folds"][fn]
            res = _train_sa_nokg_one(
                prior, sym_train_events, fp["dev_ids"], all_labels,
                fp["test_ids_features_only"], all_labels, drug_iris,
                lr=lr, epochs=45, seed=0, device=device, raw_dropout=raw_dropout, select_best=True,
            )
            eps.append(res["best_epoch"])
            fbs.append(res["best_brier"])
            for i, sid in enumerate(fp["test_ids_features_only"]):
                oof_m[sid] = res["val_logits"][i]
        mb = float(np.mean(fbs))
        if mb < best_cv:
            best_cv, best_lr, best_ep_med, best_oof = mb, lr, max(12, int(round(float(np.median(eps))))), oof_m

    temps = {}
    for di, (dn, diri) in enumerate(zip(drug_names, drug_iris)):
        zs, ys = [], []
        for sid in all_ids:
            lbl = all_labels.get(sid, {}).get(diri)
            if sid in best_oof and lbl in ("R", "S"):
                zs.append(float(best_oof[sid][di]))
                ys.append(1.0 if lbl == "R" else 0.0)
        temps[dn] = round(fit_temperature(np.array(zs), np.array(ys)) if len(ys) >= 20 else 1.0, 6)

    # 2. Freeze 3-seed public-1,750 checkpoints (ZERO external genomes or labels!)
    out_dir = Path(out_dir_str)
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpts = []
    for sd in (0, 1, 2):
        res = _train_sa_nokg_one(
            prior, sym_train_events, all_ids, all_labels, [], {}, drug_iris,
            lr=best_lr, epochs=best_ep_med, seed=sd, device=device, raw_dropout=raw_dropout, select_best=False,
        )
        ck = {
            "arm_name": arm_name, "mode": "mechanistic_no_kg", "raw_dropout": raw_dropout,
            "symbol_normalized": True, "seed": sd, "lr": best_lr, "epochs": best_ep_med,
            "drug_names": drug_names, "drug_iris": drug_iris, "raw_vocab": res["raw_vocab"],
            "state_dict": res["state_dict"], "calibration_temperatures": temps,
        }
        torch.save(ck, arm_dir / f"seed-{sd}.pt")
        ckpts.append(ck)

    # 3. Score Public held-out (2,574 QC), Saudi PRJEB59751 (582), and 5-study External (1,312) in CPU FP64
    pub_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
    sau_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_saudi_eval.json.gz", "rt").read())
    bl_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz", "rt").read())

    pub_ids = list(pub_arch["qc_ids"])
    sau_ids = list(sau_arch["eval_ids"])
    bl_ids = list(bl_arch["qc_ids"])

    pub_raw = json.loads((V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json").read_text())
    sau_raw = json.loads((V6 / "saudi-external/features/saudi_amrfinder_features.json").read_text())
    bl_raw = json.loads((CK / "ismb2027/audit/blinded_external/packed/blinded_amrfinder_features.json").read_text())

    pub_evs_raw = {g: extract_pub_heldout_events(pub_raw[g]) for g in pub_ids}
    sau_evs_raw = {g: extract_saudi_events(sau_raw[g], subtypes_v9) for g in sau_ids}
    bl_evs_raw = {g: extract_saudi_events(bl_raw[g], subtypes_v9) for g in bl_ids}

    pub_evs_sym = {g: normalize_events(pub_evs_raw[g]) for g in pub_ids}
    sau_evs_sym = {g: normalize_events(sau_evs_raw[g]) for g in sau_ids}
    bl_evs_sym = {g: normalize_events(bl_evs_raw[g]) for g in bl_ids}

    _, pub_cal = _score_cohort(ckpts, prior, temps, drug_names, pub_ids, pub_evs_sym)
    _, sau_cal = _score_cohort(ckpts, prior, temps, drug_names, sau_ids, sau_evs_sym)
    _, bl_cal = _score_cohort(ckpts, prior, temps, drug_names, bl_ids, bl_evs_sym)

    oov_audit = None
    if gpu_idx == 0:
        train_raw_vocab = {str(e["feature"]) for s in all_ids for e in pack["sample_events"][s]}
        train_sym_vocab = {norm_sa_symbol(f) for f in train_raw_vocab}
        oov_audit = {
            "n_train_raw_vocab": len(train_raw_vocab),
            "n_train_sym_vocab": len(train_sym_vocab),
            "public_heldout": _compute_oov_audit(train_raw_vocab, train_sym_vocab, pub_evs_raw, pub_ids),
            "saudi_prjeb59751": _compute_oov_audit(train_raw_vocab, train_sym_vocab, sau_evs_raw, sau_ids),
            "external_5study": _compute_oov_audit(train_raw_vocab, train_sym_vocab, bl_evs_raw, bl_ids),
        }

    out = {
        "arm_name": arm_name,
        "raw_dropout": raw_dropout,
        "symbol_normalized": True,
        "selected_lr": best_lr,
        "selected_epochs": best_ep_med,
        "best_cv_brier": round(best_cv, 6),
        "temperatures": temps,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "public_cal": pub_cal,
        "saudi_cal": sau_cal,
        "blinded_cal": bl_cal,
        "oov_audit": oov_audit,
    }
    with gzip.open(arm_dir / "preds_all_cohorts.json.gz", "wt", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"[R8.1 SA-NoKG] {arm_name:30s} CV={best_cv:.5f} lr={best_lr} ep={best_ep_med} ({out['elapsed_s']}s)", flush=True)


def _score_from_saved_ckpts(out_dir: Path) -> None:
    """Fast CPU-only FP64 scoring from already-trained seed-{0,1,2}.pt checkpoints."""
    t0 = time.monotonic()
    pack = json.loads((V6 / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    kg_v8, _ = load_mechanistic_kg(CK / "saureus_v8/mechanistic-kg-v8.json")
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    all_ids = sorted(pack["sample_events"].keys())
    drug_names, drug_iris = list(pack["drug_names"]), list(pack["drugs"])
    prior = compile_kg_prior(kg_v8, drug_iris, mode="mechanistic_no_kg", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=False)

    pub_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
    sau_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_saudi_eval.json.gz", "rt").read())
    bl_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz", "rt").read())
    pub_ids = list(pub_arch["qc_ids"])
    sau_ids = list(sau_arch["eval_ids"])
    bl_ids = list(bl_arch["qc_ids"])

    pub_raw = json.loads((V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json").read_text())
    sau_raw = json.loads((V6 / "saudi-external/features/saudi_amrfinder_features.json").read_text())
    bl_raw = json.loads((CK / "ismb2027/audit/blinded_external/packed/blinded_amrfinder_features.json").read_text())

    pub_evs_raw = {g: extract_pub_heldout_events(pub_raw[g]) for g in pub_ids}
    sau_evs_raw = {g: extract_saudi_events(sau_raw[g], subtypes_v9) for g in sau_ids}
    bl_evs_raw = {g: extract_saudi_events(bl_raw[g], subtypes_v9) for g in bl_ids}

    pub_evs_sym = {g: normalize_events(pub_evs_raw[g]) for g in pub_ids}
    sau_evs_sym = {g: normalize_events(sau_evs_raw[g]) for g in sau_ids}
    bl_evs_sym = {g: normalize_events(bl_evs_raw[g]) for g in bl_ids}

    train_raw_vocab = {str(e["feature"]) for s in all_ids for e in pack["sample_events"][s]}
    train_sym_vocab = {norm_sa_symbol(f) for f in train_raw_vocab}
    oov_audit = {
        "n_train_raw_vocab": len(train_raw_vocab),
        "n_train_sym_vocab": len(train_sym_vocab),
        "public_heldout": _compute_oov_audit(train_raw_vocab, train_sym_vocab, pub_evs_raw, pub_ids),
        "saudi_prjeb59751": _compute_oov_audit(train_raw_vocab, train_sym_vocab, sau_evs_raw, sau_ids),
        "external_5study": _compute_oov_audit(train_raw_vocab, train_sym_vocab, bl_evs_raw, bl_ids),
    }

    combined = {"schema": "causamr-r8-sa-nokg-symnorm-v1", "arms": {}, "oov_audit": oov_audit}
    for aname in ("v8_no_kg_symnorm_cal", "v8_no_kg_symnorm_nodrop_cal"):
        arm_dir = out_dir / aname
        ckpts = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        temps = ckpts[0]["calibration_temperatures"]
        _, pub_cal = _score_cohort(ckpts, prior, temps, drug_names, pub_ids, pub_evs_sym)
        _, sau_cal = _score_cohort(ckpts, prior, temps, drug_names, sau_ids, sau_evs_sym)
        _, bl_cal = _score_cohort(ckpts, prior, temps, drug_names, bl_ids, bl_evs_sym)
        combined["arms"][aname] = {
            "arm_name": aname,
            "raw_dropout": ckpts[0]["raw_dropout"],
            "symbol_normalized": True,
            "selected_lr": ckpts[0]["lr"],
            "selected_epochs": ckpts[0]["epochs"],
            "temperatures": temps,
            "public_cal": pub_cal,
            "saudi_cal": sau_cal,
            "blinded_cal": bl_cal,
        }
        print(f"[SCORE-ONLY] {aname}: lr={ckpts[0]['lr']} ep={ckpts[0]['epochs']}", flush=True)

    out_gz = CK / "ismb2027/audit/r8_sa_nokg_symnorm_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(combined, f)
    print(f"SCORE-ONLY COMPLETE in {time.monotonic()-t0:.1f}s -> {out_gz}", flush=True)
    print("OOV AUDIT:", json.dumps(oov_audit, indent=2), flush=True)


def main():
    t0 = time.monotonic()
    out_dir = CK / "ismb2027/audit/r8_sa_nokg_symnorm"
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--score-only" in sys.argv:
        _score_from_saved_ckpts(out_dir)
        return
    jobs = [
        ("v8_no_kg_symnorm_cal", 0.35, str(out_dir), 0),
        ("v8_no_kg_symnorm_nodrop_cal", 0.0, str(out_dir), 1),
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        pool.map(_worker_arm, jobs)

    # Combine into one compact gzip archive for transfer
    combined = {"schema": "causamr-r8-sa-nokg-symnorm-v1", "arms": {}, "oov_audit": None}
    for aname, _, _, _ in jobs:
        d = json.loads(gzip.open(out_dir / aname / "preds_all_cohorts.json.gz", "rt").read())
        if d.get("oov_audit") is not None:
            combined["oov_audit"] = d["oov_audit"]
        combined["arms"][aname] = {k: v for k, v in d.items() if k != "oov_audit"}
    out_gz = CK / "ismb2027/audit/r8_sa_nokg_symnorm_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(combined, f)
    print(f"ALL R8.1 SA SYMBOL-NORMALIZED NULL KG CONTROLS COMPLETE in {time.monotonic()-t0:.1f}s -> {out_gz}", flush=True)
    print("OOV AUDIT:", json.dumps(combined["oov_audit"], indent=2), flush=True)


if __name__ == "__main__":
    main()

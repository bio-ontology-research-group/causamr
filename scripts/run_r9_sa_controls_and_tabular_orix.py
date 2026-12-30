#!/usr/bin/env python3
"""Round 9 (R9.1, R9.2, R9.13): Architecture-matched circuit-free SA controls,
audited SIO--ARO bridge sensitivity, and independent non-KG tabular baselines.

Two clean stages (zero GPU idle time on ORIX):
  --stage cpu :
      1. Runs live ROBOT/ELK/HermiT build (`causamr.build_sio_owl_kb`) and complete
         312-entry proof-ledger & compiler audit (`run_r5_owl_proof_and_compiler_audit`)
         on the R9.2 prose-definition-audited SIO--ARO ontology, writing
         `mechanistic-sa-kg-v9-sio-r9-audited.json` (plus tb/pa audited KGs and
         all ROBOT reports).
      2. Trains independent non-KG tabular baselines strictly on the frozen
         public-1,750 AMRFinderPlus symbol feature matrix (5-fold lineage-blocked
         inner CV for hyperparameters + OOF temperature calibration, ZERO external
         genomes/labels) and scores Public (n=2,574), Saudi PRJEB59751 (n=582),
         and 5-study external BV-BRC (n=1,312):
           - `baseline_lr_sym_cal`  (L2-regularized Logistic Regression)
           - `baseline_rf_sym_cal`  (Random Forest)
           - `baseline_hgb_sym_cal` (HistGradientBoostingClassifier)
  --stage gpu :
      Trains 12 architecture-matched circuit-free (`use_do_circuit=False`) S. aureus
      controls strictly on frozen public-1,750 splits (identical 5-fold inner CV,
      OOF temperature calibration, 3 seeds [0, 1, 2], CPU FP64 scoring on Public,
      Saudi, and 5-study external):
        - `v9_sio_kg_only_shuffled_s{0..4}_cal` (5 permutation seeds, full KG)
        - `v9_sio_kg_only_no_curated_cal` (curated stripped, true SIO--ARO KG)
        - `v9_sio_kg_only_no_curated_shuffled_s{0..4}_cal` (5 permutation seeds, curated stripped)
        - `v9_sio_kg_only_audited_sio_cal` (R9.2 audited SIO--ARO KG sensitivity)
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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

CK = Path(os.environ.get("CAUSAMR_CK_DIR", "/mnt/data/u/hohndor/project-nelly/cross-kingdom"))
V6 = Path(os.environ.get("CAUSAMR_V6_DIR", "/mnt/data/u/hohndor/project-nelly/mrsa-mechanistic-v6"))


def norm_sa_symbol(feat: str) -> str:
    return feat.split("|", 1)[1] if "|" in feat else feat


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
            seen_f[feat] = (
                ident * cov,
                {"feature": feat, "subtype": str(st), "identity": ident, "coverage": cov, "method": method},
            )
    return [seen_f[f][1] for f in sorted(seen_f)]


def _load_sa_cohorts(subtypes_map: dict):
    pack = json.loads((V6 / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
    pub_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
    sau_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_saudi_eval.json.gz", "rt").read())
    bl_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz", "rt").read())

    pub_ids = list(pub_arch["qc_ids"])
    sau_ids = list(sau_arch["eval_ids"])
    bl_ids = list(bl_arch["qc_ids"])

    pub_raw = json.loads((V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json").read_text())
    sau_raw = json.loads((V6 / "saudi-external/features/saudi_amrfinder_features.json").read_text())
    bl_raw = json.loads((CK / "ismb2027/audit/blinded_external/packed/blinded_amrfinder_features.json").read_text())

    pub_evs = {g: extract_pub_heldout_events(pub_raw[g]) for g in pub_ids}
    sau_evs = {g: extract_saudi_events(sau_raw[g], subtypes_map) for g in sau_ids}
    bl_evs = {g: extract_saudi_events(bl_raw[g], subtypes_map) for g in bl_ids}
    return pack, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs


def _add_aliases(pm: dict) -> dict:
    if "cotrimoxazole" not in pm and "trimethoprim" in pm:
        pm["cotrimoxazole"] = dict(pm["trimethoprim"])
    if "methicillin" not in pm and "oxacillin" in pm:
        pm["methicillin"] = dict(pm["oxacillin"])
    return pm


def _logit_clip(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def run_stage_cpu(args):
    t0 = time.monotonic()
    owl_out = Path(args.owl_out_dir)
    owl_audit_out = Path(args.owl_audit_dir)
    tab_out = Path(args.out_dir)
    owl_out.mkdir(parents=True, exist_ok=True)
    owl_audit_out.mkdir(parents=True, exist_ok=True)
    tab_out.mkdir(parents=True, exist_ok=True)

    # 1. Rebuild R9.2 audited SIO--ARO OWL + materialize audited v9 KGs + run full live ROBOT audit
    if not args.skip_owl:
        print("[R9 CPU] Running build_sio_owl_kb.py on R9.2 audited SIO--ARO ontology...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "causamr/build_sio_owl_kb.py"),
                "--robot-jar", str(args.robot_jar),
                "--sio-owl", str(args.sio_owl),
                "--aro-owl", str(args.aro_owl),
                "--out-dir", str(owl_out),
                "--sa-v8-kg", str(CK / "saureus_v8/mechanistic-kg-v8.json"),
                "--tb-v8-kg", str(CK / "tb_v8/mechanistic-tb-kg-v8.json"),
                "--pa-v8-kg", str(CK / "pa_v8/mechanistic-pa-kg-v8.json"),
            ],
            check=True,
        )
        print("[R9 CPU] Running live ROBOT/ELK/HermiT proof-ledger & compiler audit...", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/run_r5_owl_proof_and_compiler_audit.py"),
                "--robot-jar", str(args.robot_jar),
                "--sio-owl", str(args.sio_owl),
                "--aro-owl", str(args.aro_owl),
                "--ofn", str(owl_out / "nelly-amr-sio-mechanistic.ofn"),
                "--spec-json", str(owl_out / "causal-circuit-spec-sio.json"),
                "--out-dir", str(owl_audit_out),
            ],
            check=True,
        )
        print(f"[R9 CPU] Live OWL build + audit complete ({time.monotonic() - t0:.1f}s)", flush=True)

    # 2. Train independent non-KG tabular baselines on exact frozen public-1,750 AMRFinderPlus symbol matrix!
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    print("[R9 CPU] Training independent non-KG tabular baselines (L2-LR, RF, HistGBT)...", flush=True)
    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    pack, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = _load_sa_cohorts(subtypes_v9)

    drug_names = list(pack["drug_names"])
    drug_iris = list(pack["drugs"])
    all_labels = pack["all_public_labels"]
    all_ids = sorted(pack["sample_events"].keys())
    id_to_row = {s: i for i, s in enumerate(all_ids)}

    # Build deterministic symbol vocabulary strictly from frozen public-1,750 training set
    sym_vocab = sorted({norm_sa_symbol(e["feature"]) for s in all_ids for e in pack["sample_events"][s]})
    sym_to_col = {sym: j for j, sym in enumerate(sym_vocab)}

    def _featurize(ids: list[str], evs_by_id: dict) -> np.ndarray:
        X = np.zeros((len(ids), len(sym_vocab)), dtype=np.float32)
        for i, sid in enumerate(ids):
            for ev in evs_by_id[sid]:
                j = sym_to_col.get(norm_sa_symbol(str(ev["feature"])))
                if j is not None:
                    X[i, j] = 1.0
        return X

    X_train_all = _featurize(all_ids, pack["sample_events"])
    X_pub = _featurize(pub_ids, pub_evs)
    X_sau = _featurize(sau_ids, sau_evs)
    X_bl = _featurize(bl_ids, bl_evs)

    folds = [(fn, pack["folds"][fn]["dev_ids"], pack["folds"][fn]["test_ids_features_only"]) for fn in sorted(pack["folds"])]

    def _fit_and_eval_family(family_name: str, grid: list[dict], builder):
        t_fam = time.monotonic()
        pub_cal = {d: {} for d in drug_names}
        sau_cal = {d: {} for d in drug_names}
        bl_cal = {d: {} for d in drug_names}
        pub_raw = {d: {} for d in drug_names}
        sau_raw = {d: {} for d in drug_names}
        bl_raw = {d: {} for d in drug_names}
        selected_meta = {}

        for dn, diri in zip(drug_names, drug_iris):
            # Per-drug validation-only 5-fold inner CV hyperparameter selection & OOF temperature calibration
            best_b = float("inf")
            best_cfg = grid[0]
            best_oof_z: dict[str, float] = {}
            for cfg in grid:
                oof_z: dict[str, float] = {}
                oof_y: list[float] = []
                oof_p: list[float] = []
                for _, dev_ids, val_ids in folds:
                    tr_s = [s for s in dev_ids if all_labels.get(s, {}).get(diri) in ("R", "S")]
                    va_s = [s for s in val_ids if all_labels.get(s, {}).get(diri) in ("R", "S")]
                    if not tr_s or not va_s:
                        continue
                    y_tr = np.array([1 if all_labels[s][diri] == "R" else 0 for s in tr_s], dtype=np.int32)
                    X_tr = X_train_all[[id_to_row[s] for s in tr_s]]
                    X_va = X_train_all[[id_to_row[s] for s in va_s]]
                    if len(np.unique(y_tr)) < 2:
                        p_va = np.full(len(va_s), float(np.mean(y_tr)), dtype=np.float64)
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            clf = builder(cfg, seed=0)
                            clf.fit(X_tr, y_tr)
                            p_va = clf.predict_proba(X_va)[:, 1].astype(np.float64)
                    z_va = _logit_clip(p_va)
                    for s, pv, zv in zip(va_s, p_va, z_va):
                        oof_z[s] = float(zv)
                        oof_p.append(float(pv))
                        oof_y.append(1.0 if all_labels[s][diri] == "R" else 0.0)
                b_cv = float(np.mean((np.asarray(oof_p) - np.asarray(oof_y)) ** 2)) if oof_y else float("inf")
                if b_cv < best_b - 1e-9:
                    best_b = b_cv
                    best_cfg = cfg
                    best_oof_z = oof_z

            zs_cal, ys_cal = [], []
            for s, zv in best_oof_z.items():
                zs_cal.append(zv)
                ys_cal.append(1.0 if all_labels[s][diri] == "R" else 0.0)
            t_opt = round(fit_temperature(np.asarray(zs_cal), np.asarray(ys_cal)) if len(ys_cal) >= 20 else 1.0, 6)

            # Fit final 3-seed ensemble strictly on public-1,750 (ZERO external labels!)
            tr_full = [s for s in all_ids if all_labels.get(s, {}).get(diri) in ("R", "S")]
            y_full = np.array([1 if all_labels[s][diri] == "R" else 0 for s in tr_full], dtype=np.int32)
            X_full = X_train_all[[id_to_row[s] for s in tr_full]]

            if len(np.unique(y_full)) < 2:
                prev = float(np.mean(y_full))
                z_pub = np.full(len(pub_ids), float(_logit_clip(np.array([prev]))[0]), dtype=np.float64)
                z_sau = np.full(len(sau_ids), float(_logit_clip(np.array([prev]))[0]), dtype=np.float64)
                z_bl = np.full(len(bl_ids), float(_logit_clip(np.array([prev]))[0]), dtype=np.float64)
            else:
                z_pub = np.zeros(len(pub_ids), dtype=np.float64)
                z_sau = np.zeros(len(sau_ids), dtype=np.float64)
                z_bl = np.zeros(len(bl_ids), dtype=np.float64)
                seeds = (0,) if family_name == "baseline_lr_sym_cal" else (0, 1, 2)
                for sd in seeds:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf = builder(best_cfg, seed=sd)
                        clf.fit(X_full, y_full)
                        z_pub += _logit_clip(clf.predict_proba(X_pub)[:, 1])
                        z_sau += _logit_clip(clf.predict_proba(X_sau)[:, 1])
                        z_bl += _logit_clip(clf.predict_proba(X_bl)[:, 1])
                z_pub /= len(seeds)
                z_sau /= len(seeds)
                z_bl /= len(seeds)

            for ids_c, z_c, raw_d, cal_d in (
                (pub_ids, z_pub, pub_raw, pub_cal),
                (sau_ids, z_sau, sau_raw, sau_cal),
                (bl_ids, z_bl, bl_raw, bl_cal),
            ):
                pr = _sigmoid_np(z_c)
                pc = _sigmoid_np(z_c / t_opt)
                for i, gid in enumerate(ids_c):
                    raw_d[dn][gid] = float(pr[i])
                    cal_d[dn][gid] = float(pc[i])
            selected_meta[dn] = {"best_cfg": best_cfg, "best_cv_brier": round(best_b, 6), "temperature": t_opt, "n_train": len(tr_full)}

        for pm in (pub_raw, pub_cal, sau_raw, sau_cal, bl_raw, bl_cal):
            _add_aliases(pm)
        print(
            f"[R9 TABULAR] {family_name:24s} mean_cv_brier={np.mean([v['best_cv_brier'] for v in selected_meta.values()]):.5f} "
            f"({time.monotonic() - t_fam:.1f}s)",
            flush=True,
        )
        return {
            "arm_name": family_name,
            "n_vocab_symbols": len(sym_vocab),
            "per_drug_selection": selected_meta,
            "public_raw": pub_raw,
            "public_cal": pub_cal,
            "saudi_raw": sau_raw,
            "saudi_cal": sau_cal,
            "blinded_raw": bl_raw,
            "blinded_cal": bl_cal,
        }

    tab_arms = {}
    tab_arms["baseline_lr_sym_cal"] = _fit_and_eval_family(
        "baseline_lr_sym_cal",
        [{"C": c} for c in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0)],
        lambda cfg, seed: LogisticRegression(C=cfg["C"], solver="lbfgs", max_iter=1000, random_state=seed),
    )
    tab_arms["baseline_rf_sym_cal"] = _fit_and_eval_family(
        "baseline_rf_sym_cal",
        [{"min_samples_leaf": ml, "max_depth": md} for ml in (1, 2, 4) for md in (None, 12)],
        lambda cfg, seed: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=cfg["min_samples_leaf"], max_depth=cfg["max_depth"],
            max_features="sqrt", n_jobs=4, random_state=seed,
        ),
    )
    tab_arms["baseline_hgb_sym_cal"] = _fit_and_eval_family(
        "baseline_hgb_sym_cal",
        [{"learning_rate": lr, "max_leaf_nodes": mln, "l2_regularization": l2}
         for lr in (0.03, 0.08) for mln in (15, 31) for l2 in (0.1, 1.0)],
        lambda cfg, seed: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=cfg["learning_rate"], max_leaf_nodes=cfg["max_leaf_nodes"],
            min_samples_leaf=10, l2_regularization=cfg["l2_regularization"], random_state=seed,
        ),
    )

    tab_gz = tab_out / "r9_sa_tabular_baselines.json.gz"
    with gzip.open(tab_gz, "wt", encoding="utf-8") as f:
        json.dump(
            {
                "schema": "causamr-r9-sa-tabular-baselines-v1",
                "n_train_genomes": len(all_ids),
                "n_vocab_symbols": len(sym_vocab),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "arms": tab_arms,
            },
            f,
        )
    print(f"[R9 CPU] COMPLETE in {time.monotonic() - t0:.1f}s -> {tab_gz}", flush=True)


def _strip_curated_from_prior(prior: dict) -> dict:
    """Zero curated channels & pairwise phi[8..9] while keeping phi_dim=10 identical (architecture-matched!)."""
    for feat in prior["pairwise_phi"]:
        prior["pairwise_phi"][feat][:, 8:] = 0.0
    for feat in prior["feature_channels"]:
        if "curated_confers_resistance_to" in prior["feature_channels"][feat]:
            prior["feature_channels"][feat]["curated_confers_resistance_to"] = []
    if "curated_confers_resistance_to" in prior["rgcn_edges"]:
        del prior["rgcn_edges"]["curated_confers_resistance_to"]
    if "inv_curated_confers_resistance_to" in prior["rgcn_edges"]:
        del prior["rgcn_edges"]["inv_curated_confers_resistance_to"]
    return prior


def _train_sa_one_gpu(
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
    select_best: bool = True,
):
    set_seed(seed)
    feats = sorted({e["feature"] for s in train_ids for e in sample_events[s]})
    raw_vocab = {f: i + 1 for i, f in enumerate(feats)}
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35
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


def _score_cohort_fp64(ckpts: list[dict], prior: dict, temps: dict, drug_names: list[str], ids: list[str], evs_by_id: dict):
    samples = [{"events": evs_by_id[g]} for g in ids]
    logits = np.zeros((len(ids), len(drug_names)), dtype=np.float64)
    for ck in ckpts:
        logits += predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samples)
    logits /= len(ckpts)
    raw_p, cal_p = {d: {} for d in drug_names}, {d: {} for d in drug_names}
    for di, dn in enumerate(drug_names):
        t_opt = temps[dn]
        pr = _sigmoid_np(logits[:, di])
        pc = _sigmoid_np(logits[:, di] / t_opt)
        for i, gid in enumerate(ids):
            raw_p[dn][gid] = float(pr[i])
            cal_p[dn][gid] = float(pc[i])
    return _add_aliases(raw_p), _add_aliases(cal_p)


def _gpu_worker(job_spec):
    arm_name, kg_path_str, mode, shuffle_seed, strip_curated, out_dir_str, worker_idx = job_spec
    t0 = time.monotonic()
    torch.set_num_threads(2)
    n_gpu = torch.cuda.device_count()
    device = torch.device(f"cuda:{worker_idx % n_gpu}" if n_gpu > 0 else "cpu")

    kg_obj, kg_sha = load_mechanistic_kg(Path(kg_path_str))
    subtypes_map = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_obj["nodes"] if n["kind"] == "feature"}
    pack, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = _load_sa_cohorts(subtypes_map)

    drug_names = list(pack["drug_names"])
    drug_iris = list(pack["drugs"])
    all_labels = pack["all_public_labels"]
    all_ids = sorted(pack["sample_events"].keys())

    # Strictly circuit-free (`use_do_circuit=False`) to match `v9_sio_kg_only_full_cal`!
    prior = compile_kg_prior(kg_obj, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=shuffle_seed, use_do_circuit=False)
    if strip_curated:
        prior = _strip_curated_from_prior(prior)

    # 1. Frozen 5-fold lineage-blocked public-1,750 CV for (lr, epochs) and OOF temperature calibration
    best_cv, best_lr, best_ep_med, best_oof = float("inf"), 0.005, 25, None
    for lr in (0.002, 0.005, 0.01):
        fbs, eps, oof_m = [], [], {}
        for fn in sorted(pack["folds"].keys()):
            fp = pack["folds"][fn]
            res = _train_sa_one_gpu(
                prior, pack["sample_events"], fp["dev_ids"], all_labels,
                fp["test_ids_features_only"], all_labels, drug_iris,
                lr=lr, epochs=45, seed=0, device=device, select_best=True,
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

    # 2. Freeze 3-seed public-1,750 checkpoints (ZERO external genomes/labels!)
    arm_dir = Path(out_dir_str) / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpts = []
    for sd in (0, 1, 2):
        res = _train_sa_one_gpu(
            prior, pack["sample_events"], all_ids, all_labels, [], {}, drug_iris,
            lr=best_lr, epochs=best_ep_med, seed=sd, device=device, select_best=False,
        )
        ck = {
            "arm_name": arm_name,
            "mode": mode,
            "shuffle_seed": shuffle_seed,
            "strip_curated": strip_curated,
            "use_do_circuit": False,
            "kg_sha256": kg_sha,
            "seed": sd,
            "lr": best_lr,
            "epochs": best_ep_med,
            "drug_names": drug_names,
            "drug_iris": drug_iris,
            "raw_vocab": res["raw_vocab"],
            "state_dict": res["state_dict"],
            "calibration_temperatures": temps,
        }
        torch.save(ck, arm_dir / f"seed-{sd}.pt")
        ckpts.append(ck)

    # 3. Deterministic CPU float64 inference on Public, Saudi, and 5-study external
    _, pub_cal = _score_cohort_fp64(ckpts, prior, temps, drug_names, pub_ids, pub_evs)
    _, sau_cal = _score_cohort_fp64(ckpts, prior, temps, drug_names, sau_ids, sau_evs)
    _, bl_cal = _score_cohort_fp64(ckpts, prior, temps, drug_names, bl_ids, bl_evs)

    out = {
        "arm_name": arm_name,
        "mode": mode,
        "shuffle_seed": shuffle_seed,
        "strip_curated": strip_curated,
        "use_do_circuit": False,
        "kg_sha256": kg_sha,
        "selected_lr": best_lr,
        "selected_epochs": best_ep_med,
        "best_cv_brier": round(best_cv, 6),
        "temperatures": temps,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "public_cal": pub_cal,
        "saudi_cal": sau_cal,
        "blinded_cal": bl_cal,
    }
    with gzip.open(arm_dir / "preds_all_cohorts.json.gz", "wt", encoding="utf-8") as f:
        json.dump(out, f)
    print(
        f"[R9 GPU] {arm_name:44s} CV={best_cv:.5f} lr={best_lr} ep={best_ep_med} ({out['elapsed_s']}s)",
        flush=True,
    )
    return arm_name


def run_stage_gpu(args):
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kg_orig = str(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    kg_audited = str(Path(args.owl_out_dir) / "mechanistic-sa-kg-v9-sio.json")

    jobs = []
    # 5 circuit-free shuffled seeds (full KG, exact architecture match to v9_sio_kg_only_full_cal!)
    for s in range(5):
        jobs.append((f"v9_sio_kg_only_shuffled_s{s}_cal", kg_orig, "mechanistic_shuffled", s, False, str(out_dir), len(jobs)))
    # Circuit-free no-curated (true SIO--ARO KG, curated stripped)
    jobs.append(("v9_sio_kg_only_no_curated_cal", kg_orig, "mechanistic_no_curated", 0, False, str(out_dir), len(jobs)))
    # 5 circuit-free no-curated shuffled seeds (isolates pure SIO--ARO alignments from curated evidence!)
    for s in range(5):
        jobs.append((f"v9_sio_kg_only_no_curated_shuffled_s{s}_cal", kg_orig, "mechanistic_shuffled", s, True, str(out_dir), len(jobs)))
    # Exploratory R9.2 audited SIO--ARO KG sensitivity (overbroad bridges removed!)
    if Path(kg_audited).is_file():
        jobs.append(("v9_sio_kg_only_audited_sio_cal", kg_audited, "mechanistic_full", 0, False, str(out_dir), len(jobs)))

    n_workers = min(args.workers, len(jobs))
    print(f"[R9 GPU] Launching {len(jobs)} circuit-free SA arms across {n_workers} parallel workers...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        done_arms = pool.map(_gpu_worker, jobs)

    combined = {"schema": "causamr-r9-sa-circuit-free-controls-v1", "elapsed_s": round(time.monotonic() - t0, 1), "arms": {}}
    for aname in done_arms:
        combined["arms"][aname] = json.loads(gzip.open(out_dir / aname / "preds_all_cohorts.json.gz", "rt").read())
    out_gz = out_dir / "r9_sa_circuit_free_controls.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(combined, f)
    print(f"[R9 GPU] ALL {len(done_arms)} ARMS COMPLETE in {combined['elapsed_s']}s -> {out_gz}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--out-dir", type=Path, default=CK / "ismb2027/audit/r9_sa_controls")
    ap.add_argument("--owl-out-dir", type=Path, default=CK / "sio_owl_v9_r9")
    ap.add_argument("--owl-audit-dir", type=Path, default=CK / "ismb2027/audit/r9_owl_audit")
    ap.add_argument("--robot-jar", type=Path, default=CK / "ontologies/tools/robot.jar")
    ap.add_argument("--sio-owl", type=Path, default=CK / "ontologies/sio-release.owl")
    ap.add_argument("--aro-owl", type=Path, default=CK / "ontologies/aro.owl")
    ap.add_argument("--skip-owl", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.stage == "cpu":
        run_stage_cpu(args)
    else:
        run_stage_gpu(args)


if __name__ == "__main__":
    main()

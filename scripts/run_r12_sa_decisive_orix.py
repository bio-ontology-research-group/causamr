#!/usr/bin/env python3
"""R12 Decisive S. aureus Experiments (100% canonical prose-audited 312-role SA KG):
  1. Complete canonical audited SA suite (Public, Saudi PRJEB59751, 5-study external BV-BRC):
     - Audited CausAMR-Monotone (full & no-curated; strictly monotone drug-local circuit)
     - Audited Graph-only (no-curated)
     - Audited 5-seed circuit-free Shuffled KG (full & no-curated, seeds 0..4)
     - Untrained zero-label OWL circuit (N=0) across all external SA cohorts
  2. SA Low-Label Learning Curve (N = 50, 100, 250, 500, 1000, 1750 cluster-blocked training genomes,
     3 stratified cluster subsamples each), evaluated externally on the 5 untouched BV-BRC studies
     (4D shared & 13D clean) + Saudi clinical (11D clean):
     Audited CausAMR-Monotone vs Audited Graph-only vs Sym-norm Null KG vs L2-LR vs RF vs HistGBT.
  3. SA Phenotype-Blind Leave-Determinant-Out Zero-Shot External Transfer:
     Withholds 100% of training genomes carrying each continental-shift determinant family
     (`erm(B)`, `lnu/lsa`, `fus`, `tet(L)` — strictly genomic, zero phenotype access) and evaluates
     on ALL external genomes carrying that unseen family across both R and S outcomes!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from causamr.benchmark_v9_sio_do import SA_TAXON, fit_temperature, forward_batch, predict_fp64, set_seed
from causamr.do_intervention import MechanisticDoCircuit, compile_do_circuit_spec, extract_sample_do_state
from causamr.evaluate_saudi_v8_v9_locked import extract_saudi_events
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples


def norm_sa_symbol(feat: str) -> str:
    return feat.split("|", 1)[1] if "|" in feat else feat


def _strip_curated_from_prior(prior: dict) -> dict:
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


def _extract_pub_events(rec: dict) -> list[dict]:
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


def _add_aliases(pm: dict) -> dict:
    if "cotrimoxazole" not in pm and "trimethoprim" in pm:
        pm["cotrimoxazole"] = dict(pm["trimethoprim"])
    if "methicillin" not in pm and "oxacillin" in pm:
        pm["methicillin"] = dict(pm["oxacillin"])
    return pm


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _fold_of_train(pack: dict) -> dict[str, int]:
    fmap = {}
    for fi, fn in enumerate(sorted(pack["folds"].keys())):
        for sid in pack["folds"][fn]["test_ids_features_only"]:
            fmap[sid] = fi
    return fmap


def _load_json_any(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_sa_data(ck_dir: Path | None, v6_dir: Path | None, kg_obj: dict, *, data_dir: Path | None = None, eval_dir: Path | None = None):
    if data_dir is None and ck_dir is not None and (Path(ck_dir) / "sa_public_ext14_pack.json.gz").is_file():
        data_dir = Path(ck_dir)
        eval_dir = Path(v6_dir) if v6_dir is not None else (data_dir.parent / "eval_archive")
    if data_dir is not None and (data_dir / "sa_public_ext14_pack.json.gz").is_file():
        ed = eval_dir or (data_dir.parent / "eval_archive")
        pack = _load_json_any(data_dir / "sa_public_ext14_pack.json.gz")
        pub_arch = _load_json_any(ed / "sa_public_eval.json.gz")
        sau_arch = _load_json_any(ed / "sa_saudi_eval.json.gz")
        bl_arch = _load_json_any(ed / "sa_blinded_external_eval.json.gz")
        pub_raw = _load_json_any(data_dir / "sa_public_heldout_features.json.gz")
        sau_raw = _load_json_any(data_dir / "sa_saudi_features.json.gz")
        bl_raw = _load_json_any(data_dir / "sa_blinded_5study_features.json.gz")
    else:
        pack = json.loads((v6_dir / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
        pub_arch = json.loads(gzip.open(ck_dir / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
        sau_arch = json.loads(gzip.open(ck_dir / "ismb2027/audit/eval_archive/sa_saudi_eval.json.gz", "rt").read())
        bl_arch = json.loads(gzip.open(ck_dir / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz", "rt").read())
        pub_raw = json.loads((v6_dir / "public-benchmarks/features/pub_heldout_amrfinder_features.json").read_text())
        sau_raw = json.loads((v6_dir / "saudi-external/features/saudi_amrfinder_features.json").read_text())
        bl_raw = json.loads((ck_dir / "ismb2027/audit/blinded_external/packed/blinded_amrfinder_features.json").read_text())

    subtypes_map = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_obj["nodes"] if n["kind"] == "feature"}
    pub_ids = list(pub_arch["qc_ids"])
    sau_ids = list(sau_arch["eval_ids"])
    bl_ids = list(bl_arch["qc_ids"])
    pub_evs = {g: _extract_pub_events(pub_raw[g]) for g in pub_ids}
    sau_evs = {g: extract_saudi_events(sau_raw[g], subtypes_map) for g in sau_ids}
    bl_evs = {g: extract_saudi_events(bl_raw[g], subtypes_map) for g in bl_ids}
    return pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs


def _train_sa_ensemble(
    prior: dict,
    tr_s: list[dict],
    folds_tr: list[int],
    eval_sets: dict[str, tuple[list[str], list[dict]]],
    drug_names: list[str],
    drug_iris: list[str],
    *,
    device: torch.device,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 40,
    lr_grid: tuple[float, ...] = (0.002, 0.005, 0.01),
    monotone_circuit_readout: bool = False,
    sym_norm_raw: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    def norm_samps(samps):
        if not sym_norm_raw:
            return samps
        out = []
        for s in samps:
            ns = dict(s)
            ns["events"] = [dict(e, feature=norm_sa_symbol(e["feature"])) for e in s["events"]]
            out.append(ns)
        return out

    tr_n = norm_samps(tr_s)
    eval_n = {k: (ids, norm_samps(samps)) for k, (ids, samps) in eval_sets.items()}

    def run_one_fit(sub_tr, sub_va, lr, ep, sd, select_best=False):
        set_seed(sd)
        raw_feats = sorted({e["feature"] for s in sub_tr for e in s["events"]})
        raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
        model = MechanisticPairedModel(
            prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35,
            monotone_circuit_readout=monotone_circuit_readout,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=lr * 0.05)
        va_b = batch_to_device(encode_samples(sub_va, prior, raw_vocab), device) if sub_va else None
        rng = random.Random(sd)
        bs = min(128, max(16, len(sub_tr) // 6))
        best_b, best_ep, best_vl, best_st = float("inf"), ep, None, None
        for cur_ep in range(1, ep + 1):
            model.train()
            order = list(range(len(sub_tr)))
            rng.shuffle(order)
            for st in range(0, len(sub_tr), bs):
                chunk = [sub_tr[i] for i in order[st:st + bs]]
                b = batch_to_device(encode_samples(chunk, prior, raw_vocab), device)
                opt.zero_grad(set_to_none=True)
                logits = forward_batch(model, b)
                losses = [
                    F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                    for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()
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
                b_list = [float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(len(drug_iris)) if ym[:, d].sum() > 0]
                mb = float(np.mean(b_list)) if b_list else float("inf")
                if mb < best_b - 1e-6:
                    best_b, best_ep = mb, cur_ep
                    best_vl = vl.detach().cpu().numpy()
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        final_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if select_best and best_vl is not None:
            return best_vl, best_ep, best_b, raw_vocab, best_st
        return np.zeros((len(sub_va), len(drug_iris))), ep, float("inf"), raw_vocab, final_st

    uniq_folds = sorted(set(folds_tr))
    best_lr, best_ep_med, best_cv, best_oof = lr_grid[0], min(25, epochs), float("inf"), None
    for lr in lr_grid:
        oof = np.zeros((len(tr_n), len(drug_iris)), dtype=np.float64)
        fbs, eps = [], []
        for fk in uniq_folds:
            va_i = [i for i, f in enumerate(folds_tr) if f == fk]
            tr_i = [i for i, f in enumerate(folds_tr) if f != fk]
            if not tr_i or not va_i:
                continue
            vl, bep, fb, _, _ = run_one_fit([tr_n[i] for i in tr_i], [tr_n[i] for i in va_i], lr, epochs, 0, select_best=True)
            oof[va_i] = vl
            fbs.append(fb)
            eps.append(bep)
        mb = float(np.mean(fbs)) if fbs else float("inf")
        if mb < best_cv or best_oof is None:
            best_cv, best_lr, best_oof = mb, lr, oof
            best_ep_med = max(12, int(round(float(np.median(eps))))) if eps else 25

    temps = np.ones(len(drug_iris), dtype=np.float64)
    for di, diri in enumerate(drug_iris):
        ys, ls = [], []
        for i, s in enumerate(tr_n):
            v = s["labels"].get(diri)
            if v in ("R", "S"):
                ys.append(1.0 if v == "R" else 0.0)
                ls.append(best_oof[i, di])
        if len(ys) >= 20 and len(set(ys)) >= 2:
            temps[di] = fit_temperature(np.array(ls), np.array(ys))

    ens_logits = {k: np.zeros((len(ids), len(drug_iris)), dtype=np.float64) for k, (ids, _) in eval_n.items()}
    for sd in seeds:
        _, _, _, raw_vocab, state = run_one_fit(tr_n, [], best_lr, best_ep_med, sd, select_best=False)
        for k, (ids, samps) in eval_n.items():
            ens_logits[k] += predict_fp64(state, prior, raw_vocab, samps, monotone_circuit_readout=monotone_circuit_readout)
    out = {}
    for k, (ids, _) in eval_n.items():
        lg_cal = (ens_logits[k] / len(seeds)) / temps.reshape(1, -1)
        pr = _sigmoid(lg_cal)
        pm = {dn: {ids[i]: float(pr[i, di]) for i in range(len(ids))} for di, dn in enumerate(drug_names)}
        out[k] = _add_aliases(pm)
    return out


def _eval_bl_metrics(bl_arch: dict, pm: dict) -> dict:
    shared4 = ["clindamycin", "erythromycin", "gentamicin", "tetracycline"]
    drugs13 = bl_arch["drugs_clean"]
    qc_ids = bl_arch["qc_ids"]
    res = {}
    for tag, dlist in [("4d_shared", shared4), ("13d_clean", drugs13)]:
        briers, aurocs = [], []
        per_d = {}
        for d in dlist:
            ys, ps = [], []
            for g in qc_ids:
                y = bl_arch["labels"][d].get(g)
                if y is not None:
                    ys.append(float(y))
                    ps.append(float(pm[d][g]))
            ya, pa = np.array(ys), np.array(ps)
            br = float(np.mean((pa - ya) ** 2))
            briers.append(br)
            per_d[d] = round(br, 5)
            if ya.min() != ya.max():
                aurocs.append(float(roc_auc_score(ya, pa)))
        res[tag] = {"brier": round(float(np.mean(briers)), 5), "auroc": round(float(np.mean(aurocs)), 5), "per_drug": per_d}
    return res


def _run_sa_gpu_worker(task: tuple):
    ttype = task[0]
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    if ttype == "audited_arm":
        _, arm_name, mode, use_do, mono, strip_cur, shuf_seed, ck_dir, v6_dir, sa_kg_path, out_dir = task
        kg, _ = load_mechanistic_kg(Path(sa_kg_path))
        pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = load_all_sa_data(Path(ck_dir), Path(v6_dir), kg)
        drug_names = list(pack["drug_names"])
        drug_iris = list(pack["drugs"])
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=shuf_seed, use_do_circuit=use_do)
        if strip_cur:
            prior = _strip_curated_from_prior(prior)
        fmap = _fold_of_train(pack)
        tr_ids = sorted(pack["sample_events"].keys())
        tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in tr_ids]
        folds_tr = [fmap[g] for g in tr_ids]
        eval_sets = {
            "public": (pub_ids, [{"events": pub_evs[g]} for g in pub_ids]),
            "saudi": (sau_ids, [{"events": sau_evs[g]} for g in sau_ids]),
            "blinded": (bl_ids, [{"events": bl_evs[g]} for g in bl_ids]),
        }
        preds = _train_sa_ensemble(
            prior, tr_s, folds_tr, eval_sets, drug_names, drug_iris, device=device,
            seeds=(0, 1, 2), epochs=45, monotone_circuit_readout=mono,
        )
        m_bl = _eval_bl_metrics(bl_arch, preds["blinded"])
        with gzip.open(Path(out_dir) / f"sa_arm_{arm_name}.json.gz", "wt") as f:
            json.dump({"arm": arm_name, "preds": preds, "blinded_metrics": m_bl}, f)
        print(f"[SA-Aud] {arm_name:44s} 4D={m_bl['4d_shared']['brier']:.5f} 13D={m_bl['13d_clean']['brier']:.5f} ({time.monotonic()-t0:.1f}s)", flush=True)
        return arm_name

    elif ttype == "sa_lc_neural_point":
        _, arm_name, mode, use_do, mono, sym_norm, n_sub, rep, ck_dir, v6_dir, sa_kg_path, out_dir = task
        kg, _ = load_mechanistic_kg(Path(sa_kg_path))
        pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = load_all_sa_data(Path(ck_dir), Path(v6_dir), kg)
        drug_names = list(pack["drug_names"])
        drug_iris = list(pack["drugs"])
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=SA_TAXON, use_do_circuit=use_do)
        fmap = _fold_of_train(pack)
        tr_ids_all = sorted(pack["sample_events"].keys())
        eval_sets = {
            "blinded": (bl_ids, [{"events": bl_evs[g]} for g in bl_ids]),
            "saudi": (sau_ids, [{"events": sau_evs[g]} for g in sau_ids]),
        }
        rng = random.Random(20000 + n_sub + rep)
        if n_sub == 1750:
            sub_ids = list(tr_ids_all)
        else:
            by_f = defaultdict(list)
            for g in tr_ids_all:
                by_f[fmap[g]].append(g)
            sub_ids = []
            per_f = max(5, n_sub // 5)
            for fk in range(5):
                lst = list(by_f[fk])
                rng.shuffle(lst)
                sub_ids.extend(lst[:per_f])
        tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in sub_ids]
        folds_tr = [fmap[g] for g in sub_ids]
        preds = _train_sa_ensemble(
            prior, tr_s, folds_tr, eval_sets, drug_names, drug_iris, device=device,
            seeds=(0, 1), epochs=35, lr_grid=(0.003, 0.008),
            monotone_circuit_readout=mono, sym_norm_raw=sym_norm,
        )
        m_bl = _eval_bl_metrics(bl_arch, preds["blinded"])
        sau_b = [float(np.mean([(preds["saudi"][d][g] - float(sau_arch["labels"][d][g])) ** 2 for g in sau_ids if sau_arch["labels"][d].get(g) is not None])) for d in sau_arch["drugs_11d"]]
        rec = {
            "rep": rep, "n_train": len(sub_ids),
            "bl_4d_brier": m_bl["4d_shared"]["brier"],
            "bl_4d_auroc": m_bl["4d_shared"]["auroc"],
            "bl_13d_brier": m_bl["13d_clean"]["brier"],
            "saudi_11d_brier": round(float(np.mean(sau_b)), 5),
        }
        print(f"[SA-LC-PT] {arm_name} N={n_sub} rep={rep} bl4d={rec['bl_4d_brier']:.5f} auc={rec['bl_4d_auroc']:.4f} in {time.monotonic()-t0:.1f}s", flush=True)
        return (str(n_sub), rep, rec)

    elif ttype == "sa_lc_neural":
        _, arm_name, mode, use_do, mono, sym_norm, ck_dir, v6_dir, sa_kg_path, out_dir = task
        kg, _ = load_mechanistic_kg(Path(sa_kg_path))
        pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = load_all_sa_data(Path(ck_dir), Path(v6_dir), kg)
        drug_names = list(pack["drug_names"])
        drug_iris = list(pack["drugs"])
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=SA_TAXON, use_do_circuit=use_do)
        fmap = _fold_of_train(pack)
        tr_ids_all = sorted(pack["sample_events"].keys())
        eval_sets = {
            "blinded": (bl_ids, [{"events": bl_evs[g]} for g in bl_ids]),
            "saudi": (sau_ids, [{"events": sau_evs[g]} for g in sau_ids]),
        }
        lc_res = {}
        for n_sub in (50, 100, 250, 500, 1000, 1750):
            s_list = []
            n_rep = 1 if n_sub == 1750 else 3
            for rep in range(n_rep):
                rng = random.Random(20000 + n_sub + rep)
                if n_sub == 1750:
                    sub_ids = list(tr_ids_all)
                else:
                    by_f = defaultdict(list)
                    for g in tr_ids_all:
                        by_f[fmap[g]].append(g)
                    sub_ids = []
                    per_f = max(5, n_sub // 5)
                    for fk in range(5):
                        lst = list(by_f[fk])
                        rng.shuffle(lst)
                        sub_ids.extend(lst[:per_f])
                tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in sub_ids]
                folds_tr = [fmap[g] for g in sub_ids]
                preds = _train_sa_ensemble(
                    prior, tr_s, folds_tr, eval_sets, drug_names, drug_iris, device=device,
                    seeds=(0, 1), epochs=35, lr_grid=(0.003, 0.008),
                    monotone_circuit_readout=mono, sym_norm_raw=sym_norm,
                )
                m_bl = _eval_bl_metrics(bl_arch, preds["blinded"])
                sau_b = [float(np.mean([(preds["saudi"][d][g] - float(sau_arch["labels"][d][g])) ** 2 for g in sau_ids if sau_arch["labels"][d].get(g) is not None])) for d in sau_arch["drugs_11d"]]
                s_list.append({
                    "rep": rep, "n_train": len(sub_ids),
                    "bl_4d_brier": m_bl["4d_shared"]["brier"],
                    "bl_4d_auroc": m_bl["4d_shared"]["auroc"],
                    "bl_13d_brier": m_bl["13d_clean"]["brier"],
                    "saudi_11d_brier": round(float(np.mean(sau_b)), 5),
                })
            lc_res[str(n_sub)] = s_list
        (Path(out_dir) / f"sa_lc_{arm_name}.json").write_text(json.dumps({"arm": arm_name, "lc": lc_res}, indent=2))
        print(f"[SA-LC] {arm_name:32s} done in {time.monotonic()-t0:.1f}s", flush=True)
        return arm_name

    elif ttype == "sa_leave_det_out":
        _, det_group_name, det_syms, target_drugs, ck_dir, v6_dir, sa_kg_path, out_dir = task
        kg, _ = load_mechanistic_kg(Path(sa_kg_path))
        _dd = Path(ck_dir) if (Path(ck_dir) / "sa_public_ext14_pack.json.gz").is_file() else None
        pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = load_all_sa_data(
            None if _dd else Path(ck_dir), None if _dd else Path(v6_dir), kg, data_dir=_dd,
            eval_dir=Path(v6_dir) if _dd else None,
        )
        drug_names = list(pack["drug_names"])
        drug_iris = list(pack["drugs"])
        det_set = {s.lower() for s in det_syms}

        def has_det(evs):
            return any(norm_sa_symbol(e["feature"]).lower() in det_set for e in evs)

        fmap = _fold_of_train(pack)
        tr_ids_all = sorted(pack["sample_events"].keys())
        tr_kept = [g for g in tr_ids_all if not has_det(pack["sample_events"][g])]
        n_removed = len(tr_ids_all) - len(tr_kept)
        tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in tr_kept]
        folds_tr = [fmap[g] for g in tr_kept]
        eval_sets = {
            "blinded": (bl_ids, [{"events": bl_evs[g]} for g in bl_ids]),
            "saudi": (sau_ids, [{"events": sau_evs[g]} for g in sau_ids]),
        }

        arm_configs = [
            ("audited_causamr_monotone", "mechanistic_full", True, True, False),
            ("audited_graph_only", "mechanistic_full", False, False, False),
            ("audited_graph_nc", "mechanistic_no_curated", False, False, False),
            ("null_kg_sym", "mechanistic_no_kg", False, False, True),
        ]
        preds_by_arm = {}
        for aname, mode, use_do, mono, snorm in arm_configs:
            prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=SA_TAXON, use_do_circuit=use_do)
            preds_by_arm[aname] = _train_sa_ensemble(
                prior, tr_s, folds_tr, eval_sets, drug_names, drug_iris, device=device,
                seeds=(0, 1, 2), epochs=35, lr_grid=(0.003, 0.008),
                monotone_circuit_readout=mono, sym_norm_raw=snorm,
            )

        vocab = sorted({norm_sa_symbol(e["feature"]) for s in tr_s for e in s["events"]})
        vidx = {f: i for i, f in enumerate(vocab)}

        def to_mat(ev_list):
            X = np.zeros((len(ev_list), len(vocab)), dtype=np.float32)
            for i, evs in enumerate(ev_list):
                for e in evs:
                    j = vidx.get(norm_sa_symbol(e["feature"]))
                    if j is not None:
                        X[i, j] = 1.0
            return X

        X_tr = to_mat([s["events"] for s in tr_s])
        X_bl = to_mat([bl_evs[g] for g in bl_ids])
        X_sa = to_mat([sau_evs[g] for g in sau_ids])
        for mname in ("l2_lr", "rf", "hgb"):
            preds_by_arm[mname] = {"blinded": {}, "saudi": {}}
            for dn, diri in zip(drug_names, drug_iris):
                ys = np.array([1.0 if s["labels"].get(diri) == "R" else (0.0 if s["labels"].get(diri) == "S" else -1.0) for s in tr_s])
                m = ys >= 0
                if m.sum() < 10 or len(np.unique(ys[m])) < 2:
                    p0 = float(np.mean(ys[m])) if m.any() else 0.05
                    p_bl = np.full(len(bl_ids), p0)
                    p_sa = np.full(len(sau_ids), p0)
                else:
                    if mname == "l2_lr":
                        clf = LogisticRegression(C=1.0, max_iter=300)
                    elif mname == "rf":
                        clf = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=4)
                    else:
                        clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf.fit(X_tr[m], ys[m].astype(int))
                    p_bl = clf.predict_proba(X_bl)[:, 1]
                    p_sa = clf.predict_proba(X_sa)[:, 1]
                preds_by_arm[mname]["blinded"][dn] = {bl_ids[i]: float(p_bl[i]) for i in range(len(bl_ids))}
                preds_by_arm[mname]["saudi"][dn] = {sau_ids[i]: float(p_sa[i]) for i in range(len(sau_ids))}
            preds_by_arm[mname]["blinded"] = _add_aliases(preds_by_arm[mname]["blinded"])
            preds_by_arm[mname]["saudi"] = _add_aliases(preds_by_arm[mname]["saudi"])

        bl_carriers = [g for g in bl_ids if has_det(bl_evs[g])]
        sa_carriers = [g for g in sau_ids if has_det(sau_evs[g])]
        summary = {"det_group": det_group_name, "det_syms": list(det_syms), "n_train_removed": n_removed, "n_train_kept": len(tr_kept),
                   "n_bl_carriers": len(bl_carriers), "n_sa_carriers": len(sa_carriers), "per_drug": {}}
        for d in target_drugs:
            d_rec = {}
            for cname, c_ids, arch in [("5study", bl_carriers, bl_arch), ("saudi", sa_carriers, sau_arch)]:
                ys_g = [(g, float(arch["labels"][d][g])) for g in c_ids if d in arch["labels"] and arch["labels"][d].get(g) is not None]
                if not ys_g:
                    continue
                ya = np.array([y for _, y in ys_g])
                arm_scores = {}
                arm_probs = {}
                for aname, pdict in preds_by_arm.items():
                    ak = "blinded" if cname == "5study" else "saudi"
                    pa = np.array([pdict[ak][d][g] for g, _ in ys_g])
                    arm_probs[aname] = {g: float(pdict[ak][d][g]) for g, _ in ys_g}
                    arm_scores[aname] = {
                        "brier": round(float(np.mean((pa - ya) ** 2)), 5),
                        "mean_p": round(float(np.mean(pa)), 4),
                        "sens_05": round(float(np.mean(pa[ya == 1] >= 0.5)), 4) if (ya == 1).any() else None,
                        "fp_05": int(((pa >= 0.5) & (ya == 0)).sum()),
                        "fn_05": int(((pa < 0.5) & (ya == 1)).sum()),
                    }
                d_rec[cname] = {
                    "n": len(ys_g), "n_R": int(ya.sum()), "n_S": int((1 - ya).sum()),
                    "labels": {g: float(y) for g, y in ys_g},
                    "arms": arm_scores,
                    "per_isolate_probs": arm_probs,
                }
            summary["per_drug"][d] = d_rec
        (Path(out_dir) / f"sa_ldo_{det_group_name}.json").write_text(json.dumps(summary, indent=2))
        print(f"[SA-LDO] {det_group_name:14s} (rem={n_removed}, bl={len(bl_carriers)}, sa={len(sa_carriers)}) done in {time.monotonic()-t0:.1f}s", flush=True)
        return det_group_name


def run_sa_cpu_parts(args):
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kg, _ = load_mechanistic_kg(args.sa_kg)
    _dd = args.data_dir if (args.data_dir is not None and (args.data_dir / "sa_public_ext14_pack.json.gz").is_file()) else None
    pack, pub_arch, sau_arch, bl_arch, pub_ids, sau_ids, bl_ids, pub_evs, sau_evs, bl_evs = load_all_sa_data(
        args.ck_dir, args.v6_dir, kg, data_dir=_dd, eval_dir=args.eval_dir
    )
    drug_names = list(pack["drug_names"])
    drug_iris = list(pack["drugs"])

    import copy as _copy
    spec_elk = compile_do_circuit_spec(kg["causal_circuit"], drug_iris)
    dir_circ_obj = _copy.deepcopy(kg["causal_circuit"])
    dir_circ_obj["complexes"] = {}
    for _enz, _es in dir_circ_obj.get("chromosomal_inactivators", {}).items():
        _es["repressors"] = []
        _es["activators"] = []
    dir_circ_obj["porin_repressors"] = {}
    spec_dir = compile_do_circuit_spec(dir_circ_obj, drug_iris)
    circ_elk = MechanisticDoCircuit(spec_elk).double().eval()
    circ_dir = MechanisticDoCircuit(spec_dir).double().eval()
    zs_res = {}
    for cname, ids, evs_map, arch, dlist in [
        ("5study_4d", bl_ids, bl_evs, bl_arch, ["clindamycin", "erythromycin", "gentamicin", "tetracycline"]),
        ("5study_13d", bl_ids, bl_evs, bl_arch, bl_arch["drugs_clean"]),
        ("saudi_11d", sau_ids, sau_evs, sau_arch, sau_arch["drugs_11d"]),
    ]:
        arr_e = np.stack([extract_sample_do_state(evs_map[g], spec_elk) for g in ids], axis=0)
        arr_d = np.stack([extract_sample_do_state(evs_map[g], spec_dir) for g in ids], axis=0)
        with torch.no_grad():
            delta_e = circ_elk(torch.from_numpy(arr_e).double())[:, :, 0].numpy()
            delta_d = circ_dir(torch.from_numpy(arr_d).double())[:, :, 0].numpy()
        p_elk = _add_aliases({dn: {ids[i]: float(delta_e[i, di]) for i in range(len(ids))} for di, dn in enumerate(drug_names)})
        p_dir = _add_aliases({dn: {ids[i]: float(delta_d[i, di]) for i in range(len(ids))} for di, dn in enumerate(drug_names)})
        aucs_e, aucs_d = {}, {}
        for d in dlist:
            ys, se, sd_v = [], [], []
            for g in ids:
                y = arch["labels"][d].get(g)
                if y is not None:
                    ys.append(float(y))
                    se.append(p_elk[d][g])
                    sd_v.append(p_dir[d][g])
            ya = np.array(ys)
            if len(ya) > 0 and ya.min() != ya.max():
                aucs_e[d] = round(float(roc_auc_score(ya, se)), 4)
                aucs_d[d] = round(float(roc_auc_score(ya, sd_v)), 4)
        zs_res[cname] = {
            "macro_auroc": round(float(np.mean(list(aucs_e.values()))), 4),
            "direct_macro_auroc": round(float(np.mean(list(aucs_d.values()))), 4),
            "per_drug_auroc": aucs_e,
            "direct_per_drug_auroc": aucs_d,
            "scores": {
                "elk": {d: {g: p_elk[d][g] for g in ids if arch["labels"][d].get(g) is not None} for d in dlist},
                "direct": {d: {g: p_dir[d][g] for g in ids if arch["labels"][d].get(g) is not None} for d in dlist},
            },
        }
        print(f"[SA-ZeroLabel] {cname:12s} ELK={zs_res[cname]['macro_auroc']:.4f} Direct={zs_res[cname]['direct_macro_auroc']:.4f}", flush=True)
    (out_dir / "sa_zeroshot_circuit.json").write_text(json.dumps(zs_res, indent=2))
    if args.stage == "sa_ldo_and_zs":
        return

    fmap = _fold_of_train(pack)
    tr_ids_all = sorted(pack["sample_events"].keys())
    for mname in ("l2_lr", "rf", "hgb"):
        lc_res = {}
        for n_sub in (50, 100, 250, 500, 1000, 1750):
            s_list = []
            n_rep = 1 if n_sub == 1750 else 3
            for rep in range(n_rep):
                rng = random.Random(20000 + n_sub + rep)
                if n_sub == 1750:
                    sub_ids = list(tr_ids_all)
                else:
                    by_f = defaultdict(list)
                    for g in tr_ids_all:
                        by_f[fmap[g]].append(g)
                    sub_ids = []
                    per_f = max(5, n_sub // 5)
                    for fk in range(5):
                        lst = list(by_f[fk])
                        rng.shuffle(lst)
                        sub_ids.extend(lst[:per_f])
                tr_s = [{"events": pack["sample_events"][g], "labels": pack["all_public_labels"].get(g, {})} for g in sub_ids]
                vocab = sorted({norm_sa_symbol(e["feature"]) for s in tr_s for e in s["events"]})
                vidx = {f: i for i, f in enumerate(vocab)}

                def to_mat(ev_list):
                    X = np.zeros((len(ev_list), len(vocab)), dtype=np.float32)
                    for i, evs in enumerate(ev_list):
                        for e in evs:
                            j = vidx.get(norm_sa_symbol(e["feature"]))
                            if j is not None:
                                X[i, j] = 1.0
                    return X

                X_tr = to_mat([s["events"] for s in tr_s])
                X_bl = to_mat([bl_evs[g] for g in bl_ids])
                X_sa = to_mat([sau_evs[g] for g in sau_ids])
                folds_tr = np.array([fmap[g] for g in sub_ids])
                pm_bl, pm_sa = {}, {}
                for dn, diri in zip(drug_names, drug_iris):
                    ys = np.array([1.0 if s["labels"].get(diri) == "R" else (0.0 if s["labels"].get(diri) == "S" else -1.0) for s in tr_s])
                    m = ys >= 0
                    if m.sum() < 10 or len(np.unique(ys[m])) < 2:
                        p0 = float(np.mean(ys[m])) if m.any() else 0.05
                        p_bl = np.full(len(bl_ids), p0)
                        p_sa = np.full(len(sau_ids), p0)
                    else:
                        def mk():
                            if mname == "l2_lr":
                                return LogisticRegression(C=1.0, max_iter=300)
                            if mname == "rf":
                                return RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=2, random_state=42 + rep, n_jobs=4)
                            return HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42 + rep)
                        oof_l = np.zeros(m.sum(), dtype=np.float64)
                        X_m, y_m, f_m = X_tr[m], ys[m].astype(int), folds_tr[m]
                        for fk in range(5):
                            vm = f_m == fk
                            tm = ~vm
                            if vm.any() and tm.any() and len(np.unique(y_m[tm])) >= 2:
                                c0 = mk()
                                with warnings.catch_warnings():
                                    warnings.simplefilter("ignore")
                                    c0.fit(X_m[tm], y_m[tm])
                                oof_l[vm] = _logit(c0.predict_proba(X_m[vm])[:, 1])
                            else:
                                oof_l[vm] = _logit(np.full(vm.sum(), float(np.mean(y_m))))
                        temp = fit_temperature(oof_l, y_m.astype(float))
                        cf = mk()
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            cf.fit(X_m, y_m)
                        p_bl = _sigmoid(_logit(cf.predict_proba(X_bl)[:, 1]) / temp)
                        p_sa = _sigmoid(_logit(cf.predict_proba(X_sa)[:, 1]) / temp)
                    pm_bl[dn] = {bl_ids[i]: float(p_bl[i]) for i in range(len(bl_ids))}
                    pm_sa[dn] = {sau_ids[i]: float(p_sa[i]) for i in range(len(sau_ids))}
                pm_bl = _add_aliases(pm_bl)
                pm_sa = _add_aliases(pm_sa)
                m_bl = _eval_bl_metrics(bl_arch, pm_bl)
                sau_b = [float(np.mean([(pm_sa[d][g] - float(sau_arch["labels"][d][g])) ** 2 for g in sau_ids if sau_arch["labels"][d].get(g) is not None])) for d in sau_arch["drugs_11d"]]
                s_list.append({
                    "rep": rep, "n_train": len(sub_ids),
                    "bl_4d_brier": m_bl["4d_shared"]["brier"],
                    "bl_4d_auroc": m_bl["4d_shared"]["auroc"],
                    "bl_13d_brier": m_bl["13d_clean"]["brier"],
                    "saudi_11d_brier": round(float(np.mean(sau_b)), 5),
                })
            lc_res[str(n_sub)] = s_list
        (out_dir / f"sa_lc_{mname}.json").write_text(json.dumps({"arm": mname, "lc": lc_res}, indent=2))
        print(f"[SA-CPU-LC] {mname} done ({time.monotonic()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cpu", "gpu", "gpu_part2", "sa_lc_only", "sa_lc_mono_parallel", "sa_ldo_and_zs", "all"], default="all")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "eval_archive")
    ap.add_argument("--ck-dir", type=Path, default=None)
    ap.add_argument("--v6-dir", type=Path, default=None)
    ap.add_argument("--sa-kg", type=Path, default=REPO_ROOT / "data/kg_sa_audited.json.gz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    _base_a = str(args.data_dir) if (args.data_dir / "sa_public_ext14_pack.json.gz").is_file() else str(args.ck_dir)
    _base_b = str(args.eval_dir) if (args.data_dir / "sa_public_ext14_pack.json.gz").is_file() else str(args.v6_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("cpu", "sa_ldo_and_zs", "all"):
        run_sa_cpu_parts(args)
    if args.stage == "sa_ldo_and_zs":
        base = (_base_a, _base_b, str(args.sa_kg), str(args.out_dir))
        ldo_tasks = [
            ("sa_leave_det_out", "ermB", ["erm(B)"], ["clindamycin", "erythromycin"], *base),
            ("sa_leave_det_out", "lnu_lsa", ["lnu(A)", "lnu(B)", "lnu(G)", "lsa(E)"], ["clindamycin"], *base),
            ("sa_leave_det_out", "fus_family", ["fusC", "fusB", "fusA_L461K", "fusA_H457Q", "fusA_L461S"], ["fusidic_acid"], *base),
            ("sa_leave_det_out", "tetL", ["tet(L)"], ["tetracycline"], *base),
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            done = pool.map(_run_sa_gpu_worker, ldo_tasks)
        print(f"[SA-GPU:sa_ldo_and_zs] Completed all {len(done)} tasks!", flush=True)
        return
    if args.stage == "sa_lc_mono_parallel":
        base = (str(args.ck_dir), str(args.v6_dir), str(args.sa_kg), str(args.out_dir))
        pts = []
        # Largest N first so parallel workers balance cleanly without long-tail idle GPU!
        for n_sub in (1750, 1000, 500, 250, 100, 50):
            for rep in range(1 if n_sub == 1750 else 3):
                pts.append(("sa_lc_neural_point", "audited_causamr_monotone", "mechanistic_full", True, True, False, n_sub, rep, *base))
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            done = pool.map(_run_sa_gpu_worker, pts)
        lc_res = defaultdict(list)
        for n_str, _rep, rec in sorted(done, key=lambda x: (int(x[0]), x[1])):
            lc_res[n_str].append(rec)
        out_p = args.out_dir / "sa_lc_audited_causamr_monotone.json"
        out_p.write_text(json.dumps({"arm": "audited_causamr_monotone", "lc": dict(lc_res)}, indent=2))
        print(f"[SA-GPU:sa_lc_mono_parallel] Saved {out_p}", flush=True)
        return

    if args.stage in ("gpu", "gpu_part2", "sa_lc_only", "all"):
        base = (str(args.ck_dir), str(args.v6_dir), str(args.sa_kg), str(args.out_dir))
        lc_tasks = [
            ("sa_lc_neural", "audited_causamr_monotone", "mechanistic_full", True, True, False, *base),
            ("sa_lc_neural", "audited_graph_only", "mechanistic_full", False, False, False, *base),
            ("sa_lc_neural", "null_kg_sym", "mechanistic_no_kg", False, False, True, *base),
        ]
        part2_tasks = [
            *lc_tasks,
            ("sa_leave_det_out", "ermB", ["erm(B)"], ["clindamycin", "erythromycin"], *base),
            ("sa_leave_det_out", "lnu_lsa", ["lnu(A)", "lnu(B)", "lnu(G)", "lsa(E)"], ["clindamycin"], *base),
            ("sa_leave_det_out", "fus_family", ["fusC", "fusB", "fusA_L461K", "fusA_H457Q", "fusA_L461S"], ["fusidic_acid"], *base),
            ("sa_leave_det_out", "tetL", ["tet(L)"], ["tetracycline"], *base),
        ]
        if args.stage == "sa_lc_only":
            tasks = lc_tasks
        elif args.stage == "gpu_part2":
            tasks = part2_tasks
        else:
            tasks = [
                ("audited_arm", "v9_sio_do_audited_monotone_cal", "mechanistic_full", True, True, False, 0, *base),
                ("audited_arm", "v9_sio_kg_only_audited_no_curated_cal", "mechanistic_no_curated", False, False, False, 0, *base),
                ("audited_arm", "v9_sio_do_audited_monotone_no_curated_cal", "mechanistic_no_curated", True, True, False, 0, *base),
                *[("audited_arm", f"v9_sio_kg_only_audited_shuffled_s{sd}_cal", "mechanistic_shuffled", False, False, False, sd, *base) for sd in range(5)],
                *[("audited_arm", f"v9_sio_kg_only_audited_no_curated_shuffled_s{sd}_cal", "mechanistic_shuffled", False, False, True, 100 + sd, *base) for sd in range(5)],
                *part2_tasks,
            ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            done = pool.map(_run_sa_gpu_worker, tasks)
        print(f"[SA-GPU:{args.stage}] Completed all {len(done)} tasks!", flush=True)


if __name__ == "__main__":
    main()

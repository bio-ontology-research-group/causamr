#!/usr/bin/env python3
"""Round 10 ORIX companion experiments (R10.4, R10.5, R10.6):
  --stage cpu (~30s):
      1. Replays exact 5-fold CV `baseline_l2_logistic` (C=1.0, max_iter=300, lbfgs,
         vocab count >= 5, matching causamr/benchmark_tb_cryptic.py:390-420) across all
         38,422 CRyPTIC M. tuberculosis isolates x 16 drugs and exports lossless float64
         probabilities (`r10_tb_l2_lr_preds.json.gz`) for archival in `tb_cryptic_eval.json.gz`.
      2. Audits whether any of the 5 withdrawn SIO--ARO class bridges appear in the TB or PA
         v9 KGs (`sio_owl_v9/mechanistic-{tb,pa}-kg-v9-sio.json`), and lists ubiquitous
         training-cohort PAO1 missense polymorphisms (`train_freq >= 0.25`) in PA CV-1387.
  --stage gpu (~4-5 min on 1 GPU, 3 parallel workers):
      1. `v9_sio_do_audited_sio_cal` (R10.4): Full CausAMR+circuit trained on the prose-audited
         SIO--ARO SA KG (`sio_owl_v9_r9/mechanistic-sa-kg-v9-sio.json`) and scored on Public,
         Saudi PRJEB59751, and 5-study external SA (pairing with `v9_sio_kg_only_audited_sio_cal`).
      2. `pa_polyfilt_full` & `pa_polyfilt_no_curated` (R10.5): Exploratory 312-role PA circuit
         sensitivity masking ubiquitous non-LoF PAO1 missense polymorphisms (`train_freq >= 0.25`
         computed strictly from training-fold features, zero labels, zero external genomes) on
         both PA CV-1387 (5-fold CV) and external PA-405 (leaving `pa-ext-lock-v1` untouched).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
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
    PA_TAXON,
    SA_TAXON,
    fit_temperature,
    forward_batch,
    predict_fp64,
    set_seed,
)
from causamr.do_intervention import _LOF_RE
from causamr.evaluate_saudi_v8_v9_locked import extract_saudi_events
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples
from causamr.owl_circuit_compiler import compile_circuits_from_owl

CK = Path(os.environ.get("CAUSAMR_CK_DIR", "."))
V6 = Path(os.environ.get("CAUSAMR_V6_DIR", "."))


def load_elk_pairs(gz_path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0].startswith("http") and parts[1].startswith("http"):
                pairs.add((parts[0], parts[1]))
    return pairs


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


def _add_sa_aliases(pm: dict) -> dict:
    if "cotrimoxazole" not in pm and "trimethoprim" in pm:
        pm["cotrimoxazole"] = dict(pm["trimethoprim"])
    if "methicillin" not in pm and "oxacillin" in pm:
        pm["methicillin"] = dict(pm["oxacillin"])
    return pm


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def find_ubiquitous_pao1_missense(
    sample_events: dict,
    train_gids: list[str],
    min_frac: float = 0.25,
    exclude_genes: set[str] | None = None,
) -> list[str]:
    """Identify ubiquitous non-LoF PAO1_VAR missense polymorphisms strictly from training genomes
    (ZERO phenotype labels, ZERO external genomes), excluding canonical drug-target genes
    (e.g. gyrA, parC, parE, ftsI) where high-frequency missense variants can represent
    clonally expanded target-site resistance mutations."""
    n_tr = max(1, len(train_gids))
    excl = set(exclude_genes or ())
    cnt: Counter[str] = Counter()
    for g in train_gids:
        seen = set()
        for ev in sample_events[g]:
            feat = str(ev.get("feature") or "")
            if not feat.startswith("PAO1_VAR:"):
                continue
            rest = feat.split(":", 1)[1]
            gene, mut = rest.split("|", 1) if "|" in rest else (rest, "")
            if gene in excl:
                continue
            sub = str(ev.get("subtype") or "").upper()
            if sub == "POINT_DISRUPT" or _LOF_RE.search(mut):
                continue
            seen.add(feat)
        for feat in seen:
            cnt[feat] += 1
    return sorted(f for f, c in cnt.items() if (c / n_tr) >= min_frac)


def run_stage_cpu(args):
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression

    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export exact 5-fold CV TB baseline_l2_logistic (matching benchmark_tb_cryptic.py:390-420)
    print("[R10 CPU] Loading TB CRyPTIC pack and replaying 5-fold CV baseline_l2_logistic...", flush=True)
    with gzip.open(CK / "tb/tb_cryptic_pack.json.gz", "rt", encoding="utf-8") as f:
        pack = json.load(f)
    sids = sorted(pack["sample_events"].keys())
    active_drugs = list(pack["drug_codes"])
    feat_cnt: dict[str, int] = defaultdict(int)
    for s in sids:
        for e in pack["sample_events"][s]:
            feat_cnt[e["feature"]] += 1
    vocab = sorted(f for f, c in feat_cnt.items() if c >= 5)
    vidx = {f: i for i, f in enumerate(vocab)}
    s_to_row = {s: i for i, s in enumerate(sids)}
    rows_i, cols_i = [], []
    for i, s in enumerate(sids):
        for e in pack["sample_events"][s]:
            j = vidx.get(e["feature"])
            if j is not None:
                rows_i.append(i)
                cols_i.append(j)
    X_csr = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(len(sids), len(vocab)))

    lr_preds: dict[str, dict[str, float]] = {d: {} for d in active_drugs}
    per_drug_brier = {}
    for d in active_drugs:
        ys_d, ps_d = [], []
        for outer in range(5):
            tr_idx = [s_to_row[s] for s in sids if pack["fold_of"][s] != outer and d in pack["labels"][s]]
            te_idx = [s_to_row[s] for s in sids if pack["fold_of"][s] == outer and d in pack["labels"][s]]
            ytr = np.array([1 if pack["labels"][sids[i]][d] == "R" else 0 for i in tr_idx], dtype=np.int32)
            if len(np.unique(ytr)) < 2:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(X_csr[tr_idx], ytr)
            pr = clf.predict_proba(X_csr[te_idx])[:, 1].astype(np.float64)
            for idx_s, pv in zip(te_idx, pr):
                sid = sids[idx_s]
                lr_preds[d][sid] = float(pv)
                ys_d.append(1.0 if pack["labels"][sid][d] == "R" else 0.0)
                ps_d.append(float(pv))
        per_drug_brier[d] = round(float(np.mean((np.asarray(ps_d) - np.asarray(ys_d)) ** 2)), 6)
    macro_b = float(np.mean(list(per_drug_brier.values())))
    print(f"[R10 CPU] TB baseline_l2_logistic 16D macro Brier = {macro_b:.5f} (vocab={len(vocab)}, {time.monotonic()-t0:.1f}s)", flush=True)

    tb_out = out_dir / "r10_tb_l2_lr_preds.json.gz"
    with gzip.open(tb_out, "wt", encoding="utf-8") as f:
        json.dump(
            {
                "schema": "causamr-r10-tb-l2-lr-v1",
                "n_isolates": len(sids),
                "n_vocab": len(vocab),
                "macro_brier_16d": round(macro_b, 6),
                "per_drug_brier": per_drug_brier,
                "probs": lr_preds,
            },
            f,
        )

    # 2. Audit TB/PA v9 KGs for the 5 withdrawn bridges + list CV-1387 ubiquitous PAO1 missense variants
    withdrawn_sio = {
        "http://semanticscience.org/resource/SIO_010497",
        "http://semanticscience.org/resource/SIO_000562",
        "http://semanticscience.org/resource/SIO_010036",
    }
    kg_audit = {}
    for pk in ("sa", "tb", "pa"):
        p_kg = CK / f"sio_owl_v9/mechanistic-{pk}-kg-v9-sio.json"
        if not p_kg.is_file():
            continue
        kg = json.loads(p_kg.read_text())
        sio_edges = [e for e in kg.get("edges", []) if e.get("relation") == "sio_type" or "SIO_" in str(e.get("target", ""))]
        hit_withdrawn = Counter(str(e.get("target", "")) for e in sio_edges if str(e.get("target", "")) in withdrawn_sio)
        kg_audit[pk] = {
            "n_nodes": len(kg.get("nodes", [])),
            "n_edges": len(kg.get("edges", [])),
            "n_sio_target_edges": len(sio_edges),
            "withdrawn_sio_target_counts": dict(hit_withdrawn),
        }

    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt", encoding="utf-8") as f:
        pa_pack = json.load(f)
    pa_gids = list(pa_pack["gids"])
    ubiq_25 = find_ubiquitous_pao1_missense(pa_pack["sample_events"], pa_gids, min_frac=0.25)
    print(f"[R10 CPU] PA CV-1387 ubiquitous non-LoF PAO1_VAR (>=25%): {len(ubiq_25)} variants -> {ubiq_25}", flush=True)
    print(f"[R10 CPU] KG bridge audit: {json.dumps(kg_audit)}", flush=True)
    (out_dir / "r10_cpu_audit.json").write_text(
        json.dumps(
            {
                "tb_l2_lr_macro_brier_16d": round(macro_b, 6),
                "kg_bridge_audit": kg_audit,
                "pa_cv1387_ubiquitous_pao1_missense_ge25pct": ubiq_25,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"[R10 CPU] DONE in {time.monotonic()-t0:.1f}s -> {tb_out}", flush=True)


def _train_model_gpu(prior, tr_samples, va_samples, n_drugs, lr, epochs, seed, device, select_best=True, batch_size=128):
    set_seed(seed)
    feats = sorted({e["feature"] for s in tr_samples for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    va_b = batch_to_device(encode_samples(va_samples, prior, raw_vocab), device) if va_samples else None
    rng = random.Random(seed)
    best_b, best_ep, best_vl, best_st = float("inf"), epochs, None, None

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_samples)))
        rng.shuffle(order)
        for st in range(0, len(tr_samples), batch_size):
            b = batch_to_device(encode_samples([tr_samples[i] for i in order[st : st + batch_size]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            losses = [
                F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                for d in range(n_drugs)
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
            mb = float(np.mean([float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(n_drugs) if ym[:, d].sum() > 0]))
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


def _worker_task(spec):
    kind = spec["kind"]
    out_dir = Path(spec["out_dir"])
    t0 = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if kind == "sa_do_audited":
        kg_obj, kg_sha = load_mechanistic_kg(Path(spec["kg_path"]))
        subtypes_map = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_obj["nodes"] if n["kind"] == "feature"}
        pack = json.loads((V6 / "saudi-external/public-models/sa-public-ext14-pack.json").read_text())
        pub_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_public_eval.json.gz", "rt").read())
        sau_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_saudi_eval.json.gz", "rt").read())
        bl_arch = json.loads(gzip.open(CK / "ismb2027/audit/eval_archive/sa_blinded_external_eval.json.gz", "rt").read())
        pub_ids, sau_ids, bl_ids = list(pub_arch["qc_ids"]), list(sau_arch["eval_ids"]), list(bl_arch["qc_ids"])
        pub_raw = json.loads((V6 / "public-benchmarks/features/pub_heldout_amrfinder_features.json").read_text())
        sau_raw = json.loads((V6 / "saudi-external/features/saudi_amrfinder_features.json").read_text())
        bl_raw = json.loads((CK / "ismb2027/audit/blinded_external/packed/blinded_amrfinder_features.json").read_text())
        pub_evs = {g: _extract_pub_events(pub_raw[g]) for g in pub_ids}
        sau_evs = {g: extract_saudi_events(sau_raw[g], subtypes_map) for g in sau_ids}
        bl_evs = {g: extract_saudi_events(bl_raw[g], subtypes_map) for g in bl_ids}

        drug_names, drug_iris = list(pack["drug_names"]), list(pack["drugs"])
        all_labels = pack["all_public_labels"]
        all_ids = sorted(pack["sample_events"].keys())
        prior = compile_kg_prior(kg_obj, drug_iris, mode="mechanistic_full", taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=True)

        best_cv, best_lr, best_ep, best_oof = float("inf"), 0.005, 25, None
        for lr in (0.002, 0.005, 0.01):
            fbs, eps, oof_m = [], [], {}
            for fn in sorted(pack["folds"]):
                fp = pack["folds"][fn]
                tr_s = [{"events": pack["sample_events"][s], "labels": all_labels.get(s, {})} for s in fp["dev_ids"]]
                va_s = [{"events": pack["sample_events"][s], "labels": all_labels.get(s, {})} for s in fp["test_ids_features_only"]]
                res = _train_model_gpu(prior, tr_s, va_s, len(drug_iris), lr, 45, 0, device, True)
                eps.append(res["best_epoch"])
                fbs.append(res["best_brier"])
                for i, sid in enumerate(fp["test_ids_features_only"]):
                    oof_m[sid] = res["val_logits"][i]
            mb = float(np.mean(fbs))
            if mb < best_cv:
                best_cv, best_lr, best_ep, best_oof = mb, lr, max(12, int(round(float(np.median(eps))))), oof_m

        temps = {}
        for di, (dn, diri) in enumerate(zip(drug_names, drug_iris)):
            zs, ys = [], []
            for sid in all_ids:
                lbl = all_labels.get(sid, {}).get(diri)
                if sid in best_oof and lbl in ("R", "S"):
                    zs.append(float(best_oof[sid][di]))
                    ys.append(1.0 if lbl == "R" else 0.0)
            temps[dn] = round(fit_temperature(np.array(zs), np.array(ys)) if len(ys) >= 20 else 1.0, 6)

        tr_full = [{"events": pack["sample_events"][s], "labels": all_labels.get(s, {})} for s in all_ids]
        ckpts = []
        for sd in (0, 1, 2):
            res = _train_model_gpu(prior, tr_full, None, len(drug_iris), best_lr, best_ep, sd, device, False)
            ckpts.append({"raw_vocab": res["raw_vocab"], "state_dict": res["state_dict"]})

        def _score(ids, evs):
            samps = [{"events": evs[g]} for g in ids]
            z = sum(predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], samps) for ck in ckpts) / len(ckpts)
            cal = {d: {} for d in drug_names}
            for di, dn in enumerate(drug_names):
                pc = _sigmoid_np(z[:, di] / temps[dn])
                for i, gid in enumerate(ids):
                    cal[dn][gid] = float(pc[i])
            return _add_sa_aliases(cal)

        res_out = {
            "arm_name": "v9_sio_do_audited_sio_cal",
            "kg_sha256": kg_sha,
            "selected_lr": best_lr,
            "selected_epochs": best_ep,
            "best_cv_brier": round(best_cv, 6),
            "temperatures": temps,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "public_cal": _score(pub_ids, pub_evs),
            "saudi_cal": _score(sau_ids, sau_evs),
            "blinded_cal": _score(bl_ids, bl_evs),
        }
        with gzip.open(out_dir / "sa_do_audited.json.gz", "wt", encoding="utf-8") as f:
            json.dump(res_out, f)
        print(f"[R10 GPU] v9_sio_do_audited_sio_cal CV={best_cv:.5f} lr={best_lr} ep={best_ep} ({res_out['elapsed_s']}s)", flush=True)
        return "sa_do_audited"

    elif kind.startswith("pa_polyfilt_"):
        mode = spec["mode"]
        arm_name = spec["arm_name"]
        ofn_path = Path(spec["owl_dir"]) / "nelly-amr-sio-mechanistic.ofn"
        pairs = load_elk_pairs(Path(spec["owl_audit_dir"]) / "elk_subclass_pairs.tsv.gz")
        circ_full, _ = compile_circuits_from_owl(ofn_path, pairs, include_chain_roles=True)
        kg_pa_base, kg_sha = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
        # Normalize slash drug aliases in compiled PA circuit to match PA pack keys
        alias_map = {
            "piperacillin_tazobactam": "piperacillin/tazobactam",
            "ceftolozane_tazobactam": "ceftolozane/tazobactam",
            "ceftazidime_avibactam": "ceftazidime/avibactam",
        }
        pa_cc = copy.deepcopy(circ_full["pa"])
        pa_cc["taxon"] = kg_pa_base["causal_circuit"]["taxon"]
        pa_cc["drugs"] = {alias_map.get(k, k): v for k, v in pa_cc["drugs"].items()}
        pa_cc["per_drug_roles"] = {alias_map.get(k, k): v for k, v in pa_cc["per_drug_roles"].items()}
        for cx in pa_cc.get("complexes", {}).values():
            cx["drugs"] = [alias_map.get(d, d) for d in cx.get("drugs", [])]
        for ci in pa_cc.get("chromosomal_inactivators", {}).values():
            ci["drugs"] = [alias_map.get(d, d) for d in ci.get("drugs", [])]
        kg_pa = dict(kg_pa_base)
        kg_pa["causal_circuit"] = pa_cc

        with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt", encoding="utf-8") as f:
            pa_pack = json.load(f)
        ext_pack = json.loads(gzip.open(CK / "ismb2027/audit/pa_external/pa_external_features.json.gz", "rt").read())
        pa_drugs = list(pa_pack["drug_order"])
        pa_gids = list(pa_pack["gids"])
        ext_gids = list(ext_pack["qc_pass_ids"])
        drug_iri_map = pa_cc["drugs"]
        pa_drug_iris = [drug_iri_map[d] for d in pa_drugs]
        cv_labels_iri = {g: {drug_iri_map[d]: v for d, v in pa_pack["labels"][g].items() if d in drug_iri_map} for g in pa_gids}
        fold_of = pa_pack["fold_of"]
        pa_target_genes = {
            g for r in pa_cc.get("per_drug_roles", {}).values() for g in r.get("target", [])
        }

        # 1. Strict fold-internal 5-fold CV on PA-1387 (non-target PAO1_VAR >= 25% computed ONLY inside training folds!)
        oof_probs = {d: {} for d in pa_drugs}
        for outer in range(5):
            tr_g = [g for g in pa_gids if fold_of[g] != outer]
            te_g = [g for g in pa_gids if fold_of[g] == outer]
            benign_tr = find_ubiquitous_pao1_missense(pa_pack["sample_events"], tr_g, min_frac=0.25, exclude_genes=pa_target_genes)
            prior = compile_kg_prior(kg_pa, pa_drug_iris, mode=mode, taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True)
            prior["do_circuit_spec"]["benign_pao1_variants"] = benign_tr
            in_val_fold = (outer + 1) % 5
            in_tr = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in tr_g if fold_of[g] != in_val_fold]
            in_va = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in tr_g if fold_of[g] == in_val_fold]
            best_lr, best_ep, best_ib = 0.003, 25, float("inf")
            for lr in (0.003, 0.008):
                r = _train_model_gpu(prior, in_tr, in_va, len(pa_drugs), lr, 35, 0, device, True)
                if r["best_brier"] < best_ib:
                    best_ib, best_lr, best_ep = r["best_brier"], lr, max(10, r["best_epoch"])
            tr_all = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in tr_g]
            te_s = [{"events": pa_pack["sample_events"][g]} for g in te_g]
            z_acc = np.zeros((len(te_g), len(pa_drugs)), dtype=np.float64)
            for sd in (0, 1, 2):
                r = _train_model_gpu(prior, tr_all, None, len(pa_drugs), best_lr, best_ep, sd, device, False)
                z_acc += predict_fp64(r["state_dict"], prior, r["raw_vocab"], te_s)
            p_te = _sigmoid_np(z_acc / 3.0)
            for i, g in enumerate(te_g):
                for di, d in enumerate(pa_drugs):
                    oof_probs[d][g] = float(p_te[i, di])

        # 2. Frozen CV-1387 -> External PA-405 (non-target PAO1_VAR >= 25% computed ONLY on CV-1387, ZERO external info!)
        benign_cv = find_ubiquitous_pao1_missense(pa_pack["sample_events"], pa_gids, min_frac=0.25, exclude_genes=pa_target_genes)
        prior_ext = compile_kg_prior(kg_pa, pa_drug_iris, mode=mode, taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=True)
        prior_ext["do_circuit_spec"]["benign_pao1_variants"] = benign_cv
        in_tr0 = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] != 0]
        in_va0 = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids if fold_of[g] == 0]
        best_lr, best_ep, best_ib = 0.003, 25, float("inf")
        for lr in (0.003, 0.008):
            r = _train_model_gpu(prior_ext, in_tr0, in_va0, len(pa_drugs), lr, 35, 0, device, True)
            if r["best_brier"] < best_ib:
                best_ib, best_lr, best_ep = r["best_brier"], lr, max(10, r["best_epoch"])
        tr_all_cv = [{"events": pa_pack["sample_events"][g], "labels": cv_labels_iri[g]} for g in pa_gids]
        ext_s = [{"events": ext_pack["sample_events"][g]} for g in ext_gids]
        z_ext = np.zeros((len(ext_gids), len(pa_drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            r = _train_model_gpu(prior_ext, tr_all_cv, None, len(pa_drugs), best_lr, best_ep, sd, device, False)
            z_ext += predict_fp64(r["state_dict"], prior_ext, r["raw_vocab"], ext_s)
        p_ext = _sigmoid_np(z_ext / 3.0)
        ext_probs = {d: {g: float(p_ext[i, di]) for i, g in enumerate(ext_gids)} for di, d in enumerate(pa_drugs)}

        res_out = {
            "arm_name": arm_name,
            "mode": mode,
            "benign_pao1_variants_cv1387": benign_cv,
            "n_benign_masked_cv1387": len(benign_cv),
            "ext_lr": best_lr,
            "ext_epochs": best_ep,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "cv_oof_probs": oof_probs,
            "ext_probs": ext_probs,
        }
        with gzip.open(out_dir / f"{arm_name}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(res_out, f)
        print(f"[R10 GPU] {arm_name} masked={len(benign_cv)} lr={best_lr} ep={best_ep} ({res_out['elapsed_s']}s)", flush=True)
        return arm_name


def run_stage_gpu(args):
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        {"kind": "sa_do_audited", "kg_path": str(Path(args.owl_out_dir) / "mechanistic-sa-kg-v9-sio.json"), "out_dir": str(out_dir)},
        {"kind": "pa_polyfilt_full", "arm_name": "v9_sio_do_full_r10_polyfilt", "mode": "mechanistic_full", "owl_dir": str(args.owl_out_dir), "owl_audit_dir": str(args.owl_audit_dir), "out_dir": str(out_dir)},
        {"kind": "pa_polyfilt_nc", "arm_name": "v9_sio_do_no_curated_r10_polyfilt", "mode": "mechanistic_no_curated", "owl_dir": str(args.owl_out_dir), "owl_audit_dir": str(args.owl_audit_dir), "out_dir": str(out_dir)},
    ]
    print(f"[R10 GPU] Launching {len(jobs)} parallel workers on GPU...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(jobs)) as pool:
        done = pool.map(_worker_task, jobs)
    bundle = {
        "schema": "causamr-r10-sa-audited-and-pa-polyfilt-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "sa_do_audited": json.loads(gzip.open(out_dir / "sa_do_audited.json.gz", "rt").read()),
        "pa_polyfilt_full": json.loads(gzip.open(out_dir / "v9_sio_do_full_r10_polyfilt.json.gz", "rt").read()),
        "pa_polyfilt_no_curated": json.loads(gzip.open(out_dir / "v9_sio_do_no_curated_r10_polyfilt.json.gz", "rt").read()),
    }
    out_gz = out_dir / "r10_gpu_results.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"[R10 GPU] ALL {len(done)} ARMS COMPLETE in {bundle['elapsed_s']}s -> {out_gz}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--out-dir", type=Path, default=CK / "ismb2027/audit/r10_orix")
    ap.add_argument("--owl-out-dir", type=Path, default=CK / "sio_owl_v9_r9")
    ap.add_argument("--owl-audit-dir", type=Path, default=CK / "ismb2027/audit/r9_owl_audit")
    args = ap.parse_args()
    if args.stage == "cpu":
        run_stage_cpu(args)
    else:
        run_stage_gpu(args)


if __name__ == "__main__":
    main()

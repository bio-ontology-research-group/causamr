#!/usr/bin/env python3
"""Strictly fold-internal yeast benchmark (fixes R2.2 completely).

Retrains ALL models (v8_mechanistic_full, v8_mechanistic_no_kg, baseline_rf)
strictly on fold-internal 75th-percentile growth cutoffs (outer cutoff fitted
only on outer dev; inner LR/epoch cutoff fitted only on inner train).
Pre-encodes sample features once per fold (mathematically identical batches to
benchmark_fungi.py, ~20x faster) and parallelizes across (mode, outer_fold)
workers on cpu-only.
"""
import gzip
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier

CK = Path("/mnt/data/u/hohndor/project-nelly/cross-kingdom")
OUT = CK / "ismb2027/audit"
sys.path.insert(0, str(CK / "code"))
sys.path.insert(0, str(CK / "ismb2027/scripts"))


def pre_encode_sample(sample: dict, prior: dict, raw_vocab: dict):
    from common.knowledge.neural.mechanistic.model import (
        FEATURE_CHANNELS,
        PHI_DIM,
        SUBTYPES,
        _resolve_feature_channels,
        _resolve_feature_phi,
    )
    subtype_to_idx = {s: i for i, s in enumerate(SUBTYPES)}
    num_drugs = len(prior["drug_iris"])
    phi_dim = int(prior.get("phi_dim", PHI_DIM))
    feat_chan_names = tuple(prior.get("feature_channel_names", FEATURE_CHANNELS))
    zero_phi = np.zeros((num_drugs, phi_dim), dtype=np.float32)

    evs = sample["events"]
    raw_ids, subtype_ids, qual_feats, phi_rows = [], [], [], []
    chan_lists = {ch: [] for ch in feat_chan_names}
    for ev in evs:
        feat = ev["feature"]
        raw_ids.append(raw_vocab.get(feat, 0))
        st = ev.get("subtype") or prior["feature_subtypes"].get(feat, "UNKNOWN")
        subtype_ids.append(subtype_to_idx.get(st, 0))
        ident = float(ev.get("identity", 100.0)) / 100.0
        cov = float(ev.get("coverage", 100.0)) / 100.0
        method = str(ev.get("method", "")).upper()
        is_exact = 1.0 if ("EXACT" in method or "ALLELE" in method) else 0.0
        is_point = 1.0 if ("POINT" in method or st in ("POINT", "POINT_DISRUPT")) else 0.0
        qual_feats.append([ident, cov, is_exact, is_point])
        fch = _resolve_feature_channels(prior, feat)
        for ch in feat_chan_names:
            chan_lists[ch].append(fch[ch] if fch is not None else [])
        phi_rows.append(_resolve_feature_phi(prior, feat, zero_phi))

    y = np.zeros(num_drugs, dtype=np.float32)
    ymask = np.zeros(num_drugs, dtype=bool)
    if "labels" in sample:
        lbls = sample["labels"]
        for d_idx, diri in enumerate(prior["drug_iris"]):
            val = lbls.get(diri)
            if val in ("R", "S"):
                y[d_idx] = 1.0 if val == "R" else 0.0
                ymask[d_idx] = True
    return {
        "n_ev": len(evs),
        "raw_ids": np.array(raw_ids, dtype=np.int64),
        "subtype_ids": np.array(subtype_ids, dtype=np.int64),
        "qual_feats": np.array(qual_feats, dtype=np.float32).reshape(-1, 4),
        "chan_lists": chan_lists,
        "phi_rows": np.stack(phi_rows, axis=0) if phi_rows else np.zeros((0, num_drugs, phi_dim), dtype=np.float32),
        "y": y,
        "ymask": ymask,
    }


def collate_pre(pre_list: list, feat_chan_names: tuple, num_drugs: int, phi_dim: int):
    batch_size = len(pre_list)
    max_len = max((max(1, p["n_ev"]) for p in pre_list), default=1)
    valid_mask = np.zeros((batch_size, max_len), dtype=bool)
    ev_sample, ev_slot = [], []
    for b_idx, p in enumerate(pre_list):
        nev = p["n_ev"]
        if nev == 0:
            valid_mask[b_idx, 0] = True
        else:
            valid_mask[b_idx, :nev] = True
            ev_sample.append(np.full(nev, b_idx, dtype=np.int64))
            ev_slot.append(np.arange(nev, dtype=np.int64))
    raw_ids = np.concatenate([p["raw_ids"] for p in pre_list]) if ev_sample else np.zeros(0, dtype=np.int64)
    subtype_ids = np.concatenate([p["subtype_ids"] for p in pre_list]) if ev_sample else np.zeros(0, dtype=np.int64)
    qual_feats = np.concatenate([p["qual_feats"] for p in pre_list], axis=0) if ev_sample else np.zeros((0, 4), dtype=np.float32)
    phi_tensor = np.concatenate([p["phi_rows"] for p in pre_list], axis=0) if ev_sample else np.zeros((0, num_drugs, phi_dim), dtype=np.float32)
    chan_bags = {}
    for ch in feat_chan_names:
        flat, offsets = [], [0]
        for p in pre_list:
            for lst in p["chan_lists"][ch]:
                flat.extend(lst)
                offsets.append(len(flat))
        chan_bags[ch] = (torch.tensor(flat, dtype=torch.long), torch.tensor(offsets, dtype=torch.long))
    return {
        "raw_ids": torch.from_numpy(raw_ids),
        "subtype_ids": torch.from_numpy(subtype_ids),
        "qual_feats": torch.from_numpy(qual_feats),
        "event_sample": torch.from_numpy(np.concatenate(ev_sample) if ev_sample else np.zeros(0, dtype=np.int64)),
        "event_slot": torch.from_numpy(np.concatenate(ev_slot) if ev_slot else np.zeros(0, dtype=np.int64)),
        "valid_mask": torch.from_numpy(valid_mask),
        "chan_bags": chan_bags,
        "event_phi": torch.from_numpy(phi_tensor),
        "y": torch.from_numpy(np.stack([p["y"] for p in pre_list], axis=0)),
        "ymask": torch.from_numpy(np.stack([p["ymask"] for p in pre_list], axis=0)),
    }


def train_fold_fast(prior, tr_s, va_s, lr, epochs, seed, select_best_epoch: bool = False):
    from common.knowledge.neural.mechanistic.model import FEATURE_CHANNELS, PHI_DIM, MechanisticPairedModel
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    feat_chan_names = tuple(prior.get("feature_channel_names", FEATURE_CHANNELS))
    num_drugs = len(prior["drug_iris"])
    phi_dim = int(prior.get("phi_dim", PHI_DIM))

    tr_pre = [pre_encode_sample(s, prior, raw_vocab) for s in tr_s]
    va_b = collate_pre([pre_encode_sample(s, prior, raw_vocab) for s in va_s], feat_chan_names, num_drugs, phi_dim)

    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.3, raw_dropout=0.4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    rng = random.Random(seed)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_pre)))
        rng.shuffle(order)
        for st in range(0, len(tr_pre), 64):
            b = collate_pre([tr_pre[i] for i in order[st:st + 64]], feat_chan_names, num_drugs, phi_dim)
            opt.zero_grad(set_to_none=True)
            logits = model(b["raw_ids"], b["subtype_ids"], b["qual_feats"], b["event_sample"], b["event_slot"], b["valid_mask"], b["chan_bags"], b["event_phi"])
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d]) for d in range(num_drugs) if b["ymask"][:, d].any()]
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if select_best_epoch:
            model.eval()
            with torch.no_grad():
                vl = model(va_b["raw_ids"], va_b["subtype_ids"], va_b["qual_feats"], va_b["event_sample"], va_b["event_slot"], va_b["valid_mask"], va_b["chan_bags"], va_b["event_phi"])
                vp = torch.sigmoid(vl).numpy()
            y, ym = va_b["y"].numpy(), va_b["ymask"].numpy()
            mb = float(np.mean([float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(num_drugs) if ym[:, d].sum() > 0]))
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl.detach().numpy()
    if not select_best_epoch:
        model.eval()
        with torch.no_grad():
            vl = model(va_b["raw_ids"], va_b["subtype_ids"], va_b["qual_feats"], va_b["event_sample"], va_b["event_slot"], va_b["valid_mask"], va_b["chan_bags"], va_b["event_phi"])
        return None, epochs, vl.detach().numpy()
    return best_b, best_ep, best_vl


def fold_worker(args):
    mode, outer = args
    torch.set_num_threads(1)
    t0 = time.monotonic()
    pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    prior = torch.load(CK / "fungi/output/fungi_priors.pt", map_location="cpu", weights_only=False)["priors"][mode]
    strains, fold_of, drugs, diris, sevs = pack["strains"], pack["fold_of"], pack["drug_names"], pack["drug_iris"], pack["sample_events"]

    phenos = {}
    with gzip.open(CK / "fungi/raw/yeast1002/phenoMatrix_35ConditionsNormalizedByYPD.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            p = ln.strip().split("\t")
            phenos[p[0].strip()] = {c: float(v) for c, v in zip(hdr, p[1:]) if c in drugs and v not in ("NA", "", "NaN")}

    def mk_lbl(slist, cuts):
        return {s: {di: ("R" if phenos[s][d] >= cuts[d] else "S") for d, di in zip(drugs, diris) if d in phenos[s]} for s in slist}

    te = [s for s in strains if fold_of[s] == outer]
    dev = [s for s in strains if fold_of[s] != outer]
    in_val = [s for s in dev if fold_of[s] == (outer + 1) % 5]
    in_tr = [s for s in dev if fold_of[s] != (outer + 1) % 5]

    in_cuts = {d: float(np.percentile([phenos[s][d] for s in in_tr if d in phenos[s]], 75)) for d in drugs}
    in_tr_lbl, in_val_lbl = mk_lbl(in_tr, in_cuts), mk_lbl(in_val, in_cuts)

    best_lr, best_ep, best_ib = 0.003, 25, float("inf")
    for lr in (0.002, 0.005):
        ib, ep_sel, _ = train_fold_fast(
            prior,
            [{"events": sevs[s], "labels": in_tr_lbl[s]} for s in in_tr],
            [{"events": sevs[s], "labels": in_val_lbl[s]} for s in in_val],
            lr=lr, epochs=35, seed=0, select_best_epoch=True,
        )
        if ib < best_ib:
            best_ib, best_lr, best_ep = ib, lr, max(8, ep_sel)

    dev_cuts = {d: float(np.percentile([phenos[s][d] for s in dev if d in phenos[s]], 75)) for d in drugs}
    dev_lbl = mk_lbl(dev, dev_cuts)
    tr_s = [{"events": sevs[s], "labels": dev_lbl[s]} for s in dev]
    te_s = [{"events": sevs[s]} for s in te]
    acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
    for sd in (0, 1, 2):
        _, _, vl = train_fold_fast(prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, select_best_epoch=False)
        acc += vl.astype(np.float64)
    acc /= 3.0
    print(f"[Yeast worker] {mode} fold={outer} best_lr={best_lr} best_ep={best_ep} done in {time.monotonic() - t0:.1f}s", flush=True)
    return mode, outer, te, acc.tolist()


def main():
    from common.knowledge.neural.mechanistic.benchmark_fungi import FUNGI_DRUGS, load_fungamr
    from run_r2_remediation_audit import evaluate_strict_panel

    t0 = time.monotonic()
    pack = json.loads((CK / "fungi/output/fungi_pack.json").read_text())
    strains, fold_of, drugs, diris, sevs = pack["strains"], pack["fold_of"], pack["drug_names"], pack["drug_iris"], pack["sample_events"]

    # Reconstruct 797 SNP clades
    with gzip.open(CK / "fungi/raw/yeast1002/1011DistanceMatrixBasedOnSNPs.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        mat_names = [h.strip() for h in hdr[1:]] if len(hdr) > 1 else [h.strip() for h in hdr]
        dist_idx = {nm: i for i, nm in enumerate(mat_names)}
        rows = [[float(x) for x in ln.strip().split("\t")[1:]] for ln in f]
    D = np.array(rows, dtype=np.float32)
    parent = {s: s for s in strains}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, s1 in enumerate(strains):
        i1 = dist_idx[s1]
        for j in range(i + 1, len(strains)):
            s2 = strains[j]
            if D[i1, dist_idx[s2]] <= 0.04:
                ra, rb = find(s1), find(s2)
                if ra != rb:
                    parent[ra] = rb
    clusters = {s: find(s) for s in strains}

    phenos = {}
    with gzip.open(CK / "fungi/raw/yeast1002/phenoMatrix_35ConditionsNormalizedByYPD.tab.gz", "rt") as f:
        hdr = f.readline().strip().split("\t")
        for ln in f:
            p = ln.strip().split("\t")
            phenos[p[0].strip()] = {c: float(v) for c, v in zip(hdr, p[1:]) if c in drugs and v not in ("NA", "", "NaN")}

    outer_cuts = {}
    y_fold_int = {d: {} for d in drugs}
    label_diffs = label_tot = 0
    for outer in range(5):
        dev = [s for s in strains if fold_of[s] != outer]
        te = [s for s in strains if fold_of[s] == outer]
        cuts = {d: float(np.percentile([phenos[s][d] for s in dev if d in phenos[s]], 75)) for d in drugs}
        outer_cuts[outer] = cuts
        for d, di in zip(drugs, diris):
            for s in te:
                if d in phenos[s]:
                    lbl = 1.0 if phenos[s][d] >= cuts[d] else 0.0
                    y_fold_int[d][s] = lbl
                    orig = 1.0 if pack["sample_labels"][s][di] == "R" else 0.0
                    label_tot += 1
                    if lbl != orig:
                        label_diffs += 1

    # 10 parallel workers: 2 neural modes x 5 folds
    tasks = [(m, o) for m in ("mechanistic_full", "mechanistic_no_kg") for o in range(5)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=10) as pool:
        results = pool.map(fold_worker, tasks)

    neural_probs = {f"v8_{m}_fold_internal": {d: {} for d in drugs} for m in ("mechanistic_full", "mechanistic_no_kg")}
    for mode, outer, te, acc in results:
        for i, s in enumerate(te):
            for di, d in enumerate(drugs):
                neural_probs[f"v8_{mode}_fold_internal"][d][s] = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(acc[i][di]))))))

    # RF strictly fold-internal
    events_by_s = {s: [ev["feature"] for ev in sevs[s]] for s in strains}
    ev_list = sorted({e for es in events_by_s.values() for e in es})
    ev_idx = {e: i for i, e in enumerate(ev_list)}
    s_idx = {s: i for i, s in enumerate(strains)}
    X_all = np.zeros((len(strains), len(ev_list)), dtype=np.float32)
    for i, s in enumerate(strains):
        for e in events_by_s[s]:
            X_all[i, ev_idx[e]] = 1.0
    rf_fi = {d: {} for d in drugs}
    for d in drugs:
        for outer in range(5):
            tr_s = [s for s in strains if fold_of[s] != outer and d in phenos[s]]
            te_s = [s for s in strains if fold_of[s] == outer and d in phenos[s]]
            cut = outer_cuts[outer][d]
            ytr = np.array([1 if phenos[s][d] >= cut else 0 for s in tr_s])
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=8).fit(X_all[[s_idx[s] for s in tr_s]], ytr)
            for s, pv in zip(te_s, clf.predict_proba(X_all[[s_idx[s] for s in te_s]])[:, 1]):
                rf_fi[d][s] = float(pv)

    gene_drug_conf = load_fungamr(CK / "fungi/raw/FungAMR/FungAMR_070425.tsv")
    fung_unsigned, fung_pos_only = {d: {} for d in drugs}, {d: {} for d in drugs}
    for d in drugs:
        aliases = FUNGI_DRUGS[d][5]
        for s in strains:
            fung_unsigned[d][s] = 1.0 if any(any(al in gene_drug_conf.get(e.split(":", 1)[1], {}) for al in aliases) for e in events_by_s[s]) else 0.0
            fung_pos_only[d][s] = 1.0 if any(any(gene_drug_conf.get(e.split(":", 1)[1], {}).get(al, 0.0) > 0 for al in aliases) for e in events_by_s[s]) else 0.0

    probs = {
        "baseline_rf_fold_internal": rf_fi,
        "v8_mechanistic_no_kg_fold_internal": neural_probs["v8_mechanistic_no_kg_fold_internal"],
        "v8_mechanistic_full_fold_internal": neural_probs["v8_mechanistic_full_fold_internal"],
        "fungamr_positive_only_lookup": fung_pos_only,
        "fungamr_unsigned_lookup": fung_unsigned,
    }
    ev = evaluate_strict_panel(y_fold_int, probs, drugs, clusters, [
        ("baseline_rf_fold_internal", "v8_mechanistic_full_fold_internal"),
        ("baseline_rf_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
        ("v8_mechanistic_full_fold_internal", "v8_mechanistic_no_kg_fold_internal"),
    ], n_boot=20000)

    out = {
        "r2_2_yeast_true_fold_internal": {
            "label_diffs_global_vs_fold_internal": label_diffs,
            "label_total": label_tot,
            "membership_audit": {"n_input": len(strains), "n_assigned": len(clusters), "n_scored": len(strains), "n_clusters": len(set(clusters.values()))},
            "evaluation": ev,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "r2_yeast_fold_internal.json"
    out_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    arch_p = OUT / "eval_archive" / "yeast_fold_internal_eval.json.gz"
    arch_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(arch_p, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump({
            "cohort": "yeast_fold_internal",
            "drugs": drugs,
            "sids": strains,
            "clusters": {s: str(clusters[s]) for s in strains},
            "labels": y_fold_int,
            "probs": {m: {d: {s: round(float(pm[d][s]), 6) for s in y_fold_int[d]} for d in drugs} for m, pm in probs.items()},
        }, f, separators=(",", ":"), sort_keys=True)
    print(f"Wrote {out_p} and {arch_p} in {out['elapsed_s']}s: RF={ev['models']['baseline_rf_fold_internal']['macro_brier']} noKG={ev['models']['v8_mechanistic_no_kg_fold_internal']['macro_brier']} full={ev['models']['v8_mechanistic_full_fold_internal']['macro_brier']}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""R12 Clean 38-Locus Exact-ORF P. aeruginosa Experiments (100% canonical audited 312-role ontology):
  Rebuilds the PA v9 KG cleanly on `pa_pack_v2_cv1387.json.gz` (including all 11 efflux pump
  subunits + exact-ORF PAO1_LOF calls + fixed ARDaP v2 baseline) and runs strictly matched
  (`batch_size=64`, identical splits/seeds/LR grid, ZERO batch-size confounds!) evaluations on
  both 5-fold Mash-cluster CV (`n=1,387`) and external PA (`n=405`, historical `pa-ext-lock-v1`
  preserved separately and untouched!):
    1. Untrained zero-label OWL circuit (full vs asserted-only direct) vs CARD & fixed ARDaP v2.
    2. Complete canonical audited 312-role PA suite (5-fold CV + External 405):
       - `pa_v2_causamr_monotone_full` (strictly monotone drug-local circuit)
       - `pa_v2_causamr_full` (unrestricted decoder)
       - `pa_v2_graph_only_full`
       - `pa_v2_causamr_monotone_nc` (no curated)
       - `pa_v2_graph_only_nc` (no curated)
       - `pa_v2_asserted_circ_nc` (direct assertions only, Chains 1--6 removed)
       - `pa_v2_graph_shuffled_s{0..4}` (5 circuit-free shuffled KG seeds!)
       - `pa_v2_null_kg` (graph-free neural)
       - `pa_v2_l2_lr`, `pa_v2_rf`, `pa_v2_hgb` (matched 38-locus tabular ML)
       - `ardap_v2_fixed`, `card_rgi_filtered`
    3. Polymorphism-filtered sensitivity at IDENTICAL `batch_size=64` (fixing the R10 64-vs-128
       confound caught by Astra!).
    4. Low-label cluster-blocked learning curve (N = 100, 250, 500, 1000, 1387 -> External 405)
       comparing Untrained OWL circuit (N=0), CausAMR-Monotone, Graph-only, Null KG, L2-LR, RF.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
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
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from causamr.benchmark_v9_sio_do import PA_TAXON, forward_batch, predict_fp64, set_seed
from causamr.do_intervention import MechanisticDoCircuit, _LOF_RE, compile_do_circuit_spec, extract_sample_do_state
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples
from causamr.owl_circuit_compiler import compile_circuits_from_owl


def load_elk_pairs(gz_path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0].startswith("http") and parts[1].startswith("http"):
                pairs.add((parts[0], parts[1]))
    return pairs


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def build_asserted_only_circuit(full_circ: dict) -> dict:
    """Drop ONLY property-chain-derived roles (Chains 1-6) while retaining 100% of direct existential assertions
    (including chromosomal inactivator enzyme->drug assertions such as PA ampC->beta-lactams)."""
    c = copy.deepcopy(full_circ)
    c["complexes"] = {}
    for _enz, es in c.get("chromosomal_inactivators", {}).items():
        es["repressors"] = []
        es["activators"] = []
    c["porin_repressors"] = {}
    return c


def find_ubiquitous_pao1_missense(sample_events: dict, train_gids: list[str], min_frac: float = 0.25) -> list[str]:
    excl = {"gyrA", "gyrB", "parC", "parE", "ftsI", "fusA1"}
    cnt: Counter[str] = Counter()
    n_tr = max(1, len(train_gids))
    for g in train_gids:
        seen = set()
        for ev in sample_events[g]:
            ft = str(ev.get("feature") or "")
            if not ft.startswith("PAO1_VAR:"):
                continue
            rest = ft.split(":", 1)[1]
            gene, mut = rest.split("|", 1) if "|" in rest else (rest, "")
            if gene in excl:
                continue
            if str(ev.get("subtype") or "").upper() == "POINT_DISRUPT" or _LOF_RE.search(mut):
                continue
            seen.add(ft)
        for ft in seen:
            cnt[ft] += 1
    return sorted(f for f, c in cnt.items() if (c / n_tr) >= min_frac)


def _train_pa_one(
    prior: dict,
    tr_s: list[dict],
    va_s: list[dict],
    lr: float,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    batch_size: int = 64,
    select_best: bool = False,
    monotone_circuit_readout: bool = False,
):
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35,
        monotone_circuit_readout=monotone_circuit_readout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    # Always clear stale _do_state when prior changes
    tr_clean = [{"events": s["events"], "labels": s.get("labels", {})} for s in tr_s]
    va_clean = [{"events": s["events"], "labels": s.get("labels", {})} for s in va_s]
    va_b = batch_to_device(encode_samples(va_clean, prior, raw_vocab), device) if va_clean else None

    rng = random.Random(seed)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_clean)))
        rng.shuffle(order)
        for st in range(0, len(tr_clean), batch_size):
            chunk = [tr_clean[i] for i in order[st:st + batch_size]]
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
        if select_best and va_b is not None and ep in (10, 15, 20, 25, 30, epochs):
            model.eval()
            with torch.no_grad():
                vl = forward_batch(model, va_b)
                vp = torch.sigmoid(vl).cpu().numpy()
            y, ym = va_b["y"].cpu().numpy(), va_b["ymask"].cpu().numpy()
            bl = [float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2)) for d in range(y.shape[1]) if ym[:, d].sum() > 0]
            mb = float(np.mean(bl)) if bl else float("inf")
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl.cpu().numpy()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_b, best_ep, best_vl, raw_vocab, state


def _eval_pa_panel(probs_by_drug: dict, labels_by_drug: dict, gids: list[str], drugs: list[str]) -> dict:
    briers, aurocs = [], []
    per_d = {}
    for d in drugs:
        ys, ps = [], []
        ld = labels_by_drug.get(d, {})
        for g in gids:
            y = ld.get(g)
            if y is not None:
                ys.append(float(y))
                ps.append(float(probs_by_drug[d][g]))
        if not ys:
            continue
        ya, pa = np.array(ys), np.array(ps)
        br = float(np.mean((pa - ya) ** 2))
        briers.append(br)
        per_d[d] = round(br, 5)
        if ya.min() != ya.max():
            aurocs.append(float(roc_auc_score(ya, pa)))
    return {
        "brier": round(float(np.mean(briers)), 5),
        "auroc": round(float(np.mean(aurocs)), 5) if aurocs else None,
        "per_drug": per_d,
    }


def _run_pa_gpu_task(task: tuple):
    ttype = task[0]
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    if ttype == "pa_arm":
        _, arm_name, mode, use_do, mono, asserted_only, poly_filt, shuf_seed, cv_pack_p, ext_pack_p, ext_eval_p, pa_kg_p, ofn_p, elk_p, out_dir = task
        with gzip.open(cv_pack_p, "rt") as f:
            cv_pack = json.load(f)
        with gzip.open(ext_pack_p, "rt") as f:
            ext_pack = json.load(f)
        with gzip.open(ext_eval_p, "rt") as f:
            ext_eval = json.load(f)
        kg, _ = load_mechanistic_kg(Path(pa_kg_p))
        compiled, _ = compile_circuits_from_owl(Path(ofn_p), load_elk_pairs(Path(elk_p)))
        pa_circ = build_asserted_only_circuit(compiled["pa"]) if asserted_only else compiled["pa"]
        kg["causal_circuit"] = pa_circ

        drugs = list(cv_pack["drug_order"])
        # Map drug name -> ARO IRI (handling slash/underscore alias!)
        dmap = dict(compiled["pa"]["drugs"])
        drug_iris = [dmap.get(d) or dmap[d.replace("/", "_")] for d in drugs]
        name_to_iri = dict(zip(drugs, drug_iris))

        cv_gids = list(cv_pack["gids"])
        ext_gids = list(ext_pack["qc_pass_ids"])
        fold_of = cv_pack["fold_of"]
        cv_evs = cv_pack["sample_events"]
        ext_evs = ext_pack["sample_events"]
        cv_lbls_iri = {
            g: {name_to_iri[d]: v for d, v in cv_pack["labels"].get(g, {}).items() if d in name_to_iri and v in ("R", "S")}
            for g in cv_gids
        }
        cv_lbls_by_drug = {
            d: {g: (1.0 if cv_pack["labels"].get(g, {}).get(d) == "R" else 0.0)
                for g in cv_gids if cv_pack["labels"].get(g, {}).get(d) in ("R", "S")}
            for d in drugs
        }

        def make_prior(train_ids_for_filt):
            pr = compile_kg_prior(kg, drug_iris, mode=mode, taxon=PA_TAXON, shuffle_seed=shuf_seed, use_do_circuit=use_do)
            if poly_filt and pr.get("do_circuit_spec") is not None:
                pr["do_circuit_spec"]["benign_pao1_variants"] = find_ubiquitous_pao1_missense(cv_evs, train_ids_for_filt, 0.25)
            return pr

        # 1. Strict 5-fold nested Mash-cluster CV (3 seeds, batch_size=64!)
        oof_logits = {}
        best_lrs, best_eps = [], []
        for outer in range(5):
            te_ids = [g for g in cv_gids if fold_of[g] == outer]
            dev_ids = [g for g in cv_gids if fold_of[g] != outer]
            in_va = [g for g in dev_ids if fold_of[g] == (outer + 1) % 5]
            in_tr = [g for g in dev_ids if fold_of[g] != (outer + 1) % 5]
            pr_in = make_prior(in_tr)
            b_lr, b_ep, b_mb = 0.003, 25, float("inf")
            for lr in (0.003, 0.008):
                mb, ep, _, _, _ = _train_pa_one(
                    pr_in,
                    [{"events": cv_evs[g], "labels": cv_lbls_iri[g]} for g in in_tr],
                    [{"events": cv_evs[g], "labels": cv_lbls_iri[g]} for g in in_va],
                    lr, 35, 0, device, batch_size=64, select_best=True, monotone_circuit_readout=mono,
                )
                if mb < b_mb:
                    b_mb, b_lr, b_ep = mb, lr, ep
            best_lrs.append(b_lr)
            best_eps.append(b_ep)

            pr_dev = make_prior(dev_ids)
            tr_s = [{"events": cv_evs[g], "labels": cv_lbls_iri[g]} for g in dev_ids]
            te_s = [{"events": cv_evs[g]} for g in te_ids]
            acc = np.zeros((len(te_ids), len(drugs)), dtype=np.float64)
            for sd in (0, 1, 2):
                _, _, _, rv, st = _train_pa_one(
                    pr_dev, tr_s, [], b_lr, max(12, b_ep), sd, device,
                    batch_size=64, select_best=False, monotone_circuit_readout=mono,
                )
                acc += predict_fp64(st, pr_dev, rv, te_s, monotone_circuit_readout=mono)
            acc /= 3.0
            for i, g in enumerate(te_ids):
                oof_logits[g] = acc[i]

        cv_probs = {d: {g: float(_sigmoid(oof_logits[g][di])) for g in cv_gids} for di, d in enumerate(drugs)}

        # 2. Full CV-1387 3-seed ensemble -> External PA-405 (strictly identical batch_size=64!)
        pr_full = make_prior(cv_gids)
        full_lr = Counter(best_lrs).most_common(1)[0][0]
        full_ep = max(12, int(round(float(np.median(best_eps)))))
        tr_all = [{"events": cv_evs[g], "labels": cv_lbls_iri[g]} for g in cv_gids]
        ext_s = [{"events": ext_evs[g]} for g in ext_gids]
        ext_acc = np.zeros((len(ext_gids), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, _, rv, st = _train_pa_one(
                pr_full, tr_all, [], full_lr, full_ep, sd, device,
                batch_size=64, select_best=False, monotone_circuit_readout=mono,
            )
            ext_acc += predict_fp64(st, pr_full, rv, ext_s, monotone_circuit_readout=mono)
        ext_acc /= 3.0
        ext_probs = {d: {g: float(_sigmoid(ext_acc[i, di])) for i, g in enumerate(ext_gids)} for di, d in enumerate(drugs)}

        prim11 = list(ext_eval["primary_drugs_preregistered"])
        m_cv = _eval_pa_panel(cv_probs, cv_lbls_by_drug, cv_gids, drugs)
        m_ext11 = _eval_pa_panel(ext_probs, ext_eval["labels"], ext_gids, prim11)
        m_ext13 = _eval_pa_panel(ext_probs, ext_eval["labels"], ext_gids, drugs)

        with gzip.open(Path(out_dir) / f"pa_v2_{arm_name}.json.gz", "wt") as f:
            json.dump({
                "arm": arm_name, "batch_size": 64, "full_lr": full_lr, "full_ep": full_ep,
                "cv_metrics": m_cv, "ext11_metrics": m_ext11, "ext13_metrics": m_ext13,
                "cv_probs": cv_probs, "ext_probs": ext_probs,
            }, f)
        print(f"[PA-v2] {arm_name:28s} CV13={m_cv['brier']:.5f} (AUC={m_cv['auroc']:.4f})  EXT11={m_ext11['brier']:.5f} (AUC={m_ext11['auroc']:.4f}) ({time.monotonic()-t0:.1f}s)", flush=True)
        return arm_name

    elif ttype == "pa_lc_neural":
        _, arm_name, mode, use_do, mono, cv_pack_p, ext_pack_p, ext_eval_p, pa_kg_p, ofn_p, elk_p, out_dir = task
        with gzip.open(cv_pack_p, "rt") as f:
            cv_pack = json.load(f)
        with gzip.open(ext_pack_p, "rt") as f:
            ext_pack = json.load(f)
        with gzip.open(ext_eval_p, "rt") as f:
            ext_eval = json.load(f)
        kg, _ = load_mechanistic_kg(Path(pa_kg_p))
        compiled, _ = compile_circuits_from_owl(Path(ofn_p), load_elk_pairs(Path(elk_p)))
        kg["causal_circuit"] = compiled["pa"]
        drugs = list(cv_pack["drug_order"])
        dmap = dict(compiled["pa"]["drugs"])
        drug_iris = [dmap.get(d) or dmap[d.replace("/", "_")] for d in drugs]
        name_to_iri = dict(zip(drugs, drug_iris))
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=PA_TAXON, use_do_circuit=use_do)

        cv_gids = list(cv_pack["gids"])
        ext_gids = list(ext_pack["qc_pass_ids"])
        cv_evs = cv_pack["sample_events"]
        ext_evs = ext_pack["sample_events"]
        cv_lbls_iri = {
            g: {name_to_iri[d]: v for d, v in cv_pack["labels"].get(g, {}).items() if d in name_to_iri and v in ("R", "S")}
            for g in cv_gids
        }
        by_cl = defaultdict(list)
        for g in cv_gids:
            by_cl[cv_pack["clusters"][g]].append(g)
        all_cls = sorted(by_cl.keys())
        ext_s = [{"events": ext_evs[g]} for g in ext_gids]
        prim11 = list(ext_eval["primary_drugs_preregistered"])

        lc_res = {}
        for n_sub in (100, 250, 500, 1000, 1387):
            s_list = []
            n_rep = 1 if n_sub == 1387 else 3
            for rep in range(n_rep):
                rng = random.Random(30000 + n_sub + rep)
                if n_sub == 1387:
                    sub_ids = list(cv_gids)
                else:
                    cl_ord = list(all_cls)
                    rng.shuffle(cl_ord)
                    sub_ids = []
                    for c in cl_ord:
                        sub_ids.extend(by_cl[c])
                        if len(sub_ids) >= n_sub:
                            break
                tr_s = [{"events": cv_evs[g], "labels": cv_lbls_iri[g]} for g in sub_ids]
                acc = np.zeros((len(ext_gids), len(drugs)), dtype=np.float64)
                for sd in (0, 1):
                    _, _, _, rv, st = _train_pa_one(
                        prior, tr_s, [], 0.005, 25, sd, device,
                        batch_size=min(64, max(16, len(sub_ids) // 6)),
                        select_best=False, monotone_circuit_readout=mono,
                    )
                    acc += predict_fp64(st, prior, rv, ext_s, monotone_circuit_readout=mono)
                acc /= 2.0
                ep = {d: {g: float(_sigmoid(acc[i, di])) for i, g in enumerate(ext_gids)} for di, d in enumerate(drugs)}
                m11 = _eval_pa_panel(ep, ext_eval["labels"], ext_gids, prim11)
                s_list.append({"rep": rep, "n_train": len(sub_ids), "ext11_brier": m11["brier"], "ext11_auroc": m11["auroc"]})
            lc_res[str(n_sub)] = s_list
        (Path(out_dir) / f"pa_v2_lc_{arm_name}.json").write_text(json.dumps({"arm": arm_name, "lc": lc_res}, indent=2))
        print(f"[PA-v2-LC] {arm_name:24s} done in {time.monotonic()-t0:.1f}s", flush=True)
        return arm_name


def run_pa_cpu_parts(args):
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.cv_pack, "rt") as f:
        cv_pack = json.load(f)
    with gzip.open(args.ext_pack, "rt") as f:
        ext_pack = json.load(f)
    with gzip.open(args.ext_eval, "rt") as f:
        ext_eval = json.load(f)
    compiled, _ = compile_circuits_from_owl(Path(args.ofn), load_elk_pairs(Path(args.elk_pairs)))
    full_circ = compiled["pa"]
    dir_circ = build_asserted_only_circuit(full_circ)

    drugs = list(cv_pack["drug_order"])
    dmap = dict(full_circ["drugs"])
    drug_iris = [dmap.get(d) or dmap[d.replace("/", "_")] for d in drugs]
    cv_gids = list(cv_pack["gids"])
    ext_gids = list(ext_pack["qc_pass_ids"])
    prim11 = list(ext_eval["primary_drugs_preregistered"])
    cv_lbls_by_drug = {
        d: {g: (1.0 if cv_pack["labels"].get(g, {}).get(d) == "R" else 0.0)
            for g in cv_gids if cv_pack["labels"].get(g, {}).get(d) in ("R", "S")}
        for d in drugs
    }

    # 1. Fixed ARDaP v2 & CARD evaluation on CV-1387 and Ext-405
    ardap_cv = {d: {g: (1.0 if cv_pack["caller_calls"]["ardap_v2_fixed"][g][d] == "R" else 0.0) for g in cv_gids} for d in drugs}
    ardap_ext = ext_pack["caller_preds"]["ardap_v2_fixed"]
    card_ext = ext_pack["caller_preds"]["card_rgi_filtered"]
    m_acv = _eval_pa_panel(ardap_cv, cv_lbls_by_drug, cv_gids, drugs)
    m_aex = _eval_pa_panel(ardap_ext, ext_eval["labels"], ext_gids, prim11)
    m_cex = _eval_pa_panel(card_ext, ext_eval["labels"], ext_gids, prim11)
    print(f"[PA-v2-CPU] ARDaP v2 fixed: CV13 Brier={m_acv['brier']:.5f} AUC={m_acv['auroc']:.4f} | EXT11 Brier={m_aex['brier']:.5f} AUC={m_aex['auroc']:.4f}", flush=True)
    print(f"[PA-v2-CPU] CARD RGI filt.: EXT11 Brier={m_cex['brier']:.5f} AUC={m_cex['auroc']:.4f}", flush=True)

    # 2. Untrained zero-label OWL circuit on clean 38-locus PA CV-1387 and Ext-405
    spec_f = compile_do_circuit_spec(full_circ, drug_iris)
    spec_d = compile_do_circuit_spec(dir_circ, drug_iris)
    cf = MechanisticDoCircuit(spec_f).double().eval()
    cd = MechanisticDoCircuit(spec_d).double().eval()
    zs_out = {}
    for cname, gids, evs_map, lbls, dlist in [
        ("cv13", cv_gids, cv_pack["sample_events"], cv_lbls_by_drug, drugs),
        ("ext11", ext_gids, ext_pack["sample_events"], ext_eval["labels"], prim11),
    ]:
        arr = np.stack([extract_sample_do_state(evs_map[g], spec_f) for g in gids], axis=0)
        arr_d = np.stack([extract_sample_do_state(evs_map[g], spec_d) for g in gids], axis=0)
        with torch.no_grad():
            df = cf(torch.from_numpy(arr).double())[:, :, 0].numpy()
            dd = cd(torch.from_numpy(arr_d).double())[:, :, 0].numpy()
        pf = {d: {gids[i]: float(_sigmoid(df[i, di] - 0.5)) for i in range(len(gids))} for di, d in enumerate(drugs)}
        pd = {d: {gids[i]: float(_sigmoid(dd[i, di] - 0.5)) for i in range(len(gids))} for di, d in enumerate(drugs)}
        mf = _eval_pa_panel(pf, lbls, gids, dlist)
        md = _eval_pa_panel(pd, lbls, gids, dlist)
        zs_out[cname] = {
            "elk_auroc": mf["auroc"],
            "dir_auroc": md["auroc"],
            "scores": {
                "elk": {d: pf[d] for d in dlist},
                "direct": {d: pd[d] for d in dlist},
            },
        }
        print(f"[PA-v2-ZeroLabel] {cname}: ELK AUROC={mf['auroc']:.4f} vs Direct AUROC={md['auroc']:.4f}", flush=True)

    # 3. Matched 38-locus tabular ML baselines (L2-LR, RF, HistGBT) on CV-1387 + Ext-405
    feat_cnt = Counter(e["feature"] for g in cv_gids for e in cv_pack["sample_events"][g])
    vocab = sorted(f for f, c in feat_cnt.items() if c >= 3)
    vidx = {f: i for i, f in enumerate(vocab)}

    def to_mat(gids, evs_map):
        X = np.zeros((len(gids), len(vocab)), dtype=np.float32)
        for i, g in enumerate(gids):
            for e in evs_map[g]:
                j = vidx.get(e["feature"])
                if j is not None:
                    X[i, j] = 1.0
        return X

    X_cv = to_mat(cv_gids, cv_pack["sample_events"])
    X_ext = to_mat(ext_gids, ext_pack["sample_events"])
    fold_arr = np.array([cv_pack["fold_of"][g] for g in cv_gids], dtype=int)
    tab_out = {}
    for mname in ("l2_lr", "rf", "hgb"):
        cv_p = {d: {} for d in drugs}
        ext_p = {d: {} for d in drugs}
        for d in drugs:
            y_all = np.array([cv_lbls_by_drug[d].get(g, -1.0) for g in cv_gids])
            for outer in range(5):
                tr_m = (fold_arr != outer) & (y_all >= 0)
                te_m = fold_arr == outer
                if mname == "l2_lr":
                    clf = LogisticRegression(C=0.5, max_iter=300)
                elif mname == "rf":
                    clf = RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=2, random_state=42 + outer, n_jobs=8)
                else:
                    clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42 + outer)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_cv[tr_m], y_all[tr_m].astype(int))
                pr = clf.predict_proba(X_cv[te_m])[:, 1]
                for gi, pv in zip(np.where(te_m)[0], pr):
                    cv_p[d][cv_gids[gi]] = float(pv)
            # Full fit -> external 405
            m_full = y_all >= 0
            if mname == "l2_lr":
                clf = LogisticRegression(C=0.5, max_iter=300)
            elif mname == "rf":
                clf = RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=8)
            else:
                clf = HistGradientBoostingClassifier(max_iter=150, max_depth=6, random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_cv[m_full], y_all[m_full].astype(int))
            pr_e = clf.predict_proba(X_ext)[:, 1]
            for i, g in enumerate(ext_gids):
                ext_p[d][g] = float(pr_e[i])
        m_cv = _eval_pa_panel(cv_p, cv_lbls_by_drug, cv_gids, drugs)
        m_ex = _eval_pa_panel(ext_p, ext_eval["labels"], ext_gids, prim11)
        tab_out[mname] = {"cv_metrics": m_cv, "ext11_metrics": m_ex, "cv_probs": cv_p, "ext_probs": ext_p}
        print(f"[PA-v2-Tab] {mname:10s} CV13={m_cv['brier']:.5f} (AUC={m_cv['auroc']:.4f})  EXT11={m_ex['brier']:.5f} (AUC={m_ex['auroc']:.4f})", flush=True)

    # 4. Matched tabular low-label learning curves (L2-LR, RF) on exact same cluster-blocked subsets
    by_cl = defaultdict(list)
    for idx_g, g in enumerate(cv_gids):
        by_cl[cv_pack["clusters"][g]].append(idx_g)
    all_cls = sorted(by_cl.keys())
    tab_lc = {}
    for mname in ("l2_lr", "rf"):
        lc_res = {}
        for n_sub in (100, 250, 500, 1000, 1387):
            s_list = []
            n_rep = 1 if n_sub == 1387 else 3
            for rep in range(n_rep):
                rng = random.Random(30000 + n_sub + rep)
                if n_sub == 1387:
                    sub_idx = list(range(len(cv_gids)))
                else:
                    cl_ord = list(all_cls)
                    rng.shuffle(cl_ord)
                    sub_idx = []
                    for c in cl_ord:
                        sub_idx.extend(by_cl[c])
                        if len(sub_idx) >= n_sub:
                            break
                sub_arr = np.array(sub_idx, dtype=int)
                ep = {d: {} for d in drugs}
                for d in drugs:
                    y_sub = np.array([cv_lbls_by_drug[d].get(cv_gids[i], -1.0) for i in sub_arr])
                    ok = y_sub >= 0
                    if ok.sum() < 4 or len(set(y_sub[ok].tolist())) < 2:
                        base_p = float(np.mean(y_sub[ok])) if ok.sum() > 0 else 0.5
                        for g in ext_gids:
                            ep[d][g] = base_p
                        continue
                    clf = (LogisticRegression(C=0.5, max_iter=300) if mname == "l2_lr"
                           else RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, random_state=42 + rep, n_jobs=8))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf.fit(X_cv[sub_arr[ok]], y_sub[ok].astype(int))
                    pr_e = clf.predict_proba(X_ext)[:, 1]
                    for i, g in enumerate(ext_gids):
                        ep[d][g] = float(pr_e[i])
                m11 = _eval_pa_panel(ep, ext_eval["labels"], ext_gids, prim11)
                s_list.append({"rep": rep, "n_train": len(sub_idx), "ext11_brier": m11["brier"], "ext11_auroc": m11["auroc"]})
            lc_res[str(n_sub)] = s_list
        tab_lc[mname] = lc_res
        print(f"[PA-v2-Tab-LC] {mname} done", flush=True)

    with gzip.open(out_dir / "pa_v2_cpu_baselines.json.gz", "wt") as f:
        json.dump({
            "ardap_v2": {"cv": m_acv, "ext11": m_aex, "cv_probs": ardap_cv, "ext_probs": ardap_ext},
            "card_filt": {"ext11": m_cex},
            "zeroshot_circuit": zs_out,
            "tabular": tab_out,
            "tabular_lc": tab_lc,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cpu", "gpu", "asserted_and_cpu", "all"], default="all")
    ap.add_argument("--cv-pack", type=Path, default=REPO_ROOT / "data/pa_pack_v2_cv1387.json.gz")
    ap.add_argument("--ext-pack", type=Path, default=REPO_ROOT / "data/pa_pack_v2_ext405.json.gz")
    ap.add_argument("--ext-eval", type=Path, default=REPO_ROOT / "eval_archive/pa_external_eval.json.gz")
    ap.add_argument("--pa-kg", type=Path, default=REPO_ROOT / "data/kg_pa_audited.json.gz")
    ap.add_argument("--ofn", type=Path, default=REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn")
    ap.add_argument("--elk-pairs", type=Path, default=REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("cpu", "asserted_and_cpu", "all"):
        run_pa_cpu_parts(args)
    if args.stage in ("gpu", "asserted_and_cpu", "all"):
        common = (str(args.cv_pack), str(args.ext_pack), str(args.ext_eval), str(args.pa_kg), str(args.ofn), str(args.elk_pairs), str(args.out_dir))
        if args.stage == "asserted_and_cpu":
            tasks = [
                ("pa_arm", "asserted_circ_nc", "mechanistic_no_curated", True, True, True, False, 0, *common),
            ]
        else:
            tasks = [
                ("pa_arm", "causamr_monotone_full", "mechanistic_full", True, True, False, False, 0, *common),
                ("pa_arm", "causamr_full", "mechanistic_full", True, False, False, False, 0, *common),
                ("pa_arm", "graph_only_full", "mechanistic_full", False, False, False, False, 0, *common),
                ("pa_arm", "causamr_monotone_nc", "mechanistic_no_curated", True, True, False, False, 0, *common),
                ("pa_arm", "graph_only_nc", "mechanistic_no_curated", False, False, False, False, 0, *common),
                ("pa_arm", "asserted_circ_nc", "mechanistic_no_curated", True, True, True, False, 0, *common),
                ("pa_arm", "causamr_monotone_polyfilt", "mechanistic_full", True, True, False, True, 0, *common),
                ("pa_arm", "causamr_monotone_nc_polyfilt", "mechanistic_no_curated", True, True, False, True, 0, *common),
                ("pa_arm", "null_kg", "mechanistic_no_kg", False, False, False, False, 0, *common),
                *[("pa_arm", f"graph_shuffled_s{sd}", "mechanistic_shuffled", False, False, False, False, sd, *common) for sd in range(5)],
                ("pa_lc_neural", "causamr_monotone_full", "mechanistic_full", True, True, *common),
                ("pa_lc_neural", "graph_only_full", "mechanistic_full", False, False, *common),
                ("pa_lc_neural", "null_kg", "mechanistic_no_kg", False, False, *common),
            ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            done = pool.map(_run_pa_gpu_task, tasks)
        print(f"[PA-v2-GPU] Completed all {len(done)} tasks!", flush=True)


if __name__ == "__main__":
    main()

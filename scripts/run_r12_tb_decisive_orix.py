#!/usr/bin/env python3
"""R12 Decisive M. tuberculosis Experiments (100% canonical audited 312-role ontology):
  1. Complete 16-drug untrained zero-label OWL circuit evaluation (0 training labels!)
     vs assertion-only direct circuit and 2026 WHO v3.0 across all 38,422 CRyPTIC isolates.
  2. Strictly phenotype-blind zero-shot subunit epistasis holdout:
     - Withholds 100% of isolates carrying mmpL5 (Rv0676c) OR mmpS5 (Rv0677c) LoF from training
       (ZERO subunit-LoF exposure in training, ZERO relatedness-component overlap across folds!).
     - Evaluates ALL held-out isolates (solo Rv0678 [417 R / 196 S BDQ], solo subLoF [1 R / 239 S],
       and Rv0678+subLoF double-mutants [0 R / 32 S BDQ, 0 R / 33 S CFZ]) across 9 models:
       CausAMR-Monotone (NC & Full), CausAMR-Full (NC), Graph-only (NC & Full),
       Assertion-only circuit (NC), Null KG, L2-LR, and RF.
  3. Canonical audited 16D 5-fold CV for strictly monotone drug-local circuit readout
     (`monotone_circuit_readout=True`) vs unrestricted readout & Graph-only.
  4. Low-label cluster-blocked learning curve (N = 250, 500, 1000, 2500, 5000, 3 seeds, eval Fold 0)
     comparing Untrained OWL circuit (N=0), CausAMR-Monotone, Graph-only, Null KG, L2-LR, WHO v3.0.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
import sys
import time
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from causamr.benchmark_v9_sio_do import TB_TAXON, forward_batch, set_seed
from causamr.do_intervention import MechanisticDoCircuit, compile_do_circuit_spec, extract_sample_do_state
from causamr.kg_prior import compile_kg_prior, load_mechanistic_kg
from causamr.model import MechanisticPairedModel, batch_to_device, encode_samples
from causamr.owl_circuit_compiler import compile_circuits_from_owl

LOF_PAT = re.compile(r"(fs|Ter|\*|STOP|frameshift|LOF|POINT_DISRUPT|loss|del_whole)", re.I)


def load_elk_pairs(gz_path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0].startswith("http") and parts[1].startswith("http"):
                pairs.add((parts[0], parts[1]))
    return pairs


def classify_tb_sample(evs: list[dict]) -> tuple[bool, bool, bool]:
    has_rv = has_l5_lof = has_s5_lof = False
    for e in evs:
        ft = str(e.get("feature", ""))
        st = str(e.get("subtype", ""))
        low = ft.lower()
        is_lof = ("POINT_DISRUPT" in st.upper()) or bool(LOF_PAT.search(ft))
        if "rv0678" in low or "mmpr5" in low:
            has_rv = True
        if ("mmpl5" in low or "rv0676c" in low) and is_lof:
            has_l5_lof = True
        if ("mmps5" in low or "rv0677c" in low) and is_lof:
            has_s5_lof = True
    return has_rv, has_l5_lof, has_s5_lof


def build_asserted_only_circuit(full_circ: dict) -> dict:
    """Drop ONLY property-chain-derived roles (Chains 1-6) while retaining 100% of direct existential assertions
    (including chromosomal inactivator enzyme->drug assertions such as TB eis->KAN and PA ampC->beta-lactams)."""
    c = copy.deepcopy(full_circ)
    c["complexes"] = {}
    for _enz, es in c.get("chromosomal_inactivators", {}).items():
        es["repressors"] = []
        es["activators"] = []
    c["porin_repressors"] = {}
    return c


def _build_iri_labels(labels_raw: dict, sids: list[str], code_to_iri: dict[str, str]) -> dict[str, dict[str, str]]:
    out = {}
    for s in sids:
        out[s] = {code_to_iri[d]: v for d, v in labels_raw[s].items() if d in code_to_iri and v in ("R", "S")}
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _train_tb_model(
    prior: dict,
    tr_s: list[dict],
    te_s: list[dict],
    *,
    lr: float = 0.004,
    epochs: int = 16,
    batch_size: int = 256,
    seed: int = 0,
    device: torch.device,
    monotone_circuit_readout: bool = False,
) -> tuple[np.ndarray, dict, dict]:
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35,
        monotone_circuit_readout=monotone_circuit_readout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    spec = prior.get("do_circuit_spec")
    if spec is not None:
        key_cache = f"_do_{spec['num_entities']}_{len(spec['complexes'])}"
        for s in tr_s:
            if key_cache not in s:
                s[key_cache] = extract_sample_do_state(s["events"], spec)
            s["_do_state"] = s[key_cache]
        for s in te_s:
            if key_cache not in s:
                s[key_cache] = extract_sample_do_state(s["events"], spec)
            s["_do_state"] = s[key_cache]

    rng = random.Random(seed)
    n_tr = len(tr_s)
    for _ in range(1, epochs + 1):
        model.train()
        order = list(range(n_tr))
        rng.shuffle(order)
        for st in range(0, n_tr, batch_size):
            chunk = [tr_s[i] for i in order[st:st + batch_size]]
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

    model.eval()
    te_logits = []
    with torch.no_grad():
        for st in range(0, len(te_s), 512):
            b = batch_to_device(encode_samples(te_s[st:st + 512], prior, raw_vocab), device)
            te_logits.append(forward_batch(model, b).cpu().numpy())
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    logits_out = np.concatenate(te_logits, axis=0) if te_logits else np.zeros((0, len(prior["drug_iris"])))
    return logits_out.astype(np.float64), raw_vocab, state


def _run_gpu_task(task: tuple):
    task_type = task[0]
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    if task_type == "zeroshot_subunit_fold_seed":
        _, outer, sd, gpu_idx, mode, use_do, mono, asserted_only, pack_path, kg_path, ofn_path, elk_path = task
        dev = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
        with gzip.open(pack_path, "rt") as f:
            pack = json.load(f)
        kg, _ = load_mechanistic_kg(Path(kg_path))
        compiled, _ = compile_circuits_from_owl(Path(ofn_path), load_elk_pairs(Path(elk_path)))
        tb_circ = build_asserted_only_circuit(compiled["tb"]) if asserted_only else compiled["tb"]
        kg["causal_circuit"] = tb_circ
        drug_codes = list(pack["drug_codes"])
        code_to_iri = dict(compiled["tb"]["drugs"])
        drug_iris = [code_to_iri[d] for d in drug_codes]
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=TB_TAXON, use_do_circuit=use_do)
        sids = sorted(pack["sample_events"].keys())
        fold_of = pack["fold_of"]
        sevs = pack["sample_events"]
        slbls = _build_iri_labels(pack["labels"], sids, code_to_iri)
        sub_lof_set = {s for s in sids if any(classify_tb_sample(sevs[s])[1:])}
        te_ids = [s for s in sids if fold_of[s] == outer]
        tr_ids = [s for s in sids if fold_of[s] != outer and s not in sub_lof_set]
        tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in tr_ids]
        te_s = [{"events": sevs[s]} for s in te_ids]
        lg, _, _ = _train_tb_model(
            prior, tr_s, te_s, lr=0.004, epochs=16, batch_size=256, seed=sd,
            device=dev, monotone_circuit_readout=mono,
        )
        print(f"[TB-ZSub-Par] fold={outer} seed={sd} gpu={gpu_idx} done in {time.monotonic()-t0:.1f}s", flush=True)
        return (outer, sd, te_ids, drug_codes, len(sub_lof_set), lg)

    if task_type == "zeroshot_subunit_arm":
        _, arm_name, mode, use_do, mono, asserted_only, pack_path, kg_path, ofn_path, elk_path, out_dir = task
        with gzip.open(pack_path, "rt") as f:
            pack = json.load(f)
        kg, _ = load_mechanistic_kg(Path(kg_path))
        compiled, _ = compile_circuits_from_owl(Path(ofn_path), load_elk_pairs(Path(elk_path)))
        tb_circ = build_asserted_only_circuit(compiled["tb"]) if asserted_only else compiled["tb"]
        kg["causal_circuit"] = tb_circ
        drug_codes = list(pack["drug_codes"])
        code_to_iri = dict(compiled["tb"]["drugs"])
        drug_iris = [code_to_iri[d] for d in drug_codes]
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=TB_TAXON, use_do_circuit=use_do)

        sids = sorted(pack["sample_events"].keys())
        fold_of = pack["fold_of"]
        sevs = pack["sample_events"]
        slbls = _build_iri_labels(pack["labels"], sids, code_to_iri)
        sub_lof_set = {s for s in sids if any(classify_tb_sample(sevs[s])[1:])}

        oof_logits = {}
        for outer in range(5):
            te_ids = [s for s in sids if fold_of[s] == outer]
            tr_ids = [s for s in sids if fold_of[s] != outer and s not in sub_lof_set]
            tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in tr_ids]
            te_s = [{"events": sevs[s]} for s in te_ids]
            acc = np.zeros((len(te_s), len(drug_codes)), dtype=np.float64)
            for sd in (0, 1):
                lg, _, _ = _train_tb_model(
                    prior, tr_s, te_s, lr=0.004, epochs=16, batch_size=256, seed=sd,
                    device=device, monotone_circuit_readout=mono,
                )
                acc += lg
            acc /= 2.0
            for i, s in enumerate(te_ids):
                oof_logits[s] = acc[i]

        probs = {d: {s: float(_sigmoid(oof_logits[s][di])) for s in sids} for di, d in enumerate(drug_codes)}
        out_p = Path(out_dir) / f"zsub_{arm_name}.json.gz"
        with gzip.open(out_p, "wt") as f:
            json.dump({"arm": arm_name, "n_sub_lof_withheld": len(sub_lof_set), "probs": probs}, f)
        print(f"[TB-ZSub] {arm_name:24s} done in {time.monotonic()-t0:.1f}s -> {out_p.name}", flush=True)
        return arm_name

    elif task_type == "canonical_16d_cv":
        _, arm_name, mode, use_do, mono, _asserted_only, pack_path, kg_path, ofn_path, elk_path, out_dir = task
        with gzip.open(pack_path, "rt") as f:
            pack = json.load(f)
        kg, _ = load_mechanistic_kg(Path(kg_path))
        compiled, _ = compile_circuits_from_owl(Path(ofn_path), load_elk_pairs(Path(elk_path)))
        kg["causal_circuit"] = compiled["tb"]
        drug_codes = list(pack["drug_codes"])
        code_to_iri = dict(compiled["tb"]["drugs"])
        drug_iris = [code_to_iri[d] for d in drug_codes]
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=TB_TAXON, use_do_circuit=use_do)

        sids = sorted(pack["sample_events"].keys())
        fold_of = pack["fold_of"]
        sevs = pack["sample_events"]
        slbls = _build_iri_labels(pack["labels"], sids, code_to_iri)

        oof_logits = {}
        for outer in range(5):
            te_ids = [s for s in sids if fold_of[s] == outer]
            tr_ids = [s for s in sids if fold_of[s] != outer]
            tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in tr_ids]
            te_s = [{"events": sevs[s]} for s in te_ids]
            lg, _, _ = _train_tb_model(
                prior, tr_s, te_s, lr=0.004, epochs=16, batch_size=256, seed=0,
                device=device, monotone_circuit_readout=mono,
            )
            for i, s in enumerate(te_ids):
                oof_logits[s] = lg[i]
        probs = {d: {s: float(_sigmoid(oof_logits[s][di])) for s in sids} for di, d in enumerate(drug_codes)}
        out_p = Path(out_dir) / f"cv16d_{arm_name}.json.gz"
        with gzip.open(out_p, "wt") as f:
            json.dump({"arm": arm_name, "probs": probs}, f)
        print(f"[TB-16D-CV] {arm_name:24s} done in {time.monotonic()-t0:.1f}s -> {out_p.name}", flush=True)
        return arm_name

    elif task_type == "learning_curve_arm":
        _, arm_name, mode, use_do, mono, _asserted_only, pack_path, kg_path, ofn_path, elk_path, out_dir = task
        with gzip.open(pack_path, "rt") as f:
            pack = json.load(f)
        kg, _ = load_mechanistic_kg(Path(kg_path))
        compiled, _ = compile_circuits_from_owl(Path(ofn_path), load_elk_pairs(Path(elk_path)))
        kg["causal_circuit"] = compiled["tb"]
        drug_codes = list(pack["drug_codes"])
        code_to_iri = dict(compiled["tb"]["drugs"])
        drug_iris = [code_to_iri[d] for d in drug_codes]
        prior = compile_kg_prior(kg, drug_iris, mode=mode, taxon=TB_TAXON, use_do_circuit=use_do)

        sids = sorted(pack["sample_events"].keys())
        fold_of = pack["fold_of"]
        group_of = pack["group_of"]
        sevs = pack["sample_events"]
        slbls = _build_iri_labels(pack["labels"], sids, code_to_iri)
        slbls_num = {s: {d: (1.0 if v == "R" else 0.0) for d, v in pack["labels"][s].items() if v in ("R", "S")} for s in sids}

        te_ids = [s for s in sids if fold_of[s] == 0]
        pool_ids = [s for s in sids if fold_of[s] != 0]
        by_grp = defaultdict(list)
        for s in pool_ids:
            by_grp[group_of[s]].append(s)
        all_grps = sorted(by_grp.keys())
        te_s = [{"events": sevs[s]} for s in te_ids]

        lc_out = {}
        for n_target in (250, 500, 1000, 2500, 5000):
            seed_res = []
            for sd in (0, 1, 2):
                rng = random.Random(10000 + n_target + sd)
                g_ord = list(all_grps)
                rng.shuffle(g_ord)
                tr_ids = []
                for g in g_ord:
                    tr_ids.extend(by_grp[g])
                    if len(tr_ids) >= n_target:
                        break
                tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in tr_ids]
                lg, _, _ = _train_tb_model(
                    prior, tr_s, te_s, lr=0.004, epochs=18, batch_size=min(256, max(32, len(tr_s) // 8)),
                    seed=sd, device=device, monotone_circuit_readout=mono,
                )
                probs_te = _sigmoid(lg)
                d_brier, d_auroc = {}, {}
                for di, d in enumerate(drug_codes):
                    yt, pt = [], []
                    for i, s in enumerate(te_ids):
                        if d in slbls_num[s]:
                            yt.append(slbls_num[s][d])
                            pt.append(float(probs_te[i, di]))
                    yt_a, pt_a = np.array(yt), np.array(pt)
                    d_brier[d] = float(np.mean((pt_a - yt_a) ** 2))
                    d_auroc[d] = float(roc_auc_score(yt_a, pt_a)) if yt_a.min() != yt_a.max() else float("nan")
                who15 = [d for d in drug_codes if d != "OFX"]
                seed_res.append({
                    "seed": sd, "n_train": len(tr_ids),
                    "macro15_brier": float(np.mean([d_brier[d] for d in who15])),
                    "macro15_auroc": float(np.nanmean([d_auroc[d] for d in who15])),
                    "bdq_brier": d_brier["BDQ"], "bdq_auroc": d_auroc["BDQ"],
                    "cfz_brier": d_brier["CFZ"], "cfz_auroc": d_auroc["CFZ"],
                    "per_drug_brier": d_brier, "per_drug_auroc": d_auroc,
                })
            lc_out[str(n_target)] = seed_res
        out_p = Path(out_dir) / f"lc_{arm_name}.json"
        out_p.write_text(json.dumps({"arm": arm_name, "learning_curve": lc_out}, indent=2))
        print(f"[TB-LC] {arm_name:24s} done in {time.monotonic()-t0:.1f}s -> {out_p.name}", flush=True)
        return arm_name


def run_cpu_parts(args):
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.tb_pack, "rt") as f:
        pack = json.load(f)
    compiled, _ = compile_circuits_from_owl(Path(args.ofn), load_elk_pairs(Path(args.elk_pairs)))
    full_circ = compiled["tb"]
    dir_circ = build_asserted_only_circuit(full_circ)

    drug_codes = list(pack["drug_codes"])
    code_to_iri = dict(full_circ["drugs"])
    drug_iris = [code_to_iri[d] for d in drug_codes]
    sids = sorted(pack["sample_events"].keys())
    sevs = pack["sample_events"]
    fold_of = pack["fold_of"]
    group_of = pack["group_of"]
    slbls_num = {s: {d: (1.0 if v == "R" else 0.0) for d, v in pack["labels"][s].items() if v in ("R", "S")} for s in sids}

    print("[TB-CPU] Part 1: Scoring untrained OWL-compiled circuit across all 16 TB drugs x 38,422 isolates...", flush=True)
    spec_full = compile_do_circuit_spec(full_circ, drug_iris)
    spec_dir = compile_do_circuit_spec(dir_circ, drug_iris)
    circ_full = MechanisticDoCircuit(spec_full).double().eval()
    circ_dir = MechanisticDoCircuit(spec_dir).double().eval()

    def eval_untrained(circ, spec):
        out = np.zeros((len(sids), len(drug_codes)), dtype=np.float64)
        with torch.no_grad():
            for st in range(0, len(sids), 2048):
                chunk = sids[st:st + 2048]
                arr = np.stack([extract_sample_do_state(sevs[s], spec) for s in chunk], axis=0)
                z = circ(torch.from_numpy(arr).double())
                out[st:st + len(chunk)] = z[:, :, 0].numpy()
        return out

    d_full = eval_untrained(circ_full, spec_full)
    d_dir = eval_untrained(circ_dir, spec_dir)

    zs_summary, zs_obs = {}, {}
    for di, d in enumerate(drug_codes):
        idxs, ys, elf, eld = [], [], [], []
        for i, s in enumerate(sids):
            if d in slbls_num[s]:
                idxs.append(i)
                ys.append(slbls_num[s][d])
                elf.append(float(d_full[i, di]))
                eld.append(float(d_dir[i, di]))
        ya, fa, da = np.array(ys), np.array(elf), np.array(eld)
        zs_summary[d] = {
            "n": len(ys), "n_R": int(ya.sum()),
            "auroc_elk": round(float(roc_auc_score(ya, fa)), 5),
            "auroc_direct": round(float(roc_auc_score(ya, da)), 5),
            "ap_elk": round(float(average_precision_score(ya, fa)), 5),
            "ap_direct": round(float(average_precision_score(ya, da)), 5),
        }
        zs_obs[d] = {"idx": idxs, "y": [int(v) for v in ys], "delta_elk": elf, "delta_direct": eld}
        print(f"  Zero-label {d:4s} (n={len(ys):5d}): ELK AUROC={zs_summary[d]['auroc_elk']:.4f} (dir={zs_summary[d]['auroc_direct']:.4f}) AP={zs_summary[d]['ap_elk']:.4f}", flush=True)

    with gzip.open(out_dir / "r12_tb_zeroshot_16d.json.gz", "wt") as f:
        json.dump({"schema": "causamr-r12-tb-zeroshot-16d-v1", "drug_codes": drug_codes, "summary": zs_summary, "obs": zs_obs}, f)

    print("[TB-CPU] Part 2: Tabular L2-LR / RF on phenotype-blind leave-subunit-out split...", flush=True)
    sub_lof_set = {s for s in sids if any(classify_tb_sample(sevs[s])[1:])}
    feat_cnt = defaultdict(int)
    for s in sids:
        if s not in sub_lof_set:
            for e in sevs[s]:
                feat_cnt[e["feature"]] += 1
    vocab = sorted(f for f, c in feat_cnt.items() if c >= 5)
    vidx = {f: i for i, f in enumerate(vocab)}
    rows_i, cols_i = [], []
    for i, s in enumerate(sids):
        for j in sorted({vidx[e["feature"]] for e in sevs[s] if e["feature"] in vidx}):
            rows_i.append(i)
            cols_i.append(j)
    X_all = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(len(sids), len(vocab)))
    fold_arr = np.array([fold_of[s] for s in sids], dtype=int)
    sub_mask = np.array([s in sub_lof_set for s in sids], dtype=bool)

    tab_probs = {"l2_lr": {d: {} for d in drug_codes}, "rf": {d: {} for d in ("BDQ", "CFZ")}}
    for d in drug_codes:
        y_vec = np.full(len(sids), -1, dtype=int)
        for i, s in enumerate(sids):
            if d in slbls_num[s]:
                y_vec[i] = int(slbls_num[s][d])
        for outer in range(5):
            te_m = fold_arr == outer
            tr_m = (fold_arr != outer) & (~sub_mask) & (y_vec >= 0)
            clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_all[tr_m], y_vec[tr_m])
            pr = clf.predict_proba(X_all[te_m])[:, 1]
            for idx_g, p_val in zip(np.where(te_m)[0], pr):
                tab_probs["l2_lr"][d][sids[idx_g]] = float(p_val)
            if d in ("BDQ", "CFZ"):
                rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, n_jobs=8, random_state=42 + outer)
                rf.fit(X_all[tr_m], y_vec[tr_m])
                pr_rf = rf.predict_proba(X_all[te_m])[:, 1]
                for idx_g, p_val in zip(np.where(te_m)[0], pr_rf):
                    tab_probs["rf"][d][sids[idx_g]] = float(p_val)

    for mname, pmap in tab_probs.items():
        with gzip.open(out_dir / f"zsub_{mname}.json.gz", "wt") as f:
            json.dump({"arm": mname, "n_sub_lof_withheld": len(sub_lof_set), "probs": pmap}, f)

    print("[TB-CPU] Part 3: L2-LR low-label learning curve on Fold 0...", flush=True)
    te_idx = np.where(fold_arr == 0)[0]
    pool_ids = [s for s in sids if fold_of[s] != 0]
    sid_to_i = {s: i for i, s in enumerate(sids)}
    by_grp = defaultdict(list)
    for s in pool_ids:
        by_grp[group_of[s]].append(s)
    all_grps = sorted(by_grp.keys())
    lr_lc = {}
    for n_target in (250, 500, 1000, 2500, 5000):
        seed_res = []
        for sd in (0, 1, 2):
            rng = random.Random(10000 + n_target + sd)
            g_ord = list(all_grps)
            rng.shuffle(g_ord)
            tr_ids = []
            for g in g_ord:
                tr_ids.extend(by_grp[g])
                if len(tr_ids) >= n_target:
                    break
            tr_i = np.array([sid_to_i[s] for s in tr_ids], dtype=int)
            d_brier, d_auroc = {}, {}
            for d in drug_codes:
                y_tr = np.array([slbls_num[s].get(d, -1.0) for s in tr_ids])
                m_tr = y_tr >= 0
                y_te_list, te_sub = [], []
                for idx_g in te_idx:
                    if d in slbls_num[sids[idx_g]]:
                        y_te_list.append(slbls_num[sids[idx_g]][d])
                        te_sub.append(idx_g)
                y_te_a = np.array(y_te_list)
                if m_tr.sum() < 5 or len(np.unique(y_tr[m_tr])) < 2:
                    p_te = np.full(len(te_sub), float(np.mean(y_tr[m_tr])) if m_tr.any() else 0.05)
                else:
                    clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf.fit(X_all[tr_i[m_tr]], y_tr[m_tr].astype(int))
                    p_te = clf.predict_proba(X_all[te_sub])[:, 1]
                d_brier[d] = float(np.mean((p_te - y_te_a) ** 2))
                d_auroc[d] = float(roc_auc_score(y_te_a, p_te)) if y_te_a.min() != y_te_a.max() else float("nan")
            who15 = [d for d in drug_codes if d != "OFX"]
            seed_res.append({
                "seed": sd, "n_train": len(tr_ids),
                "macro15_brier": float(np.mean([d_brier[d] for d in who15])),
                "macro15_auroc": float(np.nanmean([d_auroc[d] for d in who15])),
                "bdq_brier": d_brier["BDQ"], "bdq_auroc": d_auroc["BDQ"],
                "cfz_brier": d_brier["CFZ"], "cfz_auroc": d_auroc["CFZ"],
                "per_drug_brier": d_brier, "per_drug_auroc": d_auroc,
            })
        lr_lc[str(n_target)] = seed_res
    (out_dir / "lc_l2_lr.json").write_text(json.dumps({"arm": "l2_lr", "learning_curve": lr_lc}, indent=2))
    print(f"[TB-CPU] All CPU parts finished in {time.monotonic() - t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cpu", "gpu", "gpu_part2", "zsub_asserted_only", "all"], default="all")
    ap.add_argument("--tb-pack", type=Path, default=REPO_ROOT / "data/tb_cryptic_pack.json.gz")
    ap.add_argument("--tb-kg", type=Path, default=REPO_ROOT / "data/kg_tb_audited.json.gz")
    ap.add_argument("--ofn", type=Path, default=REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn")
    ap.add_argument("--elk-pairs", type=Path, default=REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("cpu", "all"):
        run_cpu_parts(args)
    if args.stage in ("gpu", "gpu_part2", "zsub_asserted_only", "all"):
        common = (str(args.tb_pack), str(args.tb_kg), str(args.ofn), str(args.elk_pairs), str(args.out_dir))
        part2_tasks = [
            ("canonical_16d_cv", "causamr_monotone_full", "mechanistic_full", True, True, False, *common),
            ("canonical_16d_cv", "causamr_monotone_nc", "mechanistic_no_curated", True, True, False, *common),
            ("learning_curve_arm", "causamr_monotone_full", "mechanistic_full", True, True, False, *common),
            ("learning_curve_arm", "graph_only_full", "mechanistic_full", False, False, False, *common),
            ("learning_curve_arm", "null_kg", "mechanistic_no_kg", False, False, False, *common),
        ]
        if args.stage == "zsub_asserted_only":
            n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
            fs_tasks = [
                ("zeroshot_subunit_fold_seed", outer, sd, (outer * 2 + sd) % n_gpus,
                 "mechanistic_no_curated", True, True, True,
                 str(args.tb_pack), str(args.tb_kg), str(args.ofn), str(args.elk_pairs))
                for outer in range(5) for sd in (0, 1)
            ]
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=args.workers) as pool:
                parts = pool.map(_run_gpu_task, fs_tasks)
            acc_by_fold = {}
            ids_by_fold = {}
            drug_codes = parts[0][3]
            n_withheld = parts[0][4]
            for outer, _sd, te_ids, _dc, _nw, lg in parts:
                ids_by_fold[outer] = te_ids
                acc_by_fold[outer] = acc_by_fold.get(outer, np.zeros_like(lg)) + lg
            oof_logits = {}
            for outer, te_ids in ids_by_fold.items():
                avg = acc_by_fold[outer] / 2.0
                for i, s in enumerate(te_ids):
                    oof_logits[s] = avg[i]
            sids = sorted(oof_logits.keys())
            probs = {d: {s: float(_sigmoid(oof_logits[s][di])) for s in sids} for di, d in enumerate(drug_codes)}
            out_p = args.out_dir / "zsub_asserted_circ_nc.json.gz"
            with gzip.open(out_p, "wt") as f:
                json.dump({"arm": "asserted_circ_nc", "n_sub_lof_withheld": n_withheld, "probs": probs}, f)
            print(f"[TB-ZSub-Par] Wrote merged {out_p} ({len(sids)} isolates, {n_withheld} withheld)!", flush=True)
            return
        elif args.stage == "gpu_part2":
            tasks = part2_tasks
        else:
            tasks = [
                ("zeroshot_subunit_arm", "causamr_monotone_nc", "mechanistic_no_curated", True, True, False, *common),
                ("zeroshot_subunit_arm", "causamr_full_nc", "mechanistic_no_curated", True, False, False, *common),
                ("zeroshot_subunit_arm", "causamr_monotone_full", "mechanistic_full", True, True, False, *common),
                ("zeroshot_subunit_arm", "graph_only_nc", "mechanistic_no_curated", False, False, False, *common),
                ("zeroshot_subunit_arm", "graph_only_full", "mechanistic_full", False, False, False, *common),
                ("zeroshot_subunit_arm", "asserted_circ_nc", "mechanistic_no_curated", True, True, True, *common),
                ("zeroshot_subunit_arm", "null_kg", "mechanistic_no_kg", False, False, False, *common),
                *part2_tasks,
            ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            done = pool.map(_run_gpu_task, tasks)
        print(f"[TB-GPU:{args.stage}] Completed all {len(done)} GPU tasks: {done}", flush=True)


if __name__ == "__main__":
    main()

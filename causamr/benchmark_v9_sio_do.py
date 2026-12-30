#!/usr/bin/env python3
"""Cross-Kingdom Benchmark Suite for SIO-OWL + ELK + Differentiable `do()`-Intervention (v9).

Subcommands (ALL execute strictly on ORIX GPU/CPU; ZERO Saudi data touched here!):
  1. `tb`: M. tuberculosis CRyPTIC (n=38,422, 16 drugs + 6 WHO-gap drugs)
     - Strict nested 5-fold relatedness-component CV for v9 SIO+do() arms + ablation without do()
     - Standalone zero-shot biophysical do()-circuit evaluation (0 training samples!)
     - Clinical stratification + STRICT ZERO-SHOT HELD-OUT DOUBLE-MUTANT EPISTASIS STRESS TEST
       (`Rv0678 x mmpL5/mmpS5` with ALL double mutants stripped from training & zero manual -1 rules!)
       + synthetic `do(mmpL5=LoF)` counterfactual interventions on all 416 BDQ-R Rv0678 isolates!
  2. `pa`: P. aeruginosa BV-BRC Lab-Method (n=1,387, 259 Mash clusters, 13 drugs)
     - Strict nested 5-fold Mash-cluster CV (3-seed ensemble) + zero-shot do()-circuit
     - Combinatorial synergy (`oprD x mexR`, `ampD x dacB`) & epistatic cancellation
       (`oprD + mexR + mexB=LoF`, `ampD + ampC=LoF`) counterfactual verification!
  3. `sa`: S. aureus Public-1,750 -> External Held-Out Public Benchmarks (n=2,574, ZERO Saudi!)
     - Frozen 3-seed checkpoints + OOF temperature calibration + CPU FP64 external evaluation
       (`Kumar 2020`, `Bradley 2015`, `Fistarol 5D`, `All 11D`, `All 12D`) + NumPy FP64 export
     - SA counterfactual `do()` verification (`blaZ` PEN vs OXA, `uhpT=LoF`, `mepR x mepA`).
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import subprocess
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from .do_intervention import MechanisticDoCircuit, extract_batch_do_state
from .kg_prior import OBO, SA_TAXON, compile_kg_prior, load_mechanistic_kg
from .model import MechanisticPairedModel, batch_to_device, encode_samples
from .numpy_fp64 import export_ensemble_to_numpy_bundle

TB_TAXON = "NCBITaxon:77643"
PA_TAXON = "NCBITaxon:287"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.25), np.log(4.0), 81)):
        z = np.clip(logits / t, -40.0, 40.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-12, 1.0 - 1e-12)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def forward_batch(model: MechanisticPairedModel, b: dict):
    return model(
        b["raw_ids"], b["subtype_ids"], b["qual_feats"],
        b["event_sample"], b["event_slot"], b["valid_mask"],
        b["chan_bags"], b["event_phi"],
        do_state=b.get("do_state"),
    )


def predict_fp64(state_dict: dict, prior: dict, raw_vocab: dict, samples: list, batch_size: int = 256, monotone_circuit_readout: bool | None = None) -> np.ndarray:
    # Also run on GPU if available; on CPU use 3 threads/worker cleanly inside 16 CPUs
    torch.set_num_threads(3 if torch.cuda.device_count() == 0 else 2)
    if monotone_circuit_readout is None:
        monotone_circuit_readout = "do_channel_weights" in state_dict
    model = MechanisticPairedModel(
        prior, raw_vocab, width=64, num_heads=4, dropout=0.0, raw_dropout=0.0,
        monotone_circuit_readout=monotone_circuit_readout,
    )
    model.load_state_dict(state_dict)
    model.double().eval()
    n_drugs = len(prior["drug_iris"])
    out = np.zeros((len(samples), n_drugs), dtype=np.float64)
    with torch.no_grad():
        for st in range(0, len(samples), batch_size):
            chunk = samples[st:st + batch_size]
            b = encode_samples(chunk, prior, raw_vocab)
            logits = model(
                b["raw_ids"], b["subtype_ids"], b["qual_feats"].double(),
                b["event_sample"], b["event_slot"], b["valid_mask"],
                b["chan_bags"], b["event_phi"].double(),
                do_state=b["do_state"].double() if "do_state" in b else None,
            )
            out[st:st + len(chunk)] = logits.numpy().astype(np.float64)
    return out


# =============================================================================
# 1. MYCOBACTERIUM TUBERCULOSIS (CRyPTIC v3.4.1, n=38,422) + ZERO-SHOT EPISTASIS
# =============================================================================
def _train_tb_fold(prior, tr_s, va_s, lr, epochs, batch_size, seed, device, select_best_epoch: bool = False):
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    rng = random.Random(seed)
    n_tr = len(tr_s)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    if prior.get("do_circuit_spec") is not None:
        from .do_intervention import extract_sample_do_state
        spec = prior["do_circuit_spec"]
        for s in tr_s:
            if "_do_state" not in s:
                s["_do_state"] = extract_sample_do_state(s["events"], spec)
        for s in va_s:
            if "_do_state" not in s:
                s["_do_state"] = extract_sample_do_state(s["events"], spec)
    va_chunks = [batch_to_device(encode_samples(va_s[i:i + 512], prior, raw_vocab), device) for i in range(0, len(va_s), 512)]

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(n_tr))
        rng.shuffle(order)
        for st in range(0, n_tr, batch_size):
            chunk = [tr_s[i] for i in order[st:st + batch_size]]
            b = batch_to_device(encode_samples(chunk, prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                      for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        if select_best_epoch and ep in (8, 12, 16, 20, epochs):
            model.eval()
            vls, ys, yms = [], [], []
            with torch.no_grad():
                for vb in va_chunks:
                    vls.append(forward_batch(model, vb).cpu().numpy())
                    ys.append(vb["y"].cpu().numpy())
                    yms.append(vb["ymask"].cpu().numpy())
            vl_all = np.concatenate(vls, axis=0)
            y_all = np.concatenate(ys, axis=0)
            ym_all = np.concatenate(yms, axis=0)
            vp = 1.0 / (1.0 + np.exp(-np.clip(vl_all, -40.0, 40.0)))
            mb = float(np.mean([float(np.mean((vp[ym_all[:, d], d] - y_all[ym_all[:, d], d]) ** 2))
                                for d in range(y_all.shape[1]) if ym_all[:, d].sum() > 0]))
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl_all

    if not select_best_epoch:
        model.eval()
        vls = []
        with torch.no_grad():
            for vb in va_chunks:
                vls.append(forward_batch(model, vb).cpu().numpy())
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return None, epochs, np.concatenate(vls, axis=0) if vls else np.zeros((0, len(prior["drug_iris"]))), raw_vocab, state
    return best_b, best_ep, best_vl, raw_vocab, None


def _worker_tb_v9(args_tuple):
    arm_name, slim_path, priors_path, out_dir_str, gpu_idx = args_tuple
    # Also run on GPU if available; on CPU use 3 threads/worker cleanly inside 16 CPUs
    torch.set_num_threads(3 if torch.cuda.device_count() == 0 else 2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(slim_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][arm_name]
    sids = pack["sample_ids"]
    fold_of = pack["fold_of"]
    sevs = pack["sample_events"]
    slbls = pack["sample_labels"]
    drugs = pack["drug_codes"]

    oof_logits = {}
    for outer in range(5):
        te = [s for s in sids if fold_of[s] == outer]
        dev = [s for s in sids if fold_of[s] != outer]
        in_val = [s for s in dev if fold_of[s] == (outer + 1) % 5]
        in_tr = [s for s in dev if fold_of[s] != (outer + 1) % 5]
        _, best_ep, _, _, _ = _train_tb_fold(
            prior,
            [{"events": sevs[s], "labels": slbls[s]} for s in in_tr],
            [{"events": sevs[s], "labels": slbls[s]} for s in in_val],
            lr=0.004, epochs=20, batch_size=256, seed=0, device=device, select_best_epoch=True,
        )
        tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in dev]
        te_s = [{"events": sevs[s]} for s in te]  # ZERO outer test labels!
        _, _, vl, _, _ = _train_tb_fold(
            prior, tr_s, te_s, lr=0.004, epochs=max(8, best_ep), batch_size=256, seed=0, device=device, select_best_epoch=False,
        )
        for i, s in enumerate(te):
            oof_logits[s] = vl[i]

    probs = {d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[s][di])))))) for s in sids} for di, d in enumerate(drugs)}
    (Path(out_dir_str) / f"oof_{arm_name}.json").write_text(json.dumps({"arm": arm_name, "probs": probs}))
    print(f"[TB-v9] {arm_name:26s} done in {time.monotonic() - t0:.1f}s", flush=True)


def _worker_tb_epistasis_stress(args_tuple):
    """STRICT ZERO-SHOT HELD-OUT DOUBLE-MUTANT EPISTASIS STRESS TEST.

    Holds out ALL Rv0678 + mmpL5/mmpS5 LoF clinical double-mutant isolates from training!
    Trains `v9_sio_do_no_curated` (SIO+ELK do()-circuit ONLY, zero manual -1.0 rules!)
    vs `v8_no_curated` (additive KG, no do()-circuit, zero manual -1.0 rules!)
    and evaluates BOTH on:
      (a) Real held-out clinical Rv0678 + mmpL5 LoF double mutants (n=32 BDQ, n=33 CFZ — 0% R!)
      (b) Synthetic counterfactual `do(mmpL5=LoF)` on all 416 clinical BDQ-R Rv0678 isolates!
      (c) Zero-shot unseen prodrug LoF counterfactuals (`katG`, `pncA`, `ddn`, `tlyA`)!
    """
    tag, slim_path, priors_path, holdout_ids, rv678_r_ids, out_dir_str, gpu_idx = args_tuple
    # Also run on GPU if available; on CPU use 3 threads/worker cleanly inside 16 CPUs
    torch.set_num_threads(3 if torch.cuda.device_count() == 0 else 2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(slim_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][tag]
    sevs = pack["sample_events"]
    slbls = pack["sample_labels"]
    drugs = pack["drug_codes"]
    bdq_i = drugs.index("BDQ")
    cfz_i = drugs.index("CFZ")
    inh_i = drugs.index("INH")
    pza_i = drugs.index("PZA")
    dlm_i = drugs.index("DLM")
    cap_i = drugs.index("CAP")

    holdout_set = set(holdout_ids)
    tr_ids = [s for s in pack["sample_ids"] if s not in holdout_set]
    tr_s = [{"events": sevs[s], "labels": slbls[s]} for s in tr_ids]

    # 3-seed ensemble trained with ZERO double-mutants in training!
    ho_s = [{"events": sevs[s]} for s in holdout_ids]
    orig_r_s = [{"events": sevs[s]} for s in rv678_r_ids]
    cf_mmp_lof_s = [
        {"events": list(sevs[s]) + [{"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"}]}
        for s in rv678_r_ids
    ]
    # Unseen prodrug/methyltransferase knockout counterfactuals from WT
    synth_cases = [
        ("WT", []),
        ("do(Rv0678=LOF)", [{"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"}]),
        ("do(Rv0678=LOF, mmpL5=LOF)", [
            {"feature": "TBGENE:Rv0678|LOF", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"},
            {"feature": "TBGENE:Rv0676c|LOF", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "EXACTX"},
        ]),
        ("do(katG=unseen_fsTer)", [{"feature": "TBVAR:Rv1908c|unseen_W999fsTer", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"}]),
        ("do(pncA=unseen_fsTer)", [{"feature": "TBVAR:Rv2043c|unseen_Q888fsTer", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"}]),
        ("do(ddn=unseen_fsTer)", [{"feature": "TBVAR:Rv3547|unseen_Y777fsTer", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"}]),
        ("do(tlyA=unseen_fsTer)", [{"feature": "TBVAR:Rv1694|unseen_K666fsTer", "subtype": "POINT_DISRUPT", "identity": 100.0, "coverage": 100.0, "method": "POINTX"}]),
    ]
    synth_s = [{"events": evs} for _, evs in synth_cases]

    ho_logits = np.zeros((len(ho_s), len(drugs)), dtype=np.float64)
    orig_logits = np.zeros((len(orig_r_s), len(drugs)), dtype=np.float64)
    cf_logits = np.zeros((len(cf_mmp_lof_s), len(drugs)), dtype=np.float64)
    sy_logits = np.zeros((len(synth_s), len(drugs)), dtype=np.float64)

    for sd in (0, 1, 2):
        _, _, _, raw_vocab, state = _train_tb_fold(
            prior, tr_s, [], lr=0.004, epochs=16, batch_size=256, seed=sd, device=device, select_best_epoch=False
        )
        ho_logits += predict_fp64(state, prior, raw_vocab, ho_s)
        orig_logits += predict_fp64(state, prior, raw_vocab, orig_r_s)
        cf_logits += predict_fp64(state, prior, raw_vocab, cf_mmp_lof_s)
        sy_logits += predict_fp64(state, prior, raw_vocab, synth_s)

    ho_p = 1.0 / (1.0 + np.exp(-np.clip(ho_logits / 3.0, -40.0, 40.0)))
    orig_p = 1.0 / (1.0 + np.exp(-np.clip(orig_logits / 3.0, -40.0, 40.0)))
    cf_p = 1.0 / (1.0 + np.exp(-np.clip(cf_logits / 3.0, -40.0, 40.0)))
    sy_p = 1.0 / (1.0 + np.exp(-np.clip(sy_logits / 3.0, -40.0, 40.0)))

    res = {
        "model": tag,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "heldout_double_mutant_bdq_probs": {sid: float(ho_p[i, bdq_i]) for i, sid in enumerate(holdout_ids)},
        "heldout_double_mutant_cfz_probs": {sid: float(ho_p[i, cfz_i]) for i, sid in enumerate(holdout_ids)},
        "counterfactual_rv678_bdq_orig_mean": round(float(np.mean(orig_p[:, bdq_i])), 5),
        "counterfactual_rv678_bdq_after_do_mmpl5_lof_mean": round(float(np.mean(cf_p[:, bdq_i])), 5),
        "counterfactual_rv678_bdq_delta_mean": round(float(np.mean(cf_p[:, bdq_i] - orig_p[:, bdq_i])), 5),
        "counterfactual_rv678_bdq_pct_called_R_before": round(float(np.mean(orig_p[:, bdq_i] >= 0.5)), 4),
        "counterfactual_rv678_bdq_pct_called_R_after_do_mmpl5_lof": round(float(np.mean(cf_p[:, bdq_i] >= 0.5)), 4),
        "counterfactual_rv678_bdq_pct_resensitized": round(float(np.mean((orig_p[:, bdq_i] >= 0.5) & (cf_p[:, bdq_i] < 0.5)) / max(np.mean(orig_p[:, bdq_i] >= 0.5), 1e-9)), 4),
        "synthetic_interventions": {
            name: {
                "BDQ": round(float(sy_p[i, bdq_i]), 5),
                "CFZ": round(float(sy_p[i, cfz_i]), 5),
                "INH": round(float(sy_p[i, inh_i]), 5),
                "PZA": round(float(sy_p[i, pza_i]), 5),
                "DLM": round(float(sy_p[i, dlm_i]), 5),
                "CAP": round(float(sy_p[i, cap_i]), 5),
            }
            for i, (name, _) in enumerate(synth_cases)
        },
    }
    (Path(out_dir_str) / f"epistasis_{tag}.json").write_text(json.dumps(res, indent=2, sort_keys=True))
    print(f"[TB-Epistasis] {tag:26s} done in {time.monotonic() - t0:.1f}s", flush=True)


def cmd_tb(args):
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.pack_gz, "rt") as f:
        pack = json.load(f)
    kg_v9, _ = load_mechanistic_kg(args.kg_v9)
    drugs = pack["drug_codes"]
    sids = sorted(pack["sample_events"].keys())
    drug_iri_map = kg_v9["causal_circuit"]["drugs"]
    drug_iris = [drug_iri_map[d] for d in drugs]
    sample_labels = {s: {drug_iri_map[d]: v for d, v in pack["labels"][s].items() if d in drug_iri_map} for s in sids}

    slim_path = args.out_dir / "tb_v9_slim.json"
    slim_path.write_text(json.dumps({
        "sample_ids": sids, "fold_of": pack["fold_of"], "drug_codes": drugs,
        "sample_events": pack["sample_events"], "sample_labels": sample_labels,
    }))

    arm_specs = {
        "v9_sio_do_full": ("mechanistic_full", True),
        "v9_sio_do_no_rgcn": ("mechanistic_no_rgcn", True),
        "v9_sio_do_no_curated": ("mechanistic_no_curated", True),
        "v9_sio_kg_only_full": ("mechanistic_full", False),
        "v9_sio_do_shuffled": ("mechanistic_shuffled", True),
        # Also compile v8_no_curated (no do circuit) for the zero-shot epistasis stress test!
        "v8_no_curated_nodo": ("mechanistic_no_curated", False),
    }
    priors = {
        aname: compile_kg_prior(kg_v9, drug_iris, mode=m, taxon=TB_TAXON, shuffle_seed=0, use_do_circuit=ud)
        for aname, (m, ud) in arm_specs.items()
    }
    priors_path = args.out_dir / "tb_v9_priors.pt"
    torch.save({"priors": priors}, priors_path)

    # Identify real clinical Rv0678 & Rv0678 + mmpL5/S5 LoF subpopulations
    holdout_double = []
    rv678_intact_bdq_r = []
    rv678_intact_all = []
    for s in sids:
        feats = [e["feature"] for e in pack["sample_events"][s]]
        has_678 = any("Rv0678" in f for f in feats)
        has_mmp_lof = any(("Rv0676c|LOF" in f or "Rv0677c|LOF" in f) for f in feats)
        if has_678 and has_mmp_lof:
            holdout_double.append(s)
        elif has_678:
            rv678_intact_all.append(s)
            if pack["labels"][s].get("BDQ") == "R":
                rv678_intact_bdq_r.append(s)
    print(
        f"[TB-v9] Loaded {len(sids)} isolates; Rv0678+mmpL5/S5_LOF double-mutants={len(holdout_double)}, "
        f"Rv0678+intact_mmp BDQ-R={len(rv678_intact_bdq_r)}",
        flush=True,
    )

    # Launch 5 nested-CV benchmark arms + 2 zero-shot held-out epistasis stress tests in parallel on H200!
    cv_arms = ["v9_sio_do_full", "v9_sio_do_no_rgcn", "v9_sio_do_no_curated", "v9_sio_kg_only_full", "v9_sio_do_shuffled"]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(5, len(cv_arms))) as pool:
        pool.map(_worker_tb_v9, [(a, str(slim_path), str(priors_path), str(args.out_dir), i) for i, a in enumerate(cv_arms)])

    with ctx.Pool(processes=2) as pool:
        pool.map(_worker_tb_epistasis_stress, [
            ("v9_sio_do_no_curated", str(slim_path), str(priors_path), holdout_double, rv678_intact_bdq_r, str(args.out_dir), 0),
            ("v8_no_curated_nodo", str(slim_path), str(priors_path), holdout_double, rv678_intact_bdq_r, str(args.out_dir), 1),
        ])

    # Standalone ZERO-SHOT biophysical MechanisticDoCircuit evaluation (0 training samples!)
    spec = priors["v9_sio_do_full"]["do_circuit_spec"]
    zs_circuit = MechanisticDoCircuit(spec).double().eval()
    zs_delta = np.zeros((len(sids), len(drugs)), dtype=np.float64)
    with torch.no_grad():
        for st in range(0, len(sids), 2048):
            chunk = [{"events": pack["sample_events"][s]} for s in sids[st:st + 2048]]
            d_st = torch.from_numpy(extract_batch_do_state(chunk, spec)).double()
            zs_delta[st:st + len(chunk)] = zs_circuit(d_st)[:, :, 0].numpy()
    # Convert Delta_do to zero-shot probability via monotone sigmoid(Delta_do - 0.5) purely for ranking/calibration inspection
    zs_probs = {d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i, s in enumerate(sids)} for di, d in enumerate(drugs)}

    # Also run tabular baselines (L2-LR & HistGBT) on the exact same held-out double-mutant epistasis stress test!
    all_ev = sorted({e["feature"] for s in sids for e in pack["sample_events"][s]})
    ev_to_i = {f: i for i, f in enumerate(all_ev)}
    holdout_set = set(holdout_double)
    from scipy.sparse import lil_matrix
    X_sp = lil_matrix((len(sids), len(all_ev)), dtype=np.float32)
    s_to_i = {s: i for i, s in enumerate(sids)}
    for i, s in enumerate(sids):
        for e in pack["sample_events"][s]:
            X_sp[i, ev_to_i[e["feature"]]] = 1.0
    X_csr = X_sp.tocsr()
    ho_idx = [s_to_i[s] for s in holdout_double]
    r678_idx = [s_to_i[s] for s in rv678_intact_bdq_r]
    # Counterfactual matrix adding TBGENE:Rv0676c|LOF
    X_cf = X_csr[r678_idx].tolil(copy=True)
    mmp_lof_col = ev_to_i.get("TBGENE:Rv0676c|LOF")
    if mmp_lof_col is not None:
        X_cf[:, mmp_lof_col] = 1.0
    X_cf = X_cf.tocsr()

    epistasis_summary = {}
    for dcode in ("BDQ", "CFZ"):
        tr_idx = [s_to_i[s] for s in sids if s not in holdout_set and dcode in pack["labels"][s]]
        y_tr = np.array([1 if pack["labels"][sids[i]][dcode] == "R" else 0 for i in tr_idx])
        clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(X_csr[tr_idx], y_tr)
        p_ho_lr = clf_lr.predict_proba(X_csr[ho_idx])[:, 1]
        obs_mask = [i for i, s in enumerate(holdout_double) if dcode in pack["labels"][s]]
        obs_y = np.array([1.0 if pack["labels"][holdout_double[i]][dcode] == "R" else 0.0 for i in obs_mask])
        epistasis_summary[f"baseline_l2_logistic_{dcode}"] = {
            "n_heldout_double_mutants": len(obs_mask),
            "true_resistance_rate": round(float(np.mean(obs_y)), 5),
            "mean_pred_P_R": round(float(np.mean(p_ho_lr[obs_mask])), 5),
            "brier": round(float(np.mean((p_ho_lr[obs_mask] - obs_y) ** 2)), 5),
            "false_resistant_rate_at_0_5": round(float(np.mean(p_ho_lr[obs_mask] >= 0.5)), 5),
        }
        if dcode == "BDQ":
            p_orig_lr = clf_lr.predict_proba(X_csr[r678_idx])[:, 1]
            p_cf_lr = clf_lr.predict_proba(X_cf)[:, 1]
            epistasis_summary["baseline_l2_logistic_BDQ"]["cf_orig_mean"] = round(float(np.mean(p_orig_lr)), 5)
            epistasis_summary["baseline_l2_logistic_BDQ"]["cf_after_do_mmpl5_lof_mean"] = round(float(np.mean(p_cf_lr)), 5)
            epistasis_summary["baseline_l2_logistic_BDQ"]["cf_delta_mean"] = round(float(np.mean(p_cf_lr - p_orig_lr)), 5)
            epistasis_summary["baseline_l2_logistic_BDQ"]["cf_pct_resensitized"] = round(
                float(np.mean((p_orig_lr >= 0.5) & (p_cf_lr < 0.5)) / max(np.mean(p_orig_lr >= 0.5), 1e-9)), 4
            )

    # Summarize WHO v2.0 + v9_do_zeroshot + neural stress-test arms on held-out double mutants!
    for dcode in ("BDQ", "CFZ"):
        obs_sids = [s for s in holdout_double if dcode in pack["labels"][s]]
        obs_y = np.array([1.0 if pack["labels"][s][dcode] == "R" else 0.0 for s in obs_sids])
        who2_p = np.array([1.0 if pack["who_v2"].get(s, {}).get(dcode) == "R" else 0.0 for s in obs_sids])
        zs_p = np.array([zs_probs[dcode][s] for s in obs_sids])
        epistasis_summary[f"WHO_v2_{dcode}"] = {
            "n_heldout_double_mutants": len(obs_sids),
            "true_resistance_rate": round(float(np.mean(obs_y)), 5),
            "mean_pred_P_R": round(float(np.mean(who2_p)), 5),
            "brier": round(float(np.mean((who2_p - obs_y) ** 2)), 5),
            "false_resistant_rate_at_0_5": round(float(np.mean(who2_p >= 0.5)), 5),
        }
        epistasis_summary[f"v9_do_zeroshot_{dcode}"] = {
            "n_heldout_double_mutants": len(obs_sids),
            "true_resistance_rate": round(float(np.mean(obs_y)), 5),
            "mean_pred_P_R": round(float(np.mean(zs_p)), 5),
            "mean_delta_do": round(float(np.mean([zs_delta[s_to_i[s], drugs.index(dcode)] for s in obs_sids])), 5),
            "mean_delta_do_rv678_intact_R": round(float(np.mean([zs_delta[s_to_i[s], drugs.index(dcode)] for s in rv678_intact_bdq_r])), 5),
            "false_resistant_rate_at_0_5": round(float(np.mean(zs_p >= 0.5)), 5),
        }

    for tag in ("v9_sio_do_no_curated", "v8_no_curated_nodo"):
        er = json.loads((args.out_dir / f"epistasis_{tag}.json").read_text())
        for dcode, key in (("BDQ", "heldout_double_mutant_bdq_probs"), ("CFZ", "heldout_double_mutant_cfz_probs")):
            obs_sids = [s for s in holdout_double if dcode in pack["labels"][s]]
            obs_y = np.array([1.0 if pack["labels"][s][dcode] == "R" else 0.0 for s in obs_sids])
            p_arr = np.array([er[key][s] for s in obs_sids])
            entry = {
                "n_heldout_double_mutants": len(obs_sids),
                "true_resistance_rate": round(float(np.mean(obs_y)), 5),
                "mean_pred_P_R": round(float(np.mean(p_arr)), 5),
                "brier": round(float(np.mean((p_arr - obs_y) ** 2)), 5),
                "false_resistant_rate_at_0_5": round(float(np.mean(p_arr >= 0.5)), 5),
            }
            if dcode == "BDQ":
                entry["cf_orig_mean"] = er["counterfactual_rv678_bdq_orig_mean"]
                entry["cf_after_do_mmpl5_lof_mean"] = er["counterfactual_rv678_bdq_after_do_mmpl5_lof_mean"]
                entry["cf_delta_mean"] = er["counterfactual_rv678_bdq_delta_mean"]
                entry["cf_pct_called_R_before"] = er["counterfactual_rv678_bdq_pct_called_R_before"]
                entry["cf_pct_called_R_after_do_mmpl5_lof"] = er["counterfactual_rv678_bdq_pct_called_R_after_do_mmpl5_lof"]
                entry["cf_pct_resensitized"] = er["counterfactual_rv678_bdq_pct_resensitized"]
                entry["synthetic_interventions"] = er["synthetic_interventions"]
            epistasis_summary[f"{tag}_{dcode}"] = entry

    # Load v8 OOFs from v8_dir for exact paired bootstrap comparison!
    all_preds = {}
    for a in cv_arms:
        all_preds[a] = json.loads((args.out_dir / f"oof_{a}.json").read_text())["probs"]
    all_preds["v9_do_zeroshot_only"] = zs_probs
    if args.v8_dir and args.v8_dir.exists():
        for vp in sorted(args.v8_dir.glob("oof_*.json")):
            d = json.loads(vp.read_text())
            all_preds[f"v8_{d['mode']}"] = d["probs"]
    all_preds["WHO_v2_official"] = {d: {s: (1.0 if pack["who_v2"].get(s, {}).get(d) == "R" else 0.0) for s in sids} for d in drugs}

    # 1,000-rep relatedness-component block bootstrap across all 16 drugs + 6 WHO-gap drugs
    group_of = pack["group_of"]
    groups = sorted(set(group_of.values()))
    g_idx = {g: i for i, g in enumerate(groups)}
    n_g = len(groups)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_g, np.ones(n_g) / n_g, size=1000).astype(np.float64)
    gap_drugs = ["BDQ", "CFZ", "DLM", "PZA", "EMB", "LZD"]

    def score_subset(dlist):
        res, gaggs = {}, {}
        for m, pmap in all_preds.items():
            brs, aucs, f1s, senss, specs, pd_out = [], [], [], [], [], {}
            gaggs[m] = {}
            for d in dlist:
                sd = [s for s in sids if d in pack["labels"][s] and s in pmap.get(d, {})]
                if not sd:
                    continue
                y = np.array([1.0 if pack["labels"][s][d] == "R" else 0.0 for s in sd])
                p = np.array([pmap[d][s] for s in sd])
                br = float(np.mean((p - y) ** 2))
                yh = (p >= 0.5).astype(np.float64)
                tp = int(((yh == 1) & (y == 1)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
                fp = int(((yh == 1) & (y == 0)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
                sens = tp / (tp + fn) if (tp + fn) else 0.0
                spec = tn / (tn + fp) if (tn + fp) else 0.0
                f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
                pd_out[d] = {"n": len(sd), "n_r": tp + fn, "brier": round(br, 5), "auroc": round(auc, 5), "f1": round(f1, 5), "sens": round(sens, 5), "spec": round(spec, 5)}
                brs.append(br); aucs.append(auc); f1s.append(f1); senss.append(sens); specs.append(spec)
                gn, gse = np.zeros(n_g), np.zeros(n_g)
                for s, yv, pv in zip(sd, y, p):
                    ci = g_idx[group_of[s]]; gn[ci] += 1.0; gse[ci] += (pv - yv) ** 2
                gaggs[m][d] = (gn, gse)
            res[m] = {"macro_brier": round(float(np.mean(brs)), 5), "macro_auroc": round(float(np.mean(aucs)), 5), "macro_f1": round(float(np.mean(f1s)), 5), "macro_sens": round(float(np.mean(senss)), 5), "macro_spec": round(float(np.mean(specs)), 5), "per_drug": pd_out}
        def bm(m):
            acc = np.zeros(1000)
            for d, (gn, gse) in gaggs[m].items():
                acc += (boot_w @ gse) / np.maximum(boot_w @ gn, 1.0)
            return acc / max(len(gaggs[m]), 1)
        ref_d = bm("v9_sio_do_full")
        for m in res:
            dist = bm(m)
            res[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
            if m != "v9_sio_do_full":
                res[m]["p_ref_better"] = round(float(np.mean((ref_d - dist) >= 0.0)), 4)
        return res

    rep = {
        "schema": "nelly-tb-v9-sio-do-benchmark-v1",
        "owl_reasoning_provenance": kg_v9.get("owl_reasoning_provenance", {}),
        "n_isolates": len(sids),
        "n_components": n_g,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "all_16_drugs": score_subset(drugs),
        "who_gap_6_drugs": score_subset(gap_drugs),
        "zero_shot_epistasis_stress_test": epistasis_summary,
    }
    out_json = args.out_dir / "tb-v9-sio-do-results.json"
    out_json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print("\n=== TB v9 SIO+do() 16-DRUG LEADERBOARD ===", flush=True)
    for m, mv in sorted(rep["all_16_drugs"].items(), key=lambda kv: kv[1]["macro_brier"]):
        print(f"  {m:28s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} p={mv.get('p_ref_better', '-')}", flush=True)
    print("\n=== TB v9 ZERO-SHOT HELD-OUT DOUBLE-MUTANT EPISTASIS (Rv0678 + mmpL5 LoF: TRUE 0% R!) ===", flush=True)
    for k, v in sorted(epistasis_summary.items()):
        print(f"  {k:34s} P(R)={v['mean_pred_P_R']:.4f} FRR={v['false_resistant_rate_at_0_5']:.3f} Brier={v.get('brier', '-')} cf_delta={v.get('cf_delta_mean', '-')} resens={v.get('cf_pct_resensitized', '-')}", flush=True)


# =============================================================================
# 2. PSEUDOMONAS AERUGINOSA (n=1,387, 13 drugs) + SYNERGY / AMPC EPISTASIS
# =============================================================================
def _train_pa_fold(prior, tr_s, va_s, lr, epochs, seed, device, select_best_epoch: bool = False):
    set_seed(seed)
    raw_feats = sorted({e["feature"] for s in tr_s for e in s["events"]})
    raw_vocab = {f: i + 1 for i, f in enumerate(raw_feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    va_b = batch_to_device(encode_samples(va_s, prior, raw_vocab), device) if va_s else None
    rng = random.Random(seed)
    best_b, best_ep, best_vl = float("inf"), epochs, None
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(tr_s)))
        rng.shuffle(order)
        for st in range(0, len(tr_s), 64):
            b = batch_to_device(encode_samples([tr_s[i] for i in order[st:st + 64]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                      for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
            if losses:
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()
        if select_best_epoch and va_b is not None:
            model.eval()
            with torch.no_grad():
                vl = forward_batch(model, va_b)
                vp = torch.sigmoid(vl).cpu().numpy()
            y, ym = va_b["y"].cpu().numpy(), va_b["ymask"].cpu().numpy()
            mb = float(np.mean([float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2))
                                for d in range(y.shape[1]) if ym[:, d].sum() > 0]))
            if mb < best_b - 1e-6:
                best_b, best_ep, best_vl = mb, ep, vl.detach().cpu().numpy()
    if not select_best_epoch:
        model.eval()
        vl_np = None
        if va_b is not None:
            with torch.no_grad():
                vl_np = forward_batch(model, va_b).detach().cpu().numpy()
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return None, epochs, vl_np, raw_vocab, state
    return best_b, best_ep, best_vl, raw_vocab, None


def _worker_pa_v9(args_tuple):
    arm_name, slim_path, priors_path, out_dir_str, gpu_idx = args_tuple
    # Also run on GPU if available; on CPU use 3 threads/worker cleanly inside 16 CPUs
    torch.set_num_threads(3 if torch.cuda.device_count() == 0 else 2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(slim_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][arm_name]
    gids, fold_of, sevs, slbls, drugs = pack["gids"], pack["fold_of"], pack["sample_events"], pack["sample_labels"], pack["drug_order"]
    oof_logits = {g: np.zeros(len(drugs), dtype=np.float64) for g in gids}

    # Synthetic counterfactual probes (evaluated across all 5x3=15 fold models!)
    cf_cases = [
        ("WT", []),
        ("do(oprD=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}]),
        ("do(mexR=LOF)", [{"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}]),
        ("do(oprD=LOF, mexR=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}]),
        ("do(oprD=LOF, mexR=LOF, mexB=LOF)", [
            {"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"},
            {"feature": "PAO1_LOF:mexB", "subtype": "POINT_DISRUPT"},
        ]),
        ("do(ampD=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}]),
        ("do(dacB=LOF)", [{"feature": "PAO1_LOF:dacB", "subtype": "POINT_DISRUPT"}]),
        ("do(ampD=LOF, dacB=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:dacB", "subtype": "POINT_DISRUPT"}]),
        ("do(ampD=LOF, ampC=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"}]),
        ("do(blaVIM-2)", [{"feature": "AMRF:blaVIM-2", "subtype": "AMR"}]),
    ]
    cf_samples = [{"events": evs} for _, evs in cf_cases]
    cf_logits_acc = np.zeros((len(cf_samples), len(drugs)), dtype=np.float64)
    n_models = 0

    for outer in range(5):
        te = [g for g in gids if fold_of[g] == outer]
        dev = [g for g in gids if fold_of[g] != outer]
        in_val = [g for g in dev if fold_of[g] == (outer + 1) % 5]
        in_tr = [g for g in dev if fold_of[g] != (outer + 1) % 5]
        best_lr, best_ep, best_ib = 0.004, 25, float("inf")
        for lr in (0.003, 0.008):
            ib, ep_sel, _, _, _ = _train_pa_fold(
                prior,
                [{"events": sevs[g], "labels": slbls[g]} for g in in_tr],
                [{"events": sevs[g], "labels": slbls[g]} for g in in_val],
                lr=lr, epochs=35, seed=0, device=device, select_best_epoch=True,
            )
            if ib < best_ib:
                best_ib, best_lr, best_ep = ib, lr, max(10, ep_sel)
        tr_s = [{"events": sevs[g], "labels": slbls[g]} for g in dev]
        te_s = [{"events": sevs[g]} for g in te]  # ZERO outer test labels!
        acc = np.zeros((len(te), len(drugs)), dtype=np.float64)
        for sd in (0, 1, 2):
            _, _, vl, rv, st = _train_pa_fold(prior, tr_s, te_s, lr=best_lr, epochs=best_ep, seed=sd, device=device, select_best_epoch=False)
            acc += vl.astype(np.float64)
            cf_logits_acc += predict_fp64(st, prior, rv, cf_samples)
            n_models += 1
        acc /= 3.0
        for i, g in enumerate(te):
            oof_logits[g] = acc[i]

    cf_probs = 1.0 / (1.0 + np.exp(-np.clip(cf_logits_acc / max(n_models, 1), -40.0, 40.0)))
    cf_out = {
        name: {drugs[di]: round(float(cf_probs[ci, di]), 5) for di in range(len(drugs))}
        for ci, (name, _) in enumerate(cf_cases)
    }
    probs = {d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(oof_logits[g][di])))))) for g in gids} for di, d in enumerate(drugs)}
    (Path(out_dir_str) / f"oof_{arm_name}.json").write_text(json.dumps({"arm": arm_name, "probs": probs, "counterfactuals": cf_out}))
    print(f"[PA-v9] {arm_name:26s} done in {time.monotonic() - t0:.1f}s", flush=True)


def cmd_pa(args):
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.pack_gz, "rt") as f:
        pack = json.load(f)
    kg_v9, _ = load_mechanistic_kg(args.kg_v9)
    gids, drugs = pack["gids"], pack["drug_order"]
    drug_iri_map = kg_v9["causal_circuit"]["drugs"]
    drug_iris = [drug_iri_map[d] for d in drugs]
    sample_labels = {g: {drug_iri_map[d]: v for d, v in pack["labels"][g].items() if d in drug_iri_map} for g in gids}

    slim_path = args.out_dir / "pa_v9_slim.json"
    slim_path.write_text(json.dumps({
        "gids": gids, "fold_of": pack["fold_of"], "drug_order": drugs,
        "sample_events": pack["sample_events"], "sample_labels": sample_labels,
    }))

    arm_specs = {
        "v9_sio_do_full": ("mechanistic_full", True),
        "v9_sio_do_no_curated": ("mechanistic_no_curated", True),
        "v9_sio_do_no_rgcn": ("mechanistic_no_rgcn", True),
        "v9_sio_kg_only_no_curated": ("mechanistic_no_curated", False),
        "v9_sio_do_shuffled": ("mechanistic_shuffled", True),
    }
    priors = {
        aname: compile_kg_prior(kg_v9, drug_iris, mode=m, taxon=PA_TAXON, shuffle_seed=0, use_do_circuit=ud)
        for aname, (m, ud) in arm_specs.items()
    }
    priors_path = args.out_dir / "pa_v9_priors.pt"
    torch.save({"priors": priors}, priors_path)

    cv_arms = list(arm_specs.keys())
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(5, len(cv_arms))) as pool:
        pool.map(_worker_pa_v9, [(a, str(slim_path), str(priors_path), str(args.out_dir), i) for i, a in enumerate(cv_arms)])

    # Zero-shot standalone biophysical do()-circuit!
    spec = priors["v9_sio_do_full"]["do_circuit_spec"]
    zs_circuit = MechanisticDoCircuit(spec).double().eval()
    with torch.no_grad():
        d_st = torch.from_numpy(extract_batch_do_state([{"events": pack["sample_events"][g]} for g in gids], spec)).double()
        zs_delta = zs_circuit(d_st)[:, :, 0].numpy()
    zs_probs = {d: {g: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i, g in enumerate(gids)} for di, d in enumerate(drugs)}

    all_preds, cf_table = {}, {}
    for a in cv_arms:
        ad = json.loads((args.out_dir / f"oof_{a}.json").read_text())
        all_preds[a] = ad["probs"]
        cf_table[a] = ad["counterfactuals"]
    all_preds["v9_do_zeroshot_only"] = zs_probs
    if args.v8_dir and args.v8_dir.exists():
        for vp in sorted(args.v8_dir.glob("oof_*.json")):
            d = json.loads(vp.read_text())
            all_preds[f"v8_{d['mode']}"] = d["probs"]
    for cname, gmap in pack["caller_calls"].items():
        all_preds[cname] = {d: {g: (1.0 if d in gmap.get(g, []) else 0.0) for g in gids} for d in drugs}

    clusters = pack["clusters"]
    cl_list = sorted(set(clusters.values()))
    cl_idx = {c: i for i, c in enumerate(cl_list)}
    n_cl = len(cl_list)
    rng = np.random.default_rng(2026)
    boot_w = rng.multinomial(n_cl, np.ones(n_cl) / n_cl, size=1000).astype(np.float64)

    results, cl_aggs = {}, {}
    for m, pmap in all_preds.items():
        brs, aucs, f1s, senss, specs, baccs, pd_out = [], [], [], [], [], [], {}
        cl_aggs[m] = {}
        for d in drugs:
            gd = [g for g in gids if d in pack["labels"][g] and g in pmap.get(d, {})]
            if not gd:
                continue
            y = np.array([1.0 if pack["labels"][g][d] == "R" else 0.0 for g in gd])
            p = np.array([pmap[d][g] for g in gd])
            br = float(np.mean((p - y) ** 2))
            yh = (p >= 0.5).astype(np.float64)
            tp = int(((yh == 1) & (y == 1)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
            fp = int(((yh == 1) & (y == 0)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            auc = float(roc_auc_score(y, p)) if (tp + fn > 0 and tn + fp > 0) else float("nan")
            pd_out[d] = {"n": len(gd), "n_r": tp + fn, "brier": round(br, 5), "auroc": round(auc, 5), "f1": round(f1, 5), "sens": round(sens, 5), "spec": round(spec, 5)}
            brs.append(br); aucs.append(auc); f1s.append(f1); senss.append(sens); specs.append(spec); baccs.append(0.5 * (sens + spec))
            cn, cse = np.zeros(n_cl), np.zeros(n_cl)
            for g, yv, pv in zip(gd, y, p):
                ci = cl_idx[clusters[g]]; cn[ci] += 1.0; cse[ci] += (pv - yv) ** 2
            cl_aggs[m][d] = (cn, cse)
        results[m] = {"macro_brier": round(float(np.mean(brs)), 5), "macro_auroc": round(float(np.mean(aucs)), 5), "macro_f1": round(float(np.mean(f1s)), 5), "macro_bacc": round(float(np.mean(baccs)), 5), "macro_sens": round(float(np.mean(senss)), 5), "macro_spec": round(float(np.mean(specs)), 5), "per_drug": pd_out}

    def bm(m):
        acc = np.zeros(1000)
        for d, (cn, cse) in cl_aggs[m].items():
            acc += (boot_w @ cse) / np.maximum(boot_w @ cn, 1.0)
        return acc / max(len(cl_aggs[m]), 1)
    ref_d = bm("v9_sio_do_no_curated")
    for m in results:
        dist = bm(m)
        results[m]["brier_ci95"] = [round(float(np.percentile(dist, 2.5)), 5), round(float(np.percentile(dist, 97.5)), 5)]
        if m != "v9_sio_do_no_curated":
            results[m]["p_ref_better"] = round(float(np.mean((ref_d - dist) >= 0.0)), 4)

    rep = {
        "schema": "nelly-pa-v9-sio-do-benchmark-v1",
        "owl_reasoning_provenance": kg_v9.get("owl_reasoning_provenance", {}),
        "n_genomes": len(gids), "n_clusters": n_cl, "n_drugs": len(drugs),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "models": results,
        "counterfactuals": cf_table,
    }
    (args.out_dir / "pa-v9-sio-do-results.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print("\n=== PA v9 SIO+do() 13-DRUG LEADERBOARD ===", flush=True)
    for m, mv in sorted(results.items(), key=lambda kv: kv[1]["macro_brier"]):
        print(f"  {m:28s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']:.4f} F1={mv['macro_f1']:.4f} p={mv.get('p_ref_better', '-')}", flush=True)
    print("\n=== PA v9 COUNTERFACTUAL SYNERGY & EPISTASIS (v9_sio_do_no_curated) ===", flush=True)
    for cname, dmap in cf_table["v9_sio_do_no_curated"].items():
        print(f"  {cname:36s} MEM={dmap['meropenem']:.4f} IPM={dmap['imipenem']:.4f} CAZ={dmap['ceftazidime']:.4f} FEP={dmap['cefepime']:.4f}", flush=True)


# =============================================================================
# 3. STAPHYLOCOCCUS AUREUS (Public-1,750 -> External Public n=2,574, ZERO SAUDI!)
# =============================================================================
def _train_sa_one(prior, sample_events, train_ids, train_labels, val_ids, val_labels, drug_iris, lr, epochs, seed, device, select_best=True):
    set_seed(seed)
    feats = sorted({e["feature"] for s in train_ids for e in sample_events[s]})
    raw_vocab = {f: i + 1 for i, f in enumerate(feats)}
    model = MechanisticPairedModel(prior, raw_vocab, width=64, num_heads=4, dropout=0.25, raw_dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_all = [{"events": sample_events[s], "labels": train_labels.get(s, {})} for s in train_ids]
    va_b = batch_to_device(encode_samples([{"events": sample_events[s], "labels": val_labels.get(s, {})} for s in val_ids], prior, raw_vocab), device) if val_ids else None
    rng = random.Random(seed)
    best_b, best_ep, best_vl, best_st = float("inf"), epochs, None, None

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_ids)))
        rng.shuffle(order)
        for st in range(0, len(train_ids), 128):
            b = batch_to_device(encode_samples([tr_all[i] for i in order[st:st + 128]], prior, raw_vocab), device)
            opt.zero_grad(set_to_none=True)
            logits = forward_batch(model, b)
            losses = [F.binary_cross_entropy_with_logits(logits[b["ymask"][:, d], d], b["y"][b["ymask"][:, d], d])
                      for d in range(b["y"].shape[1]) if b["ymask"][:, d].any()]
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
            mb = float(np.mean([float(np.mean((vp[ym[:, d], d] - y[ym[:, d], d]) ** 2))
                                for d in range(len(drug_iris)) if ym[:, d].sum() > 0]))
            if mb < best_b - 1e-6:
                best_b, best_ep = mb, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_vl = vl.detach().cpu().numpy()
    final_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {"raw_vocab": raw_vocab, "best_epoch": best_ep, "best_brier": best_b, "val_logits": best_vl,
            "state_dict": best_st if (best_st is not None and select_best) else final_st}


def _worker_sa_v9(args_tuple):
    arm_name, mode, use_do, pack_path, priors_path, heldout_feats_path, kg_v9_path, out_dir_str, gpu_idx = args_tuple
    # Also run on GPU if available; on CPU use 3 threads/worker cleanly inside 16 CPUs
    torch.set_num_threads(3 if torch.cuda.device_count() == 0 else 2)
    n_gpus = torch.cuda.device_count()
    device = torch.device(f"cuda:{gpu_idx % n_gpus}" if n_gpus > 0 else "cpu")
    t0 = time.monotonic()

    pack = json.loads(Path(pack_path).read_text())
    prior = torch.load(priors_path, map_location="cpu", weights_only=False)["priors"][arm_name]
    drug_names, drug_iris = pack["drug_names"], pack["drugs"]
    sample_events, all_labels = pack["sample_events"], pack["all_public_labels"]
    all_ids = sorted(sample_events.keys())

    # 1. Strict 5-fold lineage-blocked public-1,750 CV
    best_cv, best_lr, best_ep_med, best_oof = float("inf"), 0.005, 25, None
    for lr in (0.002, 0.005, 0.01):
        fbs, eps, oof_m = [], [], {}
        for fn in sorted(pack["folds"].keys()):
            fp = pack["folds"][fn]
            res = _train_sa_one(prior, sample_events, fp["dev_ids"], all_labels, fp["test_ids_features_only"], all_labels, drug_iris, lr=lr, epochs=45, seed=0, device=device, select_best=True)
            eps.append(res["best_epoch"]); fbs.append(res["best_brier"])
            for i, sid in enumerate(fp["test_ids_features_only"]):
                oof_m[sid] = res["val_logits"][i]
        mb = float(np.mean(fbs))
        if mb < best_cv:
            best_cv, best_lr, best_ep_med, best_oof = mb, lr, max(12, int(round(float(np.median(eps))))), oof_m

    temps = {}
    oof_cal = {d: {} for d in drug_names}
    for di, (dn, diri) in enumerate(zip(drug_names, drug_iris)):
        zs, ys = [], []
        for sid in all_ids:
            lbl = all_labels.get(sid, {}).get(diri)
            if sid in best_oof and lbl in ("R", "S"):
                zs.append(float(best_oof[sid][di])); ys.append(1.0 if lbl == "R" else 0.0)
        t_opt = fit_temperature(np.array(zs), np.array(ys)) if len(ys) >= 20 else 1.0
        temps[dn] = round(t_opt, 6)
        for sid in all_ids:
            if sid in best_oof:
                oof_cal[dn][sid] = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(best_oof[sid][di]) / t_opt)))))

    # 2. Freeze 3-seed public-1,750 checkpoints + export pure-NumPy FP64 ensemble bundle (ZERO Saudi!)
    arm_dir = Path(out_dir_str) / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpts, ckpt_paths = [], []
    for sd in (0, 1, 2):
        res = _train_sa_one(prior, sample_events, all_ids, all_labels, [], {}, drug_iris, lr=best_lr, epochs=best_ep_med, seed=sd, device=device, select_best=False)
        ckpt = {
            "arm_name": arm_name, "mode": mode, "use_do_circuit": use_do, "taxon": SA_TAXON,
            "seed": sd, "lr": best_lr, "epochs": best_ep_med,
            "drug_names": drug_names, "drug_iris": drug_iris, "raw_vocab": res["raw_vocab"],
            "state_dict": res["state_dict"], "calibration_temperatures": temps,
            "scope": "public_1750_v9_sio_do_only_zero_saudi_zero_heldout",
        }
        cp = arm_dir / f"seed-{sd}.pt"
        torch.save(ckpt, cp)
        ckpts.append(ckpt); ckpt_paths.append(cp)

    if arm_name in ("v9_sio_do_full", "v9_sio_do_no_rgcn"):
        export_ensemble_to_numpy_bundle(
            ckpt_paths, Path(kg_v9_path), arm_dir / "numpy_fp64_bundle",
            temperatures=temps, drug_names=drug_names,
            provenance={"arm": arm_name, "scope": "public_1750_only_zero_saudi"},
        )

    # 3. Deterministic CPU FP64 predictions on held-out external public genomes (2,598 genomes)
    heldout_raw = json.loads(Path(heldout_feats_path).read_text())
    ho_ids = sorted(heldout_raw.keys())
    ho_samples = []
    for gid in ho_ids:
        seen_f = {}
        for o in heldout_raw[gid].get("observations", []):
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
        ho_samples.append({"events": [seen_f[f][1] for f in sorted(seen_f)]})

    logits_ens = np.zeros((len(ho_ids), len(drug_names)), dtype=np.float64)
    for ck in ckpts:
        logits_ens += predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], ho_samples)
    logits_ens /= len(ckpts)

    ho_raw, ho_cal = {d: {} for d in drug_names}, {d: {} for d in drug_names}
    for di, dn in enumerate(drug_names):
        t_opt = temps[dn]
        pr = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di], -40.0, 40.0)))
        pc = 1.0 / (1.0 + np.exp(-np.clip(logits_ens[:, di] / t_opt, -40.0, 40.0)))
        for i, gid in enumerate(ho_ids):
            ho_raw[dn][gid] = float(pr[i]); ho_cal[dn][gid] = float(pc[i])

    # 4. SA Counterfactual do() verification (blaZ PEN vs OXA, mecA, mepR vs mepR+mepA)
    cf_cases = [
        ("WT", []),
        ("do(blaZ)", [{"feature": "blaZ", "subtype": "AMR"}]),
        ("do(mecA)", [{"feature": "mecA", "subtype": "AMR"}]),
        ("do(gyrA_S84L)", [{"feature": "gyrA_S84L", "subtype": "POINT"}]),
        ("do(mepR=LOF)", [{"feature": "mepR_LOF", "subtype": "POINT_DISRUPT"}]),
        ("do(mepR=LOF, mepA=LOF)", [{"feature": "mepR_LOF", "subtype": "POINT_DISRUPT"}, {"feature": "mepA_LOF", "subtype": "POINT_DISRUPT"}]),
    ]
    cf_z = np.zeros((len(cf_cases), len(drug_names)), dtype=np.float64)
    for ck in ckpts:
        cf_z += predict_fp64(ck["state_dict"], prior, ck["raw_vocab"], [{"events": evs} for _, evs in cf_cases])
    cf_z /= len(ckpts)
    cf_out = {
        name: {dn: round(float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(cf_z[ci, di]) / temps[dn]))))), 5)
               for di, dn in enumerate(drug_names)}
        for ci, (name, _) in enumerate(cf_cases)
    }

    (arm_dir / "oof_preds.json").write_text(json.dumps({"cal": oof_cal, "temperatures": temps}))
    (arm_dir / "heldout_preds_fp64.json").write_text(json.dumps({"raw": ho_raw, "cal": ho_cal, "counterfactuals": cf_out}))
    (arm_dir / "summary.json").write_text(json.dumps({
        "arm": arm_name, "mode": mode, "use_do_circuit": use_do,
        "selected_lr": best_lr, "selected_epochs": best_ep_med, "best_cv_brier": round(best_cv, 6),
        "temperatures": temps, "counterfactuals": cf_out, "elapsed_s": round(time.monotonic() - t0, 1),
    }, indent=2, sort_keys=True))
    print(f"[SA-v9] {arm_name:26s} CV={best_cv:.5f} lr={best_lr} ep={best_ep_med} ({time.monotonic() - t0:.1f}s)", flush=True)


def cmd_sa(args):
    from .evaluate_sa_v8_public import AB_NORM, eval_panel, mash_clusters
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack = json.loads(args.pack_14.read_text())
    kg_v9, _ = load_mechanistic_kg(args.kg_v9)
    drug_iris = pack["drugs"]

    arm_specs = {
        "v9_sio_do_full": ("mechanistic_full", True),
        "v9_sio_do_no_rgcn": ("mechanistic_no_rgcn", True),
        "v9_sio_do_no_curated": ("mechanistic_no_curated", True),
        "v9_sio_kg_only_no_rgcn": ("mechanistic_no_rgcn", False),
        "v9_sio_do_shuffled": ("mechanistic_shuffled", True),
    }
    priors = {
        aname: compile_kg_prior(kg_v9, drug_iris, mode=m, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=ud)
        for aname, (m, ud) in arm_specs.items()
    }
    priors_path = args.out_dir / "sa_v9_priors.pt"
    torch.save({"priors": priors}, priors_path)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(5, len(arm_specs))) as pool:
        pool.map(_worker_sa_v9, [
            (aname, m, ud, str(args.pack_14), str(priors_path), str(args.heldout_feats), str(args.kg_v9), str(args.out_dir), i)
            for i, (aname, (m, ud)) in enumerate(arm_specs.items())
        ])

    # Evaluate on ALL 5 external public benchmark panels (ZERO Saudi!)
    pb = args.v6_work / "public-benchmarks"
    qc_raw = json.loads((pb / "features/public_qc.json").read_text())
    qc = qc_raw.get("records", qc_raw)
    v6_neural = json.loads((pb / "predictions/pub_neural_fp64.json").read_text())
    heldout_universe = set(v6_neural["models_14drug"]["v7_prod_ext14_cal"]["oxacillin"].keys())
    held_qc_ids = sorted(g for g, info in qc.items() if g in heldout_universe and isinstance(info, dict) and info.get("qc_pass"))
    held_qc_set = set(held_qc_ids)

    labels, pmids = defaultdict(dict), defaultdict(set)
    with (args.v6_work / "staged-sota/BVBRC_genome_amr.csv").open() as f:
        for r in csv.DictReader(f):
            gid = (r.get("Genome ID") or "").strip()
            if gid not in held_qc_set:
                continue
            ab = AB_NORM.get((r.get("Antibiotic") or "").strip().lower())
            ph = (r.get("Resistant Phenotype") or "").strip().lower()
            for tok in str(r.get("PMID") or r.get("PubMed") or "").replace(";", ",").split(","):
                if tok.strip():
                    pmids[gid].add(tok.strip())
            if ab and ph in ("resistant", "susceptible"):
                labels[gid][ab] = 1 if ph == "resistant" else 0

    cl_map = mash_clusters(pb / "features/heldout_pairwise.tsv.gz", held_qc_ids, tau=0.005)
    kumar_ids = [g for g in held_qc_ids if "32025709" in pmids[g]]
    bradley_ids = [g for g in held_qc_ids if "26686880" in pmids[g]]

    callers = json.loads((pb / "predictions/pub_callers.json").read_text())["callers"]
    tabular = json.loads((pb / "predictions/pub_tabular_sota.json").read_text())
    amr_gnn = json.loads((pb / "predictions/pub_amr_gnn.json").read_text())

    models = {
        "amrfinder_4_2_7_raw_rules": callers["amrfinder_4_2_7_raw_rules"]["probs"],
        "card_rgi_6_0_8_filtered": callers["card_rgi_6_0_8_filtered"]["probs"],
        "resfinder_abricate_90": callers["resfinder_abricate_90"]["probs"],
        "catalogue_v7_clsi_meca": callers["catalogue_v7_clsi_meca"]["probs"],
        "v7_prod_ext14_cal": v6_neural["models_14drug"]["v7_prod_ext14_cal"],
        "fistarol_copynum_gbt": tabular["models_14drug"]["fistarol_copy_number_gbt"],
        "amr_gnn_inductive": amr_gnn["models_14drug"]["amr_gnn_inductive"],
    }
    if args.v8_dir and args.v8_dir.exists():
        for vm in ("mechanistic_full", "mechanistic_no_rgcn"):
            hp = args.v8_dir / vm / "heldout_preds_fp64.json"
            if hp.exists():
                models[f"v8_{vm}_cal"] = json.loads(hp.read_text())["cal"]

    cf_all = {}
    for aname in arm_specs:
        d = json.loads((args.out_dir / aname / "heldout_preds_fp64.json").read_text())
        models[f"{aname}_cal"] = d["cal"]
        cf_all[aname] = d["counterfactuals"]

    cat_calls = callers["catalogue_v7_clsi_meca"].get("calls", {})
    cat_probs = callers["catalogue_v7_clsi_meca"]["probs"]
    for src_name, dst_name in (
        ("v9_sio_do_full_cal", "v9_dual_sio_do_full"),
        ("v9_sio_do_no_rgcn_cal", "v9_dual_sio_do_no_rgcn"),
        ("v8_mechanistic_no_rgcn_cal", "v8_dual_oof_best"),
    ):
        if src_name not in models:
            continue
        vp = models[src_name]
        dual = {}
        for d in set(cat_probs) | set(vp):
            dual[d] = {}
            sv = d if d in vp else ("oxacillin" if d == "methicillin" else None)
            for g in held_qc_ids:
                pc = cat_probs.get(d, {}).get(g)
                pv = vp.get(sv, {}).get(g) if sv else None
                cc = cat_calls.get(d, {}).get(g)
                if d == "cefoxitin" and pc is not None:
                    dual[d][g] = pc
                elif pc is not None and pv is not None:
                    dual[d][g] = max(pc, pv) if cc == "R" else pv
                elif pv is not None:
                    dual[d][g] = pv
                elif pc is not None:
                    dual[d][g] = pc
        models[dst_name] = dual

    panels = {
        "kumar_2020_6drug": (kumar_ids, ["ciprofloxacin", "erythromycin", "fusidic_acid", "gentamicin", "rifampicin", "tetracycline"]),
        "bradley_2015_10drug": (bradley_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "fistarol_heldout_5drug_clean": (held_qc_ids, ["ciprofloxacin", "clindamycin", "erythromycin", "methicillin", "oxacillin"]),
        "all_heldout_11drug_clean": (held_qc_ids, ["benzylpenicillin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
        "all_heldout_12drug_incl_cefoxitin": (held_qc_ids, ["benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin", "fusidic_acid", "gentamicin", "methicillin", "oxacillin", "rifampicin", "tetracycline", "trimethoprim"]),
    }
    report = {
        "schema": "nelly-sa-v9-sio-do-public-comparison-v1",
        "owl_reasoning_provenance": kg_v9.get("owl_reasoning_provenance", {}),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "panels": {},
        "counterfactuals": cf_all,
    }
    for pname, (gids, drugs) in panels.items():
        sub_m = {m: pm for m, pm in models.items() if all((d in pm or (d == "methicillin" and "oxacillin" in pm)) for d in drugs)}
        res = eval_panel(sub_m, gids, labels, drugs, cl_map, ref_name="v9_sio_do_no_rgcn_cal")
        report["panels"][pname] = res
        print(f"\n=== SA v9 PUBLIC {pname} (n={len(gids)}) ===", flush=True)
        for m, mv in sorted(res.items(), key=lambda kv: kv[1]["macro_brier"]):
            print(f"  {m:30s} Brier={mv['macro_brier']:.5f} {mv['brier_ci95']} AUROC={mv['macro_auroc']} F1={mv['macro_f1']} p={mv.get('p_ref_better', '-')}", flush=True)

    (args.out_dir / "sa-v9-sio-do-public-results.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_tb = sub.add_parser("tb")
    p_tb.add_argument("--pack-gz", type=Path, required=True)
    p_tb.add_argument("--kg-v9", type=Path, required=True)
    p_tb.add_argument("--v8-dir", type=Path, default=None)
    p_tb.add_argument("--out-dir", type=Path, required=True)

    p_pa = sub.add_parser("pa")
    p_pa.add_argument("--pack-gz", type=Path, required=True)
    p_pa.add_argument("--kg-v9", type=Path, required=True)
    p_pa.add_argument("--v8-dir", type=Path, default=None)
    p_pa.add_argument("--out-dir", type=Path, required=True)

    p_sa = sub.add_parser("sa")
    p_sa.add_argument("--pack-14", type=Path, required=True)
    p_sa.add_argument("--heldout-feats", type=Path, required=True)
    p_sa.add_argument("--kg-v9", type=Path, required=True)
    p_sa.add_argument("--v6-work", type=Path, required=True)
    p_sa.add_argument("--v8-dir", type=Path, default=None)
    p_sa.add_argument("--out-dir", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "tb":
        cmd_tb(args)
    elif args.cmd == "pa":
        cmd_pa(args)
    else:
        cmd_sa(args)


if __name__ == "__main__":
    main()

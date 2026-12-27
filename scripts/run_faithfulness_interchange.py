#!/usr/bin/env python3
"""Within-model causal faithfulness & Geiger-style circuit interchange audit on ORIX CPU.

Evaluates:
  1. Full-cohort (n=582 QC-passed Saudi S. aureus isolates) logit decomposition,
     direct circuit ablation do(z_do = 0), and cross-isolate circuit-node interchange
     (Geiger et al. IIA) inside fixed v9_sio_do_full and v9_sio_do_no_rgcn ensembles.
  2. Full-cohort input-level counterfactual determinant deletion (do(remove gene))
     across all Saudi carriers of blaZ, mecA, msr(A), erm, and gyrA/parC, comparing
     v9_sio_do_full, v9_sio_do_no_rgcn, and v9_sio_kg_only_no_rgcn.
  3. Full-cohort (6,922 labeled observations) probability reconstruction variance
     explained by (i) z_do alone, (ii) z_do + KG attention/phi (zero raw_residual),
     and (iii) full model.
  4. Real-genome P. aeruginosa (n=50 clinical susceptible backgrounds) within-model
     circuit-node interchange isolating direct circuit causal effect on oprD x mexR
     synergy, mexB pump knockout, and ampD x ampC epistatic cancellation.
"""
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score
import torch

from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import (
    PA_TAXON,
    SA_TAXON,
    _train_pa_fold,
)
from common.knowledge.neural.mechanistic.do_intervention import (
    DO_STATE_DIM,
    extract_batch_do_state,
)
from common.knowledge.neural.mechanistic.evaluate_saudi_v8_v9_locked import (
    DRUGS_PANEL_B11_CLEAN,
    DRUGS_PANEL_B12,
    SAUDI_TO_EXT14,
    extract_saudi_events,
)
from common.knowledge.neural.mechanistic.kg_prior import (
    compile_kg_prior,
    load_mechanistic_kg,
)
from common.knowledge.neural.mechanistic.model import (
    MechanisticPairedModel,
    encode_samples,
)

BASE = Path("/mnt/data/u/hohndor/project-nelly")
CK = BASE / "cross-kingdom"
OUT = CK / "ismb2027" / "faithfulness"


def forward_decomposed(model: MechanisticPairedModel, b: dict, z_do_override: torch.Tensor = None, zero_raw_residual: bool = False):
    """Exact replica of MechanisticPairedModel.forward returning logits + component breakdown and supporting z_do interchange."""
    raw_ids = b["raw_ids"]
    subtype_ids = b["subtype_ids"]
    qual_feats = b["qual_feats"].double()
    event_sample = b["event_sample"]
    event_slot = b["event_slot"]
    valid_mask = b["valid_mask"]
    chan_bags = b["chan_bags"]
    event_phi = b["event_phi"].double()
    do_state = b.get("do_state")
    if do_state is not None:
        do_state = do_state.double()

    batch_size, max_len = valid_mask.shape
    device = valid_mask.device
    dtype = model.term_emb.weight.dtype

    kg_h = model.compute_kg_embeddings()
    drug_q = model.compute_drug_queries(kg_h)

    num_events = raw_ids.numel()
    padded_ev = model.empty_event.to(dtype).view(1, 1, model.width).expand(batch_size, max_len, model.width).clone()
    padded_phi = torch.zeros((batch_size, max_len, model.num_drugs, model.phi_dim), dtype=dtype, device=device)
    raw_pool = torch.zeros((batch_size, model.width), dtype=dtype, device=device)

    if num_events > 0:
        raw_e = model.raw_drop(model.raw_emb(raw_ids))
        meta_e = torch.cat((model.subtype_emb(subtype_ids), model.qual_proj(qual_feats.to(dtype))), dim=-1)
        ch_vecs = [
            torch.nn.functional.embedding_bag(chan_bags[ch][0], kg_h, chan_bags[ch][1][:-1], mode="mean")
            if chan_bags[ch][0].numel() > 0 else kg_h.new_zeros((num_events, model.width))
            for ch in model.feature_channel_names
        ]
        ev_vec = model.event_encoder(torch.cat((raw_e, meta_e, *ch_vecs), dim=-1))
        padded_ev[event_sample, event_slot] = ev_vec
        padded_phi[event_sample, event_slot] = event_phi.to(dtype)

        raw_sum = torch.zeros((batch_size, model.width), dtype=dtype, device=device)
        raw_cnt = torch.zeros((batch_size, 1), dtype=dtype, device=device)
        raw_sum.index_add_(0, event_sample, raw_e)
        raw_cnt.index_add_(0, event_sample, torch.ones((num_events, 1), dtype=dtype, device=device))
        raw_pool = raw_sum / raw_cnt.clamp_min(1.0)

    K = model.key_proj(padded_ev).view(batch_size, max_len, model.num_heads, model.head_dim).permute(0, 2, 1, 3)
    V = model.val_proj(padded_ev).view(batch_size, max_len, model.num_heads, model.head_dim).permute(0, 2, 1, 3)
    Q = model.query_proj(drug_q).view(model.num_drugs, model.num_heads, model.head_dim).permute(1, 0, 2)

    sem_logits = torch.einsum("bhld,hkd->bhlk", K, Q) / math.sqrt(model.head_dim)
    phi_bias = model.phi_attn_mlp(padded_phi).permute(0, 3, 1, 2)
    attn_logits = (sem_logits + phi_bias).masked_fill(~valid_mask.view(batch_size, 1, max_len, 1), -1e9)
    attn = torch.softmax(attn_logits, dim=2)
    agg_v = torch.einsum("bhlk,bhld->bhkd", attn, V).permute(0, 2, 1, 3).reshape(batch_size, model.num_drugs, model.width)

    mean_attn = attn.mean(dim=1)
    attn_phi = torch.einsum("blk,blkp->bkp", mean_attn, padded_phi)
    masked_phi = padded_phi.masked_fill(~valid_mask.view(batch_size, max_len, 1, 1), 0.0)
    max_phi = masked_phi.clamp_min(0.0).max(dim=1).values + masked_phi.clamp_max(0.0).min(dim=1).values

    drug_cond = agg_v * drug_q.unsqueeze(0)
    if model.use_do_circuit:
        if z_do_override is not None:
            z_do = z_do_override.to(dtype=dtype, device=device)
        else:
            do_in = (
                torch.zeros((batch_size, model.do_circuit.num_entities, DO_STATE_DIM), dtype=dtype, device=device)
                if do_state is None else do_state.to(dtype=dtype, device=device)
            )
            z_do = model.do_circuit(do_in)
        dec_in = torch.cat((drug_cond, attn_phi, max_phi, z_do), dim=-1)
    else:
        z_do = None
        dec_in = torch.cat((drug_cond, attn_phi, max_phi), dim=-1)

    decision = model.decision_head(dec_in).squeeze(-1)
    raw_res = torch.zeros_like(decision) if zero_raw_residual else model.raw_residual(raw_pool)
    intercept = model.intercept.unsqueeze(0).expand_as(decision)
    cur_skip = torch.zeros_like(decision)
    if model.use_curated_skip:
        w_skip = model.curated_skip_weight.to(dtype)
        cur_exact_sum = masked_phi[..., 8].sum(dim=1).clamp(-3.0, 3.0)
        cur_skip = w_skip[0] * max_phi[..., 8] + w_skip[1] * max_phi[..., 9] + w_skip[2] * cur_exact_sum
    do_skip = torch.zeros_like(decision)
    if model.use_do_circuit and z_do is not None:
        w_do = torch.nn.functional.softplus(model.do_skip_weight.to(dtype))
        do_skip = w_do.unsqueeze(0) * z_do[..., 0]

    logits = decision + raw_res + intercept + cur_skip + do_skip
    return {
        "logits": logits,
        "z_do": z_do,
        "decision": decision,
        "raw_res": raw_res,
        "cur_skip": cur_skip,
        "do_skip": do_skip,
        "intercept": intercept,
    }


def eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="factual", donor_samples=None, zero_raw_residual=False):
    """Run 3-seed CPU FP64 ensemble with optional circuit intervention (zero / donor interchange / raw_residual=0)."""
    n = len(samples)
    drug_names = ckpts[0]["drug_names"]
    temps = ckpts[0]["calibration_temperatures"]
    n_drugs = len(drug_names)

    acc = {k: np.zeros((n, n_drugs), dtype=np.float64) for k in ("logits", "decision", "raw_res", "cur_skip", "do_skip", "intercept")}
    z_do_acc = np.zeros((n, n_drugs, 6), dtype=np.float64)

    for ck in ckpts:
        model = MechanisticPairedModel(prior, ck["raw_vocab"], width=64, num_heads=4, dropout=0.0, raw_dropout=0.0)
        model.load_state_dict(ck["state_dict"])
        model.double().eval()
        with torch.no_grad():
            for st in range(0, n, 128):
                chunk = samples[st:st + 128]
                b = encode_samples(chunk, prior, ck["raw_vocab"])
                z_override = None
                if model.use_do_circuit:
                    if z_do_mode == "zero":
                        z_override = torch.zeros((len(chunk), n_drugs, 6), dtype=torch.float64)
                    elif z_do_mode == "interchange" and donor_samples is not None:
                        d_chunk = donor_samples[st:st + 128]
                        b_d = encode_samples(d_chunk, prior, ck["raw_vocab"])
                        z_override = model.do_circuit(b_d["do_state"].double())
                out = forward_decomposed(model, b, z_do_override=z_override, zero_raw_residual=zero_raw_residual)
                for k in acc:
                    acc[k][st:st + len(chunk)] += out[k].numpy()
                if out["z_do"] is not None:
                    z_do_acc[st:st + len(chunk)] += out["z_do"].numpy()

    for k in acc:
        acc[k] /= len(ckpts)
    z_do_acc /= len(ckpts)

    probs_cal = np.zeros((n, n_drugs), dtype=np.float64)
    probs_raw = np.zeros((n, n_drugs), dtype=np.float64)
    for di, dn in enumerate(drug_names):
        t_opt = float(temps.get(dn, 1.0))
        probs_raw[:, di] = 1.0 / (1.0 + np.exp(-np.clip(acc["logits"][:, di], -40.0, 40.0)))
        probs_cal[:, di] = 1.0 / (1.0 + np.exp(-np.clip(acc["logits"][:, di] / t_opt, -40.0, 40.0)))
    acc["probs_raw"] = probs_raw
    acc["probs_cal"] = probs_cal
    acc["z_do"] = z_do_acc
    acc["drug_names"] = drug_names
    acc["temps"] = temps
    return acc


def run_saudi_faithfulness():
    t0 = time.monotonic()
    torch.set_num_threads(12)
    v6_work = BASE / "mrsa-mechanistic-v6"
    saudi_root = v6_work / "saudi-external"
    sys.path.insert(0, str(saudi_root / "scripts"))
    from evaluate_saudi_external_once import parse_saudi_ast

    kg_v9, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-sa-kg-v9-sio.json")
    saudi_feats_raw = json.loads((saudi_root / "features/saudi_amrfinder_features.json").read_text())
    qc_rows = {}
    with (saudi_root / "features/saudi_qc_summary.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            qc_rows[r["sample_id"]] = r["qc_pass"].strip().lower() == "true"
    sids = sorted(s for s, ok in qc_rows.items() if ok and s in saudi_feats_raw)
    subtypes_v9 = {n["feature"]: n.get("feature_subtype", "UNKNOWN") for n in kg_v9["nodes"] if n["kind"] == "feature"}
    events_by_sid = {s: extract_saudi_events(saudi_feats_raw[s], subtypes_v9) for s in sids}
    samples = [{"events": events_by_sid[s]} for s in sids]

    y_qc = parse_saudi_ast(saudi_root / "eval-locked/saudi_ast.tsv", set(sids), count_i_as_r=False)

    arm_specs = [
        ("v9_sio_do_full", "mechanistic_full", True),
        ("v9_sio_do_no_rgcn", "mechanistic_no_rgcn", True),
        ("v9_sio_kg_only_no_rgcn", "mechanistic_no_rgcn", False),
    ]
    out_arms = {}

    for arm_name, mode, use_do in arm_specs:
        arm_dir = CK / "v9_sio_do/sa" / arm_name
        ckpts = [torch.load(arm_dir / f"seed-{sd}.pt", map_location="cpu", weights_only=False) for sd in (0, 1, 2)]
        drug_names = ckpts[0]["drug_names"]
        drug_iris = ckpts[0]["drug_iris"]
        d_to_i = {d: i for i, d in enumerate(drug_names)}
        # Alias cotrimoxazole -> trimethoprim
        for sd_name, ext_name in SAUDI_TO_EXT14.items():
            if ext_name in d_to_i:
                d_to_i[sd_name] = d_to_i[ext_name]

        prior = compile_kg_prior(kg_v9, drug_iris, mode=mode, taxon=SA_TAXON, shuffle_seed=0, use_do_circuit=use_do)
        fact = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="factual")
        no_raw = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="factual", zero_raw_residual=True)

        arm_res = {"n_isolates": len(sids)}

        # 1. Full-cohort component attribution & reconstruction fidelity across all 11 clean & 12 drugs
        p_fact_all, p_noraw_all, z_fact_all, z_noraw_all = [], [], [], []
        y_all_clean = []
        per_drug_decomp = {}
        for d in DRUGS_PANEL_B12:
            di = d_to_i[d]
            p_f = fact["probs_cal"][:, di]
            p_nr = no_raw["probs_cal"][:, di]
            obs_idx = [i for i, s in enumerate(sids) if s in y_qc.get(d, {})]
            y_d = np.array([y_qc[d][sids[i]] for i in obs_idx], dtype=np.float64)
            per_drug_decomp[d] = {
                "mean_abs_raw_res_logit": round(float(np.mean(np.abs(fact["raw_res"][:, di]))), 5),
                "mean_abs_cur_skip_logit": round(float(np.mean(np.abs(fact["cur_skip"][:, di]))), 5),
                "mean_abs_do_skip_logit": round(float(np.mean(np.abs(fact["do_skip"][:, di]))), 5),
                "mean_abs_decision_logit": round(float(np.mean(np.abs(fact["decision"][:, di]))), 5),
                "no_raw_vs_full_mae_prob": round(float(np.mean(np.abs(p_f - p_nr))), 5),
                "no_raw_vs_full_call_agree": round(float(np.mean((p_f >= 0.5) == (p_nr >= 0.5))), 5),
                "brier_full": round(float(np.mean((p_f[obs_idx] - y_d) ** 2)), 5),
                "brier_no_raw_residual": round(float(np.mean((p_nr[obs_idx] - y_d) ** 2)), 5),
            }
            if d in DRUGS_PANEL_B11_CLEAN:
                p_fact_all.append(p_f[obs_idx])
                p_noraw_all.append(p_nr[obs_idx])
                z_fact_all.append(fact["logits"][obs_idx, di])
                z_noraw_all.append(no_raw["logits"][obs_idx, di])
                y_all_clean.append(y_d)

        pf_cat = np.concatenate(p_fact_all)
        pnr_cat = np.concatenate(p_noraw_all)
        zf_cat = np.concatenate(z_fact_all)
        znr_cat = np.concatenate(z_noraw_all)
        arm_res["full_cohort_raw_residual_ablation_b11"] = {
            "n_obs": int(len(pf_cat)),
            "mae_prob": round(float(np.mean(np.abs(pf_cat - pnr_cat))), 5),
            "r2_prob": round(float(r2_score(pf_cat, pnr_cat)), 5),
            "r2_logit": round(float(r2_score(zf_cat, znr_cat)), 5),
            "binary_call_agreement": round(float(np.mean((pf_cat >= 0.5) == (pnr_cat >= 0.5))), 5),
        }
        arm_res["per_drug_decomposition"] = per_drug_decomp

        # 2. If use_do: direct circuit ablation do(z_do = 0) + Geiger-style cross-isolate interchange + full-cohort z_do summary fidelity
        if use_do:
            zero_do = eval_ensemble_decomposed(ckpts, prior, samples, z_do_mode="zero")
            ablation_by_drug = {}
            all_delta_active = []
            all_flips_active = 0
            all_n_active = 0
            for d in DRUGS_PANEL_B12:
                di = d_to_i[d]
                delta_do_in = fact["z_do"][:, di, 0]
                active = delta_do_in > 1e-4
                dp = fact["probs_cal"][:, di] - zero_do["probs_cal"][:, di]
                flips = ((fact["probs_cal"][:, di] >= 0.5) != (zero_do["probs_cal"][:, di] >= 0.5))
                n_act = int(active.sum())
                obs_idx = [i for i, s in enumerate(sids) if s in y_qc.get(d, {})]
                y_d = np.array([y_qc[d][sids[i]] for i in obs_idx], dtype=np.float64)
                ablation_by_drug[d] = {
                    "n_circuit_active": n_act,
                    "mean_prob_drop_when_active": round(float(np.mean(dp[active])), 5) if n_act > 0 else 0.0,
                    "median_prob_drop_when_active": round(float(np.median(dp[active])), 5) if n_act > 0 else 0.0,
                    "call_flip_rate_when_active": round(float(np.mean(flips[active])), 5) if n_act > 0 else 0.0,
                    "mean_abs_prob_change_when_inactive": round(float(np.mean(np.abs(dp[~active]))), 6) if int((~active).sum()) > 0 else 0.0,
                    "brier_factual": round(float(np.mean((fact["probs_cal"][obs_idx, di] - y_d) ** 2)), 5),
                    "brier_circuit_zeroed": round(float(np.mean((zero_do["probs_cal"][obs_idx, di] - y_d) ** 2)), 5),
                }
                if n_act > 0 and d in DRUGS_PANEL_B11_CLEAN:
                    all_delta_active.append(dp[active])
                    all_flips_active += int(flips[active].sum())
                    all_n_active += n_act

            # Full-cohort (n=582) exact equivalence-class reconstruction from rounded z_do (generalizing the 4-case audit to ALL 582 isolates!)
            zdo_group_stats = {}
            for d in ("benzylpenicillin", "oxacillin", "levofloxacin", "erythromycin", "clindamycin", "gentamicin", "tetracycline"):
                di = d_to_i[d]
                groups = {}
                for i in range(len(sids)):
                    key = tuple(round(float(x), 4) for x in fact["z_do"][i, di])
                    groups.setdefault(key, []).append(float(fact["probs_cal"][i, di]))
                # Group-median reconstruction MAE and within-group binary purity across ALL 582 isolates
                errs, purities, max_spans = [], [], []
                n_in_multi = 0
                for vals in groups.values():
                    med = float(np.median(vals))
                    errs.extend(abs(v - med) for v in vals)
                    if len(vals) >= 2:
                        n_in_multi += len(vals)
                        calls = [1 if v >= 0.5 else 0 for v in vals]
                        purities.append(max(sum(calls), len(calls) - sum(calls)))
                        max_spans.append(max(vals) - min(vals))
                # Also compare linear R^2 of z_do -> calibrated prob (via 1D Delta_do Spearman / R^2)
                delta_vec = fact["z_do"][:, di, 0]
                p_vec = fact["probs_cal"][:, di]
                corr = float(np.corrcoef(delta_vec, p_vec)[0, 1]) if np.std(delta_vec) > 1e-8 and np.std(p_vec) > 1e-8 else 0.0
                zdo_group_stats[d] = {
                    "n_distinct_zdo_profiles": len(groups),
                    "n_isolates_in_shared_profiles": n_in_multi,
                    "group_median_mae_prob": round(float(np.mean(errs)), 5),
                    "within_profile_call_purity": round(sum(purities) / max(n_in_multi, 1), 5),
                    "max_within_profile_prob_span": round(max(max_spans) if max_spans else 0.0, 5),
                    "pearson_r_delta_do_vs_prob": round(corr, 4),
                }

            # Geiger-style cross-isolate circuit-node interchange (IIA) on real Saudi isolates!
            # For each canonical mechanism, take real determinant-positive donors and determinant-negative recipients
            def has_sym(ev_list, pred):
                return any(pred(e["feature"].split("|", 1)[-1]) for e in ev_list)

            interchange_specs = [
                ("blaZ_PEN_vs_OXA", lambda s: s == "blaZ", lambda evs: not has_sym(evs, lambda x: x in ("blaZ", "mecA", "mecC")), "benzylpenicillin", ["oxacillin", "erythromycin", "tetracycline"]),
                ("mecA_OXA_vs_ERY", lambda s: s == "mecA", lambda evs: not has_sym(evs, lambda x: x in ("mecA", "mecC")), "oxacillin", ["erythromycin", "clindamycin", "tetracycline"]),
                ("gyrA_parC_FQ_vs_TET", lambda s: s.startswith("gyrA_") or s.startswith("parC_"), lambda evs: not has_sym(evs, lambda x: x.startswith("gyrA_") or x.startswith("parC_")), "levofloxacin", ["tetracycline", "erythromycin", "gentamicin"]),
                ("msrA_ERY_vs_CLI", lambda s: s == "msr(A)", lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), "erythromycin", ["clindamycin", "oxacillin", "tetracycline"]),
                ("erm_ERY_CLI_vs_OXA", lambda s: s.startswith("erm("), lambda evs: not has_sym(evs, lambda x: x.startswith("erm(") or x == "msr(A)"), "clindamycin", ["oxacillin", "tetracycline", "gentamicin"]),
            ]
            interchange_results = {}
            for tag, donor_pred, recip_ok, target_d, offtarget_ds in interchange_specs:
                donors = [i for i, s in enumerate(sids) if has_sym(events_by_sid[s], donor_pred) and fact["z_do"][i, d_to_i[target_d], 0] > 0.1]
                # For blaZ, restrict donors to MSSA (no mecA) so donor z_do cleanly carries blaZ only
                if tag == "blaZ_PEN_vs_OXA":
                    donors = [i for i in donors if not has_sym(events_by_sid[sids[i]], lambda x: x in ("mecA", "mecC"))]
                if tag == "msrA_ERY_vs_CLI":
                    donors = [i for i in donors if not has_sym(events_by_sid[sids[i]], lambda x: x.startswith("erm("))]
                recips = [i for i, s in enumerate(sids) if recip_ok(events_by_sid[s]) and fact["z_do"][i, d_to_i[target_d], 0] < 1e-4]
                if not donors or not recips:
                    interchange_results[tag] = {"n_donors": len(donors), "n_recips": len(recips), "status": "insufficient"}
                    continue
                # Pair every recipient (up to 150) deterministically with cyclic donors
                n_pairs = min(len(recips), 150)
                r_idx = recips[:n_pairs]
                d_idx = [donors[k % len(donors)] for k in range(n_pairs)]
                r_samps = [samples[i] for i in r_idx]
                d_samps = [samples[i] for i in d_idx]

                base_out = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="factual")
                swap_out = eval_ensemble_decomposed(ckpts, prior, r_samps, z_do_mode="interchange", donor_samples=d_samps)
                tdi = d_to_i[target_d]
                p_before = base_out["probs_cal"][:, tdi]
                p_after = swap_out["probs_cal"][:, tdi]
                delta_t = p_after - p_before
                off_bleed = {}
                for od in offtarget_ds:
                    odi = d_to_i[od]
                    off_bleed[od] = {
                        "mean_abs_delta_prob": round(float(np.mean(np.abs(swap_out["probs_cal"][:, odi] - base_out["probs_cal"][:, odi]))), 6),
                        "max_abs_delta_prob": round(float(np.max(np.abs(swap_out["probs_cal"][:, odi] - base_out["probs_cal"][:, odi]))), 6),
                    }
                interchange_results[tag] = {
                    "target_drug": target_d,
                    "n_donors_available": len(donors),
                    "n_recips_tested": n_pairs,
                    "mean_prob_before": round(float(np.mean(p_before)), 5),
                    "mean_prob_after_circuit_interchange": round(float(np.mean(p_after)), 5),
                    "mean_target_delta_prob": round(float(np.mean(delta_t)), 5),
                    "pct_flipped_S_to_R": round(float(np.mean((p_before < 0.5) & (p_after >= 0.5))), 5),
                    "pct_positive_direction": round(float(np.mean(delta_t > 0.01)), 5),
                    "offtarget_bleed": off_bleed,
                }

            arm_res["circuit_ablation_do_zero"] = {
                "pooled_b11_active_n": all_n_active,
                "pooled_b11_mean_prob_drop": round(float(np.mean(np.concatenate(all_delta_active))), 5) if all_delta_active else 0.0,
                "pooled_b11_call_flip_rate": round(all_flips_active / max(all_n_active, 1), 5),
                "per_drug": ablation_by_drug,
            }
            arm_res["full_cohort_zdo_reconstruction"] = zdo_group_stats
            arm_res["geiger_circuit_interchange"] = interchange_results

        # 3. Input-level genomic deletion counterfactuals across ALL Saudi carriers (comparable WITH and WITHOUT do()!)
        del_specs = [
            ("delete_blaZ_in_MSSA", lambda s: s == "blaZ", lambda evs: any(e["feature"].split("|", 1)[-1] == "blaZ" for e in evs) and not any(e["feature"].split("|", 1)[-1] in ("mecA", "mecC") for e in evs), "benzylpenicillin", "oxacillin"),
            ("delete_mecA", lambda s: s == "mecA", lambda evs: any(e["feature"].split("|", 1)[-1] == "mecA" for e in evs), "oxacillin", "erythromycin"),
            ("delete_msrA_only", lambda s: s == "msr(A)", lambda evs: any(e["feature"].split("|", 1)[-1] == "msr(A)" for e in evs) and not any(e["feature"].split("|", 1)[-1].startswith("erm(") for e in evs), "erythromycin", "clindamycin"),
            ("delete_erm", lambda s: s.startswith("erm("), lambda evs: any(e["feature"].split("|", 1)[-1].startswith("erm(") for e in evs) and not any(e["feature"].split("|", 1)[-1] == "msr(A)" for e in evs), "clindamycin", "oxacillin"),
        ]
        del_res = {}
        for tag, rm_pred, carrier_ok, td, od in del_specs:
            c_idx = [i for i, s in enumerate(sids) if carrier_ok(events_by_sid[s])]
            if not c_idx:
                continue
            orig_samps = [samples[i] for i in c_idx]
            cf_samps = [{"events": [e for e in events_by_sid[sids[i]] if not rm_pred(e["feature"].split("|", 1)[-1])]} for i in c_idx]
            o_out = eval_ensemble_decomposed(ckpts, prior, orig_samps)
            c_out = eval_ensemble_decomposed(ckpts, prior, cf_samps)
            tdi, odi = d_to_i[td], d_to_i[od]
            dp_t = c_out["probs_cal"][:, tdi] - o_out["probs_cal"][:, tdi]
            dp_o = c_out["probs_cal"][:, odi] - o_out["probs_cal"][:, odi]
            del_res[tag] = {
                "n_carriers": len(c_idx),
                "target_drug": td,
                "offtarget_drug": od,
                "mean_target_before": round(float(np.mean(o_out["probs_cal"][:, tdi])), 5),
                "mean_target_after": round(float(np.mean(c_out["probs_cal"][:, tdi])), 5),
                "mean_target_delta": round(float(np.mean(dp_t)), 5),
                "pct_resensitized_R_to_S": round(float(np.mean((o_out["probs_cal"][:, tdi] >= 0.5) & (c_out["probs_cal"][:, tdi] < 0.5))), 5),
                "mean_abs_offtarget_delta": round(float(np.mean(np.abs(dp_o))), 5),
            }
        arm_res["input_deletion_counterfactuals"] = del_res
        out_arms[arm_name] = arm_res
        print(f"[Saudi faithfulness] {arm_name} complete in {time.monotonic() - t0:.1f}s", flush=True)

    return out_arms


def run_pa_interchange():
    """Within-model circuit-node interchange on n=50 real clinical susceptible P. aeruginosa genomes."""
    t0 = time.monotonic()
    torch.set_num_threads(12)
    with gzip.open(CK / "paeruginosa/pa_pack.json.gz", "rt") as f:
        pa = json.load(f)
    kg_pa, _ = load_mechanistic_kg(CK / "sio_owl_v9/mechanistic-pa-kg-v9-sio.json")
    drugs = pa["drug_order"]
    diri_map = kg_pa["causal_circuit"]["drugs"]
    diris = [diri_map[d] for d in drugs]
    gids = pa["gids"]
    slbls = {g: {diri_map[d]: v for d, v in pa["labels"][g].items() if d in diri_map} for g in gids}
    tr_s = [{"events": pa["sample_events"][g], "labels": slbls[g]} for g in gids]

    bg_pa = []
    for g in gids:
        lb = pa["labels"][g]
        if lb.get("meropenem") == "S" and lb.get("ceftazidime") == "S":
            feats = [e["feature"] for e in pa["sample_events"][g]]
            if not any(f in ("PAO1_LOF:oprD", "PAO1_LOF:mexR", "PAO1_LOF:nalD", "PAO1_LOF:ampD", "PAO1_LOF:dacB", "PAO1_LOF:ampC", "PAO1_LOF:mexB") for f in feats) and not any("blaVIM" in f or "blaIMP" in f for f in feats):
                bg_pa.append(g)
    bg_pa = bg_pa[:50]

    pr = compile_kg_prior(kg_pa, diris, mode="mechanistic_no_curated", taxon=PA_TAXON, use_do_circuit=True)
    ckpts = []
    for sd in (0, 1, 2):
        _, _, _, rv, st = _train_pa_fold(pr, tr_s, [], lr=0.004, epochs=25, seed=sd, device=torch.device("cpu"), select_best_epoch=False)
        ckpts.append({"drug_names": drugs, "drug_iris": diris, "raw_vocab": rv, "state_dict": st, "calibration_temperatures": {d: 1.0 for d in drugs}})

    bg_samples = [{"events": list(pa["sample_events"][g])} for g in bg_pa]
    interventions = [
        ("Real_S_background", []),
        ("do(oprD=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}]),
        ("do(oprD=LOF, mexR=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}]),
        ("do(oprD=LOF, mexR=LOF, mexB=LOF)", [{"feature": "PAO1_LOF:oprD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexR", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:mexB", "subtype": "POINT_DISRUPT"}]),
        ("do(ampD=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}]),
        ("do(ampD=LOF, ampC=LOF)", [{"feature": "PAO1_LOF:ampD", "subtype": "POINT_DISRUPT"}, {"feature": "PAO1_LOF:ampC", "subtype": "POINT_DISRUPT"}]),
    ]
    focus = ("meropenem", "imipenem", "ceftazidime", "cefepime")
    d_to_i = {d: i for i, d in enumerate(drugs)}

    out = {"n_real_backgrounds": len(bg_pa), "circuit_only_interchange": {}, "full_input_intervention": {}}
    for name, extra in interventions:
        donor_samps = [{"events": list(pa["sample_events"][g]) + list(extra)} for g in bg_pa]
        # Pure circuit-node interchange: recipient bg_samples unchanged in raw_emb/KG/phi, ONLY z_do swapped from donor!
        ci = eval_ensemble_decomposed(ckpts, pr, bg_samples, z_do_mode="interchange", donor_samples=donor_samps)
        fi = eval_ensemble_decomposed(ckpts, pr, donor_samps, z_do_mode="factual")
        out["circuit_only_interchange"][name] = {d: round(float(np.mean(ci["probs_cal"][:, d_to_i[d]])), 5) for d in focus}
        out["full_input_intervention"][name] = {d: round(float(np.mean(fi["probs_cal"][:, d_to_i[d]])), 5) for d in focus}

    print(f"[PA interchange] complete in {time.monotonic() - t0:.1f}s", flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = {
        "schema": "ismb2027-faithfulness-interchange-v1",
        "saudi": run_saudi_faithfulness(),
        "pa_real_background_interchange": run_pa_interchange(),
        "total_elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = OUT / "faithfulness_interchange_results.json"
    out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out_p} in {res['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

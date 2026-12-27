import gzip, json, math, multiprocessing as mp, time
from pathlib import Path
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
from common.knowledge.neural.mechanistic.do_intervention import MechanisticDoCircuit, extract_batch_do_state
from common.knowledge.neural.mechanistic.kg_prior import compile_kg_prior, load_mechanistic_kg
from common.knowledge.neural.mechanistic.benchmark_v9_sio_do import _worker_tb_epistasis_stress, TB_TAXON


def main():
    t0 = time.monotonic()
    out_dir = Path('/mnt/data/u/hohndor/project-nelly/cross-kingdom/v9_sio_do/tb_epistasis')
    slim_path = Path('/mnt/data/u/hohndor/project-nelly/cross-kingdom/v9_sio_do/tb/tb_v9_slim.json')
    priors_path = Path('/mnt/data/u/hohndor/project-nelly/cross-kingdom/v9_sio_do/tb/tb_v9_priors.pt')

    with gzip.open('/mnt/data/u/hohndor/project-nelly/cross-kingdom/tb/tb_cryptic_pack.json.gz', 'rt') as f:
        pack = json.load(f)
    drugs = pack['drug_codes']
    sids = sorted(pack['sample_events'].keys())
    s_to_i = {s: i for i, s in enumerate(sids)}

    holdout_double, rv678_intact_bdq_r = [], []
    for s in sids:
        feats = [e['feature'] for e in pack['sample_events'][s]]
        has_678 = any('Rv0678' in f for f in feats)
        has_mmp_lof = any(('Rv0676c|LOF' in f or 'Rv0677c|LOF' in f) for f in feats)
        if has_678 and has_mmp_lof:
            holdout_double.append(s)
        elif has_678 and pack['labels'][s].get('BDQ') == 'R':
            rv678_intact_bdq_r.append(s)

    priors_blob = torch.load(priors_path, map_location='cpu', weights_only=False)['priors']
    kg_v9, _ = load_mechanistic_kg(Path('/mnt/data/u/hohndor/project-nelly/cross-kingdom/sio_owl_v9/mechanistic-tb-kg-v9-sio.json'))
    drug_iris = [kg_v9['causal_circuit']['drugs'][d] for d in drugs]
    ep_priors = {
        'v9_sio_do_no_curated_norgcn': compile_kg_prior(kg_v9, drug_iris, mode='mechanistic_no_rgcn', taxon=TB_TAXON, use_do_circuit=True),
        'v8_no_curated_norgcn_nodo': compile_kg_prior(kg_v9, drug_iris, mode='mechanistic_no_rgcn', taxon=TB_TAXON, use_do_circuit=False),
        'v9_sio_do_no_curated': priors_blob['v9_sio_do_no_curated'],
        'v8_no_curated_nodo': priors_blob['v8_no_curated_nodo'],
    }
    for tag in ('v9_sio_do_no_curated_norgcn', 'v8_no_curated_norgcn_nodo'):
        pr = ep_priors[tag]
        for feat, phi in pr['pairwise_phi'].items():
            phi[:, 8:] = 0.0
        for feat, fch in pr['feature_channels'].items():
            if 'curated_confers_resistance_to' in fch:
                fch['curated_confers_resistance_to'] = []
    ep_priors_path = out_dir / 'ep_priors.pt'
    torch.save({'priors': ep_priors}, ep_priors_path)
    print(f'[TB-Epistasis] Launching 4 stress-test arms on GPU (cuda={torch.cuda.is_available()}, count={torch.cuda.device_count()})', flush=True)

    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=4) as pool:
        pool.map(_worker_tb_epistasis_stress, [
            (tag, str(slim_path), str(ep_priors_path), holdout_double, rv678_intact_bdq_r, str(out_dir), i)
            for i, tag in enumerate(('v9_sio_do_no_curated_norgcn', 'v8_no_curated_norgcn_nodo', 'v9_sio_do_no_curated', 'v8_no_curated_nodo'))
        ])

    spec = ep_priors['v9_sio_do_no_curated']['do_circuit_spec']
    zs_circuit = MechanisticDoCircuit(spec).double().eval()
    zs_delta = np.zeros((len(sids), len(drugs)), dtype=np.float64)
    with torch.no_grad():
        for st in range(0, len(sids), 2048):
            chunk = [{'events': pack['sample_events'][s]} for s in sids[st:st + 2048]]
            d_st = torch.from_numpy(extract_batch_do_state(chunk, spec)).double()
            zs_delta[st:st + len(chunk)] = zs_circuit(d_st)[:, :, 0].numpy()
    zs_probs = {d: {s: float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(zs_delta[i, di]) - 0.5))))) for i, s in enumerate(sids)} for di, d in enumerate(drugs)}

    all_ev = sorted({e['feature'] for s in sids for e in pack['sample_events'][s]})
    ev_to_i = {f: i for i, f in enumerate(all_ev)}
    holdout_set = set(holdout_double)
    X_sp = lil_matrix((len(sids), len(all_ev)), dtype=np.float32)
    for i, s in enumerate(sids):
        for e in pack['sample_events'][s]:
            X_sp[i, ev_to_i[e['feature']]] = 1.0
    X_csr = X_sp.tocsr()
    ho_idx = [s_to_i[s] for s in holdout_double]
    r678_idx = [s_to_i[s] for s in rv678_intact_bdq_r]
    X_cf = X_csr[r678_idx].tolil(copy=True)
    if 'TBGENE:Rv0676c|LOF' in ev_to_i:
        X_cf[:, ev_to_i['TBGENE:Rv0676c|LOF']] = 1.0
    X_cf = X_cf.tocsr()

    summary = {}
    for dcode in ('BDQ', 'CFZ'):
        tr_idx = [s_to_i[s] for s in sids if s not in holdout_set and dcode in pack['labels'][s]]
        y_tr = np.array([1 if pack['labels'][sids[i]][dcode] == 'R' else 0 for i in tr_idx])
        clf_lr = LogisticRegression(C=0.5, max_iter=500).fit(X_csr[tr_idx], y_tr)
        p_ho_lr = clf_lr.predict_proba(X_csr[ho_idx])[:, 1]
        obs_mask = [i for i, s in enumerate(holdout_double) if dcode in pack['labels'][s]]
        obs_sids = [holdout_double[i] for i in obs_mask]
        obs_y = np.array([1.0 if pack['labels'][s][dcode] == 'R' else 0.0 for s in obs_sids])
        entry_lr = {
            'n_heldout_double_mutants': len(obs_mask), 'true_resistance_rate': round(float(np.mean(obs_y)), 5),
            'mean_pred_P_R': round(float(np.mean(p_ho_lr[obs_mask])), 5),
            'brier': round(float(np.mean((p_ho_lr[obs_mask] - obs_y) ** 2)), 5),
            'false_resistant_rate_at_0_5': round(float(np.mean(p_ho_lr[obs_mask] >= 0.5)), 5),
        }
        if dcode == 'BDQ':
            p_orig = clf_lr.predict_proba(X_csr[r678_idx])[:, 1]
            p_cf = clf_lr.predict_proba(X_cf)[:, 1]
            entry_lr.update({
                'cf_orig_mean': round(float(np.mean(p_orig)), 5),
                'cf_after_do_mmpl5_lof_mean': round(float(np.mean(p_cf)), 5),
                'cf_delta_mean': round(float(np.mean(p_cf - p_orig)), 5),
                'cf_pct_called_R_before': round(float(np.mean(p_orig >= 0.5)), 4),
                'cf_pct_called_R_after_do_mmpl5_lof': round(float(np.mean(p_cf >= 0.5)), 4),
                'cf_pct_resensitized': round(float(np.mean((p_orig >= 0.5) & (p_cf < 0.5)) / max(np.mean(p_orig >= 0.5), 1e-9)), 4),
            })
        summary[f'baseline_l2_logistic_{dcode}'] = entry_lr

        who2_p = np.array([1.0 if pack['who_v2'].get(s, {}).get(dcode) == 'R' else 0.0 for s in obs_sids])
        zs_p = np.array([zs_probs[dcode][s] for s in obs_sids])
        summary[f'WHO_v2_{dcode}'] = {
            'n_heldout_double_mutants': len(obs_sids), 'true_resistance_rate': round(float(np.mean(obs_y)), 5),
            'mean_pred_P_R': round(float(np.mean(who2_p)), 5), 'brier': round(float(np.mean((who2_p - obs_y) ** 2)), 5),
            'false_resistant_rate_at_0_5': round(float(np.mean(who2_p >= 0.5)), 5),
        }
        summary[f'v9_do_zeroshot_{dcode}'] = {
            'n_heldout_double_mutants': len(obs_sids), 'true_resistance_rate': round(float(np.mean(obs_y)), 5),
            'mean_pred_P_R': round(float(np.mean(zs_p)), 5),
            'mean_delta_do_heldout_double': round(float(np.mean([zs_delta[s_to_i[s], drugs.index(dcode)] for s in obs_sids])), 5),
            'mean_delta_do_rv678_intact_R': round(float(np.mean([zs_delta[s_to_i[s], drugs.index(dcode)] for s in rv678_intact_bdq_r])), 5),
            'false_resistant_rate_at_0_5': round(float(np.mean(zs_p >= 0.5)), 5),
        }

    for tag in ('v9_sio_do_no_curated_norgcn', 'v8_no_curated_norgcn_nodo', 'v9_sio_do_no_curated', 'v8_no_curated_nodo'):
        er = json.loads((out_dir / f'epistasis_{tag}.json').read_text())
        for dcode, key in (('BDQ', 'heldout_double_mutant_bdq_probs'), ('CFZ', 'heldout_double_mutant_cfz_probs')):
            obs_sids = [s for s in holdout_double if dcode in pack['labels'][s]]
            obs_y = np.array([1.0 if pack['labels'][s][dcode] == 'R' else 0.0 for s in obs_sids])
            p_arr = np.array([er[key][s] for s in obs_sids])
            ent = {
                'n_heldout_double_mutants': len(obs_sids), 'true_resistance_rate': round(float(np.mean(obs_y)), 5),
                'mean_pred_P_R': round(float(np.mean(p_arr)), 5), 'brier': round(float(np.mean((p_arr - obs_y) ** 2)), 5),
                'false_resistant_rate_at_0_5': round(float(np.mean(p_arr >= 0.5)), 5),
            }
            if dcode == 'BDQ':
                ent.update({
                    'cf_orig_mean': er['counterfactual_rv678_bdq_orig_mean'],
                    'cf_after_do_mmpl5_lof_mean': er['counterfactual_rv678_bdq_after_do_mmpl5_lof_mean'],
                    'cf_delta_mean': er['counterfactual_rv678_bdq_delta_mean'],
                    'cf_pct_called_R_before': er['counterfactual_rv678_bdq_pct_called_R_before'],
                    'cf_pct_called_R_after_do_mmpl5_lof': er['counterfactual_rv678_bdq_pct_called_R_after_do_mmpl5_lof'],
                    'cf_pct_resensitized': er['counterfactual_rv678_bdq_pct_resensitized'],
                    'synthetic_interventions': er['synthetic_interventions'],
                })
            summary[f'{tag}_{dcode}'] = ent

    zs_auroc = {}
    for di, d in enumerate(drugs):
        sd = [s for s in sids if d in pack['labels'][s]]
        y = np.array([1.0 if pack['labels'][s][d] == 'R' else 0.0 for s in sd])
        p = np.array([zs_delta[s_to_i[s], di] for s in sd])
        zs_auroc[d] = round(float(roc_auc_score(y, p)), 5)
    gap = ['BDQ', 'CFZ', 'DLM', 'PZA', 'EMB', 'LZD']
    report = {
        'schema': 'nelly-tb-v9-zero-shot-epistasis-stress-v1',
        'elapsed_seconds': round(time.monotonic() - t0, 1),
        'zero_shot_do_auroc_16drug_macro': round(float(np.mean(list(zs_auroc.values()))), 5),
        'zero_shot_do_auroc_who_gap_6drug_macro': round(float(np.mean([zs_auroc[d] for d in gap])), 5),
        'zero_shot_do_auroc_per_drug': zs_auroc,
        'epistasis_stress_test': summary,
    }
    (out_dir / 'tb-v9-epistasis-stress-results.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('\n=== TB ZERO-SHOT BIOPHYSICAL do()-CIRCUIT AUROC (0 TRAINING LABELS!) ===', flush=True)
    print('  16-drug macro AUROC:', report['zero_shot_do_auroc_16drug_macro'], '6 WHO-gap macro AUROC:', report['zero_shot_do_auroc_who_gap_6drug_macro'], flush=True)
    print('  Per-drug:', zs_auroc, flush=True)
    print('\n=== TB STRICT ZERO-SHOT HELD-OUT DOUBLE-MUTANT EPISTASIS (Rv0678 + mmpL5 LoF: TRUE 0% R!) ===', flush=True)
    for k, v in sorted(summary.items()):
        print(f'  {k:38s} P(R)={v["mean_pred_P_R"]:.4f} FRR={v["false_resistant_rate_at_0_5"]:.3f} Brier={v.get("brier", "-")} cf_before={v.get("cf_orig_mean", "-")} cf_after={v.get("cf_after_do_mmpl5_lof_mean", "-")} delta={v.get("cf_delta_mean", "-")} resens={v.get("cf_pct_resensitized", "-")}', flush=True)


if __name__ == '__main__':
    main()

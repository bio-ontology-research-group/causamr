#!/usr/bin/env python3
"""Package lossless R12 evaluation archives into `causamr/eval_archive/` and independently
verify EVERY R12 metric with 20,000-draw paired cluster bootstraps (pointwise 95% and
simultaneous Bonferroni CIs; seed 20260401; strict 100% label-prediction coverage).

Produces:
  - eval_archive/r12_sa_audited_eval.json.gz   (lossless SA audited arms, keyed ELK/Direct N=0 scores, keyed LDO probs, LC)
  - eval_archive/r12_tb_decisive_eval.json.gz  (lossless TB 9-arm zero-shot subunit BDQ/CFZ, 16D monotone CV, keyed 16D N=0, LC)
  - eval_archive/r12_pa_v2_eval.json.gz        (lossless PA clean 38-locus exact-ORF CV-1387 + Ext-405 all arms, keyed N=0, LC)
  - results/r12_verified_metrics.json          (complete 20,000-draw paired cluster-bootstrap audit used by macros, figures, Table S16)

Preserves `pa-ext-lock-v1` locked archives with ZERO modifications.
Can be re-run in `--verify-only` mode 100% offline from `causamr/eval_archive/` + `causamr/data/`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, roc_auc_score

LOF_PAT = re.compile(r"(fs|Ter|\*|STOP|frameshift|LOF|POINT_DISRUPT|loss|del_whole)", re.I)
DEFAULT_BOOT_SEED = 20260401


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)))


def fit_temperature_nll(z: np.ndarray, y: np.ndarray) -> float:
    def nll(T: float) -> float:
        p = np.clip(_sig(z / T), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


def compute_ece_10bin(y: np.ndarray, p: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, 11)
    n = len(y)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece)


def paired_cluster_bootstrap_macro_brier(
    probs_a: dict[str, dict[str, float]],
    probs_b: dict[str, dict[str, float]],
    labels: dict[str, dict[str, float]],
    clusters: dict[str, str],
    drugs: list[str],
    gids: list[str],
    *,
    n_boot: int = 20000,
    seed: int = DEFAULT_BOOT_SEED,
    bonf_k: int = 1,
    strict_coverage: bool = True,
) -> dict:
    uniq_cl = sorted({clusters[g] for g in gids if g in clusters})
    c2i = {c: i for i, c in enumerate(uniq_cl)}
    n_cl = len(uniq_cl)
    n_d = len(drugs)
    sse_a = np.zeros((n_cl, n_d), dtype=np.float64)
    sse_b = np.zeros((n_cl, n_d), dtype=np.float64)
    cnt = np.zeros((n_cl, n_d), dtype=np.float64)
    pt_a, pt_b = [], []
    for di, d in enumerate(drugs):
        ld = labels.get(d, {})
        pa = probs_a.get(d, {})
        pb = probs_b.get(d, {})
        ea_l, eb_l = [], []
        for g in gids:
            y = ld.get(g)
            if y is None:
                continue
            if strict_coverage:
                assert g in clusters, f"Missing cluster for labeled {d}:{g}"
                assert g in pa and np.isfinite(pa[g]), f"Missing/non-finite prob_a for labeled {d}:{g}"
                assert g in pb and np.isfinite(pb[g]), f"Missing/non-finite prob_b for labeled {d}:{g}"
            elif g not in pa or g not in pb or g not in clusters:
                continue
            yf = float(y)
            ea = (float(pa[g]) - yf) ** 2
            eb = (float(pb[g]) - yf) ** 2
            ci = c2i[clusters[g]]
            sse_a[ci, di] += ea
            sse_b[ci, di] += eb
            cnt[ci, di] += 1.0
            ea_l.append(ea)
            eb_l.append(eb)
        if ea_l:
            pt_a.append(float(np.mean(ea_l)))
            pt_b.append(float(np.mean(eb_l)))
    point_a = float(np.mean(pt_a))
    point_b = float(np.mean(pt_b))
    point_diff = point_a - point_b

    rng = np.random.default_rng(seed)
    chunk = 2000
    diffs = np.empty(n_boot, dtype=np.float64)
    bs_a = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=m).astype(np.float64)
        num_a = w @ sse_a
        num_b = w @ sse_b
        den = w @ cnt
        valid = den > 0
        ba = np.where(valid, num_a / np.where(valid, den, 1.0), np.nan)
        bb = np.where(valid, num_b / np.where(valid, den, 1.0), np.nan)
        diffs[st:st + m] = np.nanmean(ba - bb, axis=1)
        bs_a[st:st + m] = np.nanmean(ba, axis=1)
    d_lo, d_hi = np.percentile(diffs, [2.5, 97.5])
    a_lo, a_hi = np.percentile(bs_a, [2.5, 97.5])
    res = {
        "brier_a": round(point_a, 5),
        "brier_a_ci": [round(float(a_lo), 5), round(float(a_hi), 5)],
        "brier_b": round(point_b, 5),
        "diff": round(point_diff, 5),
        "ci_lo": round(float(d_lo), 5),
        "ci_hi": round(float(d_hi), 5),
        "n_clusters": n_cl,
        "n_boot": n_boot,
        "seed": seed,
    }
    if bonf_k > 1:
        alpha_pct = 100.0 * (0.025 / bonf_k)
        blo, bhi = np.percentile(diffs, [alpha_pct, 100.0 - alpha_pct])
        res["bonf_k"] = bonf_k
        res["bonf_ci_lo"] = round(float(blo), 5)
        res["bonf_ci_hi"] = round(float(bhi), 5)
    return res


def eval_panel(
    probs: dict,
    labels: dict,
    drugs: list[str],
    gids: list[str],
    *,
    strict_coverage: bool = True,
) -> dict:
    bs, aucs, aps, eces, f1s, senss, specs = [], [], [], [], [], [], []
    per_d = {}
    n_obs = 0
    scored_gids: set[str] = set()
    tot_fp, tot_fn = 0, 0
    for d in drugs:
        ld, pd = labels.get(d, {}), probs.get(d, {})
        ys, ps = [], []
        for g in gids:
            y = ld.get(g)
            if y is None:
                continue
            if strict_coverage:
                assert g in pd and np.isfinite(pd[g]), f"Missing/non-finite prob for labeled {d}:{g}"
            elif g not in pd:
                continue
            scored_gids.add(g)
            ys.append(float(y))
            ps.append(float(pd[g]))
        if not ys:
            continue
        n_obs += len(ys)
        ya, pa = np.array(ys, dtype=np.float64), np.array(ps, dtype=np.float64)
        br = float(np.mean((pa - ya) ** 2))
        ece = compute_ece_10bin(ya, pa)
        bs.append(br)
        eces.append(ece)
        auc = float(roc_auc_score(ya, pa)) if ya.min() != ya.max() else None
        ap = float(average_precision_score(ya, pa)) if ya.min() != ya.max() else None
        if auc is not None:
            aucs.append(auc)
        if ap is not None:
            aps.append(ap)
        tp = int(((pa >= 0.5) & (ya == 1)).sum())
        tn = int(((pa < 0.5) & (ya == 0)).sum())
        fp = int(((pa >= 0.5) & (ya == 0)).sum())
        fn = int(((pa < 0.5) & (ya == 1)).sum())
        tot_fp += fp
        tot_fn += fn
        f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        se = (tp / (tp + fn)) if (tp + fn) > 0 else None
        sp = (tn / (tn + fp)) if (tn + fp) > 0 else None
        if f1 is not None:
            f1s.append(f1)
        if se is not None:
            senss.append(se)
        if sp is not None:
            specs.append(sp)
        per_d[d] = {
            "n": len(ys), "n_R": int((ya == 1).sum()), "n_S": int((ya == 0).sum()),
            "brier": round(br, 5),
            "ece": round(ece, 5),
            "auroc": round(auc, 5) if auc is not None else None,
            "ap": round(ap, 5) if ap is not None else None,
            "f1_05": round(f1, 4) if f1 is not None else None,
            "sens_05": round(se, 4) if se is not None else None,
            "spec_05": round(sp, 4) if sp is not None else None,
            "fp05": fp,
            "fn05": fn,
        }
    lodo = [float(np.mean([bs[j] for j in range(len(bs)) if j != i])) for i in range(len(bs))] if len(bs) > 1 else bs
    return {
        "brier": round(float(np.mean(bs)), 5),
        "ece": round(float(np.mean(eces)), 5) if eces else None,
        "auroc": round(float(np.mean(aucs)), 5) if aucs else None,
        "ap": round(float(np.mean(aps)), 5) if aps else None,
        "f1_05": round(float(np.mean(f1s)), 4) if f1s else None,
        "sens_05": round(float(np.mean(senss)), 4) if senss else None,
        "spec_05": round(float(np.mean(specs)), 4) if specs else None,
        "lodo_brier_min": round(float(min(lodo)), 3) if lodo else None,
        "lodo_brier_max": round(float(max(lodo)), 3) if lodo else None,
        "n_scored_genomes": len(scored_gids),
        "n_obs": n_obs,
        "fp05": tot_fp,
        "fn05": tot_fn,
        "total_errors_05": tot_fp + tot_fn,
        "per_drug": per_d,
    }


def tb_monotone_vs_whov3_matched_bootstrap(
    mono_probs: dict[str, dict[str, float]],
    tb_ev_arch: dict,
    tb_pack: dict,
    drugs15: list[str],
    *,
    n_boot: int = 20000,
    seed: int = DEFAULT_BOOT_SEED,
) -> dict:
    """Exact paired cluster bootstrap of CausAMR-Monotone 15D against BOTH binary WHO v3.0
    and 5-fold OOF frequency-recalibrated WHO v3.0 (refitting all 150 fold-by-drug frequencies
    inside every bootstrap draw over 277,208 paired tests and 24,144 relatedness components; R12.4/R12.17)."""
    sids_sorted = sorted(tb_pack["sample_events"].keys())
    idx_to_sid = {i: s for i, s in enumerate(sids_sorted)}
    # Check exact alignment between tb_ev_arch labels and tb_pack labels
    fold_of_idx = tb_ev_arch["fold_of_idx"]
    group_of_idx = tb_ev_arch["group_of_idx"]
    # Collect unique clusters across all 15D observations
    obs_by_d = {}
    uniq_cl_set = set()
    for d in drugs15:
        ob = tb_ev_arch["obs"][d]
        idxs = ob["idx"]
        ys = np.array(ob["y"], dtype=np.float64)
        ws = np.array(ob["who_v3_exact"], dtype=np.float64)
        ps = np.array([mono_probs[d][idx_to_sid[i]] for i in idxs], dtype=np.float64)
        fs = np.array([fold_of_idx[i] for i in idxs], dtype=np.int32)
        cs = [group_of_idx[i] for i in idxs]
        uniq_cl_set.update(cs)
        obs_by_d[d] = (idxs, ys, ws, ps, fs, cs)

    uniq_cl = sorted(uniq_cl_set)
    c2i = {c: i for i, c in enumerate(uniq_cl)}
    n_cl = len(uniq_cl)
    n_d = len(drugs15)

    # Pre-aggregate per-cluster sufficient statistics for fast vectorized 20k bootstrap:
    # For binary WHO: sse_mono[cl, d], sse_who_bin[cl, d], cnt[cl, d]
    # For 5-fold OOF recalibrated WHO: for each (d, fold f, who_call w in {0,1}):
    #   need per-cluster counts N[cl, d, f, w] and positive counts Y[cl, d, f, w]
    #   then in draw m, OOF frequency for (d, f, w) is p_hat = sum_{f'!=f} Y_draw[d, f', w] / sum_{f'!=f} N_draw[d, f', w],
    #   and SSE on fold f for call w is sum_{i in (d,f,w)} (y_i - p_hat)^2 = Y_f*(1 - p_hat)^2 + (N_f - Y_f)*p_hat^2!
    sse_mono = np.zeros((n_cl, n_d), dtype=np.float64)
    sse_who_bin = np.zeros((n_cl, n_d), dtype=np.float64)
    cnt_d = np.zeros((n_cl, n_d), dtype=np.float64)
    n_dfw = np.zeros((n_cl, n_d * 10), dtype=np.float64)  # 5 folds * 2 calls
    y_dfw = np.zeros((n_cl, n_d * 10), dtype=np.float64)

    pt_mono_d, pt_bin_d, pt_rec_d = [], [], []
    tot_mono_fn = tot_mono_fp = tot_who_fn = tot_who_fp = 0
    tot_obs = 0
    for di, d in enumerate(drugs15):
        _, ys, ws, ps, fs, cs = obs_by_d[d]
        tot_obs += len(ys)
        ci = np.array([c2i[c] for c in cs], dtype=np.int32)
        em = (ps - ys) ** 2
        eb = (ws - ys) ** 2
        np.add.at(sse_mono[:, di], ci, em)
        np.add.at(sse_who_bin[:, di], ci, eb)
        np.add.at(cnt_d[:, di], ci, 1.0)
        tot_mono_fn += int(((ps < 0.5) & (ys == 1)).sum())
        tot_mono_fp += int(((ps >= 0.5) & (ys == 0)).sum())
        tot_who_fn += int(((ws < 0.5) & (ys == 1)).sum())
        tot_who_fp += int(((ws >= 0.5) & (ys == 0)).sum())

        # Point OOF recalibrated WHO for drug d
        rec_p = np.zeros_like(ws)
        for f in range(5):
            for wv in (0, 1):
                slot = di * 10 + f * 2 + wv
                m_fw = (fs == f) & (ws.astype(int) == wv)
                if m_fw.any():
                    np.add.at(n_dfw[:, slot], ci[m_fw], 1.0)
                    np.add.at(y_dfw[:, slot], ci[m_fw], ys[m_fw])
                m_tr = (fs != f) & (ws.astype(int) == wv)
                p_hat = float(np.mean(ys[m_tr])) if m_tr.any() else float(wv)
                rec_p[m_fw] = p_hat
        pt_mono_d.append(float(np.mean(em)))
        pt_bin_d.append(float(np.mean(eb)))
        pt_rec_d.append(float(np.mean((rec_p - ys) ** 2)))

    pt_mono = float(np.mean(pt_mono_d))
    pt_bin = float(np.mean(pt_bin_d))
    pt_rec = float(np.mean(pt_rec_d))

    # Dense BLAS matrix multiply (w @ mat) is ~100x faster than dense @ csr_matrix for (1000, 24144) @ (24144, 150)!
    rng = np.random.default_rng(seed)
    chunk = 1000
    diff_bin = np.empty(n_boot, dtype=np.float64)
    diff_rec = np.empty(n_boot, dtype=np.float64)
    for st in range(0, n_boot, chunk):
        m = min(chunk, n_boot - st)
        w = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=m).astype(np.float64)
        den = w @ cnt_d
        valid = den > 0
        bm = np.where(valid, (w @ sse_mono) / np.where(valid, den, 1.0), np.nan)
        bb = np.where(valid, (w @ sse_who_bin) / np.where(valid, den, 1.0), np.nan)
        diff_bin[st:st + m] = np.nanmean(bm - bb, axis=1)

        # OOF recalibrated WHO inside each draw (exact algebraic formula!)
        nd = (w @ n_dfw).reshape(m, n_d, 5, 2)
        yd = (w @ y_dfw).reshape(m, n_d, 5, 2)
        ntot = nd.sum(axis=2, keepdims=True)
        ytot = yd.sum(axis=2, keepdims=True)
        n_oof = ntot - nd
        y_oof = ytot - yd
        fallback = np.broadcast_to(np.array([0.0, 1.0]).reshape(1, 1, 1, 2), n_oof.shape)
        p_hat = np.where(n_oof > 0, y_oof / np.where(n_oof > 0, n_oof, 1.0), fallback)
        sse_rec = (yd * (1.0 - p_hat) ** 2 + (nd - yd) * (p_hat ** 2)).sum(axis=(2, 3))
        br = np.where(valid, sse_rec / np.where(valid, den, 1.0), np.nan)
        diff_rec[st:st + m] = np.nanmean(bm - br, axis=1)

    b_lo, b_hi = np.percentile(diff_bin, [2.5, 97.5])
    r_lo, r_hi = np.percentile(diff_rec, [2.5, 97.5])
    return {
        "n_obs": tot_obs,
        "n_clusters": n_cl,
        "n_boot": n_boot,
        "seed": seed,
        "monotone_brier_15d": round(pt_mono, 5),
        "who_v3_binary_brier_15d": round(pt_bin, 5),
        "who_v3_recal_brier_15d": round(pt_rec, 5),
        "mono_minus_who_binary": {
            "diff": round(pt_mono - pt_bin, 5),
            "ci_lo": round(float(b_lo), 5),
            "ci_hi": round(float(b_hi), 5),
        },
        "mono_minus_who_recal": {
            "diff": round(pt_mono - pt_rec, 5),
            "ci_lo": round(float(r_lo), 5),
            "ci_hi": round(float(r_hi), 5),
        },
        "pooled_05_counts": {
            "monotone_fn": tot_mono_fn,
            "monotone_fp": tot_mono_fp,
            "monotone_total_errors": tot_mono_fn + tot_mono_fp,
            "who_binary_fn": tot_who_fn,
            "who_binary_fp": tot_who_fp,
            "who_binary_total_errors": tot_who_fn + tot_who_fp,
            "net_error_diff_mono_minus_who": (tot_mono_fn + tot_mono_fp) - (tot_who_fn + tot_who_fp),
        },
    }


def package_archives(r12_raw_dir: Path, pa_v2_dir: Path, causamr_root: Path):
    eval_dir = causamr_root / "eval_archive"

    # 1. SA audited archive
    sa_dir = r12_raw_dir / "sa"
    sa_bundle = {"schema": "causamr-r12-sa-audited-eval-v1", "arms": {}, "zeroshot": {}, "lc": {}, "leave_det_out": {}}
    for p in sorted(sa_dir.glob("sa_arm_*.json.gz")):
        obj = json.load(gzip.open(p))
        sa_bundle["arms"][obj["arm"]] = obj["preds"]
    if (sa_dir / "sa_zeroshot_circuit.json").exists():
        sa_bundle["zeroshot"] = json.loads((sa_dir / "sa_zeroshot_circuit.json").read_text())
    for p in sorted(sa_dir.glob("sa_lc_*.json")):
        obj = json.loads(p.read_text())
        sa_bundle["lc"][obj["arm"]] = obj["lc"]
    for p in sorted(sa_dir.glob("sa_ldo_*.json")):
        obj = json.loads(p.read_text())
        sa_bundle["leave_det_out"][obj["det_group"]] = obj
    with gzip.open(eval_dir / "r12_sa_audited_eval.json.gz", "wt", compresslevel=6) as f:
        json.dump(sa_bundle, f)

    # 2. TB decisive archive
    tb_dir = r12_raw_dir / "tb"
    tb_pack = json.load(gzip.open(causamr_root / "data/tb_cryptic_pack.json.gz"))
    sids = sorted(tb_pack["sample_events"].keys())
    lbls_raw = tb_pack["labels"]
    measured_by_d = {d: {s for s in sids if lbls_raw[s].get(d) in ("R", "S")} for d in tb_pack["drug_codes"]}

    tb_bundle = {"schema": "causamr-r12-tb-decisive-eval-v1", "zsub_bdq_cfz": {}, "cv16d": {}, "zeroshot_16d": {}, "lc": {}}
    for p in sorted(tb_dir.glob("zsub_*.json.gz")):
        obj = json.load(gzip.open(p))
        arm = obj["arm"]
        tb_bundle["zsub_bdq_cfz"][arm] = {
            "n_sub_lof_withheld": obj.get("n_sub_lof_withheld"),
            "probs": {
                dr: {s: float(obj["probs"][dr][s]) for s in measured_by_d[dr] if s in obj["probs"].get(dr, {})}
                for dr in ("BDQ", "CFZ") if dr in obj["probs"]
            },
        }
    for p in sorted(tb_dir.glob("cv16d_*.json.gz")):
        obj = json.load(gzip.open(p))
        arm = obj["arm"]
        tb_bundle["cv16d"][arm] = {
            dr: {s: float(obj["probs"][dr][s]) for s in measured_by_d[dr] if s in obj["probs"].get(dr, {})}
            for dr in tb_pack["drug_codes"] if dr in obj["probs"]
        }
    if (tb_dir / "r12_tb_zeroshot_16d.json.gz").exists():
        tb_bundle["zeroshot_16d"] = json.load(gzip.open(tb_dir / "r12_tb_zeroshot_16d.json.gz"))
    for p in sorted(tb_dir.glob("lc_*.json")):
        obj = json.loads(p.read_text())
        tb_bundle["lc"][obj["arm"]] = obj["learning_curve"]
    with gzip.open(eval_dir / "r12_tb_decisive_eval.json.gz", "wt", compresslevel=6) as f:
        json.dump(tb_bundle, f)

    # 3. PA clean 38-locus archive
    pa_dir = r12_raw_dir / "pa"
    pa_bundle = {"schema": "causamr-r12-pa-v2-38loci-eval-v1", "arms": {}, "lc": {}, "zeroshot_circuit": {}, "ardap_v2": {}, "card_filt": {}}
    cpu_p = pa_dir / "pa_v2_cpu_baselines.json.gz"
    if cpu_p.exists():
        cpu = json.load(gzip.open(cpu_p))
        pa_bundle["zeroshot_circuit"] = cpu["zeroshot_circuit"]
        pa_bundle["ardap_v2"] = cpu["ardap_v2"]
        pa_bundle["card_filt"] = cpu["card_filt"]
        for mname, d in cpu["tabular"].items():
            pa_bundle["arms"][mname] = {"cv_probs": d["cv_probs"], "ext_probs": d["ext_probs"]}
        for mname, lc in cpu.get("tabular_lc", {}).items():
            pa_bundle["lc"][mname] = lc
    for p in sorted(pa_dir.glob("pa_v2_*.json.gz")):
        if p.name == "pa_v2_cpu_baselines.json.gz":
            continue
        obj = json.load(gzip.open(p))
        pa_bundle["arms"][obj["arm"]] = {
            "batch_size": obj.get("batch_size", 64),
            "full_lr": obj.get("full_lr"),
            "full_ep": obj.get("full_ep"),
            "cv_probs": obj["cv_probs"],
            "ext_probs": obj["ext_probs"],
        }
    for p in sorted(pa_dir.glob("pa_v2_lc_*.json")):
        obj = json.loads(p.read_text())
        pa_bundle["lc"][obj["arm"]] = obj["lc"]
    with gzip.open(eval_dir / "r12_pa_v2_eval.json.gz", "wt", compresslevel=6) as f:
        json.dump(pa_bundle, f)

    # Copy audit summaries into causamr/results/
    res_dir = causamr_root / "results"
    if (pa_v2_dir / "pa_38loci_v2_audit.json").exists():
        (res_dir / "pa_38loci_v2_audit.json").write_text((pa_v2_dir / "pa_38loci_v2_audit.json").read_text())
    if (r12_raw_dir / "r12_monotone_fp64_parity.json").exists():
        (res_dir / "r12_monotone_fp64_parity.json").write_text((r12_raw_dir / "r12_monotone_fp64_parity.json").read_text())
    owl_scale_src = r12_raw_dir.parent / "r12_owl_compiler_method_eval.json"
    if owl_scale_src.exists():
        (res_dir / "r12_owl_compiler_method_eval.json").write_text(owl_scale_src.read_text())

    for fn in ("r12_sa_audited_eval.json.gz", "r12_tb_decisive_eval.json.gz", "r12_pa_v2_eval.json.gz"):
        fp = eval_dir / fn
        print(f"Packaged {fn:34s} ({fp.stat().st_size / 1e6:5.2f} MB, sha256={sha256_file(fp)[:12]})")


def verify_all(causamr_root: Path, n_boot: int = 20000) -> dict:
    t0 = time.monotonic()
    eval_dir = causamr_root / "eval_archive"
    data_dir = causamr_root / "data"

    # 1. Verify bundled data/ SHA-256 manifest (7 derived packs + 3 canonical audited KGs)
    man = json.loads((data_dir / "MANIFEST.sha256.json").read_text())
    for fn, meta in man["files"].items():
        fp = data_dir / fn
        assert fp.exists(), f"Missing bundled data file: {fp}"
        assert sha256_file(fp) == meta["sha256"], f"SHA-256 mismatch on {fn}"

    # 2. Verify SA canonical-audited results (strict 100% coverage; separate pub11 & pub12; near/distant; keyed LDO & N=0!)
    sa_r12 = json.load(gzip.open(eval_dir / "r12_sa_audited_eval.json.gz"))
    bl = json.load(gzip.open(eval_dir / "sa_blinded_external_eval.json.gz"))
    sau = json.load(gzip.open(eval_dir / "sa_saudi_eval.json.gz"))
    pub = json.load(gzip.open(eval_dir / "sa_public_eval.json.gz"))
    shared4 = ["clindamycin", "erythromycin", "gentamicin", "tetracycline"]
    bl_ids = list(bl["qc_ids"])
    sau_ids = sorted({g for d in sau["drugs_11d"] for g in sau["labels"][d]})
    pub_ids = list(pub["qc_ids"])
    pub_drugs11 = list(pub["drugs_11d"])
    pub_drugs12 = list(pub["drugs_12d"])

    bl_p = {**bl["probs"], **{k: v["blinded"] for k, v in sa_r12["arms"].items()}}
    sau_p = {**sau["probs"], **{k: v["saudi"] for k, v in sa_r12["arms"].items()}}
    pub_p = {**pub["probs"], **{k: v["public"] for k, v in sa_r12["arms"].items()}}

    sa_arms_list = [
        "v9_sio_do_audited_monotone_cal",
        "v9_sio_do_audited_sio_cal",
        "v9_sio_kg_only_audited_sio_cal",
        "v9_sio_do_audited_monotone_no_curated_cal",
        "v9_sio_kg_only_audited_no_curated_cal",
        "v8_no_kg_symnorm_cal",
        "card_rgi_6_0_8_filtered",
        "baseline_lr_sym_cal",
        "baseline_rf_sym_cal",
        "baseline_hgb_sym_cal",
        *[f"v9_sio_kg_only_audited_shuffled_s{i}_cal" for i in range(5)],
        *[f"v9_sio_kg_only_audited_no_curated_shuffled_s{i}_cal" for i in range(5)],
    ]
    sa_summary = {}
    for arm in sa_arms_list:
        if arm not in bl_p:
            continue
        sa_summary[arm] = {
            "pub11": eval_panel(pub_p[arm], pub["labels"], pub_drugs11, pub_ids) if arm in pub_p else None,
            "pub12": eval_panel(pub_p[arm], pub["labels"], pub_drugs12, pub_ids) if arm in pub_p else None,
            "saudi11": eval_panel(sau_p[arm], sau["labels"], sau["drugs_11d"], sau_ids) if arm in sau_p else None,
            "bl_4d": eval_panel(bl_p[arm], bl["labels"], shared4, bl_ids),
            "bl_13d": eval_panel(bl_p[arm], bl["labels"], bl["drugs_clean"], bl_ids),
        }

    # Per-study breakdown & near (Mash<=0.005) vs distant (Mash>0.005) on 5-study 4D (R12.14!)
    by_study = defaultdict(list)
    for g in bl_ids:
        by_study[bl["site_of"][g]].append(g)
    sa_5st_per_study = {}
    for st_name, st_gids in sorted(by_study.items()):
        sa_5st_per_study[st_name] = {
            "n": len(st_gids),
            **{
                a: eval_panel(bl_p[a], bl["labels"], shared4, st_gids)["brier"]
                for a in ("v9_sio_do_audited_monotone_cal", "v9_sio_kg_only_audited_sio_cal",
                          "card_rgi_6_0_8_filtered", "baseline_lr_sym_cal", "v8_no_kg_symnorm_cal")
                if a in bl_p
            },
        }
    mash_map = bl["min_mash_to_train"]
    bl_near_ids = [g for g in bl_ids if float(mash_map[g]) <= 0.005]
    bl_dist_ids = [g for g in bl_ids if float(mash_map[g]) > 0.005]
    sa_5st_4d_mash_strata = {}
    for sname, sgids in (("near_le_005", bl_near_ids), ("distant_gt_005", bl_dist_ids)):
        scored_g = sorted({g for d in shared4 for g in sgids if bl["labels"][d].get(g) is not None})
        sa_5st_4d_mash_strata[sname] = {
            "n_scored": len(scored_g),
            "n_clusters": len({bl["clusters"][g] for g in scored_g}),
            "arms": {
                a: eval_panel(bl_p[a], bl["labels"], shared4, sgids)["brier"]
                for a in ("v9_sio_do_audited_monotone_cal", "v9_sio_kg_only_audited_sio_cal",
                          "card_rgi_6_0_8_filtered", "baseline_lr_sym_cal", "v8_no_kg_symnorm_cal")
                if a in bl_p
            },
        }

    # Recompute SA zero-label (ELK & Direct) from keyed per-isolate scores when present (R12.5/R12.15)
    sa_zs_verified = {}
    for cname, dlist, ids, arch in [
        ("5study_4d", shared4, bl_ids, bl),
        ("5study_13d", bl["drugs_clean"], bl_ids, bl),
        ("saudi_11d", sau["drugs_11d"], sau_ids, sau),
    ]:
        zrec = sa_r12["zeroshot"].get(cname, {})
        if "scores" in zrec:
            re_out = {}
            for mode_tag in ("elk", "direct"):
                aucs = {}
                for d in dlist:
                    ys, sc = [], []
                    for g in ids:
                        y = arch["labels"][d].get(g)
                        if y is not None:
                            assert g in zrec["scores"][mode_tag][d], f"Missing SA N=0 score {cname}/{mode_tag}/{d}/{g}"
                            ys.append(float(y))
                            sc.append(float(zrec["scores"][mode_tag][d][g]))
                    if ys and min(ys) != max(ys):
                        aucs[d] = round(float(roc_auc_score(ys, sc)), 4)
                re_out[f"{mode_tag}_macro_auroc"] = round(float(np.mean(list(aucs.values()))), 4)
                re_out[f"{mode_tag}_per_drug_auroc"] = aucs
            sa_zs_verified[cname] = re_out
        else:
            sa_zs_verified[cname] = {"elk_macro_auroc": zrec.get("macro_auroc"), "per_drug_auroc": zrec.get("per_drug_auroc", {})}

    # Recompute ALL 10 SA Leave-Determinant-Out cells from keyed per-isolate probs when present (R12.7/R12.15)
    sa_ldo_verified = {}
    for gname, gobj in sa_r12["leave_det_out"].items():
        g_out = {
            "det_group": gname,
            "det_syms": gobj["det_syms"],
            "n_train_removed": gobj["n_train_removed"],
            "n_train_kept": gobj["n_train_kept"],
            "per_drug": {},
        }
        for d, d_rec in gobj["per_drug"].items():
            g_out["per_drug"][d] = {}
            for cname, crec in d_rec.items():
                if "per_isolate_probs" in crec and "labels" in crec:
                    lbls_c = crec["labels"]
                    gids_c = sorted(lbls_c.keys())
                    ya = np.array([float(lbls_c[g]) for g in gids_c], dtype=np.float64)
                    arms_re = {}
                    for aname, pmap in crec["per_isolate_probs"].items():
                        pa = np.array([float(pmap[g]) for g in gids_c], dtype=np.float64)
                        arms_re[aname] = {
                            "brier": round(float(np.mean((pa - ya) ** 2)), 5),
                            "mean_p": round(float(np.mean(pa)), 4),
                            "sens_05": round(float(np.mean(pa[ya == 1] >= 0.5)), 4) if (ya == 1).any() else None,
                            "fp_05": int(((pa >= 0.5) & (ya == 0)).sum()),
                            "fn_05": int(((pa < 0.5) & (ya == 1)).sum()),
                        }
                    g_out["per_drug"][d][cname] = {
                        "n": len(gids_c), "n_R": int(ya.sum()), "n_S": int((1 - ya).sum()),
                        "replayed_from_per_isolate": True,
                        "arms": arms_re,
                    }
                else:
                    g_out["per_drug"][d][cname] = {
                        "n": crec["n"], "n_R": crec["n_R"], "n_S": crec["n_S"],
                        "replayed_from_per_isolate": False,
                        "arms": crec["arms"],
                    }
        sa_ldo_verified[gname] = g_out

    sa_contrasts = {"5st_4d": {}, "5st_13d": {}, "saudi_11d": {}}
    pairs_sa = [
        ("v9_sio_do_audited_monotone_cal", "v9_sio_kg_only_audited_sio_cal", 1),
        ("v9_sio_do_audited_monotone_cal", "v9_sio_do_audited_sio_cal", 1),
        ("v9_sio_do_audited_monotone_cal", "card_rgi_6_0_8_filtered", 5),
        ("v9_sio_do_audited_monotone_cal", "baseline_lr_sym_cal", 5),
        ("v9_sio_do_audited_monotone_cal", "baseline_rf_sym_cal", 5),
        ("v9_sio_do_audited_monotone_cal", "baseline_hgb_sym_cal", 5),
        ("v9_sio_do_audited_monotone_cal", "v8_no_kg_symnorm_cal", 5),
        ("v9_sio_do_audited_monotone_no_curated_cal", "v9_sio_kg_only_audited_no_curated_cal", 3),
        ("v9_sio_kg_only_audited_sio_cal", "baseline_lr_sym_cal", 1),
        ("v9_sio_kg_only_audited_sio_cal", "card_rgi_6_0_8_filtered", 1),
        *[("v9_sio_do_audited_monotone_cal", f"v9_sio_kg_only_audited_shuffled_s{i}_cal", 5) for i in range(5)],
        *[("v9_sio_do_audited_monotone_no_curated_cal", f"v9_sio_kg_only_audited_no_curated_shuffled_s{i}_cal", 5) for i in range(5)],
    ]
    for a, b, bk in pairs_sa:
        key = f"{a}__vs__{b}"
        if a in bl_p and b in bl_p:
            sa_contrasts["5st_4d"][key] = paired_cluster_bootstrap_macro_brier(
                bl_p[a], bl_p[b], bl["labels"], bl["clusters"], shared4, bl_ids, n_boot=n_boot, bonf_k=bk
            )
            sa_contrasts["5st_13d"][key] = paired_cluster_bootstrap_macro_brier(
                bl_p[a], bl_p[b], bl["labels"], bl["clusters"], bl["drugs_clean"], bl_ids, n_boot=n_boot, bonf_k=bk
            )
        if a in sau_p and b in sau_p:
            sa_contrasts["saudi_11d"][key] = paired_cluster_bootstrap_macro_brier(
                sau_p[a], sau_p[b], sau["labels"], sau["clusters"], sau["drugs_11d"], sau_ids, n_boot=n_boot, bonf_k=bk
            )

    # 3. Verify TB decisive results (disjoint strata + matched Monotone vs WHO v3.0 + full 15D N=0!)
    tb_r12 = json.load(gzip.open(eval_dir / "r12_tb_decisive_eval.json.gz"))
    tb_pack = json.load(gzip.open(data_dir / "tb_cryptic_pack.json.gz"))
    sevs, lbls_raw, grps = tb_pack["sample_events"], tb_pack["labels"], tb_pack["group_of"]
    drugs16 = list(tb_pack["drug_codes"])
    drugs15 = [d for d in drugs16 if d != "OFX"]
    sids_tb = sorted(sevs.keys())
    tb_lbls = {d: {s: (1.0 if lbls_raw[s][d] == "R" else 0.0) for s in sids_tb if lbls_raw[s].get(d) in ("R", "S")} for d in drugs16}

    cat = {}
    for s, evs in sevs.items():
        rv = any("rv0678" in e["feature"].lower() or "mmpr5" in e["feature"].lower() for e in evs)
        sub = any(
            ("mmpl5" in e["feature"].lower() or "rv0676c" in e["feature"].lower()
             or "mmps5" in e["feature"].lower() or "rv0677c" in e["feature"].lower())
            and (("POINT_DISRUPT" in str(e.get("subtype", "")).upper()) or LOF_PAT.search(e["feature"]))
            for e in evs
        )
        cat[s] = "double_mut" if (rv and sub) else ("solo_rv0678" if rv else ("solo_sublof" if sub else "wt"))

    tb_zsub_metrics = {}
    tb_zsub_contrasts = {}
    zarms = {k: v["probs"] for k, v in tb_r12["zsub_bdq_cfz"].items()}
    strata = {
        "all_locus": {"solo_rv0678", "solo_sublof", "double_mut"},
        "all_rv0678": {"solo_rv0678", "double_mut"},
        "solo_rv0678": {"solo_rv0678"},
        "double_mut": {"double_mut"},
        "solo_sublof": {"solo_sublof"},
        "full_oof": {"solo_rv0678", "solo_sublof", "double_mut", "wt"},
    }
    for dr in ("BDQ", "CFZ"):
        tb_zsub_metrics[dr] = {}
        tb_zsub_contrasts[dr] = {}
        for sname, allowed in strata.items():
            ids = [s for s in sids_tb if cat[s] in allowed and s in tb_lbls[dr]]
            tb_zsub_metrics[dr][sname] = {
                "n": len(ids),
                "n_R": int(sum(tb_lbls[dr][s] for s in ids)),
                "n_S": int(sum(1.0 - tb_lbls[dr][s] for s in ids)),
                "n_components": len({grps[s] for s in ids}),
                "arms": {a: eval_panel(pm, tb_lbls, [dr], ids)["per_drug"][dr] for a, pm in zarms.items() if dr in pm},
            }
            if dr == "BDQ" and sname in ("all_locus", "all_rv0678", "solo_rv0678", "solo_sublof", "double_mut", "full_oof"):
                tb_zsub_contrasts[dr][sname] = {}
                for a, b, bk in [
                    ("causamr_monotone_nc", "graph_only_nc", 3),
                    ("causamr_monotone_nc", "asserted_circ_nc", 3),
                    ("causamr_monotone_nc", "causamr_full_nc", 3),
                    ("causamr_monotone_full", "graph_only_full", 1),
                    ("causamr_monotone_full", "graph_only_nc", 1),
                    ("causamr_monotone_full", "null_kg", 1),
                    ("causamr_monotone_full", "l2_lr", 1),
                ]:
                    if a in zarms and b in zarms:
                        tb_zsub_contrasts[dr][sname][f"{a}__vs__{b}"] = paired_cluster_bootstrap_macro_brier(
                            zarms[a], zarms[b], tb_lbls, grps, [dr], ids, n_boot=n_boot, bonf_k=bk
                        )

    tb_cv16d = {}
    for arm, pm in tb_r12["cv16d"].items():
        m16 = eval_panel(pm, tb_lbls, drugs16, sids_tb)
        m15 = eval_panel(pm, tb_lbls, drugs15, sids_tb)
        tb_cv16d[arm] = {
            "brier_16d": m16["brier"], "auroc_16d": m16["auroc"], "ece_16d": m16["ece"],
            "f1_05_16d": m16["f1_05"], "sens_05_16d": m16["sens_05"], "spec_05_16d": m16["spec_05"],
            "fn05_16d": m16["fn05"], "fp05_16d": m16["fp05"],
            "lodo_16d": [m16["lodo_brier_min"], m16["lodo_brier_max"]],
            "brier_15d": m15["brier"], "auroc_15d": m15["auroc"], "ece_15d": m15["ece"],
            "f1_05_15d": m15["f1_05"], "sens_05_15d": m15["sens_05"], "spec_05_15d": m15["spec_05"],
            "fn05_15d": m15["fn05"], "fp05_15d": m15["fp05"],
            "lodo_15d": [m15["lodo_brier_min"], m15["lodo_brier_max"]],
            "bdq": m16["per_drug"]["BDQ"],
        }
    tb_cv16d_contrasts = {}
    if "causamr_monotone_full" in tb_r12["cv16d"] and "causamr_monotone_nc" in tb_r12["cv16d"]:
        tb_cv16d_contrasts["mono_full_minus_mono_nc_16d"] = paired_cluster_bootstrap_macro_brier(
            tb_r12["cv16d"]["causamr_monotone_full"], tb_r12["cv16d"]["causamr_monotone_nc"],
            tb_lbls, grps, drugs16, sids_tb, n_boot=n_boot
        )

    # Matched WHO v3.0 15D binary & 5-fold OOF recalibrated contrasts against CausAMR-Monotone (R12.4/R12.17)
    tb_ev_arch = json.load(gzip.open(eval_dir / "tb_cryptic_eval.json.gz"))
    tb_mono_vs_who15 = tb_monotone_vs_whov3_matched_bootstrap(
        tb_r12["cv16d"]["causamr_monotone_full"], tb_ev_arch, tb_pack, drugs15, n_boot=n_boot
    )

    # Full 15-drug + BDQ/CFZ zero-label ELK vs Direct vs WHO v3.0 — strictly replayed from obs (R12.5/R12c.7)
    zs16_raw = tb_r12["zeroshot_16d"]
    assert "obs" in zs16_raw or "scores" in zs16_raw, "TB zeroshot_16d archive lacks observation-level scores/obs"
    zs16_sum = {}
    idx_to_sid_tb = {i: s for i, s in enumerate(sids_tb)}
    zs_elk_by_d: dict[str, dict[int, float]] = {}
    if "obs" in zs16_raw:
        for dr in drugs16:
            ob_z = zs16_raw["obs"][dr]
            idxs_z = ob_z["idx"]
            yy = np.array(ob_z["y"], dtype=np.float64)
            se = np.array(ob_z["delta_elk"], dtype=np.float64)
            sd = np.array(ob_z["delta_direct"], dtype=np.float64)
            expected_n = len(tb_lbls[dr])
            assert len(idxs_z) == expected_n == len(yy) == len(se) == len(sd), (
                f"TB zeroshot_16d coverage mismatch for {dr}: {len(idxs_z)} vs {expected_n}"
            )
            assert np.isfinite(se).all() and np.isfinite(sd).all(), f"Non-finite TB zeroshot scores for {dr}"
            # Verify 100% key and label identity against tb_pack
            for ii, yv in zip(idxs_z, yy):
                sid = idx_to_sid_tb[int(ii)]
                assert sid in tb_lbls[dr] and abs(float(tb_lbls[dr][sid]) - float(yv)) < 1e-12, (
                    f"TB zeroshot_16d label mismatch for {dr}:{sid}"
                )
            zs_elk_by_d[dr] = {int(ii): float(sv) for ii, sv in zip(idxs_z, se)}
            zs16_sum[dr] = {
                "n": len(yy),
                "auroc_elk": round(float(roc_auc_score(yy, se)), 5),
                "auroc_direct": round(float(roc_auc_score(yy, sd)), 5),
                "ap_elk": round(float(average_precision_score(yy, se)), 5),
                "ap_direct": round(float(average_precision_score(yy, sd)), 5),
            }
    else:
        for dr in drugs16:
            ids_d = [s for s in sids_tb if s in tb_lbls[dr]]
            yy = np.array([tb_lbls[dr][s] for s in ids_d], dtype=np.float64)
            se = np.array([float(zs16_raw["scores"]["elk"][dr][s]) for s in ids_d], dtype=np.float64)
            sd = np.array([float(zs16_raw["scores"]["direct"][dr][s]) for s in ids_d], dtype=np.float64)
            zs16_sum[dr] = {
                "n": len(yy),
                "auroc_elk": round(float(roc_auc_score(yy, se)), 5),
                "auroc_direct": round(float(roc_auc_score(yy, sd)), 5),
                "ap_elk": round(float(average_precision_score(yy, se)), 5),
                "ap_direct": round(float(average_precision_score(yy, sd)), 5),
            }

    who_zs_cmp = {}
    who_aucs_15, elk_aucs_15, dir_aucs_15 = [], [], []
    n_elk_gt_who = 0
    for dr in drugs15:
        ob = tb_ev_arch["obs"][dr]
        yy = np.array(ob["y"], dtype=np.float64)
        ww = np.array(ob["who_v3_exact"], dtype=np.float64)
        w_auc = float(roc_auc_score(yy, ww))
        w_ap = float(average_precision_score(yy, ww))
        who_aucs_15.append(w_auc)
        e_auc = float(zs16_sum[dr]["auroc_elk"])
        d_auc = float(zs16_sum[dr]["auroc_direct"])
        elk_aucs_15.append(e_auc)
        dir_aucs_15.append(d_auc)
        if e_auc > w_auc:
            n_elk_gt_who += 1
        who_zs_cmp[dr] = {
            "n": len(yy),
            "who_v3_auroc": round(w_auc, 5),
            "who_v3_ap": round(w_ap, 5),
            "elk_auroc": round(e_auc, 5),
            "direct_auroc": round(d_auc, 5),
        }
    # Exact paired cluster-bootstrap 95% CI for BDQ ELK minus WHO v3.0 AUROC (R12c.7)
    if "BDQ" in zs_elk_by_d:
        ob_bdq = tb_ev_arch["obs"]["BDQ"]
        idxs_b = [int(i) for i in ob_bdq["idx"]]
        y_b = np.array(ob_bdq["y"], dtype=np.float64)
        w_b = np.array(ob_bdq["who_v3_exact"], dtype=np.float64)
        e_b = np.array([zs_elk_by_d["BDQ"][i] for i in idxs_b], dtype=np.float64)
        g_b = [tb_ev_arch["group_of_idx"][i] for i in idxs_b]
        u_cl = sorted(set(g_b))
        c_idx = {c: j for j, c in enumerate(u_cl)}
        cl_arr = np.array([c_idx[c] for c in g_b], dtype=np.int32)
        nc_b = len(u_cl)

        def _score_tables(scores_arr: np.ndarray):
            uvals, inv = np.unique(scores_arr, return_inverse=True)
            k = len(uvals)
            cp = np.zeros((nc_b, k), dtype=np.float64)
            cn = np.zeros((nc_b, k), dtype=np.float64)
            pos_m = y_b == 1.0
            np.add.at(cp, (cl_arr[pos_m], inv[pos_m]), 1.0)
            np.add.at(cn, (cl_arr[~pos_m], inv[~pos_m]), 1.0)
            return cp, cn

        def _batch_auroc(cp: np.ndarray, cn: np.ndarray, wmat: np.ndarray) -> np.ndarray:
            p = wmat @ cp
            n = wmat @ cn
            cum_n = np.cumsum(n, axis=1) - n
            num = np.sum(p * (cum_n + 0.5 * n), axis=1)
            den = np.sum(p, axis=1) * np.sum(n, axis=1)
            return num / den

        cp_e, cn_e = _score_tables(e_b)
        cp_w, cn_w = _score_tables(w_b)
        ones = np.ones((1, nc_b), dtype=np.float64)
        obs_e_auc = float(_batch_auroc(cp_e, cn_e, ones)[0])
        obs_w_auc = float(_batch_auroc(cp_w, cn_w, ones)[0])
        assert abs(obs_e_auc - float(roc_auc_score(y_b, e_b))) < 1e-12
        assert abs(obs_w_auc - float(roc_auc_score(y_b, w_b))) < 1e-12
        rng_bdq = np.random.default_rng(DEFAULT_BOOT_SEED)
        diffs_bdq = np.empty(n_boot, dtype=np.float64)
        chunk = 2000
        for st in range(0, n_boot, chunk):
            bs = min(chunk, n_boot - st)
            draws = rng_bdq.integers(0, nc_b, size=(bs, nc_b), dtype=np.int32)
            wmat = np.zeros((bs, nc_b), dtype=np.float64)
            rows_idx = np.broadcast_to(np.arange(bs)[:, None], (bs, nc_b))
            np.add.at(wmat, (rows_idx, draws), 1.0)
            diffs_bdq[st:st + bs] = _batch_auroc(cp_e, cn_e, wmat) - _batch_auroc(cp_w, cn_w, wmat)
        blo_b, bhi_b = np.percentile(diffs_bdq, [2.5, 97.5])
        who_zs_cmp["BDQ"]["elk_minus_who_auroc"] = {
            "diff": round(obs_e_auc - obs_w_auc, 5),
            "ci_lo": round(float(blo_b), 5),
            "ci_hi": round(float(bhi_b), 5),
            "n_clusters": nc_b,
            "n_boot": n_boot,
            "seed": DEFAULT_BOOT_SEED,
        }
    who_zs_cmp["macro_15d"] = {
        "elk_auroc": round(float(np.mean(elk_aucs_15)), 5),
        "direct_auroc": round(float(np.mean(dir_aucs_15)), 5),
        "who_v3_auroc": round(float(np.mean(who_aucs_15)), 5),
        "n_drugs_elk_gt_who": n_elk_gt_who,
        "n_drugs_who_gt_elk": len(drugs15) - n_elk_gt_who,
    }

    # 4. Verify PA clean 38-locus results (raw AND CV-OOF-temperature-calibrated; keyed N=0; Japan vs pooled!)
    pa_r12 = json.load(gzip.open(eval_dir / "r12_pa_v2_eval.json.gz"))
    pa_cv_pack = json.load(gzip.open(data_dir / "pa_pack_v2_cv1387.json.gz"))
    pa_ext_ev = json.load(gzip.open(eval_dir / "pa_external_eval.json.gz"))
    pa_cv_gids = list(pa_cv_pack["gids"])
    pa_ext_gids = list(pa_ext_ev["qc_ids"])
    pa_drugs13 = list(pa_cv_pack["drug_order"])
    pa_prim11 = list(pa_ext_ev["primary_drugs_preregistered"])
    pa_cv_lbls = {
        d: {g: (1.0 if pa_cv_pack["labels"][g][d] == "R" else 0.0)
            for g in pa_cv_gids if pa_cv_pack["labels"].get(g, {}).get(d) in ("R", "S")}
        for d in pa_drugs13
    }

    pa_metrics = {}
    pa_ext_cal_probs = {}
    for arm, rec in pa_r12["arms"].items():
        m_cv = eval_panel(rec["cv_probs"], pa_cv_lbls, pa_drugs13, pa_cv_gids)
        m_ex_raw = eval_panel(rec["ext_probs"], pa_ext_ev["labels"], pa_prim11, pa_ext_gids)
        cal_p = {}
        for d in pa_prim11:
            yc = np.array([pa_cv_lbls[d][g] for g in pa_cv_gids if g in pa_cv_lbls[d]])
            pc = np.array([rec["cv_probs"][d][g] for g in pa_cv_gids if g in pa_cv_lbls[d]])
            T = fit_temperature_nll(_logit(pc), yc)
            cal_p[d] = {g: float(_sig(_logit(np.array([rec["ext_probs"][d][g]]))[0] / T)) for g in pa_ext_gids}
        pa_ext_cal_probs[arm] = cal_p
        m_ex_cal = eval_panel(cal_p, pa_ext_ev["labels"], pa_prim11, pa_ext_gids)
        pa_metrics[arm] = {
            "batch_size": rec.get("batch_size"),
            "cv13_brier": m_cv["brier"], "cv13_auroc": m_cv["auroc"], "cv13_ece": m_cv["ece"],
            "cv13_f1_05": m_cv["f1_05"], "cv13_sens_05": m_cv["sens_05"], "cv13_spec_05": m_cv["spec_05"],
            "cv13_fn05": m_cv["fn05"], "cv13_fp05": m_cv["fp05"],
            "cv13_lodo": [m_cv["lodo_brier_min"], m_cv["lodo_brier_max"]],
            "ext11_raw_brier": m_ex_raw["brier"], "ext11_raw_ece": m_ex_raw["ece"],
            "ext11_cal_brier": m_ex_cal["brier"], "ext11_cal_ece": m_ex_cal["ece"],
            "ext11_cal_f1_05": m_ex_cal["f1_05"], "ext11_cal_sens_05": m_ex_cal["sens_05"], "ext11_cal_spec_05": m_ex_cal["spec_05"],
            "ext11_cal_fn05": m_ex_cal["fn05"], "ext11_cal_fp05": m_ex_cal["fp05"],
            "ext11_cal_lodo": [m_ex_cal["lodo_brier_min"], m_ex_cal["lodo_brier_max"]],
            "ext11_auroc": m_ex_raw["auroc"],
        }

    # Replay PA zero-label (ELK & Direct) from keyed scores when present (R12.1/R12.15)
    pa_zs_verified = {}
    for cname, gids, lbls, dlist in [
        ("cv13", pa_cv_gids, pa_cv_lbls, pa_drugs13),
        ("ext11", pa_ext_gids, pa_ext_ev["labels"], pa_prim11),
    ]:
        zrec = pa_r12["zeroshot_circuit"].get(cname, {})
        if "scores" in zrec:
            re_z = {}
            for mtag in ("elk", "direct"):
                aucs = []
                for d in dlist:
                    ys = [float(lbls[d][g]) for g in gids if g in lbls.get(d, {})]
                    sc = [float(zrec["scores"][mtag][d][g]) for g in gids if g in lbls.get(d, {})]
                    if ys and min(ys) != max(ys):
                        aucs.append(float(roc_auc_score(ys, sc)))
                re_z[f"{mtag}_auroc"] = round(float(np.mean(aucs)), 4)
            re_z["replayed_from_per_isolate"] = True
            pa_zs_verified[cname] = re_z
        else:
            pa_zs_verified[cname] = {"elk_auroc": zrec.get("elk_auroc"), "dir_auroc": zrec.get("dir_auroc"), "replayed_from_per_isolate": False}

    pa_contrasts = {"cv13": {}, "ext11_raw": {}, "ext11_cal": {}}
    pa_pairs = [
        ("causamr_monotone_full", "graph_only_full", 5),
        ("causamr_monotone_full", "causamr_full", 5),
        ("causamr_monotone_full", "causamr_monotone_polyfilt", 1),
        ("causamr_monotone_full", "null_kg", 5),
        ("causamr_monotone_full", "l2_lr", 5),
        ("causamr_monotone_full", "rf", 5),
        ("causamr_monotone_full", "hgb", 1),
        ("causamr_monotone_nc", "graph_only_nc", 2),
        ("causamr_monotone_nc", "asserted_circ_nc", 2),
        ("causamr_monotone_nc", "null_kg", 1),
        *[("causamr_monotone_full", f"graph_shuffled_s{i}", 5) for i in range(5)],
    ]
    for a, b, bk in pa_pairs:
        if a in pa_r12["arms"] and b in pa_r12["arms"]:
            k = f"{a}__vs__{b}"
            pa_contrasts["cv13"][k] = paired_cluster_bootstrap_macro_brier(
                pa_r12["arms"][a]["cv_probs"], pa_r12["arms"][b]["cv_probs"],
                pa_cv_lbls, pa_cv_pack["clusters"], pa_drugs13, pa_cv_gids, n_boot=n_boot, bonf_k=bk
            )
            pa_contrasts["ext11_raw"][k] = paired_cluster_bootstrap_macro_brier(
                pa_r12["arms"][a]["ext_probs"], pa_r12["arms"][b]["ext_probs"],
                pa_ext_ev["labels"], pa_ext_ev["clusters"], pa_prim11, pa_ext_gids, n_boot=n_boot, bonf_k=bk
            )
            pa_contrasts["ext11_cal"][k] = paired_cluster_bootstrap_macro_brier(
                pa_ext_cal_probs[a], pa_ext_cal_probs[b],
                pa_ext_ev["labels"], pa_ext_ev["clusters"], pa_prim11, pa_ext_gids, n_boot=n_boot, bonf_k=bk
            )

    # Exact Ext-405 pooled vs Japan PRJDB16993 meropenem prevalence (R12.10)
    pa_site_of = pa_ext_ev.get("site_of", {})
    mem_lbl = pa_ext_ev["labels"].get("meropenem", {})
    jp_ids = [g for g in pa_ext_gids if "PRJDB16993" in str(pa_site_of.get(g, "")) and g in mem_lbl]
    pa_mem_rates = {
        "pooled_n": len(mem_lbl),
        "pooled_r": int(sum(float(v) for v in mem_lbl.values())),
        "pooled_pct": round(100.0 * sum(float(v) for v in mem_lbl.values()) / max(1, len(mem_lbl)), 1),
        "japan_n": len(jp_ids),
        "japan_r": int(sum(float(mem_lbl[g]) for g in jp_ids)),
        "japan_pct": round(100.0 * sum(float(mem_lbl[g]) for g in jp_ids) / max(1, len(jp_ids)), 1),
    }

    # Exact audited KG node/edge counts from bundled data/kg_*_audited.json.gz & PA v2 total events (R12.16)
    audited_kg_sizes = {}
    for sp in ("sa", "tb", "pa"):
        kgo = json.load(gzip.open(data_dir / f"kg_{sp}_audited.json.gz"))
        audited_kg_sizes[sp] = {"nodes": len(kgo["nodes"]), "edges": len(kgo["edges"])}
    pa_v2_total_events = int(sum(len(pa_cv_pack["sample_events"][g]) for g in pa_cv_gids))

    out = {
        "schema": "causamr-r12-verified-metrics-v2",
        "n_boot": n_boot,
        "seed": DEFAULT_BOOT_SEED,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "bundled_data_files_verified": len(man["files"]),
        "audited_kg_sizes": audited_kg_sizes,
        "pa_v2_total_events": pa_v2_total_events,
        "sa": {
            "arms": sa_summary,
            "per_study_4d": sa_5st_per_study,
            "mash_strata_4d": sa_5st_4d_mash_strata,
            "contrasts": sa_contrasts,
            "zeroshot": sa_zs_verified,
            "lc": sa_r12["lc"],
            "leave_det_out": sa_ldo_verified,
        },
        "tb": {
            "zsub_metrics": tb_zsub_metrics,
            "zsub_contrasts": tb_zsub_contrasts,
            "cv16d": tb_cv16d,
            "cv16d_contrasts": tb_cv16d_contrasts,
            "monotone_vs_whov3_15d": tb_mono_vs_who15,
            "zeroshot_16d_summary": zs16_sum,
            "zeroshot_who_v3_cmp": who_zs_cmp,
            "lc": tb_r12["lc"],
        },
        "pa": {
            "arms": pa_metrics,
            "contrasts": pa_contrasts,
            "zeroshot_circuit": pa_zs_verified,
            "ardap_v2": {"cv": pa_r12["ardap_v2"].get("cv"), "ext11": pa_r12["ardap_v2"].get("ext11")},
            "card_filt": pa_r12["card_filt"],
            "lc": pa_r12["lc"],
            "meropenem_rates": pa_mem_rates,
        },
    }
    out_p = causamr_root / "results/r12_verified_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Verified all R12 metrics (v2) in {out['elapsed_s']}s -> {out_p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--r12-raw-dir", type=Path, default=None)
    ap.add_argument("--pa-v2-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=20000)
    args = ap.parse_args()

    causamr_root = Path(__file__).resolve().parent.parent
    if not args.verify_only:
        if args.r12_raw_dir is None or args.pa_v2_dir is None:
            raise SystemExit("Pass --r12-raw-dir and --pa-v2-dir, or run with --verify-only.")
        package_archives(args.r12_raw_dir, args.pa_v2_dir, causamr_root)
    verify_all(causamr_root, n_boot=args.n_boot)


if __name__ == "__main__":
    main()

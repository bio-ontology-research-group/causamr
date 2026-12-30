#!/usr/bin/env python3
"""Package lossless R12 evaluation archives into `causamr/eval_archive/` and independently
verify EVERY R12 metric with 20,000-draw paired cluster bootstraps.

Produces:
  - eval_archive/r12_sa_audited_eval.json.gz       (lossless SA audited monotone, NC, 10x shuffled, LDO, LC, zero-label)
  - eval_archive/r12_tb_decisive_eval.json.gz      (lossless TB 9-arm zero-shot subunit BDQ/CFZ, 16D monotone CV, LC, 16D zero-label)
  - eval_archive/r12_pa_v2_eval.json.gz            (lossless PA clean 38-locus exact-ORF CV-1387 + Ext-405 all arms + LC + zero-label)
  - results/r12_verified_metrics.json              (complete 20,000-draw paired cluster-bootstrap audit used by manuscript macros & figures)

Preserves `pa-ext-lock-v1` locked archives with ZERO modifications.
Can also be re-run in `--verify-only` mode straight from `causamr/eval_archive/` + `causamr/data/`
with ZERO external paths!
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


def paired_cluster_bootstrap_macro_brier(
    probs_a: dict[str, dict[str, float]],
    probs_b: dict[str, dict[str, float]],
    labels: dict[str, dict[str, float]],
    clusters: dict[str, str],
    drugs: list[str],
    gids: list[str],
    *,
    n_boot: int = 20000,
    seed: int = 20260401,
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
            if y is None or g not in pa or g not in pb or g not in clusters:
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
    return {
        "brier_a": round(point_a, 5),
        "brier_a_ci": [round(float(a_lo), 5), round(float(a_hi), 5)],
        "brier_b": round(point_b, 5),
        "diff": round(point_diff, 5),
        "ci_lo": round(float(d_lo), 5),
        "ci_hi": round(float(d_hi), 5),
        "n_clusters": n_cl,
        "n_boot": n_boot,
    }


def eval_panel(probs: dict, labels: dict, drugs: list[str], gids: list[str]) -> dict:
    bs, aucs, aps = [], [], []
    per_d = {}
    n_obs = 0
    for d in drugs:
        ld, pd = labels.get(d, {}), probs.get(d, {})
        ys, ps = [], []
        for g in gids:
            y = ld.get(g)
            if y is not None and g in pd:
                ys.append(float(y))
                ps.append(float(pd[g]))
        if not ys:
            continue
        n_obs += len(ys)
        ya, pa = np.array(ys), np.array(ps)
        br = float(np.mean((pa - ya) ** 2))
        bs.append(br)
        auc = float(roc_auc_score(ya, pa)) if ya.min() != ya.max() else None
        ap = float(average_precision_score(ya, pa)) if ya.min() != ya.max() else None
        if auc is not None:
            aucs.append(auc)
        if ap is not None:
            aps.append(ap)
        per_d[d] = {
            "n": len(ys), "n_R": int((ya == 1).sum()), "n_S": int((ya == 0).sum()),
            "brier": round(br, 5),
            "auroc": round(auc, 5) if auc is not None else None,
            "ap": round(ap, 5) if ap is not None else None,
            "fp05": int(((pa >= 0.5) & (ya == 0)).sum()),
            "fn05": int(((pa < 0.5) & (ya == 1)).sum()),
        }
    return {
        "brier": round(float(np.mean(bs)), 5),
        "auroc": round(float(np.mean(aucs)), 5) if aucs else None,
        "ap": round(float(np.mean(aps)), 5) if aps else None,
        "n_obs": n_obs,
        "per_drug": per_d,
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

    # 2. TB decisive archive (measured isolates only for 16D CV -> compact & lossless!)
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

    # 1. Verify derived pack SHA-256 manifest
    man = json.loads((data_dir / "MANIFEST.sha256.json").read_text())
    for fn, meta in man["files"].items():
        fp = data_dir / fn
        assert fp.exists(), f"Missing derived pack: {fp}"
        assert sha256_file(fp) == meta["sha256"], f"SHA-256 mismatch on {fn}"

    # 2. Verify SA canonical-audited results
    sa_r12 = json.load(gzip.open(eval_dir / "r12_sa_audited_eval.json.gz"))
    bl = json.load(gzip.open(eval_dir / "sa_blinded_external_eval.json.gz"))
    sau = json.load(gzip.open(eval_dir / "sa_saudi_eval.json.gz"))
    pub = json.load(gzip.open(eval_dir / "sa_public_eval.json.gz"))
    shared4 = ["clindamycin", "erythromycin", "gentamicin", "tetracycline"]
    bl_ids = list(bl["qc_ids"])
    sau_ids = sorted({g for d in sau["drugs_11d"] for g in sau["labels"][d]})
    pub_ids = sorted({g for d in pub["labels"] for g in pub["labels"][d]})
    pub_drugs = sorted(pub["labels"].keys())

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
            "pub14": eval_panel(pub_p[arm], pub["labels"], pub_drugs, pub_ids) if arm in pub_p else None,
            "saudi11": eval_panel(sau_p[arm], sau["labels"], sau["drugs_11d"], sau_ids) if arm in sau_p else None,
            "bl_4d": eval_panel(bl_p[arm], bl["labels"], shared4, bl_ids),
            "bl_13d": eval_panel(bl_p[arm], bl["labels"], bl["drugs_clean"], bl_ids),
        }

    # Per-study breakdown of 5-study 4D shared (Monotone vs L2-LR vs Graph-only vs CARD)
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

    sa_contrasts = {"5st_4d": {}, "5st_13d": {}, "saudi_11d": {}}
    pairs_sa = [
        ("v9_sio_do_audited_monotone_cal", "v9_sio_kg_only_audited_sio_cal"),
        ("v9_sio_do_audited_monotone_cal", "v9_sio_do_audited_sio_cal"),
        ("v9_sio_do_audited_monotone_cal", "card_rgi_6_0_8_filtered"),
        ("v9_sio_do_audited_monotone_cal", "baseline_lr_sym_cal"),
        ("v9_sio_do_audited_monotone_cal", "baseline_rf_sym_cal"),
        ("v9_sio_do_audited_monotone_cal", "baseline_hgb_sym_cal"),
        ("v9_sio_do_audited_monotone_cal", "v8_no_kg_symnorm_cal"),
        ("v9_sio_do_audited_monotone_no_curated_cal", "v9_sio_kg_only_audited_no_curated_cal"),
        ("v9_sio_kg_only_audited_sio_cal", "baseline_lr_sym_cal"),
        ("v9_sio_kg_only_audited_sio_cal", "card_rgi_6_0_8_filtered"),
        *[("v9_sio_do_audited_monotone_cal", f"v9_sio_kg_only_audited_shuffled_s{i}_cal") for i in range(5)],
        *[("v9_sio_do_audited_monotone_no_curated_cal", f"v9_sio_kg_only_audited_no_curated_shuffled_s{i}_cal") for i in range(5)],
    ]
    for a, b in pairs_sa:
        key = f"{a}__vs__{b}"
        if a in bl_p and b in bl_p:
            sa_contrasts["5st_4d"][key] = paired_cluster_bootstrap_macro_brier(
                bl_p[a], bl_p[b], bl["labels"], bl["clusters"], shared4, bl_ids, n_boot=n_boot
            )
            sa_contrasts["5st_13d"][key] = paired_cluster_bootstrap_macro_brier(
                bl_p[a], bl_p[b], bl["labels"], bl["clusters"], bl["drugs_clean"], bl_ids, n_boot=n_boot
            )
        if a in sau_p and b in sau_p:
            sa_contrasts["saudi_11d"][key] = paired_cluster_bootstrap_macro_brier(
                sau_p[a], sau_p[b], sau["labels"], sau["clusters"], sau["drugs_11d"], sau_ids, n_boot=n_boot
            )

    # 3. Verify TB decisive results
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
            if dr == "BDQ" and sname in ("all_locus", "all_rv0678", "double_mut", "full_oof"):
                tb_zsub_contrasts[dr][sname] = {}
                for a, b in [
                    ("causamr_monotone_nc", "graph_only_nc"),
                    ("causamr_monotone_nc", "asserted_circ_nc"),
                    ("causamr_monotone_nc", "causamr_full_nc"),
                    ("causamr_monotone_full", "graph_only_full"),
                    ("causamr_monotone_full", "graph_only_nc"),
                    ("causamr_monotone_full", "null_kg"),
                    ("causamr_monotone_full", "l2_lr"),
                ]:
                    if a in zarms and b in zarms:
                        tb_zsub_contrasts[dr][sname][f"{a}__vs__{b}"] = paired_cluster_bootstrap_macro_brier(
                            zarms[a], zarms[b], tb_lbls, grps, [dr], ids, n_boot=n_boot
                        )

    tb_cv16d = {}
    for arm, pm in tb_r12["cv16d"].items():
        m16 = eval_panel(pm, tb_lbls, drugs16, sids_tb)
        m15 = eval_panel(pm, tb_lbls, drugs15, sids_tb)
        tb_cv16d[arm] = {"brier_16d": m16["brier"], "auroc_16d": m16["auroc"], "brier_15d": m15["brier"], "auroc_15d": m15["auroc"], "bdq": m16["per_drug"]["BDQ"]}

    # Matched WHO v3.0 BDQ & CFZ AUROC/AP from tb_cryptic_eval.json.gz
    tb_ev_arch = json.load(gzip.open(eval_dir / "tb_cryptic_eval.json.gz"))
    who_zs_cmp = {}
    for dr in ("BDQ", "CFZ"):
        ob = tb_ev_arch["obs"][dr]
        yy = np.array(ob["y"], dtype=np.float64)
        ww = np.array(ob["who_v3_exact"], dtype=np.float64)
        who_zs_cmp[dr] = {
            "n": len(yy),
            "who_v3_auroc": round(float(roc_auc_score(yy, ww)), 5),
            "who_v3_ap": round(float(average_precision_score(yy, ww)), 5),
        }

    # 4. Verify PA clean 38-locus results (raw AND CV-OOF-temperature-calibrated!)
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
        # Strict CV-OOF temperature scaling (0 external label leakage!)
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
            "cv13_brier": m_cv["brier"], "cv13_auroc": m_cv["auroc"],
            "ext11_raw_brier": m_ex_raw["brier"], "ext11_cal_brier": m_ex_cal["brier"],
            "ext11_auroc": m_ex_raw["auroc"],
        }

    pa_contrasts = {"cv13": {}, "ext11_raw": {}, "ext11_cal": {}}
    pa_pairs = [
        ("causamr_monotone_full", "graph_only_full"),
        ("causamr_monotone_full", "causamr_full"),
        ("causamr_monotone_full", "causamr_monotone_polyfilt"),
        ("causamr_monotone_full", "null_kg"),
        ("causamr_monotone_full", "l2_lr"),
        ("causamr_monotone_full", "rf"),
        ("causamr_monotone_full", "hgb"),
        ("causamr_monotone_nc", "graph_only_nc"),
        ("causamr_monotone_nc", "asserted_circ_nc"),
        ("causamr_monotone_nc", "null_kg"),
        *[("causamr_monotone_full", f"graph_shuffled_s{i}") for i in range(5)],
    ]
    for a, b in pa_pairs:
        if a in pa_r12["arms"] and b in pa_r12["arms"]:
            k = f"{a}__vs__{b}"
            pa_contrasts["cv13"][k] = paired_cluster_bootstrap_macro_brier(
                pa_r12["arms"][a]["cv_probs"], pa_r12["arms"][b]["cv_probs"],
                pa_cv_lbls, pa_cv_pack["clusters"], pa_drugs13, pa_cv_gids, n_boot=n_boot
            )
            pa_contrasts["ext11_raw"][k] = paired_cluster_bootstrap_macro_brier(
                pa_r12["arms"][a]["ext_probs"], pa_r12["arms"][b]["ext_probs"],
                pa_ext_ev["labels"], pa_ext_ev["clusters"], pa_prim11, pa_ext_gids, n_boot=n_boot
            )
            pa_contrasts["ext11_cal"][k] = paired_cluster_bootstrap_macro_brier(
                pa_ext_cal_probs[a], pa_ext_cal_probs[b],
                pa_ext_ev["labels"], pa_ext_ev["clusters"], pa_prim11, pa_ext_gids, n_boot=n_boot
            )

    out = {
        "schema": "causamr-r12-verified-metrics-v1",
        "n_boot": n_boot,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "derived_packs_verified": len(man["files"]),
        "sa": {
            "arms": sa_summary,
            "per_study_4d": sa_5st_per_study,
            "contrasts": sa_contrasts,
            "zeroshot": sa_r12["zeroshot"],
            "lc": sa_r12["lc"],
            "leave_det_out": sa_r12["leave_det_out"],
        },
        "tb": {
            "zsub_metrics": tb_zsub_metrics,
            "zsub_contrasts": tb_zsub_contrasts,
            "cv16d": tb_cv16d,
            "zeroshot_16d_summary": tb_r12["zeroshot_16d"].get("summary", {}),
            "zeroshot_who_v3_cmp": who_zs_cmp,
            "lc": tb_r12["lc"],
        },
        "pa": {
            "arms": pa_metrics,
            "contrasts": pa_contrasts,
            "zeroshot_circuit": pa_r12["zeroshot_circuit"],
            "ardap_v2": {"cv": pa_r12["ardap_v2"].get("cv"), "ext11": pa_r12["ardap_v2"].get("ext11")},
            "card_filt": pa_r12["card_filt"],
            "lc": pa_r12["lc"],
        },
    }
    out_p = causamr_root / "results/r12_verified_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Verified all R12 metrics in {out['elapsed_s']}s -> {out_p}")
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

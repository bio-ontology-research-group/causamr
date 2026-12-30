"""Pure-NumPy float64 exporter and inference engine for frozen MechanisticPairedModel bundles.

Allows bit-deterministic CPU FP64 inference and mechanistic attention attribution
inside lightweight clinical CWL containers (python + numpy + scipy only, no PyTorch).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .do_intervention import (
    DO_CHANNEL_NAMES,
    extract_sample_do_state,
    forward_do_circuit_numpy_fp64,
    _softplus_np,
)

FEATURE_CHANNELS = (
    "mapped_to_determinant",
    "participates_in_mechanism",
    "acts_on_target",
    "confers_resistance_to",
    "regulates",
    "part_of_operon",
    "annotated_with_go",
)
FEATURE_CHANNELS_V8 = FEATURE_CHANNELS + ("curated_confers_resistance_to",)
SUBTYPES = ("UNKNOWN", "AMR", "POINT", "POINT_DISRUPT", "BIOCIDE", "METAL", "VIRULENCE")
PHI_NAMES = (
    "exact_drug_match",
    "drug_class_match",
    "direct_target_overlap",
    "process_target_overlap",
    "chebi_role_overlap",
    "target_alteration_mechanism",
    "inactivation_or_efflux_mechanism",
    "operon_regulation_link",
    "curated_exact_drug_match",
    "curated_class_match",
)
PHI_DIM = 8
QUAL_DIM = 4


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gelu_fp64(x: np.ndarray) -> np.ndarray:
    """Exact PyTorch default GELU (erf) in float64 (uses scipy.special.erf if present, else math.erf)."""
    try:
        from scipy.special import erf
        return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))
    except ImportError:
        inv_s2 = 1.0 / math.sqrt(2.0)
        e = np.fromiter((math.erf(v * inv_s2) for v in x.ravel()), dtype=np.float64, count=x.size).reshape(x.shape)
        return 0.5 * x * (1.0 + e)


def _layernorm_fp64(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _softmax_fp64(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


_MEMBER_WEIGHT_KEYS = (
    "kg_h", "drug_q", "raw_emb", "subtype_emb", "qual_proj_w", "qual_proj_b",
    "ev_fc1_w", "ev_fc1_b", "ev_ln_w", "ev_ln_b", "ev_fc2_w", "ev_fc2_b",
    "key_w", "key_b", "val_w", "val_b", "query_w", "query_b",
    "phi_fc1_w", "phi_fc1_b", "phi_fc2_w", "phi_fc2_b",
    "dec_fc1_w", "dec_fc1_b", "dec_fc2_w", "dec_fc2_b",
    "raw_res_w", "intercept", "empty_event",
)

_DO_PARAM_KEYS = (
    "do_raw_eta_pump_lof",
    "do_raw_eta_rep_lof",
    "do_raw_eta_porin_lof",
    "do_raw_eta_act_lof",
    "do_raw_eta_acq",
    "do_raw_eta_mis",
    "do_raw_eta_prom",
    "do_raw_entity_w",
    "do_raw_alpha_porin",
    "do_raw_beta_act",
    "do_raw_gamma_efflux",
    "do_raw_gamma_inact",
    "do_raw_gamma_bypass",
    "do_skip_weight",
    "do_channel_weights",
)


def _ckpt_dims(ckpt: dict):
    sd = ckpt["state_dict"]
    width = int(ckpt.get("width") or sd["raw_emb.weight"].shape[1])
    num_heads = int(ckpt.get("num_heads") or sd["phi_attn_mlp.2.weight"].shape[0])
    return width, num_heads


def _extract_member_weights_fp64(ckpt: dict, prior: dict) -> dict:
    """Extract float64 NumPy weight dictionary (including precomputed R-GCN kg_h and drug_q) for one checkpoint."""
    import torch
    from .model import MechanisticPairedModel

    torch.set_num_threads(1)
    width, num_heads = _ckpt_dims(ckpt)
    monotone = bool(ckpt.get("monotone_circuit_readout", "do_channel_weights" in ckpt["state_dict"]))
    model = MechanisticPairedModel(
        prior, ckpt["raw_vocab"], width=width, num_heads=num_heads, dropout=0.0, raw_dropout=0.0,
        monotone_circuit_readout=monotone,
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.double().eval()
    with torch.no_grad():
        kg_h = model.compute_kg_embeddings().cpu().numpy().astype(np.float64)
        drug_q = model.compute_drug_queries(torch.from_numpy(kg_h)).cpu().numpy().astype(np.float64)
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    out = {
        "kg_h": kg_h,
        "drug_q": drug_q,
        "raw_emb": sd["raw_emb.weight"],
        "subtype_emb": sd["subtype_emb.weight"],
        "qual_proj_w": sd["qual_proj.weight"],
        "qual_proj_b": sd["qual_proj.bias"],
        "ev_fc1_w": sd["event_encoder.0.weight"],
        "ev_fc1_b": sd["event_encoder.0.bias"],
        "ev_ln_w": sd["event_encoder.1.weight"],
        "ev_ln_b": sd["event_encoder.1.bias"],
        "ev_fc2_w": sd["event_encoder.4.weight"],
        "ev_fc2_b": sd["event_encoder.4.bias"],
        "key_w": sd["key_proj.weight"],
        "key_b": sd["key_proj.bias"],
        "val_w": sd["val_proj.weight"],
        "val_b": sd["val_proj.bias"],
        "query_w": sd["query_proj.weight"],
        "query_b": sd["query_proj.bias"],
        "phi_fc1_w": sd["phi_attn_mlp.0.weight"],
        "phi_fc1_b": sd["phi_attn_mlp.0.bias"],
        "phi_fc2_w": sd["phi_attn_mlp.2.weight"],
        "phi_fc2_b": sd["phi_attn_mlp.2.bias"],
        "dec_fc1_w": sd["decision_head.0.weight"],
        "dec_fc1_b": sd["decision_head.0.bias"],
        "dec_fc2_w": sd["decision_head.3.weight"],
        "dec_fc2_b": sd["decision_head.3.bias"],
        "raw_res_w": sd["raw_residual.weight"],
        "intercept": sd["intercept"],
        "empty_event": sd["empty_event"],
    }
    if "curated_skip_weight" in sd:
        out["curated_skip_weight"] = sd["curated_skip_weight"]
    if "do_skip_weight" in sd:
        out["do_skip_weight"] = sd["do_skip_weight"]
        if "do_channel_weights" in sd:
            out["do_channel_weights"] = sd["do_channel_weights"]
        for k in _DO_PARAM_KEYS:
            if k in ("do_skip_weight", "do_channel_weights"):
                continue
            sd_key = "do_circuit." + k[len("do_"):]
            if sd_key in sd:
                out[k] = sd[sd_key]
    return out


def _build_prior_tables(kg: dict, prior: dict, drug_iris: list):
    node_by_id = {n["id"]: n for n in kg["nodes"]}
    idx_to_term = {idx: tid for tid, idx in prior["term_to_idx"].items()}
    feat_channel_names = tuple(prior.get("feature_channel_names", FEATURE_CHANNELS))
    phi_dim = int(prior.get("phi_dim", PHI_DIM))
    feat_channels_serial = {}
    feat_phi_rows = []
    feat_phi_keys = {}
    sym_to_canonical = {}
    for feat, ch_map in sorted(prior["feature_channels"].items()):
        feat_channels_serial[feat] = {ch: list(ch_map[ch]) for ch in feat_channel_names}
        feat_phi_keys[feat] = len(feat_phi_rows)
        feat_phi_rows.append(prior["pairwise_phi"][feat].astype(np.float64))
        sym = feat.split("|", 1)[1] if "|" in feat else feat
        if sym not in sym_to_canonical:
            sym_to_canonical[sym] = feat
    phi_table = (
        np.stack(feat_phi_rows, axis=0)
        if feat_phi_rows else np.zeros((0, len(drug_iris), phi_dim), dtype=np.float64)
    )
    term_labels = {
        str(idx): {"iri": tid, "label": node_by_id.get(tid, {}).get("label", tid)}
        for idx, tid in idx_to_term.items()
    }
    return node_by_id, feat_channels_serial, feat_phi_keys, sym_to_canonical, phi_table, term_labels


def export_checkpoint_to_numpy_bundle(
    ckpt_path: Path,
    kg_path: Path,
    out_dir: Path,
    temperatures: dict = None,
    drug_names: list = None,
    provenance: dict = None,
):
    """Export a frozen PyTorch MechanisticPairedModel checkpoint into a NumPy FP64 bundle.

    Pre-computes the static 2-layer R-GCN term embeddings `kg_h` and drug queries `drug_q`
    in float64 so runtime inference requires ONLY numpy (zero PyTorch/scipy dependency).
    """
    import torch
    from .kg_prior import SA_TAXON, compile_kg_prior, load_mechanistic_kg

    torch.set_num_threads(1)
    kg, kg_sha = load_mechanistic_kg(kg_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    taxon = ckpt.get("taxon") or kg.get("causal_circuit", {}).get("taxon") or kg.get("provenance", {}).get("taxon") or SA_TAXON
    prior = compile_kg_prior(
        kg, ckpt["drug_iris"], mode=ckpt["mode"], taxon=taxon, shuffle_seed=0,
        use_do_circuit=bool(ckpt.get("use_do_circuit", "do_skip_weight" in ckpt["state_dict"])),
    )
    weights = _extract_member_weights_fp64(ckpt, prior)
    node_by_id, feat_channels_serial, feat_phi_keys, sym_to_canonical, phi_table, term_labels = _build_prior_tables(
        kg, prior, ckpt["drug_iris"]
    )
    weights["feature_phi_table"] = phi_table

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights_fp64.npz"
    np.savez(weights_path, **weights)
    weights_sha = _sha256_file(weights_path)

    if drug_names is None:
        drug_names = [node_by_id.get(d, {}).get("label", d) for d in ckpt["drug_iris"]]

    width, num_heads = _ckpt_dims(ckpt)
    manifest = {
        "schema": "nelly-sa-mechanistic-v6-numpy-fp64-bundle-v1",
        "status": "research_only_not_clinically_validated",
        "mode": ckpt["mode"],
        "width": width,
        "num_heads": num_heads,
        "phi_dim": int(prior.get("phi_dim", PHI_DIM)),
        "feature_channel_names": list(prior.get("feature_channel_names", FEATURE_CHANNELS)),
        "do_circuit_spec": prior.get("do_circuit_spec"),
        "kg_sha256": kg_sha,
        "source_checkpoint_sha256": _sha256_file(ckpt_path),
        "weights_file": "weights_fp64.npz",
        "weights_sha256": weights_sha,
        "drug_iris": list(ckpt["drug_iris"]),
        "drug_names": list(drug_names),
        "temperatures": {d: float((temperatures or {}).get(d, 1.0)) for d in drug_names},
        "raw_vocab": dict(ckpt["raw_vocab"]),
        "sym_to_canonical": sym_to_canonical,
        "feature_subtypes": dict(prior["feature_subtypes"]),
        "feature_channels": feat_channels_serial,
        "feature_phi_keys": feat_phi_keys,
        "term_labels": term_labels,
        "provenance": provenance or {},
    }
    body_sha = _sha256_bytes(json.dumps(manifest, sort_keys=True).encode("utf-8"))
    manifest["bundle_sha256"] = body_sha
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest_path, weights_path, body_sha


def export_ensemble_to_numpy_bundle(
    ckpt_paths: list,
    kg_path: Path,
    out_dir: Path,
    temperatures: dict = None,
    drug_names: list = None,
    provenance: dict = None,
):
    """Export a multi-seed ensemble of frozen MechanisticPairedModel checkpoints into one NumPy FP64 bundle."""
    import torch
    from .kg_prior import SA_TAXON, compile_kg_prior, load_mechanistic_kg

    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty")
    torch.set_num_threads(1)
    kg, kg_sha = load_mechanistic_kg(kg_path)
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    ref = ckpts[0]
    ref_width, ref_heads = _ckpt_dims(ref)
    for c in ckpts[1:]:
        cw, ch = _ckpt_dims(c)
        assert c["mode"] == ref["mode"] and c["drug_iris"] == ref["drug_iris"]
        assert cw == ref_width and ch == ref_heads
        assert c["raw_vocab"] == ref["raw_vocab"]

    taxon = ref.get("taxon") or kg.get("causal_circuit", {}).get("taxon") or kg.get("provenance", {}).get("taxon") or SA_TAXON
    prior = compile_kg_prior(
        kg, ref["drug_iris"], mode=ref["mode"], taxon=taxon, shuffle_seed=0,
        use_do_circuit=bool(ref.get("use_do_circuit", "do_skip_weight" in ref["state_dict"])),
    )
    node_by_id, feat_channels_serial, feat_phi_keys, sym_to_canonical, phi_table, term_labels = _build_prior_tables(
        kg, prior, ref["drug_iris"]
    )
    weights = {"feature_phi_table": phi_table}
    for m_idx, ckpt in enumerate(ckpts):
        mw = _extract_member_weights_fp64(ckpt, prior)
        for k, arr in mw.items():
            weights[f"m{m_idx}_{k}"] = arr

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights_fp64.npz"
    np.savez(weights_path, **weights)
    weights_sha = _sha256_file(weights_path)

    if drug_names is None:
        drug_names = [node_by_id.get(d, {}).get("label", d) for d in ref["drug_iris"]]

    manifest = {
        "schema": "nelly-sa-mechanistic-v7-numpy-fp64-ensemble-v1",
        "status": "research_only_not_clinically_validated",
        "mode": ref["mode"],
        "n_members": len(ckpts),
        "width": ref_width,
        "num_heads": ref_heads,
        "phi_dim": int(prior.get("phi_dim", PHI_DIM)),
        "feature_channel_names": list(prior.get("feature_channel_names", FEATURE_CHANNELS)),
        "do_circuit_spec": prior.get("do_circuit_spec"),
        "kg_sha256": kg_sha,
        "source_checkpoint_sha256s": [_sha256_file(Path(p)) for p in ckpt_paths],
        "weights_file": "weights_fp64.npz",
        "weights_sha256": weights_sha,
        "drug_iris": list(ref["drug_iris"]),
        "drug_names": list(drug_names),
        "temperatures": {d: float((temperatures or {}).get(d, 1.0)) for d in drug_names},
        "raw_vocab": dict(ref["raw_vocab"]),
        "sym_to_canonical": sym_to_canonical,
        "feature_subtypes": dict(prior["feature_subtypes"]),
        "feature_channels": feat_channels_serial,
        "feature_phi_keys": feat_phi_keys,
        "term_labels": term_labels,
        "provenance": provenance or {},
    }
    body_sha = _sha256_bytes(json.dumps(manifest, sort_keys=True).encode("utf-8"))
    manifest["bundle_sha256"] = body_sha
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest_path, weights_path, body_sha


_SUPPORTED_SCHEMAS = (
    "nelly-sa-mechanistic-v6-numpy-fp64-bundle-v1",
    "nelly-sa-mechanistic-v7-numpy-fp64-ensemble-v1",
)


def load_numpy_bundle(bundle_dir: Path, expected_sha256: str = None):
    """Load and checksum-verify a frozen NumPy FP64 MechanisticPairedModel bundle (single or ensemble)."""
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") not in _SUPPORTED_SCHEMAS:
        raise ValueError(f"Unsupported bundle schema: {manifest.get('schema')}")
    recorded = manifest.get("bundle_sha256")
    body = {k: v for k, v in manifest.items() if k != "bundle_sha256"}
    actual = _sha256_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
    if actual != recorded:
        raise ValueError(f"Bundle manifest checksum mismatch: {actual} != {recorded}")
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"Bundle checksum mismatch against expected: {actual} != {expected_sha256}")
    weights_path = bundle_dir / manifest["weights_file"]
    if _sha256_file(weights_path) != manifest["weights_sha256"]:
        raise ValueError("Bundle weights_fp64.npz checksum mismatch")
    npz = np.load(weights_path)
    weights = {k: npz[k].astype(np.float64) for k in npz.files}
    return manifest, weights


def _resolve_feature_in_bundle(manifest: dict, feat_or_sym: str):
    """Resolve canonical feature ID, symbol, or dynamic POINT_DISRUPT wild-type base."""
    fch = manifest["feature_channels"]
    if feat_or_sym in fch:
        return feat_or_sym
    s2c = manifest["sym_to_canonical"]
    if feat_or_sym in s2c:
        return s2c[feat_or_sym]
    if "|" in feat_or_sym:
        prefix, sym = feat_or_sym.split("|", 1)
        if "_" in sym:
            base = sym.split("_", 1)[0]
            cand = f"{prefix}|{base}"
            if cand in fch:
                return cand
            if base in s2c:
                return s2c[base]
        if sym in s2c:
            return s2c[sym]
    elif "_" in feat_or_sym:
        base = feat_or_sym.split("_", 1)[0]
        if base in s2c:
            return s2c[base]
    return None


def _forward_member_fp64(events: list, manifest: dict, member_w: dict, phi_table: np.ndarray):
    """Run exact deterministic CPU float64 forward pass for one MechanisticPairedModel member."""
    width = int(manifest["width"])
    num_heads = int(manifest["num_heads"])
    head_dim = width // num_heads
    num_drugs = len(manifest["drug_iris"])
    phi_dim = int(manifest.get("phi_dim", phi_table.shape[-1] if phi_table.ndim == 3 else PHI_DIM))
    feat_channel_names = tuple(manifest.get("feature_channel_names", FEATURE_CHANNELS))
    subtype_to_idx = {s: i for i, s in enumerate(SUBTYPES)}
    kg_h = member_w["kg_h"]
    drug_q = member_w["drug_q"]  # (D, W)
    raw_vocab = manifest["raw_vocab"]
    fch_map = manifest["feature_channels"]
    phi_keys = manifest["feature_phi_keys"]
    term_labels = manifest["term_labels"]

    n_ev = len(events)
    max_len = max(1, n_ev)
    padded_ev = np.broadcast_to(member_w["empty_event"].reshape(1, width), (max_len, width)).copy()
    padded_phi = np.zeros((max_len, num_drugs, phi_dim), dtype=np.float64)
    raw_pool = np.zeros((width,), dtype=np.float64)
    resolved_meta = []

    if n_ev > 0:
        raw_vecs = []
        for slot, ev in enumerate(events):
            raw_key = ev.get("feature") or ev.get("symbol") or ev.get("gene") or ""
            canonical = _resolve_feature_in_bundle(manifest, raw_key)
            raw_id = raw_vocab.get(raw_key, 0)
            if raw_id == 0 and canonical is not None:
                raw_id = raw_vocab.get(canonical, 0)
            raw_e = member_w["raw_emb"][raw_id]  # (W,)
            raw_vecs.append(raw_e)

            st = ev.get("subtype") or manifest["feature_subtypes"].get(canonical or raw_key, "UNKNOWN")
            st_vec = member_w["subtype_emb"][subtype_to_idx.get(st, 0)]
            ident = float(ev.get("identity", 100.0)) / 100.0
            cov = float(ev.get("coverage", 100.0)) / 100.0
            method = str(ev.get("method", "")).upper()
            is_exact = 1.0 if ("EXACT" in method or "ALLELE" in method) else 0.0
            is_point = 1.0 if ("POINT" in method or st in ("POINT", "POINT_DISRUPT")) else 0.0
            q_in = np.array([ident, cov, is_exact, is_point], dtype=np.float64)
            q_vec = q_in @ member_w["qual_proj_w"].T + member_w["qual_proj_b"]
            meta_e = np.concatenate([st_vec, q_vec], axis=-1)

            fch = fch_map.get(canonical) if canonical is not None else None
            ch_vecs = []
            for ch in feat_channel_names:
                idxs = fch.get(ch, []) if fch is not None else []
                if idxs:
                    ch_vecs.append(np.mean(kg_h[idxs], axis=0))
                else:
                    ch_vecs.append(np.zeros((width,), dtype=np.float64))

            ev_in = np.concatenate([raw_e, meta_e, *ch_vecs], axis=-1)
            h1 = ev_in @ member_w["ev_fc1_w"].T + member_w["ev_fc1_b"]
            h1 = _gelu_fp64(_layernorm_fp64(h1, member_w["ev_ln_w"], member_w["ev_ln_b"]))
            ev_vec = h1 @ member_w["ev_fc2_w"].T + member_w["ev_fc2_b"]
            padded_ev[slot] = ev_vec

            if canonical is not None and canonical in phi_keys:
                padded_phi[slot] = phi_table[phi_keys[canonical]]

            mechs = [term_labels[str(i)]["label"] for i in (fch["participates_in_mechanism"] if fch else []) if str(i) in term_labels]
            targs = [term_labels[str(i)]["label"] for i in (fch["acts_on_target"] if fch else []) if str(i) in term_labels]
            resolved_meta.append({
                "input_feature": raw_key,
                "symbol": raw_key.split("|", 1)[1] if "|" in raw_key else raw_key,
                "canonical_kg_feature": canonical,
                "in_training_raw_vocab": raw_id > 0,
                "subtype": st,
                "resistance_mechanisms": sorted(set(mechs)),
                "affected_targets": sorted(set(targs)),
            })
        raw_pool = np.mean(np.stack(raw_vecs, axis=0), axis=0)

    K = (padded_ev @ member_w["key_w"].T + member_w["key_b"]).reshape(max_len, num_heads, head_dim).transpose(1, 0, 2)
    V = (padded_ev @ member_w["val_w"].T + member_w["val_b"]).reshape(max_len, num_heads, head_dim).transpose(1, 0, 2)
    Q = (drug_q @ member_w["query_w"].T + member_w["query_b"]).reshape(num_drugs, num_heads, head_dim).transpose(1, 0, 2)

    sem_logits = np.einsum("hld,hkd->hlk", K, Q) / math.sqrt(head_dim)  # (H, L, D)
    p1 = _gelu_fp64(padded_phi @ member_w["phi_fc1_w"].T + member_w["phi_fc1_b"])
    phi_bias = (p1 @ member_w["phi_fc2_w"].T + member_w["phi_fc2_b"]).transpose(2, 0, 1)
    attn = _softmax_fp64(sem_logits + phi_bias, axis=1)  # (H, L, D)

    agg_v = np.einsum("hlk,hld->hkd", attn, V).transpose(1, 0, 2).reshape(num_drugs, width)
    mean_attn = np.mean(attn, axis=0)  # (L, D)
    attn_phi = np.einsum("lk,lkp->kp", mean_attn, padded_phi)
    max_pos_phi = np.max(np.maximum(padded_phi, 0.0), axis=0)
    min_neg_phi = np.min(np.minimum(padded_phi, 0.0), axis=0)
    max_phi = max_pos_phi + min_neg_phi

    drug_cond = agg_v * drug_q
    do_spec = manifest.get("do_circuit_spec")
    z_do = None
    monotone = "do_channel_weights" in member_w
    if do_spec is not None and "do_skip_weight" in member_w:
        do_state = extract_sample_do_state(events, do_spec)
        z_do = forward_do_circuit_numpy_fp64(do_state, do_spec, member_w)  # (D, 6)
        if monotone:
            dec_in = np.concatenate([drug_cond, attn_phi, max_phi], axis=-1)
        else:
            dec_in = np.concatenate([drug_cond, attn_phi, max_phi, z_do], axis=-1)
    else:
        dec_in = np.concatenate([drug_cond, attn_phi, max_phi], axis=-1)
    d1 = _gelu_fp64(dec_in @ member_w["dec_fc1_w"].T + member_w["dec_fc1_b"])
    decision = (d1 @ member_w["dec_fc2_w"].T + member_w["dec_fc2_b"]).squeeze(-1)  # (D,)
    logits = decision + (raw_pool @ member_w["raw_res_w"].T) + member_w["intercept"]
    if "curated_skip_weight" in member_w and phi_dim >= 10:
        w_skip = member_w["curated_skip_weight"]
        cur_exact_sum = np.clip(np.sum(padded_phi[:, :, 8], axis=0), -3.0, 3.0)
        logits = logits + w_skip[0] * max_phi[:, 8] + w_skip[1] * max_phi[:, 9] + w_skip[2] * cur_exact_sum
    if z_do is not None:
        w_do = _softplus_np(member_w["do_skip_weight"])
        logits = logits + w_do * z_do[:, 0]
        if monotone:
            w_ch = _softplus_np(member_w["do_channel_weights"])
            logits = logits + np.sum(w_ch * z_do[:, 1:], axis=-1)
    return logits, mean_attn, padded_phi, resolved_meta, z_do


def predict_isolate_numpy_fp64(events: list, manifest: dict, weights: dict):
    """Run exact deterministic CPU float64 inference + mechanistic attribution for one isolate.

    Supports both single-checkpoint v1 bundles and multi-seed ensemble v2 bundles.
    """
    phi_table = weights["feature_phi_table"]
    n_ev = len(events)
    z_do_mean = None
    if manifest.get("schema") == "nelly-sa-mechanistic-v7-numpy-fp64-ensemble-v1":
        n_members = int(manifest["n_members"])
        z_list, p_list, attn_list, zdo_list = [], [], [], []
        padded_phi = None
        resolved_meta = None
        for m_idx in range(n_members):
            mw = {k: weights[f"m{m_idx}_{k}"] for k in _MEMBER_WEIGHT_KEYS}
            if f"m{m_idx}_curated_skip_weight" in weights:
                mw["curated_skip_weight"] = weights[f"m{m_idx}_curated_skip_weight"]
            for dk in _DO_PARAM_KEYS:
                if f"m{m_idx}_{dk}" in weights:
                    mw[dk] = weights[f"m{m_idx}_{dk}"]
            z_m, attn_m, padded_phi, resolved_meta, zdo_m = _forward_member_fp64(events, manifest, mw, phi_table)
            z_list.append(z_m)
            p_list.append(1.0 / (1.0 + np.exp(-np.clip(z_m, -60.0, 60.0))))
            attn_list.append(attn_m)
            if zdo_m is not None:
                zdo_list.append(zdo_m)
        logits = np.mean(np.stack(z_list, axis=0), axis=0)
        probs_raw = np.mean(np.stack(p_list, axis=0), axis=0)
        mean_attn = np.mean(np.stack(attn_list, axis=0), axis=0)
        if zdo_list:
            z_do_mean = np.mean(np.stack(zdo_list, axis=0), axis=0)
    else:
        logits, mean_attn, padded_phi, resolved_meta, z_do_mean = _forward_member_fp64(events, manifest, weights, phi_table)
        probs_raw = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

    temps = np.array([manifest["temperatures"].get(d, 1.0) for d in manifest["drug_names"]], dtype=np.float64)
    probs_cal = 1.0 / (1.0 + np.exp(-np.clip(logits / temps, -60.0, 60.0)))

    phi_dim_active = int(manifest.get("phi_dim", phi_table.shape[-1] if phi_table.ndim == 3 else PHI_DIM))
    per_drug = {}
    for d_idx, dname in enumerate(manifest["drug_names"]):
        attributions = []
        if n_ev > 0:
            order = np.argsort(-mean_attn[:n_ev, d_idx])
            for slot in order[:5]:
                s = int(slot)
                phi_vec = padded_phi[s, d_idx]
                active_phi = [PHI_NAMES[j] for j in range(min(phi_dim_active, len(PHI_NAMES))) if abs(phi_vec[j]) > 0.25]
                meta = resolved_meta[s]
                attributions.append({
                    "symbol": meta["symbol"],
                    "attention_weight": round(float(mean_attn[s, d_idx]), 6),
                    "subtype": meta["subtype"],
                    "in_training_raw_vocab": meta["in_training_raw_vocab"],
                    "mechanistic_compatibility": active_phi,
                    "resistance_mechanisms": meta["resistance_mechanisms"],
                    "affected_targets": meta["affected_targets"],
                })
        entry = {
            "drug_iri": manifest["drug_iris"][d_idx],
            "logit": float(logits[d_idx]),
            "probability_resistant_raw": float(probs_raw[d_idx]),
            "probability_resistant_calibrated": float(probs_cal[d_idx]),
            "temperature": float(temps[d_idx]),
            "top_mechanistic_attributions": attributions,
        }
        if z_do_mean is not None:
            entry["do_intervention_shifts"] = {
                DO_CHANNEL_NAMES[j]: round(float(z_do_mean[d_idx, j]), 6)
                for j in range(len(DO_CHANNEL_NAMES))
            }
        per_drug[dname] = entry

    return {
        "bundle_sha256": manifest["bundle_sha256"],
        "kg_sha256": manifest["kg_sha256"],
        "mode": manifest["mode"],
        "probabilities_raw": probs_raw.tolist(),
        "probabilities_calibrated": probs_cal.tolist(),
        "mean_attention": mean_attn.tolist(),
        "drugs": per_drug,
    }

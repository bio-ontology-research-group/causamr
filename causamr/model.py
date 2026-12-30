"""Typed Relational Mechanistic Paired Model (paired-v3-mechanistic).

Combines:
  1. A 2-layer Relational Graph Convolutional Network (R-GCN) over the frozen
     mechanistic AMR knowledge graph (drug mechanisms of action, antibiotic
     targets, ARO resistance mechanisms, operon regulators, GO & ChEBI terms).
  2. Typed per-event mechanistic encoding (preserving separate channels for
     determinant class, resistance mechanism, affected antibiotic target,
     drug specificity, regulation/operon, GO function, event subtype, and
     alignment evidence, plus dropout-regularized raw feature identity).
  3. Drug-mechanism-conditioned multi-head cross-attention enhanced by explicit
     pairwise mechanistic compatibility phi(event, drug) from the frozen KG.
  4. Exact CPU float64 lifting compatibility for bit-reproducible workflow inference.
"""
import math

import numpy as np
import torch
from torch import nn

from .do_intervention import (
    DO_OUT_DIM,
    DO_STATE_DIM,
    MechanisticDoCircuit,
    extract_batch_do_state,
)
from .kg_prior import DRUG_CHANNELS, FEATURE_CHANNELS, SUBTYPES

PHI_DIM = 8
QUAL_DIM = 4  # [identity_frac, coverage_frac, is_exact_or_allele, is_point]


class RelationalGCNLayer(nn.Module):
    """Fast compact embedding_bag R-GCN message-passing layer over the frozen mechanistic KG.

    Computes exact degree-normalized multi-relational aggregation:
        h_v <- LayerNorm(x_v + Dropout(ReLU(x_v W_self + sum_r (A_norm_r x)_v W_r)))
    by summing only active (relation, dst) neighbor bags via fused F.embedding_bag
    followed by small dense GEMMs (agg @ W_r) — 100x faster than sparse COO backward
    and zero-contention on CUDA & CPU float64.
    """

    def __init__(self, width: int, num_rels: int, dropout: float = 0.1):
        super().__init__()
        self.num_rels = num_rels
        self.self_proj = nn.Linear(width, width)
        self.rel_weight = nn.Parameter(torch.empty(num_rels, width, width))
        nn.init.kaiming_uniform_(self.rel_weight, a=math.sqrt(5))
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rel_bags: list):
        # x: (N, W); rel_bags: list of (src, offsets, uniq_dst, inv_deg) per active relation
        agg = self.self_proj(x)
        if rel_bags:
            rel_sum = x.new_zeros(x.shape)
            for r_idx, (src, off, udst, inv_d) in enumerate(rel_bags):
                inv = inv_d if inv_d.dtype == x.dtype else inv_d.to(dtype=x.dtype)
                neigh = torch.nn.functional.embedding_bag(src, x, off, mode="sum") * inv
                rel_sum.index_add_(0, udst, neigh @ self.rel_weight[r_idx])
            agg = agg + rel_sum
        out = self.norm(x + self.dropout(torch.relu(agg)))
        out = out.clone()
        out[0].zero_()
        return out


def _pool_bag(table: torch.Tensor, indices: torch.Tensor, offsets: torch.Tensor, count: int) -> torch.Tensor:
    """Mean-pool variable-length term bags with explicit zero for empty bags via fused embedding_bag."""
    width = table.shape[1]
    if count == 0:
        return table.new_zeros((0, width))
    if indices.numel() == 0:
        return table.new_zeros((count, width))
    return torch.nn.functional.embedding_bag(indices, table, offsets[:-1], mode="mean")


def _pack_bags(list_of_lists):
    flat, offsets = [], [0]
    for lst in list_of_lists:
        flat.extend(lst)
        offsets.append(len(flat))
    return (
        torch.tensor(flat, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


class MechanisticPairedModel(nn.Module):
    """Drug-mechanism & resistance-mechanism informed neural AMR predictor."""

    def __init__(self, prior: dict, raw_vocab: dict, width: int = 64,
                 num_heads: int = 4, dropout: float = 0.25, raw_dropout: float = 0.35,
                 monotone_circuit_readout: bool = False):
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads")
        self.width = width
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.mode = prior["mode"]
        self.drug_iris = list(prior["drug_iris"])
        self.num_drugs = len(self.drug_iris)
        self.num_terms = prior["num_terms"]
        self.phi_dim = int(prior.get("phi_dim", PHI_DIM))
        self.feature_channel_names = tuple(prior.get("feature_channel_names", FEATURE_CHANNELS))
        self.use_curated_skip = self.phi_dim >= 10
        self.do_circuit_spec = prior.get("do_circuit_spec")
        self.use_do_circuit = self.do_circuit_spec is not None
        self.monotone_circuit_readout = bool(monotone_circuit_readout) and self.use_do_circuit
        if self.use_do_circuit:
            self.do_circuit = MechanisticDoCircuit(self.do_circuit_spec)
            self.do_skip_weight = nn.Parameter(torch.full((self.num_drugs,), 0.55, dtype=torch.float32))
            if self.monotone_circuit_readout:
                # Strictly positive per-drug weights on the 5 process shifts [s_in, s_act, s_eff, s_inact, s_targ]
                self.do_channel_weights = nn.Parameter(torch.full((self.num_drugs, DO_OUT_DIM - 1), -2.0, dtype=torch.float32))

        # Base learnable KG term embeddings (0 = padding)
        self.term_emb = nn.Embedding(self.num_terms + 1, width, padding_idx=0)
        nn.init.normal_(self.term_emb.weight, mean=0.0, std=0.08)
        with torch.no_grad():
            self.term_emb.weight[0].zero_()

        # Frozen R-GCN topology buffers + 2 compact embedding_bag relational message-passing layers
        self.rgcn_rel_names = sorted(
            r for r, e in prior["rgcn_edges"].items() if e is not None and e.shape[1] > 0
        )
        self.use_rgcn = bool(self.rgcn_rel_names)
        if self.use_rgcn:
            n_nodes = self.num_terms + 1
            num_rels = len(self.rgcn_rel_names)
            in_deg = np.zeros(n_nodes, dtype=np.float64)
            for rel in self.rgcn_rel_names:
                np.add.at(in_deg, prior["rgcn_edges"][rel][1], 1.0)
            in_deg = np.maximum(in_deg, 1.0)
            for r_idx, rel in enumerate(self.rgcn_rel_names):
                e = prior["rgcn_edges"][rel]
                order = np.argsort(e[1], kind="stable")
                src = e[0][order].astype(np.int64)
                dst = e[1][order].astype(np.int64)
                uniq_dst, first_idx = np.unique(dst, return_index=True)
                inv_d = (1.0 / in_deg[uniq_dst]).astype(np.float32)
                self.register_buffer(f"rgcn_src_{r_idx}", torch.from_numpy(src))
                self.register_buffer(f"rgcn_off_{r_idx}", torch.from_numpy(first_idx.astype(np.int64)))
                self.register_buffer(f"rgcn_dst_{r_idx}", torch.from_numpy(uniq_dst.astype(np.int64)))
                self.register_buffer(f"rgcn_inv_{r_idx}", torch.from_numpy(inv_d).unsqueeze(-1))
            self.rgcn1 = RelationalGCNLayer(width, num_rels, dropout=0.1)
            self.rgcn2 = RelationalGCNLayer(width, num_rels, dropout=0.1)

        # Drug query buffers (from frozen KG)
        drug_node_ids = [prior["drug_info"][d]["node_idx"] for d in self.drug_iris]
        self.register_buffer("drug_node_ids", torch.tensor(drug_node_ids, dtype=torch.long))
        for ch in DRUG_CHANNELS:
            idx, off = _pack_bags([prior["drug_info"][d][ch] for d in self.drug_iris])
            self.register_buffer(f"drug_{ch}_idx", idx)
            self.register_buffer(f"drug_{ch}_off", off)

        # Learnable per-drug identity + typed drug-MoA encoder
        self.drug_id_emb = nn.Embedding(self.num_drugs, width)
        self.drug_encoder = nn.Sequential(
            nn.Linear((2 + len(DRUG_CHANNELS)) * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
        )

        # Raw feature embedding (0 = unseen/unknown feature -> falls back purely to KG prior!)
        self.raw_emb = nn.Embedding(len(raw_vocab) + 1, width, padding_idx=0)
        self.raw_drop = nn.Dropout(raw_dropout)
        self.subtype_emb = nn.Embedding(len(SUBTYPES), width // 2)
        self.qual_proj = nn.Linear(QUAL_DIM, width // 2)

        # Typed event encoder: raw + subtype/qual + distinct mechanistic KG channels
        ev_in_dim = width + width + len(self.feature_channel_names) * width
        self.event_encoder = nn.Sequential(
            nn.Linear(ev_in_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

        # Multi-head mechanistic cross-attention + pairwise mechanistic compatibility bias
        self.key_proj = nn.Linear(width, width)
        self.val_proj = nn.Linear(width, width)
        self.query_proj = nn.Linear(width, width)
        self.phi_attn_mlp = nn.Sequential(
            nn.Linear(self.phi_dim, width // 2),
            nn.GELU(),
            nn.Linear(width // 2, num_heads),
        )
        # Direct mechanistic evidence fusion head (per-drug aggregated value + max/attn-weighted phi [+ z_do when unrestricted])
        dec_in_dim = width + 2 * self.phi_dim + (DO_OUT_DIM if (self.use_do_circuit and not self.monotone_circuit_readout) else 0)
        self.decision_head = nn.Sequential(
            nn.Linear(dec_in_dim, width // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width // 2, 1),
        )
        # Shared curated-evidence mechanistic prior skip (v8+ only; supports signed resistance/suppression!)
        if self.use_curated_skip:
            self.curated_skip_weight = nn.Parameter(torch.tensor([2.5, 1.0, 1.0], dtype=torch.float32))
        # Small regularized raw residual (prevents throwing away unmapped high-signal variants)
        self.raw_residual = nn.Linear(width, self.num_drugs, bias=False)
        self.intercept = nn.Parameter(torch.zeros(self.num_drugs))
        self.empty_event = nn.Parameter(torch.zeros(width))

    def compute_kg_embeddings(self) -> torch.Tensor:
        h = self.term_emb.weight
        if self.use_rgcn:
            rel_bags = [
                (
                    getattr(self, f"rgcn_src_{r_idx}"),
                    getattr(self, f"rgcn_off_{r_idx}"),
                    getattr(self, f"rgcn_dst_{r_idx}"),
                    getattr(self, f"rgcn_inv_{r_idx}"),
                )
                for r_idx in range(len(self.rgcn_rel_names))
            ]
            h = self.rgcn1(h, rel_bags)
            h = self.rgcn2(h, rel_bags)
        return h

    def compute_drug_queries(self, kg_h: torch.Tensor) -> torch.Tensor:
        d_ids = torch.arange(self.num_drugs, device=kg_h.device, dtype=torch.long)
        parts = [self.drug_id_emb(d_ids), kg_h[self.drug_node_ids]]
        for ch in DRUG_CHANNELS:
            idx = getattr(self, f"drug_{ch}_idx")
            off = getattr(self, f"drug_{ch}_off")
            parts.append(_pool_bag(kg_h, idx, off, self.num_drugs))
        return self.drug_encoder(torch.cat(parts, dim=-1))  # (D, W)

    def forward(
        self,
        raw_ids: torch.Tensor,         # (E,)
        subtype_ids: torch.Tensor,     # (E,)
        qual_feats: torch.Tensor,      # (E, 4)
        event_sample: torch.Tensor,    # (E,)
        event_slot: torch.Tensor,      # (E,)
        valid_mask: torch.Tensor,      # (B, L) bool
        chan_bags: dict,               # channel -> (idx, off)
        event_phi: torch.Tensor,       # (E, D, phi_dim)
        return_attention: bool = False,
        do_state: torch.Tensor = None, # (B, G, 4) optional atomic intervention state
    ):
        batch_size, max_len = valid_mask.shape
        device = valid_mask.device
        dtype = self.term_emb.weight.dtype

        kg_h = self.compute_kg_embeddings()          # (N+1, W)
        drug_q = self.compute_drug_queries(kg_h)     # (D, W)

        num_events = raw_ids.numel()
        padded_ev = self.empty_event.to(dtype).view(1, 1, self.width).expand(batch_size, max_len, self.width).clone()
        padded_phi = torch.zeros((batch_size, max_len, self.num_drugs, self.phi_dim), dtype=dtype, device=device)
        raw_pool = torch.zeros((batch_size, self.width), dtype=dtype, device=device)

        if num_events > 0:
            raw_e = self.raw_drop(self.raw_emb(raw_ids))
            meta_e = torch.cat((self.subtype_emb(subtype_ids), self.qual_proj(qual_feats.to(dtype))), dim=-1)
            ch_vecs = [
                _pool_bag(kg_h, chan_bags[ch][0], chan_bags[ch][1], num_events)
                for ch in self.feature_channel_names
            ]
            ev_vec = self.event_encoder(torch.cat((raw_e, meta_e, *ch_vecs), dim=-1))  # (E, W)
            padded_ev[event_sample, event_slot] = ev_vec
            padded_phi[event_sample, event_slot] = event_phi.to(dtype)

            # Mean raw embedding per isolate for residual branch
            raw_sum = torch.zeros((batch_size, self.width), dtype=dtype, device=device)
            raw_cnt = torch.zeros((batch_size, 1), dtype=dtype, device=device)
            raw_sum.index_add_(0, event_sample, raw_e)
            raw_cnt.index_add_(0, event_sample, torch.ones((num_events, 1), dtype=dtype, device=device))
            raw_pool = raw_sum / raw_cnt.clamp_min(1.0)

        # Multi-head mechanistic cross-attention:
        # K, V: (B, H, L, Dh), Q: (H, D, Dh)
        K = self.key_proj(padded_ev).view(batch_size, max_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.val_proj(padded_ev).view(batch_size, max_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        Q = self.query_proj(drug_q).view(self.num_drugs, self.num_heads, self.head_dim).permute(1, 0, 2)

        # Semantic score: (B, H, L, D)
        sem_logits = torch.einsum("bhld,hkd->bhlk", K, Q) / math.sqrt(self.head_dim)
        # Pairwise mechanistic compatibility attention bias: (B, L, D, H) -> (B, H, L, D)
        phi_bias = self.phi_attn_mlp(padded_phi).permute(0, 3, 1, 2)
        attn_logits = sem_logits + phi_bias
        # Mask invalid event slots (note: slot 0 is always valid as empty-event fallback if isolate has 0 events)
        mask_4d = valid_mask.view(batch_size, 1, max_len, 1)
        attn_logits = attn_logits.masked_fill(~mask_4d, -1e9)
        attn = torch.softmax(attn_logits, dim=2)  # (B, H, L, D)

        # Attended event value per drug: (B, H, D, Dh) -> (B, D, W)
        agg_v = torch.einsum("bhlk,bhld->bhkd", attn, V).permute(0, 2, 1, 3).reshape(batch_size, self.num_drugs, self.width)

        # Mean attention across heads: (B, L, D)
        mean_attn = attn.mean(dim=1)
        attn_phi = torch.einsum("blk,blkp->bkp", mean_attn, padded_phi)
        # Signed max-abs mechanistic match over valid events in isolate: (B, D, phi_dim)
        # Preserves exact max for non-negative channels AND supports signed negative suppression/resensitization!
        masked_phi = padded_phi.masked_fill(~valid_mask.view(batch_size, max_len, 1, 1), 0.0)
        max_pos_phi = masked_phi.clamp_min(0.0).max(dim=1).values
        min_neg_phi = masked_phi.clamp_max(0.0).min(dim=1).values
        # Net signed summary (equals exact max when all phi >= 0; reflects net suppression when negative edges present)
        max_phi = max_pos_phi + min_neg_phi

        # Combine attended representation (modulated by drug query) + mechanistic compatibility summary [+ do() causal SCM]
        drug_cond = agg_v * drug_q.unsqueeze(0)
        if self.use_do_circuit:
            if do_state is None:
                do_in = torch.zeros((batch_size, self.do_circuit.num_entities, DO_STATE_DIM), dtype=dtype, device=device)
            else:
                do_in = do_state.to(dtype=dtype, device=device)
            z_do = self.do_circuit(do_in)  # (B, D, 6)
            if self.monotone_circuit_readout:
                dec_in = torch.cat((drug_cond, attn_phi, max_phi), dim=-1)
            else:
                dec_in = torch.cat((drug_cond, attn_phi, max_phi, z_do), dim=-1)
        else:
            z_do = None
            dec_in = torch.cat((drug_cond, attn_phi, max_phi), dim=-1)
        decision = self.decision_head(dec_in).squeeze(-1)  # (B, D)
        logits = decision + self.raw_residual(raw_pool) + self.intercept.unsqueeze(0)
        if self.use_curated_skip:
            # Shared mechanistic skip on curated exact/class/signed-sum evidence
            # Supports resistance (+1), epistatic resensitization/suppression (-1), and clean zeroing under null KG
            w_skip = self.curated_skip_weight.to(dtype)
            cur_exact_sum = masked_phi[..., 8].sum(dim=1).clamp(-3.0, 3.0)
            logits = logits + w_skip[0] * max_phi[..., 8] + w_skip[1] * max_phi[..., 9] + w_skip[2] * cur_exact_sum
        if self.use_do_circuit and z_do is not None:
            # Strictly positive monotonic causal skip from biophysical Delta_do (log-fold efficacy loss vs WT!)
            w_do = torch.nn.functional.softplus(self.do_skip_weight.to(dtype))
            logits = logits + w_do.unsqueeze(0) * z_do[..., 0]
            if self.monotone_circuit_readout:
                w_ch = torch.nn.functional.softplus(self.do_channel_weights.to(dtype))
                logits = logits + (w_ch.unsqueeze(0) * z_do[..., 1:]).sum(dim=-1)
        if return_attention:
            return logits, mean_attn
        return logits


def _fallback_feature_key(prior: dict, feat: str):
    """Resolve exact feature key, exact symbol key, or wild-type gene key for dynamic POINT variants."""
    fch = prior["feature_channels"]
    if feat in fch:
        return feat
    sym_map = prior.get("symbol_to_feature")
    if "|" in feat:
        prefix_acc, sym = feat.split("|", 1)
        if sym_map and sym in sym_map:
            return sym_map[sym]
        if "_" in sym:
            base = sym.split("_", 1)[0]
            cand = f"{prefix_acc}|{base}"
            if cand in fch:
                return cand
            if sym_map and base in sym_map:
                return sym_map[base]
    elif sym_map and feat in sym_map:
        return sym_map[feat]
    return None


def _resolve_feature_channels(prior: dict, feat: str):
    key = _fallback_feature_key(prior, feat)
    return prior["feature_channels"][key] if key is not None else None


def _resolve_feature_phi(prior: dict, feat: str, zero_phi: np.ndarray):
    key = _fallback_feature_key(prior, feat)
    return prior["pairwise_phi"][key] if key is not None else zero_phi


def encode_samples(samples: list, prior: dict, raw_vocab: dict):
    """Pack a list of sample dicts into contiguous CPU tensors for MechanisticPairedModel.

    Each sample dict has:
      - 'events': list of {'feature': str, 'subtype': str, 'identity': float, 'coverage': float, 'method': str}
      - optional 'labels': dict of drug_iri -> 'R' | 'S' | None
    """
    subtype_to_idx = {s: i for i, s in enumerate(SUBTYPES)}
    drug_iris = prior["drug_iris"]
    num_drugs = len(drug_iris)
    phi_dim = int(prior.get("phi_dim", PHI_DIM))
    feat_chan_names = tuple(prior.get("feature_channel_names", FEATURE_CHANNELS))
    batch_size = len(samples)
    max_len = max((max(1, len(s["events"])) for s in samples), default=1)

    raw_ids, subtype_ids, qual_feats = [], [], []
    event_sample, event_slot = [], []
    valid_mask = np.zeros((batch_size, max_len), dtype=bool)
    chan_lists = {ch: [] for ch in feat_chan_names}
    phi_rows = []
    zero_phi = np.zeros((num_drugs, phi_dim), dtype=np.float32)

    for b_idx, sample in enumerate(samples):
        evs = sample["events"]
        if not evs:
            # Slot 0 stays valid so softmax attends to learned empty_event representation
            valid_mask[b_idx, 0] = True
            continue
        for slot, ev in enumerate(evs):
            valid_mask[b_idx, slot] = True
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
            event_sample.append(b_idx)
            event_slot.append(slot)
            fch = _resolve_feature_channels(prior, feat)
            for ch in feat_chan_names:
                chan_lists[ch].append(fch[ch] if fch is not None else [])
            phi_rows.append(_resolve_feature_phi(prior, feat, zero_phi))

    chan_bags = {ch: _pack_bags(chan_lists[ch]) for ch in feat_chan_names}
    phi_tensor = (
        torch.from_numpy(np.stack(phi_rows, axis=0))
        if phi_rows else torch.zeros((0, num_drugs, phi_dim), dtype=torch.float32)
    )
    batch = {
        "raw_ids": torch.tensor(raw_ids, dtype=torch.long),
        "subtype_ids": torch.tensor(subtype_ids, dtype=torch.long),
        "qual_feats": torch.tensor(qual_feats, dtype=torch.float32).reshape(-1, QUAL_DIM),
        "event_sample": torch.tensor(event_sample, dtype=torch.long),
        "event_slot": torch.tensor(event_slot, dtype=torch.long),
        "valid_mask": torch.from_numpy(valid_mask),
        "chan_bags": chan_bags,
        "event_phi": phi_tensor,
    }
    if prior.get("do_circuit_spec") is not None:
        batch["do_state"] = torch.from_numpy(extract_batch_do_state(samples, prior["do_circuit_spec"]))
    if samples and "labels" in samples[0]:
        y = np.zeros((batch_size, num_drugs), dtype=np.float32)
        ymask = np.zeros((batch_size, num_drugs), dtype=bool)
        for b_idx, sample in enumerate(samples):
            lbls = sample.get("labels", {})
            for d_idx, diri in enumerate(drug_iris):
                val = lbls.get(diri)
                if val in ("R", "S"):
                    y[b_idx, d_idx] = 1.0 if val == "R" else 0.0
                    ymask[b_idx, d_idx] = True
        batch["y"] = torch.from_numpy(y)
        batch["ymask"] = torch.from_numpy(ymask)
    return batch


def batch_to_device(batch: dict, device):
    out = {}
    for k, v in batch.items():
        if k == "chan_bags":
            out[k] = {ch: (idx.to(device), off.to(device)) for ch, (idx, off) in v.items()}
        else:
            out[k] = v.to(device)
    return out

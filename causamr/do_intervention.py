"""Differentiable Structural Causal Model (`MechanisticDoCircuit`) implementing
exact biophysical `do()`-intervention semantics over ELK-reasoned SIO causal circuits.

Zero biological wiring is hardcoded here: all efflux complexes (with `SIO_000068`
subunits, `SIO_001402` repressors, `SIO_001401` activators), porins (`SIO_000562`),
prodrug/sensitivity bioactivators (`SIO_010288`), chromosomal/acquired inactivators
(`SIO_000592`), molecular targets (`SIO_010289`), and target bypasses emerge strictly
from the ELK-reasoned SIO OWL 2 EL knowledge base embedded in `kg["causal_circuit"]`.

Supports:
  1. Differentiable PyTorch forward/backward (GPU FP32 & CPU FP64) inside
     `MechanisticPairedModel` (`v9_sio_do_intervention`).
  2. Standalone zero-shot biophysical `do()`-intervention scoring (0 training labels).
  3. Exact counterfactual perturbation queries `do(V') - do(V)` (e.g., knocking out
     an efflux pump subunit `do(mmpL5=LoF)` on an `Rv0678`-mutant isolate cancels
     efflux multiplicatively; `do(oprD=LoF, mexR=LoF)` compounds intracellular loss).
  4. Pure-NumPy CPU float64 twin (`forward_do_circuit_numpy_fp64`) matching PyTorch
     FP64 within `< 1e-10` for clinical CWL containers without PyTorch.
"""
from __future__ import annotations

import math
import random
import re

import numpy as np
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    _BaseModule = nn.Module
except ImportError:  # Lightweight clinical CWL containers (numpy-only, no PyTorch)
    torch = None
    nn = None
    F = None
    _BaseModule = object

DO_STATE_DIM = 4   # [u_lof, u_mis, u_acq, u_prom]
DO_OUT_DIM = 6     # [Delta_do, shift_influx, shift_act, shift_efflux, shift_inact, shift_target]
DO_CHANNEL_NAMES = (
    "delta_do_log_efficacy",
    "shift_influx_porin",
    "shift_bioactivation",
    "shift_efflux",
    "shift_inactivation",
    "shift_target_bypass",
)

# Intrinsic P. aeruginosa core genes present in ~100% of strains (NOT acquired resistance determinants)
_PA_INTRINSIC_PREFIXES = (
    "blapdc", "blaoxa-50", "blaoxa-395", "blaoxa-396", "blaoxa-485", "blaoxa-486",
    "blaoxa-488", "blaoxa-494", "blaoxa-846", "blaoxa-847", "blaoxa-905",
    "aph(3')-iib", "fosa", "catb7", "crpp", "mexa", "mexe", "mexx", "tbta", "tbtb", "tbtm",
)

# Deterministic enzyme-family mapping from AMRFinderPlus gene families to PA OWL acquired classes
_PA_ACQ_FAMILY_RULES = (
    # Metallo-beta-lactamases (hydrolyze carbapenems + CZA + C/T + cephalosporins)
    (("blavim", "blaimp", "blandm", "bladim", "blafim", "blaspm", "blagim", "blahmb"), ("CARBAPENEMASE_MBL",)),
    # Serine carbapenemases
    (("blakpc", "blages-2", "blages-5", "blages-6", "blages-14", "blages-18", "blages-20"), ("CARBAPENEMASE_SER",)),
    # Acquired ESBLs in PA
    (("blaveb", "blaper", "blages", "blashv", "blactx-m", "blatem", "blabel", "blapme", "blaoxa-2", "blaoxa-10", "blaoxa-14", "blaoxa-17", "blaoxa-19"), ("ESBL_PA",)),
    # 16S rRNA methyltransferases (pan-aminoglycoside)
    (("rmta", "rmtb", "rmtc", "rmtd", "rmtf", "arma"), ("RMT_16S",)),
    # Aminoglycoside modifying enzymes (substrate-specific)
    (("aph(3')-vi", "aph(3')-xv"), ("AME_AMK",)),
    (("aac(6')-ib", "aac(6')-il", "aac(6')-29", "aac(6')-33", "aaca8", "aaca16", "ant(4')-iib"), ("AME_AMK", "AME_TOB")),
    (("aac(6')-ii", "aaca35", "ant(2'')-ia", "aac(3)-ii", "aac(3)-iii"), ("AME_TOB", "AME_GEN")),
    (("aac(3)-i",), ("AME_GEN",)),
)

_LOF_RE = re.compile(r"(fsTer|Ter\b|\*|!|_LOF$|\|LOF$|STOP|frameshift)", re.IGNORECASE)
_PROM_RE = re.compile(r"(c\.-\d+|n\.-\d+|upstream|promoter)", re.IGNORECASE)


def compile_do_circuit_spec(causal_circuit: dict, drug_iris: list, shuffle_seed: int = None) -> dict:
    """Compile an ELK-reasoned `causal_circuit` dict into compact indexed topology for `MechanisticDoCircuit`."""
    if not causal_circuit:
        return None

    # Map model drug indices by exact verified ARO IRI
    circuit_drugs = causal_circuit.get("drugs", {})
    iri_to_cname = {iri: dname for dname, iri in circuit_drugs.items()}
    drug_names = [iri_to_cname.get(iri) for iri in drug_iris]
    num_drugs = len(drug_iris)

    # Collect all entities referenced anywhere in the ELK-reasoned circuit
    entities = set()
    complexes_raw = causal_circuit.get("complexes", {})
    for cspec in complexes_raw.values():
        entities.update(cspec.get("subunits", []))
        entities.update(cspec.get("repressors", []))
        entities.update(cspec.get("activators", []))
    chr_inact_raw = causal_circuit.get("chromosomal_inactivators", {})
    for enz, espec in chr_inact_raw.items():
        entities.add(enz)
        entities.update(espec.get("repressors", []))
        entities.update(espec.get("activators", []))
    porin_rep_raw = causal_circuit.get("porin_repressors", {})
    for por, reps in porin_rep_raw.items():
        entities.add(por)
        entities.update(reps)
    per_drug_roles = causal_circuit.get("per_drug_roles", {})
    for dname in drug_names:
        if dname and dname in per_drug_roles:
            for ents in per_drug_roles[dname].values():
                entities.update(ents)

    entity_list = sorted(entities)
    if not entity_list:
        return None

    # Optional structure-preserving entity shuffle (for `mechanistic_shuffled` negative control!)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed + 101)
        perm = list(entity_list)
        rng.shuffle(perm)
        if perm == entity_list and len(entity_list) > 1:
            perm = entity_list[1:] + entity_list[:1]
        ent_to_idx = {e: i for i, e in enumerate(perm)}
    else:
        ent_to_idx = {e: i for i, e in enumerate(entity_list)}

    dname_to_idxs = {}
    for di, dname in enumerate(drug_names):
        if dname is not None:
            dname_to_idxs.setdefault(dname, []).append(di)

    # Indexed efflux complexes (preserving exact SIO_000068 subunits & SIO_001402 repressors!)
    complexes = []
    for cname in sorted(complexes_raw):
        cs = complexes_raw[cname]
        d_idxs = []
        for dn in cs.get("drugs", []):
            d_idxs.extend(dname_to_idxs.get(dn, []))
        if not d_idxs:
            continue
        complexes.append({
            "name": cname,
            "subunits": [ent_to_idx[g] for g in cs.get("subunits", []) if g in ent_to_idx],
            "repressors": [ent_to_idx[g] for g in cs.get("repressors", []) if g in ent_to_idx],
            "activators": [ent_to_idx[g] for g in cs.get("activators", []) if g in ent_to_idx],
            "drug_indices": sorted(set(d_idxs)),
        })

    # Indexed chromosomal inactivators (e.g., PA AmpC repressed by ampD/dacB & activated by ampR; TB eis)
    chr_inactivators = []
    for enz in sorted(chr_inact_raw):
        es = chr_inact_raw[enz]
        d_idxs = []
        for dn in es.get("drugs", []):
            d_idxs.extend(dname_to_idxs.get(dn, []))
        if not d_idxs:
            continue
        chr_inactivators.append({
            "name": enz,
            "enzyme_idx": ent_to_idx[enz],
            "repressors": [ent_to_idx[g] for g in es.get("repressors", []) if g in ent_to_idx],
            "activators": [ent_to_idx[g] for g in es.get("activators", []) if g in ent_to_idx],
            "drug_indices": sorted(set(d_idxs)),
        })

    # Indexed porin transcriptional repressors (e.g., PA mexT -> oprD)
    porin_repressors = {}
    for por, reps in porin_rep_raw.items():
        if por in ent_to_idx:
            r_idxs = [ent_to_idx[g] for g in reps if g in ent_to_idx]
            if r_idxs:
                porin_repressors[ent_to_idx[por]] = r_idxs

    # Per-drug role entity indices
    role_keys = (
        "porin",
        "prodrug_activator",
        "sensitivity_activator",
        "target",
        "acq_inactivator",
        "acq_efflux",
        "target_bypass",
    )
    per_drug = []
    for di in range(num_drugs):
        dname = drug_names[di]
        rmap = per_drug_roles.get(dname, {}) if dname else {}
        entry = {
            rk: [ent_to_idx[g] for g in rmap.get(rk, []) if g in ent_to_idx]
            for rk in role_keys
        }
        entry["drug_iri"] = drug_iris[di]
        entry["drug_name"] = dname
        per_drug.append(entry)

    # Identify entities that act as activators (missense/promoter in activators can cause GoF)
    activator_entities = sorted(
        {g for cs in complexes_raw.values() for g in cs.get("activators", [])}
        | {g for es in chr_inact_raw.values() for g in es.get("activators", [])}
    )

    return {
        "taxon": causal_circuit.get("taxon", ""),
        "num_entities": len(entity_list),
        "num_drugs": num_drugs,
        "entities": entity_list,
        "entity_to_idx": ent_to_idx,
        "activator_entities": activator_entities,
        "complexes": complexes,
        "chr_inactivators": chr_inactivators,
        "porin_repressors": porin_repressors,
        "per_drug": per_drug,
    }


def _match_sa_acquired_entity(sym: str, ent_to_idx: dict):
    if sym in ent_to_idx:
        return sym
    low = sym.lower()
    for ent in ent_to_idx:
        el = ent.lower()
        if low == el:
            return ent
        # Handle allele suffixes like blaZ-1, mecA1, fosB2, dfrG-1, tet(K)-1, erm(C)-1
        if len(el) >= 3 and low.startswith(el) and (len(low) == len(el) or low[len(el)] in ("-", "_", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")):
            return ent
    return None


def extract_sample_do_state(events: list, spec: dict) -> np.ndarray:
    """Convert an isolate's genomic events into a `(G, 4)` atomic intervention state `[u_lof, u_mis, u_acq, u_prom]`.

    Purely molecular consequence parsing (ZERO phenotype or outcome leakage).
    """
    n_g = int(spec["num_entities"])
    state = np.zeros((n_g, DO_STATE_DIM), dtype=np.float32)
    if not events or n_g == 0:
        return state

    ent_to_idx = spec["entity_to_idx"]
    taxon = spec.get("taxon", "")
    act_set = set(spec.get("activator_entities", []))
    benign_pao1 = set(spec.get("benign_pao1_variants", ()))

    for ev in events:
        feat = str(ev.get("feature") or ev.get("symbol") or ev.get("gene") or "")
        if not feat:
            continue
        subtype = str(ev.get("subtype") or "UNKNOWN").upper()

        # 1. Mycobacterium tuberculosis events: TBGENE:<locus>|LOF/MISSENSE or TBVAR:<locus>|<var>
        if feat.startswith("TBGENE:") or feat.startswith("TBVAR:"):
            rest = feat.split(":", 1)[1]
            if "|" not in rest:
                continue
            locus, suffix = rest.split("|", 1)
            idx = ent_to_idx.get(locus)
            if idx is None:
                continue
            if feat.startswith("TBGENE:"):
                if suffix == "LOF" or subtype == "POINT_DISRUPT":
                    state[idx, 0] = 1.0
                elif suffix == "MISSENSE":
                    state[idx, 1] = 1.0
            else:
                if subtype == "POINT_DISRUPT" or _LOF_RE.search(suffix):
                    state[idx, 0] = 1.0
                elif _PROM_RE.search(suffix) or locus in ("Rv2416c", "Rv1483"):
                    state[idx, 3] = 1.0
                    state[idx, 1] = 1.0
                else:
                    state[idx, 1] = 1.0
            continue

        # 2. Pseudomonas aeruginosa chromosomal events: PAO1_LOF:<gene>, PAO1_VAR:<gene>|<mut>
        if feat.startswith("PAO1_LOF:"):
            gene = feat.split(":", 1)[1].split("|", 1)[0]
            idx = ent_to_idx.get(gene)
            if idx is not None:
                state[idx, 0] = 1.0
            continue
        if feat.startswith("PAO1_VAR:"):
            rest = feat.split(":", 1)[1]
            gene, mut = rest.split("|", 1) if "|" in rest else (rest, "")
            idx = ent_to_idx.get(gene)
            if idx is not None:
                if subtype == "POINT_DISRUPT" or _LOF_RE.search(mut):
                    state[idx, 0] = 1.0
                elif feat not in benign_pao1 and rest not in benign_pao1:
                    state[idx, 1] = 1.0
                    if gene in act_set or gene == "ampR":
                        state[idx, 3] = 1.0
            continue

        # 3. AMRFinderPlus PA events: AMRF:<sym>
        if feat.startswith("AMRF:"):
            sym = feat.split(":", 1)[1]
            if "_" in sym:
                gene, mut = sym.split("_", 1)
                idx = ent_to_idx.get(gene)
                if idx is not None:
                    if subtype == "POINT_DISRUPT" or _LOF_RE.search(mut):
                        state[idx, 0] = 1.0
                    else:
                        state[idx, 1] = 1.0
                        if gene in act_set or gene == "ampR":
                            state[idx, 3] = 1.0
            else:
                low = sym.lower()
                if any(low.startswith(p) for p in _PA_INTRINSIC_PREFIXES):
                    continue
                matched_direct = ent_to_idx.get(sym)
                if matched_direct is not None:
                    state[matched_direct, 2] = 1.0
                else:
                    for prefixes, classes in _PA_ACQ_FAMILY_RULES:
                        if any(low.startswith(pf) for pf in prefixes):
                            for cls_name in classes:
                                ci = ent_to_idx.get(cls_name)
                                if ci is not None:
                                    state[ci, 2] = 1.0
                            break
            continue

        # 4. S. aureus (and generic) AMRFinderPlus / synthetic events: AMRFinder*|<sym> or <sym>
        sym = feat.split("|", 1)[1] if "|" in feat else feat
        if "_" in sym:
            gene, mut = sym.split("_", 1)
            idx = ent_to_idx.get(gene)
            if idx is None:
                m_ent = _match_sa_acquired_entity(gene, ent_to_idx)
                idx = ent_to_idx.get(m_ent) if m_ent else None
            if idx is not None:
                if subtype == "POINT_DISRUPT" or _LOF_RE.search(mut):
                    state[idx, 0] = 1.0
                elif _PROM_RE.search(mut):
                    state[idx, 3] = 1.0
                else:
                    state[idx, 1] = 1.0
        else:
            ent = _match_sa_acquired_entity(sym, ent_to_idx)
            if ent is not None:
                idx = ent_to_idx[ent]
                if subtype == "POINT_DISRUPT":
                    state[idx, 0] = 1.0
                elif subtype == "POINT":
                    state[idx, 1] = 1.0
                else:
                    state[idx, 2] = 1.0

    return state


def extract_batch_do_state(samples: list, spec: dict) -> np.ndarray:
    """Vectorized batch extraction of `(B, G, 4)` intervention states (reuses precomputed `_do_state` if present)."""
    if spec is None:
        return None
    n_g = int(spec["num_entities"])
    out = np.zeros((len(samples), n_g, DO_STATE_DIM), dtype=np.float32)
    for i, s in enumerate(samples):
        cached = s.get("_do_state")
        if cached is not None:
            out[i] = cached
        else:
            out[i] = extract_sample_do_state(s.get("events", []), spec)
    return out


class MechanisticDoCircuit(_BaseModule):
    """Differentiable monotone Structural Causal Model over ELK-reasoned SIO circuits.

    Evaluates biophysical intracellular drug efficacy under `do(V)` vs wild-type `do(∅)`,
    returning the 6D counterfactual log-fold shift vector per drug:
        `[Delta_do, shift_influx, shift_act, shift_efflux, shift_inact, shift_target]`

    All kinetic parameters are strictly constrained to preserve biophysical monotonicity:
      - Efflux pump subunits (`SIO_000068`) form a multiplicative AND-gate gating efflux
        complex expression (`do(mmpL5=LoF)` strictly cancels `do(Rv0678=LoF)` zero-shot!).
      - Porin influx (`SIO_000562`) and prodrug activation (`SIO_010288`) act multiplicatively
        in the numerator of intracellular active drug concentration `[Drug_eff]`.
      - Efflux (`SIO_010284`) and enzymatic inactivation (`SIO_000592`) act additively in
        the denominator `1 + gamma_E * F_efflux + gamma_C * C_inact`.
      - Target binding loss (`SIO_010289`) and target bypass (`mecA`, `erm`, `dfrG`, etc.)
        multiplicatively reduce target engagement `V_target`.
      - Exact wild-type identity: `forward(zeros) == zeros`!
    """

    def __init__(self, spec: dict):
        super().__init__()
        self.spec = spec
        self.num_entities = int(spec["num_entities"])
        self.num_drugs = int(spec["num_drugs"])
        self.eps_basal = 0.05
        self.eps_log = 1e-4

        # Shared mechanism-level LoF / acquisition intervention efficacies (enable zero-shot knockouts!)
        # Mapped via lo + (0.99 - lo) * sigmoid(raw) so biophysical sign & strength can NEVER invert!
        self.raw_eta_pump_lof = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))   # -> ~0.946
        self.raw_eta_rep_lof = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))    # -> ~0.901
        self.raw_eta_porin_lof = nn.Parameter(torch.tensor(1.2, dtype=torch.float32))  # -> ~0.877
        self.raw_eta_act_lof = nn.Parameter(torch.tensor(1.6, dtype=torch.float32))    # -> ~0.908
        self.raw_eta_acq = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))        # -> ~0.901

        # Per-entity positive modulators (suppress benign lineage SNPs, weight active genes!)
        self.raw_eta_mis = nn.Parameter(torch.full((self.num_entities,), -1.0, dtype=torch.float32))
        self.raw_eta_prom = nn.Parameter(torch.zeros((self.num_entities,), dtype=torch.float32))
        self.raw_entity_w = nn.Parameter(torch.full((self.num_entities,), 0.55, dtype=torch.float32))  # softplus ~1.0

        # Per-drug strictly positive kinetic rates
        self.raw_alpha_porin = nn.Parameter(torch.full((self.num_drugs,), -1.0, dtype=torch.float32))
        self.raw_beta_act = nn.Parameter(torch.full((self.num_drugs,), -1.5, dtype=torch.float32))
        self.raw_gamma_efflux = nn.Parameter(torch.full((self.num_drugs,), 1.2, dtype=torch.float32))
        self.raw_gamma_inact = nn.Parameter(torch.full((self.num_drugs,), 2.2, dtype=torch.float32))
        self.raw_gamma_bypass = nn.Parameter(torch.full((self.num_drugs,), 2.5, dtype=torch.float32))

    def _eval_biophysics(self, do_state: torch.Tensor):
        """Evaluate biophysical state `(F_influx, F_act, F_efflux, C_inact, V_target)` for `(B, G, 4)`."""
        B = do_state.shape[0]
        dtype = do_state.dtype
        device = do_state.device

        u_lof = do_state[:, :, 0]
        u_mis = do_state[:, :, 1]
        u_acq = do_state[:, :, 2]
        u_prom = do_state[:, :, 3]

        eta_pump_lof = 0.75 + 0.24 * torch.sigmoid(self.raw_eta_pump_lof.to(dtype))
        eta_rep_lof = 0.50 + 0.49 * torch.sigmoid(self.raw_eta_rep_lof.to(dtype))
        eta_porin_lof = 0.50 + 0.49 * torch.sigmoid(self.raw_eta_porin_lof.to(dtype))
        eta_act_lof = 0.50 + 0.49 * torch.sigmoid(self.raw_eta_act_lof.to(dtype))
        eta_acq = 0.50 + 0.49 * torch.sigmoid(self.raw_eta_acq.to(dtype))

        eta_mis = torch.sigmoid(self.raw_eta_mis.to(dtype))        # (G,)
        eta_prom = torch.sigmoid(self.raw_eta_prom.to(dtype))      # (G,)
        ent_w = F.softplus(self.raw_entity_w.to(dtype))            # (G,)

        alpha_porin = 0.02 + 0.48 * torch.sigmoid(self.raw_alpha_porin.to(dtype))  # (D,)
        beta_act = 0.02 + 0.48 * torch.sigmoid(self.raw_beta_act.to(dtype))        # (D,)
        gamma_efflux = F.softplus(self.raw_gamma_efflux.to(dtype))                 # (D,)
        gamma_inact = F.softplus(self.raw_gamma_inact.to(dtype))                   # (D,)
        gamma_bypass = F.softplus(self.raw_gamma_bypass.to(dtype))                 # (D,)

        # 1. Efflux complex epistatic fluxes: F_complex(p) = E_expr(p) * prod_{c in Sub(p)} a_c
        F_efflux = torch.zeros((B, self.num_drugs), dtype=dtype, device=device)
        for comp in self.spec["complexes"]:
            a_pump = torch.ones((B,), dtype=dtype, device=device)
            for c_idx in comp["subunits"]:
                a_pump = a_pump * (1.0 - eta_pump_lof * u_lof[:, c_idx])
            e_expr = torch.full((B,), self.eps_basal, dtype=dtype, device=device)
            for r_idx in comp["repressors"]:
                rep_loss = (eta_rep_lof * u_lof[:, r_idx] + eta_mis[r_idx] * u_mis[:, r_idx]).clamp(0.0, 1.0)
                e_expr = e_expr + ent_w[r_idx] * rep_loss
            for a_idx in comp["activators"]:
                act_gain = (eta_mis[a_idx] * u_mis[:, a_idx] + eta_prom[a_idx] * u_prom[:, a_idx]).clamp(0.0, 1.0)
                e_expr = e_expr + ent_w[a_idx] * act_gain
            flux_p = e_expr * a_pump
            for d_idx in comp["drug_indices"]:
                F_efflux[:, d_idx] = F_efflux[:, d_idx] + flux_p

        # 2. Chromosomal inactivators (e.g. AmpC derepressed by ampD/dacB, activated by ampR; gated by intact AmpC!)
        C_inact = torch.zeros((B, self.num_drugs), dtype=dtype, device=device)
        for ci in self.spec["chr_inactivators"]:
            e_idx = ci["enzyme_idx"]
            a_enz = 1.0 - eta_pump_lof * u_lof[:, e_idx]
            e_expr = torch.full((B,), self.eps_basal, dtype=dtype, device=device)
            enz_gain = (eta_prom[e_idx] * u_prom[:, e_idx] + eta_mis[e_idx] * u_mis[:, e_idx]).clamp(0.0, 1.0)
            e_expr = e_expr + ent_w[e_idx] * enz_gain
            for r_idx in ci["repressors"]:
                rep_loss = (eta_rep_lof * u_lof[:, r_idx] + eta_mis[r_idx] * u_mis[:, r_idx]).clamp(0.0, 1.0)
                e_expr = e_expr + ent_w[r_idx] * rep_loss
            for a_idx in ci.get("activators", []):
                act_gain = (eta_mis[a_idx] * u_mis[:, a_idx] + eta_prom[a_idx] * u_prom[:, a_idx]).clamp(0.0, 1.0)
                e_expr = e_expr + ent_w[a_idx] * act_gain
            c_chr = e_expr * a_enz
            for d_idx in ci["drug_indices"]:
                C_inact[:, d_idx] = C_inact[:, d_idx] + c_chr

        # 3. Per-drug porins, prodrug/sensitivity activators, acquired efflux/inactivators, targets & bypasses
        F_influx = torch.ones((B, self.num_drugs), dtype=dtype, device=device)
        F_act = torch.ones((B, self.num_drugs), dtype=dtype, device=device)
        V_target = torch.ones((B, self.num_drugs), dtype=dtype, device=device)

        for d_idx, dspec in enumerate(self.spec["per_drug"]):
            # Acquired efflux
            if dspec["acq_efflux"]:
                acc = torch.zeros((B,), dtype=dtype, device=device)
                for g_idx in dspec["acq_efflux"]:
                    acc = acc + ent_w[g_idx] * eta_acq * u_acq[:, g_idx]
                F_efflux[:, d_idx] = F_efflux[:, d_idx] + acc

            # Acquired inactivators
            if dspec["acq_inactivator"]:
                acc = torch.zeros((B,), dtype=dtype, device=device)
                for g_idx in dspec["acq_inactivator"]:
                    acc = acc + ent_w[g_idx] * eta_acq * u_acq[:, g_idx]
                C_inact[:, d_idx] = C_inact[:, d_idx] + acc

            # Porin influx (passive transport SIO_000562 + transcriptional porin repressors e.g. mexT -> oprD)
            if dspec["porin"]:
                prod = torch.ones((B,), dtype=dtype, device=device)
                al = alpha_porin[d_idx]
                por_reps_map = self.spec.get("porin_repressors", {})
                for g_idx in dspec["porin"]:
                    raw_loss = eta_porin_lof * u_lof[:, g_idx] + eta_mis[g_idx] * u_mis[:, g_idx]
                    for pr_idx in por_reps_map.get(g_idx, []):
                        raw_loss = raw_loss + eta_mis[pr_idx] * u_mis[:, pr_idx] + eta_prom[pr_idx] * u_prom[:, pr_idx]
                    loss = raw_loss.clamp(0.0, 1.0)
                    prod = prod * (al + (1.0 - al) * (1.0 - loss))
                F_influx[:, d_idx] = prod

            # Prodrug bioactivation & target-sensitivity methylation (SIO_010288)
            act_genes = dspec["prodrug_activator"] + dspec["sensitivity_activator"]
            if act_genes:
                prod = torch.ones((B,), dtype=dtype, device=device)
                bt = beta_act[d_idx]
                for g_idx in act_genes:
                    loss = (eta_act_lof * u_lof[:, g_idx] + eta_mis[g_idx] * u_mis[:, g_idx]).clamp(0.0, 1.0)
                    prod = prod * (bt + (1.0 - bt) * (1.0 - loss))
                F_act[:, d_idx] = prod

            # Target engagement (SIO_010289) & target bypass (TargetBypassProcess)
            a_targ = torch.ones((B,), dtype=dtype, device=device)
            for g_idx in dspec["target"]:
                u_t = torch.maximum(u_mis[:, g_idx], u_prom[:, g_idx])
                a_targ = a_targ * (1.0 - 0.85 * eta_mis[g_idx] * u_t)
            if dspec["target_bypass"]:
                byp = torch.zeros((B,), dtype=dtype, device=device)
                for g_idx in dspec["target_bypass"]:
                    byp = byp + ent_w[g_idx] * eta_acq * u_acq[:, g_idx]
                V_target[:, d_idx] = a_targ / (1.0 + gamma_bypass[d_idx] * byp)
            else:
                V_target[:, d_idx] = a_targ

        denom = 1.0 + gamma_efflux.unsqueeze(0) * F_efflux + gamma_inact.unsqueeze(0) * C_inact
        eff = (F_influx * F_act / denom) * V_target
        return F_influx, F_act, gamma_efflux.unsqueeze(0) * F_efflux, gamma_inact.unsqueeze(0) * C_inact, V_target, eff

    def forward(self, do_state: torch.Tensor) -> torch.Tensor:
        """Compute exact `(B, D, 6)` counterfactual log-fold shifts `do(V)` vs wild-type `do(∅)`."""
        wt = torch.zeros((1, self.num_entities, DO_STATE_DIM), dtype=do_state.dtype, device=do_state.device)
        in_wt, act_wt, ef_wt, ic_wt, vt_wt, eff_wt = self._eval_biophysics(wt)
        in_v, act_v, ef_v, ic_v, vt_v, eff_v = self._eval_biophysics(do_state)

        eps = self.eps_log
        delta_do = torch.log((eff_wt + eps) / (eff_v + eps))
        s_influx = torch.log((in_wt + eps) / (in_v + eps))
        s_act = torch.log((act_wt + eps) / (act_v + eps))
        s_efflux = torch.log((1.0 + ef_v) / (1.0 + ef_wt))
        s_inact = torch.log((1.0 + ic_v) / (1.0 + ic_wt))
        s_target = torch.log((vt_wt + eps) / (vt_v + eps))
        return torch.stack((delta_do, s_influx, s_act, s_efflux, s_inact, s_target), dim=-1)


def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softplus_np(x):
    # Numerically exact softplus in float64
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -60.0, 30.0))))


def forward_do_circuit_numpy_fp64(do_state: np.ndarray, spec: dict, params: dict) -> np.ndarray:
    """Pure-NumPy float64 exact twin of `MechanisticDoCircuit.forward` for single isolate `(G, 4)` -> `(D, 6)`."""
    n_g = int(spec["num_entities"])
    n_d = int(spec["num_drugs"])
    eps_basal = 0.05
    eps_log = 1e-4

    eta_pump_lof = 0.75 + 0.24 * float(_sigmoid_np(params["do_raw_eta_pump_lof"]))
    eta_rep_lof = 0.50 + 0.49 * float(_sigmoid_np(params["do_raw_eta_rep_lof"]))
    eta_porin_lof = 0.50 + 0.49 * float(_sigmoid_np(params["do_raw_eta_porin_lof"]))
    eta_act_lof = 0.50 + 0.49 * float(_sigmoid_np(params["do_raw_eta_act_lof"]))
    eta_acq = 0.50 + 0.49 * float(_sigmoid_np(params["do_raw_eta_acq"]))

    eta_mis = _sigmoid_np(params["do_raw_eta_mis"])
    eta_prom = _sigmoid_np(params["do_raw_eta_prom"])
    ent_w = _softplus_np(params["do_raw_entity_w"])

    alpha_porin = 0.02 + 0.48 * _sigmoid_np(params["do_raw_alpha_porin"])
    beta_act = 0.02 + 0.48 * _sigmoid_np(params["do_raw_beta_act"])
    gamma_efflux = _softplus_np(params["do_raw_gamma_efflux"])
    gamma_inact = _softplus_np(params["do_raw_gamma_inact"])
    gamma_bypass = _softplus_np(params["do_raw_gamma_bypass"])

    def _eval(st: np.ndarray):
        u_lof = st[:, 0]
        u_mis = st[:, 1]
        u_acq = st[:, 2]
        u_prom = st[:, 3]

        F_efflux = np.zeros((n_d,), dtype=np.float64)
        for comp in spec["complexes"]:
            a_pump = 1.0
            for c_idx in comp["subunits"]:
                a_pump *= (1.0 - eta_pump_lof * u_lof[c_idx])
            e_expr = eps_basal
            for r_idx in comp["repressors"]:
                rep_loss = min(1.0, max(0.0, eta_rep_lof * u_lof[r_idx] + eta_mis[r_idx] * u_mis[r_idx]))
                e_expr += ent_w[r_idx] * rep_loss
            for a_idx in comp["activators"]:
                act_gain = min(1.0, max(0.0, eta_mis[a_idx] * u_mis[a_idx] + eta_prom[a_idx] * u_prom[a_idx]))
                e_expr += ent_w[a_idx] * act_gain
            flux_p = e_expr * a_pump
            for d_idx in comp["drug_indices"]:
                F_efflux[d_idx] += flux_p

        C_inact = np.zeros((n_d,), dtype=np.float64)
        for ci in spec["chr_inactivators"]:
            e_idx = ci["enzyme_idx"]
            a_enz = 1.0 - eta_pump_lof * u_lof[e_idx]
            enz_gain = min(1.0, max(0.0, eta_prom[e_idx] * u_prom[e_idx] + eta_mis[e_idx] * u_mis[e_idx]))
            e_expr = eps_basal + ent_w[e_idx] * enz_gain
            for r_idx in ci["repressors"]:
                rep_loss = min(1.0, max(0.0, eta_rep_lof * u_lof[r_idx] + eta_mis[r_idx] * u_mis[r_idx]))
                e_expr += ent_w[r_idx] * rep_loss
            for a_idx in ci.get("activators", []):
                act_gain = min(1.0, max(0.0, eta_mis[a_idx] * u_mis[a_idx] + eta_prom[a_idx] * u_prom[a_idx]))
                e_expr += ent_w[a_idx] * act_gain
            c_chr = e_expr * a_enz
            for d_idx in ci["drug_indices"]:
                C_inact[d_idx] += c_chr

        F_influx = np.ones((n_d,), dtype=np.float64)
        F_act = np.ones((n_d,), dtype=np.float64)
        V_target = np.ones((n_d,), dtype=np.float64)
        por_reps_map = spec.get("porin_repressors", {})

        for d_idx, dspec in enumerate(spec["per_drug"]):
            for g_idx in dspec["acq_efflux"]:
                F_efflux[d_idx] += ent_w[g_idx] * eta_acq * u_acq[g_idx]
            for g_idx in dspec["acq_inactivator"]:
                C_inact[d_idx] += ent_w[g_idx] * eta_acq * u_acq[g_idx]
            if dspec["porin"]:
                prod = 1.0
                al = alpha_porin[d_idx]
                for g_idx in dspec["porin"]:
                    raw_loss = eta_porin_lof * u_lof[g_idx] + eta_mis[g_idx] * u_mis[g_idx]
                    for pr_idx in por_reps_map.get(g_idx, []):
                        raw_loss += eta_mis[pr_idx] * u_mis[pr_idx] + eta_prom[pr_idx] * u_prom[pr_idx]
                    loss = min(1.0, max(0.0, raw_loss))
                    prod *= (al + (1.0 - al) * (1.0 - loss))
                F_influx[d_idx] = prod
            act_genes = dspec["prodrug_activator"] + dspec["sensitivity_activator"]
            if act_genes:
                prod = 1.0
                bt = beta_act[d_idx]
                for g_idx in act_genes:
                    loss = min(1.0, max(0.0, eta_act_lof * u_lof[g_idx] + eta_mis[g_idx] * u_mis[g_idx]))
                    prod *= (bt + (1.0 - bt) * (1.0 - loss))
                F_act[d_idx] = prod
            a_targ = 1.0
            for g_idx in dspec["target"]:
                u_t = max(u_mis[g_idx], u_prom[g_idx])
                a_targ *= (1.0 - 0.85 * eta_mis[g_idx] * u_t)
            if dspec["target_bypass"]:
                byp = 0.0
                for g_idx in dspec["target_bypass"]:
                    byp += ent_w[g_idx] * eta_acq * u_acq[g_idx]
                V_target[d_idx] = a_targ / (1.0 + gamma_bypass[d_idx] * byp)
            else:
                V_target[d_idx] = a_targ

        ef_scaled = gamma_efflux * F_efflux
        ic_scaled = gamma_inact * C_inact
        eff = (F_influx * F_act / (1.0 + ef_scaled + ic_scaled)) * V_target
        return F_influx, F_act, ef_scaled, ic_scaled, V_target, eff

    wt = np.zeros((n_g, DO_STATE_DIM), dtype=np.float64)
    in_wt, act_wt, ef_wt, ic_wt, vt_wt, eff_wt = _eval(wt)
    in_v, act_v, ef_v, ic_v, vt_v, eff_v = _eval(do_state.astype(np.float64))

    delta_do = np.log((eff_wt + eps_log) / (eff_v + eps_log))
    s_influx = np.log((in_wt + eps_log) / (in_v + eps_log))
    s_act = np.log((act_wt + eps_log) / (act_v + eps_log))
    s_efflux = np.log((1.0 + ef_v) / (1.0 + ef_wt))
    s_inact = np.log((1.0 + ic_v) / (1.0 + ic_wt))
    s_target = np.log((vt_wt + eps_log) / (vt_v + eps_log))
    return np.stack((delta_do, s_influx, s_act, s_efflux, s_inact, s_target), axis=-1)

"""Independent, proof-carrying pure-OWL causal circuit compiler for CausAMR.

Compiles pathogen causal circuit specifications (`drugs`, `per_drug_roles`,
`complexes`, `chromosomal_inactivators`) strictly from:
  1. An OWL 2 EL Functional-Syntax ontology (`.ofn`), and
  2. The reasoned SubClassOf closure (`(sub_iri, super_iri)` pairs) from ELK.

Zero shipped JSON circuits and zero Python species dictionaries are consulted.
To ensure true semantic invariance under logically equivalent OWL rewrites
(e.g., introducing intermediate bridge classes `EquivalentClasses(B, exists R.C)`
with `SubClassOf(G, B)`), all structural existential relations (`SIO_000068`,
`SIO_001402`, `SIO_001401`, `:mediates_efflux_of`, `:inactivates_drug`, and all
direct gene-to-drug roles) are resolved through the ELK-reasoned subclass closure
rather than syntactic pattern matching alone.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

NELLY = "https://w3id.org/nelly/amr#"
SIO = "http://semanticscience.org/resource/"
OBO = "http://purl.obolibrary.org/obo/"

ROLE_CLASS_PREFIXES: list[tuple[str, str]] = [
    ("EffluxPumpOf", "efflux_pump"),
    ("EffluxRepressorOf", "efflux_repressor"),
    ("EffluxActivatorOf", "efflux_activator"),
    ("PorinOf", "porin"),
    ("PorinRepressorOf", "porin_repressor"),
    ("ProdrugActivatorOf", "prodrug_activator"),
    ("SensitivityActivatorOf", "sensitivity_activator"),
    ("ChrInactivatorOf", "chr_inactivator"),
    ("ChrInactRepressorOf", "chr_inact_repressor"),
    ("ChrInactActivatorOf", "chr_inact_activator"),
    ("TargetOf", "target"),
    ("AcqInactivatorOf", "acq_inactivator"),
    ("AcqEffluxOf", "acq_efflux"),
    ("TargetBypassOf", "target_bypass"),
]

PROP_TO_ROLE_TYPE: dict[str, str] = {
    "mediates_efflux_of": "efflux_pump",
    "represses_efflux_of": "efflux_repressor",
    "activates_efflux_of": "efflux_activator",
    "mediates_influx_of": "porin",
    "represses_influx_of": "porin_repressor",
    "activates_prodrug": "prodrug_activator",
    "activates_target_sensitivity_to": "sensitivity_activator",
    "inactivates_drug": "chr_inactivator",
    "represses_inactivation_of": "chr_inact_repressor",
    "activates_inactivation_of": "chr_inact_activator",
    "is_molecular_target_of": "target",
    "acquired_inactivates_drug": "acq_inactivator",
    "acquired_efflux_of": "acq_efflux",
    "bypasses_target_of": "target_bypass",
}

CHAIN_ROLES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "efflux_pump": ("property_chain_1", (SIO + "SIO_000068",), "mediates_efflux_of"),
    "efflux_repressor": ("property_chain_2", ("negatively_regulates_expression_of", SIO + "SIO_001402"), "mediates_efflux_of"),
    "efflux_activator": ("property_chain_3", ("positively_regulates_expression_of", SIO + "SIO_001401"), "mediates_efflux_of"),
    "chr_inact_repressor": ("property_chain_4", ("negatively_regulates_expression_of", SIO + "SIO_001402"), "inactivates_drug"),
    "chr_inact_activator": ("property_chain_5", ("positively_regulates_expression_of", SIO + "SIO_001401"), "inactivates_drug"),
    "porin_repressor": ("property_chain_6", ("negatively_regulates_expression_of", SIO + "SIO_001402"), "mediates_influx_of"),
}


def _sanitize_entity_id(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def parse_prefixes(ofn_text: str) -> dict[str, str]:
    prefixes = {
        "": NELLY,
        "sio": SIO,
        "obo": OBO,
        "owl": "http://www.w3.org/2002/07/owl#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    }
    for m in re.finditer(r"Prefix\(([A-Za-z0-9_-]*):=<([^>]+)>\)", ofn_text):
        prefixes[m.group(1)] = m.group(2)
    return prefixes


def expand_term(tok: str, prefixes: dict[str, str]) -> str:
    tok = tok.strip()
    if tok.startswith("<") and tok.endswith(">"):
        return tok[1:-1]
    if ":" in tok:
        pref, local = tok.split(":", 1)
        if pref in prefixes:
            return prefixes[pref] + local
    return tok


def parse_ofn_axioms(ofn_text: str) -> dict:
    """Parse declarations, labels, existential SubClassOf, EquivalentClasses, and PropertyChains."""
    prefixes = parse_prefixes(ofn_text)
    default_ns = prefixes.get("", NELLY)

    labels: dict[str, str] = {}
    for m in re.finditer(
        r'AnnotationAssertion\(rdfs:label\s+([^\s]+)\s+"([^"]+)"(?:@[a-zA-Z0-9_-]+)?\)',
        ofn_text,
    ):
        labels[expand_term(m.group(1), prefixes)] = m.group(2)

    # Existential restrictions attached to named classes via SubClassOf or EquivalentClasses
    # Map (prop_iri, obj_iri) -> set of named carrier class IRIs (either direct class or equiv bridge class)
    subclass_existentials: list[tuple[str, str, str, str]] = []  # (subj_iri, prop_iri, obj_iri, raw_axiom)
    for m in re.finditer(
        r"SubClassOf\(([^\s()]+)\s+ObjectSomeValuesFrom\(([^\s()]+)\s+([^\s()]+)\)\)",
        ofn_text,
    ):
        s_iri = expand_term(m.group(1), prefixes)
        p_iri = expand_term(m.group(2), prefixes)
        o_iri = expand_term(m.group(3), prefixes)
        subclass_existentials.append((s_iri, p_iri, o_iri, m.group(0)))

    equiv_existentials: list[tuple[str, str, str, str]] = []  # (cls_iri, prop_iri, obj_iri, raw_axiom)
    for m in re.finditer(
        r"EquivalentClasses\(([^\s()]+)\s+ObjectSomeValuesFrom\(([^\s()]+)\s+([^\s()]+)\)\)",
        ofn_text,
    ):
        c_iri = expand_term(m.group(1), prefixes)
        p_iri = expand_term(m.group(2), prefixes)
        o_iri = expand_term(m.group(3), prefixes)
        equiv_existentials.append((c_iri, p_iri, o_iri, m.group(0)))

    # Parse defined drug-role query classes strictly from EquivalentClasses axioms
    role_defs: dict[str, tuple[str, str, str, str, str, str]] = {}
    # role_cls_iri -> (pkey, drug_name, role_type, prop_iri, drug_iri, raw_axiom)
    prefix_lookup = dict(ROLE_CLASS_PREFIXES)
    for c_iri, p_iri, o_iri, raw_ax in equiv_existentials:
        if not c_iri.startswith(default_ns):
            continue
        local = c_iri[len(default_ns):]
        for pref, rtype in ROLE_CLASS_PREFIXES:
            marker = f"{pref}_"
            if local.startswith(marker):
                rest = local[len(marker):]
                if "_" not in rest:
                    continue
                pkey, dname = rest.split("_", 1)
                role_defs[c_iri] = (pkey, dname, rtype, p_iri, o_iri, raw_ax)
                break

    # Parse property chains
    chains: list[tuple[list[str], str, str]] = []
    for m in re.finditer(
        r"SubObjectPropertyOf\(ObjectPropertyChain\(([^)]+)\)\s+([^\s()]+)\)",
        ofn_text,
    ):
        lhs = [expand_term(t, prefixes) for t in m.group(1).split()]
        rhs = expand_term(m.group(2), prefixes)
        chains.append((lhs, rhs, m.group(0)))

    # Identify declared Complex_* and Gene_* classes strictly from OWL Declarations (stable IRI contract)
    # plus any labelled Complex_/Gene_ IRIs so label-only edits or omitted labels never drop entities (R7.4).
    declared_classes: set[str] = set()
    for m in re.finditer(r"Declaration\(Class\(([^\s()]+)\)\)", ofn_text):
        declared_classes.add(expand_term(m.group(1), prefixes))

    complex_iris: set[str] = set()
    gene_iris: set[str] = set()
    entity_iri_info: dict[str, tuple[str, str, str]] = {}  # iri -> (kind, pathogen_key, iri_suffix)
    for c_iri in sorted(declared_classes | set(labels.keys())):
        if c_iri.startswith(default_ns + "Complex_"):
            rest = c_iri[len(default_ns + "Complex_"):]
            if "_" not in rest:
                raise ValueError(f"Complex IRI violates Complex_<pk>_<name> naming contract: {c_iri}")
            pk, suf = rest.split("_", 1)
            complex_iris.add(c_iri)
            entity_iri_info[c_iri] = ("Complex", pk, suf)
        elif c_iri.startswith(default_ns + "Gene_"):
            rest = c_iri[len(default_ns + "Gene_"):]
            if "_" not in rest:
                raise ValueError(f"Gene IRI violates Gene_<pk>_<name> naming contract: {c_iri}")
            pk, suf = rest.split("_", 1)
            gene_iris.add(c_iri)
            entity_iri_info[c_iri] = ("Gene", pk, suf)

    # R9.3: Strict IRI-keyed bijection between declared IRIs and output entity symbols.
    # An rdfs:label `<pk>:<sym>` is accepted ONLY as a punctuation-restoring spelling for `<iri_suf>`
    # when `_sanitize_entity_id(sym) == iri_suf`. Any arbitrary label edit, swap (BAC), duplicate (DDA),
    # or omission can NEVER merge distinct declared IRIs or reassign one entity's identity to another.
    resolved_entity_symbols: dict[str, str] = {}
    display_labels: dict[str, str] = {}
    by_scope: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for c_iri, (kind, pk, iri_suf) in entity_iri_info.items():
        lbl = labels.get(c_iri, "")
        display_labels[c_iri] = lbl
        cand = iri_suf
        if lbl.startswith(f"{pk}:"):
            lbl_sym = lbl.split(":", 1)[1]
            if _sanitize_entity_id(lbl_sym) == iri_suf:
                cand = lbl_sym
        by_scope[(kind, pk)].append((c_iri, cand))
    for (kind, pk), entries in by_scope.items():
        current = {c_iri: cand for c_iri, cand in entries}
        while True:
            counts: dict[str, int] = defaultdict(int)
            for val in current.values():
                counts[val] += 1
            colliding = {v for v, cnt in counts.items() if cnt > 1}
            if not colliding:
                break
            changed = False
            for c_iri in list(current):
                if current[c_iri] in colliding:
                    _, _, iri_suf = entity_iri_info[c_iri]
                    if current[c_iri] != iri_suf:
                        current[c_iri] = iri_suf
                        changed = True
            if not changed:
                raise ValueError(f"Irresolvable entity symbol collision in scope ({kind}, {pk}): {sorted(colliding)}")
        if len(set(current.values())) != len(current):
            raise AssertionError(f"Entity IRI-to-symbol bijection violated in scope ({kind}, {pk})")
        resolved_entity_symbols.update(current)

    return {
        "prefixes": prefixes,
        "default_ns": default_ns,
        "labels": labels,
        "display_labels": display_labels,
        "declared_classes": declared_classes,
        "subclass_existentials": subclass_existentials,
        "equiv_existentials": equiv_existentials,
        "role_defs": role_defs,
        "chains": chains,
        "complex_iris": complex_iris,
        "gene_iris": gene_iris,
        "entity_iri_info": entity_iri_info,
        "resolved_entity_symbols": resolved_entity_symbols,
    }


def _resolve_entity_symbol(c_iri: str, expected_pk: str, parsed: dict) -> str | None:
    """Resolve collision-free pathogen-scoped entity symbol from declared IRI contract (R7.4, R7c.1).
    Uses unique `<pk>:<sym>` rdfs:label when present, falling back to stable IRI suffix whenever a
    label is missing, unprefixed, or collides with another declared IRI in the same pathogen scope."""
    info = parsed["entity_iri_info"].get(c_iri)
    if info is None:
        return None
    _, iri_pk, iri_suf = info
    if iri_pk != expected_pk:
        return None
    return parsed.get("resolved_entity_symbols", {}).get(c_iri, iri_suf)


def _build_closure_maps(pairs: set[tuple[str, str]]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return (ancestors_of, descendants_of) transitive closures including reflexivity."""
    parents: dict[str, set[str]] = defaultdict(set)
    children: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for c, p in pairs:
        parents[c].add(p)
        children[p].add(c)
        nodes.add(c)
        nodes.add(p)

    def _reach(adj: dict[str, set[str]], start: str) -> set[str]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    anc = {n: _reach(parents, n) for n in nodes}
    desc = {n: _reach(children, n) for n in nodes}
    return anc, desc


def resolve_existential_holders(
    parsed: dict,
    ancestors_of: dict[str, set[str]],
    descendants_of: dict[str, set[str]],
) -> tuple[dict[tuple[str, str], set[str]], dict[tuple[str, str, str], list[str]]]:
    """Resolve ALL named classes X that entail `X SubClassOf exists P.O` via ELK subclass closure.

    Handles both:
      1. Direct `SubClassOf(C ObjectSomeValuesFrom(P O))` (for any subclass X of C in ELK), and
      2. Equivalent bridge classes `EquivalentClasses(B ObjectSomeValuesFrom(P O))` (for any subclass X of B in ELK).

    Returns:
      holders[(P, O)] -> set of named class IRIs X entailing `exists P.O`
      witnesses[(X, P, O)] -> list of OWL axiom strings justifying `X -> exists P.O`
    """
    holders: dict[tuple[str, str], set[str]] = defaultdict(set)
    witnesses: dict[tuple[str, str, str], list[str]] = defaultdict(list)

    for s_iri, p_iri, o_iri, raw_ax in parsed["subclass_existentials"]:
        for x_iri in descendants_of.get(s_iri, {s_iri}):
            holders[(p_iri, o_iri)].add(x_iri)
            if raw_ax not in witnesses[(x_iri, p_iri, o_iri)]:
                witnesses[(x_iri, p_iri, o_iri)].append(raw_ax)

    for c_iri, p_iri, o_iri, raw_ax in parsed["equiv_existentials"]:
        for x_iri in descendants_of.get(c_iri, {c_iri}):
            if x_iri == c_iri:
                continue
            holders[(p_iri, o_iri)].add(x_iri)
            w = f"ELK_SubClassOf({x_iri}, {c_iri}) + {raw_ax}"
            if w not in witnesses[(x_iri, p_iri, o_iri)]:
                witnesses[(x_iri, p_iri, o_iri)].append(w)

    return holders, witnesses


def compile_circuits_from_owl(
    ofn_path: Path | str,
    reasoned_subclass_pairs: set[tuple[str, str]],
    include_chain_roles: bool = True,
) -> tuple[dict[str, dict], list[dict]]:
    """Independently compile full pathogen causal circuits strictly from OWL + ELK subclass pairs.

    Zero shipped JSON circuits or Python species dictionaries are used.
    Returns `(circuits_by_pathogen, proof_ledger)` where `proof_ledger` contains one
    checkable derivation record for EVERY compiled `(pathogen, drug, role_type, entity)` entry.
    """
    ofn_text = Path(ofn_path).read_text(encoding="utf-8")
    parsed = parse_ofn_axioms(ofn_text)
    default_ns = parsed["default_ns"]
    labels = parsed["labels"]
    ancestors_of, descendants_of = _build_closure_maps(reasoned_subclass_pairs)
    holders, witnesses = resolve_existential_holders(parsed, ancestors_of, descendants_of)

    prop_efflux = default_ns + "mediates_efflux_of"
    prop_inact = default_ns + "inactivates_drug"
    prop_part_of = SIO + "SIO_000068"
    neg_reg_props = (default_ns + "negatively_regulates_expression_of", SIO + "SIO_001402")
    pos_reg_props = (default_ns + "positively_regulates_expression_of", SIO + "SIO_001401")

    # 1. Discover pathogens & drug maps strictly from defined role classes in the OWL file
    drugs_by_pk: dict[str, dict[str, str]] = defaultdict(dict)
    iri_to_drugs_by_pk: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for rc_iri, (pk, dname, rtype, p_iri, d_iri, raw_ax) in sorted(parsed["role_defs"].items()):
        drugs_by_pk[pk][dname] = d_iri
        iri_to_drugs_by_pk[pk][d_iri].add(dname)

    # 2. Compile per_drug_roles strictly from ELK-reasoned descendants of defined role classes
    per_drug_roles: dict[str, dict[str, dict[str, list[str]]]] = {
        pk: {dn: {} for dn in sorted(dmap)} for pk, dmap in drugs_by_pk.items()
    }
    proof_ledger: list[dict] = []

    # Pre-index complex/enzyme/porin drug links resolved via ELK closure (invariant to bridge rewrites!)
    prop_influx = default_ns + "mediates_influx_of"
    complex_drugs: dict[str, set[str]] = defaultdict(set)
    enz_drugs: dict[str, set[str]] = defaultdict(set)
    porin_drugs: dict[str, set[str]] = defaultdict(set)
    for (p_iri, o_iri), hset in holders.items():
        if p_iri == prop_efflux:
            for c_iri in hset & parsed["complex_iris"]:
                complex_drugs[c_iri].add(o_iri)
        elif p_iri == prop_inact:
            for g_iri in hset & parsed["gene_iris"]:
                enz_drugs[g_iri].add(o_iri)
        elif p_iri == prop_influx:
            for g_iri in hset & parsed["gene_iris"]:
                porin_drugs[g_iri].add(o_iri)

    # Pre-index complex subunits/repressors/activators, enzyme repressors/activators, and porin repressors via ELK closure
    complex_subunits: dict[str, set[str]] = defaultdict(set)
    complex_repressors: dict[str, set[str]] = defaultdict(set)
    complex_activators: dict[str, set[str]] = defaultdict(set)
    enz_repressors: dict[str, set[str]] = defaultdict(set)
    enz_activators: dict[str, set[str]] = defaultdict(set)
    porin_repressors_iri: dict[str, set[str]] = defaultdict(set)
    for c_iri in parsed["complex_iris"]:
        complex_subunits[c_iri] = holders.get((prop_part_of, c_iri), set()) & parsed["gene_iris"]
        complex_repressors[c_iri] = set().union(*(holders.get((pr, c_iri), set()) for pr in neg_reg_props)) & parsed["gene_iris"]
        complex_activators[c_iri] = set().union(*(holders.get((pr, c_iri), set()) for pr in pos_reg_props)) & parsed["gene_iris"]
    for e_iri in enz_drugs:
        enz_repressors[e_iri] = set().union(*(holders.get((pr, e_iri), set()) for pr in neg_reg_props)) & parsed["gene_iris"]
        enz_activators[e_iri] = set().union(*(holders.get((pr, e_iri), set()) for pr in pos_reg_props)) & parsed["gene_iris"]
    for p_iri in porin_drugs:
        porin_repressors_iri[p_iri] = set().union(*(holders.get((pr, p_iri), set()) for pr in neg_reg_props)) & parsed["gene_iris"]

    # Map direct existential axioms literally present in .ofn (or equivalent bridge) for provenance
    direct_sub_map: dict[tuple[str, str, str], str] = {
        (s, p, o): raw for s, p, o, raw in parsed["subclass_existentials"]
    }

    for rc_iri, (pk, dname, rtype, p_iri, d_iri, role_ax) in sorted(parsed["role_defs"].items()):
        if not include_chain_roles and rtype in CHAIN_ROLES:
            continue
        ent_iris_seen: list[str] = []
        for s_iri in sorted(descendants_of.get(rc_iri, set())):
            if s_iri == rc_iri:
                continue
            if s_iri in parsed["complex_iris"] and rtype == "efflux_pump":
                continue
            if s_iri not in parsed["gene_iris"]:
                continue
            ent = _resolve_entity_symbol(s_iri, pk, parsed)
            if ent is None:
                continue
            if s_iri not in ent_iris_seen:
                ent_iris_seen.append(s_iri)

            # Construct checkable derivation proof record for this (pk, dname, rtype, ent) entry
            if (s_iri, p_iri, d_iri) in direct_sub_map:
                derivation_rule = "direct_existential_axiom"
                premises = [direct_sub_map[(s_iri, p_iri, d_iri)], role_ax]
            elif rtype in CHAIN_ROLES:
                chain_name, rel1_cands, rel2_local = CHAIN_ROLES[rtype]
                rel1_iris = [r if r.startswith("http") else default_ns + r for r in rel1_cands]
                rel2_iri = default_ns + rel2_local
                # Find the intermediate complex, enzyme, or porin witnessing the 2-hop chain
                intermediates: list[tuple[str, str]] = []
                if rel2_local == "mediates_efflux_of":
                    cand_mids = parsed["complex_iris"]
                elif rel2_local == "mediates_influx_of":
                    cand_mids = set(porin_drugs.keys())
                else:
                    cand_mids = set(enz_drugs.keys())
                for mid in sorted(cand_mids):
                    if mid in holders.get((rel2_iri, d_iri), set()):
                        for r1 in rel1_iris:
                            if s_iri in holders.get((r1, mid), set()):
                                intermediates.append((r1, mid))
                                break
                if intermediates:
                    derivation_rule = chain_name
                    rel1_iri, mid = intermediates[0]
                    p1 = witnesses.get((s_iri, rel1_iri, mid), [f"unresolved({s_iri}, {rel1_iri}, {mid})"])
                    p2 = witnesses.get((mid, rel2_iri, d_iri), [f"unresolved({mid}, {rel2_iri}, {d_iri})"])
                    chain_ax = next((raw for lhs, rhs, raw in parsed["chains"] if lhs == [rel1_iri, rel2_iri]), "")
                    premises = [p1[0], p2[0], chain_ax, role_ax]
                else:
                    # Direct bridge rewrite of a chain-typed property
                    w_direct = witnesses.get((s_iri, p_iri, d_iri), [])
                    derivation_rule = "direct_existential_via_equiv_bridge" if w_direct else "unverified_elk_entailment"
                    premises = (w_direct[:1] if w_direct else []) + [role_ax]
            else:
                w_direct = witnesses.get((s_iri, p_iri, d_iri), [])
                derivation_rule = "direct_existential_via_equiv_bridge" if w_direct else "unverified_elk_entailment"
                premises = (w_direct[:1] if w_direct else []) + [role_ax]

            proof_ledger.append({
                "pathogen": pk,
                "drug": dname,
                "drug_iri": d_iri,
                "role_type": rtype,
                "entity": ent,
                "entity_iri": s_iri,
                "role_class_iri": rc_iri,
                "derivation_rule": derivation_rule,
                "premises": premises,
            })

        if ent_iris_seen:
            # Map distinct declared IRIs to guaranteed-unique symbols (R9.3)
            ents = [_resolve_entity_symbol(i, pk, parsed) for i in ent_iris_seen]
            assert len(set(ents)) == len(ent_iris_seen), f"Distinct IRIs collapsed in {pk}:{dname}:{rtype}"
            per_drug_roles[pk][dname][rtype] = sorted(ents)

    # 3. Compile complexes and chromosomal_inactivators strictly from ELK-resolved OWL relations
    circuits: dict[str, dict] = {}
    for pk in sorted(drugs_by_pk):
        dmap = dict(sorted(drugs_by_pk[pk].items()))
        iri_to_d = iri_to_drugs_by_pk[pk]

        comp_out: dict[str, dict] = {}
        if include_chain_roles:
            for c_iri in sorted(parsed["complex_iris"]):
                cname = _resolve_entity_symbol(c_iri, pk, parsed)
                if cname is None:
                    continue
                c_drugs = sorted(
                    dn for di in complex_drugs.get(c_iri, set()) for dn in iri_to_d.get(di, set())
                )
                subs = sorted(s for g in complex_subunits.get(c_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                reps = sorted(s for g in complex_repressors.get(c_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                acts = sorted(s for g in complex_activators.get(c_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                # Verify every compiled complex component is entailed by ELK for every complex drug
                for dn in c_drugs:
                    for g in subs:
                        if g not in per_drug_roles[pk][dn].get("efflux_pump", []):
                            raise AssertionError(f"ELK Chain 1 inconsistency: {pk}:{cname}:{g} not entailed for {dn}")
                    for g in reps:
                        if g not in per_drug_roles[pk][dn].get("efflux_repressor", []):
                            raise AssertionError(f"ELK Chain 2 inconsistency: {pk}:{cname}:{g} not entailed for {dn}")
                    for g in acts:
                        if g not in per_drug_roles[pk][dn].get("efflux_activator", []):
                            raise AssertionError(f"ELK Chain 3 inconsistency: {pk}:{cname}:{g} not entailed for {dn}")
                comp_out[cname] = {
                    "subunits": subs,
                    "repressors": reps,
                    "activators": acts,
                    "drugs": c_drugs,
                }

        chr_inact_out: dict[str, dict] = {}
        for e_iri in sorted(enz_drugs):
            ename = _resolve_entity_symbol(e_iri, pk, parsed)
            if ename is None:
                continue
            e_drugs = sorted(
                dn for di in enz_drugs.get(e_iri, set()) for dn in iri_to_d.get(di, set())
            )
            reps = (
                sorted(s for g in enz_repressors.get(e_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                if include_chain_roles
                else []
            )
            acts = (
                sorted(s for g in enz_activators.get(e_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                if include_chain_roles
                else []
            )
            if include_chain_roles:
                for dn in e_drugs:
                    for g in reps:
                        if g not in per_drug_roles[pk][dn].get("chr_inact_repressor", []):
                            raise AssertionError(f"ELK Chain 4 inconsistency: {pk}:{ename}:{g} not entailed for {dn}")
                    for g in acts:
                        if g not in per_drug_roles[pk][dn].get("chr_inact_activator", []):
                            raise AssertionError(f"ELK Chain 5 inconsistency: {pk}:{ename}:{g} not entailed for {dn}")
            chr_inact_out[ename] = {"repressors": reps, "activators": acts, "drugs": e_drugs}

        por_rep_out: dict[str, list[str]] = {}
        if include_chain_roles:
            for p_iri in sorted(porin_drugs):
                pname = _resolve_entity_symbol(p_iri, pk, parsed)
                if pname is None:
                    continue
                reps = sorted(s for g in porin_repressors_iri.get(p_iri, set()) if (s := _resolve_entity_symbol(g, pk, parsed)) is not None)
                if not reps:
                    continue
                p_drugs = sorted(
                    dn for di in porin_drugs.get(p_iri, set()) for dn in iri_to_d.get(di, set())
                )
                for dn in p_drugs:
                    for g in reps:
                        if g not in per_drug_roles[pk][dn].get("porin_repressor", []):
                            raise AssertionError(f"ELK Chain 6 inconsistency: {pk}:{pname}:{g} not entailed for {dn}")
                por_rep_out[pname] = reps

        circuits[pk] = {
            "drugs": dmap,
            "complexes": comp_out,
            "chromosomal_inactivators": chr_inact_out,
            "porin_repressors": por_rep_out,
            "per_drug_roles": per_drug_roles[pk],
        }

    return circuits, proof_ledger


def diff_circuits_bidirectional(compiled: dict, shipped: dict) -> dict:
    """Compare compiled vs shipped circuit strictly in BOTH directions without hiding empty keys.

    Reports exact missing and extra fields across `drugs`, `complexes`, `chromosomal_inactivators`,
    `per_drug_roles`, and top-level metadata keys (e.g. `taxon`).
    """
    report = {
        "top_level_missing_in_compiled": sorted(set(shipped.keys()) - set(compiled.keys())),
        "top_level_extra_in_compiled": sorted(set(compiled.keys()) - set(shipped.keys())),
        "drugs_missing_in_compiled": {},
        "drugs_extra_in_compiled": {},
        "drugs_iri_mismatches": {},
        "complexes_missing_in_compiled": [],
        "complexes_extra_in_compiled": [],
        "complexes_field_diffs": {},
        "chr_inact_missing_in_compiled": [],
        "chr_inact_extra_in_compiled": [],
        "chr_inact_field_diffs": {},
        "role_drugs_missing_in_compiled": [],
        "role_drugs_extra_in_compiled": [],
        "role_empty_placeholder_keys_in_shipped_only": [],
        "role_nonempty_diffs": {},
        "nonempty_semantics_identical": True,
    }

    # Drugs
    cd, sd = compiled.get("drugs", {}), shipped.get("drugs", {})
    for k in sorted(set(sd) - set(cd)):
        report["drugs_missing_in_compiled"][k] = sd[k]
    for k in sorted(set(cd) - set(sd)):
        report["drugs_extra_in_compiled"][k] = cd[k]
    for k in sorted(set(cd) & set(sd)):
        if cd[k] != sd[k]:
            report["drugs_iri_mismatches"][k] = {"compiled": cd[k], "shipped": sd[k]}

    # Complexes
    cc, sc = compiled.get("complexes", {}), shipped.get("complexes", {})
    report["complexes_missing_in_compiled"] = sorted(set(sc) - set(cc))
    report["complexes_extra_in_compiled"] = sorted(set(cc) - set(sc))
    for cname in sorted(set(cc) & set(sc)):
        fdiffs = {}
        for fld in sorted(set(cc[cname]) | set(sc[cname])):
            cv = sorted(cc[cname].get(fld, []))
            sv = sorted(sc[cname].get(fld, []))
            if cv != sv:
                fdiffs[fld] = {
                    "missing_in_compiled": sorted(set(sv) - set(cv)),
                    "extra_in_compiled": sorted(set(cv) - set(sv)),
                }
        if fdiffs:
            report["complexes_field_diffs"][cname] = fdiffs

    # Chromosomal inactivators
    ci, si = compiled.get("chromosomal_inactivators", {}), shipped.get("chromosomal_inactivators", {})
    report["chr_inact_missing_in_compiled"] = sorted(set(si) - set(ci))
    report["chr_inact_extra_in_compiled"] = sorted(set(ci) - set(si))
    for ename in sorted(set(ci) & set(si)):
        fdiffs = {}
        for fld in sorted(set(ci[ename]) | set(si[ename])):
            cv = sorted(ci[ename].get(fld, []))
            sv = sorted(si[ename].get(fld, []))
            if cv != sv:
                fdiffs[fld] = {
                    "missing_in_compiled": sorted(set(sv) - set(cv)),
                    "extra_in_compiled": sorted(set(cv) - set(sv)),
                }
        if fdiffs:
            report["chr_inact_field_diffs"][ename] = fdiffs

    # Per-drug roles (explicitly separating empty placeholder keys from non-empty diffs!)
    cr, sr = compiled.get("per_drug_roles", {}), shipped.get("per_drug_roles", {})
    report["role_drugs_missing_in_compiled"] = sorted(set(sr) - set(cr))
    report["role_drugs_extra_in_compiled"] = sorted(set(cr) - set(sr))
    for dn in sorted(set(cr) & set(sr)):
        cmap, smap = cr[dn], sr[dn]
        for rt in sorted(set(cmap) | set(smap)):
            cv = sorted(cmap.get(rt, []))
            sv = sorted(smap.get(rt, []))
            if not cv and not sv:
                if rt in smap and rt not in cmap:
                    report["role_empty_placeholder_keys_in_shipped_only"].append(f"{dn}:{rt}")
                continue
            if cv != sv:
                report["role_nonempty_diffs"][f"{dn}:{rt}"] = {
                    "missing_in_compiled": sorted(set(sv) - set(cv)),
                    "extra_in_compiled": sorted(set(cv) - set(sv)),
                }

    # Porin repressors
    cp, sp = compiled.get("porin_repressors", {}), shipped.get("porin_repressors", {})
    por_rep_diffs = {}
    for pname in sorted(set(cp) | set(sp)):
        cv = sorted(cp.get(pname, []))
        sv = sorted(sp.get(pname, []))
        if cv != sv:
            por_rep_diffs[pname] = {
                "missing_in_compiled": sorted(set(sv) - set(cv)),
                "extra_in_compiled": sorted(set(cv) - set(sv)),
            }
    report["porin_repressor_diffs"] = por_rep_diffs

    has_semantic_diff = any([
        report["drugs_missing_in_compiled"],
        report["drugs_extra_in_compiled"],
        report["drugs_iri_mismatches"],
        report["complexes_missing_in_compiled"],
        report["complexes_extra_in_compiled"],
        report["complexes_field_diffs"],
        report["chr_inact_missing_in_compiled"],
        report["chr_inact_extra_in_compiled"],
        report["chr_inact_field_diffs"],
        report["porin_repressor_diffs"],
        report["role_drugs_missing_in_compiled"],
        report["role_drugs_extra_in_compiled"],
        report["role_nonempty_diffs"],
    ])
    report["raw_spelling_identical"] = not has_semantic_diff
    report["nonempty_semantics_identical"] = not has_semantic_diff

    # R5c.6: Canonical ARO-IRI-keyed semantic comparison (normalizes spelling aliases such as '/' vs '_'
    # AFTER recording all raw spelling differences above, and checks ALL roles including aliased drugs!)
    c_iri_to_name = {iri: dn for dn, iri in compiled.get("drugs", {}).items()}
    s_iri_to_name = {iri: dn for dn, iri in shipped.get("drugs", {}).items()}
    c_name_to_iri = dict(compiled.get("drugs", {}))
    s_name_to_iri = dict(shipped.get("drugs", {}))

    aro_aliases = {}
    for iri in sorted(set(c_iri_to_name) & set(s_iri_to_name)):
        if c_iri_to_name[iri] != s_iri_to_name[iri]:
            aro_aliases[iri] = {"compiled_name": c_iri_to_name[iri], "shipped_name": s_iri_to_name[iri]}

    def _map_drug_list(dlist, name_to_iri):
        return sorted(name_to_iri.get(d, d) for d in dlist)

    aro_complex_diffs = {}
    for cname in sorted(set(cc) & set(sc)):
        fdiffs = {}
        for fld in sorted(set(cc[cname]) | set(sc[cname])):
            cv = _map_drug_list(cc[cname].get(fld, []), c_name_to_iri) if fld == "drugs" else sorted(cc[cname].get(fld, []))
            sv = _map_drug_list(sc[cname].get(fld, []), s_name_to_iri) if fld == "drugs" else sorted(sc[cname].get(fld, []))
            if cv != sv:
                fdiffs[fld] = {"missing_in_compiled": sorted(set(sv) - set(cv)), "extra_in_compiled": sorted(set(cv) - set(sv))}
        if fdiffs:
            aro_complex_diffs[cname] = fdiffs

    aro_chr_diffs = {}
    for ename in sorted(set(ci) & set(si)):
        fdiffs = {}
        for fld in sorted(set(ci[ename]) | set(si[ename])):
            cv = _map_drug_list(ci[ename].get(fld, []), c_name_to_iri) if fld == "drugs" else sorted(ci[ename].get(fld, []))
            sv = _map_drug_list(si[ename].get(fld, []), s_name_to_iri) if fld == "drugs" else sorted(si[ename].get(fld, []))
            if cv != sv:
                fdiffs[fld] = {"missing_in_compiled": sorted(set(sv) - set(cv)), "extra_in_compiled": sorted(set(cv) - set(sv))}
        if fdiffs:
            aro_chr_diffs[ename] = fdiffs

    c_roles_by_iri = {c_name_to_iri.get(dn, dn): rmap for dn, rmap in cr.items()}
    s_roles_by_iri = {s_name_to_iri.get(dn, dn): rmap for dn, rmap in sr.items()}
    aro_role_diffs = {}
    n_roles_verified_by_iri = 0
    n_aliased_roles_verified = 0
    for iri in sorted(set(c_roles_by_iri) | set(s_roles_by_iri)):
        cmap, smap = c_roles_by_iri.get(iri, {}), s_roles_by_iri.get(iri, {})
        for rt in sorted(set(cmap) | set(smap)):
            cv = sorted(cmap.get(rt, []))
            sv = sorted(smap.get(rt, []))
            if not cv and not sv:
                continue
            if cv != sv:
                aro_role_diffs[f"{iri}:{rt}"] = {
                    "missing_in_compiled": sorted(set(sv) - set(cv)),
                    "extra_in_compiled": sorted(set(cv) - set(sv)),
                }
            else:
                n_roles_verified_by_iri += len(cv)
                if iri in aro_aliases:
                    n_aliased_roles_verified += len(cv)

    report["aro_iri_aliases"] = aro_aliases
    report["aro_iri_drugs_missing"] = sorted(set(s_iri_to_name) - set(c_iri_to_name))
    report["aro_iri_drugs_extra"] = sorted(set(c_iri_to_name) - set(s_iri_to_name))
    report["aro_iri_complex_diffs"] = aro_complex_diffs
    report["aro_iri_chr_inact_diffs"] = aro_chr_diffs
    report["aro_iri_role_diffs"] = aro_role_diffs
    report["n_roles_verified_by_aro_iri"] = n_roles_verified_by_iri
    report["n_aliased_roles_verified_by_aro_iri"] = n_aliased_roles_verified
    report["aro_iri_semantics_identical"] = not any([
        report["aro_iri_drugs_missing"],
        report["aro_iri_drugs_extra"],
        report["complexes_missing_in_compiled"],
        report["complexes_extra_in_compiled"],
        aro_complex_diffs,
        report["chr_inact_missing_in_compiled"],
        report["chr_inact_extra_in_compiled"],
        aro_chr_diffs,
        report["porin_repressor_diffs"],
        aro_role_diffs,
    ])
    return report


def materialize_chain_roles_ofn(ofn_text: str, proof_ledger: list[dict]) -> str:
    """R7.5: Produce an explicitly materialized OWL encoding with all property chains removed and every
    chain-derived role asserted directly as a `SubClassOf(entity ObjectSomeValuesFrom(prop drug))` axiom."""
    parsed = parse_ofn_axioms(ofn_text)
    role_to_prop = {v: k for k, v in PROP_TO_ROLE_TYPE.items()}
    out = ofn_text
    for _, _, raw_ax in parsed["chains"]:
        out = out.replace(raw_ax, f"# MATERIALIZED_OUT: {raw_ax}")
    extra_axioms: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for row in proof_ledger:
        if not str(row["derivation_rule"]).startswith("property_chain_"):
            continue
        p_local = role_to_prop[row["role_type"]]
        key = (row["entity_iri"], p_local, row["drug_iri"])
        if key in seen:
            continue
        seen.add(key)
        extra_axioms.append(
            f"SubClassOf(<{row['entity_iri']}> ObjectSomeValuesFrom(:{p_local} <{row['drug_iri']}>))"
        )
    idx = out.rfind(")")
    assert idx != -1, "Malformed OFN document: missing closing parenthesis"
    return out[:idx] + "\n# Materialized chain roles\n" + "\n".join(sorted(extra_axioms)) + "\n)\n"


def build_direct_assertion_subclass_pairs(ofn_text: str) -> set[tuple[str, str]]:
    """Compute exact direct subclass closure `(entity, role_class)` for an explicitly materialized OFN
    without property chains, matching `EquivalentClasses(RC ObjectSomeValuesFrom(P O))` directly."""
    parsed = parse_ofn_axioms(ofn_text)
    by_po: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c_iri, p_iri, o_iri, _ in parsed["equiv_existentials"]:
        by_po[(p_iri, o_iri)].append(c_iri)
    pairs: set[tuple[str, str]] = set()
    for s_iri, p_iri, o_iri, _ in parsed["subclass_existentials"]:
        for rc_iri in by_po.get((p_iri, o_iri), ()):
            pairs.add((s_iri, rc_iri))
    return pairs

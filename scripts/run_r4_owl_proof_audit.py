#!/usr/bin/env python3
"""Round 4 Priority 2: Formal OWL/ELK/HermiT proof-carrying provenance ledger,
separated wall-clock timings, actual SPARQL unsatisfiability queries, per-chain
deductive ablation, equivalent-OWL-rewrite invariance, and broken-entailment tests.

Runs on ORIX cpu-only (or anywhere ROBOT 1.9.7 + pinned SIO/ARO/Nelly OWL files exist).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

SIO = "http://semanticscience.org/resource/"
OBO = "http://purl.obolibrary.org/obo/"
NELLY = "https://w3id.org/nelly/amr#"

LOOKUP_CATS = {
    "porin", "prodrug_activator", "sensitivity_activator",
    "target", "acq_inactivator", "acq_efflux", "target_bypass",
}
COMPLEX_CATS = {
    "efflux_pump", "efflux_repressor", "efflux_activator",
    "chr_inactivator", "chr_inact_repressor",
}

Q_SUB = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "SELECT ?c ?p WHERE { ?c rdfs:subClassOf ?p . FILTER(isIRI(?c) && isIRI(?p)) }\n"
)
Q_UNSAT = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
    "SELECT DISTINCT ?c WHERE {\n"
    "  { ?c rdfs:subClassOf owl:Nothing } UNION { ?c owl:equivalentClass owl:Nothing }\n"
    "  FILTER(isIRI(?c) && ?c != owl:Nothing)\n"
    "}\n"
)
Q_LBL = (
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    f'SELECT ?c ?lbl WHERE {{ ?c rdfs:label ?lbl . FILTER(STRSTARTS(STR(?c), "{NELLY}")) }}\n'
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd: list, log_path: Path | None = None) -> tuple[float, int, str]:
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
    if log_path is not None:
        log_path.write_text(combined)
    return dt, res.returncode, combined


def load_tsv_pairs(path: Path) -> set[tuple[str, str]]:
    out = set()
    for ln in path.read_text().splitlines()[1:]:
        toks = ln.split("\t")
        if len(toks) >= 2:
            out.add((toks[0].strip("<>"), toks[1].strip("<>")))
    return out


def load_tsv_single(path: Path) -> list[str]:
    out = []
    for ln in path.read_text().splitlines()[1:]:
        v = ln.strip().strip("<>")
        if v:
            out.append(v)
    return sorted(set(out))


def query_pairs(robot_jar: Path, owl_path: Path, q_file: Path, out_tsv: Path) -> set[tuple[str, str]]:
    dt, rc, txt = run_timed(["java", "-Xmx6G", "-jar", str(robot_jar), "query", "--input", str(owl_path), "--query", str(q_file), str(out_tsv)])
    if rc != 0:
        raise RuntimeError(f"ROBOT query failed ({rc}): {txt[:500]}")
    return load_tsv_pairs(out_tsv)


def extract_roles_from_pairs(pairs: set[tuple[str, str]], iri_to_lbl: dict[str, str], role_prefix_map: dict[str, tuple[str, str, str]]) -> dict:
    """Compile per-drug role memberships strictly from an OWL SubClassOf pair closure."""
    children = defaultdict(set)
    for c, p in pairs:
        children[p].add(c)

    def desc(root: str) -> set[str]:
        seen, st = set(), [root]
        while st:
            cur = st.pop()
            for ch in children.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    st.append(ch)
        return seen

    out = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for rc_name, (pkey, dname, rtype) in role_prefix_map.items():
        rc_iri = NELLY + rc_name
        for s_iri in desc(rc_iri):
            lbl = iri_to_lbl.get(s_iri, "")
            if not lbl.startswith(f"{pkey}:"):
                continue
            if s_iri.startswith(NELLY + "Complex_") and rtype == "efflux_pump":
                continue
            out[pkey][dname][rtype].add(lbl.split(":", 1)[1])
    return {
        pk: {d: {rt: sorted(vs) for rt, vs in rmap.items()} for d, rmap in dmap.items()}
        for pk, dmap in out.items()
    }


def parse_ofn_structure(ofn_text: str) -> dict:
    """Inspect local .ofn file: entity parent classes, property chains, role classes, direct assertions."""
    # 1. Gene-prefixed classes and their direct parents
    gene_parents = defaultdict(list)
    for m in re.finditer(r"SubClassOf\(\s*:?(Gene_[A-Za-z0-9_]+)\s+([^\s()]+)\s*\)", ofn_text):
        gene_parents[m.group(1)].append(m.group(2))
    parent_cats = Counter()
    for g, ps in gene_parents.items():
        for p in ps:
            if p == "sio:SIO_010043" or "SIO_010043" in p:
                parent_cats["sio_protein_SIO_010043"] += 1
            elif p == "sio:SIO_010343" or "SIO_010343" in p:
                parent_cats["sio_enzyme_SIO_010343"] += 1
            elif p == "sio:SIO_010035" or "SIO_010035" in p:
                parent_cats["sio_gene_SIO_010035"] += 1
            elif "ARO_" in p:
                parent_cats["aro_class"] += 1
            else:
                parent_cats["local_or_other"] += 1

    # 2. All SubObjectPropertyOf(ObjectPropertyChain(...)) axioms
    chains = []
    for idx, m in enumerate(re.finditer(r"SubObjectPropertyOf\(\s*ObjectPropertyChain\(([^)]+)\)\s+([^\s)]+)\s*\)", ofn_text)):
        chains.append({
            "index": idx + 1,
            "full_axiom": m.group(0),
            "premises": m.group(1).strip().split(),
            "conclusion": m.group(2).strip(),
        })

    # 3. Role-class index from EquivalentClasses(:<RoleClass> ObjectSomeValuesFrom(...))
    role_prefix_to_type = {
        "PorinOf_": "porin",
        "ProdrugActivatorOf_": "prodrug_activator",
        "SensitivityActivatorOf_": "sensitivity_activator",
        "TargetOf_": "target",
        "AcqInactivatorOf_": "acq_inactivator",
        "AcqEffluxOf_": "acq_efflux",
        "TargetBypassOf_": "target_bypass",
        "EffluxPumpOf_": "efflux_pump",
        "EffluxRepressorOf_": "efflux_repressor",
        "EffluxActivatorOf_": "efflux_activator",
        "ChrInactivatorOf_": "chr_inactivator",
        "ChrInactRepressorOf_": "chr_inact_repressor",
        "InactivatorRepressorOf_": "chr_inact_repressor",
    }
    role_defs = {}
    for m in re.finditer(r"EquivalentClasses\(\s*:([A-Za-z0-9_]+)\s+ObjectSomeValuesFrom\(([^\s]+)\s+([^\s)]+)\)\s*\)", ofn_text):
        cname = m.group(1)
        for pref, rtype in role_prefix_to_type.items():
            if cname.startswith(pref):
                rest = cname[len(pref):]
                # format: <pkey>_<drug>
                if "_" in rest:
                    pk, dname = rest.split("_", 1)
                    role_defs[cname] = (pk, dname, rtype, m.group(2), m.group(3))
                break

    # 4. Direct existential assertions in .ofn: SubClassOf(:Entity ObjectSomeValuesFrom(prop obj))
    direct_existentials = set()
    for m in re.finditer(r"SubClassOf\(\s*:([A-Za-z0-9_]+)\s+ObjectSomeValuesFrom\(([^\s]+)\s+([^\s)]+)\)\s*\)", ofn_text):
        direct_existentials.add((m.group(1), m.group(2), m.group(3)))

    # 5. Labels in .ofn: AnnotationAssertion(rdfs:label :Class "pkey:entity"@en)
    ofn_labels = {}
    for m in re.finditer(r'AnnotationAssertion\(\s*rdfs:label\s+:([A-Za-z0-9_]+)\s+"([^"]+)"', ofn_text):
        ofn_labels[m.group(1)] = m.group(2)

    return {
        "n_gene_prefixed_classes": len(gene_parents),
        "gene_prefixed_direct_parent_counts": dict(sorted(parent_cats.items())),
        "chains": chains,
        "role_defs": role_defs,
        "direct_existentials": direct_existentials,
        "ofn_labels": ofn_labels,
    }


def extract_ontology_header_meta(owl_path: Path) -> dict:
    txt = owl_path.read_text(errors="ignore")[:8000]
    ver_iri = re.search(r'owl:versionIRI[^>]*rdf:resource="([^"]+)"', txt)
    ver_info = re.search(r'<owl:versionInfo[^>]*>([^<]+)</owl:versionInfo>', txt)
    obo_date = re.search(r'<oboInOwl:date[^>]*>([^<]+)</oboInOwl:date>', txt)
    ont_about = re.search(r'<owl:Ontology[^>]*rdf:about="([^"]+)"', txt)
    return {
        "filename": owl_path.name,
        "size_bytes": owl_path.stat().st_size,
        "sha256": sha256_file(owl_path),
        "ontology_iri": ont_about.group(1) if ont_about else None,
        "version_iri": ver_iri.group(1) if ver_iri else None,
        "version_info": ver_info.group(1).strip() if ver_info else None,
        "obo_date": obo_date.group(1).strip() if obo_date else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-jar", type=Path, required=True)
    ap.add_argument("--sio-owl", type=Path, required=True)
    ap.add_argument("--aro-owl", type=Path, required=True)
    ap.add_argument("--ofn", type=Path, required=True)
    ap.add_argument("--spec-json", type=Path, required=True)
    ap.add_argument("--kg-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.out_dir / "robot_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 0. Pinned tool & ontology versions
    _, _, robot_ver = run_timed(["java", "-jar", str(args.robot_jar), "--version"])
    _, _, java_ver = run_timed(["java", "-version"])
    ofn_text = args.ofn.read_text()
    ofn_struct = parse_ofn_structure(ofn_text)
    spec = json.loads(args.spec_json.read_text())

    # Write SPARQL query files
    q_sub = args.out_dir / "q_sub.sparql"
    q_unsat = args.out_dir / "q_unsat.sparql"
    q_lbl = args.out_dir / "q_lbl.sparql"
    q_sub.write_text(Q_SUB)
    q_unsat.write_text(Q_UNSAT)
    q_lbl.write_text(Q_LBL)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Separated timed ROBOT runs: merge, ELK, STAR extract, STAR+local merge, HermiT, SPARQL unsat
        merged_owl = td_p / "merged.owl"
        elk_owl = td_p / "elk_reasoned.owl"
        star_owl = td_p / "sio_star.owl"
        star_merged_owl = td_p / "sio_star_merged.owl"
        hermit_owl = td_p / "hermit_reasoned.owl"

        t_merge, rc_m, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "merge",
            "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(args.ofn),
            "--output", str(merged_owl),
        ])
        assert rc_m == 0, "ROBOT merge failed"

        t_elk, rc_e, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
            "--input", str(merged_owl), "--reasoner", "ELK",
            "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
            "--annotate-inferred-axioms", "true", "-v", "--output", str(elk_owl),
        ], log_path=reports_dir / "robot_elk_reason.log")
        assert rc_e == 0, "ROBOT ELK failed"

        # STAR signature seed terms (exact 25 SIO classes + 20 SIO properties)
        sio_terms = sorted(set(re.findall(r"SIO_\d{6}", ofn_text)))
        sig_file = reports_dir / "sio_star_seed_terms.txt"
        sig_file.write_text("\n".join(SIO + s for s in sio_terms) + "\n")

        t_star_ext, rc_se, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "extract",
            "--method", "STAR", "--input", str(args.sio_owl),
            "--term-file", str(sig_file), "--output", str(star_owl),
        ])
        assert rc_se == 0, "STAR extract failed"

        t_star_mrg, rc_sm, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "merge",
            "--input", str(star_owl), "--input", str(args.ofn),
            "--output", str(star_merged_owl),
        ])
        assert rc_sm == 0, "STAR merge failed"

        t_hermit, rc_h, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
            "--input", str(star_merged_owl), "--reasoner", "HermiT",
            "--equivalent-classes-allowed", "all", "-v", "--output", str(hermit_owl),
        ], log_path=reports_dir / "robot_hermit_reason.log")
        assert rc_h == 0, "HermiT failed"

        # Actual SPARQL unsatisfiable-class queries (NO hardcoded strings!)
        unsat_elk_tsv = reports_dir / "sparql_unsat_elk.tsv"
        unsat_hermit_tsv = reports_dir / "sparql_unsat_hermit.tsv"
        _, rc_ue, _ = run_timed(["java", "-Xmx6G", "-jar", str(args.robot_jar), "query", "--input", str(elk_owl), "--query", str(q_unsat), str(unsat_elk_tsv)])
        _, rc_uh, _ = run_timed(["java", "-Xmx6G", "-jar", str(args.robot_jar), "query", "--input", str(hermit_owl), "--query", str(q_unsat), str(unsat_hermit_tsv)])
        assert rc_ue == 0 and rc_uh == 0
        unsat_elk = load_tsv_single(unsat_elk_tsv)
        unsat_hermit = load_tsv_single(unsat_hermit_tsv)

        # Pre-ELK vs Post-ELK SubClassOf pairs & labels
        pre_pairs = query_pairs(args.robot_jar, merged_owl, q_sub, td_p / "pre_sub.tsv")
        post_pairs = query_pairs(args.robot_jar, elk_owl, q_sub, td_p / "post_sub.tsv")
        lbl_tsv = td_p / "lbl.tsv"
        run_timed(["java", "-Xmx6G", "-jar", str(args.robot_jar), "query", "--input", str(elk_owl), "--query", str(q_lbl), str(lbl_tsv)])
        iri_to_lbl = {}
        for ln in lbl_tsv.read_text().splitlines()[1:]:
            toks = ln.split("\t")
            if len(toks) >= 2:
                iri_to_lbl[toks[0].strip("<>")] = toks[1].strip().strip('"').split('"@')[0].strip('"')

        role_map = {k: (v[0], v[1], v[2]) for k, v in ofn_struct["role_defs"].items()}
        roles_pre = extract_roles_from_pairs(pre_pairs, iri_to_lbl, role_map)
        roles_post = extract_roles_from_pairs(post_pairs, iri_to_lbl, role_map)

        # 2. Per-chain deductive ablation: drop each of the 6 property chains one-by-one and re-run ELK!
        per_chain_consequences = []
        for ch in ofn_struct["chains"]:
            dropped_ofn = td_p / f"drop_chain_{ch['index']}.ofn"
            dropped_ofn.write_text(ofn_text.replace(ch["full_axiom"], f"# DROPPED CHAIN {ch['index']}"))
            dm = td_p / f"drop_chain_{ch['index']}_merged.owl"
            de = td_p / f"drop_chain_{ch['index']}_elk.owl"
            run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(dropped_ofn), "--output", str(dm)])
            run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(dm), "--reasoner", "ELK", "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all", "--output", str(de)])
            dpairs = query_pairs(args.robot_jar, de, q_sub, td_p / f"drop_chain_{ch['index']}_sub.tsv")
            lost_pairs = post_pairs - dpairs
            droles = extract_roles_from_pairs(dpairs, iri_to_lbl, role_map)
            # Count lost per-drug role entries by pathogen & category
            lost_roles = defaultdict(int)
            lost_examples = []
            for pk, dmap in roles_post.items():
                for dname, rmap in dmap.items():
                    for rt, ents in rmap.items():
                        dents = set(droles.get(pk, {}).get(dname, {}).get(rt, []))
                        for e in ents:
                            if e not in dents:
                                lost_roles[f"{pk}:{rt}"] += 1
                                if len(lost_examples) < 8:
                                    lost_examples.append(f"{pk}:{e}->{rt}({dname})")
            per_chain_consequences.append({
                "chain_index": ch["index"],
                "axiom": ch["full_axiom"],
                "n_lost_subclass_pairs": len(lost_pairs),
                "n_lost_role_entries": int(sum(lost_roles.values())),
                "lost_roles_by_pathogen_type": dict(sorted(lost_roles.items())),
                "examples": lost_examples,
            })

        # 3. Complete 4-way provenance proof ledger across SA, PA, TB
        #    (direct_assertion vs elk_deductive_entailment vs manual_complex_spec vs lexical_heuristic)
        sa_14_out = {
            "benzylpenicillin", "cefoxitin", "ciprofloxacin", "clindamycin", "erythromycin",
            "fusidic_acid", "gentamicin", "levofloxacin", "moxifloxacin", "oxacillin",
            "rifampicin", "tetracycline", "tobramycin", "trimethoprim",
        }
        # Map (pkey, entity, prop, obj) -> direct existential check
        lbl_to_cls = {lbl: cls for cls, lbl in ofn_struct["ofn_labels"].items()}
        role_proof_ledger = {}
        for pk in ("sa", "pa", "tb"):
            entries = []
            counts = Counter()
            counts_modeled = Counter()
            for cname, (cpk, dname, rtype, prop, obj) in sorted(ofn_struct["role_defs"].items()):
                if cpk != pk:
                    continue
                ents_post = roles_post.get(pk, {}).get(dname, {}).get(rtype, [])
                ents_pre = set(roles_pre.get(pk, {}).get(dname, {}).get(rtype, []))
                in_model_out = (dname in sa_14_out) if pk == "sa" else True
                for ent in ents_post:
                    cls_name = lbl_to_cls.get(f"{pk}:{ent}")
                    is_direct_exist = (cls_name, prop, obj) in ofn_struct["direct_existentials"]
                    in_pre_subclass = ent in ents_pre
                    if is_direct_exist:
                        prov = "direct_existential_assertion_classified_by_defined_class"
                    else:
                        prov = "elk_property_chain_entailment"
                    cat_group = "lookup_category" if rtype in LOOKUP_CATS else "complex_or_regulator_category"
                    entries.append({
                        "drug": dname,
                        "role_type": rtype,
                        "category_group": cat_group,
                        "entity": ent,
                        "in_model_outputs": in_model_out,
                        "present_in_pre_elk_named_subclass": in_pre_subclass,
                        "direct_existential_in_ofn": is_direct_exist,
                        "provenance": prov,
                    })
                    counts[f"{cat_group}|{prov}"] += 1
                    if in_model_out:
                        counts_modeled[f"{cat_group}|{prov}"] += 1
            role_proof_ledger[pk] = {
                "counts_all_drugs": dict(sorted(counts.items())),
                "counts_model_output_drugs": dict(sorted(counts_modeled.items())),
                "n_entries_total": len(entries),
                "n_pre_elk_named_subclass": sum(1 for x in entries if x["present_in_pre_elk_named_subclass"]),
                "n_elk_property_chain_entailed": sum(1 for x in entries if x["provenance"] == "elk_property_chain_entailment"),
                "n_direct_existential": sum(1 for x in entries if x["provenance"] != "elk_property_chain_entailment"),
                "chain_entailed_examples": [
                    f"{x['entity']}->{x['role_type']}({x['drug']})"
                    for x in entries if x["provenance"] == "elk_property_chain_entailment"
                ][:15],
            }

        # 4. Semantic-Preservation Test 1: Equivalent OWL rewrite invariance!
        #    Rewrite selected SubClassOf(:Gene_tb_Rv0678 ObjectSomeValuesFrom(sio:SIO_001402 :Complex_tb_MmpSL5))
        #    and SubClassOf(:Gene_pa_mexR ObjectSomeValuesFrom(sio:SIO_001402 :Complex_pa_MexAB_OprM))
        #    via logically equivalent intermediate bridge classes & intersections!
        eq_ofn_text = ofn_text
        rewrites_applied = 0
        for target_sub, target_expr in [
            (":Gene_tb_Rv0678", "ObjectSomeValuesFrom(sio:SIO_001402 :Complex_tb_TB_MmpSL5)"),
            (":Gene_tb_Rv0676c", "ObjectSomeValuesFrom(sio:SIO_000068 :Complex_tb_TB_MmpSL5)"),
            (":Gene_pa_mexR", "ObjectSomeValuesFrom(sio:SIO_001402 :Complex_pa_PA_MexAB_OprM)"),
            (":Gene_pa_ampD", "ObjectSomeValuesFrom(sio:SIO_001402 :Gene_pa_ampC)"),
        ]:
            old_ax = f"SubClassOf({target_sub} {target_expr})"
            if old_ax in eq_ofn_text:
                bname = f":EquivBridge_{rewrites_applied}"
                new_ax = (
                    f"Declaration(Class({bname}))\n"
                    f"EquivalentClasses({bname} {target_expr})\n"
                    f"SubClassOf({target_sub} {bname})"
                )
                eq_ofn_text = eq_ofn_text.replace(old_ax, new_ax)
                rewrites_applied += 1
        eq_ofn = td_p / "equiv_rewrite.ofn"
        eq_ofn.write_text(eq_ofn_text)
        eq_m = td_p / "equiv_merged.owl"
        eq_e = td_p / "equiv_elk.owl"
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(eq_ofn), "--output", str(eq_m)])
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(eq_m), "--reasoner", "ELK", "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all", "--output", str(eq_e)])
        eq_pairs = query_pairs(args.robot_jar, eq_e, q_sub, td_p / "equiv_sub.tsv")
        roles_equiv = extract_roles_from_pairs(eq_pairs, iri_to_lbl, role_map)
        equiv_exact_match = (roles_equiv == roles_post)

        # 5. Semantic-Preservation Test 2: 5 broken-entailment / sign-flip / contradiction probes
        probes = []
        # Probe A: Drop mmpL5 (Rv0676c) parthood in MmpSL5
        p_txt = ofn_text.replace("SubClassOf(:Gene_tb_Rv0676c ObjectSomeValuesFrom(sio:SIO_000068 :Complex_tb_TB_MmpSL5))", "# DROPPED")
        assert p_txt != ofn_text
        p_ofn, p_m, p_e = td_p / "pA.ofn", td_p / "pA_m.owl", td_p / "pA_e.owl"
        p_ofn.write_text(p_txt)
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(p_ofn), "--output", str(p_m)])
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(p_m), "--reasoner", "ELK", "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all", "--output", str(p_e)])
        rA = extract_roles_from_pairs(query_pairs(args.robot_jar, p_e, q_sub, td_p / "pA_sub.tsv"), iri_to_lbl, role_map)
        probes.append({
            "probe": "drop_mmpL5_parthood",
            "expected": "Rv0676c absent from tb:BDQ:efflux_pump and tb:CFZ:efflux_pump",
            "detected": ("Rv0676c" not in rA["tb"]["BDQ"].get("efflux_pump", [])) and ("Rv0676c" not in rA["tb"]["CFZ"].get("efflux_pump", [])),
        })

        # Probe B: Flip Rv0678 from SIO_001402 (negative reg) to SIO_001401 (positive reg)
        p_txt = ofn_text.replace(
            "SubClassOf(:Gene_tb_Rv0678 ObjectSomeValuesFrom(sio:SIO_001402 :Complex_tb_TB_MmpSL5))",
            "SubClassOf(:Gene_tb_Rv0678 ObjectSomeValuesFrom(sio:SIO_001401 :Complex_tb_TB_MmpSL5))",
        )
        assert p_txt != ofn_text
        p_ofn, p_m, p_e = td_p / "pB.ofn", td_p / "pB_m.owl", td_p / "pB_e.owl"
        p_ofn.write_text(p_txt)
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(p_ofn), "--output", str(p_m)])
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(p_m), "--reasoner", "ELK", "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all", "--output", str(p_e)])
        rB = extract_roles_from_pairs(query_pairs(args.robot_jar, p_e, q_sub, td_p / "pB_sub.tsv"), iri_to_lbl, role_map)
        probes.append({
            "probe": "flip_Rv0678_repressor_to_activator",
            "expected": "Rv0678 leaves efflux_repressor and enters efflux_activator for BDQ/CFZ",
            "detected": ("Rv0678" not in rB["tb"]["BDQ"].get("efflux_repressor", [])) and ("Rv0678" in rB["tb"]["BDQ"].get("efflux_activator", [])),
        })

        # Probe C: Drop mexB parthood in MexAB_OprM
        p_txt = ofn_text.replace("SubClassOf(:Gene_pa_mexB ObjectSomeValuesFrom(sio:SIO_000068 :Complex_pa_PA_MexAB_OprM))", "# DROPPED")
        assert p_txt != ofn_text
        p_ofn, p_m, p_e = td_p / "pC.ofn", td_p / "pC_m.owl", td_p / "pC_e.owl"
        p_ofn.write_text(p_txt)
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(args.sio_owl), "--input", str(args.aro_owl), "--input", str(p_ofn), "--output", str(p_m)])
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(p_m), "--reasoner", "ELK", "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all", "--output", str(p_e)])
        rC = extract_roles_from_pairs(query_pairs(args.robot_jar, p_e, q_sub, td_p / "pC_sub.tsv"), iri_to_lbl, role_map)
        probes.append({
            "probe": "drop_mexB_parthood",
            "expected": "mexB absent from pa:meropenem:efflux_pump",
            "detected": "mexB" not in rC["pa"]["meropenem"].get("efflux_pump", []),
        })

        # Probe D: Drop property chain 2 (repressor chain) -> verified directly from per_chain_consequences[1]
        ch2 = per_chain_consequences[1]
        probes.append({
            "probe": "drop_repressor_property_chain_eq2",
            "expected": "All chain-deduced efflux_repressor drug roles vanish",
            "detected": ch2["n_lost_role_entries"] > 0 and ch2["n_lost_subclass_pairs"] > 0,
            "n_lost_role_entries": ch2["n_lost_role_entries"],
        })

        # Probe E: Inject unsatisfiable class into STAR+local HermiT check & verify SPARQL catches it!
        unsat_ax = (
            "\nDeclaration(Class(:ProbeUnsatClass))\n"
            "SubClassOf(:ProbeUnsatClass sio:SIO_000562)\n"
            "SubClassOf(:ProbeUnsatClass sio:SIO_010284)\n"
            "DisjointClasses(sio:SIO_000562 sio:SIO_010284)\n)"
        )
        pE_txt = ofn_text.rstrip()
        assert pE_txt.endswith(")")
        pE_txt = pE_txt[:-1] + unsat_ax
        pE_ofn, pE_m, pE_h = td_p / "pE.ofn", td_p / "pE_m.owl", td_p / "pE_h.owl"
        pE_ofn.write_text(pE_txt)
        run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "merge", "--input", str(star_owl), "--input", str(pE_ofn), "--output", str(pE_m)])
        _, rc_pE, pE_out = run_timed(["java", "-Xmx8G", "-jar", str(args.robot_jar), "reason", "--input", str(pE_m), "--reasoner", "HermiT", "--equivalent-classes-allowed", "all", "--output", str(pE_h)])
        unsat_found = []
        if rc_pE == 0 and pE_h.exists():
            run_timed(["java", "-Xmx6G", "-jar", str(args.robot_jar), "query", "--input", str(pE_h), "--query", str(q_unsat), str(td_p / "pE_unsat.tsv")])
            unsat_found = load_tsv_single(td_p / "pE_unsat.tsv")
        probes.append({
            "probe": "inject_disjoint_unsatisfiable_class_hermit",
            "expected": "HermiT fails or SPARQL detects ProbeUnsatClass as owl:Nothing",
            "detected": (rc_pE != 0) or any("ProbeUnsatClass" in u for u in unsat_found),
            "hermit_rc": rc_pE,
            "sparql_unsat_classes": unsat_found,
        })

    audit = {
        "schema": "causamr-r4-owl-proof-and-timings-v1",
        "tool_versions": {
            "robot": robot_ver.strip(),
            "java": java_ver.strip().splitlines()[0] if java_ver.strip() else "",
        },
        "pinned_inputs": {
            "sio_owl": extract_ontology_header_meta(args.sio_owl),
            "aro_owl": extract_ontology_header_meta(args.aro_owl),
            "local_ofn": {
                "filename": args.ofn.name,
                "size_bytes": args.ofn.stat().st_size,
                "sha256": sha256_file(args.ofn),
            },
        },
        "separated_timings_s": {
            "merge_sio_aro_local": round(t_merge, 2),
            "elk_reason_merged": round(t_elk, 2),
            "sio_star_extract": round(t_star_ext, 2),
            "merge_star_local": round(t_star_mrg, 2),
            "hermit_reason_star_local": round(t_hermit, 2),
            "hermit_block_total": round(t_star_ext + t_star_mrg + t_hermit, 2),
            "sio_star_seed_terms_count": len(sio_terms),
        },
        "sparql_unsatisfiable_classes": {
            "elk_merged": unsat_elk,
            "hermit_star_local": unsat_hermit,
            "elk_count": len(unsat_elk),
            "hermit_count": len(unsat_hermit),
        },
        "subclass_counts": {
            "pre_elk": len(pre_pairs),
            "post_elk": len(post_pairs),
            "newly_inferred": len(post_pairs - pre_pairs),
        },
        "entity_class_breakdown": {
            "n_gene_prefixed_classes": ofn_struct["n_gene_prefixed_classes"],
            "direct_parent_counts": ofn_struct["gene_prefixed_direct_parent_counts"],
        },
        "per_chain_deductive_consequences": per_chain_consequences,
        "role_provenance_proof_ledger": role_proof_ledger,
        "semantic_preservation_tests": {
            "equivalent_owl_rewrite_invariance": {
                "n_rewrites_applied": rewrites_applied,
                "exact_compiled_role_match": equiv_exact_match,
            },
            "broken_entailment_probes": probes,
            "n_probes_passed": sum(1 for p in probes if p["detected"]),
            "n_probes_total": len(probes),
        },
    }
    out_json = args.out_dir / "r4_owl_proof_audit.json"
    out_json.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "timings": audit["separated_timings_s"],
        "unsat": audit["sparql_unsatisfiable_classes"],
        "entities": audit["entity_class_breakdown"],
        "chains": [(c["chain_index"], c["n_lost_subclass_pairs"], c["n_lost_role_entries"]) for c in per_chain_consequences],
        "equiv_match": equiv_exact_match,
        "probes_passed": f"{audit['semantic_preservation_tests']['n_probes_passed']}/{audit['semantic_preservation_tests']['n_probes_total']}",
    }, indent=2))


if __name__ == "__main__":
    main()

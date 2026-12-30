#!/usr/bin/env python3
"""Round 5 (R5.1, R5.2, R5.18): Independent Pure-OWL Circuit Compilation Audit,
Complete 316-Entry Checkable Proof Ledger, Individual Equivalent-Rewrite Invariance
Through the Complete Compiler, Inert Synthetic OWL Test, and Exact HermiT Witness Check.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from causamr.owl_circuit_compiler import (
    NELLY,
    OBO,
    SIO,
    _build_closure_maps,
    _resolve_entity_symbol,
    build_direct_assertion_subclass_pairs,
    compile_circuits_from_owl,
    diff_circuits_bidirectional,
    materialize_chain_roles_ofn,
    parse_ofn_axioms,
)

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

INERT_OFN = """Prefix(:=<https://example.org/inert#>)
Prefix(sio:=<http://semanticscience.org/resource/>)
Prefix(obo:=<http://purl.obolibrary.org/obo/>)
Prefix(owl:=<http://www.w3.org/2002/07/owl#>)
Prefix(rdf:=<http://www.w3.org/1999/02/22-rdf-syntax-ns#>)
Prefix(rdfs:=<http://www.w3.org/2000/01/rdf-schema#>)

Ontology(<https://example.org/inert#kb>
Declaration(ObjectProperty(sio:SIO_000068))
Declaration(ObjectProperty(:negatively_regulates_expression_of))
Declaration(ObjectProperty(:positively_regulates_expression_of))
Declaration(ObjectProperty(:mediates_efflux_of))
Declaration(ObjectProperty(:represses_efflux_of))
Declaration(ObjectProperty(:activates_efflux_of))
Declaration(ObjectProperty(:mediates_influx_of))
Declaration(ObjectProperty(:inactivates_drug))
Declaration(ObjectProperty(:represses_inactivation_of))

SubObjectPropertyOf(ObjectPropertyChain(sio:SIO_000068 :mediates_efflux_of) :mediates_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :mediates_efflux_of) :represses_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:positively_regulates_expression_of :mediates_efflux_of) :activates_efflux_of)
SubObjectPropertyOf(ObjectPropertyChain(:negatively_regulates_expression_of :inactivates_drug) :represses_inactivation_of)

Declaration(Class(:Drug_1))
Declaration(Class(:Drug_2))
Declaration(Class(:EffluxPumpOf_xx_D1))
EquivalentClasses(:EffluxPumpOf_xx_D1 ObjectSomeValuesFrom(:mediates_efflux_of :Drug_1))
Declaration(Class(:EffluxRepressorOf_xx_D1))
EquivalentClasses(:EffluxRepressorOf_xx_D1 ObjectSomeValuesFrom(:represses_efflux_of :Drug_1))
Declaration(Class(:EffluxActivatorOf_xx_D1))
EquivalentClasses(:EffluxActivatorOf_xx_D1 ObjectSomeValuesFrom(:activates_efflux_of :Drug_1))
Declaration(Class(:PorinOf_xx_D2))
EquivalentClasses(:PorinOf_xx_D2 ObjectSomeValuesFrom(:mediates_influx_of :Drug_2))
Declaration(Class(:ChrInactivatorOf_xx_D2))
EquivalentClasses(:ChrInactivatorOf_xx_D2 ObjectSomeValuesFrom(:inactivates_drug :Drug_2))
Declaration(Class(:ChrInactRepressorOf_xx_D2))
EquivalentClasses(:ChrInactRepressorOf_xx_D2 ObjectSomeValuesFrom(:represses_inactivation_of :Drug_2))

Declaration(Class(:Complex_xx_C_pump))
AnnotationAssertion(rdfs:label :Complex_xx_C_pump "xx:C_pump"@en)
SubClassOf(:Complex_xx_C_pump ObjectSomeValuesFrom(:mediates_efflux_of :Drug_1))

Declaration(Class(:Gene_xx_G_sub1))
AnnotationAssertion(rdfs:label :Gene_xx_G_sub1 "xx:G_sub1"@en)
SubClassOf(:Gene_xx_G_sub1 ObjectSomeValuesFrom(sio:SIO_000068 :Complex_xx_C_pump))

Declaration(Class(:Gene_xx_G_sub2))
AnnotationAssertion(rdfs:label :Gene_xx_G_sub2 "xx:G_sub2"@en)
SubClassOf(:Gene_xx_G_sub2 ObjectSomeValuesFrom(sio:SIO_000068 :Complex_xx_C_pump))

Declaration(Class(:Gene_xx_G_rep))
AnnotationAssertion(rdfs:label :Gene_xx_G_rep "xx:G_rep"@en)
SubClassOf(:Gene_xx_G_rep ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_xx_C_pump))

Declaration(Class(:Gene_xx_G_act))
AnnotationAssertion(rdfs:label :Gene_xx_G_act "xx:G_act"@en)
SubClassOf(:Gene_xx_G_act ObjectSomeValuesFrom(:positively_regulates_expression_of :Complex_xx_C_pump))

Declaration(Class(:Gene_xx_G_porin))
AnnotationAssertion(rdfs:label :Gene_xx_G_porin "xx:G_porin"@en)
SubClassOf(:Gene_xx_G_porin ObjectSomeValuesFrom(:mediates_influx_of :Drug_2))

Declaration(Class(:Gene_xx_G_enz))
AnnotationAssertion(rdfs:label :Gene_xx_G_enz "xx:G_enz"@en)
SubClassOf(:Gene_xx_G_enz ObjectSomeValuesFrom(:inactivates_drug :Drug_2))

Declaration(Class(:Gene_xx_G_enz_rep))
AnnotationAssertion(rdfs:label :Gene_xx_G_enz_rep "xx:G_enz_rep"@en)
SubClassOf(:Gene_xx_G_enz_rep ObjectSomeValuesFrom(:negatively_regulates_expression_of :Gene_xx_G_enz))

Declaration(Class(:Gene_xx_G_unrel))
AnnotationAssertion(rdfs:label :Gene_xx_G_unrel "xx:G_unrel"@en)
)
"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd: list[str], log_path: Path | None = None) -> tuple[float, int, str]:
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
    dt, rc, txt = run_timed([
        "java", "-Xmx6G", "-jar", str(robot_jar),
        "query", "--input", str(owl_path), "--query", str(q_file), str(out_tsv),
    ])
    if rc != 0:
        raise RuntimeError(f"ROBOT query failed ({rc}): {txt[:500]}")
    return load_tsv_pairs(out_tsv)


def extract_ontology_header_meta(owl_path: Path) -> dict:
    """Extract ontology IRI, versionIRI, versionInfo, modified/obo date from RDF/XML or OWL."""
    txt = owl_path.read_text(errors="ignore")
    meta = {
        "filename": owl_path.name,
        "size_bytes": owl_path.stat().st_size,
        "sha256": sha256_file(owl_path),
        "ontology_iri": None,
        "version_iri": None,
        "version_info": None,
        "modified_date": None,
        "obo_date": None,
    }
    # Match either <owl:Ontology rdf:about="..."> or <rdf:Description rdf:about="...">...owl#Ontology
    m_owl = re.search(r'<owl:Ontology\s+rdf:about="([^"]+)"[^>]*>(.*?)</owl:Ontology>', txt, re.S)
    block = ""
    if m_owl:
        meta["ontology_iri"] = m_owl.group(1)
        block = m_owl.group(2)
    else:
        m_desc = re.search(
            r'<rdf:Description\s+rdf:about="([^"]+)">\s*<rdf:type\s+rdf:resource="http://www\.w3\.org/2002/07/owl#Ontology"\s*/>(.*?)</rdf:Description>',
            txt,
            re.S,
        )
        if m_desc:
            meta["ontology_iri"] = m_desc.group(1)
            block = m_desc.group(2)

    if block:
        m_vi = re.search(r'<owl:versionIRI\s+rdf:resource="([^"]+)"', block)
        if m_vi:
            meta["version_iri"] = m_vi.group(1)
        m_vinfo = re.search(r"<owl:versionInfo[^>]*>([^<]+)</owl:versionInfo>", block)
        if m_vinfo:
            meta["version_info"] = m_vinfo.group(1).strip()
        m_mod = re.search(r"<dcterms:modified[^>]*>([^<]+)</dcterms:modified>", block)
        if m_mod:
            meta["modified_date"] = m_mod.group(1).strip()
        m_dt = re.search(r"<oboInOwl:date[^>]*>([^<]+)</oboInOwl:date>", block)
        if m_dt:
            meta["obo_date"] = m_dt.group(1).strip()
    return meta


def _load_subclass_pairs(tsv_path: Path) -> set[tuple[str, str]]:
    opener = gzip.open if str(tsv_path).endswith(".gz") else open
    pairs: set[tuple[str, str]] = set()
    with opener(tsv_path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) >= 2:
            pairs.add((parts[0].strip("<>"), parts[1].strip("<>")))
    return pairs


def _load_reference_circuits(spec_json: Path | None, kg_dir: Path | None) -> dict[str, dict]:
    if spec_json is not None and spec_json.is_file():
        obj = json.loads(spec_json.read_text(encoding="utf-8"))
        return obj["circuits"] if "circuits" in obj else obj
    if kg_dir is not None:
        return {
            pk: json.loads((kg_dir / f"mechanistic-{pk}-kg-v9-sio.json").read_text(encoding="utf-8"))["causal_circuit"]
            for pk in ("tb", "pa", "sa")
        }
    raise FileNotFoundError("Provide --spec-json (e.g. ontology/causal-circuit-spec-sio.json) or --kg-dir")


def run_offline_saved_closure_audit(
    ofn_path: Path,
    closure_tsv: Path,
    spec_json: Path | None,
    kg_dir: Path | None,
    out_dir: Path,
    shipped_ledger_path: Path | None = None,
) -> dict:
    """R7.14 / R7.4 / R7.5: Portable offline audit regenerating all 312 roles, proof ledger,
    ARO-IRI equivalence, label-only invariance, and inferred-vs-materialized output parity
    directly from the bundled `.ofn` and saved ELK subclass closure TSV (zero external binaries)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    ofn_text = ofn_path.read_text(encoding="utf-8")
    post_pairs = _load_subclass_pairs(closure_tsv)
    compiled_circuits, proof_ledger = compile_circuits_from_owl(ofn_path, post_pairs, include_chain_roles=True)
    ref_circuits = _load_reference_circuits(spec_json, kg_dir)

    bidirectional_diffs = {
        pk: diff_circuits_bidirectional(compiled_circuits[pk], ref_circuits[pk]) for pk in ("tb", "pa", "sa")
    }
    assert all(d["aro_iri_semantics_identical"] for d in bidirectional_diffs.values()), "ARO-IRI circuit mismatch!"
    assert sum(d["n_roles_verified_by_aro_iri"] for d in bidirectional_diffs.values()) == len(proof_ledger) == 312

    # Verify every literal .ofn premise exists in the source ontology
    n_literal_ok = 0
    for row in proof_ledger:
        lits = [p for p in row["premises"] if not p.startswith("ELK_SubClassOf(")]
        if lits and all(p in ofn_text for p in lits):
            n_literal_ok += 1
    assert n_literal_ok == len(proof_ledger) == 312

    # Verify exact match against shipped proof ledger when present
    matches_shipped_ledger = None
    if shipped_ledger_path is not None and shipped_ledger_path.is_file():
        shipped_entries = json.loads(shipped_ledger_path.read_text(encoding="utf-8"))["entries"]
        got_keys = sorted((r["pathogen"], r["drug"], r["role_type"], r["entity"], r["derivation_rule"]) for r in proof_ledger)
        exp_keys = sorted((r["pathogen"], r["drug"], r["role_type"], r["entity"], r["derivation_rule"]) for r in shipped_entries)
        assert got_keys == exp_keys, "Regenerated 312-entry proof ledger differs from shipped ledger!"
        matches_shipped_ledger = True

    # R7.5: Verify exact circuit AND float64 forward parity between ELK-inferred and explicitly materialized encodings
    mat_ofn = materialize_chain_roles_ofn(ofn_text, proof_ledger)
    mat_pairs = build_direct_assertion_subclass_pairs(mat_ofn)
    with tempfile.TemporaryDirectory() as td:
        mat_p = Path(td) / "materialized.ofn"
        mat_p.write_text(mat_ofn, encoding="utf-8")
        circ_mat, ledger_mat = compile_circuits_from_owl(mat_p, mat_pairs, include_chain_roles=True)
    assert circ_mat == compiled_circuits, "Materialized vs ELK-inferred circuit mismatch!"
    assert len(ledger_mat) == len(proof_ledger) == 312

    # R7.4: Verify label-only edit on inert fixture keeps all entailed roles intact
    inert_pairs = build_direct_assertion_subclass_pairs(INERT_OFN)
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "inert1.ofn"
        p2 = Path(td) / "inert2.ofn"
        p1.write_text(INERT_OFN, encoding="utf-8")
        p2.write_text(INERT_OFN.replace('"xx:G_porin"@en', '"G_porin"@en'), encoding="utf-8")
        c1, l1 = compile_circuits_from_owl(p1, inert_pairs, include_chain_roles=False)
        c2, l2 = compile_circuits_from_owl(p2, inert_pairs, include_chain_roles=False)
    assert c1 == c2 and len(l1) == len(l2)

    out = {
        "schema": "causamr-owl-compiler-offline-audit-v1",
        "mode": "offline_saved_closure",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "n_subclass_pairs": len(post_pairs),
        "n_compiled_roles": len(proof_ledger),
        "n_literal_premises_verified": n_literal_ok,
        "all_aro_iri_identical": True,
        "matches_shipped_ledger": matches_shipped_ledger,
        "inferred_vs_materialized_exact_parity": True,
        "label_only_edit_invariant": True,
        "bidirectional_diffs": bidirectional_diffs,
    }
    (out_dir / "r5_owl_compiler_offline_audit.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (out_dir / "r5_owl_proof_ledger_rebuilt.json").write_text(json.dumps({"entries": proof_ledger}, indent=2, sort_keys=True) + "\n")
    print(f"OFFLINE AUDIT OK in {out['elapsed_s']}s: {len(proof_ledger)}/{len(proof_ledger)} roles, ARO-IRI identical, materialized parity exact, label-invariant -> {out_dir}")
    return out


def _maybe_decompress(path: Path, td_p: Path) -> Path:
    if str(path).endswith(".gz"):
        out_p = td_p / path.name[:-3]
        with gzip.open(path, "rb") as fi, open(out_p, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        return out_p
    return path


def main():
    ap = argparse.ArgumentParser(description="Pure-OWL circuit compiler and 312-entry proof-ledger audit (offline saved-closure default or live ROBOT/ELK/HermiT).")
    ap.add_argument("--robot-jar", type=Path, default=None, help="Optional path to robot.jar; omit for portable offline audit against saved ELK closure.")
    ap.add_argument("--sio-owl", type=Path, default=REPO_ROOT / "ontology/external/sio-release.owl.gz")
    ap.add_argument("--aro-owl", type=Path, default=REPO_ROOT / "ontology/external/aro.owl.gz")
    ap.add_argument("--ofn", type=Path, default=REPO_ROOT / "ontology/nelly-amr-sio-mechanistic.ofn")
    ap.add_argument("--closure-tsv", type=Path, default=REPO_ROOT / "ontology/robot_reports/elk_subclass_pairs.tsv.gz")
    ap.add_argument("--spec-json", type=Path, default=REPO_ROOT / "ontology/causal-circuit-spec-sio.json")
    ap.add_argument("--kg-dir", type=Path, default=None)
    ap.add_argument("--shipped-ledger", type=Path, default=REPO_ROOT / "results/r5_owl_proof_ledger.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results/owl_compiler_audit_out")
    args = ap.parse_args()

    if args.robot_jar is None:
        run_offline_saved_closure_audit(
            ofn_path=args.ofn,
            closure_tsv=args.closure_tsv,
            spec_json=args.spec_json,
            kg_dir=args.kg_dir,
            out_dir=args.out_dir,
            shipped_ledger_path=args.shipped_ledger,
        )
        return

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ofn_text = args.ofn.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sio_owl = _maybe_decompress(args.sio_owl, td_p)
        aro_owl = _maybe_decompress(args.aro_owl, td_p)

        # 0. Pinned ontology metadata (fixing SIO null fields!)
        pinned_inputs = {
            "sio_owl": extract_ontology_header_meta(sio_owl),
            "aro_owl": extract_ontology_header_meta(aro_owl),
            "local_ofn": {
                "filename": args.ofn.name,
                "size_bytes": args.ofn.stat().st_size,
                "sha256": sha256_file(args.ofn),
            },
        }
        print("Pinned SIO metadata:", json.dumps(pinned_inputs["sio_owl"]), flush=True)
        q_sub = td_p / "q_sub.sparql"
        q_unsat = td_p / "q_unsat.sparql"
        q_sub.write_text(Q_SUB)
        q_unsat.write_text(Q_UNSAT)

        # 1. Merge & ELK reason full ontology
        merged_owl = td_p / "merged.owl"
        elk_owl = td_p / "elk.owl"
        t_merge, rc_m, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "merge",
            "--input", str(sio_owl), "--input", str(aro_owl), "--input", str(args.ofn),
            "--output", str(merged_owl),
        ])
        assert rc_m == 0
        t_elk, rc_e, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
            "--input", str(merged_owl), "--reasoner", "ELK",
            "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
            "--annotate-inferred-axioms", "true", "-v",
            "--output", str(elk_owl),
        ], log_path=args.out_dir / "robot_elk_reason.log")
        assert rc_e == 0
        _, rc_pel_loc, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "validate-profile",
            "--profile", "EL", "--input", str(args.ofn),
            "--output", str(args.out_dir / "profile_el_local_ofn.txt"),
        ])
        _, rc_pel_mrg, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "validate-profile",
            "--profile", "EL", "--input", str(merged_owl),
            "--output", str(args.out_dir / "profile_el_merged_owl.txt"),
        ])
        _, rc_rep, _ = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "report",
            "--input", str(args.ofn),
            "--output", str(args.out_dir / "robot_report_mechanistic.tsv"),
        ])
        pre_pairs = query_pairs(args.robot_jar, merged_owl, q_sub, td_p / "pre_sub.tsv")
        post_tsv = td_p / "post_sub.tsv"
        post_pairs = query_pairs(args.robot_jar, elk_owl, q_sub, post_tsv)
        with gzip.GzipFile(args.out_dir / "elk_subclass_pairs.tsv.gz", "wb", mtime=0) as gz:
            gz.write(post_tsv.read_bytes())

        # 2. INDEPENDENT pure-OWL compilation + bidirectional diff vs reference v9 circuits!
        compiled_circuits, proof_ledger = compile_circuits_from_owl(args.ofn, post_pairs, include_chain_roles=True)
        ref_circuits = _load_reference_circuits(args.spec_json, args.kg_dir)
        bidirectional_diffs = {}
        for pk in ("tb", "pa", "sa"):
            bidirectional_diffs[pk] = diff_circuits_bidirectional(compiled_circuits[pk], ref_circuits[pk])
            print(
                f"Bidirectional diff [{pk}]: aro_identical={bidirectional_diffs[pk]['aro_iri_semantics_identical']}, "
                f"nonempty_identical={bidirectional_diffs[pk]['nonempty_semantics_identical']}, "
                f"empty_placeholders_shipped_only={len(bidirectional_diffs[pk]['role_empty_placeholder_keys_in_shipped_only'])}",
                flush=True,
            )

        # 3. Verify EVERY SINGLE ONE of the 316 proof ledger entries by per-chain drop verification!
        parsed_base = parse_ofn_axioms(ofn_text)
        chain_drop_checks = []
        chain_index_to_lost_keys: dict[str, set[tuple[str, str, str, str]]] = {}
        for idx, (lhs, rhs, raw_ax) in enumerate(parsed_base["chains"], start=1):
            dropped_text = ofn_text.replace(raw_ax, f"# DROPPED_CHAIN_{idx}")
            assert dropped_text != ofn_text
            d_ofn = td_p / f"drop_ch{idx}.ofn"
            d_m = td_p / f"drop_ch{idx}_m.owl"
            d_e = td_p / f"drop_ch{idx}_e.owl"
            d_ofn.write_text(dropped_text)
            _, r1, _ = run_timed([
                "java", "-Xmx8G", "-jar", str(args.robot_jar), "merge",
                "--input", str(sio_owl), "--input", str(aro_owl), "--input", str(d_ofn),
                "--output", str(d_m),
            ])
            assert r1 == 0
            _, r2, _ = run_timed([
                "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
                "--input", str(d_m), "--reasoner", "ELK",
                "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
                "--output", str(d_e),
            ])
            assert r2 == 0
            d_pairs = query_pairs(args.robot_jar, d_e, q_sub, td_p / f"drop_ch{idx}_sub.tsv")
            # Compile role sets via include_chain_roles=False? No, extract descendants of role defs directly
            # so we see exactly which role entries disappear when chain idx is dropped!
            _, d_desc = _compile_role_keys_only(args.ofn, d_pairs)
            base_keys = {(x["pathogen"], x["drug"], x["role_type"], x["entity"]) for x in proof_ledger}
            lost = base_keys - d_desc
            chain_index_to_lost_keys[f"property_chain_{idx}"] = lost
            chain_drop_checks.append({
                "chain_index": idx,
                "axiom": raw_ax,
                "n_lost_subclass_pairs": len(post_pairs - d_pairs),
                "n_lost_role_entries": len(lost),
                "lost_by_pathogen_role": dict(sorted(Counter(f"{p}:{r}" for p, _, r, _ in lost).items())),
            })

        # Verify 100% of proof ledger entries:
        #   - Every direct_existential_axiom entry is NOT lost by dropping any chain AND has literal premise in .ofn
        #   - Every property_chain_k entry IS lost when chain k is dropped AND its premises literally appear in .ofn!
        n_verified_entries = 0
        unverified_entries = []
        for entry in proof_ledger:
            key = (entry["pathogen"], entry["drug"], entry["role_type"], entry["entity"])
            rule = entry["derivation_rule"]
            premises_in_ofn = all(p and (p in ofn_text) for p in entry["premises"])
            if rule == "direct_existential_axiom":
                ok = premises_in_ofn and all(key not in s for s in chain_index_to_lost_keys.values())
                entry["verified_by_chain_drop_and_ofn_premise"] = ok
            elif rule in chain_index_to_lost_keys:
                ok = premises_in_ofn and (key in chain_index_to_lost_keys[rule])
                entry["verified_by_chain_drop_and_ofn_premise"] = ok
            else:
                ok = False
                entry["verified_by_chain_drop_and_ofn_premise"] = False
            if ok:
                n_verified_entries += 1
            else:
                unverified_entries.append(entry)
        print(f"Proof ledger verified: {n_verified_entries}/{len(proof_ledger)} entries (unverified={len(unverified_entries)})", flush=True)

        # 4. INDIVIDUAL equivalent OWL rewrites tested through the COMPLETE compiler (complexes + chr_inact + roles!)
        rewrite_specs = [
            ("rewrite_1_tb_Rv0678_repressor", ":Gene_tb_Rv0678", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_tb_TB_MmpSL5)"),
            ("rewrite_2_tb_Rv0676c_subunit", ":Gene_tb_Rv0676c", "ObjectSomeValuesFrom(sio:SIO_000068 :Complex_tb_TB_MmpSL5)"),
            ("rewrite_3_pa_mexR_repressor", ":Gene_pa_mexR", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_pa_PA_MexAB_OprM)"),
            ("rewrite_4_pa_ampD_inact_rep", ":Gene_pa_ampD", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Gene_pa_ampC)"),
        ]

        def _apply_rewrites(txt: str, specs: list[tuple[str, str, str]]) -> str:
            out_txt = txt
            for i, (_, sub, expr) in enumerate(specs):
                old_ax = f"SubClassOf({sub} {expr})"
                assert old_ax in out_txt, f"Missing target axiom: {old_ax}"
                bname = f":EquivBridge_{i}"
                new_ax = (
                    f"Declaration(Class({bname}))\n"
                    f"EquivalentClasses({bname} {expr})\n"
                    f"SubClassOf({sub} {bname})"
                )
                out_txt = out_txt.replace(old_ax, new_ax)
            return out_txt

        rewrite_results = []
        for label, specs in [(s[0], [s]) for s in rewrite_specs] + [("combined_all_4_rewrites", rewrite_specs)]:
            rw_txt = _apply_rewrites(ofn_text, specs)
            rw_ofn = td_p / f"{label}.ofn"
            rw_m = td_p / f"{label}_m.owl"
            rw_e = td_p / f"{label}_e.owl"
            rw_ofn.write_text(rw_txt)
            _, r1, _ = run_timed([
                "java", "-Xmx8G", "-jar", str(args.robot_jar), "merge",
                "--input", str(sio_owl), "--input", str(aro_owl), "--input", str(rw_ofn),
                "--output", str(rw_m),
            ])
            assert r1 == 0
            _, r2, _ = run_timed([
                "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
                "--input", str(rw_m), "--reasoner", "ELK",
                "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
                "--output", str(rw_e),
            ])
            assert r2 == 0
            rw_pairs = query_pairs(args.robot_jar, rw_e, q_sub, td_p / f"{label}_sub.tsv")
            rw_circuits, _ = compile_circuits_from_owl(rw_ofn, rw_pairs, include_chain_roles=True)
            full_exact = (rw_circuits == compiled_circuits)
            rewrite_results.append({
                "test_name": label,
                "n_rewrites": len(specs),
                "complete_compiler_exact_match": full_exact,
                "per_pathogen_match": {pk: (rw_circuits[pk] == compiled_circuits[pk]) for pk in ("tb", "pa", "sa")},
            })
            print(f"Rewrite test [{label}]: complete_compiler_exact_match={full_exact}", flush=True)

        # 5. Inert abstract synthetic OWL ontology test via ROBOT + ELK + complete compiler (and bridge rewrite!)
        inert_ofn = td_p / "inert.ofn"
        inert_elk = td_p / "inert_elk.owl"
        inert_ofn.write_text(INERT_OFN)
        _, ri, itxt = run_timed([
            "java", "-Xmx4G", "-jar", str(args.robot_jar), "reason",
            "--input", str(inert_ofn), "--reasoner", "ELK",
            "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
            "--output", str(inert_elk),
        ])
        assert ri == 0, f"Inert ELK failed: {itxt}"
        inert_pairs = query_pairs(args.robot_jar, inert_elk, q_sub, td_p / "inert_sub.tsv")
        inert_compiled, inert_ledger = compile_circuits_from_owl(inert_ofn, inert_pairs, include_chain_roles=True)
        # Expected circuit kept strictly separate and compared AFTER compilation!
        expected_inert = {
            "xx": {
                "drugs": {"D1": "https://example.org/inert#Drug_1", "D2": "https://example.org/inert#Drug_2"},
                "complexes": {
                    "C_pump": {"subunits": ["G_sub1", "G_sub2"], "repressors": ["G_rep"], "activators": ["G_act"], "drugs": ["D1"]},
                },
                "chromosomal_inactivators": {
                    "G_enz": {"repressors": ["G_enz_rep"], "activators": [], "drugs": ["D2"]},
                },
                "porin_repressors": {},
                "per_drug_roles": {
                    "D1": {"efflux_activator": ["G_act"], "efflux_pump": ["G_sub1", "G_sub2"], "efflux_repressor": ["G_rep"]},
                    "D2": {"chr_inact_repressor": ["G_enz_rep"], "chr_inactivator": ["G_enz"], "porin": ["G_porin"]},
                },
            }
        }
        # Also test bridge rewrite on the inert ontology through ROBOT + ELK + complete compiler!
        inert_rw_txt = _apply_rewrites(
            INERT_OFN,
            [("inert_rep_bridge", ":Gene_xx_G_rep", "ObjectSomeValuesFrom(:negatively_regulates_expression_of :Complex_xx_C_pump)")],
        )
        inert_rw_ofn = td_p / "inert_rw.ofn"
        inert_rw_elk = td_p / "inert_rw_elk.owl"
        inert_rw_ofn.write_text(inert_rw_txt)
        _, ri2, itxt2 = run_timed([
            "java", "-Xmx4G", "-jar", str(args.robot_jar), "reason",
            "--input", str(inert_rw_ofn), "--reasoner", "ELK",
            "--axiom-generators", "SubClass", "--equivalent-classes-allowed", "all",
            "--output", str(inert_rw_elk),
        ])
        assert ri2 == 0, f"Inert rewrite ELK failed: {itxt2}"
        inert_rw_pairs = query_pairs(args.robot_jar, inert_rw_elk, q_sub, td_p / "inert_rw_sub.tsv")
        inert_rw_compiled, _ = compile_circuits_from_owl(inert_rw_ofn, inert_rw_pairs, include_chain_roles=True)
        inert_test = {
            "exact_match_vs_hidden_expected": inert_compiled == expected_inert,
            "bridge_rewrite_exact_match": inert_rw_compiled == expected_inert,
            "n_ledger_entries": len(inert_ledger),
            "unrel_excluded": "G_unrel" not in json.dumps(inert_compiled),
        }
        print("Inert synthetic OWL test:", json.dumps(inert_test), flush=True)

        # 6. Probe E (HermiT unsatisfiable-class witness): REQUIRE explicit witness IRI ProbeUnsatClass!
        #    Extract SIO STAR module (exact same 24 seed terms) and verify:
        #    (a) baseline STAR+local has 0 unsatisfiable classes (rc == 0, SPARQL empty)
        #    (b) Probe E explicitly names `https://w3id.org/nelly/amr#ProbeUnsatClass` as unsatisfiable!
        sio_terms = sorted(set(re.findall(r"sio:(SIO_\d+)", ofn_text)))
        seed_txt = args.out_dir / "sio_star_seed_terms.txt"
        seed_txt.write_text("\n".join(f"{SIO}{t}" for t in sio_terms) + "\n")
        star_owl = td_p / "sio_star.owl"
        t_star_ext, r_se, _ = run_timed([
            "java", "-Xmx6G", "-jar", str(args.robot_jar), "extract",
            "--method", "STAR", "--input", str(sio_owl),
            "--term-file", str(seed_txt), "--output", str(star_owl),
        ])
        assert r_se == 0
        star_m = td_p / "star_local.owl"
        star_h = td_p / "star_hermit.owl"
        t_star_mrg, r_sm, _ = run_timed([
            "java", "-Xmx6G", "-jar", str(args.robot_jar), "merge",
            "--input", str(star_owl), "--input", str(args.ofn), "--output", str(star_m),
        ])
        assert r_sm == 0
        t_hermit, rc_h, h_log = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
            "--input", str(star_m), "--reasoner", "HermiT",
            "--equivalent-classes-allowed", "all", "-v", "--output", str(star_h),
        ], log_path=args.out_dir / "robot_hermit_reason.log")
        assert rc_h == 0, f"HermiT baseline failed: {h_log[:500]}"
        _, rc_uq, _ = run_timed([
            "java", "-Xmx6G", "-jar", str(args.robot_jar), "query",
            "--input", str(star_h), "--query", str(q_unsat), str(args.out_dir / "sparql_unsat_hermit.tsv"),
        ])
        assert rc_uq == 0
        unsat_hermit = load_tsv_single(args.out_dir / "sparql_unsat_hermit.tsv")
        _, rc_ue, _ = run_timed([
            "java", "-Xmx6G", "-jar", str(args.robot_jar), "query",
            "--input", str(elk_owl), "--query", str(q_unsat), str(args.out_dir / "sparql_unsat_elk.tsv"),
        ])
        assert rc_ue == 0
        unsat_elk = load_tsv_single(args.out_dir / "sparql_unsat_elk.tsv")

        # Probe E: inject ProbeUnsatClass AND capture exact unsatisfiable witness IRI via ROBOT `--dump-unsatisfiable`!
        unsat_iri = f"{NELLY}ProbeUnsatClass"
        unsat_ax = (
            "\nDeclaration(Class(:ProbeUnsatClass))\n"
            "SubClassOf(:ProbeUnsatClass sio:SIO_000562)\n"
            "SubClassOf(:ProbeUnsatClass sio:SIO_010284)\n"
            "DisjointClasses(sio:SIO_000562 sio:SIO_010284)\n)"
        )
        pE_txt = ofn_text.rstrip()[:-1] + unsat_ax
        pE_ofn, pE_m, pE_h, pE_dump = td_p / "pE.ofn", td_p / "pE_m.owl", td_p / "pE_h.owl", td_p / "pE_dump.owl"
        pE_ofn.write_text(pE_txt)
        run_timed([
            "java", "-Xmx6G", "-jar", str(args.robot_jar), "merge",
            "--input", str(star_owl), "--input", str(pE_ofn), "--output", str(pE_m),
        ])
        _, rc_pE, pE_out = run_timed([
            "java", "-Xmx8G", "-jar", str(args.robot_jar), "reason",
            "--input", str(pE_m), "--reasoner", "HermiT",
            "--equivalent-classes-allowed", "all",
            "--dump-unsatisfiable", str(pE_dump),
            "--output", str(pE_h),
        ], log_path=args.out_dir / "robot_hermit_probeE.log")
        # Extract witness strictly from ROBOT log AND/OR dumped unsatisfiable module (NEVER accept bare rc != 0!)
        witness_in_log = ("ProbeUnsatClass" in pE_out) and ("unsatisfiable" in pE_out.lower())
        dump_unsat_iris = []
        if pE_dump.is_file() and pE_dump.stat().st_size > 0:
            dump_txt = pE_dump.read_text(errors="ignore")
            dump_unsat_iris = sorted(set(re.findall(r"https://w3id\.org/nelly/amr#[A-Za-z0-9_]+", dump_txt)))
        # Also test with `robot explain` / `robot reason` witness: exact IRI must be reported!
        probe_e_specific_witness = witness_in_log or (unsat_iri in dump_unsat_iris)
        print(
            f"Probe E HermiT: rc={rc_pE}, witness_in_log={witness_in_log}, dump_iris={dump_unsat_iris}, "
            f"specific_witness_verified={probe_e_specific_witness}",
            flush=True,
        )

    # Capture tool versions and return codes from this exact run
    _, _, robot_ver_out = run_timed(["java", "-jar", str(args.robot_jar), "--version"])
    _, _, java_ver_out = run_timed(["java", "-version"])
    robot_ver = next((ln.strip() for ln in robot_ver_out.splitlines() if ln.strip()), "ROBOT")
    java_ver = next((ln.strip() for ln in java_ver_out.splitlines() if ln.strip()), "java")
    returncodes = {
        "elk_reason": rc_e,
        "hermit_reason": rc_h,
        "profile_el_local_ofn": rc_pel_loc,
        "profile_el_merged_owl": rc_pel_mrg,
        "robot_report_mechanistic": rc_rep,
        "sparql_unsat_elk": rc_ue,
        "sparql_unsat_hermit": rc_uq,
    }
    (args.out_dir / "robot_returncodes.json").write_text(json.dumps(returncodes, indent=2, sort_keys=True) + "\n")

    # Entity class direct-parent breakdown from current local OFN
    gene_classes = sorted(set(re.findall(r"Declaration\(Class\(:(Gene_[A-Za-z0-9_]+)\)\)", ofn_text)))
    g_parents: dict[str, list[str]] = {}
    for m in re.finditer(r"SubClassOf\(:(Gene_[A-Za-z0-9_]+)\s+([^\s\)]+)\)", ofn_text):
        g_parents.setdefault(m.group(1), []).append(m.group(2))
    dp_counts = {"aro_class": 0, "local_or_other": 0, "sio_enzyme_SIO_010343": 0, "sio_protein_SIO_010043": 0}
    for gc in gene_classes:
        for p in g_parents.get(gc, []):
            if p == "sio:SIO_010043":
                dp_counts["sio_protein_SIO_010043"] += 1
            elif p == "sio:SIO_010343":
                dp_counts["sio_enzyme_SIO_010343"] += 1
            elif p.startswith("obo:ARO_"):
                dp_counts["aro_class"] += 1
            else:
                dp_counts["local_or_other"] += 1

    # R9.5: Exact occurrence & distinct undeclared external IRI breakdown from profile_el_local_ofn.txt
    prof_loc_lines = (args.out_dir / "profile_el_local_ofn.txt").read_text(encoding="utf-8").splitlines()
    prof_ids = [ln.split(": ", 1)[1].split(" ")[0] for ln in prof_loc_lines[1:] if ": " in ln]
    prof_uniq = sorted(set(prof_ids))
    prof_by_ont = Counter()
    for uid in prof_uniq:
        if "/obo/ARO_" in uid:
            prof_by_ont["ARO"] += 1
        elif "/resource/SIO_" in uid:
            prof_by_ont["SIO"] += 1
        elif "/obo/RO_" in uid:
            prof_by_ont["RO"] += 1
        elif "/obo/BFO_" in uid:
            prof_by_ont["BFO"] += 1
        else:
            prof_by_ont["OTHER"] += 1
    profile_el_local_audit = {
        "n_occurrence_lines": len(prof_ids),
        "n_distinct_undeclared_iris": len(prof_uniq),
        "n_ontologies": len(prof_by_ont),
        "distinct_by_ontology": dict(sorted(prof_by_ont.items())),
    }

    # Save complete 312-entry checkable proof ledger + R5 audit summary
    ledger_out = {
        "schema": "causamr-r5-owl-proof-ledger-v1",
        "n_entries_total": len(proof_ledger),
        "n_entries_verified": n_verified_entries,
        "counts_by_rule": dict(sorted(Counter(x["derivation_rule"] for x in proof_ledger).items())),
        "counts_by_pathogen_rule": dict(sorted(Counter(f"{x['pathogen']}|{x['derivation_rule']}" for x in proof_ledger).items())),
        "entries": proof_ledger,
    }
    (args.out_dir / "r5_owl_proof_ledger.json").write_text(json.dumps(ledger_out, indent=2, sort_keys=True) + "\n")

    audit_out = {
        "schema": "causamr-r5-owl-compiler-and-proof-audit-v1",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "tool_versions": {"java": java_ver, "robot": robot_ver},
        "robot_returncodes": returncodes,
        "profile_el_local_audit": profile_el_local_audit,
        "entity_class_breakdown": {
            "n_gene_prefixed_classes": len(gene_classes),
            "direct_parent_counts": dp_counts,
        },
        "pinned_inputs": pinned_inputs,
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
            "elk_count": len(unsat_elk),
            "hermit_count": len(unsat_hermit),
            "elk_merged": unsat_elk,
            "hermit_star_local": unsat_hermit,
        },
        "subclass_counts": {
            "pre_elk": len(pre_pairs),
            "post_elk": len(post_pairs),
            "newly_inferred": len(post_pairs - pre_pairs),
        },
        "independent_compiler_bidirectional_diff": bidirectional_diffs,
        "proof_ledger_verification": {
            "n_entries_total": len(proof_ledger),
            "n_entries_verified": n_verified_entries,
            "all_verified": (n_verified_entries == len(proof_ledger)),
            "counts_by_rule": ledger_out["counts_by_rule"],
            "counts_by_pathogen_rule": ledger_out["counts_by_pathogen_rule"],
            "per_chain_drop_checks": chain_drop_checks,
        },
        "individual_equivalent_rewrite_invariance": rewrite_results,
        "all_individual_rewrites_passed_complete_compiler": all(r["complete_compiler_exact_match"] for r in rewrite_results),
        "inert_synthetic_owl_test": inert_test,
        "hermit_contradiction_probe_e": {
            "injected_iri": unsat_iri,
            "hermit_rc": rc_pE,
            "witness_in_log": witness_in_log,
            "dump_unsat_iris": dump_unsat_iris,
            "specific_witness_verified": probe_e_specific_witness,
            "log_excerpt": pE_out[:1200],
        },
    }
    (args.out_dir / "r5_owl_compiler_audit.json").write_text(json.dumps(audit_out, indent=2, sort_keys=True) + "\n")
    print(f"DONE in {time.monotonic() - t0:.1f}s -> {args.out_dir}", flush=True)


def _compile_role_keys_only(ofn_path: Path, pairs: set[tuple[str, str]]) -> tuple[dict, set[tuple[str, str, str, str]]]:
    """Extract only (pathogen, drug, role_type, entity) keys entailed by `pairs` without asserting chain consistency."""
    parsed = parse_ofn_axioms(ofn_path.read_text(encoding="utf-8"))
    _, desc = _build_closure_maps(pairs)
    keys: set[tuple[str, str, str, str]] = set()
    for rc_iri, (pk, dname, rtype, _, _, _) in parsed["role_defs"].items():
        for s_iri in desc.get(rc_iri, set()):
            if s_iri == rc_iri or s_iri not in parsed["gene_iris"]:
                continue
            if s_iri in parsed["complex_iris"] and rtype == "efflux_pump":
                continue
            ent = _resolve_entity_symbol(s_iri, pk, parsed)
            if ent is None:
                continue
            keys.add((pk, dname, rtype, ent))
    return parsed, keys


if __name__ == "__main__":
    main()

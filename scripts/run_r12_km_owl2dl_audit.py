#!/usr/bin/env python3
"""Reproducible OWL 2 DL verification of the merged SIO + ARO + CausAMR ontology via `km`.

Supports two modes:
  1. Live OWL 2 DL reasoning (`--robot-jar /path/to/robot.jar` and `km` on PATH):
     - Decompresses bundled `ontology/external/{sio-release,aro}.owl.gz`,
     - Merges them with `ontology/nelly-amr-sio-mechanistic.ofn` via ROBOT and strips
       non-logical `AnnotationAssertion` axioms plus the two unused `dcterms:issued` /
       `dcterms:modified` header annotations and `Declaration(Datatype(xsd:date))`
       (0 logical axioms dropped),
     - Runs `km profile` and `km classify --lines` over the full merged OWL 2 DL
       ontology (`SRIQ(D)`, 19,773 logical axioms),
     - Checks bit-identical `compile_circuits_from_owl` output against the archived
       ELK subclass closure (`ontology/robot_reports/elk_subclass_pairs.tsv.gz`),
     - Injects the positive contradiction witness `ProbeUnsatClass`
       (`SubClassOf(:ProbeUnsatClass sio:SIO_000006)` and `sio:SIO_000776`) and verifies
       that `km` reports `UNSAT\\thttps://w3id.org/nelly/amr#ProbeUnsatClass`.
  2. Offline archive verification (`--verify-archived`, default when `--robot-jar` is omitted):
     - Cross-checks the bundled `ontology/robot_reports/km_profile.json`,
       `ontology/robot_reports/km_probeE.log`, `ontology/robot_reports/km_owl2dl_audit.json`,
       and `results/r12_km_owl2dl_audit.json` for internal consistency without external binaries.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from causamr.owl_circuit_compiler import compile_circuits_from_owl

PROBE_IRI = "https://w3id.org/nelly/amr#ProbeUnsatClass"
PROBE_AXIOMS = f"""
Declaration(Class(<{PROBE_IRI}>))
SubClassOf(<{PROBE_IRI}> sio:SIO_000006)
SubClassOf(<{PROBE_IRI}> sio:SIO_000776)
"""

STRIP_HEADER_RE = re.compile(
    r"Annotation\(dcterms:(?:issued|modified)|Declaration\(Datatype\(xsd:date\)\)"
)


def load_elk_pairs(gz_path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            ps = [tok.strip().strip("<>") for tok in line.rstrip("\n").split("\t")]
            if len(ps) >= 2 and ps[0].startswith("http") and ps[1].startswith("http"):
                pairs.add((ps[0], ps[1]))
    return pairs


def parse_ofn_prefixes(ofn_path: Path) -> dict[str, str]:
    prefixes: dict[str, str] = {}
    with ofn_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 200:
                break
            m = re.match(r"Prefix\(([^:=]*):=<([^>]+)>\)", line.strip())
            if m:
                prefixes[m.group(1)] = m.group(2)
    return prefixes


def expand_iri(iri: str, prefixes: dict[str, str]) -> str:
    iri = iri.strip()
    if iri.startswith("<") and iri.endswith(">"):
        return iri[1:-1]
    if iri.startswith("http://") or iri.startswith("https://"):
        return iri
    if ":" in iri:
        p, rest = iri.split(":", 1)
        if p in prefixes:
            return prefixes[p] + rest
    return iri


def strip_unused_header_dates(in_ofn: Path, out_ofn: Path) -> int:
    """Remove unused dcterms:issued/modified header annotations and xsd:date declaration."""
    kept: list[str] = []
    removed = 0
    for line in in_ofn.read_text(encoding="utf-8").splitlines():
        if STRIP_HEADER_RE.search(line):
            removed += 1
            continue
        kept.append(line)
    out_ofn.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return removed


def parse_km_classify_lines(
    lines: list[str], prefixes: dict[str, str]
) -> tuple[bool, int | None, list[str], set[tuple[str, str]]]:
    consistent = False
    dropped: int | None = None
    unsat: list[str] = []
    pairs: set[tuple[str, str]] = set()
    for line in lines:
        if line == "CONSISTENT 1":
            consistent = True
        elif line.startswith("DROPPED "):
            dropped = int(line.split()[1])
        elif line.startswith("UNSAT\t"):
            unsat.append(expand_iri(line.split("\t", 1)[1], prefixes))
        elif line.startswith("SUB\t"):
            _, a, b = line.split("\t", 2)
            pairs.add((expand_iri(a, prefixes), expand_iri(b, prefixes)))
    return consistent, dropped, unsat, pairs


def verify_archived(repo_root: Path) -> dict:
    rep_dir = repo_root / "ontology/robot_reports"
    res_audit_p = repo_root / "results/r12_km_owl2dl_audit.json"
    rep_audit_p = rep_dir / "km_owl2dl_audit.json"
    prof_p = rep_dir / "km_profile.json"
    probe_p = rep_dir / "km_probeE.log"

    res_audit = json.loads(res_audit_p.read_text(encoding="utf-8"))
    rep_audit = json.loads(rep_audit_p.read_text(encoding="utf-8"))
    prof = json.loads(prof_p.read_text(encoding="utf-8"))
    probe_lines = [ln.strip() for ln in probe_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert res_audit == rep_audit, "results/r12_km_owl2dl_audit.json differs from ontology/robot_reports/km_owl2dl_audit.json"
    src = prof["profile"]["source"]
    assert res_audit["expressivity"] == prof["profile"]["expressivity"]["code"]
    assert res_audit["logical_axioms"] == src["logical_axioms"]
    assert res_audit["tbox_axioms"] == src["tbox_axioms"]
    assert res_audit["rbox_axioms"] == src["rbox_axioms"]
    assert res_audit["declared_classes"] == src["declared_classes"]
    assert res_audit["declared_object_properties"] == src["declared_object_properties"]
    assert res_audit["consistent"] is True
    assert res_audit["dropped_axioms"] == 0
    assert res_audit["n_unsatisfiable_classes"] == 0
    assert res_audit["compiled_circuit_exact_match_with_elk"] is True
    assert res_audit["probe_unsat_detected"] is True
    assert res_audit["probe_unsat_lines"] == probe_lines
    assert f"UNSAT\t{PROBE_IRI}" in probe_lines

    # Also check bundled local ontology + ELK closure compiles cleanly
    ofn = repo_root / "ontology/nelly-amr-sio-mechanistic.ofn"
    elk_pairs = load_elk_pairs(rep_dir / "elk_subclass_pairs.tsv.gz")
    compiled, _ = compile_circuits_from_owl(ofn, elk_pairs)
    assert set(compiled.keys()) == {"sa", "tb", "pa"}
    print(
        f"Verified archived km OWL 2 DL audit: {res_audit['expressivity']}, "
        f"{res_audit['logical_axioms']:,} logical axioms, 0 dropped, 0 unsat, "
        f"{res_audit['n_entailed_subclass_pairs']:,} entailed pairs, ProbeUnsatClass detected."
    )
    return res_audit


def run_live_km_audit(
    *,
    repo_root: Path,
    robot_jar: Path,
    km_bin: str,
    java_xmx: str,
    out_audit: Path,
    out_reports_dir: Path | None,
) -> dict:
    sio_gz = repo_root / "ontology/external/sio-release.owl.gz"
    aro_gz = repo_root / "ontology/external/aro.owl.gz"
    local_ofn = repo_root / "ontology/nelly-amr-sio-mechanistic.ofn"
    elk_gz = repo_root / "ontology/robot_reports/elk_subclass_pairs.tsv.gz"

    with tempfile.TemporaryDirectory(prefix="causamr_km_dl_") as td:
        work = Path(td)
        sio_owl = work / "sio.owl"
        aro_owl = work / "aro.owl"
        with gzip.open(sio_gz, "rb") as fin, sio_owl.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        with gzip.open(aro_gz, "rb") as fin, aro_owl.open("wb") as fout:
            shutil.copyfileobj(fin, fout)

        merged_logical = work / "merged_logical.ofn"
        subprocess.run(
            [
                "java",
                f"-Xmx{java_xmx}",
                "-jar",
                str(robot_jar),
                "merge",
                "--input",
                str(sio_owl),
                "--input",
                str(aro_owl),
                "--input",
                str(local_ofn),
                "remove",
                "--axioms",
                "annotation",
                "convert",
                "--format",
                "ofn",
                "--output",
                str(merged_logical),
            ],
            check=True,
        )

        merged_dl = work / "merged_dl.ofn"
        strip_unused_header_dates(merged_logical, merged_dl)
        prefixes = parse_ofn_prefixes(merged_dl)

        prof_res = subprocess.run([km_bin, "profile", str(merged_dl)], capture_output=True, text=True, check=True)
        prof = json.loads(prof_res.stdout)

        cls_res = subprocess.run(
            [km_bin, "classify", "--lines", str(merged_dl)], capture_output=True, text=True, check=True
        )
        consistent, dropped, unsat, km_pairs = parse_km_classify_lines(cls_res.stdout.splitlines(), prefixes)
        assert consistent, "Merged OWL 2 DL ontology reported inconsistent by km!"
        assert dropped == 0, f"Expected 0 dropped axioms, got {dropped}"
        assert len(unsat) == 0, f"Unexpected unsatisfiable classes: {unsat[:10]}"

        km_circ, _ = compile_circuits_from_owl(local_ofn, km_pairs)
        elk_circ, _ = compile_circuits_from_owl(local_ofn, load_elk_pairs(elk_gz))
        exact_match = km_circ == elk_circ
        assert exact_match, "km OWL 2 DL compiled circuit differs from ELK compiled circuit!"

        merged_txt = merged_dl.read_text(encoding="utf-8")
        idx = merged_txt.rfind(")")
        probe_ofn = work / "merged_dl_probeE.ofn"
        probe_ofn.write_text(merged_txt[:idx] + "\n" + PROBE_AXIOMS + "\n)\n", encoding="utf-8")
        probe_res = subprocess.run(
            [km_bin, "classify", "--lines", str(probe_ofn)], capture_output=True, text=True, check=True
        )
        probe_lines = [
            ln for ln in probe_res.stdout.splitlines()
            if ln.startswith("UNSAT\t") or ln.startswith("CONSISTENT") or ln.startswith("DROPPED")
        ]
        probe_detected = f"UNSAT\t{PROBE_IRI}" in probe_lines
        assert probe_detected, f"ProbeUnsatClass not detected by km! lines={probe_lines}"

    src = prof["profile"]["source"]
    audit = {
        "schema": "causamr-km-owl2dl-audit-v1",
        "reasoner": f"km (OWL 2 DL, route={prof['selected_route']})",
        "ontology_inputs": [
            "sio-release.owl (v1.64)",
            "aro.owl (2026-08-12)",
            "nelly-amr-sio-mechanistic.ofn",
        ],
        "preprocessing": (
            "non-logical AnnotationAssertion axioms and two unused xsd:date header "
            "annotations/declaration stripped; 0 logical axioms dropped"
        ),
        "expressivity": prof["profile"]["expressivity"]["code"],
        "logical_axioms": src["logical_axioms"],
        "tbox_axioms": src["tbox_axioms"],
        "rbox_axioms": src["rbox_axioms"],
        "declared_classes": src["declared_classes"],
        "declared_object_properties": src["declared_object_properties"],
        "consistent": consistent,
        "dropped_axioms": dropped,
        "n_unsatisfiable_classes": len(unsat),
        "n_entailed_subclass_pairs": len(km_pairs),
        "compiled_circuit_exact_match_with_elk": exact_match,
        "probe_unsat_detected": probe_detected,
        "probe_unsat_lines": probe_lines,
    }

    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if out_reports_dir is not None:
        out_reports_dir.mkdir(parents=True, exist_ok=True)
        (out_reports_dir / "km_profile.json").write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
        (out_reports_dir / "km_probeE.log").write_text("\n".join(probe_lines) + "\n", encoding="utf-8")
        (out_reports_dir / "km_owl2dl_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Live km OWL 2 DL audit passed -> {out_audit}")
    return audit


def main():
    ap = argparse.ArgumentParser(description="Run or verify the km OWL 2 DL ontology audit.")
    ap.add_argument("--robot-jar", type=Path, default=None, help="Path to robot.jar for live OWL 2 DL run.")
    ap.add_argument("--km-bin", type=str, default="km", help="Path or command name of the `km` binary.")
    ap.add_argument("--java-xmx", type=str, default="6g", help="JVM heap size for ROBOT merge/remove.")
    ap.add_argument("--verify-archived", action="store_true", help="Verify bundled km audit artifacts offline.")
    ap.add_argument("--out-audit", type=Path, default=REPO_ROOT / "results/r12_km_owl2dl_audit.json")
    ap.add_argument("--out-reports-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.verify_archived or args.robot_jar is None:
        verify_archived(REPO_ROOT)
    else:
        run_live_km_audit(
            repo_root=REPO_ROOT,
            robot_jar=args.robot_jar,
            km_bin=args.km_bin,
            java_xmx=args.java_xmx,
            out_audit=args.out_audit,
            out_reports_dir=args.out_reports_dir,
        )


if __name__ == "__main__":
    main()

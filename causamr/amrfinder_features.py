"""Canonical closest-reference annotations from published S. aureus assemblies."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from .core import SAUREUS_TAXON, digest

SCHEMA = "nelly-amrfinder-assembly-features-v1"
PINNED_VERSION = "amrfinder 4.2.7 db=2026-10-29.1 organism=Staphylococcus_aureus"
REFSEQ_PROTEIN = r"(?:AP|NP|WP|XP|YP|ZP)_[0-9]{6,12}\.[1-9][0-9]*"
INSDC_PROTEIN = r"[A-Z]{3}(?:[0-9]{5}|[0-9]{7})\.[1-9][0-9]*"
EXTRACTION_CONFIG = {
    "feature_id": "closest_reference_accession_version_and_reported_symbol",
    "coverage_minimum_pct": 90,
    "identity_minimum_pct": 90,
    "excluded_method_substring": "PARTIAL",
    "missing_values": ["", "NA", "N/A", "-"],
    "accession_formats": {"AMRFinderRefSeq": REFSEQ_PROTEIN, "AMRFinderINSDC": INSDC_PROTEIN},
}
FEATURE_VERSION = f"{SCHEMA} {PINNED_VERSION} config_sha256={digest(EXTRACTION_CONFIG)}"
REQUIRED = {
    "Name", "Contig id", "Start", "Stop", "Strand", "Element symbol", "Closest reference accession",
    "Method", "% Coverage of reference", "% Identity to reference", "Type", "Subtype",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def valid_sample(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]+\.[0-9]+", value) is not None


def present(value):
    return bool(value) and value.strip().upper() not in EXTRACTION_CONFIG["missing_values"]


def percentage(raw):
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and 0 <= value <= 100 else None


def accession_namespace(accession):
    for namespace, pattern in EXTRACTION_CONFIG["accession_formats"].items():
        if re.fullmatch(pattern, accession):
            return namespace
    return None


def observation(raw):
    symbol, accession, method = (raw[key] for key in ("Element symbol", "Closest reference accession", "Method"))
    namespace = accession_namespace(accession)
    valid_symbol = present(symbol) and symbol == symbol.strip() and symbol.isprintable() and "|" not in symbol
    identified = f"{namespace}:{accession}|{symbol}" if namespace and valid_symbol else None
    coverage = percentage(raw["% Coverage of reference"])
    identity = percentage(raw["% Identity to reference"])
    unknown, excluded = [], []
    if not namespace:
        unknown.append("reference_accession_missing" if not present(accession) else "reference_accession_unsupported")
    if not valid_symbol:
        unknown.append("element_symbol_missing" if not present(symbol) else "element_symbol_invalid")
    if not present(method) or not method.isprintable() or method != method.strip():
        unknown.append("alignment_method_unavailable")
    elif EXTRACTION_CONFIG["excluded_method_substring"] in method.upper():
        excluded.append("partial_alignment")
    for name, value in (("coverage", coverage), ("identity", identity)):
        if value is None:
            unknown.append(f"{name}_percentage_unavailable")
        elif value < EXTRACTION_CONFIG[f"{name}_minimum_pct"]:
            excluded.append(f"{name}_below_threshold")
    return {
        "feature_id": identified, "coverage_pct": coverage, "identity_pct": identity,
        "status": "unknown" if unknown else "excluded" if excluded else "accepted",
        "reasons": unknown + excluded, "raw": raw,
    }


def extract(tsv, version, sample_id, assembly_sha256):
    """Extract assembly annotations without creating a clinical evidence report."""
    if not valid_sample(sample_id) or not is_sha256(assembly_sha256):
        raise ValueError("Expected a screened public genome ID and raw assembly SHA256")
    version_text = version.decode("utf-8").strip()
    if version_text != PINNED_VERSION:
        raise ValueError("Unexpected AMRFinderPlus software, database or organism")
    reader = csv.DictReader(io.StringIO(tsv.decode("utf-8"), newline=""), delimiter="\t")
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not REQUIRED.issubset(fields):
        raise ValueError("Missing or duplicate AMRFinderPlus output columns")
    observations = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed AMRFinderPlus row width")
        if row["Name"] != sample_id:
            raise ValueError("AMRFinderPlus output sample ID mismatch")
        observations.append(observation(row))
    features = sorted({row["feature_id"] for row in observations if row["status"] == "accepted"})
    input_digests = {"assembly_sha256": assembly_sha256, "amrfinder_tsv_sha256": sha256(tsv),
                     "amrfinder_version_sha256": sha256(version)}
    return {
        "schema": SCHEMA, "sample_id": sample_id, "taxon": SAUREUS_TAXON,
        "evidence_source": "published_assembly_only",
        "feature_version": FEATURE_VERSION, "feature_semantics": "closest_reference_annotation",
        "features": features, "observations": observations,
        "provenance": {**input_digests, "amrfinder_version": version_text,
                       "extraction_config": EXTRACTION_CONFIG, "source_sha256": digest(input_digests)},
    }


def write_json(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def pilot(directory, output, expected_manifest_sha256):
    """Extract all eight verified assembly outputs and write an aggregate receipt."""
    manifest_bytes = (directory / "outputs.json").read_bytes()
    if not is_sha256(expected_manifest_sha256) or sha256(manifest_bytes) != expected_manifest_sha256:
        raise ValueError("Pilot outputs manifest checksum mismatch")
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema") != "nelly-amrfinder-assembly-pilot-results-v1"
            or manifest.get("evidence_source") != "published_assembly_only"
            or len(manifest.get("results", [])) != 8):
        raise ValueError("Expected exactly eight published-assembly outputs")
    samples = {}
    for result in manifest["results"]:
        assembly = result["source_assembly"]
        sample = assembly["genome_id"]
        if not valid_sample(sample) or sample in samples:
            raise ValueError("Invalid or duplicate pilot sample ID")
        tsv = (directory / sample / f"{sample}.amrfinder.tsv").read_bytes()
        version = (directory / sample / "amrfinderplus.version.txt").read_bytes()
        if sha256(tsv) != result["tsv_sha256"] or sha256(version) != result["version_sha256"]:
            raise ValueError(f"Pilot output checksum mismatch for {sample}")
        samples[sample] = extract(tsv, version, sample, assembly["sha256"])

    output.mkdir()
    statuses, reasons, namespaces, members, features = Counter(), Counter(), Counter(), {}, set()
    for sample, evidence in samples.items():
        destination = output / f"{sample}.json"
        write_json(destination, evidence)
        rows = evidence["observations"]
        counts = Counter(row["status"] for row in rows)
        statuses.update(counts)
        reasons.update(reason for row in rows for reason in row["reasons"])
        namespaces.update(row["feature_id"].split(":", 1)[0] for row in rows if row["status"] == "accepted")
        features.update(evidence["features"])
        members[sample] = {"observations": len(rows), "status_counts": dict(counts),
                           "unique_features": len(evidence["features"]),
                           "features_json_sha256": sha256(destination.read_bytes())}
    receipt = {
        "schema": "nelly-amrfinder-assembly-features-receipt-v1",
        "evidence_source": manifest["evidence_source"], "inputs_sha256": expected_manifest_sha256,
        "feature_version": FEATURE_VERSION, "samples": members, "observations": sum(statuses.values()),
        "status_counts": {status: statuses[status] for status in ("accepted", "excluded", "unknown")},
        "reason_counts": dict(reasons), "accepted_namespace_rows": dict(namespaces),
        "unique_features": len(features),
    }
    write_json(output / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    single = modes.add_parser("extract")
    single.add_argument("--tsv", type=Path, required=True)
    single.add_argument("--version", type=Path, required=True)
    single.add_argument("--sample-id", required=True)
    single.add_argument("--assembly-sha256", required=True)
    single.add_argument("--output", type=Path, required=True)
    batch = modes.add_parser("pilot")
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--manifest-sha256", required=True)
    batch.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "extract":
        write_json(args.output, extract(args.tsv.read_bytes(), args.version.read_bytes(),
                                        args.sample_id, args.assembly_sha256))
    else:
        pilot(args.input, args.output, args.manifest_sha256)


if __name__ == "__main__":
    main()

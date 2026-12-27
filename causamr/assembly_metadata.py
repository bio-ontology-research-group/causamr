"""Normalize only published assembly metadata and screened source hashes."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from .amrfinder_features import is_sha256, valid_sample

SCHEMA = "nelly-amrfinder-assembly-metadata-v1"
MEASURES = {"contigs": "contig_count", "contig_n50": "contig_n50_bp", "genome_length": "genome_length_bp",
            "checkm_completeness": "checkm_completeness_pct", "checkm_contamination": "checkm_contamination_pct"}
TEXT = ("isolation_country", "biosample_accession", "bioproject_accession", "species", "genome_quality",
        "genome_status")
SCREEN = {"genome_id", "archive_member", "uncompressed_bytes", "sha256", "biosample_accession",
          "bioproject_accession", "genbank_accessions"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalized_number(raw, integer=False):
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0 or (integer and not value.is_integer()):
        return None
    return int(value) if integer else value


def selected_rows(raw, fields, sample_ids, delimiter=",", exact=False):
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter=delimiter)
    header = next(reader, [])
    if (len(header) != len(set(header)) or not fields.issubset(header)
            or (exact and set(header) != fields)):
        raise ValueError("Missing, duplicate or unexpected assembly metadata columns")
    indices = {name: header.index(name) for name in fields}
    selected = {}
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Malformed assembly metadata row width")
        sample = row[indices["genome_id"]]
        if sample in sample_ids:
            if sample in selected:
                raise ValueError(f"Duplicate published metadata for {sample}")
            selected[sample] = {name: row[index] for name, index in indices.items()}
    missing = sample_ids - selected.keys()
    if missing:
        raise ValueError(f"Missing published assembly metadata for {min(missing)}")
    return selected


def normalize(source_metadata, screened, sample_ids):
    """Produce bound research metadata from specifically requested public records."""
    sample_ids = set(sample_ids)
    if not sample_ids or not all(valid_sample(sample) for sample in sample_ids):
        raise ValueError("Expected screened public genome IDs")
    published = selected_rows(source_metadata, {"genome_id", "taxon_id", *TEXT, *MEASURES}, sample_ids)
    eligible = selected_rows(screened, SCREEN, sample_ids, delimiter="\t", exact=True)
    records = {}
    for sample, row in sorted(published.items()):
        source = eligible[sample]
        if (source["archive_member"] != f"Genomes/{sample}.fna" or not is_sha256(source["sha256"])
                or any(row[name].strip() != source[name] for name in ("biosample_accession", "bioproject_accession"))):
            raise ValueError(f"Screened assembly provenance mismatch for {sample}")
        records[sample] = {
            "assembly_sha256": source["sha256"],
            "reported_taxon_id": normalized_number(row["taxon_id"], integer=True),
            **{name: row[name].strip() for name in TEXT},
            **{target: normalized_number(row[name], integer=not target.endswith("_pct"))
               for name, target in MEASURES.items()},
        }
    return {"schema": SCHEMA, "records": records}


def code_sha256():
    return sha256(Path(__file__).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-metadata", "screened-assemblies", "sample-ids", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    sample_ids = json.loads(args.sample_ids.read_text())
    if not isinstance(sample_ids, list) or len(sample_ids) != len(set(sample_ids)):
        parser.error("Expected a JSON list of unique screened genome IDs")
    result = normalize(args.source_metadata.read_bytes(), args.screened_assemblies.read_bytes(), sample_ids)
    with args.output.open("x") as handle:
        json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    print(code_sha256())


if __name__ == "__main__":
    main()

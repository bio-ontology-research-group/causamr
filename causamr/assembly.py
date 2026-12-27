"""Admission policy and verified assembly-only research observations."""
import json
import math
from pathlib import Path

from .amrfinder_features import (
    EXTRACTION_CONFIG, FEATURE_VERSION, PINNED_VERSION, REQUIRED, SCHEMA as EVIDENCE_SCHEMA,
    is_sha256, observation,
)
from .core import SAUREUS_TAXON, digest
from .assembly_metadata import SCHEMA as METADATA_SCHEMA, code_sha256, normalize, sha256

COHORT_SCHEMA = "nelly-amr-neural-assembly-development-v1"
POLICY_SCHEMA = "nelly-amrfinder-assembly-quality-v1"
POLICY_INPUTS = ("source_metadata", "screened_assemblies", "normalized_records")
THRESHOLDS = {"accepted_genome_quality", "accepted_genome_status", "min_genome_length_bp", "max_genome_length_bp",
              "max_contig_count", "min_contig_n50_bp", "min_checkm_completeness_pct", "max_checkm_contamination_pct"}
EVIDENCE_KEYS = {"schema", "sample_id", "taxon", "evidence_source", "feature_version", "feature_semantics",
                 "features", "observations", "provenance"}
EVIDENCE_DIGESTS = ("assembly_sha256", "amrfinder_tsv_sha256", "amrfinder_version_sha256")


def read_bound(root, reference, name):
    if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
            or not isinstance(reference["path"], str) or not reference["path"].strip()
            or not is_sha256(reference["sha256"])):
        raise ValueError(f"{name} needs a path and SHA256")
    path = (root / reference["path"]).resolve()
    payload = path.read_bytes()
    actual = sha256(payload)
    if actual != reference["sha256"]:
        raise ValueError(f"{name} checksum mismatch")
    return path, payload, actual


def check_thresholds(thresholds):
    if not isinstance(thresholds, dict) or set(thresholds) != THRESHOLDS:
        raise ValueError("Assembly research policy requires explicit eligibility thresholds")
    for key, value in thresholds.items():
        if key.startswith("accepted_"):
            if (not isinstance(value, list) or not value
                    or any(not isinstance(item, str) or not item or item != item.strip() for item in value)
                    or len(set(value)) != len(value)):
                raise ValueError(f"Invalid assembly quality threshold {key}")
        elif key.endswith("_pct"):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"Invalid assembly quality threshold {key}")
        elif type(value) is not int or value <= 0:
            raise ValueError(f"Invalid assembly quality threshold {key}")
    if thresholds["min_genome_length_bp"] > thresholds["max_genome_length_bp"]:
        raise ValueError("Assembly length threshold bounds are reversed")


def load_policy(cohort_path, reference, sample_ids):
    path, contents, policy_hash = read_bound(cohort_path.parent, reference, "Assembly quality policy")
    policy = json.loads(contents)
    required = {"schema", "policy_id", "thresholds", "normalization_code_sha256", *POLICY_INPUTS}
    if (not isinstance(policy, dict) or not required.issubset(policy)
            or set(policy) - (required | {"allow_unknown_observations"})
            or policy["schema"] != POLICY_SCHEMA or not isinstance(policy["policy_id"], str)
            or not policy["policy_id"].strip() or type(policy.get("allow_unknown_observations", False)) is not bool
            or policy["normalization_code_sha256"] != code_sha256()):
        raise ValueError("Invalid assembly quality policy or metadata normalization code hash")
    check_thresholds(policy["thresholds"])
    loaded = {key: read_bound(path.parent, policy[key], key) for key in POLICY_INPUTS}
    records = json.loads(loaded["normalized_records"][1])
    if (not isinstance(records, dict) or set(records) != {"schema", "records"}
            or records["schema"] != METADATA_SCHEMA or not isinstance(records["records"], dict)):
        raise ValueError("Invalid normalized assembly metadata records")
    derived = normalize(loaded["source_metadata"][1], loaded["screened_assemblies"][1], sample_ids)
    if any(records["records"].get(name) != row for name, row in derived["records"].items()):
        raise ValueError("Normalized quality records do not match published metadata")
    binding = {"quality_policy_sha256": policy_hash, "normalization_code_sha256": code_sha256(),
               **{f"{key}_sha256": value[2] for key, value in loaded.items()}}
    provenance = {"policy_id": policy["policy_id"], "thresholds": policy["thresholds"],
                  "allow_unknown_observations": policy.get("allow_unknown_observations", False),
                  "input_digests": binding, "selected_metadata_sha256": digest(derived["records"])}
    return derived["records"], provenance


def check_quality(row, metadata, policy):
    identity = row["sequence_identity"]
    if (row["taxon"] != SAUREUS_TAXON or identity["kind"] != "assembly_fasta_bytes"
            or identity["sha256"] != metadata["assembly_sha256"] or metadata["species"] != "Staphylococcus aureus"
            or not metadata["reported_taxon_id"]
            or row["biosample"].casefold() != metadata["biosample_accession"].casefold()
            or row["bioproject"].casefold() != metadata["bioproject_accession"].casefold()
            or row["country"].split(":")[0].strip().casefold() != metadata["isolation_country"].casefold()):
        raise ValueError(f"Published assembly metadata or identity mismatch for {row['sample_id']}")
    problems = quality_reasons(metadata, policy["thresholds"])
    if problems:
        raise ValueError(f"Assembly quality policy rejected {row['sample_id']}: {', '.join(problems)}")


def quality_reasons(metadata, thresholds):
    """List published-metadata failures under the declared research thresholds."""
    problems = []
    comparisons = {
        "genome_length_bp": (thresholds["min_genome_length_bp"], thresholds["max_genome_length_bp"]),
        "contig_count": (1, thresholds["max_contig_count"]),
        "contig_n50_bp": (thresholds["min_contig_n50_bp"], thresholds["max_genome_length_bp"]),
        "checkm_completeness_pct": (thresholds["min_checkm_completeness_pct"], 100),
        "checkm_contamination_pct": (0, thresholds["max_checkm_contamination_pct"]),
    }
    for field, (lower, upper) in comparisons.items():
        value = metadata[field]
        if value is None or not lower <= value <= upper:
            problems.append(field)
    for field in ("genome_quality", "genome_status"):
        if metadata[field] not in thresholds[f"accepted_{field}"]:
            problems.append(field)
    return problems


def check_evidence(evidence, row, version, policy):
    if (not isinstance(evidence, dict) or set(evidence) != EVIDENCE_KEYS
            or evidence["schema"] != EVIDENCE_SCHEMA
            or evidence["sample_id"] != row["sample_id"] or evidence["taxon"] != row["taxon"]
            or evidence["feature_version"] != version or version != FEATURE_VERSION
            or evidence["evidence_source"] != "published_assembly_only"
            or evidence["feature_semantics"] != "closest_reference_annotation"):
        raise ValueError("Assembly research evidence identity, schema or feature version mismatch")
    provenance = evidence["provenance"]
    if (not isinstance(provenance, dict)
            or set(provenance) != {*EVIDENCE_DIGESTS, "amrfinder_version", "extraction_config", "source_sha256"}
            or any(not is_sha256(provenance[key]) for key in EVIDENCE_DIGESTS)
            or provenance["assembly_sha256"] != row["sequence_identity"]["sha256"]
            or provenance["amrfinder_version"] != PINNED_VERSION
            or provenance["extraction_config"] != EXTRACTION_CONFIG
            or provenance["source_sha256"] != digest({key: provenance[key] for key in EVIDENCE_DIGESTS})):
        raise ValueError("Assembly research evidence source provenance mismatch")
    if not isinstance(evidence["observations"], list):
        raise ValueError("Assembly evidence requires raw observations")
    accepted = set()
    unknown, excluded = 0, 0
    for item in evidence["observations"]:
        raw = item.get("raw") if isinstance(item, dict) else None
        if (not isinstance(raw, dict) or not REQUIRED.issubset(raw)
                or any(not isinstance(value, str) for value in raw.values())
                or raw["Name"] != row["sample_id"] or item != observation(raw)):
            raise ValueError("Assembly evidence observation does not match raw AMRFinderPlus fields")
        if item["status"] == "accepted":
            accepted.add(item["feature_id"])
        elif item["status"] == "unknown":
            unknown += 1
        else:
            excluded += 1
    if evidence["features"] != sorted(accepted):
        raise ValueError("Assembly feature list does not match accepted observations")
    if unknown and not policy["allow_unknown_observations"]:
        raise ValueError("Assembly quality policy rejected unknown AMRFinderPlus observations")
    return unknown, excluded

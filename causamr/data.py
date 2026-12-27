"""Load development-only normalized features and separately measured AST."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from . import assembly
from .core import (
    MTBC_TAXON, SAUREUS_TAXON, digest, project_graph, read_json, validate_evidence,
    validate_graph,
)

TAXA = {MTBC_TAXON, SAUREUS_TAXON}
IDENTIFIERS = ("sample_id", "biosample")
IDENTITY_FIELD = {1: "genome_sha256", 2: "sequence_identity"}
SEQUENCE_KIND = {"assembly_fasta_bytes", "normalized_observed_variants", "reference_projected_acgtn_consensus"}
TB_PROJECTION_REFERENCE = 'NC_000962.3|sha256:72cab373ca5626cda25fae724432fd4da863ebeac9462f18b151c7a889be8284'
TB_PROJECTION_NORMALIZATION = 'uppercase-acgtn-no-header-no-whitespace-v1'
DEVELOPMENT_SCHEMAS = {f"nelly-amr-neural-development-v{version}": version for version in IDENTITY_FIELD}
DEVELOPMENT_SCHEMAS[assembly.COHORT_SCHEMA] = 2
SPLIT_SCHEMAS = {f"nelly-amr-neural-splits-v{version}": version for version in IDENTITY_FIELD}
SPLITS = ("train", "validation", "test")
GROUP_FIELDS = {*IDENTIFIERS, "group", "taxon"}
ROW_FIELDS = {*GROUP_FIELDS, "country", "bioproject", "evidence", "labels", "label_type", "label_source"}


def require_text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def require_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def sequence_key(identity):
    """Return the exact comparison context and digest of a v2 identity."""
    if (not isinstance(identity, dict)
            or set(identity) != {"kind", "reference", "normalization", "sha256"}
            or not require_text(identity["kind"]) or identity["kind"] not in SEQUENCE_KIND
            or not require_text(identity["reference"]) or not require_text(identity["normalization"])
            or not require_sha256(identity["sha256"])):
        raise ValueError("Sequence identity requires a supported kind, SHA256, reference and normalization")
    if identity['kind'] == 'reference_projected_acgtn_consensus' and (identity['reference'] != TB_PROJECTION_REFERENCE or identity['normalization'] != TB_PROJECTION_NORMALIZATION):
        raise ValueError('Reference-projected TB consensus identity requires pinned reference and normalization')
    return identity["kind"], identity["reference"], identity["normalization"], identity["sha256"]


def check_identity(row, version):
    if (not all(require_text(row.get(key)) for key in (*IDENTIFIERS, "group"))
            or not require_text(row.get("taxon")) or row["taxon"] not in TAXA):
        raise ValueError("Each identity requires a sample, BioSample, taxon and group")
    sequence = row.get(IDENTITY_FIELD[version])
    if version == 1 and not require_sha256(sequence):
        raise ValueError("Each v1 identity requires a genome SHA256")
    if version == 2:
        sequence = sequence_key(sequence)
        if sequence[0] == 'reference_projected_acgtn_consensus' and row['taxon'] != MTBC_TAXON:
            raise ValueError('Reference-projected TB consensus identity requires MTBC taxon')
    return (*(row[key].casefold() for key in IDENTIFIERS), sequence)


def check_splits(manifest):
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "group_definition", *SPLITS}
            or not require_text(manifest["schema"]) or manifest["schema"] not in SPLIT_SCHEMAS
            or not require_text(manifest["group_definition"])):
        raise ValueError("An explicit grouped split manifest is required")
    version = SPLIT_SCHEMAS[manifest["schema"]]
    identity_fields = (*IDENTIFIERS, IDENTITY_FIELD[version])
    seen = [set() for _ in identity_fields]
    groups, assignments, projected_sequences = {}, {}, {}
    for split in SPLITS:
        if not isinstance(manifest[split], list) or not manifest[split]:
            raise ValueError("All explicit splits must contain identities")
        for row in manifest[split]:
            if not isinstance(row, dict) or set(row) != {*GROUP_FIELDS, IDENTITY_FIELD[version]}:
                raise ValueError("Split rows contain identities and groups only")
            identity = check_identity(row, version)
            if version == 2 and identity[2][0] == "assembly_fasta_bytes":
                identity = (*identity[:2], identity[2][3])
            group = row["taxon"], row["group"].casefold()
            for field, token, values in zip(identity_fields, identity, seen):
                is_projection = (field == "sequence_identity" and version == 2
                                 and row["sequence_identity"]["kind"] == "reference_projected_acgtn_consensus")
                if is_projection:
                    previous = projected_sequences.setdefault(token, (group, split))
                    if previous != (group, split):
                        raise ValueError("Reference-projected consensus crosses groups or splits")
                elif token in values:
                    raise ValueError(f"Duplicate split identity {field}")
                values.add(token)
            if groups.setdefault(group, split) != split:
                raise ValueError("A relatedness group crosses splits")
            assignments[row["sample_id"]] = (split, row)
    return assignments


def protected_tokens(manifest):
    if not isinstance(manifest, dict) or not manifest.get("sample_ids"):
        raise ValueError("A nonempty protected sample ID list is required")
    blocked = {}
    for key in ("sample_ids", "biosamples", "genome_sha256", "bioprojects"):
        values = manifest.get(key, [])
        if not isinstance(values, list) or not all(require_text(value) for value in values):
            raise ValueError("Protected identifiers must be nonempty strings")
        blocked[key] = {value.casefold() for value in values}
    blocked["bioprojects"].add("prjeb59751")
    sequences = manifest.get("sequence_identities", [])
    if not isinstance(sequences, list):
        raise ValueError("Protected sequence identities must be a list")
    blocked["sequence_identities"] = {sequence_key(sequence) for sequence in sequences}
    blocked["names"] = blocked["sample_ids"] | blocked["biosamples"] | blocked["bioprojects"]
    blocked["legacy_names"] = blocked["names"] | blocked["genome_sha256"]
    blocked["assembly_sequences"] = {
        sequence[3] for sequence in blocked["sequence_identities"] if sequence[0] == "assembly_fasta_bytes"
    }
    return blocked


def check_row(row, version, blocked, assignments, feature_versions, drug_ids):
    if not isinstance(row, dict) or set(row) != {*ROW_FIELDS, IDENTITY_FIELD[version]}:
        raise ValueError("Development rows require normalized evidence and measured AST metadata")
    sample, biosample, sequence = check_identity(row, version)
    if (row["sample_id"] not in assignments
            or any(row[key] != val for key, val in assignments[row["sample_id"]][1].items())):
        raise ValueError("Development identity does not match the external split")
    split = assignments[row["sample_id"]][0]
    if split == "test":
        raise ValueError("Test samples must not be passed as development data")
    if not all(require_text(row[key]) for key in ("country", "evidence", "bioproject", "label_source")):
        raise ValueError("Development requires evidence, location, project and AST provenance")
    country = re.sub(r"[^a-z]", "", row["country"].split(":")[0].lower())
    if (country in {"sa", "sau", "ksa", "unknown", "na", "none", "notprovided",
                    "missing", "notavailable", "notspecified", "undetermined", ""}
            or "saudi" in country):
        raise ValueError("Saudi or unscreenable country in development")
    names = blocked["names"]
    identifiers = {sample, biosample, row["bioproject"].casefold()}
    if version == 1:
        identifiers.add(sequence)
        names = blocked["legacy_names"]
        if sequence in blocked["assembly_sequences"]:
            raise ValueError("Protected external sample in development")
    elif (sequence in blocked["sequence_identities"]
          or (sequence[0] == "assembly_fasta_bytes"
              and (sequence[3] in blocked["genome_sha256"] or sequence[3] in blocked["assembly_sequences"]))):
        raise ValueError("Protected external sample in development")
    if names.intersection(identifiers):
        raise ValueError("Protected external sample in development")
    if row["taxon"] not in feature_versions:
        raise ValueError("Missing taxon feature version")
    if (row["label_type"] != "measured_ast" or not isinstance(row["labels"], dict)
            or any(drug not in drug_ids or label not in ("R", "S", "I", None)
                   for drug, label in row["labels"].items())):
        raise ValueError("Measured AST labels require graph drug IDs and R, S, I or null")
    return split


def evidence_file_bindings(cohort_path, rows):
    """Return raw evidence digests keyed by sample ID."""
    return {row["sample_id"]: hashlib.sha256((cohort_path.parent / row["evidence"]).read_bytes()).hexdigest()
            for row in rows}


def development_version(cohort):
    if not isinstance(cohort, dict) or not require_text(cohort.get("schema")):
        raise ValueError("Expected a neural development cohort")
    research = cohort["schema"] == assembly.COHORT_SCHEMA
    fields = {"schema", "feature_versions", "samples"}
    if research:
        fields.add("quality_policy")
    if (set(cohort) != fields or cohort["schema"] not in DEVELOPMENT_SCHEMAS
            or not isinstance(cohort["feature_versions"], dict) or not cohort["feature_versions"]
            or any(taxon not in TAXA or not require_text(version)
                   for taxon, version in cohort["feature_versions"].items())
            or not isinstance(cohort["samples"], list)):
        raise ValueError("Expected a neural development cohort with exact feature versions")
    if research and cohort["feature_versions"] != {SAUREUS_TAXON: assembly.FEATURE_VERSION}:
        raise ValueError("Assembly development requires the exact S. aureus extraction feature version")
    return DEVELOPMENT_SCHEMAS[cohort["schema"]]


def pilot_input_sha256(evidence_files, quality_policy=None):
    if quality_policy is None:
        return digest(evidence_files)
    return digest({"evidence_files": evidence_files, "assembly_quality_inputs": quality_policy["input_digests"]})


def load_development(cohort_path, splits, holdout, graph, taxa, expected_evidence_files=None, *,
                     with_sample_ids=False, with_assembly_evidence=False, expected_cohort_sha256=None):
    """Verify all identities before opening eligible development evidence."""
    assignments = check_splits(splits)
    for taxon in taxa:
        taxon_splits = {split for split, row in assignments.values() if row["taxon"] == taxon}
        if taxon_splits != set(SPLITS):
            raise ValueError(f"{taxon} needs identities in train, validation and test")
    blocked = protected_tokens(holdout)
    cohort_path = Path(cohort_path).resolve()
    cohort_bytes = cohort_path.read_bytes()
    cohort_file_sha256 = hashlib.sha256(cohort_bytes).hexdigest()
    if expected_cohort_sha256 is not None and cohort_file_sha256 != expected_cohort_sha256:
        raise ValueError("Development cohort file does not match the reviewed checksum")
    cohort = json.loads(cohort_bytes)
    version = development_version(cohort)
    research = cohort["schema"] == assembly.COHORT_SCHEMA
    if with_assembly_evidence and not research:
        raise ValueError("Only the assembly research loader exposes validated assembly observations")
    if version != SPLIT_SCHEMAS[splits["schema"]]:
        raise ValueError("Development and split identity schemas must have the same version")
    if not all(taxon in cohort["feature_versions"] for taxon in taxa):
        raise ValueError("Selected taxa need exact feature versions")
    projected = {taxon: project_graph(graph, taxon) for taxon in taxa}
    if not isinstance(graph.get("provenance"), dict) or not graph["provenance"]:
        raise ValueError("The graph requires source provenance")
    drug_ids = {node["id"] for node in graph["nodes"] if node.get("category") == "drug"
                and node["kind"] == "term"}
    checked = {}
    for row in cohort["samples"]:
        split = check_row(row, version, blocked, assignments, cohort["feature_versions"], drug_ids)
        if row["sample_id"] in checked:
            raise ValueError("Duplicate development row")
        checked[row["sample_id"]] = split, row
    expected = {name for name, (split, row) in assignments.items()
                if split != "test" and row["taxon"] in taxa}
    if not expected.issubset(checked):
        raise ValueError("Development rows are missing from the external split")
    versions = {taxon: cohort["feature_versions"][taxon] for taxon in taxa}
    rows = {split: defaultdict(list) for split in ("train", "validation")}
    evidence_hashes, source_hashes, evidence_files = [], set(), {}
    quality_policy = None
    observations = {"unknown": 0, "excluded": 0}
    if research:
        metadata, quality_policy = assembly.load_policy(cohort_path, cohort["quality_policy"], expected)
        for name in sorted(expected):
            assembly.check_quality(checked[name][1], metadata[name], quality_policy)
    for name in sorted(expected):
        split, row = checked[name]
        evidence_bytes = (cohort_path.parent / row["evidence"]).read_bytes()
        evidence_files[name] = hashlib.sha256(evidence_bytes).hexdigest()
        evidence = json.loads(evidence_bytes)
        taxon = row["taxon"]
        if research:
            unknown, excluded = assembly.check_evidence(evidence, row, versions[taxon], quality_policy)
            observations["unknown"] += unknown
            observations["excluded"] += excluded
            source_hash = evidence["provenance"]["source_sha256"]
        else:
            validate_evidence(evidence)
            if (evidence["sample_id"] != name or evidence["taxon"] != taxon
                    or evidence["feature_version"] != versions[taxon]
                    or not evidence["species_confirmed"] or evidence["qc_status"] != "pass"
                    or evidence["incomplete_features"]):
                raise ValueError("Development evidence identity, provenance or QC mismatch")
            source_hash = evidence["source_sha256"]
        if source_hash in source_hashes:
            raise ValueError("Duplicate normalized diagnostic evidence source")
        source_hashes.add(source_hash)
        evidence_hashes.append(digest(evidence))
        model_row = {"features": evidence["features"], "labels": row["labels"]}
        if with_sample_ids:
            model_row["sample_id"] = name
        if with_assembly_evidence:
            model_row["assembly_evidence"] = evidence
        rows[split][taxon].append(model_row)
    evidence_files_sha256 = digest(evidence_files)
    pilot_inputs_sha256 = pilot_input_sha256(evidence_files, quality_policy)
    if expected_evidence_files is not None and pilot_inputs_sha256 != expected_evidence_files:
        raise ValueError("Evidence file checksum mismatch against pilot workload, including quality policy inputs")
    provenance = {"development_sha256": digest(cohort), "evidence_sha256": digest(evidence_hashes),
                  "evidence_files_sha256": evidence_files_sha256,
                  "splits_sha256": digest(splits), "holdout_manifest_sha256": digest(holdout),
                  "graph_sha256": digest(graph), "graph_version": graph["version"],
                  "graph_provenance": graph["provenance"],
                  "feature_versions": versions, "group_definition": splits["group_definition"]}
    provenance.update(development_schema=cohort["schema"], split_schema=splits["schema"])
    if expected_cohort_sha256 is not None:
        provenance["cohort_file_sha256"] = cohort_file_sha256
    if research:
        provenance.update(assembly_quality_policy=quality_policy, assembly_observations=observations,
                          pilot_inputs_sha256=pilot_inputs_sha256)
    if version == 2:
        identities = {name: checked[name][1]["sequence_identity"] for name in sorted(expected)}
        contexts = sorted({sequence_key(identity)[:3] for identity in identities.values()})
        provenance.update(sequence_identities_sha256=digest(identities),
                          sequence_identity_contexts=[
                              {"kind": kind, "reference": reference, "normalization": normalization}
                              for kind, reference, normalization in contexts])
    return rows, projected, provenance


def fit_features(train, projected):
    features = {}
    for taxon, rows in train.items():
        vocabulary = sorted({feature for row in rows for feature in row["features"]})
        closure = validate_graph(projected[taxon])
        drugs = {}
        for row in rows:
            for drug, label in row["labels"].items():
                if label in ("R", "S"):
                    drugs.setdefault(drug, set()).add(label)
        drugs = sorted(drug for drug, classes in drugs.items() if len(classes) == 2)
        if not vocabulary or not drugs:
            raise ValueError(f"{taxon} training needs features and a drug with both AST classes")
        features[taxon] = {"vocabulary": vocabulary, "drugs": drugs,
                           "annotation": {feature: closure.get(feature, []) for feature in vocabulary},
                           "graph_annotation": closure}
    return features

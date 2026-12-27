"""Pure-JSON verification of versioned neural predictions before outcome access."""
from collections import defaultdict
from pathlib import Path
import re

from .core import digest

LOCK_SCHEMA = "nelly-amr-public-outer-evaluation-lock-v2"
ROWS_SCHEMA = "nelly-amr-public-outer-prediction-rows-v2"
RECEIPT_SCHEMA = "nelly-amr-neural-offline-prediction-receipt-v1"
EXECUTION_SCHEMA = "nelly-cpu-fp64-execution-receipt-v1"
POLICY = "cpu_fp64_lift_of_fp32_single_sample_v1"
EXECUTION_POLICY = {"device": "cpu", "saved_float": "float32", "compute_float": "float64", "batch_size": 1,
                    "intra_op_threads": 1, "inter_op_threads": 1, "cuda_visible_devices": ""}

FIT_PINS = {"bundle_sha256", "numerics_envelope_sha256", "training_receipt_sha256", "source_manifest_sha256"}
ROW_FIELDS = {"outer_fold", "taxon", "sample_id", "drug", "arm", "status", "probability", "fit_sha256"}
RECEIPT_PINS = FIT_PINS | {"checkpoint_sha256", "rows_sha256"}
RECEIPT_FIELDS = RECEIPT_PINS | {"schema", "outer_fold", "taxon", "arm", "policy", "prediction_policy",
                                "execution_receipt_sha256", "producer_code_sha256", "input_plan"}


def sha_text(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def group(row):
    return row["outer_fold"], row["taxon"], row["arm"]


def row_digest(rows):
    return digest(sorted(({key: value for key, value in row.items() if key != "numerics_receipt_sha256"}
                          for row in rows), key=lambda row: (row["sample_id"], row["drug"])))


def reference_path(root, reference):
    if set(reference) != {"path", "sha256"} or not sha_text(reference["sha256"]):
        raise ValueError("Invalid versioned prediction artifact reference")
    relative = Path(reference["path"])
    base = root.resolve()
    path = (base / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(base):
        raise ValueError("Versioned prediction artifact leaves its sealed relative base")
    return path


def verify_neural_rows(root, lock, forecasts, full_fits, read_checked):
    contract = lock.get("neural_numerics")
    if (not isinstance(contract, dict)
            or set(contract) != {"policy", "execution_receipt", "arms", "producer_receipts", "producer_code_sha256"}
            or contract["policy"] != POLICY or forecasts.get("schema") != ROWS_SCHEMA
            or not isinstance(contract["arms"], list) or not contract["arms"]
            or len(set(contract["arms"])) != len(contract["arms"]) or set(contract["arms"]) - set(lock["arms"])
            or not sha_text(contract["producer_code_sha256"])):
        raise ValueError("Invalid locked neural numerics contract")
    arms = set(contract["arms"])
    execution_ref = contract["execution_receipt"]
    reference_path(root, execution_ref)
    execution = read_checked(root, execution_ref)
    if (execution["schema"] != EXECUTION_SCHEMA or execution["scope"] != "research_only"
            or not sha_text(execution["execution_image_sha256"])
            or execution.get("runtime_policy_sha256") != digest(EXECUTION_POLICY)
            or digest(execution.get("execution_policy")) != digest(EXECUTION_POLICY)
            or forecasts.get("execution_receipt_sha256") != execution_ref["sha256"]
            or forecasts.get("neural_policy") != POLICY):
        raise ValueError("Prediction rows use a different numerical policy or execution receipt")
    for key, fit in full_fits.items():
        pins = FIT_PINS.intersection(fit)
        if (fit["artifact"] is not None and key[3] in arms and pins != FIT_PINS
                or key[3] not in arms and pins):
            raise ValueError("Neural fitted artifact scope differs from the declared neural arms")
    groups = {key[:2] + (key[3],) for key, fit in full_fits.items() if key[3] in arms and fit["artifact"] is not None}
    receipts = {}
    for reference in contract["producer_receipts"]:
        reference_path(root, reference)
        receipt = read_checked(root, reference)
        key = group(receipt)
        if (set(receipt) != RECEIPT_FIELDS or receipt["schema"] != RECEIPT_SCHEMA or key not in groups or key in receipts
                or receipt["execution_receipt_sha256"] != execution_ref["sha256"] or receipt["policy"] != POLICY
                or receipt["prediction_policy"] != lock["prediction_policy"]
                or receipt["producer_code_sha256"] != contract["producer_code_sha256"]
                or any(not sha_text(receipt[field]) for field in RECEIPT_PINS)):
            raise ValueError("Unexpected, duplicate or mixed neural producer receipt")
        plan_path = reference_path(root, receipt["input_plan"])
        plan = read_checked(root, receipt["input_plan"])
        if (plan["schema"] != "nelly-amr-neural-offline-prediction-input-v1" or group(plan) != key
                or plan["execution_receipt_sha256"] != execution_ref["sha256"]
                or plan["fit_checkpoint"]["sha256"] != receipt["checkpoint_sha256"]
                or plan["envelope"]["sha256"] != receipt["numerics_envelope_sha256"]
                or plan["bundle_sha256"] != receipt["bundle_sha256"]
                or plan["prediction_policy"] != receipt["prediction_policy"]):
            raise ValueError("Producer receipt differs from the frozen input plan")
        reference_path(plan_path.parent, plan["fit_record"])
        checkpoint = reference_path(plan_path.parent, plan["fit_checkpoint"])
        fit_record = read_checked(plan_path.parent, plan["fit_record"])
        if (group(fit_record) != key or fit_record["scope"] != "outer_development_only"
                or fit_record["artifact"] != plan["fit_checkpoint"]
                or fit_record["identities_sha256"] != plan["identities_sha256"]
                or fit_record["split_sha256"] != plan["split"]["sha256"]
                or fit_record["bundle_sha256"] != receipt["bundle_sha256"]
                or fit_record["numerics_envelope_sha256"] != receipt["numerics_envelope_sha256"]
                or fit_record["training_receipt_sha256"] != receipt["training_receipt_sha256"]
                or fit_record["source_manifest_sha256"] != receipt["source_manifest_sha256"]):
            raise ValueError("Neural producer receipt does not match the reviewed fitted arm record")
        verified_inputs = {row["sample_id"]: digest({name: row[name] for name in
                           ("evidence", "input_provenance", "catalogue_evidence")}) for row in plan["inputs"]}
        if len(verified_inputs) != len(plan["inputs"]):
            raise ValueError("Producer input plan repeats a sample")
        receipts[key] = (reference["sha256"], receipt, plan, verified_inputs, checkpoint)
    if set(receipts) != groups:
        raise ValueError("Missing supported neural fit producer receipt")
    used = defaultdict(list)
    for row in forecasts["rows"]:
        if row["arm"] not in arms or row["status"] == "unsupported":
            if set(row) != ROW_FIELDS:
                raise ValueError("Unexpected neural numerical provenance on a non-scored row")
            continue
        key = group(row)
        if key not in receipts:
            raise ValueError("Missing receipt for a scored neural row")
        receipt_sha, receipt, plan, inputs, checkpoint = receipts[key]
        fit = full_fits[key[:2] + (row["drug"], key[2])]
        if (set(row) != ROW_FIELDS | {"numerics_receipt_sha256", "input_sha256"}
                or row.get("numerics_receipt_sha256") != receipt_sha or row.get("input_sha256") != inputs.get(row["sample_id"])
                or row.get("input_sha256") is None
                or fit["artifact"] is None or fit["artifact"]["sha256"] != plan["fit_checkpoint"]["sha256"]
                or reference_path(root, fit["artifact"]) != checkpoint
                or fit["split_sha256"] != plan["split"]["sha256"]
                or fit["identities_sha256"] != plan["identities_sha256"]
                or fit.get("bundle_sha256") != receipt["bundle_sha256"]
                or fit.get("numerics_envelope_sha256") != receipt["numerics_envelope_sha256"]
                or fit.get("training_receipt_sha256") != receipt["training_receipt_sha256"]
                or fit.get("source_manifest_sha256") != receipt["source_manifest_sha256"]):
            raise ValueError("Neural prediction row differs from its fitted artifact or input provenance")
        used[key].append(row)
    for key, (_, receipt, plan, inputs, _) in receipts.items():
        rows = used[key]
        expected = {(sample, target) for sample in inputs for target in plan["supported_targets"]}
        observed = {(row["sample_id"], row["drug"]) for row in rows}
        if (expected != observed or len(rows) != len(expected) or row_digest(rows) != receipt["rows_sha256"]):
            raise ValueError("Neural prediction rows differ from their complete producer receipt")

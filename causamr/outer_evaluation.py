"""Score only explicitly locked public outer predictions with full coverage accounting."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from .core import digest, write_json
from .data import SPLIT_SCHEMAS, check_identity, check_splits, protected_tokens
from .numerical_prediction_contract import LOCK_SCHEMA, ROWS_SCHEMA, verify_neural_rows
from .prediction_policy import POLICIES

SCHEMA = "nelly-amr-public-outer-evaluation-lock-v1"
PINNED_INPUTS = {"source", "eligibility", "assay_policy", "feature_code", "graph", "model_code",
                 "hyperparameters"}
STATUS = {"predicted", "unsupported", "abstained"}


def read_checked(root, reference, *, json_file=True):
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise ValueError("Evaluation file reference needs path and SHA256")
    data = (root / reference["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError(f"Evaluation input checksum mismatch: {reference['path']}")
    return json.loads(data) if json_file else None


def key(row):
    return row["outer_fold"], row["taxon"], row["sample_id"], row["drug"]


def fit_key(row):
    return row["outer_fold"], row["taxon"], row["drug"], row["arm"]


def roster(root, lock):
    protected = protected_tokens(read_checked(root, lock["protected_identifiers"]))
    result, development, outer_groups, outer_identities = {}, {}, {}, {}
    for outer, reference in sorted(lock["splits"].items()):
        split = read_checked(root, reference)
        check_splits(split)
        version = SPLIT_SCHEMAS[split["schema"]]
        dev = sorted((row for partition in ("train", "validation") for row in split[partition]),
                     key=lambda row: row["sample_id"])
        development[outer] = {"identities_sha256": digest(dev), "split_sha256": reference["sha256"]}
        for row in split["test"]:
            sample, bio, sequence = check_identity(row, version)
            excluded = protected["names"].intersection((sample, bio))
            if version == 1:
                excluded = excluded or sequence in protected["genome_sha256"] | protected["assembly_sequences"]
            else:
                kind, _, _, content = sequence
                excluded = excluded or sequence in protected["sequence_identities"] or (
                    kind == "assembly_fasta_bytes" and content in
                    protected["genome_sha256"] | protected["assembly_sequences"])
            if excluded:
                raise ValueError("Protected external-test identity in public evaluation roster")
            taxon = row["taxon"]
            distinct_sequence = sequence[3] if version == 2 and sequence[0] == "assembly_fasta_bytes" else sequence
            for namespace, value in (("sample", sample), ("biosample", bio), ("sequence", distinct_sequence)):
                if outer_identities.setdefault((namespace, value), outer) != outer:
                    raise ValueError("A test sequence or sample identity appears in more than one outer fold")
            group = taxon, row["group"].casefold()
            if outer_groups.setdefault(group, outer) != outer:
                raise ValueError("A test relatedness group appears in more than one outer fold")
            for drug in lock["drug_panel"][taxon]:
                cell = outer, taxon, row["sample_id"], drug
                if cell in result:
                    raise ValueError("Duplicate outer scoring identity")
                result[cell] = group
    return result, development


def locked_predictions(root, lock):
    """Validate prediction coverage and actual fit artifacts before reading outcomes."""
    expected, development = roster(root, lock)
    fits, full_fits = {}, {}
    needed_fits = {(outer, taxon, drug, arm) for outer, taxon, _, drug in expected for arm in lock["arms"]}
    for fit in read_checked(root, lock["fit_records"])["rows"]:
        cell = fit_key(fit)
        if cell not in needed_fits or cell in fits or fit["scope"] != "outer_development_only":
            raise ValueError("Missing, duplicate or invalid fitting scope")
        if any(fit[field] != val for field, val in development[fit["outer_fold"]].items()):
            raise ValueError("Fitted artifact does not bind the exact outer development identities")
        artifact = fit["artifact"]
        if artifact is not None:
            read_checked(root, artifact, json_file=False)
        fits[cell] = artifact["sha256"] if artifact is not None else None
        full_fits[cell] = fit
    if set(fits) != needed_fits:
        raise ValueError("Every target and arm needs an explicit fitted or unsupported receipt")

    found = {}
    forecasts = read_checked(root, lock["predictions"])
    if lock.get("schema") != LOCK_SCHEMA and forecasts.get("schema") == ROWS_SCHEMA:
        raise ValueError("Versioned neural prediction rows require the new outer evaluation lock")
    if forecasts.get("prediction_policy") != lock["prediction_policy"]:
        raise ValueError("Prediction behavior differs from the locked evaluation policy")
    for result in forecasts["rows"]:
        cell, arm = key(result), result["arm"]
        fit = fit_key(result)
        status, probability = result["status"], result["probability"]
        if (cell not in expected or arm not in lock["arms"] or (cell, arm) in found
                or status not in STATUS or result["fit_sha256"] != fits[fit]
                or ((status == "unsupported") != (fits[fit] is None))):
            raise ValueError("Prediction identity, scope, status or artifact binding mismatch")
        if status == "abstained" and lock["prediction_policy"] == "allow_modeled_prior_v1":
            raise ValueError("Primary prediction policy requires probabilities for fitted targets")
        if status == "predicted":
            if type(probability) not in (float, int) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Prediction probability must be finite and in [0, 1]")
        elif probability is not None:
            raise ValueError("Unscored predictions must explicitly omit probability")
        found[cell, arm] = (status, probability)
    if len(found) != len(expected) * len(lock["arms"]):
        raise ValueError("Missing explicit prediction or abstention in the frozen roster")
    if lock.get("schema") == LOCK_SCHEMA:
        verify_neural_rows(root, lock, forecasts, full_fits, read_checked)
    return expected, found, {key for key, artifact in fits.items() if artifact is not None}


def calibration(y, probability):
    observed = set(y.tolist())
    logits = np.log(np.clip(probability, 1e-7, 1 - 1e-7)) - np.log1p(-np.clip(probability, 1e-7, 1 - 1e-7))
    bins = []
    for i in range(10):
        chosen = (probability >= i / 10) & (probability < (i + 1) / 10 if i < 9 else probability <= 1)
        if chosen.any():
            bins.append({"bin": i, "count": int(chosen.sum()), "mean_probability": float(probability[chosen].mean()),
                         "resistant_fraction": float(y[chosen].mean())})
    result = {"intercept": None, "slope": None, "reliability_bins": bins}
    if len(observed) != 2 or np.ptp(logits) < 1e-12:
        return result
    x = np.column_stack((np.ones(len(y)), logits))

    def objective(params):
        z = x @ params
        return np.mean(np.logaddexp(0, z) - y * z), x.T @ (expit(z) - y) / len(y)

    fitted = minimize(objective, [0.0, 1.0], jac=True, method="BFGS")
    probs = expit(x @ fitted.x)
    information = x.T @ (x * (probs * (1 - probs))[:, None])
    if fitted.success and np.linalg.eigvalsh(information)[0] > 1e-6 and np.max(np.abs(fitted.x)) < 100:
        result.update(intercept=float(fitted.x[0]), slope=float(fitted.x[1]))
    return result


def arm_metrics(items):
    statuses = Counter(status for _, status, _ in items)
    labeled = sum(label in ("R", "S") for label, _, _ in items)
    pairs = [(int(label == "R"), p) for label, status, p in items
             if label in ("R", "S") and status == "predicted"]
    report = {"eligible": len(items), "observed_binary_labels": labeled, "prediction_status": dict(statuses),
              "scored": len(pairs), "scored_fraction": len(pairs) / len(items), "brier": None,
              "roc_auc": None, "average_precision": None}
    if not pairs:
        return report
    y, probability = np.asarray(pairs).T
    report.update(brier=float(np.mean((probability - y) ** 2)), resistant_fraction=float(y.mean()),
                  calibration=calibration(y, probability))
    if len(set(y.tolist())) == 2:
        report.update(roc_auc=float(roc_auc_score(y, probability)),
                      average_precision=float(average_precision_score(y, probability)))
    return report


def paired_brier(groups, seed, replicates, minimum_valid_count=100, minimum_valid_fraction=0.9):
    counts = np.asarray([len(values) for values in groups.values()], dtype=int)
    totals = np.asarray([sum(values) for values in groups.values()], dtype=float)
    report = {"scored_pairs": int(counts.sum()), "independent_groups": len(groups), "difference": None,
              "group_bootstrap_95_interval": None, "valid_replicates": 0, "invalid_replicates": 0,
              "interval_status": "no_paired_outcomes"}
    if not groups:
        return report
    report["difference"] = float(totals.sum() / counts.sum())
    if len(groups) < 2:
        report["interval_status"] = "too_few_independent_groups"
        return report
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        drawn = rng.integers(len(groups), size=len(groups))
        values.append(totals[drawn].sum() / counts[drawn].sum())
    report["valid_replicates"] = len(values)
    add_interval(report, values, replicates, minimum_valid_count, minimum_valid_fraction)
    return report


def add_interval(report, realized, requested, minimum_valid_count, minimum_valid_fraction):
    valid = len(realized)
    if valid < max(2, minimum_valid_count) or valid / requested < minimum_valid_fraction:
        report["interval_status"] = "too_few_valid_group_bootstrap_replicates"
        return
    report["group_bootstrap_95_interval"] = [float(x) for x in np.quantile(realized, [0.025, 0.975])]
    report["interval_status"] = "conditional_on_fixed_models_and_observed_folds"


def macro_cell_average(cell_values):
    """Average folds within drug, then drugs within taxon, then taxa equally."""
    targets, taxa = defaultdict(list), defaultdict(list)
    for (_, taxon, drug), value in cell_values.items():
        targets[taxon, drug].append(value)
    for (taxon, _), fold_values in targets.items():
        taxa[taxon].append(sum(fold_values) / len(fold_values))
    return sum(sum(values) / len(values) for values in taxa.values()) / len(taxa)


def paired_macro(expected, supported_fits, predictions, outcomes, candidate, control, seed, replicates,
                 minimum_valid_count=100, minimum_valid_fraction=0.9):
    population = {(outer, taxon, drug) for outer, taxon, _, drug in expected}
    planned = {cell for cell in population
               if (*cell, candidate) in supported_fits and (*cell, control) in supported_fits}
    strata, values = defaultdict(set), defaultdict(lambda: defaultdict(list))
    for key, group in expected.items():
        outer, taxon, _, drug = key
        cell = outer, taxon, drug
        strata[outer, taxon].add(group)
        label = outcomes[key]
        left_status, left = predictions[key, candidate]
        right_status, right = predictions[key, control]
        if cell in planned and label in ("R", "S") and left_status == right_status == "predicted":
            y = int(label == "R")
            values[cell][group].append((left - y) ** 2 - (right - y) ** 2)
    def records(cells):
        return [{"outer": outer, "taxon": taxon, "drug": drug} for outer, taxon, drug in sorted(cells)]

    report = {"candidate": candidate, "control": control, "method": "macro_folds_then_drugs_then_taxa",
              "planned_common_cells": records(planned), "unsupported_cells": records(population - planned),
              "no_common_observed_prediction_cells": records(planned - values.keys()),
              "scored_cells": [dict(cell, **{"paired_samples": sum(len(v) for v in values[key].values()),
                                             "paired_groups": len(values[key])})
                               for key, cell in zip(sorted(values), records(values))],
              "difference": None, "group_bootstrap_95_interval": None,
              "valid_replicates": 0, "invalid_replicates": 0, "interval_status": "no_paired_outcomes",
              "single_group_bootstrap_scopes_held_fixed": []}
    if not values:
        return report
    report["difference"] = macro_cell_average({
        cell: sum(sum(v) for v in groups.values()) / sum(len(v) for v in groups.values())
        for cell, groups in values.items()
    })
    relevant = {cell[:2] for cell in values}
    pools = {scope: sorted(strata[scope]) for scope in sorted(relevant)}
    report["single_group_bootstrap_scopes_held_fixed"] = [
        {"outer": outer, "taxon": taxon, "group": groups[0][1]}
        for (outer, taxon), groups in pools.items() if len(groups) == 1
    ]
    if all(len(pool) < 2 for pool in pools.values()):
        report["interval_status"] = "too_few_independent_groups"
        return report
    rng = np.random.default_rng(seed)
    realized, invalid = [], 0
    for _ in range(replicates):
        draws = {scope: Counter(pool[i] for i in rng.integers(len(pool), size=len(pool)))
                 for scope, pool in pools.items()}
        cell_values = {}
        for cell, groups in values.items():
            sample = draws[cell[:2]]
            count = sum(sample[group] * len(delta) for group, delta in groups.items())
            if not count:
                break
            cell_values[cell] = sum(sample[group] * sum(delta) for group, delta in groups.items()) / count
        if len(cell_values) == len(values):
            realized.append(macro_cell_average(cell_values))
        else:
            invalid += 1
    report["valid_replicates"], report["invalid_replicates"] = len(realized), invalid
    add_interval(report, realized, replicates, minimum_valid_count, minimum_valid_fraction)
    return report


TRANSFER_ROLES = ("species_with", "joint_with", "species_without", "joint_without")


def transfer_macro(expected, supported_fits, predictions, outcomes, arms, taxon, seed, replicates,
                   minimum_valid_count=100, minimum_valid_fraction=0.9):
    """Same-row four-arm Brier interaction with shared group draws per fold."""
    population = {(outer, species, drug) for outer, species, _, drug in expected if species == taxon}
    planned = {cell for cell in population
               if all((*cell, arms[role]) in supported_fits for role in TRANSFER_ROLES)}
    strata = defaultdict(set)
    values = defaultdict(dict)
    coverage = defaultdict(Counter)
    for key, group in sorted(expected.items()):
        outer, species, _, drug = key
        if species != taxon:
            continue
        cell = (outer, species, drug)
        strata[outer, species].add(group)
        label = outcomes[key]
        if cell not in planned:
            coverage[cell]["unsupported_fit"] += 1
            continue
        if label not in ("R", "S"):
            coverage[cell]["missing_or_nonbinary_label"] += 1
            continue
        states = [predictions[key, arms[role]] for role in TRANSFER_ROLES]
        if any(status != "predicted" for status, _ in states):
            coverage[cell]["missing_arm_prediction"] += 1
            continue
        y = int(label == "R")
        losses = np.asarray([(probability - y) ** 2 for _, probability in states])
        count, totals = values[cell].get(group, (0, np.zeros(4)))
        values[cell][group] = (count + 1, totals + losses)
        coverage[cell]["common_scored"] += 1

    def scores(cell_totals):
        arm_scores = [macro_cell_average({cell: totals[position] / count
                                          for cell, (count, totals) in cell_totals.items()})
                      for position in range(4)]
        with_delta = arm_scores[1] - arm_scores[0]
        without_delta = arm_scores[3] - arm_scores[2]
        return {"species_with": arm_scores[0], "joint_with": arm_scores[1],
                "species_without": arm_scores[2], "joint_without": arm_scores[3],
                "with_transfer_difference": with_delta, "without_transfer_difference": without_delta,
                "interaction": with_delta - without_delta}

    def aggregate(draws=None):
        cell_totals = {}
        for cell, groups in values.items():
            count = 0
            totals = np.zeros(4)
            for group, (group_count, group_totals) in groups.items():
                weight = 1 if draws is None else draws[cell[:2]][group]
                count += weight * group_count
                totals += weight * group_totals
            if not count:
                return None
            cell_totals[cell] = (count, totals)
        return cell_totals

    report = {
        "taxon": taxon, "arms": arms, "method": "folds_then_drugs_within_species",
        "coverage": [{"outer": cell[0], "drug": cell[2], "supported_all_four": cell in planned,
                      "counts": dict(coverage[cell])} for cell in sorted(population)],
        "scored_cells": len(values), "scores": None, "group_bootstrap_95_interval": None,
        "valid_replicates": 0, "invalid_replicates": 0, "interval_status": "no_common_outcomes",
        "single_group_bootstrap_scopes_held_fixed": [],
    }
    if not values:
        return report
    report["scores"] = scores(aggregate())
    pools = {scope: sorted(strata[scope]) for scope in sorted({cell[:2] for cell in values})}
    report["single_group_bootstrap_scopes_held_fixed"] = [
        {"outer": scope[0], "taxon": scope[1], "group": pool[0][1]}
        for scope, pool in pools.items() if len(pool) == 1
    ]
    if all(len(pool) < 2 for pool in pools.values()):
        report["interval_status"] = "too_few_independent_groups"
        return report
    rng = np.random.default_rng(seed)
    realized, invalid = [], 0
    for _ in range(replicates):
        draws = {scope: Counter(pool[i] for i in rng.integers(len(pool), size=len(pool)))
                 for scope, pool in pools.items()}
        cell_totals = aggregate(draws)
        if cell_totals is None:
            invalid += 1
            continue
        realized.append(scores(cell_totals)["interaction"])
    report["valid_replicates"], report["invalid_replicates"] = len(realized), invalid
    add_interval(report, realized, replicates, minimum_valid_count, minimum_valid_fraction)
    return report


def evaluate(lock_path, expected_lock_sha):
    root = lock_path.parent
    lock = read_checked(root, {"path": lock_path.name, "sha256": expected_lock_sha})
    if (lock.get("schema") not in {SCHEMA, LOCK_SCHEMA} or lock.get("scope") != "public_outer_only"
            or lock.get("prediction_policy") not in POLICIES
            or set(lock["pinned_inputs"]) != PINNED_INPUTS or not lock["splits"]
            or not lock["arms"] or len(lock["arms"]) != len(set(lock["arms"]))
            or any(candidate == control or candidate not in lock["arms"] or control not in lock["arms"]
                   for candidate, control in lock["comparisons"])
            or type(lock["bootstrap_replicates"]) is not int or lock["bootstrap_replicates"] < 1
            or type(lock.get("bootstrap_minimum_valid_count")) is not int
            or not 2 <= lock["bootstrap_minimum_valid_count"] <= lock["bootstrap_replicates"]
            or type(lock.get("bootstrap_minimum_valid_fraction")) not in (float, int)
            or not 0 < lock["bootstrap_minimum_valid_fraction"] <= 1):
        raise ValueError("Expected an explicit locked public outer analysis")
    transfers = lock.get("transfer_comparisons", [])
    if (not isinstance(transfers, list)
            or any(not isinstance(item, dict) or set(item) != set(TRANSFER_ROLES)
                   or any(not isinstance(value, str) or value not in lock["arms"] for value in item.values())
                   or len(set(item.values())) != 4 for item in transfers)):
        raise ValueError("Invalid locked four-arm transfer comparison")
    for source in lock["pinned_inputs"].values():
        read_checked(root, source, json_file=False)
    expected, predictions, supported_fits = locked_predictions(root, lock)
    outcome_data = read_checked(root, lock["outcomes"])
    if outcome_data["assay_policy_sha256"] != lock["pinned_inputs"]["assay_policy"]["sha256"]:
        raise ValueError("Test outcomes use another assay policy")
    outcomes = {}
    for row in outcome_data["rows"]:
        cell = key(row)
        if cell not in expected or cell in outcomes or row["label"] not in ("R", "S", "I", None):
            raise ValueError("Outcome violates the locked public roster or label type")
        outcomes[cell] = row["label"]
    if set(outcomes) != set(expected):
        raise ValueError("Each frozen outcome cell requires an explicit label or missing value")

    per_fold, per_target, comparisons = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    for cell, group in expected.items():
        outer, taxon, _, drug = cell
        label = outcomes[cell]
        for arm in lock["arms"]:
            item = (label, *predictions[cell, arm])
            per_fold[outer, taxon, drug, arm].append(item)
            per_target[taxon, drug, arm].append(item)
        for candidate, control in lock["comparisons"]:
            candidate_status, candidate_p = predictions[cell, candidate]
            control_status, control_p = predictions[cell, control]
            if label in ("R", "S") and candidate_status == control_status == "predicted":
                y = int(label == "R")
                comparisons[taxon, drug, candidate, control][group].append(
                    (candidate_p - y) ** 2 - (control_p - y) ** 2)
    macro = defaultdict(list)
    targets = []
    for (taxon, drug, arm), items in sorted(per_target.items()):
        metrics = arm_metrics(items)
        if metrics["brier"] is not None:
            macro[taxon, arm].append(metrics["brier"])
        targets.append({"taxon": taxon, "drug": drug, "arm": arm, **metrics})
    paired = []
    for taxon, panel in lock["drug_panel"].items():
        for drug in panel:
            for candidate, control in lock["comparisons"]:
                groups = comparisons[taxon, drug, candidate, control]
                paired.append({"taxon": taxon, "drug": drug, "candidate": candidate, "control": control,
                               **paired_brier(groups, lock["bootstrap_seed"], lock["bootstrap_replicates"],
                                              lock["bootstrap_minimum_valid_count"],
                                              lock["bootstrap_minimum_valid_fraction"])})
    report = {
        "schema": "nelly-amr-public-outer-evaluation-v1", "lock_sha256": expected_lock_sha,
        "prediction_policy": lock["prediction_policy"],
        "bootstrap": {"seed": lock["bootstrap_seed"], "replicates": lock["bootstrap_replicates"],
                      "unit": "taxon_scoped_frozen_relatedness_group",
                      "interval_scope": "conditional_on_fixed_models_and_observed_folds",
                      "minimum_valid_count": lock["bootstrap_minimum_valid_count"],
                      "minimum_valid_fraction": lock["bootstrap_minimum_valid_fraction"]},
        "folds": [{"outer": outer, "taxon": taxon, "drug": drug, "arm": arm, **arm_metrics(items)}
                  for (outer, taxon, drug, arm), items in sorted(per_fold.items())],
        "targets": targets, "paired_brier": paired,
        "paired_macro_brier": [paired_macro(expected, supported_fits, predictions, outcomes, candidate, control,
                                             lock["bootstrap_seed"], lock["bootstrap_replicates"],
                                             lock["bootstrap_minimum_valid_count"],
                                             lock["bootstrap_minimum_valid_fraction"])
                               for candidate, control in lock["comparisons"]],
        "transfer_macro_brier": [
            transfer_macro(expected, supported_fits, predictions, outcomes, arms, taxon,
                           lock["bootstrap_seed"], lock["bootstrap_replicates"],
                           lock["bootstrap_minimum_valid_count"], lock["bootstrap_minimum_valid_fraction"])
            for arms in transfers for taxon in sorted(lock["drug_panel"])
        ],
        "calibration_scope": "descriptive_held_out_assessment_only",
        "descriptive_model_macro_drug_brier": [{"taxon": taxon, "arm": arm, "supported_drugs": len(values),
                              "brier": sum(values) / len(values)}
                             for (taxon, arm), values in sorted(macro.items())],
    }

    if lock["schema"] == LOCK_SCHEMA:
        numeric = lock["neural_numerics"]
        report.update(schema="nelly-amr-public-outer-evaluation-v2",
                      neural_policy=numeric["policy"],
                      neural_execution_receipt_sha256=numeric["execution_receipt"]["sha256"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, evaluate(args.lock, args.lock_sha256))


if __name__ == "__main__":
    main()

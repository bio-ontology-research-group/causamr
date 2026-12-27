"""Synthetic locked public evaluation and paired metric checks."""
import hashlib

import pytest

from causamr.core import SAUREUS_TAXON, digest, read_json, write_json
from causamr.outer_evaluation import PINNED_INPUTS, SCHEMA, arm_metrics, evaluate, paired_brier

TAXON = SAUREUS_TAXON
DRUG = "toy:drug"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def locked(tmp_path):
    def identity(name):
        return {"sample_id": name, "biosample": f"bio-{name}", "group": f"group-{name}", "taxon": TAXON,
                "genome_sha256": hashlib.sha256(name.encode()).hexdigest()}

    def reference(name, payload):
        file = tmp_path / name
        write_json(file, payload)
        return {"path": file.name, "sha256": sha(file)}

    pins = {name: reference(f"{name}.json", {"fixture": name}) for name in PINNED_INPUTS}
    split = {"schema": "nelly-amr-neural-splits-v1", "group_definition": "toy groups",
             "train": [identity("train")], "validation": [identity("validation")],
             "test": [identity("r-case"), identity("s-case"), identity("missing-label")]}
    split_ref = reference("split.json", split)
    trained = digest(sorted([*split["train"], *split["validation"]], key=lambda row: row["sample_id"]))
    artifacts = {arm: reference(f"fit-{arm}.json", {"fixture": arm}) for arm in ("candidate", "control")}
    fits = [{"outer_fold": "0", "taxon": TAXON, "drug": DRUG, "arm": arm,
             "scope": "outer_development_only", "identities_sha256": trained,
             "split_sha256": split_ref["sha256"], "artifact": artifact} for arm, artifact in artifacts.items()]
    preds, labels = [], []
    for sample, label in (("r-case", "R"), ("s-case", "S"), ("missing-label", None)):
        base = {"outer_fold": "0", "taxon": TAXON, "drug": DRUG, "sample_id": sample}
        labels.append({**base, "label": label})
        for arm, artifact in artifacts.items():
            abstain = arm == "candidate" and label is None
            probability = (0.9 if label == "R" else 0.1) if arm == "candidate" else 0.5
            preds.append({**base, "arm": arm, "status": "abstained" if abstain else "predicted",
                          "probability": None if abstain else probability, "fit_sha256": artifact["sha256"]})
    lock = {
        "schema": SCHEMA, "scope": "public_outer_only", "arms": ["candidate", "control"],
        "comparisons": [["candidate", "control"]], "pinned_inputs": pins, "splits": {"0": split_ref},
        "prediction_policy": "abstain_without_supported_observation_v1",
        "protected_identifiers": reference("holdout.json", {"sample_ids": ["private"]}),
        "drug_panel": {TAXON: [DRUG]}, "bootstrap_seed": 42, "bootstrap_replicates": 50,
        "bootstrap_minimum_valid_count": 30, "bootstrap_minimum_valid_fraction": .9,
        "fit_records": reference("fits.json", {"rows": fits}),
        "predictions": reference("preds.json", {"rows": preds,
                                               "prediction_policy": "abstain_without_supported_observation_v1"}),
        "outcomes": reference("outcomes.json", {"assay_policy_sha256": pins["assay_policy"]["sha256"],
                                                "rows": labels}),
    }
    file = tmp_path / "lock.json"
    write_json(file, lock)
    return file, lock


def test_locked_metrics_report_coverage_and_paired_groups(locked):
    path, _ = locked
    report = evaluate(path, sha(path))
    assert len(report["folds"]) == 2
    candidate = next(row for row in report["targets"] if row["arm"] == "candidate")
    assert candidate["eligible"] == 3 and candidate["scored"] == 2
    assert candidate["prediction_status"] == {"predicted": 2, "abstained": 1}
    assert candidate["brier"] == pytest.approx(0.01)
    paired = report["paired_brier"][0]
    assert paired["difference"] == pytest.approx(-0.24)
    assert paired["scored_pairs"] == paired["independent_groups"] == 2
    assert paired["valid_replicates"] == 50


def test_invalid_prediction_is_rejected_before_outcomes_open(locked):
    path, lock = locked
    predictions = path.parent / lock["predictions"]["path"]
    data = read_json(predictions)
    data["rows"].pop()
    write_json(predictions, data)
    lock["predictions"]["sha256"] = sha(predictions)
    lock["outcomes"]["path"] = "cannot-open-missing-file.json"
    write_json(path, lock)
    with pytest.raises(ValueError, match="Missing explicit prediction"):
        evaluate(path, sha(path))


def test_primary_abstention_is_rejected_before_outcomes_open(locked):
    path, lock = locked
    predictions = path.parent / lock["predictions"]["path"]
    data = read_json(predictions)
    lock["prediction_policy"] = data["prediction_policy"] = "allow_modeled_prior_v1"
    write_json(predictions, data)
    lock["predictions"]["sha256"] = sha(predictions)
    lock["outcomes"]["path"] = "cannot-open-missing-file.json"
    write_json(path, lock)
    with pytest.raises(ValueError, match="Primary prediction policy requires probabilities"):
        evaluate(path, sha(path))


@pytest.mark.parametrize("has_fit", [False, True])
def test_primary_unsupported_requires_no_fit(locked, has_fit):
    path, lock = locked
    fit_records = path.parent / lock["fit_records"]["path"]
    predictions = path.parent / lock["predictions"]["path"]
    fits = read_json(fit_records)
    data = read_json(predictions)
    lock["prediction_policy"] = data["prediction_policy"] = "allow_modeled_prior_v1"
    candidate = next(row for row in fits["rows"] if row["arm"] == "candidate")
    if not has_fit:
        candidate["artifact"] = None
    for row in data["rows"]:
        if row["arm"] == "candidate":
            row.update(status="unsupported", probability=None)
            if not has_fit:
                row["fit_sha256"] = None
    write_json(fit_records, fits)
    write_json(predictions, data)
    lock["fit_records"]["sha256"] = sha(fit_records)
    lock["predictions"]["sha256"] = sha(predictions)
    if has_fit:
        lock["outcomes"]["path"] = "cannot-open-missing-file.json"
    write_json(path, lock)
    if has_fit:
        with pytest.raises(ValueError, match="status or artifact binding mismatch"):
            evaluate(path, sha(path))
    else:
        report = evaluate(path, sha(path))
        target = next(row for row in report["targets"] if row["arm"] == "candidate")
        assert target["prediction_status"] == {"unsupported": 3}


def test_single_class_brier_and_one_group_bootstrap():
    metrics = arm_metrics([("R", "predicted", 0.75), ("R", "unsupported", None)])
    assert metrics["brier"] == pytest.approx(0.0625)
    assert metrics["roc_auc"] is None and metrics["average_precision"] is None
    paired = paired_brier({"group": [-0.1, 0.2]}, 1, 50)
    assert paired["difference"] == pytest.approx(0.05)
    assert paired["group_bootstrap_95_interval"] is None


def test_paired_macro_keeps_common_support_and_joint_group_resampling(locked):
    path, _ = locked
    report = evaluate(path, sha(path))["paired_macro_brier"][0]
    assert report["difference"] == pytest.approx(-0.24)
    assert report["planned_common_cells"] == [{"outer": "0", "taxon": TAXON, "drug": DRUG}]
    assert report["scored_cells"][0]["paired_samples"] == 2
    assert report["valid_replicates"] + report["invalid_replicates"] == 50


def test_macro_never_subtracts_different_per_arm_targets():
    from causamr.outer_evaluation import paired_macro

    one = ("0", TAXON, "sample", "one")
    two = ("0", TAXON, "sample", "two")
    expected = {one: (TAXON, "group"), two: (TAXON, "group")}
    predictions = {(one, "candidate"): ("predicted", 0.8), (one, "control"): ("predicted", 0.5),
                   (two, "candidate"): ("unsupported", None), (two, "control"): ("predicted", 0.99)}
    fits = {("0", TAXON, d, arm) for d, arm in (("one", "candidate"), ("one", "control"), ("two", "control"))}
    report = paired_macro(expected, fits, predictions, {one: "R", two: "R"}, "candidate", "control", 0, 20)
    assert report["difference"] == pytest.approx(-0.21)
    assert [cell["drug"] for cell in report["unsupported_cells"]] == ["two"]
    assert report["group_bootstrap_95_interval"] is None


def test_sparse_paired_labels_do_not_generate_misleading_interval():
    from causamr.outer_evaluation import paired_macro

    expected = {("0", TAXON, f"case-{i}", DRUG): (TAXON, f"group-{i}") for i in range(20)}
    fits = {("0", TAXON, DRUG, arm) for arm in ("candidate", "control")}
    predictions = {(key, arm): ("predicted", p) for key in expected
                   for arm, p in (("candidate", 0.8), ("control", 0.5))}
    outcomes = {key: "R" if key[2] == "case-0" else None for key in expected}
    report = paired_macro(expected, fits, predictions, outcomes, "candidate", "control", 1, 500, 100, .9)
    assert report["difference"] == pytest.approx(-0.21)
    assert report["valid_replicates"] + report["invalid_replicates"] == 500
    assert report["valid_replicates"] >= 100
    assert report["group_bootstrap_95_interval"] is None
    assert report["interval_status"] == "too_few_valid_group_bootstrap_replicates"


def test_bootstrap_keeps_cross_drug_group_contrasts_together():
    from causamr.outer_evaluation import paired_macro

    roster, forecasts, outcomes = {}, {}, {}
    for sample in ("a", "b"):
        for drug in ("one", "two"):
            key = ("0", TAXON, sample, drug)
            roster[key] = (TAXON, f"group-{sample}")
            outcomes[key] = "R"
            candidate_better = (sample == "a") == (drug == "one")
            forecasts[key, "candidate"] = ("predicted", 1.0 if candidate_better else 0.5)
            forecasts[key, "control"] = ("predicted", 0.5 if candidate_better else 1.0)
    fits = {("0", TAXON, drug, arm) for drug in ("one", "two") for arm in ("candidate", "control")}
    report = paired_macro(roster, fits, forecasts, outcomes, "candidate", "control", 7, 150, 100, .9)
    assert report["difference"] == 0
    assert report["group_bootstrap_95_interval"] == [0, 0]
    assert report["valid_replicates"] == 150

def test_four_arm_interaction_common_rows_and_resampling():
    from causamr.outer_evaluation import transfer_macro
    roles={'species_with':'sw','joint_with':'jw','species_without':'sn','joint_without':'jn'}
    keys=[('0',TAXON,'a','d'),('0',TAXON,'b','d'),('1',TAXON,'c','d')]
    expected={k:(TAXON,'g'+k[2]) for k in keys};fits={('0',TAXON,'d',a) for a in roles.values()} | {('1',TAXON,'d',a) for a in roles.values()}
    outcomes={keys[0]:'R',keys[1]:'S',keys[2]:'R'};pred={}
    for k in keys:
        label=outcomes[k]; probabilities=([.8,.9,.6,.7] if label=='R' else [.2,.1,.4,.3])
        for a,p in zip(roles.values(),probabilities):pred[k,a]=('predicted',p)
    report=transfer_macro(expected,fits,pred,outcomes,roles,TAXON,0,100,2,.1)
    assert report['scores']['species_with']==pytest.approx(.04)
    assert report['scores']['joint_with']==pytest.approx(.01)
    assert report['scores']['species_without']==pytest.approx(.16)
    assert report['scores']['joint_without']==pytest.approx(.09)
    assert report['scores']['interaction']==pytest.approx(.04)
    assert report['valid_replicates']+report['invalid_replicates']==100
    reverse=transfer_macro(dict(reversed(list(expected.items()))),fits,dict(reversed(list(pred.items()))),outcomes,roles,TAXON,0,100,2,.1)
    assert report==reverse
    pred[keys[1],'jn']=('abstained',None)
    excluded=transfer_macro(expected,fits,pred,outcomes,roles,TAXON,0,100,2,.1)
    assert next(x for x in excluded['coverage'] if x['outer']=='0')['counts']['missing_arm_prediction']==1
    assert excluded['valid_replicates']+excluded['invalid_replicates']==100
    # Identical paired transfer effects yield a zero interaction in each valid draw.
    for k in keys:
        for a,p in zip(roles.values(),[.6,.8,.6,.8]):pred[k,a]=('predicted',p)
    zero=transfer_macro(expected,fits,pred,outcomes,roles,TAXON,0,100,2,.1)
    assert zero['scores']['interaction']==pytest.approx(0)
    assert zero['group_bootstrap_95_interval']==pytest.approx([0,0])


def test_invalid_four_arm_lock_rejected_before_outcomes(locked):
    path,lock=locked
    lock['transfer_comparisons']=[{'species_with':'candidate','joint_with':'candidate','species_without':'control','joint_without':'control'}]
    lock['outcomes']['path']='must-not-open.json';write_json(path,lock)
    with pytest.raises(ValueError,match='four-arm'):evaluate(path,sha(path))

def test_four_arm_missing_fit_rejected_before_outcomes(locked):
    path,lock=locked
    lock['arms']=['candidate','control','new-one','new-two']
    lock['transfer_comparisons']=[{'species_with':'candidate','joint_with':'control','species_without':'new-one','joint_without':'new-two'}]
    lock['outcomes']['path']='must-not-open.json';write_json(path,lock)
    with pytest.raises(ValueError,match='explicit fitted or unsupported receipt'):evaluate(path,sha(path))

def test_four_arm_unsupported_cells_no_labels_and_single_group():
    from causamr.outer_evaluation import transfer_macro
    roles={'species_with':'sw','joint_with':'jw','species_without':'sn','joint_without':'jn'}
    k=('0',TAXON,'a','d');expected={k:(TAXON,'g')};fits={('0',TAXON,'d',a) for a in roles.values()}
    preds={(k,a):('predicted',.5) for a in roles.values()}
    missing=transfer_macro(expected,fits,preds,{k:None},roles,TAXON,0,50,2,.1)
    assert missing['scores'] is None and missing['coverage'][0]['counts']['missing_or_nonbinary_label']==1
    single=transfer_macro(expected,fits,preds,{k:'R'},roles,TAXON,0,50,2,.1)
    assert single['interval_status']=='too_few_independent_groups' and len(single['single_group_bootstrap_scopes_held_fixed'])==1
    unsupported=transfer_macro(expected,fits-{('0',TAXON,'d','jn')},preds,{k:'R'},roles,TAXON,0,50,2,.1)
    assert unsupported['coverage'][0]['supported_all_four'] is False and unsupported['coverage'][0]['counts']['unsupported_fit']==1

def test_four_arm_nonuniform_fold_drug_species_macro():
    from causamr.core import MTBC_TAXON
    from causamr.outer_evaluation import transfer_macro
    roles={'species_with':'sw','joint_with':'jw','species_without':'sn','joint_without':'jn'}
    expected={};outcomes={};predictions={};fits=set()
    def add(outer,taxon,drug,sample,probability):
        key=(outer,taxon,sample,drug);expected[key]=(taxon,'group-'+sample);outcomes[key]='S'
        for arm in roles.values():
            predictions[key,arm]=('predicted',probability);fits.add((outer,taxon,drug,arm))
    for sample in ('a','b','c'):add('0',TAXON,'d1',sample,0.)
    add('1',TAXON,'d1','d',1.)
    add('0',TAXON,'d2','a',.5);add('1',TAXON,'d2','d',.5)
    add('0',MTBC_TAXON,'d1','z',.2)
    sa=transfer_macro(expected,fits,predictions,outcomes,roles,TAXON,3,40,2,.1)
    tb=transfer_macro(expected,fits,predictions,outcomes,roles,MTBC_TAXON,3,40,2,.1)
    assert sa['scores']['species_with']==pytest.approx(.375)  # mean(d1: (.0+1)/2, d2: (.25+.25)/2)
    assert sa['scores']['species_with']!=pytest.approx(.25)  # pooled six rows
    assert tb['scores']['species_with']==pytest.approx(.04)


def test_four_arm_cross_drug_opposing_effects_share_draws():
    from causamr.outer_evaluation import transfer_macro
    roles={'species_with':'sw','joint_with':'jw','species_without':'sn','joint_without':'jn'}
    expected={};outcomes={};predictions={};fits=set()
    for sample in ('a','b'):
        for drug in ('d1','d2'):
            key=('0',TAXON,sample,drug);expected[key]=(TAXON,'group-'+sample);outcomes[key]='S'
            # Every group has opposite transfer effects across drugs; shared draws cancel exactly.
            positive=(sample=='a')==(drug=='d1')
            probabilities=[0.,.5,0.,0.] if positive else [.5,0.,0.,0.]
            for arm,p in zip(roles.values(),probabilities):
                predictions[key,arm]=('predicted',p);fits.add(('0',TAXON,drug,arm))
    report=transfer_macro(expected,fits,predictions,outcomes,roles,TAXON,2,100,2,.1)
    assert report['valid_replicates']==100 and report['invalid_replicates']==0
    assert report['scores']['interaction']==pytest.approx(0)
    assert report['group_bootstrap_95_interval']==pytest.approx([0,0])


def test_successful_locked_four_arm_evaluation_serializes(locked):
    import json

    path, lock = locked
    fits_path = path.parent / lock["fit_records"]["path"]
    predictions_path = path.parent / lock["predictions"]["path"]
    fits = read_json(fits_path)
    predictions = read_json(predictions_path)
    for original, new_arm in (("candidate", "candidate_without"), ("control", "control_without")):
        original_fit = next(row for row in fits["rows"] if row["arm"] == original)
        artifact = path.parent / ("fit-" + new_arm + ".json")
        write_json(artifact, {"fixture": new_arm})
        artifact_ref = {"path": artifact.name, "sha256": sha(artifact)}
        fits["rows"].append({**original_fit, "arm": new_arm, "artifact": artifact_ref})
        originals = [row for row in predictions["rows"] if row["arm"] == original]
        predictions["rows"].extend({**row, "arm": new_arm, "fit_sha256": artifact_ref["sha256"]}
                                   for row in originals)
    write_json(fits_path, fits)
    write_json(predictions_path, predictions)
    lock["fit_records"]["sha256"] = sha(fits_path)
    lock["predictions"]["sha256"] = sha(predictions_path)
    lock["arms"] += ["candidate_without", "control_without"]
    lock["transfer_comparisons"] = [{"species_with": "control", "joint_with": "candidate",
                                     "species_without": "control_without", "joint_without": "candidate_without"}]
    write_json(path, lock)
    report = evaluate(path, sha(path))
    transfer = report["transfer_macro_brier"][0]
    assert transfer["scores"]["interaction"] == pytest.approx(0)
    assert transfer["scores"]["with_transfer_difference"] == pytest.approx(-0.24)
    assert transfer["coverage"][0]["counts"] == {"common_scored": 2, "missing_or_nonbinary_label": 1}
    assert json.loads(json.dumps(report, allow_nan=False))["transfer_macro_brier"] == report["transfer_macro_brier"]

"""Species-scoped graph projection and standard-library research inference."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

SCHEMA = "nelly-knowledge-ast-v1"
EVIDENCE_SCHEMA = "nelly-amr-evidence-v1"
GRAPH_SCHEMA = "nelly-amr-knowledge-v2"
MODEL_SCHEMA = "nelly-amr-model-v2"
REPORT_SCHEMA = "nelly-amr-report-v2"
SAUREUS_TAXON = "NCBITaxon:1280"
MTBC_TAXON = "NCBITaxon:77643"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def validate_graph(graph):
    if graph.get("schema") != SCHEMA or not graph.get("version"):
        raise ValueError("Graph requires schema and version")
    nodes = {n["id"]: n for n in graph["nodes"]}
    if len(nodes) != len(graph["nodes"]) or not nodes:
        raise ValueError("Graph node IDs must be unique and nonempty")
    for name, node in nodes.items():
        if not name or node.get("kind") not in {"feature", "term"}:
            raise ValueError("Nodes require a nonempty ID and kind feature or term")
        if node["kind"] == "term" and not node.get("source"):
            raise ValueError("Knowledge terms require source identifiers")
    parents = {name: [] for name in nodes}
    seen = set()
    for edge in graph["edges"]:
        child, parent, relation = edge["subject"], edge["object"], edge["relation"]
        if child not in nodes or parent not in nodes or not edge.get("source"):
            raise ValueError("Edges require existing nodes and a source")
        expected = "annotated_with" if nodes[child]["kind"] == "feature" else "is_a"
        if relation != expected or nodes[parent]["kind"] != "term":
            raise ValueError("Only feature annotations and term is_a edges are supported")
        key = (child, parent, relation)
        if key in seen:
            raise ValueError("Duplicate graph edge")
        seen.add(key)
        parents[child].append(parent)
    completed, active = {}, set()

    def ancestors(node):
        if node in active:
            raise ValueError("Knowledge graph contains a cycle")
        if node not in completed:
            active.add(node)
            result = set()
            for parent in parents[node]:
                result.add(parent)
                result.update(ancestors(parent))
            active.remove(node)
            completed[node] = result
        return completed[node]

    for node in nodes:
        ancestors(node)
    return {node: sorted(completed[node]) for node in nodes
            if nodes[node]["kind"] == "feature"}


def fit_encoder(rows, graph):
    mapping = validate_graph(graph)
    raw = sorted({f for row in rows for f in row["features"]})
    terms = sorted({term for row in rows for f in row["features"]
                    for term in mapping.get(f, [])})
    n = len(rows)
    documents = [set(t for f in row["features"] for t in mapping.get(f, [])) for row in rows]
    idf = [math.log((n + 1) / (sum(t in doc for doc in documents) + 1)) + 1 for t in terms]
    return {"raw": raw, "terms": terms, "idf": idf, "mapping": mapping}


def encode(row, encoder, weight, mode="typed"):
    features = set(row["features"])
    raw = [float(f in features) for f in encoder["raw"]]
    present = {t for f in features for t in encoder["mapping"].get(f, [])}
    knowledge = [idf if term in present else 0.0
                 for term, idf in zip(encoder["terms"], encoder["idf"])]

    def normalise(values):
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values] if norm else values

    if mode == "raw":
        return normalise(raw)
    if mode == "flat":
        return normalise(raw + knowledge)
    if mode != "typed" or weight < 0 or not math.isfinite(weight):
        raise ValueError("Invalid encoding mode or knowledge weight")
    return normalise(raw) + [math.sqrt(weight) * v for v in normalise(knowledge)]


def sigmoid(score):
    if score >= 0:
        return 1 / (1 + math.exp(-score))
    e = math.exp(score)
    return e / (1 + e)


def predict_probability(row, model):
    values = encode(row, model["encoder"], model["weight"], model["mode"])
    if len(values) != len(model["coefficients"]):
        raise ValueError("Model coefficient dimension mismatch")
    score = model["intercept"] + sum(v * c for v, c in zip(values, model["coefficients"]))
    if not math.isfinite(score):
        raise ValueError("Model prediction score must be finite")
    return sigmoid(score)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _text_list(value):
    return (isinstance(value, list) and all(_text(item) for item in value)
            and len(set(value)) == len(value))


def feature_node_id(taxon, feature):
    """Build a globally unique ID from a taxon and its local diagnostic ID."""
    if not _text(taxon) or "|" in taxon or not _text(feature):
        raise ValueError("Feature nodes require a valid taxon and local feature ID")
    return f"{taxon}|{feature}"


def _drug_names(nodes):
    names = {}
    for node in nodes:
        if node.get("kind") != "term" or node.get("category") != "drug":
            continue
        labels = node.get("aliases", [])
        if not _text_list(labels) or ("label" in node and not _text(node["label"])):
            raise ValueError("Drug terms require valid labels and aliases")
        for label in labels + ([node["label"]] if "label" in node else []):
            key = label.strip().casefold()
            if key in names and names[key] != node["id"]:
                raise ValueError(f"Ambiguous drug label or alias: {label}")
            names[key] = node["id"]
    return names


def _project_graph(graph, taxon):
    if not _text(taxon) or "|" in taxon:
        raise ValueError("Graph projection requires a taxon")
    if (not isinstance(graph, dict) or graph.get("schema") != GRAPH_SCHEMA
            or not _text(graph.get("version"))):
        raise ValueError("Expected a versioned v2 knowledge graph")
    if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
        raise ValueError("Graph requires nodes and edges lists")

    nodes, selected = {}, {}
    for node in graph["nodes"]:
        if not isinstance(node, dict) or not _text(node.get("id")) or node["id"] in nodes:
            raise ValueError("Graph node IDs must be unique and nonempty")
        name = node["id"]
        if node.get("kind") == "term":
            if not _text(node.get("source")) or "taxon" in node:
                raise ValueError("Shared terms require a source and no taxon")
            selected[name] = deepcopy(node)
        elif node.get("kind") == "feature":
            if name != feature_node_id(node.get("taxon"), node.get("feature")):
                raise ValueError("Feature node ID does not match its taxon and local feature")
            if node["taxon"] == taxon:
                selected[name] = {"id": node["feature"], "kind": "feature"}
        else:
            raise ValueError("Expected a feature or term node")
        nodes[name] = node

    edges, seen = [], set()
    for edge in graph["edges"]:
        if not isinstance(edge, dict) or not all(
                _text(edge.get(key)) for key in ("subject", "object", "relation", "source")):
            raise ValueError("Edges require subject, object, relation and source")
        subject, object_, relation = edge["subject"], edge["object"], edge["relation"]
        if subject not in nodes or object_ not in nodes or nodes[object_]["kind"] != "term":
            raise ValueError("Edges must connect existing nodes and point to a term")
        child = nodes[subject]
        if child["kind"] == "feature":
            if relation != "annotated_with" or edge.get("taxon") != child["taxon"]:
                raise ValueError("Feature annotations require the feature node's taxon")
        elif relation != "is_a" or "taxon" in edge:
            raise ValueError("Shared terms only support unscoped is_a edges")
        key = subject, object_, relation
        if key in seen:
            raise ValueError("Duplicate graph edge")
        seen.add(key)
        if subject in selected:
            projected = {key: deepcopy(value) for key, value in edge.items() if key != "taxon"}
            projected["subject"] = selected[subject]["id"]
            edges.append(projected)

    projected = {"schema": SCHEMA, "version": graph["version"],
                 "nodes": list(selected.values()), "edges": edges,
                 "provenance": {"graph_sha256": digest(graph), "taxon": taxon}}
    return projected, validate_graph(projected), _drug_names(projected["nodes"])


def project_graph(graph, taxon):
    """Return the legacy graph shape for one taxon with full-graph provenance."""
    return _project_graph(graph, taxon)[0]


def _sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def validate_evidence(evidence):
    if not isinstance(evidence, dict) or evidence.get("schema") != EVIDENCE_SCHEMA:
        raise ValueError("Expected normalized AMR evidence")
    if not all(_text(evidence.get(key)) for key in ("sample_id", "taxon",
                                                   "feature_version", "qc_status")):
        raise ValueError("Evidence requires a sample, taxon, feature version and QC status")
    if not all(_text_list(evidence.get(key)) for key in ("features", "incomplete_features")):
        raise ValueError("Evidence requires lists of unique diagnostic feature IDs")
    if (type(evidence.get("species_confirmed")) is not bool
            or not isinstance(evidence.get("baseline_calls"), dict)
            or not all(_text(key) for key in evidence["baseline_calls"])
            or not isinstance(evidence.get("provenance"), dict)
            or not _sha256(evidence.get("source_sha256"))):
        raise ValueError("Evidence requires species confirmation, baseline calls and source provenance")


def _finite(value):
    if type(value) in (int, float):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    return False


def _validate_drug_model(model, mapping):
    if not isinstance(model, dict) or model.get("mode") not in ("raw", "flat", "typed"):
        raise ValueError("Unknown model encoding mode")
    for key in ("weight", "intercept", "threshold"):
        if not _finite(model.get(key)):
            raise ValueError(f"Model {key} must be finite")
    if model["weight"] < 0 or not 0 <= model["threshold"] <= 1:
        raise ValueError("Model requires a nonnegative weight and a threshold in [0, 1]")
    if type(model.get("deployment_eligible", False)) is not bool:
        raise ValueError("Model eligibility must be boolean")

    encoder = model.get("encoder")
    if not isinstance(encoder, dict) or not all(_text_list(encoder.get(key)) for key in ("raw", "terms")):
        raise ValueError("Model encoder requires unique raw feature and term vocabularies")
    raw, terms = encoder["raw"], encoder["terms"]
    idf = encoder.get("idf")
    if (not isinstance(idf, list) or len(idf) != len(terms)
            or any(not _finite(value) or value <= 0 for value in idf)):
        raise ValueError("Model IDF weights must be finite, positive and aligned with terms")
    if encoder.get("mapping") != mapping:
        raise ValueError("Model encoder does not match the selected taxon's graph")
    reachable = {term for feature in raw for term in mapping.get(feature, [])}
    if not set(terms).issubset(reachable):
        raise ValueError("Model vocabulary contains terms unreachable from its raw features")

    coefficients = model.get("coefficients")
    dimension = len(raw) if model["mode"] == "raw" else len(raw) + len(terms)
    if not isinstance(coefficients, list) or len(coefficients) != dimension:
        raise ValueError("Model coefficient dimension mismatch")
    if not all(_finite(value) for value in coefficients):
        raise ValueError("Model coefficients must be finite")


def _validate_model(bundle, evidence, projected, mapping):
    if not isinstance(bundle, dict) or bundle.get("schema") != MODEL_SCHEMA:
        raise ValueError("Unsupported model schema")
    if bundle.get("taxon") != evidence["taxon"]:
        raise ValueError("Model taxon does not match evidence taxon")
    if bundle.get("graph_sha256") != projected["provenance"]["graph_sha256"]:
        raise ValueError("Model graph checksum mismatch")
    if ("projected_graph_sha256" in bundle
            and bundle["projected_graph_sha256"] != digest(projected)):
        raise ValueError("Model projected graph checksum mismatch")
    if "graph_version" in bundle and bundle["graph_version"] != projected["version"]:
        raise ValueError("Model graph version mismatch")
    if bundle.get("feature_version") != evidence["feature_version"]:
        raise ValueError("Model feature version does not match evidence feature version")
    models = bundle.get("models")
    if not isinstance(models, dict) or not all(_text(drug) for drug in models):
        raise ValueError("Expected a mapping of drug IDs to model parameters")
    for model in models.values():
        _validate_drug_model(model, mapping)
    body = {key: value for key, value in bundle.items() if key != "sha256"}
    if bundle.get("sha256") != digest(body):
        raise ValueError("Model artifact checksum mismatch")


def _prediction(evidence, model, reasons, synthetic):
    encoder = model["encoder"]
    features = evidence["features"]
    unknown = sorted(set(features) - set(encoder["raw"]))
    vocabulary = set(encoder["terms"])
    unmapped = [feature for feature in unknown
                if vocabulary.isdisjoint(encoder["mapping"].get(feature, []))]
    if unmapped or (unknown and (model["mode"] == "raw" or model["weight"] == 0)):
        reasons.append("unrepresented_diagnostic_evidence")
    if not model.get("deployment_eligible", False) or synthetic:
        reasons.append("insufficient_development_labels")
    probability = None if reasons else predict_probability(evidence, model)
    return {
        "clinical_call": None,
        "research_call": ("no_call" if probability is None else
                          "R" if probability >= model["threshold"] else "S"),
        "probability_resistant": probability,
        "probability_calibration": "not_established",
        "threshold": model["threshold"],
        "reasons": reasons,
        "features_unseen_in_training": unknown,
        "knowledge_terms": sorted({term for feature in features
                                   for term in encoder["mapping"].get(feature, [])
                                   if term in vocabulary and evidence["species_confirmed"]}),
    }


def build_report(evidence, graph, model=None):
    """Compare already-observed evidence with the graph and optional taxon model."""
    validate_evidence(evidence)
    taxon = evidence["taxon"]
    projected, mapping, drug_names = _project_graph(graph, taxon)
    model_sha256, predictions, reasons = None, {}, []
    if not evidence["species_confirmed"]:
        reasons.append("species_not_confirmed")
    if evidence["qc_status"] != "pass":
        reasons.append("qc_not_pass")
    if evidence["incomplete_features"]:
        reasons.append("incomplete_diagnostic_evidence")
    if model is not None:
        _validate_model(model, evidence, projected, mapping)
        model_sha256 = model["sha256"]
        predictions = {drug: _prediction(evidence, drug_model, list(reasons),
                                         model.get("synthetic", False))
                       for drug, drug_model in model["models"].items()}
    features = evidence["features"]
    matched = {feature: mapping[feature] for feature in features if mapping.get(feature)
               and evidence["species_confirmed"]}
    drugs = set(evidence["baseline_calls"]) | set(predictions)
    identities = {drug: drug_names[key] for drug in sorted(drugs)
                  if (key := drug.strip().casefold()) in drug_names}
    return {
        "schema": REPORT_SCHEMA,
        "sample_id": evidence["sample_id"],
        "taxon": taxon,
        "status": "research_only_not_clinically_validated",
        "graph_sha256": projected["provenance"]["graph_sha256"],
        "graph_version": projected["version"],
        "evidence_sha256": digest(evidence),
        "source_sha256": evidence["source_sha256"],
        "model_sha256": model_sha256,
        "model_status": "available" if predictions else "not_trained",
        "baseline_calls": deepcopy(evidence["baseline_calls"]),
        "drug_identities": identities,
        "matched_knowledge": matched,
        "observed_features": list(features),
        "incomplete_features": list(evidence["incomplete_features"]),
        "qc_status": evidence["qc_status"],
        "species_confirmed": evidence["species_confirmed"],
        "feature_version": evidence["feature_version"],
        "reasons": reasons,
        "predictions": predictions,
        "interpretation": "Knowledge terms group diagnostic annotations. Research predictions require clinical validation.",
    }



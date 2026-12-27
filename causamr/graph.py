#!/usr/bin/env python3
"""Assemble a shared graph from explicitly scoped legacy graph inputs."""
import argparse

if __package__:
    from .core import GRAPH_SCHEMA, digest, feature_node_id, project_graph, read_json, validate_graph, write_json
else:
    from core import GRAPH_SCHEMA, digest, feature_node_id, project_graph, read_json, validate_graph, write_json


def _add(entries, key, value):
    if key in entries and entries[key] != value:
        raise ValueError(f"Conflicting shared graph metadata for {key}")
    entries[key] = value


def assemble_graph(graphs, version):
    """Merge v1 graphs keyed by the taxon supplying their observed annotations."""
    if not graphs:
        raise ValueError("At least one scoped source graph is required")
    nodes, edges, sources = {}, {}, {}
    for taxon, graph in sorted(graphs.items()):
        validate_graph(graph)
        if graph.get("provenance", {}).get("taxon", taxon) != taxon:
            raise ValueError("Source graph taxon does not match the requested taxon")
        sources[taxon] = digest(graph)
        features = {}
        for node in graph["nodes"]:
            if node["kind"] == "feature":
                feature = node["id"]
                features[feature] = feature_node_id(taxon, feature)
                node = {**node, "id": features[feature], "taxon": taxon, "feature": feature}
            _add(nodes, node["id"], node)
        for edge in graph["edges"]:
            if edge["relation"] == "annotated_with":
                edge = {**edge, "subject": features[edge["subject"]], "taxon": taxon}
            key = edge["subject"], edge["object"], edge["relation"]
            _add(edges, key, edge)
    combined = {
        "schema": GRAPH_SCHEMA, "version": version,
        "nodes": [nodes[key] for key in sorted(nodes)],
        "edges": [edges[key] for key in sorted(edges)],
        "provenance": {"sources_sha256": sources},
    }
    for taxon in graphs:
        project_graph(combined, taxon)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", metavar="TAXON=GRAPH", action="append", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    graphs = {}
    for source in args.source:
        taxon, separator, path = source.partition("=")
        if not separator or not taxon or not path or taxon in graphs:
            parser.error("Each --source must use one unique TAXON=GRAPH pair")
        graphs[taxon] = read_json(path)
    write_json(args.output, assemble_graph(graphs, args.version))


if __name__ == "__main__":
    main()

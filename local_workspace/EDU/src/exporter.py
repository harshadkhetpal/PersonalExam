from __future__ import annotations

import csv
import io

from src.models import KnowledgeGraph


def _escape_mermaid_label(text: str) -> str:
    return text.replace('"', '\\"')


def export_mermaid(graph: KnowledgeGraph) -> str:
    lines = ["graph TD"]

    for concept in graph.concepts:
        label = _escape_mermaid_label(concept.name)
        lines.append(f'    {concept.id}["{label}"]')

    for relation in graph.relations:
        edge_label = _escape_mermaid_label(relation.relation_type)
        lines.append(f"    {relation.source_id} -->|{edge_label}| {relation.target_id}")

    return "\n".join(lines)


def export_nodes_csv(graph: KnowledgeGraph) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["id", "name", "definition", "aliases", "source_files", "topic"])
    for concept in graph.concepts:
        writer.writerow(
            [
                concept.id,
                concept.name,
                concept.definition,
                "|".join(concept.aliases),
                "|".join(concept.source_files),
                graph.topic,
            ]
        )
    return buffer.getvalue()


def export_edges_csv(graph: KnowledgeGraph) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["source_id", "relation_type", "target_id", "reason"])
    for relation in graph.relations:
        writer.writerow(
            [relation.source_id, relation.relation_type, relation.target_id, relation.reason]
        )
    return buffer.getvalue()


def _escape_cypher(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def export_cypher(graph: KnowledgeGraph) -> str:
    lines: list[str] = [
        "// Generated knowledge graph import script",
        f'// Topic: {graph.topic}',
        "",
    ]

    for concept in graph.concepts:
        lines.append(
            'MERGE (c:Concept {id: "%s"}) '
            'SET c.name = "%s", c.definition = "%s", c.aliases = "%s", c.topic = "%s";'
            % (
                _escape_cypher(concept.id),
                _escape_cypher(concept.name),
                _escape_cypher(concept.definition),
                _escape_cypher("|".join(concept.aliases)),
                _escape_cypher(graph.topic),
            )
        )

    if graph.concepts and graph.relations:
        lines.append("")

    for relation in graph.relations:
        lines.append(
            'MATCH (a:Concept {id: "%s"}), (b:Concept {id: "%s"}) '
            'MERGE (a)-[r:PREREQUISITE]->(b) '
            'SET r.relation_type = "%s", r.reason = "%s";'
            % (
                _escape_cypher(relation.source_id),
                _escape_cypher(relation.target_id),
                _escape_cypher(relation.relation_type),
                _escape_cypher(relation.reason),
            )
        )

    return "\n".join(lines).strip() + "\n"

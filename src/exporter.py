from __future__ import annotations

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

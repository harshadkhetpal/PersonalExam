from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import networkx as nx

from src.config import Settings
from src.exporter import export_cypher, export_edges_csv, export_mermaid, export_nodes_csv
from src.models import Concept, KnowledgeGraph, Relation
from src.pipeline import ImageGraphOutput, KnowledgeGraphPipeline
from src.utils.io_utils import ensure_dir, write_json, write_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from langchain_neo4j import Neo4jGraph
except ImportError:
    try:
        from langchain_community.graphs import Neo4jGraph
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Missing dependency: langchain-neo4j (or langchain-community). "
            "Please run `pip install -r requirements.txt` first."
        ) from exc


def _normalize_name(name: str) -> str:
    return "".join(name.lower().split())


def _merge_outputs(outputs: list[ImageGraphOutput]) -> KnowledgeGraph:
    concept_acc: dict[str, dict[str, object]] = {}
    pending_relations: list[tuple[str, str, str, str]] = []

    for output in outputs:
        local_id_to_key: dict[str, str] = {}

        for concept in output.graph.concepts:
            key = _normalize_name(concept.name)
            if not key:
                continue

            local_id_to_key[concept.id] = key
            if key not in concept_acc:
                concept_acc[key] = {
                    "name": concept.name,
                    "definition": concept.definition,
                    "aliases": set(concept.aliases),
                    "source_files": set(concept.source_files),
                }
            else:
                entry = concept_acc[key]
                if concept.definition and not str(entry["definition"]).strip():
                    entry["definition"] = concept.definition
                entry["aliases"].update(concept.aliases)  # type: ignore[union-attr]
                entry["source_files"].update(concept.source_files)  # type: ignore[union-attr]

        for relation in output.graph.relations:
            source_key = local_id_to_key.get(relation.source_id)
            target_key = local_id_to_key.get(relation.target_id)
            if not source_key or not target_key or source_key == target_key:
                continue

            relation_type = relation.relation_type.strip() or "prerequisite"
            pending_relations.append((source_key, target_key, relation_type, relation.reason.strip()))

    sorted_keys = sorted(concept_acc.keys())
    key_to_global_id = {key: f"N{idx:04d}" for idx, key in enumerate(sorted_keys, start=1)}

    merged_concepts: list[Concept] = []
    for key in sorted_keys:
        data = concept_acc[key]
        merged_concepts.append(
            Concept(
                id=key_to_global_id[key],
                name=str(data["name"]),
                definition=str(data["definition"]),
                aliases=sorted(data["aliases"]),  # type: ignore[arg-type]
                source_files=sorted(data["source_files"]),  # type: ignore[arg-type]
            )
        )

    relation_map: dict[tuple[str, str, str], str] = {}
    for source_key, target_key, relation_type, reason in pending_relations:
        source_id = key_to_global_id.get(source_key)
        target_id = key_to_global_id.get(target_key)
        if not source_id or not target_id:
            continue
        dedup_key = (source_id, target_id, relation_type)
        if dedup_key not in relation_map:
            relation_map[dedup_key] = reason
        elif reason and not relation_map[dedup_key]:
            relation_map[dedup_key] = reason

    merged_relations = [
        Relation(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            reason=reason,
        )
        for (source_id, target_id, relation_type), reason in sorted(relation_map.items())
    ]

    return KnowledgeGraph(
        topic="高中数学知识图谱",
        concepts=merged_concepts,
        relations=merged_relations,
        metadata={"image_count": str(len(outputs))},
    )


def _resolve_neo4j_config(args: argparse.Namespace) -> tuple[str, str, str, str]:
    uri = args.neo4j_uri.strip() or os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    username = args.neo4j_username.strip() or os.getenv("NEO4J_USERNAME", "neo4j").strip()
    password = args.neo4j_password.strip() or os.getenv("NEO4J_PASSWORD", "").strip()
    database = args.neo4j_database.strip() or os.getenv("NEO4J_DATABASE", "neo4j").strip()

    if not password:
        raise ValueError("Missing NEO4J_PASSWORD.")

    return uri, username, password, database


def _write_merged_exports(graph: KnowledgeGraph, output_dir: Path) -> None:
    ensure_dir(output_dir)
    write_json(output_dir / "merged_kg.json", graph.to_dict())
    write_text(output_dir / "merged_nodes.csv", export_nodes_csv(graph))
    write_text(output_dir / "merged_edges.csv", export_edges_csv(graph))
    write_text(output_dir / "merged_kg.cypher", export_cypher(graph))
    write_text(output_dir / "merged_mindmap.mmd", export_mermaid(graph))


def _load_graph_into_neo4j(
    graph: KnowledgeGraph,
    neo4j_graph: Neo4jGraph,
    clear_existing: bool = True,
) -> None:
    if clear_existing:
        neo4j_graph.query("MATCH (n:Concept) DETACH DELETE n")

    node_rows = [
        {
            "id": concept.id,
            "name": concept.name,
            "definition": concept.definition,
            "aliases": concept.aliases,
            "source_files": concept.source_files,
            "topic": graph.topic,
        }
        for concept in graph.concepts
    ]
    edge_rows = [
        {
            "source_id": relation.source_id,
            "target_id": relation.target_id,
            "relation_type": relation.relation_type,
            "reason": relation.reason,
        }
        for relation in graph.relations
    ]

    if node_rows:
        neo4j_graph.query(
            """
            UNWIND $rows AS row
            MERGE (c:Concept {id: row.id})
            SET c.name = row.name,
                c.definition = row.definition,
                c.aliases = row.aliases,
                c.source_files = row.source_files,
                c.topic = row.topic
            """,
            params={"rows": node_rows},
        )

    if edge_rows:
        neo4j_graph.query(
            """
            UNWIND $rows AS row
            MATCH (a:Concept {id: row.source_id})
            MATCH (b:Concept {id: row.target_id})
            MERGE (a)-[r:RELATED {relation_type: row.relation_type}]->(b)
            SET r.reason = row.reason
            """,
            params={"rows": edge_rows},
        )


def _visualize_from_neo4j(neo4j_graph: Neo4jGraph, output_path: Path) -> tuple[int, int]:
    node_rows = neo4j_graph.query(
        "MATCH (c:Concept) RETURN c.id AS id, c.name AS name ORDER BY c.name"
    )
    edge_rows = neo4j_graph.query(
        """
        MATCH (a:Concept)-[r:RELATED]->(b:Concept)
        RETURN a.id AS source, b.id AS target, r.relation_type AS relation_type
        """
    )

    graph = nx.DiGraph()
    for row in node_rows:
        node_id = str(row.get("id", "")).strip()
        if not node_id:
            continue
        graph.add_node(node_id, name=str(row.get("name", node_id)))

    for row in edge_rows:
        source = str(row.get("source", "")).strip()
        target = str(row.get("target", "")).strip()
        if not source or not target:
            continue
        relation_type = str(row.get("relation_type", "related")).strip() or "related"
        graph.add_edge(source, target, relation_type=relation_type)

    ensure_dir(output_path.parent)
    if graph.number_of_nodes() == 0:
        raise ValueError("Neo4j has no Concept nodes to visualize.")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
        "AR PL UKai CN",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    width = max(14, min(28, graph.number_of_nodes() // 2 + 10))
    height = max(10, min(22, graph.number_of_nodes() // 3 + 8))
    plt.figure(figsize=(width, height))

    layout_k = 1.2 / max(1, graph.number_of_nodes() ** 0.5)
    pos = nx.spring_layout(graph, seed=42, k=layout_k, iterations=200)

    nx.draw_networkx_nodes(graph, pos, node_size=1300, node_color="#A8DADC", alpha=0.95)
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=14,
        width=1.2,
        edge_color="#457B9D",
        alpha=0.85,
    )

    labels = {node: data.get("name", node) for node, data in graph.nodes(data=True)}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=9)

    if graph.number_of_edges() <= 120:
        edge_labels = {
            (source, target): data.get("relation_type", "related")
            for source, target, data in graph.edges(data=True)
        }
        nx.draw_networkx_edge_labels(
            graph, pos, edge_labels=edge_labels, font_size=7, font_color="#1D3557"
        )

    plt.title("高中数学知识图谱（Neo4j）")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()

    return graph.number_of_nodes(), graph.number_of_edges()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build KG with GLM + Neo4jGraph + visualization")
    parser.add_argument("--materials-dir", type=str, default="", help="Image directory (e.g. kg_test)")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory")
    parser.add_argument("--neo4j-uri", type=str, default="", help="Neo4j URI")
    parser.add_argument("--neo4j-username", type=str, default="", help="Neo4j username")
    parser.add_argument("--neo4j-password", type=str, default="", help="Neo4j password")
    parser.add_argument("--neo4j-database", type=str, default="", help="Neo4j database")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not delete existing :Concept nodes before importing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()

    if args.materials_dir.strip():
        settings.materials_dir = Path(args.materials_dir).expanduser()
    if args.output_dir.strip():
        settings.output_dir = Path(args.output_dir).expanduser()

    if settings.materials_dir is None:
        raise ValueError("Missing materials directory. Set MATERIALS_DIR or use --materials-dir.")

    neo4j_uri, neo4j_username, neo4j_password, neo4j_database = _resolve_neo4j_config(args)
    try:
        neo4j_graph = Neo4jGraph(
            url=neo4j_uri,
            username=neo4j_username,
            password=neo4j_password,
            database=neo4j_database,
            refresh_schema=False,
        )
        # Fail fast to avoid consuming model calls when Neo4j is unavailable.
        neo4j_graph.query("RETURN 1 AS ok")
    except Exception as exc:
        raise SystemExit(
            f"Neo4j connection failed: uri={neo4j_uri}, db={neo4j_database}, detail={exc}"
        ) from exc

    pipeline = KnowledgeGraphPipeline(settings)
    image_outputs = pipeline.run()
    merged_graph = _merge_outputs(image_outputs)

    merged_output_dir = settings.output_dir / "neo4j_kg"
    _write_merged_exports(merged_graph, merged_output_dir)

    _load_graph_into_neo4j(merged_graph, neo4j_graph, clear_existing=not args.keep_existing)

    figure_path = merged_output_dir / "knowledge_graph.png"
    node_count, edge_count = _visualize_from_neo4j(neo4j_graph, figure_path)

    print(f"Image count: {len(image_outputs)}")
    print(f"Merged concepts: {len(merged_graph.concepts)}")
    print(f"Merged relations: {len(merged_graph.relations)}")
    print(f"Neo4j URI: {neo4j_uri} (db={neo4j_database})")
    print(f"Visualized nodes: {node_count}, edges: {edge_count}")
    print(f"Visualization: {figure_path}")
    print(f"Merged JSON: {merged_output_dir / 'merged_kg.json'}")


if __name__ == "__main__":
    main()

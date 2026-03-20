from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
import networkx as nx
from dotenv import load_dotenv

from src.utils.io_utils import ensure_dir, write_json, write_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from langchain_neo4j import Neo4jGraph
except ImportError:
    try:
        from langchain_community.graphs import Neo4jGraph
    except ImportError:  # pragma: no cover
        Neo4jGraph = None  # type: ignore[assignment]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and visualize KG from one VLM JSON file")
    parser.add_argument("--input-json", type=str, required=True, help="Path to <xxx>__vlm.json")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory")
    parser.add_argument("--skip-neo4j", action="store_true", help="Do not write nodes/edges into Neo4j")
    parser.add_argument("--neo4j-uri", type=str, default="", help="Neo4j URI")
    parser.add_argument("--neo4j-username", type=str, default="", help="Neo4j username")
    parser.add_argument("--neo4j-password", type=str, default="", help="Neo4j password")
    parser.add_argument("--neo4j-database", type=str, default="", help="Neo4j database")
    parser.add_argument(
        "--keep-existing-topic",
        action="store_true",
        help="Do not clear existing VLMNode for this topic before writing",
    )
    return parser.parse_args()


def _load_vlm_graph(path: Path) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    payload = data.get("parsed_json", data)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid JSON payload in {path}")

    topic = str(payload.get("topic", "")).strip() or path.stem
    raw_nodes = payload.get("nodes", [])
    raw_edges = payload.get("edges", [])
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        raise ValueError("`nodes` and `edges` must be lists")

    id_to_node: dict[str, dict[str, str]] = {}
    for item in raw_nodes:
        if not isinstance(item, dict):
            continue
        node_id = str(item.get("id", "")).strip()
        if not node_id or node_id in id_to_node:
            continue
        id_to_node[node_id] = {
            "id": node_id,
            "label": str(item.get("label", "")).strip() or node_id,
            "type": str(item.get("type", "概念")).strip() or "概念",
        }

    cleaned_edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for item in raw_edges:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        target = str(item.get("target", "")).strip()
        relation = str(item.get("relation", "相关")).strip() or "相关"
        if not source or not target or source == target:
            continue
        if source not in id_to_node or target not in id_to_node:
            continue
        key = (source, target, relation)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        cleaned_edges.append({"source": source, "target": target, "relation": relation})

    return topic, list(id_to_node.values()), cleaned_edges


def _build_cypher(topic: str, nodes: list[dict[str, str]], edges: list[dict[str, str]]) -> str:
    lines: list[str] = [
        f"// Topic: {topic}",
        "",
    ]
    for node in nodes:
        node_id = node["id"].replace("\\", "\\\\").replace('"', '\\"')
        label = node["label"].replace("\\", "\\\\").replace('"', '\\"')
        node_type = node["type"].replace("\\", "\\\\").replace('"', '\\"')
        topic_text = topic.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(
            f'MERGE (n:VLMNode {{id: "{node_id}", topic: "{topic_text}"}}) '
            f'SET n.label = "{label}", n.type = "{node_type}";'
        )

    if edges:
        lines.append("")

    for edge in edges:
        source = edge["source"].replace("\\", "\\\\").replace('"', '\\"')
        target = edge["target"].replace("\\", "\\\\").replace('"', '\\"')
        relation = edge["relation"].replace("\\", "\\\\").replace('"', '\\"')
        topic_text = topic.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(
            f'MATCH (a:VLMNode {{id: "{source}", topic: "{topic_text}"}}), '
            f'(b:VLMNode {{id: "{target}", topic: "{topic_text}"}}) '
            f'MERGE (a)-[r:VLM_RELATED {{relation: "{relation}", topic: "{topic_text}"}}]->(b);'
        )
    return "\n".join(lines).strip() + "\n"


def _write_csv(nodes: list[dict[str, str]], edges: list[dict[str, str]], output_dir: Path) -> None:
    nodes_path = output_dir / "nodes.csv"
    edges_path = output_dir / "edges.csv"

    with nodes_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "type"])
        for node in nodes:
            writer.writerow([node["id"], node["label"], node["type"]])

    with edges_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "relation"])
        for edge in edges:
            writer.writerow([edge["source"], edge["target"], edge["relation"]])


def _short_text(text: str, max_len: int = 18) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1] + "…"


def _visualize(topic: str, nodes: list[dict[str, str]], edges: list[dict[str, str]], output_png: Path) -> None:
    graph = nx.DiGraph()
    for node in nodes:
        graph.add_node(node["id"], label=node["label"], type=node["type"])
    for edge in edges:
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    if graph.number_of_nodes() == 0:
        raise ValueError("No nodes available for visualization")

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

    type_colors = {
        "主题": "#E63946",
        "子主题": "#F4A261",
        "概念": "#2A9D8F",
        "定义": "#457B9D",
        "符号": "#8D99AE",
        "命题": "#6D597A",
        "否定关系": "#BC6C25",
        "示例": "#84A98C",
    }
    node_colors = [type_colors.get(graph.nodes[n].get("type", ""), "#A8DADC") for n in graph.nodes]

    width = max(14, min(26, graph.number_of_nodes() // 2 + 10))
    height = max(10, min(20, graph.number_of_nodes() // 3 + 8))
    plt.figure(figsize=(width, height))
    pos = nx.spring_layout(graph, seed=42, k=1.3 / max(1, graph.number_of_nodes() ** 0.5), iterations=220)

    nx.draw_networkx_nodes(graph, pos, node_size=1300, node_color=node_colors, alpha=0.95)
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=14,
        width=1.2,
        edge_color="#1D3557",
        alpha=0.8,
    )
    labels = {node_id: _short_text(data.get("label", node_id)) for node_id, data in graph.nodes(data=True)}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8.5)

    if graph.number_of_edges() <= 90:
        edge_labels = {(u, v): d.get("relation", "相关") for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, font_color="#264653")

    plt.title(f"知识图谱: {topic}")
    plt.axis("off")
    plt.tight_layout()
    ensure_dir(output_png.parent)
    plt.savefig(output_png, dpi=230)
    plt.close()


def _load_to_neo4j(
    topic: str,
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    args: argparse.Namespace,
) -> tuple[bool, str]:
    if args.skip_neo4j:
        return False, "Skipped by --skip-neo4j"
    if Neo4jGraph is None:
        return False, "Neo4jGraph dependency not installed"

    uri = args.neo4j_uri.strip() or os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    username = args.neo4j_username.strip() or os.getenv("NEO4J_USERNAME", "neo4j").strip()
    password = args.neo4j_password.strip() or os.getenv("NEO4J_PASSWORD", "").strip()
    database = args.neo4j_database.strip() or os.getenv("NEO4J_DATABASE", "neo4j").strip()
    if not password:
        return False, "Missing NEO4J_PASSWORD"

    try:
        neo4j_graph = Neo4jGraph(
            url=uri,
            username=username,
            password=password,
            database=database,
            refresh_schema=False,
        )
        neo4j_graph.query("RETURN 1 AS ok")
        if not args.keep_existing_topic:
            neo4j_graph.query(
                "MATCH (n:VLMNode {topic: $topic}) DETACH DELETE n",
                params={"topic": topic},
            )

        node_rows = [{"id": n["id"], "label": n["label"], "type": n["type"], "topic": topic} for n in nodes]
        edge_rows = [{"source": e["source"], "target": e["target"], "relation": e["relation"], "topic": topic} for e in edges]

        if node_rows:
            neo4j_graph.query(
                """
                UNWIND $rows AS row
                MERGE (n:VLMNode {id: row.id, topic: row.topic})
                SET n.label = row.label, n.type = row.type
                """,
                params={"rows": node_rows},
            )
        if edge_rows:
            neo4j_graph.query(
                """
                UNWIND $rows AS row
                MATCH (a:VLMNode {id: row.source, topic: row.topic})
                MATCH (b:VLMNode {id: row.target, topic: row.topic})
                MERGE (a)-[r:VLM_RELATED {relation: row.relation, topic: row.topic}]->(b)
                """,
                params={"rows": edge_rows},
            )
        return True, f"Loaded into Neo4j: {uri} (db={database})"
    except Exception as exc:  # pragma: no cover
        return False, f"Neo4j load failed: {exc}"


def main() -> None:
    load_dotenv(override=True)
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    if not input_json.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir.strip()
        else input_json.parent / (input_json.stem + "_kg")
    )
    ensure_dir(output_dir)

    topic, nodes, edges = _load_vlm_graph(input_json)

    graph_payload = {"topic": topic, "nodes": nodes, "edges": edges}
    graph_json_path = output_dir / "graph.json"
    nodes_csv_path = output_dir / "nodes.csv"
    edges_csv_path = output_dir / "edges.csv"
    cypher_path = output_dir / "graph.cypher"
    png_path = output_dir / "knowledge_graph.png"

    write_json(graph_json_path, graph_payload)
    _write_csv(nodes, edges, output_dir)
    write_text(cypher_path, _build_cypher(topic, nodes, edges))
    _visualize(topic, nodes, edges, png_path)

    neo4j_ok, neo4j_msg = _load_to_neo4j(topic, nodes, edges, args)

    print(f"Input JSON: {input_json}")
    print(f"Topic: {topic}")
    print(f"Nodes: {len(nodes)} | Edges: {len(edges)}")
    print(f"Graph JSON: {graph_json_path}")
    print(f"Nodes CSV: {nodes_csv_path}")
    print(f"Edges CSV: {edges_csv_path}")
    print(f"Cypher: {cypher_path}")
    print(f"Visualization: {png_path}")
    print(f"Neo4j loaded: {neo4j_ok} | {neo4j_msg}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import Settings
from src.pipeline import KnowledgeGraphPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="High-school math knowledge graph builder")
    parser.add_argument(
        "--materials-dir",
        type=str,
        default="",
        help="Override MATERIALS_DIR from env",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Override OUTPUT_DIR from env",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()

    if args.materials_dir.strip():
        settings.materials_dir = Path(args.materials_dir).expanduser()
    if args.output_dir.strip():
        settings.output_dir = Path(args.output_dir).expanduser()

    pipeline = KnowledgeGraphPipeline(settings)
    graph, graph_json_path, mermaid_path = pipeline.run()

    print(f"Topic: {graph.topic}")
    print(f"Concept count: {len(graph.concepts)}")
    print(f"Relation count: {len(graph.relations)}")
    print(f"Knowledge graph JSON: {graph_json_path}")
    print(f"Mermaid mindmap: {mermaid_path}")


if __name__ == "__main__":
    main()

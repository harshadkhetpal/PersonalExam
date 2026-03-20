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
    outputs = pipeline.run()

    print(f"Image count: {len(outputs)}")
    for output in outputs:
        print("-" * 60)
        print(f"Source image: {output.image_path}")
        print(f"Topic: {output.graph.topic}")
        print(f"Concept count: {len(output.graph.concepts)}")
        print(f"Relation count: {len(output.graph.relations)}")
        print(f"KG nodes CSV: {output.nodes_csv_path}")
        print(f"KG edges CSV: {output.edges_csv_path}")
        print(f"KG cypher: {output.cypher_path}")
        print(f"Mermaid mindmap: {output.mermaid_path}")


if __name__ == "__main__":
    main()

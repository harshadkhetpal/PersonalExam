from __future__ import annotations

import csv
import io
import signal
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path

from src.config import Settings
from src.exporter import export_cypher, export_edges_csv, export_mermaid, export_nodes_csv
from src.llm.zhipu_client import ZhipuClient
from src.models import Concept, KnowledgeGraph, Relation
from src.prompts import build_extraction_prompt, build_relation_prompt
from src.utils.io_utils import ensure_dir, list_image_files, write_text


def _normalize_name(name: str) -> str:
    return "".join(name.lower().split())


def _safe_dir_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
    return cleaned or "image"


@contextmanager
def _time_limit(seconds: int):
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handle_timeout(signum, frame):  # type: ignore[unused-argument]
        raise TimeoutError(f"Image processing exceeded {seconds}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


@dataclass
class ImageGraphOutput:
    image_path: Path
    graph: KnowledgeGraph
    nodes_csv_path: Path
    edges_csv_path: Path
    cypher_path: Path
    mermaid_path: Path


class KnowledgeGraphPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = ZhipuClient(
            api_key=settings.zhipu_api_key,
            base_url=settings.zhipu_base_url,
            timeout=settings.request_timeout,
        )

    def run(self) -> list[ImageGraphOutput]:
        self.settings.validate()
        assert self.settings.materials_dir is not None

        image_paths = list_image_files(self.settings.materials_dir)
        if not image_paths:
            raise FileNotFoundError(
                f"No image files found in materials dir: {self.settings.materials_dir}"
            )

        ensure_dir(self.settings.output_dir)
        extraction_prompt = build_extraction_prompt()
        outputs: list[ImageGraphOutput] = []
        image_timeout_seconds = max(60, self.settings.request_timeout * 2)

        for idx, image_path in enumerate(image_paths, start=1):
            try:
                with _time_limit(image_timeout_seconds):
                    graph = self._build_graph_for_image(image_path, extraction_prompt)
            except TimeoutError as exc:
                graph = KnowledgeGraph(
                    topic=image_path.stem or "高中数学知识图谱",
                    concepts=[],
                    relations=[],
                    metadata={
                        "source_image": str(image_path),
                        "timeout_error": str(exc),
                    },
                )

            image_output_dir = self.settings.output_dir / f"{idx:03d}_{_safe_dir_name(image_path.stem)}"
            ensure_dir(image_output_dir)
            nodes_csv_path = image_output_dir / "kg_nodes.csv"
            edges_csv_path = image_output_dir / "kg_edges.csv"
            cypher_path = image_output_dir / "kg.cypher"
            mermaid_path = image_output_dir / "mindmap.mmd"
            write_text(nodes_csv_path, export_nodes_csv(graph))
            write_text(edges_csv_path, export_edges_csv(graph))
            write_text(cypher_path, export_cypher(graph))
            write_text(mermaid_path, export_mermaid(graph))

            outputs.append(
                ImageGraphOutput(
                    image_path=image_path,
                    graph=graph,
                    nodes_csv_path=nodes_csv_path,
                    edges_csv_path=edges_csv_path,
                    cypher_path=cypher_path,
                    mermaid_path=mermaid_path,
                )
            )
        write_text(self.settings.output_dir / "run_summary.csv", self._build_summary_csv(outputs))
        return outputs

    def _build_graph_for_image(self, image_path: Path, extraction_prompt: str) -> KnowledgeGraph:
        metadata = {
            "source_image": str(image_path),
            "model_multimodal": self.settings.zhipu_multimodal_model,
            "model_relation": self.settings.zhipu_text_model,
        }

        try:
            result = self.client.extract_concepts_from_image(
                model=self.settings.zhipu_multimodal_model,
                image_path=image_path,
                prompt=extraction_prompt,
            )
            topic, concepts = self._parse_extraction_result(result, image_path)
        except Exception as exc:
            metadata["extraction_error"] = str(exc)
            return KnowledgeGraph(
                topic=image_path.stem or "高中数学知识图谱",
                concepts=[],
                relations=[],
                metadata=metadata,
            )

        concept_map = {_normalize_name(concept.name): concept for concept in concepts}
        relations: list[Relation] = []
        if len(concepts) >= 2:
            relation_prompt = build_relation_prompt(concepts)
            try:
                relation_result = self.client.infer_relations(
                    model=self.settings.zhipu_text_model,
                    prompt=relation_prompt,
                )
                relations = self._parse_relations(relation_result, concept_map)
            except Exception as exc:
                metadata["relation_error"] = str(exc)

        return KnowledgeGraph(
            topic=topic,
            concepts=concepts,
            relations=relations,
            metadata=metadata,
        )

    def _parse_extraction_result(self, result: dict, source_path: Path) -> tuple[str, list[Concept]]:
        topic = str(result.get("topic", "")).strip() or source_path.stem or "高中数学知识图谱"
        concepts = result.get("concepts", [])
        if not isinstance(concepts, list):
            return topic, []

        concept_map: dict[str, Concept] = {}
        for item in concepts:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue

            definition = str(item.get("definition", "")).strip()
            aliases = item.get("aliases", [])
            if not isinstance(aliases, list):
                aliases = []
            aliases = [str(a).strip() for a in aliases if str(a).strip()]

            key = _normalize_name(name)
            source_file = str(source_path)
            if key not in concept_map:
                concept_id = f"C{len(concept_map) + 1:03d}"
                concept_map[key] = Concept(
                    id=concept_id,
                    name=name,
                    definition=definition,
                    aliases=aliases,
                    source_files=[source_file],
                )
                continue

            concept = concept_map[key]
            if definition and not concept.definition:
                concept.definition = definition

            merged_aliases = sorted(set(concept.aliases + aliases))
            concept.aliases = merged_aliases
            if source_file not in concept.source_files:
                concept.source_files.append(source_file)
        return topic, list(concept_map.values())

    def _parse_relations(self, result: dict, concept_map: dict[str, Concept]) -> list[Relation]:
        relation_items = result.get("relations", [])
        if not isinstance(relation_items, list):
            return []

        seen = set()
        relations: list[Relation] = []
        for item in relation_items:
            if not isinstance(item, dict):
                continue

            source_name = str(item.get("source", "")).strip()
            target_name = str(item.get("target", "")).strip()
            relation_type = str(item.get("type", "prerequisite")).strip() or "prerequisite"
            reason = str(item.get("reason", "")).strip()

            source_key = _normalize_name(source_name)
            target_key = _normalize_name(target_name)

            if source_key == target_key:
                continue
            if source_key not in concept_map or target_key not in concept_map:
                continue

            source_id = concept_map[source_key].id
            target_id = concept_map[target_key].id
            dedup_key = (source_id, target_id, relation_type)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            relations.append(
                Relation(
                    source_id=source_id,
                    target_id=target_id,
                    relation_type=relation_type,
                    reason=reason,
                )
            )
        return relations

    @staticmethod
    def _build_summary_csv(outputs: list[ImageGraphOutput]) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "source_image",
                "topic",
                "concept_count",
                "relation_count",
                "nodes_csv_path",
                "edges_csv_path",
                "cypher_path",
                "mermaid_path",
            ]
        )
        for output in outputs:
            writer.writerow(
                [
                    str(output.image_path),
                    output.graph.topic,
                    len(output.graph.concepts),
                    len(output.graph.relations),
                    str(output.nodes_csv_path),
                    str(output.edges_csv_path),
                    str(output.cypher_path),
                    str(output.mermaid_path),
                ]
            )
        return buffer.getvalue()

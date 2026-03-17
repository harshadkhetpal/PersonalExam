from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.config import Settings
from src.exporter import export_mermaid
from src.llm.zhipu_client import ZhipuClient
from src.models import Concept, KnowledgeGraph, Relation
from src.prompts import build_extraction_prompt, build_relation_prompt
from src.utils.io_utils import ensure_dir, list_image_files, write_json, write_text


def _normalize_name(name: str) -> str:
    return "".join(name.lower().split())


class KnowledgeGraphPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = ZhipuClient(
            api_key=settings.zhipu_api_key,
            base_url=settings.zhipu_base_url,
            timeout=settings.request_timeout,
        )

    def run(self) -> tuple[KnowledgeGraph, Path, Path]:
        self.settings.validate()
        assert self.settings.materials_dir is not None

        image_paths = list_image_files(self.settings.materials_dir)
        if not image_paths:
            raise FileNotFoundError(
                f"No image files found in materials dir: {self.settings.materials_dir}"
            )

        topic_candidates: list[str] = []
        concept_map: dict[str, Concept] = {}

        extraction_prompt = build_extraction_prompt()
        for image_path in image_paths:
            result = self.client.extract_concepts_from_image(
                model=self.settings.zhipu_multimodal_model,
                image_path=image_path,
                prompt=extraction_prompt,
            )
            self._merge_extraction_result(result, image_path, topic_candidates, concept_map)

        concepts = list(concept_map.values())
        relation_prompt = build_relation_prompt(concepts)
        relation_result = self.client.infer_relations(
            model=self.settings.zhipu_text_model,
            prompt=relation_prompt,
        )
        relations = self._parse_relations(relation_result, concept_map)

        topic = self._pick_topic(topic_candidates)
        graph = KnowledgeGraph(
            topic=topic,
            concepts=concepts,
            relations=relations,
            metadata={
                "model_multimodal": self.settings.zhipu_multimodal_model,
                "model_relation": self.settings.zhipu_text_model,
            },
        )

        ensure_dir(self.settings.output_dir)
        graph_json_path = self.settings.output_dir / "knowledge_graph.json"
        mermaid_path = self.settings.output_dir / "mindmap.mmd"
        write_json(graph_json_path, graph.to_dict())
        write_text(mermaid_path, export_mermaid(graph))

        return graph, graph_json_path, mermaid_path

    def _merge_extraction_result(
        self,
        result: dict,
        source_path: Path,
        topic_candidates: list[str],
        concept_map: dict[str, Concept],
    ) -> None:
        topic = str(result.get("topic", "")).strip()
        if topic:
            topic_candidates.append(topic)

        concepts = result.get("concepts", [])
        if not isinstance(concepts, list):
            return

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
    def _pick_topic(topic_candidates: list[str]) -> str:
        if not topic_candidates:
            return "高中数学知识图谱"
        return Counter(topic_candidates).most_common(1)[0][0]

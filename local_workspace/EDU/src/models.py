from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Concept:
    id: str
    name: str
    definition: str = ""
    aliases: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


@dataclass
class Relation:
    source_id: str
    target_id: str
    relation_type: str = "prerequisite"
    reason: str = ""


@dataclass
class KnowledgeGraph:
    topic: str
    concepts: list[Concept]
    relations: list[Relation]
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "concepts": [asdict(c) for c in self.concepts],
            "relations": [asdict(r) for r in self.relations],
            "metadata": self.metadata,
        }

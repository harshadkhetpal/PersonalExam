from __future__ import annotations

from src.models import Concept


def build_extraction_prompt() -> str:
    return """
你是高中数学知识图谱构建助手。
请阅读这张思维导图图片，抽取其中的概念、知识点和定义。

输出要求：
1) 仅输出 JSON，不要包含任何额外解释。
2) 严格使用如下结构：
{
  "topic": "该思维导图的主题",
  "concepts": [
    {
      "name": "概念名",
      "definition": "尽量简洁的一句话定义",
      "aliases": ["别名1", "别名2"]
    }
  ]
}
3) 如果图片中没有明确给出定义，可返回空字符串。
4) 不要编造图片中不存在的概念。
""".strip()


def build_relation_prompt(concepts: list[Concept]) -> str:
    concepts_text = "\n".join(
        f"- 名称: {c.name} | 定义: {c.definition or '未提供'}" for c in concepts
    )

    return f"""
你是高中数学课程知识结构分析助手。
下面是已抽取的知识点列表，请判断它们之间的前后置关系（先学/后学）。

知识点列表：
{concepts_text}

请只输出 JSON，结构如下：
{{
  "relations": [
    {{
      "source": "前置知识点名称",
      "target": "后置知识点名称",
      "type": "prerequisite",
      "reason": "简短原因"
    }}
  ]
}}

要求：
1) 只保留你有把握的关系，不确定就不要输出。
2) source 和 target 必须来自已给知识点名称。
3) 不要输出自环关系（source 与 target 相同）。
""".strip()

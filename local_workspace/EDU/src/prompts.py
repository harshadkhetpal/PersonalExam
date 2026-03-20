from __future__ import annotations

from src.models import Concept


def build_extraction_prompt() -> str:
    return """
你是高中数学知识图谱构建助手。
请分析提供的思维导图图片，将其内容转化为知识图谱形式。

你需要提取并组织以下信息：
1) 层级结构：
   - 识别主主题、子主题及各层级子节点。
   - 明确节点间层级关系（如主主题包含子主题，子主题包含具体概念/定义/符号等）。
2) 节点内容：
   - 提取每个节点文本信息，包括概念名称、定义、符号表示、命题类型、否定关系描述、示例等。
3) 关系类型：
   - 使用如下关系类型之一：属于、定义、符号表示、否定关系、应用示例、相关。
   - 若为层级包含关系，优先使用“属于”。

输出要求：
1) 仅输出 JSON，不要包含任何额外解释。
2) 严格使用如下结构（字段名不要变）：
{
  "topic": "该思维导图的主题",
  "concepts": [
    {
      "name": "概念名",
      "definition": "尽量简洁的一句话定义",
      "aliases": ["别名1", "别名2"]
    }
  ],
  "nodes": [
    {
      "id": "N1",
      "label": "节点文本",
      "type": "主题/子主题/概念/定义/符号/命题/否定关系/示例"
    }
  ],
  "edges": [
    {
      "source": "N1",
      "target": "N2",
      "relation": "属于/定义/符号表示/否定关系/应用示例/相关"
    }
  ]
}
3) concepts 用于概念抽取摘要；nodes/edges 用于知识图谱结构表达。两者内容应保持一致，不冲突。
4) 如果图片中没有明确给出定义，可返回空字符串；不确定的信息不要猜测。
5) nodes 中 id 必须唯一；edges 的 source/target 必须引用已存在的节点 id。
6) 不要编造图片中不存在的概念、关系或层级。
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

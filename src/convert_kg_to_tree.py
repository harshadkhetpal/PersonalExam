from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import networkx as nx

from src.utils.io_utils import ensure_dir, write_json, write_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


RELATION_PRIORITY = {
    "属于": 0,
    "定义": 1,
    "符号表示": 2,
    "否定关系": 3,
    "应用示例": 4,
    "相关": 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert merged KG JSON into tree structure")
    parser.add_argument("--input-json", type=str, required=True, help="Path to merged_graph.json")
    parser.add_argument("--output-dir", type=str, default="", help="Output directory for tree files")
    parser.add_argument(
        "--root-label",
        type=str,
        default="知识图谱总根",
        help="Label for virtual root node",
    )
    return parser.parse_args()


def _safe_label(text: str, max_len: int = 16) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1] + "…"


def _escape_mermaid(value: str) -> str:
    return value.replace('"', '\\"')


def _hierarchy_pos(tree: nx.DiGraph, root: str) -> dict[str, tuple[float, float]]:
    children_map: dict[str, list[str]] = {
        node: sorted(list(tree.successors(node))) for node in tree.nodes
    }
    pos: dict[str, tuple[float, float]] = {}
    next_x = 0.0

    def dfs(node: str, depth: int) -> float:
        nonlocal next_x
        children = children_map.get(node, [])
        if not children:
            x = next_x
            next_x += 1.0
            pos[node] = (x, -depth)
            return x
        child_xs = [dfs(child, depth + 1) for child in children]
        x = sum(child_xs) / len(child_xs)
        pos[node] = (x, -depth)
        return x

    dfs(root, 0)
    return pos


def _build_tree(
    nodes: list[dict],
    edges: list[dict],
    virtual_root_id: str,
) -> tuple[list[dict], list[dict], list[dict]]:
    node_map: dict[str, dict] = {str(node["id"]): dict(node) for node in nodes if "id" in node}
    incoming: dict[str, list[dict]] = {}
    all_edges: list[dict] = []

    graph = nx.DiGraph()
    graph.add_nodes_from(node_map.keys())
    for edge in edges:
        source = str(edge.get("source", "")).strip()
        target = str(edge.get("target", "")).strip()
        if not source or not target or source == target:
            continue
        if source not in node_map or target not in node_map:
            continue
        relation = str(edge.get("relation", "相关")).strip() or "相关"
        support_count = int(edge.get("support_count", 1) or 1)
        payload = {
            "source": source,
            "target": target,
            "relation": relation,
            "support_count": support_count,
        }
        all_edges.append(payload)
        incoming.setdefault(target, []).append(payload)
        graph.add_edge(source, target)

    parent_map: dict[str, str | None] = {}
    parent_edge_map: dict[str, dict] = {}

    def edge_key(edge: dict, depth_map: dict[str, int] | None = None) -> tuple[int, int, int, str]:
        source = edge["source"]
        relation = edge["relation"]
        relation_rank = RELATION_PRIORITY.get(relation, 99)
        support_score = -int(edge.get("support_count", 1))
        source_depth = depth_map.get(source, 10**6) if depth_map is not None else 0
        return (relation_rank, support_score, source_depth, source)

    if nx.is_directed_acyclic_graph(graph):
        depth_map: dict[str, int] = {}
        for node_id in nx.topological_sort(graph):
            incoming_edges = incoming.get(node_id, [])
            if not incoming_edges:
                parent_map[node_id] = None
                depth_map[node_id] = 0
                continue

            chosen = sorted(incoming_edges, key=lambda e: edge_key(e, depth_map))[0]
            parent_map[node_id] = chosen["source"]
            parent_edge_map[node_id] = chosen
            depth_map[node_id] = depth_map.get(chosen["source"], 0) + 1
    else:
        # Fallback for cyclic KGs: greedily choose one parent per node while ensuring
        # the selected parent edges remain acyclic (forest), then attach roots to virtual root.
        selected = nx.DiGraph()
        selected.add_nodes_from(node_map.keys())

        incoming_sorted: dict[str, list[dict]] = {
            node_id: sorted(incoming.get(node_id, []), key=lambda e: edge_key(e, None))
            for node_id in node_map.keys()
        }

        def node_order_key(node_id: str) -> tuple[int, int, str]:
            candidates = incoming_sorted.get(node_id, [])
            if not candidates:
                return (10**6, 0, node_id)
            best = candidates[0]
            relation_rank = RELATION_PRIORITY.get(best["relation"], 99)
            support_score = -int(best.get("support_count", 1))
            return (relation_rank, support_score, node_id)

        for node_id in sorted(node_map.keys(), key=node_order_key):
            chosen: dict | None = None
            for edge in incoming_sorted.get(node_id, []):
                source = edge["source"]
                if source == node_id:
                    continue
                # Adding source->node_id would form a cycle iff node_id can already reach source.
                if nx.has_path(selected, node_id, source):
                    continue
                chosen = edge
                break

            if chosen is None:
                parent_map[node_id] = None
                continue
            parent_map[node_id] = chosen["source"]
            parent_edge_map[node_id] = chosen
            selected.add_edge(chosen["source"], node_id)

    root_nodes = [node_id for node_id, parent in parent_map.items() if parent is None]
    root_nodes.sort()

    tree_nodes = list(node_map.values())
    tree_nodes.append(
        {
            "id": virtual_root_id,
            "label": "知识图谱总根",
            "type": "虚拟根",
            "summary": "",
            "markdown_formula": "",
            "keywords": [],
            "source_images": [],
            "source_topics": [],
        }
    )

    tree_edges: list[dict] = []
    for node_id, parent in parent_map.items():
        if parent is None:
            tree_edges.append(
                {
                    "source": virtual_root_id,
                    "target": node_id,
                    "relation": "包含",
                    "support_count": 1,
                }
            )
            continue
        chosen = parent_edge_map[node_id]
        tree_edges.append(
            {
                "source": parent,
                "target": node_id,
                "relation": chosen["relation"],
                "support_count": chosen.get("support_count", 1),
            }
        )

    chosen_keys = {(edge["source"], edge["target"], edge["relation"]) for edge in tree_edges}
    pruned_edges = [
        edge
        for edge in all_edges
        if (edge["source"], edge["target"], edge["relation"]) not in chosen_keys
    ]

    return tree_nodes, tree_edges, pruned_edges


def _build_nested_tree(root_id: str, node_map: dict[str, dict], tree_edges: list[dict]) -> dict:
    children_map: dict[str, list[dict]] = {}
    relation_map: dict[tuple[str, str], str] = {}
    for edge in tree_edges:
        source = edge["source"]
        target = edge["target"]
        children_map.setdefault(source, []).append(edge)
        relation_map[(source, target)] = edge["relation"]

    for source in children_map:
        children_map[source].sort(key=lambda e: (node_map.get(e["target"], {}).get("label", e["target"])))

    def build(node_id: str) -> dict:
        node_data = node_map[node_id]
        children = []
        for edge in children_map.get(node_id, []):
            child_id = edge["target"]
            child_tree = build(child_id)
            child_tree["relation_from_parent"] = relation_map[(node_id, child_id)]
            children.append(child_tree)
        return {
            "id": node_id,
            "label": node_data.get("label", node_id),
            "type": node_data.get("type", ""),
            "summary": node_data.get("summary", ""),
            "markdown_formula": node_data.get("markdown_formula", ""),
            "children": children,
        }

    return build(root_id)


def _export_files(
    output_dir: Path,
    topic: str,
    tree_nodes: list[dict],
    tree_edges: list[dict],
    pruned_edges: list[dict],
) -> None:
    ensure_dir(output_dir)
    node_map = {str(node["id"]): node for node in tree_nodes}
    root_id = "ROOT_ALL"

    nested_tree = _build_nested_tree(root_id, node_map, tree_edges)
    write_json(
        output_dir / "tree_structure.json",
        {
            "topic": topic,
            "root_id": root_id,
            "node_count": len(tree_nodes),
            "edge_count": len(tree_edges),
            "pruned_edge_count": len(pruned_edges),
            "tree": nested_tree,
        },
    )

    with (output_dir / "tree_nodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label", "type", "summary", "markdown_formula"])
        for node in tree_nodes:
            writer.writerow(
                [
                    node.get("id", ""),
                    node.get("label", ""),
                    node.get("type", ""),
                    node.get("summary", ""),
                    node.get("markdown_formula", ""),
                ]
            )

    with (output_dir / "tree_edges.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "relation", "support_count"])
        for edge in tree_edges:
            writer.writerow(
                [
                    edge.get("source", ""),
                    edge.get("target", ""),
                    edge.get("relation", ""),
                    edge.get("support_count", 1),
                ]
            )

    write_json(output_dir / "pruned_edges.json", {"pruned_edges": pruned_edges})

    mermaid_lines = ["graph TD"]
    for node in tree_nodes:
        node_id = str(node.get("id", ""))
        label = _escape_mermaid(str(node.get("label", node_id)))
        mermaid_lines.append(f'    {node_id}["{label}"]')
    for edge in tree_edges:
        source = str(edge["source"])
        target = str(edge["target"])
        relation = _escape_mermaid(str(edge["relation"]))
        mermaid_lines.append(f"    {source} -->|{relation}| {target}")
    write_text(output_dir / "tree_structure.mmd", "\n".join(mermaid_lines) + "\n")


def _export_local_interactive_html(output_dir: Path, topic: str, nested_tree: dict) -> Path:
    tree_json = json.dumps(nested_tree, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{topic} - 树状结构（本地交互）</title>
  <style>
    :root {{
      --bg: #f5fbff;
      --panel: #ffffff;
      --line: #d9e6f2;
      --text: #1f2a37;
      --muted: #5d6d7e;
      --accent: #2a9d8f;
      --accent-2: #457b9d;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; height: 100%; background: linear-gradient(135deg, #eef6ff, #f8fcff); color: var(--text); font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif; }}
    .wrap {{ height: 100%; display: grid; grid-template-columns: 1fr 360px; gap: 14px; padding: 14px; }}
    .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }}
    .tree-header {{ padding: 10px 14px; border-bottom: 1px solid var(--line); font-size: 14px; color: var(--muted); }}
    .tree-body {{ height: calc(100% - 43px); overflow: auto; padding: 10px 10px 16px; }}
    .tree {{ margin: 0; padding-left: 10px; }}
    .tree ul {{ list-style: none; margin: 2px 0 0 16px; padding-left: 14px; border-left: 1px dashed #d5e2ee; }}
    .tree li {{ list-style: none; margin: 0; padding: 2px 0; }}
    .node-row {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 6px; border-radius: 7px; cursor: pointer; user-select: none; }}
    .node-row:hover {{ background: #edf6ff; }}
    .node-row.active {{ background: #dff3ff; outline: 1px solid #b8dcf5; }}
    .toggle {{ width: 16px; height: 16px; border: none; background: transparent; color: #4f6d87; cursor: pointer; font-size: 11px; padding: 0; line-height: 1; }}
    .toggle.empty {{ visibility: hidden; }}
    .label {{ font-size: 13px; color: #213447; }}
    .badge {{ font-size: 11px; color: #2f5f88; border: 1px solid #c8dff2; background: #f2f8fe; border-radius: 999px; padding: 0 6px; line-height: 18px; }}
    .relation {{ font-size: 11px; color: #31708f; background: #e8f6ff; border-radius: 6px; padding: 1px 6px; }}
    .side {{ padding: 14px; overflow: auto; }}
    h2 {{ margin: 0 0 8px; font-size: 18px; }}
    .muted {{ color: var(--muted); font-size: 13px; margin-bottom: 10px; }}
    .field {{ margin: 10px 0 0; line-height: 1.55; font-size: 14px; }}
    .k {{ color: #355070; font-weight: 600; }}
    code {{ display: inline-block; margin-top: 4px; background: #edf5ff; border-radius: 6px; padding: 2px 6px; word-break: break-word; white-space: pre-wrap; }}
    @media (max-width: 980px) {{
      .wrap {{ grid-template-columns: 1fr; grid-template-rows: 62% 38%; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="panel">
      <div class="tree-header">树状结构（点击节点查看详情；点击三角展开/收起）</div>
      <div class="tree-body">
        <div id="treeRoot" class="tree"></div>
      </div>
    </section>
    <aside class="panel side">
      <h2>节点详情</h2>
      <div class="muted">默认仅展开前两层，避免文字重叠。</div>
      <div class="field"><span class="k">名称：</span><span id="dLabel">-</span></div>
      <div class="field"><span class="k">类型：</span><span id="dType">-</span></div>
      <div class="field"><span class="k">父边关系：</span><span id="dRelation">-</span></div>
      <div class="field"><span class="k">总结：</span><span id="dSummary">-</span></div>
      <div class="field"><span class="k">公式（Markdown）：</span><code id="dFormula">-</code></div>
    </aside>
  </div>
  <script>
    const treeData = {tree_json};
    const treeRoot = document.getElementById('treeRoot');
    const dLabel = document.getElementById('dLabel');
    const dType = document.getElementById('dType');
    const dRelation = document.getElementById('dRelation');
    const dSummary = document.getElementById('dSummary');
    const dFormula = document.getElementById('dFormula');
    let activeRow = null;

    function shortText(text, n=16) {{
      const clean = String(text || '').replace(/\\s+/g, ' ').trim();
      return clean.length <= n ? clean : clean.slice(0, n - 1) + '…';
    }}

    function setDetail(node) {{
      dLabel.textContent = node.label || '-';
      dType.textContent = node.type || '-';
      dRelation.textContent = node.relation_from_parent || '-';
      dSummary.textContent = node.summary || '-';
      dFormula.textContent = node.markdown_formula || '-';
    }}

    function makeNode(node, depth=0) {{
      const li = document.createElement('li');
      const row = document.createElement('div');
      row.className = 'node-row';
      row.title = node.label || '';

      const hasChildren = Array.isArray(node.children) && node.children.length > 0;
      const toggle = document.createElement('button');
      toggle.className = 'toggle' + (hasChildren ? '' : ' empty');
      toggle.textContent = hasChildren ? (depth < 2 ? '▾' : '▸') : '•';
      row.appendChild(toggle);

      const label = document.createElement('span');
      label.className = 'label';
      label.textContent = shortText(node.label);
      row.appendChild(label);

      const badge = document.createElement('span');
      badge.className = 'badge';
      badge.textContent = node.type || '节点';
      row.appendChild(badge);

      if (node.relation_from_parent) {{
        const rel = document.createElement('span');
        rel.className = 'relation';
        rel.textContent = node.relation_from_parent;
        row.appendChild(rel);
      }}

      li.appendChild(row);

      let childUl = null;
      if (hasChildren) {{
        childUl = document.createElement('ul');
        if (depth >= 2) {{
          childUl.style.display = 'none';
        }}
        for (const child of node.children) {{
          childUl.appendChild(makeNode(child, depth + 1));
        }}
        li.appendChild(childUl);
      }}

      row.addEventListener('click', (e) => {{
        e.stopPropagation();
        if (activeRow) activeRow.classList.remove('active');
        activeRow = row;
        row.classList.add('active');
        setDetail(node);
      }});

      if (hasChildren) {{
        toggle.addEventListener('click', (e) => {{
          e.stopPropagation();
          const hidden = childUl.style.display === 'none';
          childUl.style.display = hidden ? '' : 'none';
          toggle.textContent = hidden ? '▾' : '▸';
        }});
      }}

      return li;
    }}

    const rootUl = document.createElement('ul');
    rootUl.appendChild(makeNode(treeData, 0));
    treeRoot.appendChild(rootUl);
    setDetail(treeData);
  </script>
</body>
</html>
"""
    out_path = output_dir / "tree_interactive_local.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _visualize_tree(output_dir: Path, tree_nodes: list[dict], tree_edges: list[dict]) -> Path:
    node_map = {str(node["id"]): node for node in tree_nodes}
    graph = nx.DiGraph()
    for node in tree_nodes:
        graph.add_node(str(node["id"]), label=str(node.get("label", node.get("id", ""))), type=str(node.get("type", "")))
    for edge in tree_edges:
        graph.add_edge(str(edge["source"]), str(edge["target"]), relation=str(edge.get("relation", "相关")))

    root_id = "ROOT_ALL"
    if root_id not in graph:
        raise ValueError("Missing ROOT_ALL in tree graph")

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
        "虚拟根": "#E63946",
        "主题": "#F4A261",
        "子主题": "#2A9D8F",
        "概念": "#457B9D",
        "定义": "#8D99AE",
        "符号": "#6D597A",
        "命题": "#BC6C25",
        "否定关系": "#84A98C",
        "示例": "#A8DADC",
    }

    pos = _hierarchy_pos(graph, root=root_id)
    node_colors = [type_colors.get(node_map[n].get("type", ""), "#BFD7EA") for n in graph.nodes]

    width = max(18, min(40, graph.number_of_nodes() // 3 + 18))
    height = max(10, min(30, graph.number_of_nodes() // 6 + 12))
    plt.figure(figsize=(width, height))

    nx.draw_networkx_nodes(graph, pos, node_size=1200, node_color=node_colors, alpha=0.95)
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=12,
        width=1.0,
        edge_color="#264653",
        alpha=0.82,
    )
    labels = {node_id: _safe_label(data.get("label", node_id), max_len=12) for node_id, data in graph.nodes(data=True)}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=7)

    if graph.number_of_edges() <= 420:
        edge_labels = {(u, v): d.get("relation", "相关") for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=6, font_color="#1D3557")

    plt.title("知识图谱树状结构")
    plt.axis("off")
    plt.tight_layout()
    out_path = output_dir / "tree_structure.png"
    plt.savefig(out_path, dpi=220)
    plt.close()
    return out_path


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    if not input_json.exists():
        raise FileNotFoundError(f"Input file not found: {input_json}")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir.strip()
        else input_json.parent / "tree_structure"
    )

    data = json.loads(input_json.read_text(encoding="utf-8"))
    topic = str(data.get("topic", "知识图谱")).strip() or "知识图谱"
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Invalid merged graph format")

    tree_nodes, tree_edges, pruned_edges = _build_tree(
        nodes=nodes,
        edges=edges,
        virtual_root_id="ROOT_ALL",
    )

    root_node = next(node for node in tree_nodes if str(node["id"]) == "ROOT_ALL")
    root_node["label"] = args.root_label.strip() or "知识图谱总根"

    _export_files(
        output_dir=output_dir,
        topic=topic,
        tree_nodes=tree_nodes,
        tree_edges=tree_edges,
        pruned_edges=pruned_edges,
    )
    nested_tree_payload = json.loads((output_dir / "tree_structure.json").read_text(encoding="utf-8"))["tree"]
    local_html_path = _export_local_interactive_html(
        output_dir=output_dir,
        topic=topic,
        nested_tree=nested_tree_payload,
    )
    png_path = _visualize_tree(output_dir, tree_nodes, tree_edges)

    print(f"Input merged graph: {input_json}")
    print(f"Output dir: {output_dir}")
    print(f"Tree nodes: {len(tree_nodes)} | Tree edges: {len(tree_edges)}")
    print(f"Pruned non-tree edges: {len(pruned_edges)}")
    print(f"Tree JSON: {output_dir / 'tree_structure.json'}")
    print(f"Local interactive HTML: {local_html_path}")
    print(f"Tree PNG: {png_path}")


if __name__ == "__main__":
    main()

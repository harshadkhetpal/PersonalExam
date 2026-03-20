# 图片知识图谱自动化流程（VLM JSON -> LLM 构图）

本项目用于把任意一组图片中的知识点与关系自动提取为结构化知识图谱，核心流程是：

1. `VLM` 从图片抽取结构化 JSON（每张图一个 `vlm_parsed.json`）
2. `LLM` 对节点做总结与公式标准化（Markdown/LaTeX）
3. 自动合并为统一知识图谱，并导出 `JSON/CSV/Cypher/PNG`
4. 可选写入 `Neo4j`
5. 可选转换为树状结构可视化

推荐主入口：

- `python -m src.main_batch_vlm_json_kg`

## 1. 环境准备

### 1.1 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1.2 配置 `.env`

```bash
cp .env.example .env
```

至少需要配置：

- `ZHIPU_API_KEY`
- Neo4j 入库时还需要：
  - `NEO4J_URI`
  - `NEO4J_USERNAME`
  - `NEO4J_PASSWORD`
  - `NEO4J_DATABASE`

## 2. 输入图片的两种方式

### 2.1 目录递归扫描（默认）

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --resume
```

### 2.2 指定“任意图片集合”（推荐）

先准备一个 `txt` 清单（每行一个路径）：

```text
/abs/path/img_a.png
/abs/path/img_b.jpg
/abs/path/subdir_or_single_dir
```

然后运行：

```bash
python -m src.main_batch_vlm_json_kg \
  --image-list-file "/path/to/image_list.txt" \
  --output-dir "./outputs_demo" \
  --resume
```

说明：

- 清单里可以混合“图片文件路径”和“目录路径”（目录会递归扫描图片）
- 自动去重
- 支持格式：`png/jpg/jpeg/webp/bmp/gif/tif/tiff`

## 3. 标准流程（建议按两阶段）

### 3.1 阶段 A：只跑 VLM，先产出每张图 JSON

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --vlm-only \
  --vlm-workers 2 \
  --retry 3 \
  --timeout 120 \
  --resume
```

输出位置：

- `outputs_demo/vlm_json_per_image/<image_key>/vlm_parsed.json`
- `outputs_demo/vlm_json_per_image/<image_key>/vlm_raw.txt`
- `outputs_demo/vlm_json_per_image/<image_key>/vlm_api_response.json`
- `outputs_demo/vlm_run_summary.json`

`<image_key>` 命名规则：

- 默认使用图片文件名 stem
- 若同一批次里出现同名 stem，会自动追加哈希后缀，避免覆盖

### 3.2 阶段 B：直接用已有 VLM JSON 跑 LLM 构图

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --skip-vlm \
  --llm-workers 1 \
  --summary-batch-size 24 \
  --neo4j-uri "bolt://localhost:7687" \
  --neo4j-username "neo4j" \
  --neo4j-password "your_password" \
  --neo4j-database "neo4j"
```

这一步不会再请求 VLM，只读取 `vlm_parsed.json`，然后自动完成：

1. 节点总结（LLM）
2. 合并图谱
3. 导出文件
4. （可选）写入 Neo4j

### 3.3 一步到位（VLM + LLM + Neo4j）

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --vlm-workers 2 \
  --llm-workers 1 \
  --retry 3 \
  --timeout 120 \
  --resume
```

## 4. 快速增量与补齐

### 4.1 只重跑失败/缺失图片（VLM）

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --only-failed \
  --vlm-only \
  --vlm-workers 2 \
  --retry 5 \
  --timeout 180 \
  --resume
```

### 4.2 限制样本调试

```bash
python -m src.main_batch_vlm_json_kg \
  --materials-dir "/path/to/images_root" \
  --output-dir "./outputs_demo" \
  --max-images 20 \
  --resume
```

## 5. 主要输出文件说明

在 `output-dir` 下：

- `vlm_json_per_image/*/vlm_parsed.json`：每张图的 VLM 结构化结果
- `vlm_run_summary.json`：本轮图片结果汇总
- `node_summary_batches/batch_*.json`：LLM 节点总结批次结果
- `merged_graph.json`：最终合并图谱（主文件）
- `merged_nodes.csv`：节点表
- `merged_edges.csv`：关系表
- `merged_graph.cypher`：Neo4j 导入脚本
- `merged_knowledge_graph.png`：图谱静态可视化

## 6. 树状结构可视化

从 `merged_graph.json` 生成树（自动断环）：

```bash
python -m src.convert_kg_to_tree \
  --input-json "./outputs_demo/merged_graph.json" \
  --output-dir "./outputs_demo/tree_structure" \
  --root-label "知识图谱总根"
```

输出：

- `tree_structure/tree_structure.png`
- `tree_structure/tree_interactive_local.html`
- `tree_structure/tree_structure.json`

## 7. 使用规范与建议

1. 生产跑批建议先 `--vlm-only`，确认 JSON 质量后再 `--skip-vlm` 构图，便于回溯。
2. 遇到限流（429）时，降低并发（`--vlm-workers 1~2`、`--llm-workers 1`）并提高重试。
3. 需要稳定复用结果时，务必加 `--resume`。
4. 对大数据集，优先用 `--image-list-file` 固定输入集合，保证可复现。
5. Prompt 调整入口：`src/prompts.py`。

## 8. 其他脚本（可选）

- 从单个 `vlm.json` 直接建图：`src/build_graph_from_vlm_json.py`
- 从 Word 提取图片：`src/extract_word_images.py`

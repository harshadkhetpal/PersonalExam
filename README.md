# 高中数学知识图谱框架（智谱多模态）

这是一个可扩展的代码框架，用于：

1. 从教辅资料中的思维导图图片抽取概念/知识点/定义
2. 让大模型判断知识点前后置关系
3. 生成知识图谱 JSON 与 Mermaid 思维导图文件

## 目录结构

```text
.
├── .env.example
├── requirements.txt
├── README.md
└── src
    ├── config.py
    ├── exporter.py
    ├── llm
    │   └── zhipu_client.py
    ├── main.py
    ├── models.py
    ├── pipeline.py
    ├── prompts.py
    └── utils
        ├── io_utils.py
        └── json_utils.py
```

## 快速开始

### 1) 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) 配置环境变量

复制模板：

```bash
cp .env.example .env
```

然后编辑 `.env`，重点填这两项：

- `ZHIPU_API_KEY=` 你的智谱 API Key
- `MATERIALS_DIR=` 你的教辅资料目录（包含思维导图图片）

其余参数可先保持默认。

### 3) 运行

```bash
python -m src.main
```

也可以命令行覆盖路径：

```bash
python -m src.main --materials-dir "/path/to/materials" --output-dir "./outputs"
```

## 输出文件

默认输出到 `OUTPUT_DIR`：

- `knowledge_graph.json`：结构化知识图谱
- `mindmap.mmd`：Mermaid 图文本（可粘贴到 Mermaid 渲染器查看）

## 说明

- 当前框架默认读取图片文件：`png/jpg/jpeg/webp/bmp`
- 如果你的资料是 PDF，可在后续扩展一个 `pdf -> image` 预处理步骤
- Prompt 和关系规则都在 `src/prompts.py`，可以按你的教学逻辑继续细化

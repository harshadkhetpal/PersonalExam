from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import networkx as nx
import requests
from dotenv import load_dotenv

from src.config import Settings
from src.prompts import build_extraction_prompt
from src.utils.io_utils import (
    SUPPORTED_IMAGE_SUFFIXES,
    ensure_dir,
    image_to_data_url,
    list_image_files,
    write_json,
    write_text,
)
from src.utils.json_utils import extract_json_from_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from langchain_neo4j import Neo4jGraph
except ImportError:
    try:
        from langchain_community.graphs import Neo4jGraph
    except ImportError:  # pragma: no cover
        Neo4jGraph = None  # type: ignore[assignment]


@dataclass
class ImageExtractionResult:
    image_path: Path
    topic: str
    nodes: list[dict[str, str]]
    edges: list[dict[str, str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch extract VLM JSON from images, summarize nodes by GLM, build merged KG"
    )
    parser.add_argument("--materials-dir", type=str, default="", help="Image directory (recursive scan)")
    parser.add_argument(
        "--image-list-file",
        type=str,
        default="",
        help="Optional txt file: one image path per line (or directory path). Overrides materials-dir scan.",
    )
    parser.add_argument("--output-dir", type=str, default="", help="Output directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-image VLM json if already present",
    )
    parser.add_argument("--max-images", type=int, default=0, help="Only process first N images, 0=all")
    parser.add_argument("--retry", type=int, default=3, help="Retry times for each API call")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP read timeout seconds")
    parser.add_argument("--vlm-max-tokens", type=int, default=4096, help="VLM max_tokens")
    parser.add_argument("--llm-max-tokens", type=int, default=4096, help="LLM max_tokens")
    parser.add_argument("--vlm-workers", type=int, default=1, help="Concurrent workers for VLM extraction")
    parser.add_argument("--llm-workers", type=int, default=1, help="Concurrent workers for LLM node summarization")
    parser.add_argument("--summary-batch-size", type=int, default=24, help="Nodes per LLM summary batch")
    parser.add_argument(
        "--vlm-only",
        action="store_true",
        help="Only run VLM extraction and save per-image JSON, skip merge/summarization/Neo4j",
    )
    parser.add_argument(
        "--skip-vlm",
        action="store_true",
        help="Skip VLM API calls and load existing per-image vlm_parsed.json from output directory",
    )
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="Only call VLM for images whose existing vlm_parsed.json is missing or status!=ok",
    )
    parser.add_argument("--skip-neo4j", action="store_true", help="Do not load merged graph into Neo4j")
    parser.add_argument("--neo4j-uri", type=str, default="", help="Neo4j URI")
    parser.add_argument("--neo4j-username", type=str, default="", help="Neo4j username")
    parser.add_argument("--neo4j-password", type=str, default="", help="Neo4j password")
    parser.add_argument("--neo4j-database", type=str, default="", help="Neo4j database")
    return parser.parse_args()


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_") or "image"


def _normalize_text(value: str) -> str:
    return "".join(value.lower().split())


def _read_image_list_file(list_file: Path) -> list[Path]:
    if not list_file.exists():
        raise FileNotFoundError(f"Image list file not found: {list_file}")

    image_paths: list[Path] = []
    for raw_line in list_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line).expanduser()
        if not candidate.is_absolute():
            candidate = (list_file.parent / candidate).resolve()
        else:
            candidate = candidate.resolve()

        if not candidate.exists():
            raise FileNotFoundError(f"Path from list does not exist: {candidate}")

        if candidate.is_dir():
            image_paths.extend(list_image_files(candidate))
            continue

        if candidate.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            continue
        image_paths.append(candidate)

    dedup: list[Path] = []
    seen: set[str] = set()
    for path in image_paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(path)
    return sorted(dedup)


def _infer_materials_dir(image_paths: list[Path]) -> Path:
    if not image_paths:
        return Path.cwd().resolve()
    if len(image_paths) == 1:
        return image_paths[0].parent.resolve()
    parents = [str(path.parent.resolve()) for path in image_paths]
    return Path(os.path.commonpath(parents)).resolve()


def _build_output_keys(image_paths: list[Path]) -> dict[Path, str]:
    by_stem: dict[str, list[Path]] = {}
    for image_path in image_paths:
        stem = _safe_name(image_path.stem)
        by_stem.setdefault(stem, []).append(image_path)

    output_keys: dict[Path, str] = {}
    for stem, paths in by_stem.items():
        if len(paths) == 1:
            output_keys[paths[0]] = stem
            continue
        for path in paths:
            digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
            output_keys[path] = f"{stem}__{digest}"
    return output_keys


def _read_parsed_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "status": "error",
            "image_path": str(path),
            "error": f"Invalid JSON in parsed file: {exc}",
        }
    if isinstance(data, dict):
        return data
    return {
        "status": "error",
        "image_path": str(path),
        "error": "Invalid parsed payload: root is not JSON object",
    }


def _parsed_matches_image(parsed_item: dict, image_path: Path) -> bool:
    stored = str(parsed_item.get("image_path", "")).strip()
    if not stored:
        return True
    try:
        return Path(stored).expanduser().resolve() == image_path.resolve()
    except Exception:
        return stored == str(image_path)


def _build_markdown_summary_prompt(items: list[dict[str, str]]) -> str:
    payload = {"nodes": items}
    payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
    return f"""
你是高中数学知识图谱节点总结助手。
请根据给定节点信息，为每个节点生成简洁总结，并处理公式表示。

输入 JSON：
{payload_text}

输出要求：
1) 只输出 JSON，不要输出其他说明。
2) 返回结构固定为：
{{
  "summaries": [
    {{
      "id": "节点id",
      "summary": "1-2句总结，准确、简洁，不编造",
      "markdown_formula": "若该节点含公式/符号，用Markdown LaTeX表示，例如 $\\\\forall x \\\\in M, p(x)$；没有则空字符串",
      "keywords": ["关键词1", "关键词2"]
    }}
  ]
}}
3) summary 不要重复节点原文，可补充上下文关系含义。
4) markdown_formula 必须是 Markdown 形式（行内公式用$...$，必要时可用$$...$$）。
5) 仅可使用输入信息，不确定就保持保守。
""".strip()


def _call_glm_json(
    *,
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout: int,
    retry: int,
) -> tuple[dict, str, dict]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }

    last_err: Exception | None = None
    for attempt in range(1, retry + 1):
        try:
            response = requests.post(
                base_url,
                headers=headers,
                json=payload,
                timeout=(15, timeout),
            )
            response.raise_for_status()
            data = response.json()

            msg = data["choices"][0]["message"]
            content = msg.get("content", "")
            if isinstance(content, list):
                raw_text = "\n".join(
                    item.get("text", "") for item in content if isinstance(item, dict)
                ).strip()
            else:
                raw_text = str(content).strip()

            # Keep compatibility with fenced json output.
            cleaned_text = raw_text
            if cleaned_text.startswith("```"):
                cleaned_text = cleaned_text.strip("`")
                cleaned_text = cleaned_text.replace("json\n", "", 1).strip()

            parsed = extract_json_from_text(cleaned_text)
            return parsed, raw_text, data
        except requests.HTTPError as exc:
            last_err = exc
            if attempt >= retry:
                raise RuntimeError(f"GLM call failed after {retry} attempts: {exc}") from exc

            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 429:
                # Aggressive backoff for rate-limit windows.
                time.sleep(min(15 * attempt, 90))
            else:
                time.sleep(min(2**attempt, 8))
            continue
        except Exception as exc:
            last_err = exc
            if attempt < retry:
                time.sleep(min(2**attempt, 8))
                continue
            raise RuntimeError(f"GLM call failed after {retry} attempts: {exc}") from last_err

    assert last_err is not None
    raise RuntimeError(str(last_err))


def _extract_image_graph(
    *,
    settings: Settings,
    image_path: Path,
    output_dir: Path,
    output_key: str,
    retry: int,
    timeout: int,
    vlm_max_tokens: int,
    resume: bool,
) -> dict:
    image_out_dir = output_dir / output_key
    ensure_dir(image_out_dir)
    parsed_path = image_out_dir / "vlm_parsed.json"
    raw_path = image_out_dir / "vlm_raw.txt"
    api_path = image_out_dir / "vlm_api_response.json"

    if resume and parsed_path.exists():
        existing = json.loads(parsed_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            return existing

    prompt = build_extraction_prompt()
    image_data_url = image_to_data_url(image_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        }
    ]

    result: dict
    try:
        parsed, raw_text, api_data = _call_glm_json(
            api_key=settings.zhipu_api_key,
            base_url=settings.zhipu_base_url,
            model=settings.zhipu_multimodal_model,
            messages=messages,
            max_tokens=vlm_max_tokens,
            timeout=timeout,
            retry=retry,
        )
        raw_path.write_text(raw_text, encoding="utf-8")
        api_path.write_text(json.dumps(api_data, ensure_ascii=False, indent=2), encoding="utf-8")

        result = {
            "status": "ok",
            "image_path": str(image_path),
            "topic": str(parsed.get("topic", "")).strip() or image_path.stem,
            "parsed_json": parsed,
            "raw_path": str(raw_path),
            "api_response_path": str(api_path),
        }
    except Exception as exc:
        result = {
            "status": "error",
            "image_path": str(image_path),
            "error": str(exc),
            "raw_path": str(raw_path),
            "api_response_path": str(api_path),
        }

    write_json(parsed_path, result)
    return result


def _collect_existing_vlm_results(
    image_paths: list[Path],
    output_keys: dict[Path, str],
    vlm_dir: Path,
) -> list[dict]:
    results: list[dict] = []
    for image_path in image_paths:
        key = output_keys[image_path]
        parsed_path = vlm_dir / key / "vlm_parsed.json"
        item = _read_parsed_result(parsed_path)
        if item is None:
            item = {
                "status": "error",
                "image_path": str(image_path),
                "error": f"Missing parsed result: {parsed_path}",
                "raw_path": str(vlm_dir / key / "vlm_raw.txt"),
                "api_response_path": str(vlm_dir / key / "vlm_api_response.json"),
            }
        else:
            if not _parsed_matches_image(item, image_path):
                item = {
                    "status": "error",
                    "image_path": str(image_path),
                    "error": f"Parsed file image_path mismatch: {parsed_path}",
                    "raw_path": str(vlm_dir / key / "vlm_raw.txt"),
                    "api_response_path": str(vlm_dir / key / "vlm_api_response.json"),
                }
            else:
                item["image_path"] = str(image_path)
        results.append(item)
    return results


def _select_failed_or_missing_images(
    image_paths: list[Path],
    output_keys: dict[Path, str],
    vlm_dir: Path,
) -> list[Path]:
    selected: list[Path] = []
    for image_path in image_paths:
        key = output_keys[image_path]
        parsed = _read_parsed_result(vlm_dir / key / "vlm_parsed.json")
        if parsed is None:
            selected.append(image_path)
            continue
        if parsed.get("status") != "ok" or (not _parsed_matches_image(parsed, image_path)):
            selected.append(image_path)
    return selected


def _clean_nodes(raw_nodes: object) -> list[dict[str, str]]:
    if not isinstance(raw_nodes, list):
        return []
    dedup: dict[str, dict[str, str]] = {}
    for item in raw_nodes:
        if not isinstance(item, dict):
            continue
        node_id = str(item.get("id", "")).strip()
        if not node_id:
            continue
        if node_id in dedup:
            continue
        dedup[node_id] = {
            "id": node_id,
            "label": str(item.get("label", "")).strip() or node_id,
            "type": str(item.get("type", "概念")).strip() or "概念",
        }
    return list(dedup.values())


def _clean_edges(raw_edges: object, valid_ids: set[str]) -> list[dict[str, str]]:
    if not isinstance(raw_edges, list):
        return []
    dedup: set[tuple[str, str, str]] = set()
    cleaned: list[dict[str, str]] = []
    for item in raw_edges:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "")).strip()
        target = str(item.get("target", "")).strip()
        relation = str(item.get("relation", "相关")).strip() or "相关"
        if not source or not target or source == target:
            continue
        if source not in valid_ids or target not in valid_ids:
            continue
        key = (source, target, relation)
        if key in dedup:
            continue
        dedup.add(key)
        cleaned.append({"source": source, "target": target, "relation": relation})
    return cleaned


def _collect_image_results(parsed_results: list[dict]) -> list[ImageExtractionResult]:
    output: list[ImageExtractionResult] = []
    for item in parsed_results:
        if item.get("status") != "ok":
            continue
        payload = item.get("parsed_json", {})
        if not isinstance(payload, dict):
            continue
        topic = str(payload.get("topic", "")).strip() or Path(str(item.get("image_path", ""))).stem
        nodes = _clean_nodes(payload.get("nodes", []))
        valid_ids = {n["id"] for n in nodes}
        edges = _clean_edges(payload.get("edges", []), valid_ids=valid_ids)
        output.append(
            ImageExtractionResult(
                image_path=Path(str(item.get("image_path"))),
                topic=topic,
                nodes=nodes,
                edges=edges,
            )
        )
    return output


def _build_merged_graph(
    image_results: list[ImageExtractionResult],
) -> tuple[list[dict], list[dict], dict[tuple[str, str], str], dict[str, dict]]:
    global_node_map: dict[str, dict] = {}
    node_key_to_global_id: dict[str, str] = {}
    local_to_global: dict[tuple[str, str], str] = {}

    def _node_key(node_label: str, node_type: str) -> str:
        return f"{_normalize_text(node_type)}::{_normalize_text(node_label)}"

    for image_result in image_results:
        image_name = image_result.image_path.name
        for node in image_result.nodes:
            key = _node_key(node["label"], node["type"])
            if key not in node_key_to_global_id:
                global_id = f"G{len(node_key_to_global_id) + 1:04d}"
                node_key_to_global_id[key] = global_id
                global_node_map[global_id] = {
                    "id": global_id,
                    "label": node["label"],
                    "type": node["type"],
                    "source_images": {image_name},
                    "source_topics": {image_result.topic},
                    "summary": "",
                    "markdown_formula": "",
                    "keywords": set(),
                }
            else:
                global_id = node_key_to_global_id[key]
                global_node_map[global_id]["source_images"].add(image_name)
                global_node_map[global_id]["source_topics"].add(image_result.topic)

            local_to_global[(image_name, node["id"])] = global_id

    edge_acc: dict[tuple[str, str, str], dict] = {}
    for image_result in image_results:
        image_name = image_result.image_path.name
        for edge in image_result.edges:
            source_id = local_to_global.get((image_name, edge["source"]))
            target_id = local_to_global.get((image_name, edge["target"]))
            if not source_id or not target_id or source_id == target_id:
                continue
            relation = edge["relation"]
            key = (source_id, target_id, relation)
            if key not in edge_acc:
                edge_acc[key] = {
                    "source": source_id,
                    "target": target_id,
                    "relation": relation,
                    "support_images": {image_name},
                    "support_count": 1,
                }
            else:
                edge_acc[key]["support_images"].add(image_name)
                edge_acc[key]["support_count"] = len(edge_acc[key]["support_images"])

    merged_nodes = sorted(
        global_node_map.values(),
        key=lambda x: x["id"],
    )
    merged_edges = sorted(
        edge_acc.values(),
        key=lambda x: (x["source"], x["target"], x["relation"]),
    )

    return merged_nodes, merged_edges, local_to_global, global_node_map


def _build_node_context(
    node: dict,
    edges: list[dict],
    node_by_id: dict[str, dict],
) -> str:
    snippets: list[str] = []
    for edge in edges:
        if edge["source"] == node["id"]:
            target_label = node_by_id.get(edge["target"], {}).get("label", edge["target"])
            snippets.append(f"{node['label']} --{edge['relation']}--> {target_label}")
        elif edge["target"] == node["id"]:
            source_label = node_by_id.get(edge["source"], {}).get("label", edge["source"])
            snippets.append(f"{source_label} --{edge['relation']}--> {node['label']}")
        if len(snippets) >= 6:
            break
    return "; ".join(snippets)


def _summarize_nodes_with_llm(
    *,
    settings: Settings,
    merged_nodes: list[dict],
    merged_edges: list[dict],
    batch_size: int,
    llm_max_tokens: int,
    timeout: int,
    retry: int,
    llm_workers: int,
    output_dir: Path,
) -> tuple[list[dict], list[dict]]:
    node_by_id = {node["id"]: node for node in merged_nodes}
    summary_cache: dict[str, dict] = {}
    total_batches = (len(merged_nodes) + batch_size - 1) // batch_size
    batch_specs: list[tuple[int, int, list[dict]]] = []
    for batch_index, start in enumerate(range(0, len(merged_nodes), batch_size), start=1):
        batch_specs.append((batch_index, start, merged_nodes[start : start + batch_size]))

    def _run_one(batch_index: int, start: int, batch: list[dict]) -> dict:
        prompt_items = []
        for node in batch:
            prompt_items.append(
                {
                    "id": node["id"],
                    "label": node["label"],
                    "type": node["type"],
                    "context": _build_node_context(node, merged_edges, node_by_id),
                }
            )
        prompt = _build_markdown_summary_prompt(prompt_items)
        messages = [{"role": "user", "content": prompt}]

        try:
            parsed, raw_text, api_data = _call_glm_json(
                api_key=settings.zhipu_api_key,
                base_url=settings.zhipu_base_url,
                model=settings.zhipu_text_model,
                messages=messages,
                max_tokens=llm_max_tokens,
                timeout=timeout,
                retry=retry,
            )
            return {
                "status": "ok",
                "batch_index": batch_index,
                "batch_start": start,
                "batch_size": len(batch),
                "input_ids": [item["id"] for item in prompt_items],
                "parsed_json": parsed,
                "raw_text": raw_text,
                "api_response": api_data,
            }
        except Exception as exc:
            return {
                "status": "error",
                "batch_index": batch_index,
                "batch_start": start,
                "batch_size": len(batch),
                "input_ids": [item["id"] for item in prompt_items],
                "error": str(exc),
            }

    batch_results: list[dict] = []
    workers = max(1, llm_workers)
    if workers == 1:
        for batch_index, start, batch in batch_specs:
            print(f"[LLM] Batch {batch_index}/{total_batches} ({len(batch)} nodes)")
            batch_results.append(_run_one(batch_index, start, batch))
    else:
        print(f"[LLM] Running {total_batches} batches with workers={workers}")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_spec = {
                executor.submit(_run_one, batch_index, start, batch): (batch_index, len(batch))
                for batch_index, start, batch in batch_specs
            }
            ordered_results: dict[int, dict] = {}
            done_count = 0
            for future in as_completed(future_to_spec):
                batch_index, batch_len = future_to_spec[future]
                try:
                    result = future.result()
                except Exception as exc:  # pragma: no cover
                    result = {
                        "status": "error",
                        "batch_index": batch_index,
                        "batch_start": -1,
                        "batch_size": batch_len,
                        "input_ids": [],
                        "error": str(exc),
                    }
                ordered_results[batch_index] = result
                done_count += 1
                print(
                    f"[LLM] Done {done_count}/{total_batches} "
                    f"(batch={batch_index}, status={result.get('status')})"
                )
            batch_results = [ordered_results[idx] for idx in sorted(ordered_results)]

    summary_dir = output_dir / "node_summary_batches"
    ensure_dir(summary_dir)
    for idx, batch_result in enumerate(batch_results, start=1):
        out_path = summary_dir / f"batch_{idx:03d}.json"
        write_json(out_path, batch_result)

    for batch_result in batch_results:
        if batch_result.get("status") != "ok":
            continue
        parsed = batch_result.get("parsed_json", {})
        if not isinstance(parsed, dict):
            continue
        summaries = parsed.get("summaries", [])
        if not isinstance(summaries, list):
            continue
        for item in summaries:
            if not isinstance(item, dict):
                continue
            node_id = str(item.get("id", "")).strip()
            if not node_id:
                continue
            summary_cache[node_id] = {
                "summary": str(item.get("summary", "")).strip(),
                "markdown_formula": str(item.get("markdown_formula", "")).strip(),
                "keywords": [
                    str(v).strip()
                    for v in item.get("keywords", [])
                    if str(v).strip()
                ]
                if isinstance(item.get("keywords", []), list)
                else [],
            }

    for node in merged_nodes:
        summary_item = summary_cache.get(node["id"])
        if summary_item:
            node["summary"] = summary_item["summary"]
            node["markdown_formula"] = summary_item["markdown_formula"]
            node["keywords"] = set(summary_item["keywords"])
        else:
            # Fallback for failed/missing batch entries.
            node["summary"] = f"{node['label']}（{node['type']}）"
            node["markdown_formula"] = ""
            node["keywords"] = {node["type"]}

    return merged_nodes, batch_results


def _write_merged_outputs(
    *,
    output_dir: Path,
    topic: str,
    nodes: list[dict],
    edges: list[dict],
    image_results: list[ImageExtractionResult],
    parsed_results: list[dict],
    summary_batches: list[dict],
) -> None:
    for node in nodes:
        node["source_images"] = sorted(node["source_images"])
        node["source_topics"] = sorted(node["source_topics"])
        node["keywords"] = sorted(node["keywords"])
    for edge in edges:
        edge["support_images"] = sorted(edge["support_images"])

    merged_payload = {
        "topic": topic,
        "nodes": nodes,
        "edges": edges,
        "metadata": {
            "image_count_total": len(parsed_results),
            "image_count_success": len(image_results),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "summary_batch_count": len(summary_batches),
        },
    }
    write_json(output_dir / "merged_graph.json", merged_payload)

    with (output_dir / "merged_nodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "label",
                "type",
                "summary",
                "markdown_formula",
                "keywords",
                "source_images",
                "source_topics",
            ]
        )
        for node in nodes:
            writer.writerow(
                [
                    node["id"],
                    node["label"],
                    node["type"],
                    node["summary"],
                    node["markdown_formula"],
                    "|".join(node["keywords"]),
                    "|".join(node["source_images"]),
                    "|".join(node["source_topics"]),
                ]
            )

    with (output_dir / "merged_edges.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target", "relation", "support_count", "support_images"])
        for edge in edges:
            writer.writerow(
                [
                    edge["source"],
                    edge["target"],
                    edge["relation"],
                    edge["support_count"],
                    "|".join(edge["support_images"]),
                ]
            )

    cypher_lines = [f"// Topic: {topic}", ""]
    for node in nodes:
        safe = lambda v: str(v).replace("\\", "\\\\").replace('"', '\\"')
        cypher_lines.append(
            'MERGE (n:KGNode {id: "%s"}) '
            'SET n.label = "%s", n.type = "%s", n.summary = "%s", n.markdown_formula = "%s", '
            'n.keywords = "%s", n.source_images = "%s", n.source_topics = "%s", n.topic = "%s";'
            % (
                safe(node["id"]),
                safe(node["label"]),
                safe(node["type"]),
                safe(node["summary"]),
                safe(node["markdown_formula"]),
                safe("|".join(node["keywords"])),
                safe("|".join(node["source_images"])),
                safe("|".join(node["source_topics"])),
                safe(topic),
            )
        )
    if edges:
        cypher_lines.append("")
    for edge in edges:
        safe = lambda v: str(v).replace("\\", "\\\\").replace('"', '\\"')
        cypher_lines.append(
            'MATCH (a:KGNode {id: "%s"}), (b:KGNode {id: "%s"}) '
            'MERGE (a)-[r:KG_REL {relation: "%s"}]->(b) '
            'SET r.support_count = %d, r.support_images = "%s";'
            % (
                safe(edge["source"]),
                safe(edge["target"]),
                safe(edge["relation"]),
                int(edge["support_count"]),
                safe("|".join(edge["support_images"])),
            )
        )
    write_text(output_dir / "merged_graph.cypher", "\n".join(cypher_lines).strip() + "\n")


def _visualize_graph(output_dir: Path, topic: str, nodes: list[dict], edges: list[dict]) -> Path:
    graph = nx.DiGraph()
    for node in nodes:
        graph.add_node(
            node["id"],
            label=node["label"],
            type=node["type"],
            summary=node["summary"],
        )
    for edge in edges:
        graph.add_edge(
            edge["source"],
            edge["target"],
            relation=edge["relation"],
        )

    if graph.number_of_nodes() == 0:
        raise ValueError("No merged nodes to visualize")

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
        "主题": "#E63946",
        "子主题": "#F4A261",
        "概念": "#2A9D8F",
        "定义": "#457B9D",
        "符号": "#8D99AE",
        "命题": "#6D597A",
        "否定关系": "#BC6C25",
        "示例": "#84A98C",
    }
    node_colors = [type_colors.get(graph.nodes[n].get("type", ""), "#A8DADC") for n in graph.nodes]

    width = max(14, min(30, graph.number_of_nodes() // 3 + 12))
    height = max(10, min(24, graph.number_of_nodes() // 4 + 10))
    plt.figure(figsize=(width, height))
    pos = nx.spring_layout(graph, seed=42, k=1.2 / max(1, graph.number_of_nodes() ** 0.5), iterations=240)

    nx.draw_networkx_nodes(graph, pos, node_size=1250, node_color=node_colors, alpha=0.95)
    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=13,
        width=1.1,
        edge_color="#1D3557",
        alpha=0.82,
    )

    def _short(v: str, n: int = 14) -> str:
        text = " ".join(v.split())
        if len(text) <= n:
            return text
        return text[: n - 1] + "…"

    labels = {n: _short(graph.nodes[n].get("label", n)) for n in graph.nodes}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8)

    if graph.number_of_edges() <= 140:
        edge_labels = {(u, v): d.get("relation", "相关") for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=6.8, font_color="#264653")

    plt.title(f"高中数学知识图谱（{topic}）")
    plt.axis("off")
    plt.tight_layout()
    fig_path = output_dir / "merged_knowledge_graph.png"
    plt.savefig(fig_path, dpi=230)
    plt.close()
    return fig_path


def _load_to_neo4j(
    *,
    nodes: list[dict],
    edges: list[dict],
    topic: str,
    args: argparse.Namespace,
) -> tuple[bool, str]:
    if args.skip_neo4j:
        return False, "Skipped by --skip-neo4j"
    if Neo4jGraph is None:
        return False, "Neo4jGraph dependency missing"

    uri = args.neo4j_uri.strip() or os.getenv("NEO4J_URI", "bolt://localhost:7687").strip()
    username = args.neo4j_username.strip() or os.getenv("NEO4J_USERNAME", "neo4j").strip()
    password = args.neo4j_password.strip() or os.getenv("NEO4J_PASSWORD", "").strip()
    database = args.neo4j_database.strip() or os.getenv("NEO4J_DATABASE", "neo4j").strip()
    if not password:
        return False, "Missing NEO4J_PASSWORD"

    try:
        neo4j_graph = Neo4jGraph(
            url=uri,
            username=username,
            password=password,
            database=database,
            refresh_schema=False,
        )
        neo4j_graph.query("RETURN 1 AS ok")
        neo4j_graph.query("MATCH (n:KGNode) DETACH DELETE n")

        node_rows = []
        for node in nodes:
            node_rows.append(
                {
                    "id": node["id"],
                    "label": node["label"],
                    "type": node["type"],
                    "summary": node["summary"],
                    "markdown_formula": node["markdown_formula"],
                    "keywords": node["keywords"],
                    "source_images": node["source_images"],
                    "source_topics": node["source_topics"],
                    "topic": topic,
                }
            )
        edge_rows = []
        for edge in edges:
            edge_rows.append(
                {
                    "source": edge["source"],
                    "target": edge["target"],
                    "relation": edge["relation"],
                    "support_count": int(edge["support_count"]),
                    "support_images": edge["support_images"],
                }
            )

        if node_rows:
            neo4j_graph.query(
                """
                UNWIND $rows AS row
                MERGE (n:KGNode {id: row.id})
                SET n.label = row.label,
                    n.type = row.type,
                    n.summary = row.summary,
                    n.markdown_formula = row.markdown_formula,
                    n.keywords = row.keywords,
                    n.source_images = row.source_images,
                    n.source_topics = row.source_topics,
                    n.topic = row.topic
                """,
                params={"rows": node_rows},
            )

        if edge_rows:
            neo4j_graph.query(
                """
                UNWIND $rows AS row
                MATCH (a:KGNode {id: row.source})
                MATCH (b:KGNode {id: row.target})
                MERGE (a)-[r:KG_REL {relation: row.relation}]->(b)
                SET r.support_count = row.support_count,
                    r.support_images = row.support_images
                """,
                params={"rows": edge_rows},
            )
        return True, f"Loaded into Neo4j: {uri} (db={database})"
    except Exception as exc:  # pragma: no cover
        return False, f"Neo4j load failed: {exc}"


def main() -> None:
    load_dotenv(override=True)
    args = parse_args()
    settings = Settings.from_env()

    need_glm = (not args.skip_vlm) or (not args.vlm_only)
    if need_glm and not settings.zhipu_api_key:
        raise ValueError("Missing ZHIPU_API_KEY")

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir.strip()
        else settings.output_dir.expanduser().resolve()
    )
    ensure_dir(output_dir)

    vlm_dir = output_dir / "vlm_json_per_image"
    ensure_dir(vlm_dir)

    materials_dir: Path | None
    if args.materials_dir.strip():
        materials_dir = Path(args.materials_dir).expanduser().resolve()
    elif settings.materials_dir is not None:
        materials_dir = settings.materials_dir.expanduser().resolve()
    else:
        materials_dir = None

    if args.image_list_file.strip():
        image_paths = _read_image_list_file(Path(args.image_list_file).expanduser().resolve())
        if materials_dir is None:
            materials_dir = _infer_materials_dir(image_paths)
    else:
        if materials_dir is None:
            raise ValueError(
                "Missing image source. Set MATERIALS_DIR / --materials-dir or pass --image-list-file."
            )
        if not materials_dir.exists():
            raise FileNotFoundError(f"Materials dir not found: {materials_dir}")
        image_paths = list_image_files(materials_dir)

    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError("No image files found for current input")

    if materials_dir is None:
        materials_dir = _infer_materials_dir(image_paths)

    output_keys = _build_output_keys(image_paths)

    parsed_results: list[dict] = []
    if args.skip_vlm:
        print("[VLM] Skipped by --skip-vlm; loading existing vlm_parsed.json files")
        parsed_results = _collect_existing_vlm_results(
            image_paths=image_paths,
            output_keys=output_keys,
            vlm_dir=vlm_dir,
        )
    else:
        run_image_paths = image_paths
        if args.only_failed:
            run_image_paths = _select_failed_or_missing_images(
                image_paths=image_paths,
                output_keys=output_keys,
                vlm_dir=vlm_dir,
            )
            print(
                f"[VLM] only-failed mode: selected {len(run_image_paths)} / {len(image_paths)} images"
            )

        vlm_workers = max(1, args.vlm_workers)
        if run_image_paths:
            if vlm_workers == 1:
                for idx, image_path in enumerate(run_image_paths, start=1):
                    print(f"[VLM] ({idx}/{len(run_image_paths)}) {image_path.name}")
                    _extract_image_graph(
                        settings=settings,
                        image_path=image_path,
                        output_dir=vlm_dir,
                        output_key=output_keys[image_path],
                        retry=max(1, args.retry),
                        timeout=max(20, args.timeout),
                        vlm_max_tokens=max(256, args.vlm_max_tokens),
                        resume=args.resume,
                    )
            else:
                print(f"[VLM] Running {len(run_image_paths)} images with workers={vlm_workers}")
                indexed_paths = list(enumerate(run_image_paths, start=1))
                with ThreadPoolExecutor(max_workers=vlm_workers) as executor:
                    future_to_spec = {
                        executor.submit(
                            _extract_image_graph,
                            settings=settings,
                            image_path=image_path,
                            output_dir=vlm_dir,
                            output_key=output_keys[image_path],
                            retry=max(1, args.retry),
                            timeout=max(20, args.timeout),
                            vlm_max_tokens=max(256, args.vlm_max_tokens),
                            resume=args.resume,
                        ): (idx, image_path)
                        for idx, image_path in indexed_paths
                    }
                    done_count = 0
                    for future in as_completed(future_to_spec):
                        idx, image_path = future_to_spec[future]
                        try:
                            result = future.result()
                        except Exception as exc:  # pragma: no cover
                            result = {
                                "status": "error",
                                "image_path": str(image_path),
                                "error": str(exc),
                            }
                        done_count += 1
                        print(
                            f"[VLM] Done {done_count}/{len(run_image_paths)} "
                            f"(idx={idx}, status={result.get('status')}) {image_path.name}"
                        )
        else:
            print("[VLM] No images selected for this run")

        parsed_results = _collect_existing_vlm_results(
            image_paths=image_paths,
            output_keys=output_keys,
            vlm_dir=vlm_dir,
        )

    write_json(output_dir / "vlm_run_summary.json", {"results": parsed_results})

    image_results = _collect_image_results(parsed_results)
    if not image_results:
        raise RuntimeError("No successful VLM parsed results. Cannot build merged graph.")

    success_count = sum(1 for item in parsed_results if item.get("status") == "ok")
    fail_count = len(parsed_results) - success_count
    if args.vlm_only:
        print("-" * 60)
        print(f"Materials dir: {materials_dir}")
        print(f"Output dir: {output_dir}")
        print(f"Images total: {len(parsed_results)} | success: {success_count} | failed: {fail_count}")
        print(f"VLM summary: {output_dir / 'vlm_run_summary.json'}")
        return

    merged_nodes, merged_edges, _, _ = _build_merged_graph(image_results)

    print(f"[LLM] Summarizing {len(merged_nodes)} merged nodes...")
    merged_nodes, summary_batches = _summarize_nodes_with_llm(
        settings=settings,
        merged_nodes=merged_nodes,
        merged_edges=merged_edges,
        batch_size=max(1, args.summary_batch_size),
        llm_max_tokens=max(256, args.llm_max_tokens),
        timeout=max(20, args.timeout),
        retry=max(1, args.retry),
        llm_workers=max(1, args.llm_workers),
        output_dir=output_dir,
    )

    merged_topic = f"{materials_dir.name}_merged_kg"
    _write_merged_outputs(
        output_dir=output_dir,
        topic=merged_topic,
        nodes=merged_nodes,
        edges=merged_edges,
        image_results=image_results,
        parsed_results=parsed_results,
        summary_batches=summary_batches,
    )
    fig_path = _visualize_graph(
        output_dir=output_dir,
        topic=merged_topic,
        nodes=merged_nodes,
        edges=merged_edges,
    )
    neo4j_ok, neo4j_msg = _load_to_neo4j(
        nodes=merged_nodes,
        edges=merged_edges,
        topic=merged_topic,
        args=args,
    )

    print("-" * 60)
    print(f"Materials dir: {materials_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Images total: {len(parsed_results)} | success: {success_count} | failed: {fail_count}")
    print(f"Merged nodes: {len(merged_nodes)} | merged edges: {len(merged_edges)}")
    print(f"Merged graph JSON: {output_dir / 'merged_graph.json'}")
    print(f"Visualization: {fig_path}")
    print(f"Neo4j loaded: {neo4j_ok} | {neo4j_msg}")


if __name__ == "__main__":
    main()

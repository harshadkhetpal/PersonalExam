from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

from src.config import Settings
from src.utils.io_utils import ensure_dir, image_to_data_url
from src.utils.json_utils import extract_json_from_text


SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


@dataclass
class ClassificationResult:
    is_related: bool
    confidence: float
    reason: str
    raw_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify images with GLM VLM and keep only mind-map related ones."
    )
    parser.add_argument("--input-dir", required=True, type=str, help="Directory containing images")
    parser.add_argument(
        "--unrelated-dir",
        default="",
        type=str,
        help="Where unrelated images are moved (default: <input-dir>_unrelated)",
    )
    parser.add_argument(
        "--model",
        default="",
        type=str,
        help="Override multimodal model, default from .env ZHIPU_MULTIMODAL_MODEL",
    )
    parser.add_argument(
        "--report-path",
        default="",
        type=str,
        help="CSV report path (default: <input-dir>/mindmap_filter_report.csv)",
    )
    parser.add_argument(
        "--retry",
        default=3,
        type=int,
        help="Retry attempts on API/network failures",
    )
    parser.add_argument(
        "--workers",
        default=6,
        type=int,
        help="Number of parallel VLM requests",
    )
    parser.add_argument(
        "--timeout",
        default=45,
        type=int,
        help="Per-request timeout seconds",
    )
    parser.add_argument(
        "--tqdm-mininterval",
        default=2.0,
        type=float,
        help="Minimum seconds between tqdm refreshes",
    )
    parser.add_argument(
        "--limit",
        default=0,
        type=int,
        help="Only process first N images (0 means all)",
    )
    return parser.parse_args()


def list_images(root: Path) -> list[Path]:
    paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES]
    return sorted(paths)


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt() -> str:
    return """
你是图像筛选助手。请判断图片是否“与数学思维导图相关”。

判定为相关（true）的情况：
- 图片主体是思维导图/知识结构图/知识网络图
- 存在中心主题 + 分支节点 + 层级关系（线条、箭头、连线等）

判定为不相关（false）的情况：
- 题目页、习题页、讲义正文、封面、广告页、二维码页、表格页、普通插图
- 即使包含“知识点”文字，但不是导图结构

只输出 JSON，不要其他文字，格式如下：
{
  "related": true,
  "confidence": 0.92,
  "reason": "一句话简短原因"
}
""".strip()


def classify_image(
    settings: Settings,
    model: str,
    image_path: Path,
    retry: int,
) -> ClassificationResult:
    prompt = build_prompt()
    image_data_url = image_to_data_url(image_path)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    headers = {
        "Authorization": f"Bearer {settings.zhipu_api_key}",
        "Content-Type": "application/json",
    }

    last_error: Exception | None = None
    for attempt in range(1, retry + 1):
        try:
            response = requests.post(
                settings.zhipu_base_url,
                headers=headers,
                json=payload,
                timeout=settings.request_timeout,
            )
            response.raise_for_status()
            data = response.json()
            msg = data["choices"][0]["message"]
            raw_text = str(msg.get("content", "")).strip()
            if not raw_text:
                raw_text = str(msg.get("reasoning_content", "")).strip()

            parsed = extract_json_from_text(raw_text)
            related = bool(parsed.get("related", False))
            confidence = float(parsed.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))
            reason = str(parsed.get("reason", "")).strip()

            return ClassificationResult(
                is_related=related,
                confidence=confidence,
                reason=reason,
                raw_text=raw_text,
            )
        except Exception as exc:
            last_error = exc
            if attempt < retry:
                time.sleep(min(2**attempt, 8))
                continue
            raise RuntimeError(f"Failed to classify image: {image_path}") from last_error

    raise RuntimeError(f"Failed to classify image: {image_path}") from last_error


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    idx = 2
    while True:
        candidate = path.with_name(f"{stem}_dup{idx}{suffix}")
        if not candidate.exists():
            return candidate
        idx += 1


def build_report_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "image_path",
            "sha1",
            "is_related",
            "confidence",
            "reason",
            "action",
            "target_path",
            "error",
        ],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def main() -> None:
    args = parse_args()
    settings = Settings.from_env()
    settings.request_timeout = max(5, int(args.timeout))
    settings.validate()

    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    unrelated_dir = (
        Path(args.unrelated_dir).expanduser().resolve()
        if args.unrelated_dir.strip()
        else input_dir.parent / f"{input_dir.name}_unrelated"
    )
    ensure_dir(unrelated_dir)

    report_path = (
        Path(args.report_path).expanduser().resolve()
        if args.report_path.strip()
        else input_dir / "mindmap_filter_report.csv"
    )

    model = args.model.strip() or settings.zhipu_multimodal_model

    images = list_images(input_dir)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        print(f"No images found in: {input_dir}")
        return

    report_rows: list[dict[str, str]] = []
    digest_to_paths: dict[str, list[Path]] = {}
    for image_path in tqdm(images, desc="Hashing", unit="img", mininterval=args.tqdm_mininterval):
        digest = file_sha1(image_path)
        digest_to_paths.setdefault(digest, []).append(image_path)

    digest_to_result: dict[str, ClassificationResult] = {}
    digest_to_error: dict[str, str] = {}
    unique_representatives = {digest: paths[0] for digest, paths in digest_to_paths.items()}

    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_digest = {
            executor.submit(
                classify_image,
                settings=settings,
                model=model,
                image_path=rep_image,
                retry=max(1, args.retry),
            ): digest
            for digest, rep_image in unique_representatives.items()
        }

        for future in tqdm(
            as_completed(future_to_digest),
            total=len(future_to_digest),
            desc="VLM classify",
            unit="img",
            mininterval=args.tqdm_mininterval,
        ):
            digest = future_to_digest[future]
            try:
                digest_to_result[digest] = future.result()
            except Exception as exc:
                digest_to_error[digest] = str(exc)

    kept = 0
    moved = 0
    failed = 0
    for digest, paths in tqdm(
        digest_to_paths.items(),
        desc="Apply decisions",
        unit="hash",
        mininterval=args.tqdm_mininterval,
    ):
        result = digest_to_result.get(digest)
        error = digest_to_error.get(digest, "")

        for image_path in paths:
            row = {
                "image_path": str(image_path),
                "sha1": digest,
                "is_related": "",
                "confidence": "",
                "reason": "",
                "action": "",
                "target_path": "",
                "error": "",
            }

            if error:
                failed += 1
                row["action"] = "failed_keep"
                row["target_path"] = str(image_path)
                row["error"] = error
                report_rows.append(row)
                continue

            assert result is not None
            row["is_related"] = "1" if result.is_related else "0"
            row["confidence"] = f"{result.confidence:.4f}"
            row["reason"] = result.reason

            if result.is_related:
                kept += 1
                row["action"] = "kept"
                row["target_path"] = str(image_path)
            else:
                target_path = unique_path(unrelated_dir / image_path.name)
                image_path.replace(target_path)
                moved += 1
                row["action"] = "moved_to_unrelated"
                row["target_path"] = str(target_path)

            report_rows.append(row)

    report_path.write_text(build_report_csv(report_rows), encoding="utf-8")

    summary = {
        "input_dir": str(input_dir),
        "unrelated_dir": str(unrelated_dir),
        "model": model,
        "total_processed": total,
        "kept_related": kept,
        "moved_unrelated": moved,
        "failed": failed,
        "unique_api_calls": len(unique_representatives),
        "workers": workers,
        "report_path": str(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

from src.utils.io_utils import ensure_dir, write_text


SUPPORTED_WORD_SUFFIXES = {".docx", ".docm"}
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract images from Word files and rename using document names."
    )
    parser.add_argument("--input-dir", required=True, type=str, help="Directory containing Word files")
    parser.add_argument(
        "--output-dir",
        required=True,
        type=str,
        help="Directory where extracted images will be stored",
    )
    parser.add_argument(
        "--name-contains",
        default="",
        type=str,
        help="Only process Word files whose filename contains this keyword, e.g. 精讲",
    )
    return parser.parse_args()


def list_word_files(root: Path, name_contains: str = "") -> list[Path]:
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_WORD_SUFFIXES]
    if name_contains:
        files = [p for p in files if name_contains in p.stem]
    return sorted(files)


def extract_images_from_word(word_file: Path) -> list[tuple[str, bytes]]:
    images: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(word_file, "r") as archive:
        media_files = [name for name in archive.namelist() if name.startswith("word/media/")]
        for media_name in sorted(media_files):
            suffix = Path(media_name).suffix.lower()
            if suffix not in SUPPORTED_IMAGE_SUFFIXES:
                continue
            images.append((suffix, archive.read(media_name)))
    return images


def build_output_path(output_dir: Path, base_name: str, suffix: str, index: int) -> Path:
    if index == 1:
        candidate = output_dir / f"{base_name}{suffix}"
    else:
        candidate = output_dir / f"{base_name}_{index:02d}{suffix}"

    if not candidate.exists():
        return candidate

    duplicate_no = 2
    while True:
        if index == 1:
            candidate = output_dir / f"{base_name}_dup{duplicate_no}{suffix}"
        else:
            candidate = output_dir / f"{base_name}_{index:02d}_dup{duplicate_no}{suffix}"
        if not candidate.exists():
            return candidate
        duplicate_no += 1


def build_manifest_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "word_file",
            "image_index",
            "output_image",
        ],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    name_contains = args.name_contains.strip()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    ensure_dir(output_dir)
    word_files = list_word_files(input_dir, name_contains=name_contains)
    if not word_files:
        if name_contains:
            print(f"No Word files found in: {input_dir} (filter: {name_contains})")
        else:
            print(f"No Word files found in: {input_dir}")
        return

    manifest_rows: list[dict[str, str]] = []
    extracted_count = 0

    for word_file in word_files:
        base_name = word_file.stem
        images = extract_images_from_word(word_file)
        if not images:
            continue

        for idx, (suffix, image_bytes) in enumerate(images, start=1):
            output_path = build_output_path(output_dir, base_name, suffix, idx)
            output_path.write_bytes(image_bytes)
            extracted_count += 1
            manifest_rows.append(
                {
                    "word_file": str(word_file),
                    "image_index": str(idx),
                    "output_image": str(output_path),
                }
            )

    manifest_path = output_dir / "manifest.csv"
    write_text(manifest_path, build_manifest_csv(manifest_rows))

    print(f"Word files scanned: {len(word_files)}")
    if name_contains:
        print(f"Name filter: {name_contains}")
    print(f"Images extracted: {extracted_count}")
    print(f"Output dir: {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Create visual overlays for Spinal-AI2024 COCO annotations.

The script deliberately uses only Python's standard library. It writes SVG files
that reference the original JPG images and overlay COCO bboxes and segmentation
polygons, plus an HTML gallery for quick visual inspection.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
DEFAULT_OUT_DIR = Path("outputs/figures/coco_annotations")


def log(message: str) -> None:
    print(message, flush=True)


def as_posix(path: Path) -> str:
    return path.as_posix()


def xml_attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def find_dataset_root(raw_root: Path) -> Path:
    """Find the Spinal-AI2024 folder without depending on exact casing."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")

    required = {"cobb_spinal-ai2024-train_gt.txt", "cobb_spinal-ai2024-test_gt.txt"}
    candidates = [raw_root] + [path for path in raw_root.rglob("*") if path.is_dir()]
    scored: list[tuple[int, Path]] = []
    for path in candidates:
        child_names = {child.name.lower() for child in path.iterdir()} if path.exists() else set()
        score = len(required & child_names) * 10
        score += sum(
            1
            for child in path.iterdir()
            if child.is_file() and child.suffix.lower() == ".zip" and "annotation" in child.name.lower()
        )
        score += sum(
            1
            for child in path.iterdir()
            if child.is_dir() and child.name.lower().startswith("spinal-ai2024-subset")
        )
        scored.append((score, path))

    best_score, best_path = max(scored, key=lambda item: item[0])
    if best_score <= 0:
        raise FileNotFoundError(f"Could not identify Spinal-AI2024 dataset under {raw_root}")
    return best_path


def find_coco_json(processed_root: Path, split: str) -> Path:
    split = split.lower()
    preferred_dir = processed_root / f"annotations_{split}"
    candidates: list[Path] = []
    if preferred_dir.exists():
        candidates.extend(preferred_dir.rglob("*.json"))
    if processed_root.exists():
        candidates.extend(path for path in processed_root.rglob("*.json") if split in path.name.lower())

    unique_candidates = sorted(set(candidates), key=lambda path: (len(path.parts), path.name))
    if not unique_candidates:
        raise FileNotFoundError(
            f"Could not find a {split} COCO JSON under {processed_root}. "
            "Run src/data/inspect_annotations.py first if the zips are not extracted."
        )
    return unique_candidates[0]


def load_coco(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not all(key in data for key in ["images", "annotations", "categories"]):
        raise ValueError(f"JSON does not look like COCO: {json_path}")
    return data


def build_image_index(dataset_root: Path) -> dict[str, Path]:
    """Index JPGs by basename without reading image pixels."""
    image_paths: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = defaultdict(list)
    for path in dataset_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name in image_paths:
            duplicates[path.name].append(path)
        else:
            image_paths[path.name] = path

    if duplicates:
        log(f"Warning: found {len(duplicates)} duplicated image basenames; first path will be used.")
    return image_paths


def group_annotations_by_image(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if not isinstance(ann, dict):
            continue
        image_id = ann.get("image_id")
        if isinstance(image_id, int):
            grouped[image_id].append(ann)
    return grouped


def category_map(coco: dict[str, Any]) -> dict[int, str]:
    categories: dict[int, str] = {}
    for category in coco.get("categories", []):
        if not isinstance(category, dict):
            continue
        category_id = category.get("id")
        if isinstance(category_id, int):
            categories[category_id] = str(category.get("name", category_id))
    return categories


def segmentation_polygons(segmentation: Any) -> list[list[tuple[float, float]]]:
    """Return COCO polygon points; ignore RLE or malformed segments."""
    polygons: list[list[tuple[float, float]]] = []
    if not isinstance(segmentation, list):
        return polygons

    for segment in segmentation:
        if not isinstance(segment, list) or len(segment) < 6 or len(segment) % 2 != 0:
            continue
        points = []
        for idx in range(0, len(segment), 2):
            try:
                points.append((float(segment[idx]), float(segment[idx + 1])))
            except (TypeError, ValueError):
                points = []
                break
        if points:
            polygons.append(points)
    return polygons


def svg_points(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def rel_href(target: Path, from_dir: Path) -> str:
    rel = os.path.relpath(target.resolve(), from_dir.resolve())
    return Path(rel).as_posix()


def draw_svg(
    image_info: dict[str, Any],
    image_path: Path,
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    out_path: Path,
    draw_labels: bool = True,
) -> None:
    width = int(image_info.get("width") or 512)
    height = int(image_info.get("height") or 512)
    href = rel_href(image_path, out_path.parent)

    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
    )
    lines.append("<defs>")
    lines.append(
        "<style>"
        ".bbox{fill:none;stroke:#00d5ff;stroke-width:1.4;vector-effect:non-scaling-stroke}"
        ".poly{fill:#ff375f;fill-opacity:.18;stroke:#ff375f;stroke-width:1.2;vector-effect:non-scaling-stroke}"
        ".label-bg{fill:#111827;fill-opacity:.82}"
        ".label{fill:white;font-family:Arial,sans-serif;font-size:9px}"
        ".legend-bg{fill:#111827;fill-opacity:.78}"
        ".legend{fill:white;font-family:Arial,sans-serif;font-size:12px}"
        "</style>"
    )
    lines.append("</defs>")
    lines.append(f'<image href="{xml_attr(href)}" xlink:href="{xml_attr(href)}" x="0" y="0" width="{width}" height="{height}" preserveAspectRatio="none"/>')
    legend = f"{image_info.get('file_name')} | image_id={image_info.get('id')} | instances={len(annotations)}"
    lines.append(f'<rect class="legend-bg" x="6" y="6" width="{min(width - 12, 390)}" height="20" rx="3"/>')
    lines.append(f'<text class="legend" x="12" y="20">{xml_attr(legend)}</text>')

    lines.append('<g id="segmentations">')
    for ann in annotations:
        category_id = ann.get("category_id")
        category = categories.get(category_id, str(category_id))
        title = f"ann_id={ann.get('id')} category={category} category_id={category_id}"
        for polygon in segmentation_polygons(ann.get("segmentation")):
            lines.append(f'<polygon class="poly" points="{svg_points(polygon)}"><title>{xml_attr(title)}</title></polygon>')
    lines.append("</g>")

    lines.append('<g id="bboxes">')
    for ann in annotations:
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        category_id = ann.get("category_id")
        category = categories.get(category_id, str(category_id))
        title = f"ann_id={ann.get('id')} category={category} category_id={category_id} bbox={bbox}"
        lines.append(f'<rect class="bbox" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"><title>{xml_attr(title)}</title></rect>')
        if draw_labels:
            label = f"{category_id}:{category}"
            label_width = max(34, min(110, 6 * len(label) + 8))
            label_y = max(0.0, y - 11)
            lines.append(f'<rect class="label-bg" x="{x:.2f}" y="{label_y:.2f}" width="{label_width}" height="10" rx="1.5"/>')
            lines.append(f'<text class="label" x="{x + 3:.2f}" y="{label_y + 8:.2f}">{xml_attr(label)}</text>')
    lines.append("</g>")
    lines.append("</svg>")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_index(out_dir: Path, split: str, generated: list[tuple[Path, dict[str, Any], int]]) -> Path:
    index_path = out_dir / f"index_{split}.html"
    rows = []
    for svg_path, image_info, ann_count in generated:
        rel = svg_path.name
        rows.append(
            "<article>"
            f"<h2>{xml_attr(image_info.get('file_name'))}</h2>"
            f"<p>image_id={xml_attr(image_info.get('id'))} | instances={ann_count}</p>"
            f'<a href="{xml_attr(rel)}"><img src="{xml_attr(rel)}" alt="{xml_attr(image_info.get("file_name"))}"/></a>'
            "</article>"
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>COCO annotation overlays - {xml_attr(split)}</title>
  <style>
    body {{ margin: 24px; font-family: Arial, sans-serif; background: #f7f7f8; color: #111827; }}
    header {{ max-width: 1100px; margin: 0 auto 20px; }}
    main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; max-width: 1400px; margin: 0 auto; }}
    article {{ background: white; border: 1px solid #d9dde3; border-radius: 6px; padding: 12px; }}
    h1 {{ font-size: 22px; margin: 0 0 8px; }}
    h2 {{ font-size: 15px; margin: 0 0 4px; }}
    p {{ margin: 0 0 10px; font-size: 13px; color: #4b5563; }}
    img {{ width: 100%; height: auto; display: block; background: #111827; }}
  </style>
</head>
<body>
  <header>
    <h1>COCO annotation overlays - {xml_attr(split)}</h1>
    <p>Red polygons are COCO segmentations. Cyan rectangles are bboxes. The original dataset images are referenced, not copied.</p>
  </header>
  <main>
    {''.join(rows)}
  </main>
</body>
</html>
"""
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path


def select_images(
    images: list[dict[str, Any]],
    annotations_by_image: dict[int, list[dict[str, Any]]],
    image_paths: dict[str, Path],
    num_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    candidates = []
    missing_paths = 0
    without_annotations = 0
    for image_info in images:
        if not isinstance(image_info, dict):
            continue
        file_name = image_info.get("file_name")
        image_id = image_info.get("id")
        if not isinstance(file_name, str) or not isinstance(image_id, int):
            continue
        if Path(file_name).name not in image_paths:
            missing_paths += 1
            continue
        if not annotations_by_image.get(image_id):
            without_annotations += 1
            continue
        candidates.append(image_info)

    if missing_paths:
        log(f"Warning: {missing_paths} COCO images were not found on disk.")
    if without_annotations:
        log(f"Warning: {without_annotations} COCO images had no annotations and were skipped.")
    if not candidates:
        raise RuntimeError("No visualizable images found.")

    rng = random.Random(seed)
    if num_samples >= len(candidates):
        return candidates
    return rng.sample(candidates, num_samples)


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize Spinal-AI2024 COCO bboxes and segmentation polygons.")
    parser.add_argument("--split", choices=["train", "test"], default="train", help="Annotation split to visualize.")
    parser.add_argument("--num_samples", type=int, default=20, help="Number of random images to visualize.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="Raw data root.")
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"), help="Processed data root.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for SVG overlays.")
    parser.add_argument("--no-labels", action="store_true", help="Do not draw visible category labels on each bbox.")
    args = parser.parse_args()

    dataset_root = find_dataset_root(args.raw_root)
    json_path = find_coco_json(args.processed_root, args.split)
    coco = load_coco(json_path)
    annotations_by_image = group_annotations_by_image(coco)
    categories = category_map(coco)
    image_paths = build_image_index(dataset_root)
    selected = select_images(
        coco.get("images", []),
        annotations_by_image,
        image_paths,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[Path, dict[str, Any], int]] = []
    for image_info in selected:
        file_name = Path(str(image_info["file_name"])).name
        image_id = int(image_info["id"])
        anns = annotations_by_image.get(image_id, [])
        out_name = f"{args.split}_{Path(file_name).stem}_id{image_id}.svg"
        out_path = args.out_dir / out_name
        draw_svg(
            image_info=image_info,
            image_path=image_paths[file_name],
            annotations=anns,
            categories=categories,
            out_path=out_path,
            draw_labels=not args.no_labels,
        )
        generated.append((out_path, image_info, len(anns)))

    index_path = write_index(args.out_dir, args.split, generated)
    log("COCO annotation visualization complete.")
    log(f"  Dataset root: {dataset_root}")
    log(f"  COCO JSON: {json_path}")
    log(f"  Categories: {categories}")
    log(f"  Images in JSON: {len(coco.get('images', []))}")
    log(f"  Annotations in JSON: {len(coco.get('annotations', []))}")
    log(f"  SVG overlays written: {len(generated)}")
    log(f"  Output directory: {args.out_dir}")
    log(f"  Gallery: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

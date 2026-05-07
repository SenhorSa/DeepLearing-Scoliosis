#!/usr/bin/env python
"""Visualize samples from the prepared Torchvision instance dataset.

This script uses SVG overlays so it can run without Pillow, OpenCV, Matplotlib,
PyTorch or Torchvision. If PyTorch/Torchvision are installed, it also performs a
small Dataset shape check.
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg"}


def log(message: str) -> None:
    print(message, flush=True)


def xml_attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def find_dataset_root(raw_root: Path) -> Path:
    candidates = [raw_root] + [path for path in raw_root.rglob("*") if path.is_dir()]
    scored: list[tuple[int, Path]] = []
    for path in candidates:
        children = list(path.iterdir()) if path.exists() else []
        names = {child.name.lower() for child in children}
        score = 0
        if "cobb_spinal-ai2024-train_gt.txt" in names:
            score += 10
        if "cobb_spinal-ai2024-test_gt.txt" in names:
            score += 10
        score += sum(1 for child in children if child.is_dir() and child.name.lower().startswith("spinal-ai2024-subset"))
        scored.append((score, path))
    best_score, best_path = max(scored, key=lambda item: item[0])
    if best_score <= 0:
        raise FileNotFoundError(f"Could not identify Spinal-AI2024 under {raw_root}")
    return best_path


def build_image_index(dataset_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in dataset_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index.setdefault(path.name, path)
    return index


def load_coco(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not all(key in data for key in ["images", "annotations", "categories"]):
        raise ValueError(f"JSON does not look like COCO: {path}")
    return data


def group_annotations(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        if isinstance(ann, dict) and isinstance(ann.get("image_id"), int):
            grouped.setdefault(ann["image_id"], []).append(ann)
    return grouped


def category_map(coco: dict[str, Any]) -> dict[int, str]:
    output = {}
    for category in coco.get("categories", []):
        if isinstance(category, dict) and isinstance(category.get("id"), int):
            output[category["id"]] = str(category.get("name", category["id"]))
    return output


def polygon_points(segmentation: Any) -> str | None:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    polygon = segmentation[0]
    if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2 != 0:
        return None
    try:
        points = [(float(polygon[idx]), float(polygon[idx + 1])) for idx in range(0, len(polygon), 2)]
    except (TypeError, ValueError):
        return None
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def rel_href(target: Path, from_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), from_dir.resolve())).as_posix()


def draw_svg(
    image_info: dict[str, Any],
    image_path: Path,
    annotations: list[dict[str, Any]],
    categories: dict[int, str],
    out_path: Path,
) -> None:
    width = int(image_info.get("width") or 512)
    height = int(image_info.get("height") or 512)
    href = rel_href(image_path, out_path.parent)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<defs>",
        "<style>"
        ".poly{fill:#ff375f;fill-opacity:.18;stroke:#ff375f;stroke-width:1.2;vector-effect:non-scaling-stroke}"
        ".bbox{fill:none;stroke:#00d5ff;stroke-width:1.2;vector-effect:non-scaling-stroke}"
        ".label-bg{fill:#111827;fill-opacity:.82}"
        ".label{fill:white;font-family:Arial,sans-serif;font-size:10px}"
        "</style>",
        "</defs>",
        f'<image href="{xml_attr(href)}" x="0" y="0" width="{width}" height="{height}" preserveAspectRatio="none"/>',
        f'<rect class="label-bg" x="6" y="6" width="360" height="20" rx="3"/>',
        f'<text class="label" x="12" y="20">{xml_attr(image_info.get("file_name"))} | id={xml_attr(image_info.get("id"))} | instances={len(annotations)}</text>',
    ]

    for ann in annotations:
        points = polygon_points(ann.get("segmentation"))
        if points:
            lines.append(
                f'<polygon class="poly" points="{points}"><title>ann_id={xml_attr(ann.get("id"))}</title></polygon>'
            )
    for ann in annotations:
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        category_id = int(ann.get("category_id", 1))
        category = categories.get(category_id, str(category_id))
        lines.append(
            f'<rect class="bbox" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}">'
            f"<title>{xml_attr(category_id)}:{xml_attr(category)}</title></rect>"
        )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_gallery(out_dir: Path, split: str, generated: list[tuple[Path, dict[str, Any], int]]) -> Path:
    cards = []
    for svg, image_info, count in generated:
        cards.append(
            "<article>"
            f"<h2>{xml_attr(image_info.get('file_name'))}</h2>"
            f"<p>image_id={xml_attr(image_info.get('id'))} | instances={count}</p>"
            f'<a href="{xml_attr(svg.name)}"><img src="{xml_attr(svg.name)}" alt="{xml_attr(image_info.get("file_name"))}"></a>'
            "</article>"
        )
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Torchvision dataset sample - {xml_attr(split)}</title>
  <style>
    body {{ margin: 24px; font-family: Arial, sans-serif; background: #f7f7f8; color: #111827; }}
    main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
    article {{ background: white; border: 1px solid #d9dde3; border-radius: 6px; padding: 12px; }}
    h1 {{ font-size: 22px; }}
    h2 {{ font-size: 15px; margin: 0 0 4px; }}
    p {{ margin: 0 0 10px; color: #4b5563; font-size: 13px; }}
    img {{ width: 100%; height: auto; display: block; background: #111827; }}
  </style>
</head>
<body>
  <h1>Torchvision dataset sample - {xml_attr(split)}</h1>
  <p>Red polygons are masks generated from COCO segmentations. Cyan boxes are Torchvision target boxes.</p>
  <main>{''.join(cards)}</main>
</body>
</html>
"""
    path = out_dir / f"index_{split}.html"
    path.write_text(html_doc, encoding="utf-8")
    return path


def maybe_check_torch_dataset(annotation_file: Path, image_root: Path) -> None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
        log("PyTorch/Torchvision are not installed; skipped tensor shape check.")
        return

    src_data = Path(__file__).resolve().parent
    if str(src_data) not in sys.path:
        sys.path.insert(0, str(src_data))
    from spinal_coco_dataset import SpinalCocoInstanceDataset

    dataset = SpinalCocoInstanceDataset(annotation_file=annotation_file, image_root=image_root)
    image, target = dataset[0]
    log("Torch Dataset shape check:")
    log(f"  image tensor: {tuple(image.shape)}")
    log(f"  boxes: {tuple(target['boxes'].shape)}")
    log(f"  labels: {tuple(target['labels'].shape)}")
    log(f"  masks: {tuple(target['masks'].shape)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize prepared Torchvision dataset samples.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train", help="Split to visualize.")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of samples to visualize.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="Raw dataset root.")
    parser.add_argument("--annotation-root", type=Path, default=Path("data/processed/coco/annotations"), help="Prepared COCO annotations root.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/figures/torch_dataset_samples"), help="Output figure directory.")
    parser.add_argument("--check-dataset", action="store_true", help="Instantiate SpinalCocoInstanceDataset if torch/torchvision are installed.")
    args = parser.parse_args()

    annotation_file = args.annotation_root / f"{args.split}_segmentation.json"
    dataset_root = find_dataset_root(args.raw_root)
    image_index = build_image_index(dataset_root)
    coco = load_coco(annotation_file)
    grouped = group_annotations(coco)
    categories = category_map(coco)
    candidates = [
        image
        for image in coco.get("images", [])
        if isinstance(image, dict)
        and isinstance(image.get("id"), int)
        and Path(str(image.get("file_name"))).name in image_index
        and grouped.get(image["id"])
    ]
    if not candidates:
        raise RuntimeError(f"No visualizable samples found in {annotation_file}")
    rng = random.Random(args.seed)
    selected = rng.sample(candidates, min(args.num_samples, len(candidates)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for image in selected:
        file_name = Path(str(image["file_name"])).name
        anns = grouped.get(int(image["id"]), [])
        out_path = args.out_dir / f"{args.split}_{Path(file_name).stem}_id{image['id']}.svg"
        draw_svg(image, image_index[file_name], anns, categories, out_path)
        generated.append((out_path, image, len(anns)))
    gallery = write_gallery(args.out_dir, args.split, generated)

    log(f"Generated {len(generated)} SVG dataset samples in {args.out_dir}")
    log(f"Gallery: {gallery}")
    if args.check_dataset:
        maybe_check_torch_dataset(annotation_file, dataset_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

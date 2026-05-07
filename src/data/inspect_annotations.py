#!/usr/bin/env python
"""Inspect Spinal-AI2024 annotation files and Cobb angle ground truth.

This script intentionally does not train models and does not load image pixels.
It only inspects annotation metadata, validates paths, and writes a Markdown
diagnostic report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ANNOTATION_EXTENSIONS = {".json", ".txt", ".csv", ".xml", ".yaml", ".yml"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
EXPECTED_ANNOTATION_FIELDS = [
    "bbox",
    "segmentation",
    "keypoints",
    "num_keypoints",
    "category_id",
    "area",
    "iscrowd",
    "image_id",
]


@dataclass
class CobbSummary:
    path: Path
    rows: list[tuple[str, float, float, float]]
    invalid_rows: list[tuple[int, str, str]]

    @property
    def file_names(self) -> set[str]:
        return {row[0] for row in self.rows}


def log(message: str) -> None:
    print(message, flush=True)


def as_posix(path: Path) -> str:
    return path.as_posix()


def safe_percent(part: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round((part / total) * 100.0, 2)


def is_filled(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, bytes, list, tuple, dict, set)):
        return len(value) > 0
    if isinstance(value, float) and math.isnan(value):
        return False
    return True


def compact(value: Any, max_chars: int = 300) -> str:
    try:
        text = json.dumps(value, ensure_ascii=True, sort_keys=True)
    except TypeError:
        text = repr(value)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def find_case_insensitive_file(root: Path, exact_name: str) -> list[Path]:
    target = exact_name.lower()
    return [path for path in root.rglob("*") if path.is_file() and path.name.lower() == target]


def score_dataset_dir(path: Path) -> int:
    children = list(path.iterdir()) if path.exists() else []
    names = {child.name.lower() for child in children}
    score = 0
    if "cobb_spinal-ai2024-train_gt.txt" in names:
        score += 4
    if "cobb_spinal-ai2024-test_gt.txt" in names:
        score += 4
    if any(child.is_file() and child.suffix.lower() == ".zip" and "annotation" in child.name.lower() for child in children):
        score += 3
    if any(child.is_dir() and any(grand.suffix.lower() in IMAGE_EXTENSIONS for grand in child.glob("*")) for child in children):
        score += 2
    return score


def find_dataset_root(root: Path) -> Path:
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    train_gt = find_case_insensitive_file(root, "Cobb_spinal-AI2024-train_gt.txt")
    test_gt = find_case_insensitive_file(root, "Cobb_spinal-AI2024-test_gt.txt")
    shared_parents = {path.parent for path in train_gt} & {path.parent for path in test_gt}
    if shared_parents:
        return max(shared_parents, key=score_dataset_dir)

    candidates = [root] + [path for path in root.rglob("*") if path.is_dir()]
    scored = [(score_dataset_dir(path), path) for path in candidates]
    best_score, best_path = max(scored, key=lambda item: item[0])
    if best_score <= 0:
        raise FileNotFoundError(f"Could not identify a Spinal-AI2024 dataset under {root}")
    return best_path


def find_required_files(dataset_dir: Path) -> dict[str, Path | list[Path]]:
    files = list(dataset_dir.iterdir())
    lower_map = defaultdict(list)
    for path in files:
        lower_map[path.name.lower()].append(path)

    train_gt = lower_map.get("cobb_spinal-ai2024-train_gt.txt", [])
    test_gt = lower_map.get("cobb_spinal-ai2024-test_gt.txt", [])
    if not train_gt or not test_gt:
        raise FileNotFoundError("Could not find both Cobb ground-truth txt files in dataset root.")

    zips = [path for path in files if path.is_file() and path.suffix.lower() == ".zip" and "annotation" in path.name.lower()]
    train_zips = [path for path in zips if "train" in path.name.lower()]
    test_zips = [path for path in zips if "test" in path.name.lower()]
    if not train_zips or not test_zips:
        raise FileNotFoundError("Could not find both train and test annotation zip files.")

    image_dirs = []
    for path in dataset_dir.iterdir():
        if not path.is_dir():
            continue
        image_count = sum(1 for child in path.iterdir() if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS)
        if image_count:
            image_dirs.append(path)

    if not image_dirs:
        raise FileNotFoundError("Could not find image folders under dataset root.")

    return {
        "train_gt": train_gt[0],
        "test_gt": test_gt[0],
        "train_zip": max(train_zips, key=lambda path: path.stat().st_size),
        "test_zip": max(test_zips, key=lambda path: path.stat().st_size),
        "image_dirs": sorted(image_dirs, key=lambda path: path.name),
    }


def image_dir_counts(image_dirs: list[Path]) -> dict[str, int]:
    counts = {}
    for directory in image_dirs:
        counts[as_posix(directory)] = sum(
            1 for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def collect_image_names(image_dirs: list[Path]) -> dict[str, Path]:
    names: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = defaultdict(list)
    for directory in image_dirs:
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            key = path.name
            if key in names:
                duplicates[key].append(path)
            else:
                names[key] = path
    if duplicates:
        log(f"Warning: found duplicated image basenames: {len(duplicates)}")
    return names


def zip_entries(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        return [info.filename for info in zf.infolist() if not info.is_dir()]


def safe_extract_zip(zip_path: Path, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        missing = []
        for info in infos:
            target = destination / info.filename
            try:
                target.resolve().relative_to(destination.resolve())
            except ValueError as exc:
                raise RuntimeError(f"Unsafe zip entry path: {info.filename}") from exc
            if not target.exists():
                missing.append(info)

        if not missing and infos:
            log(f"Skip extraction, files already present: {destination}")
        else:
            log(f"Extracting {zip_path} -> {destination}")
            for info in infos:
                target = destination / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    dst.write(src.read())

        for info in infos:
            extracted.append(destination / info.filename)
    return extracted


def annotation_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in ANNOTATION_EXTENSIONS],
        key=lambda path: as_posix(path),
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def field_summary(annotations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    total = len(annotations)
    keys = sorted(set(EXPECTED_ANNOTATION_FIELDS) | {key for ann in annotations for key in ann.keys()})
    output: dict[str, dict[str, Any]] = {}
    for key in keys:
        present = 0
        filled = 0
        examples = []
        empty_examples = []
        for ann in annotations:
            if key not in ann:
                continue
            present += 1
            value = ann.get(key)
            if is_filled(value):
                filled += 1
                if len(examples) < 3:
                    examples.append(value)
            elif len(empty_examples) < 3:
                empty_examples.append(value)
        output[key] = {
            "present_count": present,
            "present_percent": safe_percent(present, total),
            "filled_count": filled,
            "filled_percent": safe_percent(filled, total),
            "examples": examples,
            "empty_examples": empty_examples,
        }
    return output


def segmentation_diagnosis(annotations: list[dict[str, Any]]) -> dict[str, Any]:
    values = [ann.get("segmentation") for ann in annotations if is_filled(ann.get("segmentation"))]
    if not values:
        return {
            "has_segmentation": False,
            "type": "none",
            "encoding": "none",
            "polygon_parts_top": {},
            "polygon_coord_counts_top": {},
        }

    first = values[0]
    part_counts: Counter[int] = Counter()
    coord_counts: Counter[int] = Counter()
    for value in values:
        if isinstance(value, list):
            part_counts[len(value)] += 1
            for polygon in value:
                if isinstance(polygon, list):
                    coord_counts[len(polygon)] += 1

    if isinstance(first, dict):
        encoding = "rle"
    elif isinstance(first, list):
        encoding = "polygon/list"
    else:
        encoding = type(first).__name__

    return {
        "has_segmentation": True,
        "type": "instance segmentation (COCO per-annotation masks/polygons)",
        "encoding": encoding,
        "filled_count": len(values),
        "polygon_parts_top": dict(part_counts.most_common(5)),
        "polygon_coord_counts_top": dict(coord_counts.most_common(5)),
    }


def inspect_coco_json(path: Path) -> dict[str, Any]:
    data = load_json(path)
    is_dict = isinstance(data, dict)
    keys = list(data.keys()) if is_dict else []
    images = data.get("images", []) if is_dict else []
    annotations = data.get("annotations", []) if is_dict else []
    categories = data.get("categories", []) if is_dict else []
    images = images if isinstance(images, list) else []
    annotations = annotations if isinstance(annotations, list) else []
    categories = categories if isinstance(categories, list) else []

    coco_like = is_dict and all(key in data and isinstance(data[key], list) for key in ["images", "annotations", "categories"])
    annotation_dicts = [ann for ann in annotations if isinstance(ann, dict)]
    image_dicts = [img for img in images if isinstance(img, dict)]
    category_dicts = [cat for cat in categories if isinstance(cat, dict)]
    fields = field_summary(annotation_dicts)
    seg_diag = segmentation_diagnosis(annotation_dicts)

    return {
        "path": path,
        "top_keys": keys,
        "is_coco_like": coco_like,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_categories": len(categories),
        "image_example": image_dicts[0] if image_dicts else None,
        "annotation_example": annotation_dicts[0] if annotation_dicts else None,
        "category_example": category_dicts[0] if category_dicts else None,
        "field_summary": fields,
        "segmentation_diagnosis": seg_diag,
        "image_file_names": {str(img.get("file_name")) for img in image_dicts if img.get("file_name")},
        "category_names": [cat.get("name") for cat in category_dicts if cat.get("name") is not None],
    }


def parse_cobb_file(path: Path) -> CobbSummary:
    rows: list[tuple[str, float, float, float]] = []
    invalid: list[tuple[int, str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for line_no, parts in enumerate(reader, start=1):
            if not parts or all(not item.strip() for item in parts):
                continue
            raw = ",".join(parts)
            if len(parts) != 4:
                invalid.append((line_no, raw, "expected 4 columns"))
                continue
            name = parts[0].strip()
            try:
                angles = tuple(float(part.strip()) for part in parts[1:])
            except ValueError:
                invalid.append((line_no, raw, "angle parse error"))
                continue
            rows.append((name, angles[0], angles[1], angles[2]))
    return CobbSummary(path=path, rows=rows, invalid_rows=invalid)


def validate_cobb_against_images(summary: CobbSummary, image_names: set[str]) -> dict[str, Any]:
    missing = sorted(name for name in summary.file_names if name not in image_names)
    return {
        "rows": len(summary.rows),
        "invalid_rows": len(summary.invalid_rows),
        "unique_file_names": len(summary.file_names),
        "missing_in_images": len(missing),
        "missing_examples": missing[:10],
        "sample_rows": summary.rows[:5],
    }


def validate_json_names_against_cobb(json_summary: dict[str, Any], train_cobb: CobbSummary, test_cobb: CobbSummary) -> dict[str, Any]:
    json_names = set(json_summary["image_file_names"])
    json_basenames = {Path(name).name for name in json_names}
    train_names = train_cobb.file_names
    test_names = test_cobb.file_names
    return {
        "json_images": len(json_names),
        "json_basenames": len(json_basenames),
        "overlap_train": len(json_basenames & train_names),
        "overlap_test": len(json_basenames & test_names),
        "missing_from_cobb": len(json_basenames - train_names - test_names),
        "missing_from_cobb_examples": sorted(json_basenames - train_names - test_names)[:10],
    }


def decide_method(json_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    total_annotations = sum(summary["num_annotations"] for summary in json_summaries)

    def filled(field: str) -> int:
        return sum(summary["field_summary"].get(field, {}).get("filled_count", 0) for summary in json_summaries)

    has_keypoints = filled("keypoints") > 0
    has_segmentation = filled("segmentation") > 0
    has_bbox = filled("bbox") > 0
    has_coco = any(summary["is_coco_like"] for summary in json_summaries)
    category_names = sorted(
        {
            str(name)
            for summary in json_summaries
            for name in summary.get("category_names", [])
            if name is not None
        }
    )
    coord_counts: Counter[int] = Counter()
    for summary in json_summaries:
        seg = summary.get("segmentation_diagnosis", {})
        for count, occurrences in seg.get("polygon_coord_counts_top", {}).items():
            coord_counts[int(count)] += int(occurrences)
    polygon_note = ""
    if coord_counts:
        polygon_note = f" A distribuicao dos tamanhos dos poligonos e {dict(coord_counts.most_common(5))}."

    if has_keypoints:
        option = "Opcao 2"
        recommendation = "Usar keypoint detection e calcular geometricamente os angulos de Cobb."
        rationale = (
            "Os JSONs contem keypoints preenchidos; estes pontos podem definir placas vertebrais, "
            "eixos ou landmarks anatomicos para estimar linhas vertebrais e calcular o Cobb por geometria."
        )
    elif has_segmentation:
        option = "Opcao 3"
        recommendation = "Usar instance segmentation/polygon detection e pos-processamento geometrico como metodo principal."
        rationale = (
            "Os JSONs contem segmentation preenchida em formato COCO por anotacao, alem de bboxes. "
            "As segmentations sao poligonos por instancia, nao uma mascara semantica unica. "
            "Se estes poligonos correspondem aos contornos/placas vertebrais, eles permitem estimar orientacoes "
            f"vertebrais e calcular Cobb geometricamente.{polygon_note}"
        )
    elif has_bbox:
        option = "Opcao 4"
        recommendation = "Usar object detection como etapa auxiliar, combinado com regressao ou geometria."
        rationale = (
            "Os JSONs contem bounding boxes, mas nao ha keypoints nem segmentation preenchidos. Bboxes ajudam "
            "a localizar vertebras, mas isoladamente sao fracas para estimar com precisao as inclinacoes usadas "
            "no angulo de Cobb."
        )
    elif has_coco:
        option = "Opcao 1"
        recommendation = "Usar regressao direta dos 3 angulos de Cobb como metodo principal."
        rationale = (
            "Os JSONs parecem COCO, mas nao contem campos geometricos preenchidos que suportem calculo direto "
            "de Cobb. Os ficheiros Cobb txt fornecem os alvos supervisionados."
        )
    else:
        option = "Opcao 1"
        recommendation = "Usar regressao direta dos 3 angulos de Cobb como metodo principal."
        rationale = (
            "Nao foram encontrados JSONs COCO uteis com bboxes, segmentation ou keypoints preenchidos. "
            "Restam os angulos Cobb dos ficheiros txt como alvo principal."
        )

    hybrid_note = ""
    if has_bbox and (has_segmentation or has_keypoints):
        hybrid_note = "Uma abordagem hibrida tambem e viavel: localizar vertebras com bboxes e refinar com geometria."
    elif has_bbox and not (has_segmentation or has_keypoints):
        hybrid_note = "Pode haver abordagem hibrida futura: detector para crop/localizacao + regressao dos 3 angulos."

    return {
        "option": option,
        "recommendation": recommendation,
        "rationale": rationale,
        "hybrid_note": hybrid_note,
        "has_keypoints": has_keypoints,
        "has_segmentation": has_segmentation,
        "has_bbox": has_bbox,
        "total_annotations": total_annotations,
        "filled_counts": {
            "bbox": filled("bbox"),
            "segmentation": filled("segmentation"),
            "keypoints": filled("keypoints"),
            "num_keypoints": filled("num_keypoints"),
        },
        "category_names": category_names,
        "category_note": (
            "As categorias no JSON aparecem como 'text'. Isto sugere que a classe COCO foi reaproveitada; "
            "a semantica anatomica deve ser validada visualmente antes de treinar, mesmo havendo poligonos uteis."
            if category_names == ["text"]
            else ""
        ),
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    output = ["| " + " | ".join(headers) + " |"]
    output.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        escaped = [str(cell).replace("\n", "<br>") for cell in row]
        output.append("| " + " | ".join(escaped) + " |")
    return "\n".join(output)


def render_report(
    dataset_dir: Path,
    required: dict[str, Path | list[Path]],
    extracted: dict[str, list[Path]],
    ann_files: list[Path],
    json_summaries: list[dict[str, Any]],
    image_counts: dict[str, int],
    cobb_validations: dict[str, dict[str, Any]],
    json_name_validations: dict[str, dict[str, Any]],
    decision: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# Spinal-AI2024 annotation inspection")
    lines.append("")
    lines.append("Generated by `src/data/inspect_annotations.py`.")
    lines.append("")
    lines.append("## Dataset structure found")
    lines.append("")
    lines.append(f"- Dataset root: `{as_posix(dataset_dir)}`")
    lines.append(f"- Train annotation zip: `{as_posix(required['train_zip'])}`")
    lines.append(f"- Test annotation zip: `{as_posix(required['test_zip'])}`")
    lines.append(f"- Train Cobb txt: `{as_posix(required['train_gt'])}`")
    lines.append(f"- Test Cobb txt: `{as_posix(required['test_gt'])}`")
    lines.append("")
    lines.append("### Image folders")
    lines.append("")
    image_rows = [[path, str(count)] for path, count in image_counts.items()]
    lines.append(markdown_table(["folder", "image_count"], image_rows))
    lines.append("")
    lines.append("## Extracted annotation files")
    lines.append("")
    for split, files in extracted.items():
        lines.append(f"### {split}")
        lines.append("")
        for path in files:
            lines.append(f"- `{as_posix(path)}`")
        lines.append("")
    lines.append("### Annotation formats identified")
    lines.append("")
    ext_counts = Counter(path.suffix.lower() or "<no_ext>" for path in ann_files)
    if ext_counts:
        lines.append(markdown_table(["extension", "count"], [[ext, str(count)] for ext, count in sorted(ext_counts.items())]))
    else:
        lines.append("No annotation files found after extraction.")
    lines.append("")
    lines.append("## COCO JSON inspection")
    lines.append("")
    if not json_summaries:
        lines.append("No JSON annotation files were found.")
    for summary in json_summaries:
        lines.append(f"### `{as_posix(summary['path'])}`")
        lines.append("")
        lines.append(f"- Top-level keys: `{', '.join(summary['top_keys'])}`")
        lines.append(f"- COCO-like: `{summary['is_coco_like']}`")
        lines.append(f"- Images: `{summary['num_images']}`")
        lines.append(f"- Annotations: `{summary['num_annotations']}`")
        lines.append(f"- Categories: `{summary['num_categories']}`")
        lines.append(f"- Category names: `{compact(summary['category_names'], 500)}`")
        lines.append("")
        lines.append("Example `images` entry:")
        lines.append("")
        lines.append("```json")
        lines.append(compact(summary["image_example"], 1200))
        lines.append("```")
        lines.append("")
        lines.append("Example `annotations` entry:")
        lines.append("")
        lines.append("```json")
        lines.append(compact(summary["annotation_example"], 1200))
        lines.append("```")
        lines.append("")
        lines.append("Example `categories` entry:")
        lines.append("")
        lines.append("```json")
        lines.append(compact(summary["category_example"], 1200))
        lines.append("```")
        lines.append("")
        lines.append("#### Annotation field coverage")
        lines.append("")
        field_rows = []
        for field, stats in summary["field_summary"].items():
            field_rows.append(
                [
                    field,
                    f"{stats['present_count']} / {summary['num_annotations']} ({stats['present_percent']}%)",
                    f"{stats['filled_count']} / {summary['num_annotations']} ({stats['filled_percent']}%)",
                    compact(stats["examples"], 500),
                    compact(stats["empty_examples"], 200),
                ]
            )
        lines.append(markdown_table(["field", "present", "filled", "examples", "empty_examples"], field_rows))
        lines.append("")
        seg = summary["segmentation_diagnosis"]
        lines.append("#### Segmentation diagnosis")
        lines.append("")
        lines.append(f"- Has segmentation: `{seg.get('has_segmentation')}`")
        lines.append(f"- Type: `{seg.get('type')}`")
        lines.append(f"- Encoding: `{seg.get('encoding')}`")
        lines.append(f"- Polygon parts top counts: `{compact(seg.get('polygon_parts_top'), 300)}`")
        lines.append(f"- Polygon coordinate-count top counts: `{compact(seg.get('polygon_coord_counts_top'), 300)}`")
        lines.append("")
    lines.append("## Cobb txt validation")
    lines.append("")
    for split, validation in cobb_validations.items():
        lines.append(f"### {split}")
        lines.append("")
        lines.append(f"- Rows parsed: `{validation['rows']}`")
        lines.append(f"- Invalid rows: `{validation['invalid_rows']}`")
        lines.append(f"- Unique image names: `{validation['unique_file_names']}`")
        lines.append(f"- Missing image files: `{validation['missing_in_images']}`")
        lines.append(f"- Missing examples: `{compact(validation['missing_examples'], 300)}`")
        lines.append("- Sample rows:")
        for row in validation["sample_rows"]:
            lines.append(f"  - `{row[0]}`, `{row[1]}`, `{row[2]}`, `{row[3]}`")
        lines.append("")
    lines.append("## JSON image names vs Cobb txt")
    lines.append("")
    if json_name_validations:
        rows = []
        for path, validation in json_name_validations.items():
            rows.append(
                [
                    path,
                    str(validation["json_images"]),
                    str(validation["json_basenames"]),
                    str(validation["overlap_train"]),
                    str(validation["overlap_test"]),
                    str(validation["missing_from_cobb"]),
                    compact(validation["missing_from_cobb_examples"], 250),
                ]
            )
        lines.append(
            markdown_table(
                [
                    "json",
                    "json_images",
                    "json_basenames",
                    "overlap_train",
                    "overlap_test",
                    "missing_from_cobb",
                    "missing_examples",
                ],
                rows,
            )
        )
    else:
        lines.append("No JSON names available for validation.")
    lines.append("")
    lines.append("## Technical diagnosis")
    lines.append("")
    lines.append(f"- Keypoints found: `{decision['has_keypoints']}`")
    lines.append(f"- Segmentation found: `{decision['has_segmentation']}`")
    lines.append(f"- Bounding boxes found: `{decision['has_bbox']}`")
    lines.append(f"- Filled counts: `{compact(decision['filled_counts'], 500)}`")
    lines.append(f"- Category names: `{compact(decision['category_names'], 300)}`")
    if decision["category_note"]:
        lines.append(f"- Category note: {decision['category_note']}")
    lines.append("")
    lines.append("### Method implications")
    lines.append("")
    lines.append("- If only Cobb angles are available in txt files, direct regression of `[cobb_1, cobb_2, cobb_3]` is viable with ResNet18, ResNet50, EfficientNet, DenseNet, or ViT.")
    lines.append("- If keypoints are present, HRNet, heatmap U-Net, Keypoint R-CNN, or YOLO Pose can estimate landmarks and Cobb can be computed geometrically.")
    lines.append("- If segmentation is present, U-Net, DeepLabV3+, Mask R-CNN, or YOLO segmentation can segment vertebrae/regions and support geometric post-processing.")
    lines.append("- If only bboxes are present, YOLOv5/YOLOv8 or Faster R-CNN can localize vertebrae, but bboxes alone are usually not enough for precise Cobb angle estimation.")
    lines.append("")
    lines.append("## Final recommendation")
    lines.append("")
    lines.append(f"- Selected option: **{decision['option']}**")
    lines.append(f"- Recommendation: **{decision['recommendation']}**")
    lines.append(f"- Rationale: {decision['rationale']}")
    if decision["category_note"]:
        lines.append(f"- Caution: {decision['category_note']}")
    if decision["hybrid_note"]:
        lines.append(f"- Hybrid note: {decision['hybrid_note']}")
    lines.append("")
    return "\n".join(lines)


def print_json_summary(summary: dict[str, Any]) -> None:
    log("")
    log(f"JSON: {summary['path']}")
    log(f"  COCO-like: {summary['is_coco_like']}")
    log(f"  Top keys: {summary['top_keys']}")
    log(f"  Images: {summary['num_images']}")
    log(f"  Annotations: {summary['num_annotations']}")
    log(f"  Categories: {summary['num_categories']}")
    log(f"  Image example: {compact(summary['image_example'], 500)}")
    log(f"  Annotation example: {compact(summary['annotation_example'], 500)}")
    log(f"  Category example: {compact(summary['category_example'], 500)}")
    log("  Field coverage:")
    for field in EXPECTED_ANNOTATION_FIELDS:
        stats = summary["field_summary"].get(field, {})
        log(
            "    "
            f"{field}: present {stats.get('present_count', 0)}/{summary['num_annotations']} "
            f"({stats.get('present_percent', 0)}%), filled {stats.get('filled_count', 0)}/{summary['num_annotations']} "
            f"({stats.get('filled_percent', 0)}%), examples={compact(stats.get('examples', []), 200)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Spinal-AI2024 annotations and Cobb angle files.")
    parser.add_argument("--root", default="data/raw", type=Path, help="Raw data root.")
    parser.add_argument("--out", default="data/processed", type=Path, help="Processed output root.")
    parser.add_argument("--report", default=Path("reports/annotation_inspection.md"), type=Path, help="Markdown report path.")
    args = parser.parse_args()

    dataset_dir = find_dataset_root(args.root)
    required = find_required_files(dataset_dir)

    log("Found dataset paths:")
    log(f"  Dataset root: {dataset_dir}")
    log(f"  Train annotation zip: {required['train_zip']}")
    log(f"  Test annotation zip: {required['test_zip']}")
    log(f"  Train Cobb GT: {required['train_gt']}")
    log(f"  Test Cobb GT: {required['test_gt']}")
    log("  Image folders:")
    for directory in required["image_dirs"]:
        log(f"    {directory}")

    train_out = args.out / "annotations_train"
    test_out = args.out / "annotations_test"
    extracted = {
        "train": safe_extract_zip(required["train_zip"], train_out),
        "test": safe_extract_zip(required["test_zip"], test_out),
    }

    log("")
    log("Extracted/listed files:")
    for split, files in extracted.items():
        log(f"  {split}:")
        for path in files:
            log(f"    {path}")

    ann_files = annotation_files(train_out) + annotation_files(test_out)
    log("")
    log("Annotation files identified:")
    for path in ann_files:
        log(f"  {path}")

    json_files = [path for path in ann_files if path.suffix.lower() == ".json"]
    json_summaries = [inspect_coco_json(path) for path in json_files]
    for summary in json_summaries:
        print_json_summary(summary)

    image_dirs = required["image_dirs"]
    image_counts = image_dir_counts(image_dirs)
    image_names_by_path = collect_image_names(image_dirs)
    image_names = set(image_names_by_path)
    train_cobb = parse_cobb_file(required["train_gt"])
    test_cobb = parse_cobb_file(required["test_gt"])
    cobb_validations = {
        "train": validate_cobb_against_images(train_cobb, image_names),
        "test": validate_cobb_against_images(test_cobb, image_names),
    }

    log("")
    log("Cobb txt validation:")
    for split, validation in cobb_validations.items():
        log(
            f"  {split}: rows={validation['rows']}, invalid={validation['invalid_rows']}, "
            f"missing_images={validation['missing_in_images']}, sample={compact(validation['sample_rows'], 300)}"
        )

    json_name_validations = {
        as_posix(summary["path"]): validate_json_names_against_cobb(summary, train_cobb, test_cobb)
        for summary in json_summaries
    }
    log("")
    log("JSON names vs Cobb txt:")
    for path, validation in json_name_validations.items():
        log(
            f"  {path}: json_images={validation['json_images']}, "
            f"overlap_train={validation['overlap_train']}, overlap_test={validation['overlap_test']}, "
            f"missing_from_cobb={validation['missing_from_cobb']}"
        )

    decision = decide_method(json_summaries)
    log("")
    log("Technical decision:")
    log(f"  Keypoints found: {decision['has_keypoints']}")
    log(f"  Segmentation found: {decision['has_segmentation']}")
    log(f"  Bounding boxes found: {decision['has_bbox']}")
    log(f"  Category names: {decision['category_names']}")
    log(f"  Selected option: {decision['option']}")
    log(f"  Recommendation: {decision['recommendation']}")
    log(f"  Rationale: {decision['rationale']}")
    if decision["category_note"]:
        log(f"  Caution: {decision['category_note']}")
    if decision["hybrid_note"]:
        log(f"  Hybrid note: {decision['hybrid_note']}")

    report = render_report(
        dataset_dir=dataset_dir,
        required=required,
        extracted=extracted,
        ann_files=ann_files,
        json_summaries=json_summaries,
        image_counts=image_counts,
        cobb_validations=cobb_validations,
        json_name_validations=json_name_validations,
        decision=decision,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    log("")
    log(f"Report written to: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

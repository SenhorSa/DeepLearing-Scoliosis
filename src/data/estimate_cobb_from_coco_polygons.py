#!/usr/bin/env python
"""Estimate Cobb angles directly from Spinal-AI2024 COCO polygons.

This is a geometry-only diagnostic. It does not train a model and does not load
image pixels. The goal is to verify whether the existing COCO quadrilaterals
carry enough information to recover the three Cobb angles in the ground-truth
txt files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path("outputs/cobb_from_annotations")
DEFAULT_REPORT_PATH = Path("reports/cobb_from_coco_polygons.md")


@dataclass
class VertebraQuad:
    annotation_id: int | None
    center_x: float
    center_y: float
    top_angle: float
    bottom_angle: float
    mean_angle: float
    bbox: list[float] | None


@dataclass
class Prediction:
    angles: list[float]
    control_indices: tuple[int, int, int, int] | None
    control_angles: list[float]
    score: float | None


def log(message: str) -> None:
    print(message, flush=True)


def as_posix(path: Path) -> str:
    return path.as_posix()


def compact_float(value: float | None) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.4f}"


def normalize_line_angle(angle_degrees: float) -> float:
    """Normalize undirected line orientation to [-90, 90) degrees."""
    while angle_degrees < -90.0:
        angle_degrees += 180.0
    while angle_degrees >= 90.0:
        angle_degrees -= 180.0
    return angle_degrees


def line_angle(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return normalize_line_angle(math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])))


def mean_line_angle(angles: list[float]) -> float:
    """Mean of undirected line angles using doubled-angle circular averaging."""
    if not angles:
        return float("nan")
    sin_sum = sum(math.sin(math.radians(2.0 * angle)) for angle in angles)
    cos_sum = sum(math.cos(math.radians(2.0 * angle)) for angle in angles)
    return normalize_line_angle(math.degrees(math.atan2(sin_sum, cos_sum)) / 2.0)


def order_quad_points(points: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Return points as top-left, top-right, bottom-left, bottom-right."""
    if len(points) != 4:
        raise ValueError("Expected exactly four points.")
    by_y = sorted(points, key=lambda point: (point[1], point[0]))
    top = sorted(by_y[:2], key=lambda point: point[0])
    bottom = sorted(by_y[2:], key=lambda point: point[0])
    return top[0], top[1], bottom[0], bottom[1]


def parse_quad(annotation: dict[str, Any]) -> VertebraQuad | None:
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        return None
    polygon = segmentation[0]
    if not isinstance(polygon, list) or len(polygon) != 8:
        return None
    try:
        points = [(float(polygon[idx]), float(polygon[idx + 1])) for idx in range(0, len(polygon), 2)]
        top_left, top_right, bottom_left, bottom_right = order_quad_points(points)
    except (TypeError, ValueError):
        return None

    top = line_angle(top_left, top_right)
    bottom = line_angle(bottom_left, bottom_right)
    mean = mean_line_angle([top, bottom])
    center_x = sum(point[0] for point in points) / 4.0
    center_y = sum(point[1] for point in points) / 4.0
    bbox = annotation.get("bbox")
    return VertebraQuad(
        annotation_id=annotation.get("id") if isinstance(annotation.get("id"), int) else None,
        center_x=center_x,
        center_y=center_y,
        top_angle=top,
        bottom_angle=bottom,
        mean_angle=mean,
        bbox=bbox if isinstance(bbox, list) and len(bbox) == 4 else None,
    )


def find_dataset_root(raw_root: Path) -> Path:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")

    candidates = [raw_root] + [path for path in raw_root.rglob("*") if path.is_dir()]
    scored: list[tuple[int, Path]] = []
    for path in candidates:
        child_names = {child.name.lower() for child in path.iterdir()} if path.exists() else set()
        score = 0
        if "cobb_spinal-ai2024-train_gt.txt" in child_names:
            score += 10
        if "cobb_spinal-ai2024-test_gt.txt" in child_names:
            score += 10
        score += sum(1 for child in path.iterdir() if child.is_file() and child.suffix.lower() == ".zip")
        score += sum(1 for child in path.iterdir() if child.is_dir() and child.name.lower().startswith("spinal-ai2024-subset"))
        scored.append((score, path))

    best_score, best_path = max(scored, key=lambda item: item[0])
    if best_score <= 0:
        raise FileNotFoundError(f"Could not identify Spinal-AI2024 dataset under {raw_root}")
    return best_path


def find_coco_json(processed_root: Path, split: str) -> Path:
    preferred_dir = processed_root / f"annotations_{split}"
    candidates: list[Path] = []
    if preferred_dir.exists():
        candidates.extend(preferred_dir.rglob("*.json"))
    if processed_root.exists():
        candidates.extend(path for path in processed_root.rglob("*.json") if split in path.name.lower())

    candidates = sorted(set(candidates), key=lambda path: (len(path.parts), path.name))
    if not candidates:
        raise FileNotFoundError(f"Could not find {split} COCO JSON under {processed_root}")
    return candidates[0]


def find_cobb_txt(dataset_root: Path, split: str) -> Path:
    target = f"cobb_spinal-ai2024-{split}_gt.txt"
    for path in dataset_root.iterdir():
        if path.is_file() and path.name.lower() == target:
            return path
    raise FileNotFoundError(f"Could not find Cobb txt for split '{split}' under {dataset_root}")


def load_cobb_txt(path: Path) -> dict[str, list[float]]:
    rows: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for parts in csv.reader(handle):
            if len(parts) != 4:
                continue
            try:
                rows[parts[0].strip()] = [float(parts[1]), float(parts[2]), float(parts[3])]
            except ValueError:
                continue
    return rows


def load_coco_quads(json_path: Path) -> tuple[dict[str, int], dict[str, list[VertebraQuad]], dict[str, Any]]:
    with json_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)
    image_id_to_name = {
        image["id"]: str(image["file_name"])
        for image in coco.get("images", [])
        if isinstance(image, dict) and isinstance(image.get("id"), int) and image.get("file_name")
    }
    name_to_id = {name: image_id for image_id, name in image_id_to_name.items()}
    grouped: dict[str, list[VertebraQuad]] = defaultdict(list)
    malformed = 0
    for annotation in coco.get("annotations", []):
        if not isinstance(annotation, dict):
            malformed += 1
            continue
        image_name = image_id_to_name.get(annotation.get("image_id"))
        if image_name is None:
            malformed += 1
            continue
        quad = parse_quad(annotation)
        if quad is None:
            malformed += 1
            continue
        grouped[image_name].append(quad)

    for quads in grouped.values():
        quads.sort(key=lambda quad: (quad.center_y, quad.center_x))

    metadata = {
        "images_in_json": len(coco.get("images", [])),
        "annotations_in_json": len(coco.get("annotations", [])),
        "malformed_or_unusable_annotations": malformed,
    }
    return name_to_id, grouped, metadata


def choose_angle(quads: list[VertebraQuad], angle_source: str) -> list[float]:
    if angle_source == "top":
        return [quad.top_angle for quad in quads]
    if angle_source == "bottom":
        return [quad.bottom_angle for quad in quads]
    return [quad.mean_angle for quad in quads]


def max_variation_prediction(angles: list[float], min_gap: int = 1) -> Prediction:
    """Choose four ordered vertebrae that maximize three consecutive angle swings.

    This is the usable no-ground-truth heuristic. It assumes the three Cobb
    angles correspond to three major changes in vertebral orientation from top
    to bottom.
    """
    n = len(angles)
    if n < 4:
        return Prediction([float("nan")] * 3, None, [], None)

    best_score = -float("inf")
    best_indices: tuple[int, int, int, int] | None = None
    best_angles: list[float] = []
    for i, j, k, l in combinations(range(n), 4):
        if j - i < min_gap or k - j < min_gap or l - k < min_gap:
            continue
        candidate = [
            abs(angles[j] - angles[i]),
            abs(angles[k] - angles[j]),
            abs(angles[l] - angles[k]),
        ]
        score = sum(candidate)
        if score > best_score:
            best_score = score
            best_indices = (i, j, k, l)
            best_angles = candidate

    if best_indices is None:
        return Prediction([float("nan")] * 3, None, [], None)
    return Prediction(
        angles=best_angles,
        control_indices=best_indices,
        control_angles=[angles[index] for index in best_indices],
        score=best_score,
    )


def oracle_prediction(angles: list[float], gt_angles: list[float], min_gap: int = 1) -> Prediction:
    """Diagnostic upper bound: chooses controls using GT, so not deployable."""
    n = len(angles)
    if n < 4:
        return Prediction([float("nan")] * 3, None, [], None)

    best_error = float("inf")
    best_indices: tuple[int, int, int, int] | None = None
    best_angles: list[float] = []
    for i, j, k, l in combinations(range(n), 4):
        if j - i < min_gap or k - j < min_gap or l - k < min_gap:
            continue
        candidate = [
            abs(angles[j] - angles[i]),
            abs(angles[k] - angles[j]),
            abs(angles[l] - angles[k]),
        ]
        error = sum(abs(candidate[idx] - gt_angles[idx]) for idx in range(3)) / 3.0
        if error < best_error:
            best_error = error
            best_indices = (i, j, k, l)
            best_angles = candidate

    if best_indices is None:
        return Prediction([float("nan")] * 3, None, [], None)
    return Prediction(
        angles=best_angles,
        control_indices=best_indices,
        control_angles=[angles[index] for index in best_indices],
        score=best_error,
    )


def absolute_errors(predicted: list[float], gt: list[float]) -> list[float]:
    if len(predicted) != 3 or len(gt) != 3 or any(math.isnan(value) for value in predicted):
        return [float("nan")] * 3
    return [abs(predicted[idx] - gt[idx]) for idx in range(3)]


def mean(values: list[float]) -> float:
    clean = [value for value in values if not math.isnan(value)]
    if not clean:
        return float("nan")
    return sum(clean) / len(clean)


def rmse(errors: list[float]) -> float:
    clean = [value for value in errors if not math.isnan(value)]
    if not clean:
        return float("nan")
    return math.sqrt(sum(value * value for value in clean) / len(clean))


def pearson(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if not math.isnan(x) and not math.isnan(y)]
    if len(pairs) < 2:
        return float("nan")
    mean_x = sum(x for x, _ in pairs) / len(pairs)
    mean_y = sum(y for _, y in pairs) / len(pairs)
    num = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x, _ in pairs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for _, y in pairs))
    if den_x == 0.0 or den_y == 0.0:
        return float("nan")
    return num / (den_x * den_y)


def evaluate_rows(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    evaluated = [row for row in rows if row.get(f"{prefix}_valid")]
    metrics: dict[str, Any] = {
        "n": len(evaluated),
        "mae": [],
        "rmse": [],
        "pearson": [],
        "within_5_deg": [],
    }
    all_errors = []
    for idx in range(3):
        errors = [row[f"{prefix}_abs_error_{idx + 1}"] for row in evaluated]
        preds = [row[f"{prefix}_cobb_{idx + 1}"] for row in evaluated]
        gts = [row[f"gt_cobb_{idx + 1}"] for row in evaluated]
        clean_errors = [value for value in errors if not math.isnan(value)]
        all_errors.extend(clean_errors)
        metrics["mae"].append(mean(clean_errors))
        metrics["rmse"].append(rmse(clean_errors))
        metrics["pearson"].append(pearson(preds, gts))
        if clean_errors:
            metrics["within_5_deg"].append(sum(1 for value in clean_errors if value <= 5.0) / len(clean_errors) * 100.0)
        else:
            metrics["within_5_deg"].append(float("nan"))
    metrics["macro_mae"] = mean(all_errors)
    metrics["macro_rmse"] = rmse(all_errors)
    return metrics


def run_split(
    split: str,
    raw_root: Path,
    processed_root: Path,
    output_dir: Path,
    angle_source: str,
    min_gap: int,
    include_oracle: bool,
    max_images: int | None,
) -> dict[str, Any]:
    dataset_root = find_dataset_root(raw_root)
    json_path = find_coco_json(processed_root, split)
    cobb_path = find_cobb_txt(dataset_root, split)
    gt_rows = load_cobb_txt(cobb_path)
    name_to_id, grouped_quads, coco_metadata = load_coco_quads(json_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"{split}_cobb_from_coco_polygons.csv"

    rows: list[dict[str, Any]] = []
    image_names = sorted(gt_rows)
    if max_images is not None:
        image_names = image_names[:max_images]

    for image_name in image_names:
        gt = gt_rows[image_name]
        quads = grouped_quads.get(image_name, [])
        angles = choose_angle(quads, angle_source)
        pred = max_variation_prediction(angles, min_gap=min_gap)
        pred_errors = absolute_errors(pred.angles, gt)
        oracle = oracle_prediction(angles, gt, min_gap=min_gap) if include_oracle else Prediction([float("nan")] * 3, None, [], None)
        oracle_errors = absolute_errors(oracle.angles, gt)

        row: dict[str, Any] = {
            "split": split,
            "file_name": image_name,
            "image_id": name_to_id.get(image_name),
            "num_instances": len(quads),
            "gt_cobb_1": gt[0],
            "gt_cobb_2": gt[1],
            "gt_cobb_3": gt[2],
            "pred_valid": pred.control_indices is not None,
            "pred_indices": "" if pred.control_indices is None else "-".join(str(index) for index in pred.control_indices),
            "pred_control_angles": "" if not pred.control_angles else ";".join(compact_float(value) for value in pred.control_angles),
            "pred_score": float("nan") if pred.score is None else pred.score,
            "oracle_valid": oracle.control_indices is not None,
            "oracle_indices": "" if oracle.control_indices is None else "-".join(str(index) for index in oracle.control_indices),
            "oracle_control_angles": "" if not oracle.control_angles else ";".join(compact_float(value) for value in oracle.control_angles),
            "oracle_score_mean_abs_error": float("nan") if oracle.score is None else oracle.score,
        }
        for idx in range(3):
            row[f"pred_cobb_{idx + 1}"] = pred.angles[idx]
            row[f"pred_abs_error_{idx + 1}"] = pred_errors[idx]
            row[f"oracle_cobb_{idx + 1}"] = oracle.angles[idx]
            row[f"oracle_abs_error_{idx + 1}"] = oracle_errors[idx]
        rows.append(row)

    fieldnames = [
        "split",
        "file_name",
        "image_id",
        "num_instances",
        "gt_cobb_1",
        "gt_cobb_2",
        "gt_cobb_3",
        "pred_cobb_1",
        "pred_cobb_2",
        "pred_cobb_3",
        "pred_abs_error_1",
        "pred_abs_error_2",
        "pred_abs_error_3",
        "pred_valid",
        "pred_indices",
        "pred_control_angles",
        "pred_score",
        "oracle_cobb_1",
        "oracle_cobb_2",
        "oracle_cobb_3",
        "oracle_abs_error_1",
        "oracle_abs_error_2",
        "oracle_abs_error_3",
        "oracle_valid",
        "oracle_indices",
        "oracle_control_angles",
        "oracle_score_mean_abs_error",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: compact_float(row[key]) if isinstance(row.get(key), float) else row.get(key, "") for key in fieldnames})

    pred_metrics = evaluate_rows(rows, "pred")
    oracle_metrics = evaluate_rows(rows, "oracle") if include_oracle else None
    missing_gt_in_json = sorted(name for name in gt_rows if name not in grouped_quads)
    missing_json_in_gt = sorted(name for name in grouped_quads if name not in gt_rows)
    json_images_without_gt = sorted(name for name in name_to_id if name not in gt_rows)
    json_images_without_quads = sorted(name for name in name_to_id if name not in grouped_quads)
    return {
        "split": split,
        "dataset_root": dataset_root,
        "json_path": json_path,
        "cobb_path": cobb_path,
        "output_csv": output_csv,
        "gt_rows": len(gt_rows),
        "rows_evaluated": len(rows),
        "coco_metadata": coco_metadata,
        "pred_metrics": pred_metrics,
        "oracle_metrics": oracle_metrics,
        "missing_gt_in_json": missing_gt_in_json,
        "missing_json_in_gt": missing_json_in_gt,
        "json_images_without_gt": json_images_without_gt,
        "json_images_without_quads": json_images_without_quads,
        "sample_rows": rows[:5],
    }


def fmt_metric_list(values: list[float]) -> str:
    return "[" + ", ".join("nan" if math.isnan(value) else f"{value:.3f}" for value in values) + "]"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_report(results: list[dict[str, Any]], angle_source: str, min_gap: int, include_oracle: bool) -> str:
    lines: list[str] = []
    lines.append("# Cobb angle estimation from COCO polygons")
    lines.append("")
    lines.append("This report is geometry-only. No model was trained and no image pixels were loaded.")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("- Each COCO segmentation polygon is treated as a vertebral quadrilateral.")
    lines.append("- The four polygon points are reordered into top-left, top-right, bottom-left and bottom-right.")
    lines.append("- Top and bottom endplate orientations are computed in degrees.")
    lines.append(f"- The vertebral angle used here is `{angle_source}`.")
    lines.append("- Vertebrae are sorted from top to bottom by polygon centre y-coordinate.")
    lines.append("- The deployable heuristic chooses four ordered vertebrae that maximize the sum of three consecutive orientation differences.")
    lines.append(f"- Minimum index gap between selected vertebrae: `{min_gap}`.")
    if include_oracle:
        lines.append("- An `oracle` diagnostic is also reported. It uses the ground truth to choose the best four controls, so it is not a valid inference method; it only checks whether the annotations geometrically contain the Cobb information.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    table_rows = []
    for result in results:
        pred = result["pred_metrics"]
        oracle = result["oracle_metrics"]
        table_rows.append(
            [
                result["split"],
                str(result["rows_evaluated"]),
                fmt_metric_list(pred["mae"]),
                f"{pred['macro_mae']:.3f}",
                fmt_metric_list(pred["rmse"]),
                fmt_metric_list(pred["pearson"]),
                fmt_metric_list(pred["within_5_deg"]),
                "" if oracle is None else fmt_metric_list(oracle["mae"]),
                "" if oracle is None else f"{oracle['macro_mae']:.3f}",
            ]
        )
    lines.append(
        markdown_table(
            [
                "split",
                "images",
                "heuristic MAE [1,2,3]",
                "heuristic macro MAE",
                "heuristic RMSE [1,2,3]",
                "heuristic Pearson [1,2,3]",
                "heuristic <=5deg % [1,2,3]",
                "oracle MAE [1,2,3]",
                "oracle macro MAE",
            ],
            table_rows,
        )
    )
    lines.append("")
    lines.append("## Files")
    lines.append("")
    for result in results:
        lines.append(f"- `{result['split']}` predictions: `{as_posix(result['output_csv'])}`")
        lines.append(f"- `{result['split']}` COCO JSON: `{as_posix(result['json_path'])}`")
        lines.append(f"- `{result['split']}` Cobb GT: `{as_posix(result['cobb_path'])}`")
    lines.append("")
    lines.append("## Data consistency")
    lines.append("")
    consistency_rows = []
    for result in results:
        consistency_rows.append(
            [
                result["split"],
                str(result["coco_metadata"]["images_in_json"]),
                str(result["coco_metadata"]["annotations_in_json"]),
                str(result["coco_metadata"]["malformed_or_unusable_annotations"]),
                str(len(result["missing_gt_in_json"])),
                ", ".join(result["missing_gt_in_json"][:5]),
                str(len(result["missing_json_in_gt"])),
                ", ".join(result["missing_json_in_gt"][:5]),
                str(len(result["json_images_without_gt"])),
                ", ".join(result["json_images_without_gt"][:5]),
                str(len(result["json_images_without_quads"])),
                ", ".join(result["json_images_without_quads"][:5]),
            ]
        )
    lines.append(
        markdown_table(
            [
                "split",
                "json images",
                "json annotations",
                "unusable anns",
                "GT without quads",
                "examples",
                "quads without GT",
                "examples",
                "JSON images without GT",
                "examples",
                "JSON images without quads",
                "examples",
            ],
            consistency_rows,
        )
    )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- If the oracle error is very small, the real COCO quadrilaterals encode the Cobb geometry well.")
    lines.append("- The deployable heuristic is intentionally simple and can fail when one of the three Cobb angles is close to zero or when a small terminal curve competes with a larger anatomical curve.")
    lines.append("- This script should be treated as a diagnostic bridge between instance segmentation and later Cobb-angle post-processing, not as the final Cobb estimator.")
    lines.append("")
    lines.append("## Next technical step")
    lines.append("")
    lines.append("After training an instance segmentation model, apply the same geometric pipeline to predicted quadrilaterals/masks, then add a more robust curve-selection strategy for choosing the four Cobb control vertebrae.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate Cobb angles from real Spinal-AI2024 COCO polygons.")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all", help="Split to evaluate.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="Raw data root.")
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"), help="Processed annotations root.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="CSV output directory.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Markdown report path.")
    parser.add_argument("--angle-source", choices=["mean", "top", "bottom"], default="mean", help="Which endplate angle to use per quadrilateral.")
    parser.add_argument("--min-gap", type=int, default=1, help="Minimum index gap between the four selected control vertebrae.")
    parser.add_argument("--no-oracle", action="store_true", help="Disable the diagnostic oracle comparison.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional limit for quick debugging.")
    args = parser.parse_args()

    splits = ["train", "test"] if args.split == "all" else [args.split]
    results = []
    for split in splits:
        log(f"Running split: {split}")
        result = run_split(
            split=split,
            raw_root=args.raw_root,
            processed_root=args.processed_root,
            output_dir=args.output_dir,
            angle_source=args.angle_source,
            min_gap=args.min_gap,
            include_oracle=not args.no_oracle,
            max_images=args.max_images,
        )
        results.append(result)
        pred = result["pred_metrics"]
        log(f"  Images evaluated: {result['rows_evaluated']}")
        log(f"  Heuristic MAE [cobb1,cobb2,cobb3]: {fmt_metric_list(pred['mae'])}")
        log(f"  Heuristic macro MAE: {pred['macro_mae']:.3f} deg")
        if result["oracle_metrics"] is not None:
            oracle = result["oracle_metrics"]
            log(f"  Oracle MAE [cobb1,cobb2,cobb3]: {fmt_metric_list(oracle['mae'])}")
            log(f"  Oracle macro MAE: {oracle['macro_mae']:.3f} deg")
        log(f"  CSV written: {result['output_csv']}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_report(results, angle_source=args.angle_source, min_gap=args.min_gap, include_oracle=not args.no_oracle),
        encoding="utf-8",
    )
    log(f"Report written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

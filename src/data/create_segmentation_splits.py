#!/usr/bin/env python
"""Create COCO train/val/test files for Spinal-AI2024 instance segmentation.

The script keeps image files in their original raw folders. It only writes new
COCO annotation JSONs under data/processed/coco/annotations.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg"}


def log(message: str) -> None:
    print(message, flush=True)


def as_posix(path: Path) -> str:
    return path.as_posix()


def find_dataset_root(raw_root: Path) -> Path:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw root not found: {raw_root}")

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
        score += sum(1 for child in children if child.is_file() and child.suffix.lower() == ".zip")
        score += sum(1 for child in children if child.is_dir() and child.name.lower().startswith("spinal-ai2024-subset"))
        scored.append((score, path))

    best_score, best_path = max(scored, key=lambda item: item[0])
    if best_score <= 0:
        raise FileNotFoundError(f"Could not identify Spinal-AI2024 under {raw_root}")
    return best_path


def find_json(processed_root: Path, split: str) -> Path:
    preferred = processed_root / f"annotations_{split}"
    candidates: list[Path] = []
    if preferred.exists():
        candidates.extend(preferred.rglob("*.json"))
    if processed_root.exists():
        candidates.extend(path for path in processed_root.rglob("*.json") if split in path.name.lower())
    candidates = sorted(set(candidates), key=lambda path: (len(path.parts), path.name))
    if not candidates:
        raise FileNotFoundError(f"Could not find {split} annotation JSON under {processed_root}")
    return candidates[0]


def find_cobb_txt(dataset_root: Path, split: str) -> Path:
    target = f"cobb_spinal-ai2024-{split}_gt.txt"
    for path in dataset_root.iterdir():
        if path.is_file() and path.name.lower() == target:
            return path
    raise FileNotFoundError(f"Could not find Cobb txt for {split} under {dataset_root}")


def load_cobb_names(path: Path) -> set[str]:
    names = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) == 4:
                names.add(row[0].strip())
    return names


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not all(key in data for key in ["images", "annotations", "categories"]):
        raise ValueError(f"JSON does not look like COCO: {path}")
    return data


def image_has_file(dataset_root: Path, file_name: str) -> bool:
    return any(path.is_file() for path in dataset_root.rglob(Path(file_name).name))


def filter_coco(
    coco: dict[str, Any],
    selected_image_ids: set[int],
    description: str,
) -> dict[str, Any]:
    images = [
        image
        for image in coco.get("images", [])
        if isinstance(image, dict) and isinstance(image.get("id"), int) and image["id"] in selected_image_ids
    ]
    image_ids = {image["id"] for image in images}
    annotations = [
        annotation
        for annotation in coco.get("annotations", [])
        if isinstance(annotation, dict) and annotation.get("image_id") in image_ids
    ]

    return {
        "info": {
            "description": description,
            "source": "Spinal-AI2024 COCO annotations",
            "note": "Images are not copied. file_name values refer to the original raw dataset image basenames.",
        },
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": coco.get("categories", []),
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=True, separators=(",", ":"))


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "file_name", "image_id", "num_annotations"])
        writer.writeheader()
        writer.writerows(rows)


def annotation_counts(coco: dict[str, Any]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for ann in coco.get("annotations", []):
        if isinstance(ann, dict) and isinstance(ann.get("image_id"), int):
            counts[ann["image_id"]] = counts.get(ann["image_id"], 0) + 1
    return counts


def usable_images(
    coco: dict[str, Any],
    dataset_root: Path,
    cobb_names: set[str],
    require_cobb: bool,
    require_annotations: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    counts = annotation_counts(coco)
    stats = {
        "total_images": 0,
        "missing_cobb": 0,
        "missing_annotations": 0,
        "missing_image_file": 0,
        "usable_images": 0,
    }
    usable = []
    for image in coco.get("images", []):
        if not isinstance(image, dict) or not isinstance(image.get("id"), int):
            continue
        file_name = str(image.get("file_name", ""))
        stats["total_images"] += 1
        if require_cobb and file_name not in cobb_names:
            stats["missing_cobb"] += 1
            continue
        if require_annotations and counts.get(image["id"], 0) == 0:
            stats["missing_annotations"] += 1
            continue
        if not image_has_file(dataset_root, file_name):
            stats["missing_image_file"] += 1
            continue
        usable.append(image)
    stats["usable_images"] = len(usable)
    return usable, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Spinal-AI2024 COCO segmentation train/val/test splits.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="Raw dataset root.")
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"), help="Processed data root.")
    parser.add_argument("--out-root", type=Path, default=Path("data/processed/coco"), help="Output COCO root.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio from train JSON.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--allow-missing-cobb", action="store_true", help="Keep images without Cobb labels.")
    args = parser.parse_args()

    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be between 0 and 1.")

    dataset_root = find_dataset_root(args.raw_root)
    train_json = find_json(args.processed_root, "train")
    test_json = find_json(args.processed_root, "test")
    train_cobb = find_cobb_txt(dataset_root, "train")
    test_cobb = find_cobb_txt(dataset_root, "test")

    train_coco = load_json(train_json)
    test_coco = load_json(test_json)
    train_cobb_names = load_cobb_names(train_cobb)
    test_cobb_names = load_cobb_names(test_cobb)

    train_usable, train_stats = usable_images(
        train_coco,
        dataset_root,
        train_cobb_names,
        require_cobb=not args.allow_missing_cobb,
        require_annotations=True,
    )
    test_usable, test_stats = usable_images(
        test_coco,
        dataset_root,
        test_cobb_names,
        require_cobb=not args.allow_missing_cobb,
        require_annotations=True,
    )

    rng = random.Random(args.seed)
    train_usable = sorted(train_usable, key=lambda image: str(image.get("file_name")))
    rng.shuffle(train_usable)
    val_count = int(round(len(train_usable) * args.val_ratio))
    val_images = sorted(train_usable[:val_count], key=lambda image: image["id"])
    train_images = sorted(train_usable[val_count:], key=lambda image: image["id"])
    test_images = sorted(test_usable, key=lambda image: image["id"])

    split_specs = {
        "train": (train_coco, train_images),
        "val": (train_coco, val_images),
        "test": (test_coco, test_images),
    }
    out_annotations = args.out_root / "annotations"
    manifest_rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, int]] = {}
    for split, (source_coco, images) in split_specs.items():
        selected_ids = {image["id"] for image in images}
        split_coco = filter_coco(source_coco, selected_ids, f"Spinal-AI2024 {split} instance segmentation split")
        out_path = out_annotations / f"{split}_segmentation.json"
        write_json(out_path, split_coco)
        counts = annotation_counts(split_coco)
        for image in images:
            manifest_rows.append(
                {
                    "split": split,
                    "file_name": image["file_name"],
                    "image_id": image["id"],
                    "num_annotations": counts.get(image["id"], 0),
                }
            )
        summary[split] = {
            "images": len(split_coco["images"]),
            "annotations": len(split_coco["annotations"]),
            "categories": len(split_coco["categories"]),
        }
        log(f"{split}: {summary[split]['images']} images, {summary[split]['annotations']} annotations -> {out_path}")

    write_manifest(args.out_root / "annotations" / "split_manifest.csv", manifest_rows)
    summary_path = args.out_root / "annotations" / "split_summary.json"
    write_json(
        summary_path,
        {
            "dataset_root": as_posix(dataset_root),
            "source_train_json": as_posix(train_json),
            "source_test_json": as_posix(test_json),
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "require_cobb": not args.allow_missing_cobb,
            "train_source_stats": train_stats,
            "test_source_stats": test_stats,
            "splits": summary,
        },
    )
    log(f"Manifest written: {args.out_root / 'annotations' / 'split_manifest.csv'}")
    log(f"Summary written: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

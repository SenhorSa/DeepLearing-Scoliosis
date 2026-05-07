#!/usr/bin/env python
"""Validate one or more samples from SpinalCocoInstanceDataset.

This is a smoke check for the Torchvision Mask R-CNN target format. It does not
train a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def find_dataset_root(raw_root: Path) -> Path:
    candidates = [raw_root] + [path for path in raw_root.rglob("*") if path.is_dir()]
    scored = []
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


def tensor_summary(tensor) -> dict[str, object]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min().item()) if tensor.numel() else None,
        "max": float(tensor.max().item()) if tensor.numel() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Spinal-AI2024 PyTorch Dataset sample shapes.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--annotation-root", type=Path, default=Path("data/processed/coco/annotations"))
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions/dataset_shape_check.json"))
    args = parser.parse_args()

    src_data = Path(__file__).resolve().parent
    if str(src_data) not in sys.path:
        sys.path.insert(0, str(src_data))
    from spinal_coco_dataset import SpinalCocoInstanceDataset

    annotation_file = args.annotation_root / f"{args.split}_segmentation.json"
    image_root = find_dataset_root(args.raw_root)
    dataset = SpinalCocoInstanceDataset(annotation_file=annotation_file, image_root=image_root)

    results = {
        "split": args.split,
        "annotation_file": annotation_file.as_posix(),
        "image_root": image_root.as_posix(),
        "dataset_length": len(dataset),
        "samples": [],
    }

    for offset in range(args.num_samples):
        index = args.index + offset
        image_info, annotations, image_path = dataset.get_record(index)
        image, target = dataset[index]
        sample = {
            "index": index,
            "file_name": image_info["file_name"],
            "image_id": image_info["id"],
            "image_path": image_path.as_posix(),
            "num_annotations_json": len(annotations),
            "image": tensor_summary(image),
            "boxes": tensor_summary(target["boxes"]),
            "labels": tensor_summary(target["labels"]),
            "masks": tensor_summary(target["masks"]),
            "target_image_id": target["image_id"].tolist(),
            "area": tensor_summary(target["area"]),
            "iscrowd": tensor_summary(target["iscrowd"]),
        }
        results["samples"].append(sample)
        print(f"Sample {index}: {image_info['file_name']}")
        print(f"  image: {tuple(image.shape)} {image.dtype}")
        print(f"  boxes: {tuple(target['boxes'].shape)} {target['boxes'].dtype}")
        print(f"  labels: {tuple(target['labels'].shape)} {target['labels'].dtype}")
        print(f"  masks: {tuple(target['masks'].shape)} {target['masks'].dtype}")
        print(f"  image_id: {target['image_id'].tolist()}")
        print(f"  area: {tuple(target['area'].shape)}")
        print(f"  iscrowd: {tuple(target['iscrowd'].shape)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote shape check: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

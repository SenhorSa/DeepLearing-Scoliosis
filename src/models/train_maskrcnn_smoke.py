#!/usr/bin/env python
"""Tiny Mask R-CNN smoke training run for Spinal-AI2024.

This script is intentionally minimal. It is meant to validate the end-to-end
Dataset -> DataLoader -> Torchvision Mask R-CNN training pipeline with a few
images before any real training experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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


def build_model(num_classes: int, min_size: int, max_size: int):
    import torch
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=None,
        min_size=min_size,
        max_size=max_size,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a tiny Torchvision Mask R-CNN smoke training loop.")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--annotation-root", type=Path, default=Path("data/processed/coco/annotations"))
    parser.add_argument("--num-images", type=int, default=2, help="Use only the first N images.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions/maskrcnn_smoke_train.json"))
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Subset

    repo_root = Path(__file__).resolve().parents[2]
    src_data = repo_root / "src" / "data"
    if str(src_data) not in sys.path:
        sys.path.insert(0, str(src_data))
    from spinal_coco_dataset import SpinalCocoInstanceDataset, detection_collate_fn

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    annotation_file = args.annotation_root / f"{args.split}_segmentation.json"
    image_root = find_dataset_root(args.raw_root)
    dataset = SpinalCocoInstanceDataset(annotation_file=annotation_file, image_root=image_root)
    subset_indices = list(range(min(args.num_images, len(dataset))))
    subset = Subset(dataset, subset_indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    model = build_model(num_classes=2, min_size=args.min_size, max_size=args.max_size)
    model.to(device)
    model.train()

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)

    step_records = []
    start = time.time()
    for step, (images, targets) in enumerate(loader, start=1):
        if step > args.max_steps:
            break
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]

        optimizer.zero_grad(set_to_none=True)
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        losses.backward()
        optimizer.step()

        record = {
            "step": step,
            "loss_total": float(losses.detach().cpu().item()),
            "losses": {key: float(value.detach().cpu().item()) for key, value in loss_dict.items()},
            "num_instances": [int(target["boxes"].shape[0]) for target in targets],
        }
        step_records.append(record)
        print(f"step={step} loss_total={record['loss_total']:.4f} instances={record['num_instances']}")

    elapsed = time.time() - start
    summary = {
        "purpose": "Mask R-CNN smoke training run, not a real experiment",
        "split": args.split,
        "annotation_file": annotation_file.as_posix(),
        "image_root": image_root.as_posix(),
        "dataset_length": len(dataset),
        "num_images_used": len(subset_indices),
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "device": str(device),
        "torch_version": torch.__version__,
        "elapsed_seconds": elapsed,
        "steps": step_records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote smoke training summary: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

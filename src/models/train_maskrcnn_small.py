#!/usr/bin/env python
"""Small Mask R-CNN experiment for Spinal-AI2024 instance segmentation.

This is still not a final training run. It trains on a limited subset, computes
validation loss, saves a checkpoint, and creates qualitative prediction images.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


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
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def make_subset_indices(length: int, count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    indices = list(range(length))
    rng.shuffle(indices)
    return sorted(indices[: min(count, length)])


def move_targets_to_device(targets, device):
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def train_one_epoch(model, loader, optimizer, device, epoch: int, log_every: int) -> dict[str, Any]:
    import torch

    model.train()
    records = []
    running = 0.0
    start = time.time()
    for step, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)
        optimizer.zero_grad(set_to_none=True)
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        losses.backward()
        optimizer.step()

        loss_value = float(losses.detach().cpu().item())
        running += loss_value
        record = {
            "epoch": epoch,
            "step": step,
            "loss_total": loss_value,
            "losses": {key: float(value.detach().cpu().item()) for key, value in loss_dict.items()},
            "num_instances": [int(target["boxes"].shape[0]) for target in targets],
        }
        records.append(record)
        if step == 1 or step % log_every == 0 or step == len(loader):
            elapsed = time.time() - start
            print(
                f"epoch={epoch} step={step}/{len(loader)} "
                f"loss={loss_value:.4f} avg={running / step:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )
    return {
        "epoch": epoch,
        "train_loss_mean": running / max(1, len(loader)),
        "steps": records,
        "elapsed_seconds": time.time() - start,
    }


def evaluate_loss(model, loader, device, max_batches: int | None = None) -> dict[str, Any]:
    import torch

    was_training = model.training
    model.train()
    losses = []
    start = time.time()
    with torch.no_grad():
        for step, (images, targets) in enumerate(loader, start=1):
            if max_batches is not None and step > max_batches:
                break
            images = [image.to(device) for image in images]
            targets = move_targets_to_device(targets, device)
            loss_dict = model(images, targets)
            total = sum(loss for loss in loss_dict.values())
            losses.append(
                {
                    "loss_total": float(total.detach().cpu().item()),
                    "losses": {key: float(value.detach().cpu().item()) for key, value in loss_dict.items()},
                }
            )
    if not was_training:
        model.eval()
    mean_loss = sum(item["loss_total"] for item in losses) / max(1, len(losses))
    return {
        "val_loss_mean": mean_loss,
        "batches": len(losses),
        "elapsed_seconds": time.time() - start,
    }


def tensor_to_pil(image_tensor):
    from PIL import Image

    image = image_tensor.detach().cpu().clamp(0, 1)
    array = (image.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(array)


def draw_predictions(
    pil_image,
    prediction: dict[str, Any],
    output_path: Path,
    score_threshold: float,
    max_predictions: int,
) -> dict[str, Any]:
    from PIL import Image, ImageDraw

    base = pil_image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    draw_base = ImageDraw.Draw(base)

    scores = prediction.get("scores")
    boxes = prediction.get("boxes")
    masks = prediction.get("masks")
    if scores is None or boxes is None or masks is None:
        base.save(output_path)
        return {"kept_predictions": 0}

    kept = []
    for idx, score in enumerate(scores.detach().cpu().tolist()):
        if score >= score_threshold:
            kept.append((idx, float(score)))
    if not kept and len(scores) > 0:
        top_idx = int(scores.argmax().detach().cpu().item())
        kept = [(top_idx, float(scores[top_idx].detach().cpu().item()))]
    kept = kept[:max_predictions]

    for idx, score in kept:
        mask = masks[idx, 0].detach().cpu() >= 0.5
        mask_image = Image.fromarray((mask.numpy().astype("uint8") * 95), mode="L")
        color = Image.new("RGBA", base.size, (255, 55, 95, 0))
        color.putalpha(mask_image)
        overlay = Image.alpha_composite(overlay, color)
        box = boxes[idx].detach().cpu().tolist()
        draw_base.rectangle(box, outline=(0, 213, 255, 255), width=2)
        draw_base.text((box[0], max(0, box[1] - 12)), f"{score:.2f}", fill=(255, 255, 255, 255))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(output_path)
    return {"kept_predictions": len(kept), "scores": [score for _, score in kept]}


def save_prediction_visuals(model, dataset, indices: list[int], device, output_dir: Path, score_threshold: float, max_predictions: int):
    import torch

    model.eval()
    records = []
    with torch.no_grad():
        for dataset_index in indices:
            image_info, _, _ = dataset.get_record(dataset_index)
            image, _ = dataset[dataset_index]
            prediction = model([image.to(device)])[0]
            pil_image = tensor_to_pil(image)
            out_path = output_dir / f"{Path(str(image_info['file_name'])).stem}_pred.png"
            draw_info = draw_predictions(pil_image, prediction, out_path, score_threshold, max_predictions)
            records.append(
                {
                    "dataset_index": dataset_index,
                    "file_name": image_info["file_name"],
                    "image_id": image_info["id"],
                    "output": out_path.as_posix(),
                    **draw_info,
                }
            )
    return records


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Small Mask R-CNN experiment",
        "",
        "This was a controlled small experiment, not final training.",
        "",
        "## Configuration",
        "",
        f"- Train images: `{summary['train_images_used']}`",
        f"- Val images: `{summary['val_images_used']}`",
        f"- Epochs: `{summary['epochs']}`",
        f"- Batch size: `{summary['batch_size']}`",
        f"- Device: `{summary['device']}`",
        f"- Torch: `{summary['torch_version']}`",
        f"- Torchvision: `{summary['torchvision_version']}`",
        "",
        "## Losses",
        "",
        "| epoch | train loss | val loss |",
        "| --- | ---: | ---: |",
    ]
    for item in summary["epoch_summaries"]:
        lines.append(f"| {item['epoch']} | {item['train_loss_mean']:.4f} | {item['val_loss_mean']:.4f} |")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Checkpoint: `{summary['checkpoint_path']}`",
            f"- Summary JSON: `{summary['summary_path']}`",
            f"- Prediction visualizations: `{summary['prediction_dir']}`",
            "",
            "## Interpretation",
            "",
            "This run confirms that a real small-scale training loop is functional. Because it uses only a small subset and CPU training, the qualitative predictions should be treated as an early sanity check, not as final model performance.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a small Mask R-CNN experiment on Spinal-AI2024.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--annotation-root", type=Path, default=Path("data/processed/coco/annotations"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments/maskrcnn_small"))
    parser.add_argument("--train-images", type=int, default=200)
    parser.add_argument("--val-images", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--max-predictions", type=int, default=10)
    parser.add_argument("--num-visuals", type=int, default=6)
    args = parser.parse_args()

    import torch
    import torchvision
    from torch.utils.data import DataLoader, Subset

    repo_root = Path(__file__).resolve().parents[2]
    src_data = repo_root / "src" / "data"
    if str(src_data) not in sys.path:
        sys.path.insert(0, str(src_data))
    from spinal_coco_dataset import SpinalCocoInstanceDataset, detection_collate_fn

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    image_root = find_dataset_root(args.raw_root)
    train_dataset = SpinalCocoInstanceDataset(args.annotation_root / "train_segmentation.json", image_root)
    val_dataset = SpinalCocoInstanceDataset(args.annotation_root / "val_segmentation.json", image_root)
    train_indices = make_subset_indices(len(train_dataset), args.train_images, args.seed)
    val_indices = make_subset_indices(len(val_dataset), args.val_images, args.seed + 1)

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=detection_collate_fn,
    )

    model = build_model(num_classes=2, min_size=args.min_size, max_size=args.max_size)
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    epoch_summaries = []
    start = time.time()
    print(
        f"Starting small experiment: train={len(train_indices)} val={len(val_indices)} "
        f"epochs={args.epochs} device={device}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        train_summary = train_one_epoch(model, train_loader, optimizer, device, epoch, args.log_every)
        val_summary = evaluate_loss(model, val_loader, device)
        epoch_summary = {
            "epoch": epoch,
            "train_loss_mean": train_summary["train_loss_mean"],
            "val_loss_mean": val_summary["val_loss_mean"],
            "train_elapsed_seconds": train_summary["elapsed_seconds"],
            "val_elapsed_seconds": val_summary["elapsed_seconds"],
        }
        epoch_summaries.append(epoch_summary)
        print(
            f"epoch={epoch} complete train_loss={epoch_summary['train_loss_mean']:.4f} "
            f"val_loss={epoch_summary['val_loss_mean']:.4f}",
            flush=True,
        )

    checkpoint_path = args.output_dir / "checkpoints" / "maskrcnn_small_last.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch_summaries": epoch_summaries,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "args": vars(args),
        },
        checkpoint_path,
    )

    prediction_dir = args.output_dir / "predictions"
    visual_indices = val_indices[: min(args.num_visuals, len(val_indices))]
    prediction_records = save_prediction_visuals(
        model,
        val_dataset,
        visual_indices,
        device,
        prediction_dir,
        args.score_threshold,
        args.max_predictions,
    )

    summary_path = args.output_dir / "summary.json"
    report_path = Path("reports/maskrcnn_small_experiment.md")
    summary = {
        "purpose": "Small Mask R-CNN experiment, not final training",
        "train_images_used": len(train_indices),
        "val_images_used": len(val_indices),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "elapsed_seconds": time.time() - start,
        "epoch_summaries": epoch_summaries,
        "checkpoint_path": checkpoint_path.as_posix(),
        "prediction_dir": prediction_dir.as_posix(),
        "prediction_records": prediction_records,
        "summary_path": summary_path.as_posix(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(report_path, summary)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Summary: {summary_path}", flush=True)
    print(f"Report: {report_path}", flush=True)
    print(f"Predictions: {prediction_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

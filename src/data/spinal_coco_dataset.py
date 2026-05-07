"""PyTorch Dataset for Spinal-AI2024 COCO instance segmentation.

Expected target fields for Torchvision Mask R-CNN:
- boxes: FloatTensor[N, 4] in xyxy format
- labels: Int64Tensor[N]
- masks: UInt8Tensor[N, H, W]
- image_id: Int64Tensor[1]
- area: FloatTensor[N]
- iscrowd: Int64Tensor[N]

This module intentionally imports torch/torchvision lazily so the repository can
still be inspected in environments where those packages are not installed yet.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
_GRID_CACHE = {}


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to instantiate SpinalCocoInstanceDataset. "
            "Install torch and torchvision before training."
        ) from exc
    return torch


def _read_image(path: Path):
    try:
        from torchvision.io import read_image
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to read images for SpinalCocoInstanceDataset."
        ) from exc
    return read_image(str(path))


def build_image_index(image_root: Path) -> dict[str, Path]:
    """Index images by basename, scanning either a subset folder or raw root."""
    image_root = Path(image_root)
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    index: dict[str, Path] = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index.setdefault(path.name, path)
    return index


def xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, width, height = [float(value) for value in bbox]
    return [x, y, x + width, y + height]


def coco_polygon_to_points(segmentation: Any) -> list[tuple[float, float]] | None:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    polygon = segmentation[0]
    if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2 != 0:
        return None
    try:
        return [(float(polygon[idx]), float(polygon[idx + 1])) for idx in range(0, len(polygon), 2)]
    except (TypeError, ValueError):
        return None


def rasterize_polygon(points: list[tuple[float, float]], height: int, width: int, torch_module):
    """Rasterize one polygon with vectorized ray casting."""
    if len(points) < 3:
        return torch_module.zeros((height, width), dtype=torch_module.uint8)

    cache_key = (height, width)
    if cache_key not in _GRID_CACHE:
        _GRID_CACHE[cache_key] = torch_module.meshgrid(
            torch_module.arange(height, dtype=torch_module.float32),
            torch_module.arange(width, dtype=torch_module.float32),
            indexing="ij",
        )
    yy, xx = _GRID_CACHE[cache_key]
    x = xx + 0.5
    y = yy + 0.5
    inside = torch_module.zeros((height, width), dtype=torch_module.bool)
    eps = 1e-6
    n = len(points)
    for idx in range(n):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % n]
        intersects = ((y1 > y) != (y2 > y)) & (x < ((x2 - x1) * (y - y1) / ((y2 - y1) + eps) + x1))
        inside = inside ^ intersects
    return inside.to(dtype=torch_module.uint8)


class SpinalCocoInstanceDataset:
    """COCO instance segmentation dataset for Torchvision detection models."""

    def __init__(
        self,
        annotation_file: str | Path,
        image_root: str | Path,
        transforms: Callable | None = None,
        category_id_to_label: dict[int, int] | None = None,
    ) -> None:
        self.torch = _require_torch()
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)
        self.transforms = transforms
        self.image_index = build_image_index(self.image_root)

        with self.annotation_file.open("r", encoding="utf-8") as handle:
            self.coco = json.load(handle)

        self.images = [
            image
            for image in self.coco.get("images", [])
            if isinstance(image, dict) and isinstance(image.get("id"), int) and image.get("file_name")
        ]
        self.images.sort(key=lambda image: image["id"])
        self.annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in self.coco.get("annotations", []):
            if isinstance(annotation, dict) and isinstance(annotation.get("image_id"), int):
                self.annotations_by_image[annotation["image_id"]].append(annotation)

        category_ids = sorted(
            {
                int(category["id"])
                for category in self.coco.get("categories", [])
                if isinstance(category, dict) and isinstance(category.get("id"), int)
            }
        )
        self.category_id_to_label = category_id_to_label or {category_id: idx + 1 for idx, category_id in enumerate(category_ids)}

    def __len__(self) -> int:
        return len(self.images)

    def image_path_for(self, file_name: str) -> Path:
        basename = Path(file_name).name
        if basename not in self.image_index:
            raise FileNotFoundError(f"Image not found under {self.image_root}: {file_name}")
        return self.image_index[basename]

    def get_record(self, index: int) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
        image_info = self.images[index]
        image_path = self.image_path_for(str(image_info["file_name"]))
        annotations = self.annotations_by_image.get(int(image_info["id"]), [])
        return image_info, annotations, image_path

    def __getitem__(self, index: int):
        image_info, annotations, image_path = self.get_record(index)
        image = _read_image(image_path).float() / 255.0
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)
        elif image.shape[0] > 3:
            image = image[:3]

        _, height, width = image.shape
        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []

        for annotation in annotations:
            bbox = annotation.get("bbox")
            points = coco_polygon_to_points(annotation.get("segmentation"))
            if not isinstance(bbox, list) or len(bbox) != 4 or points is None:
                continue
            boxes.append(xywh_to_xyxy(bbox))
            category_id = int(annotation.get("category_id", 1))
            labels.append(self.category_id_to_label.get(category_id, 1))
            masks.append(rasterize_polygon(points, height, width, self.torch))
            areas.append(float(annotation.get("area", float(bbox[2]) * float(bbox[3]))))
            iscrowd.append(int(annotation.get("iscrowd", 0)))

        if boxes:
            boxes_tensor = self.torch.as_tensor(boxes, dtype=self.torch.float32)
            labels_tensor = self.torch.as_tensor(labels, dtype=self.torch.int64)
            masks_tensor = self.torch.stack(masks, dim=0).to(dtype=self.torch.uint8)
            areas_tensor = self.torch.as_tensor(areas, dtype=self.torch.float32)
            iscrowd_tensor = self.torch.as_tensor(iscrowd, dtype=self.torch.int64)
        else:
            boxes_tensor = self.torch.zeros((0, 4), dtype=self.torch.float32)
            labels_tensor = self.torch.zeros((0,), dtype=self.torch.int64)
            masks_tensor = self.torch.zeros((0, height, width), dtype=self.torch.uint8)
            areas_tensor = self.torch.zeros((0,), dtype=self.torch.float32)
            iscrowd_tensor = self.torch.zeros((0,), dtype=self.torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "image_id": self.torch.as_tensor([int(image_info["id"])], dtype=self.torch.int64),
            "area": areas_tensor,
            "iscrowd": iscrowd_tensor,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


def detection_collate_fn(batch):
    return tuple(zip(*batch))

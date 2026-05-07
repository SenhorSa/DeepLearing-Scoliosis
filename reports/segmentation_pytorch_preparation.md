# PyTorch/Torchvision instance segmentation preparation

This phase prepares Spinal-AI2024 for instance segmentation with PyTorch and Torchvision Mask R-CNN. No model was trained.

## Generated files

- `src/data/create_segmentation_splits.py`
- `src/data/spinal_coco_dataset.py`
- `src/data/visualize_torch_dataset_sample.py`
- `data/processed/coco/annotations/train_segmentation.json`
- `data/processed/coco/annotations/val_segmentation.json`
- `data/processed/coco/annotations/test_segmentation.json`
- `data/processed/coco/annotations/split_manifest.csv`
- `data/processed/coco/annotations/split_summary.json`
- `outputs/figures/torch_dataset_samples/index_train.html`

## Split summary

The original images were not copied. The new COCO JSON files keep `file_name` values as original image basenames and the Dataset resolves them from `data/raw/Spinal-AI2024`.

| split | images | annotations | source |
| --- | ---: | ---: | --- |
| train | 12799 | 218787 | subset1-subset4 training JSON |
| val | 3200 | 54663 | subset1-subset4 training JSON |
| test | 4000 | 68815 | subset5 test JSON |

The train source JSON has one image without Cobb ground truth: `008152.jpg`. It was excluded from the prepared splits because `require_cobb=true`.

## Dataset target format

`SpinalCocoInstanceDataset` returns:

- `image`: float tensor `[C, H, W]` in `[0, 1]`
- `target["boxes"]`: float tensor `[N, 4]`, xyxy
- `target["labels"]`: int64 tensor `[N]`
- `target["masks"]`: uint8 tensor `[N, H, W]`
- `target["image_id"]`: int64 tensor `[1]`
- `target["area"]`: float tensor `[N]`
- `target["iscrowd"]`: int64 tensor `[N]`

The COCO polygon segmentations are rasterized into binary masks at load time. This is suitable for Torchvision Mask R-CNN.

## Environment prepared

A local Python 3.12 virtual environment was created at `.venv`.

Installed packages:

- `torch==2.11.0+cpu`
- `torchvision==0.26.0+cpu`

CUDA is not available in this environment, so the smoke test used CPU.

## Dataset shape check

Command:

```bash
.\.venv\Scripts\python.exe src/data/check_spinal_dataset.py --split train --index 0 --num-samples 2
```

Output file:

- `outputs/predictions/dataset_shape_check.json`

Validated samples:

| sample | image | boxes | labels | masks | instances |
| --- | --- | --- | --- | --- | ---: |
| `000001.jpg` | `[3, 512, 512]` | `[16, 4]` | `[16]` | `[16, 512, 512]` | 16 |
| `000002.jpg` | `[3, 512, 512]` | `[17, 4]` | `[17]` | `[17, 512, 512]` | 17 |

The target format is compatible with Torchvision detection models.

## Mask R-CNN smoke training

Command:

```bash
.\.venv\Scripts\python.exe src/models/train_maskrcnn_smoke.py --split train --num-images 1 --batch-size 1 --max-steps 1 --device cpu
```

Output file:

- `outputs/predictions/maskrcnn_smoke_train.json`

Result:

- One image was loaded from the prepared train split.
- The model received 16 instance masks.
- Forward pass, loss computation, backward pass and optimizer step completed successfully.
- Total loss for the smoke step: `8.2096`.

This confirms that the Dataset -> DataLoader -> Torchvision Mask R-CNN training path is functional.

## Next step

The next step is not full training yet. First, prepare a controlled small experiment, for example 50-200 train images and a small validation subset, then save checkpoints and qualitative predictions.

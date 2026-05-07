# Deep Learning Scoliosis

Project for preparing the Spinal-AI2024 dataset for instance segmentation and
running a small Torchvision Mask R-CNN smoke training pipeline.

## Project structure

- `src/data/`: dataset inspection, COCO split preparation, visualization, and
  PyTorch dataset code.
- `src/models/`: model training scripts.
- `reports/`: notes and preparation reports.
- `Data/`: local raw and processed dataset files. This folder is ignored by Git.
- `outputs/`: generated predictions, figures, and experiment artifacts. This
  folder is ignored by Git.

## Current status

The current pipeline prepares COCO-style segmentation annotations and validates
the Dataset -> DataLoader -> Torchvision Mask R-CNN training path with a small
smoke run.

The smoke script is:

```powershell
.\.venv\Scripts\python.exe src\models\train_maskrcnn_smoke.py --split train --num-images 1 --batch-size 1 --max-steps 1 --device cpu
```

## Data

The dataset is not committed to the repository. Keep the raw Spinal-AI2024 data
under:

```text
Data/raw/Spinal-AI2024/
```

Generated COCO annotations are expected under:

```text
Data/processed/coco/annotations/
```

## Notes

The local virtual environment `.venv/`, dataset files, generated outputs,
Python caches, and large model artifacts are ignored by Git.

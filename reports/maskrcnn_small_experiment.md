# Small Mask R-CNN experiment

This was a controlled small experiment, not final training.

## Configuration

- Train images: `200`
- Val images: `40`
- Epochs: `2`
- Batch size: `1`
- Device: `cpu`
- Torch: `2.11.0+cpu`
- Torchvision: `0.26.0+cpu`

## Losses

| epoch | train loss | val loss |
| --- | ---: | ---: |
| 1 | 2.5769 | 1.8068 |
| 2 | 1.7126 | 1.6369 |

## Outputs

- Checkpoint: `outputs/experiments/maskrcnn_small/checkpoints/maskrcnn_small_last.pt`
- Summary JSON: `outputs/experiments/maskrcnn_small/summary.json`
- Prediction visualizations: `outputs/experiments/maskrcnn_small/predictions`

## Interpretation

This run confirms that a real small-scale training loop is functional. Because it uses only a small subset and CPU training, the qualitative predictions should be treated as an early sanity check, not as final model performance.

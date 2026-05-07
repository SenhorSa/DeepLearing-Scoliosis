# Cobb angle estimation from COCO polygons

This report is geometry-only. No model was trained and no image pixels were loaded.

## Method

- Each COCO segmentation polygon is treated as a vertebral quadrilateral.
- The four polygon points are reordered into top-left, top-right, bottom-left and bottom-right.
- Top and bottom endplate orientations are computed in degrees.
- The vertebral angle used here is `mean`.
- Vertebrae are sorted from top to bottom by polygon centre y-coordinate.
- The deployable heuristic chooses four ordered vertebrae that maximize the sum of three consecutive orientation differences.
- Minimum index gap between selected vertebrae: `1`.
- An `oracle` diagnostic is also reported. It uses the ground truth to choose the best four controls, so it is not a valid inference method; it only checks whether the annotations geometrically contain the Cobb information.

## Results

| split | images | heuristic MAE [1,2,3] | heuristic macro MAE | heuristic RMSE [1,2,3] | heuristic Pearson [1,2,3] | heuristic <=5deg % [1,2,3] | oracle MAE [1,2,3] | oracle macro MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 15999 | [4.246, 2.723, 4.547] | 3.838 | [10.260, 6.617, 10.752] | [0.681, 0.927, 0.657] | [74.928, 80.994, 75.147] | [0.191, 0.407, 0.219] | 0.273 |
| test | 4000 | [5.085, 3.272, 5.206] | 4.521 | [11.696, 7.732, 11.522] | [0.664, 0.926, 0.670] | [71.937, 78.401, 72.438] | [0.223, 0.467, 0.272] | 0.321 |

## Files

- `train` predictions: `outputs/cobb_from_annotations/train_cobb_from_coco_polygons.csv`
- `train` COCO JSON: `data/processed/annotations_train/Spinal_AI2024_train__annotation.json`
- `train` Cobb GT: `data/raw/Spinal-AI2024/Cobb_spinal-AI2024-train_gt.txt`
- `test` predictions: `outputs/cobb_from_annotations/test_cobb_from_coco_polygons.csv`
- `test` COCO JSON: `data/processed/annotations_test/Spinal_AI2024_test_annotation.json`
- `test` Cobb GT: `data/raw/Spinal-AI2024/Cobb_spinal-AI2024-test_gt.txt`

## Data consistency

| split | json images | json annotations | unusable anns | GT without quads | examples | quads without GT | examples | JSON images without GT | examples | JSON images without quads | examples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 16000 | 273450 | 0 | 0 |  | 0 |  | 1 | 008152.jpg | 1 | 008152.jpg |
| test | 4000 | 68815 | 0 | 0 |  | 0 |  | 0 |  | 0 |  |

## Interpretation

- If the oracle error is very small, the real COCO quadrilaterals encode the Cobb geometry well.
- The deployable heuristic is intentionally simple and can fail when one of the three Cobb angles is close to zero or when a small terminal curve competes with a larger anatomical curve.
- This script should be treated as a diagnostic bridge between instance segmentation and later Cobb-angle post-processing, not as the final Cobb estimator.

## Next technical step

After training an instance segmentation model, apply the same geometric pipeline to predicted quadrilaterals/masks, then add a more robust curve-selection strategy for choosing the four Cobb control vertebrae.

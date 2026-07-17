# SFA3D AP/mAP Usage

This project has been integrated with AP/mAP evaluation for validation/evaluate flow.

## What Was Added

- New mAP utility: `sfa/utils/map_utils.py`
- New args in `sfa/config/train_config.py`:
  - `--calc-map`
  - `--map-peak-thresh`
- Validation path in `sfa/train.py` now supports AP/mAP output and TensorBoard logging.

## Run Evaluation With AP/mAP

From `sfa` directory:

```bash
python train.py --evaluate --calc-map --resume_path <path_to_checkpoint.pth>
```

Example:

```bash
python train.py --evaluate --calc-map --resume_path ../checkpoints/fpn_resnet_18/Model_fpn_resnet_18_epoch_300.pth
```

Output includes:

- `val_loss`
- `mAP`
- per-class AP:
  - Pedestrian (IoU 0.5)
  - Car (IoU 0.7)
  - Cyclist (IoU 0.5)

## Run Training And Validate With AP/mAP

```bash
python train.py --calc-map
```

AP/mAP is computed whenever validation runs (`not --no-val` and epoch hits `--checkpoint_freq`).

## Optional Threshold

`--map-peak-thresh` controls minimum detection score used in `post_processing`.

Default:

```bash
--map-peak-thresh 0.01
```

You can raise it (e.g. `0.1`) to reduce low-confidence predictions.

## Notes

- Current implementation computes AP/mAP only in non-distributed mode.
- If distributed mode is enabled, `--calc-map` is automatically disabled with a warning.
- Dataset path still follows the original setting in `train_config.py`:
  - `configs.dataset_dir = ../dataset/kitti`

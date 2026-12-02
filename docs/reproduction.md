# Reproduction guide

The executable configuration is [acquisition_group.json](../src/oadrnet/configs/acquisition_group.json). Run `oadrnet protocol` to inspect it after installation. A separate [checksum manifest](../src/oadrnet/configs/split_checksums.json) identifies the 40 partition files in the data release.

## What lives where

| Task | Implementation |
| --- | --- |
| Commands and benchmark arguments | [cli.py](../src/oadrnet/cli.py) |
| Fit, resume, and select checkpoints | [training.py](../src/oadrnet/training.py) |
| Validate or test a selected checkpoint | [evaluation.py](../src/oadrnet/evaluation.py) |
| Dataset, loaders, and checkpoint compatibility | [dataset.py](../src/oadrnet/dataset.py), [workflow.py](../src/oadrnet/workflow.py) |
| Models, targets, and objectives | [density.py](../src/oadrnet/density.py), [model.py](../src/oadrnet/model.py), [point_losses.py](../src/oadrnet/point_losses.py), [matched_center_point_losses.py](../src/oadrnet/matched_center_point_losses.py) |
| Point decoding, metrics, and deployment ownership | [decoder.py](../src/oadrnet/decoder.py), [metrics.py](../src/oadrnet/metrics.py), [ownership.py](../src/oadrnet/ownership.py) |

## Fitting and selection

| Setting | Density branch | OADR-Net and matched point heads |
| --- | --- | --- |
| Optimizer and initial learning rate | AdamW, 0.00005 | AdamW, 0.0001 |
| Batch size | 4 | 8 |
| Weight decay / gradient norm clip | 0.0001 / 10 | 0.0001 / 10 |
| Cosine scheduler horizon, final LR fraction | 200 epochs, 0.05 | 120 epochs, 0.05 |
| Validation and eligibility | Every 5 epochs; eligible from epoch 30 | Every 5 epochs; eligible from epoch 30 |
| Early stopping (eligible validations without improvement) | 6 | 8 |
| Selection | Minimize scene-macro raw count MAE, with relative improvement of 0.002 | Maximize scene-macro F1 at 2.5 m; prefer global precision and recall both at least 0.55; within 0.000001 scene-macro F1, prefer higher global F1 |
| Sampler | Equal scene weight | Uniform scene, then uniform available density bin, then uniform window |

Both stages normalize each band from valid training-partition pixels only. Training uses random 90-degree rotations and independently sampled horizontal and vertical flips, each with probability 0.5. Validation and testing use no augmentation. The density targets are Gaussians with a standard deviation of 1.5 output cells; their mass is scaled by 100 and fitted with MSE over valid owner-core cells. Raw counts are the predicted density integral divided by 100.

For OADR-Net, the center heatmap uses a one-cell standard deviation. The localization loss adds center and offset losses, 0.25 times the observability loss, and 0.1 times the local density-mass consistency loss. The architecture-matched control instead uses a standard CenterNet focal loss and an offset loss, with both weights equal to 1. During point training the encoder and density path stay frozen. The matched control has a fixed 0.5 decision threshold and a 2.5 m suppression radius; the main method uses the adaptive decoder in the configuration.

For each outer fold, independently choose the three inner checkpoints, then refit using their median epoch count on the outer training pool. Test partitions are held out by satellite-date acquisition group. The test command requires all 15 refits (five outer folds, three seeds) for that method before reading a test manifest. Training and testing use the same fold-specific density weights when comparing the two point models.

## Outputs and limits

See the [README](../README.md) for the command sequence and [benchmark data contract](benchmark.md) for required inputs. Each evaluation writes predictions and references for the requested partition, with a separate summary by acquisition group. The benchmark measures window counts and point localization; publication-level statistical comparisons and plotting are outside the package. Post-offset owner filtering is a deployment operation, not a substitute for the benchmark decoder.

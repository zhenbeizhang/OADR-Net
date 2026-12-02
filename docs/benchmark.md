# Benchmark data contract

Supply the grouped benchmark release separately from the code. No imagery, annotations, fold lists, or checkpoints are included here. The following paths are relative to the dataset and split roots supplied on the command line.

| File or directory | Required contents |
| --- | --- |
| `FROZEN.json` | Dataset freeze ID and benchmark-frozen flag. |
| `windows.csv` | Window records keyed by `window_id`. |
| `window_reference_points.csv` | Reference records keyed by `window_id` and `crown_id`, including crown area in m². |
| `instances_coco.json` | COCO image records with window keys and annotations with canonical crown IDs, area reliability, owner flags, and local reference row/column. |
| `images/<window_id>.tif` | Georeferenced 384 × 384 four-band GeoTIFFs in source order blue, green, red, near-infrared. |
| `valid_masks/<window_id>.tif` | Valid image support; positive pixels are valid. |
| `core_masks/<window_id>.tif` | The 256 × 256 owned core inside its 64-pixel halo. |
| `AUDIT_SUMMARY.json` | Split audit supplied with the acquisition-group split directory. |
| `outer_XX/inner_YY/{train,val}_windows.csv` | Training and validation membership for each inner split. |
| `outer_XX/outer_train_pool_windows.csv` | All windows in the selected outer training pool. |
| `outer_XX/outer_test_windows.csv` | Held-out acquisition group windows; only opened by the test command. |

Split CSVs include `window_id`, `scene_id`, `acquisition_group_id`, and `count_ge3m2`. Use the official split files as supplied, without resaving them in a spreadsheet: the hashes protect both row order and fold membership. Input order becomes red, green, blue, near-infrared, and valid-pixel mask. Normalization uses only valid pixels from that training job's training partition. The primary target is the owned reference point for a crown with annotated area at least 3 m²; this point is not a field-observed stem. Benchmark manifests, not random image-level splitting, determine partition membership.

Outputs produced under `--run-dir` and `--output` are not inputs to other experiments unless the commands explicitly refer to them. Do not distribute applied imagery or checkpoints unless you have the corresponding rights.

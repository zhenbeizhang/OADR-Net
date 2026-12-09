# OADR-Net

Training, validation, and held-out testing for **OADR-Net: Decoupled tree abundance and owner-aware crown-reference localization in 0.5 m satellite imagery**.

The release contains the ResNet-50 U-Net density regressor, the OADR-Net point head, the architecture-matched center-point control, acquisition-group cross-validation, and the count/localization evaluator. The density branch is fitted first and then frozen. Point decoding does not cap the number of positions at the count estimate. The separate half-open owner-core filter is available for deployment. The standalone ablation workflows, external comparator models, manuscript statistics and plotting, benchmark data, and trained checkpoints are not bundled.

## Installation

The distribution is named **OADR-Net**. Use `import oadrnet` in Python and `oadrnet` on the command line. In benchmark commands, `--method oadrnet` is an alias for `--method fpn`. Both names use the existing `fpn` run directory and checkpoint receipts.

Use Python 3.12 and a virtual environment. The reference training used PyTorch 2.7.1, torchvision 0.22.1, CUDA 12.8, and segmentation-models-pytorch 0.5.0. Install a CUDA build of PyTorch and torchvision for your system before installing this project. The CPU test does not need a GPU or network access after dependencies are installed.

```sh
python -m pip install .
python -m unittest discover -s tests -v
oadrnet --help
oadrnet protocol
```

Density training uses ImageNet-initialized ResNet-50 weights accessed through segmentation-models-pytorch. Have the weights available in its local cache if offline. Training stops if the pretrained initialization cannot be loaded. The random weights in the synthetic test are not a substitute for the benchmark initialization.

## Benchmark inputs

Supply a separately obtained benchmark directory and its acquisition-group fold manifests. The code does not download imagery. The dataset layout and required fields are in [docs/benchmark.md](docs/benchmark.md). [The reproducibility guide](docs/reproduction.md) maps each stage to its configuration, training code, and objective. The release verifies the individual manifest hashes before reading the selected partition.

## Reproduce one fold, then the whole benchmark

Use `--data-root`, `--split-root`, and `--run-dir` with all three commands. The examples use relative paths. Jobs are run one at a time; resume an interrupted fit by rerunning the same command. A completed job will not be overwritten.

1. Select a density checkpoint for each inner fold. Run this command for `--inner 1`, `2`, and `3`:

   ```sh
   oadrnet train --method density --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --inner 1
   ```

2. Select a point checkpoint for each corresponding density fit. Run this for the same three inner folds. To train the architecture-matched control, use `--method matched-center-point`:

   ```sh
   oadrnet train --method oadrnet --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --inner 1
   oadrnet validate --method oadrnet --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --inner 1 --output validation/outer_01_inner_01
   ```

3. Refit on the outer training pool. The epoch count is the median of the method's three selected inner epochs for that outer fold. Train density first, then OADR-Net, then the optional matched control for each of **20260721**, **20260722**, and **20260723**:

   ```sh
   oadrnet train --method density --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --seed 20260721
   oadrnet train --method oadrnet --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --seed 20260721
   ```

4. Repeat for outer folds 1 through 5. Held-out testing refuses to open test windows until all five outer fits and three seeds are complete for the selected method:

   ```sh
   oadrnet test --method oadrnet --data-root benchmark --split-root grouped_splits --run-dir runs --outer 1 --seed 20260721 --output test/outer_01_seed_20260721
   ```

`validate` and `test` write window-level predictions, reference points, overall metrics, and metrics by satellite-date acquisition group for the chosen fold and seed. All point distances are measured in metres. Matching uses minimum-distance bipartite assignment before applying reporting tolerances of 1.5, 2.5, and 4 m. The raw count is unrounded density mass, separate from the number of retained points. Undefined metrics are written as JSON `null`.

The benchmark commands use the benchmark decoder as evaluated. Post-offset ownership for deployment is a separate operation and must not be silently substituted into benchmark evaluation. Use `oadrnet.ownership.filter_prediction_to_owner_core` with a prediction row and its owner bounds in input pixel coordinates. The filter preserves alignment with projected output coordinates and does not change the raw count.

## Citation

Cite the accompanying manuscript by Zhenbei Zhang, Shuo Wang, Qingwei Zhuang, Haobin Zhang, Kailong Cui, Bo Liu, Deren Li, and Zhenfeng Shao, and cite the specific software release you used.

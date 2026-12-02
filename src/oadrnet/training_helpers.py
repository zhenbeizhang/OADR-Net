from __future__ import annotations
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from .dataset import BenchmarkIndex, BenchmarkDataset
from .metrics import evaluate_predictions, ground_truth_rows_from_batch

def _compute_train_band_stats(
    index: BenchmarkIndex,
    manifest_path: Path,
    bands: tuple[int, ...],
) -> dict[str, Any]:
    sums = np.zeros(len(bands), dtype=np.float64)
    sums_squared = np.zeros(len(bands), dtype=np.float64)
    counts = np.zeros(len(bands), dtype=np.int64)
    rows = index.read_manifest(manifest_path)
    started = time.perf_counter()
    for row_index, row in enumerate(rows, start=1):
        window_id = row["window_id"]
        with rasterio.open(index.data_root / "images" / f"{window_id}.tif") as src:
            image = src.read([band + 1 for band in bands]).astype(np.float64)
        with rasterio.open(index.data_root / "valid_masks" / f"{window_id}.tif") as src:
            valid = src.read(1).astype(bool)
        for channel in range(len(bands)):
            values = image[channel][valid]
            sums[channel] += values.sum(dtype=np.float64)
            sums_squared[channel] += np.square(values, dtype=np.float64).sum(dtype=np.float64)
            counts[channel] += values.size
        if row_index % 100 == 0:
            print(f"[stats] {row_index}/{len(rows)} windows", flush=True)
    means = sums / np.maximum(counts, 1)
    variances = sums_squared / np.maximum(counts, 1) - np.square(means)
    stds = np.sqrt(np.maximum(variances, 1e-12))
    return {
        "source": "inner_train_valid_pixels_only",
        "manifest": str(manifest_path),
        "bands_zero_based": list(bands),
        "mean": means.tolist(),
        "std": stds.tolist(),
        "valid_pixel_count": counts.tolist(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _scene_balanced_sampler(dataset: BenchmarkDataset, seed: int) -> WeightedRandomSampler:
    scene_counts = Counter(row["scene_id"] for row in dataset.rows)
    weights = torch.tensor(
        [1.0 / scene_counts[row["scene_id"]] for row in dataset.rows],
        dtype=torch.double,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights,
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def _build_dataset(
    index: BenchmarkIndex,
    manifest_path: Path,
    config: dict[str, Any],
    method_config: dict[str, Any],
    band_stats: dict[str, Any],
    augment: bool,
) -> BenchmarkDataset:
    augmentation = config.get("augmentation_parameters", {})
    return BenchmarkDataset(
        index=index,
        manifest_path=manifest_path,
        bands=tuple(config["bands_zero_based"]),
        add_valid_channel=bool(config["add_valid_channel"]),
        normalization_mean=tuple(band_stats["mean"]),
        normalization_std=tuple(band_stats["std"]),
        augment=augment,
        augmentation_rot90_choices=tuple(augmentation.get("rot90_choices", (0, 1, 2, 3))),
        horizontal_flip_probability=float(augmentation.get("horizontal_flip_probability", 0.5)),
        vertical_flip_probability=float(augmentation.get("vertical_flip_probability", 0.5)),
        target_mode=method_config["target_mode"],
    )

def _configure_optimizer(adapter: Any, config: dict[str, Any]) -> None:
    optimizer = config["optimizer"]
    if optimizer["name"] != "AdamW":
        raise RuntimeError("The frozen reference adapter supports AdamW only")
    betas = tuple(float(value) for value in optimizer["betas"])
    if len(betas) != 2:
        raise RuntimeError("AdamW betas must contain exactly two values")
    for group in adapter.optimizer.param_groups:
        group["weight_decay"] = float(optimizer["weight_decay"])
        group["betas"] = betas
        group["eps"] = float(optimizer["eps"])
    adapter.gradient_clip_norm = float(optimizer["gradient_clip_norm"])


def _scene_macro_mae(diagnostics: dict[str, Any]) -> float:
    values = [float(metrics["mae"]) for metrics in diagnostics["per_scene_count"].values()]
    if not values or not all(math.isfinite(value) for value in values):
        raise RuntimeError("Validation scene-macro MAE is not finite")
    return float(np.mean(values))

def _collect_ground_truth(loader: DataLoader) -> list[dict[str, Any]]:
    rows = []
    for _, targets in loader:
        rows.extend(ground_truth_rows_from_batch(targets))
    return rows


def _scene_macro_localization(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    threshold_m: float = 2.5,
) -> dict[str, float]:
    predictions_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ground_truth_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        predictions_by_scene[row["scene_id"]].append(row)
    for row in ground_truth:
        ground_truth_by_scene[row["scene_id"]].append(row)
    if set(predictions_by_scene) != set(ground_truth_by_scene):
        raise RuntimeError("Validation prediction and target scene sets differ")
    values = []
    key = f"f1_at_{threshold_m:g}m"
    for scene_id in sorted(ground_truth_by_scene):
        diagnostic = evaluate_predictions(
            predictions_by_scene[scene_id],
            ground_truth_by_scene[scene_id],
        )["localization"][key]
        values.append(diagnostic)
    return {
        "precision": float(np.mean([value["precision"] for value in values])),
        "recall": float(np.mean([value["recall"] for value in values])),
        "f1": float(np.mean([value["f1"] for value in values])),
    }


def _count_equivalence(
    predictions: list[dict[str, Any]],
    density_predictions: dict[str, dict[str, Any]],
    tolerance: float,
) -> dict[str, Any]:
    differences = []
    missing = []
    for row in predictions:
        reference = density_predictions.get(row["window_id"])
        if reference is None:
            missing.append(row["window_id"])
            continue
        differences.append(abs(float(row["raw_count"]) - float(reference["raw_count"])))
    passed = (
        not missing
        and len(differences) == len(density_predictions)
        and max(differences, default=0.0) <= tolerance
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "windows": len(differences),
        "missing_windows": missing,
        "maximum_absolute_count_difference": max(differences, default=0.0),
        "mean_absolute_count_difference": float(np.mean(differences)) if differences else None,
        "tolerance": tolerance,
    }

def _selection_improved(
    candidate: dict[str, Any],
    best: dict[str, Any] | None,
    minimum_improvement: float,
) -> bool:
    if best is None:
        return True
    if bool(candidate["feasible"]) != bool(best["feasible"]):
        return bool(candidate["feasible"])
    difference = float(candidate["scene_macro_f1_at_2.5m"]) - float(
        best["scene_macro_f1_at_2.5m"]
    )
    if difference > minimum_improvement:
        return True
    if abs(difference) <= minimum_improvement:
        return float(candidate["micro_f1_at_2.5m"]) > float(best["micro_f1_at_2.5m"])
    return False
